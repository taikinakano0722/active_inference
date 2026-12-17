"""T 迷路で、学習した深層モデルの EFE の各項を行動ごとに計算し、oracle と並べる。

conditions スイープでは、モデルが選んだ行動の項しか記録しない（efe/*_first）。
ここでは、ある状況で「各行動を取ったら項がいくつになるか」を全行動について計算し、
手がかりとほかの位置で値に差があるか（状態の情報利得が行動を区別できているか）を見る。

手順
  1. train.py と同じ引数で学習する（--configs と上書き。スイープの 1 本と同じ設定にできる）。
  2. 文脈 L / R それぞれで、2 つの状況を作る（y は真の分布からサンプル）
       開始時           中央の観測で事後を作った直後
       手がかりの直後   中央 → 手がかりへ移動して y を見た直後
  3. 各状況・各行動で imagine_step を --keys 個の乱数キーで回し、prag・state_ig・param_ig の
     平均 ± 標準偏差を出す。標準偏差は 1 回の推定のばらつき（計画は候補 1 本につき 1 回推定する）。
  4. oracle（真の分布。学習しない）の同じ行動の値を並べる。手がかりの直後の oracle の信念は、
     見た y で厳密に更新したもの。

使い方（コンテナで）
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.state_ig_probe \\
      --configs tmaze tmaze_learn terms_all --run.pretrain scripted
  結果は表を標準出力に出し、--out があれば JSON でも書く。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from active_inference.agent import get_posterior_state
from active_inference.analytic.oracle import make_oracle
from active_inference.config import parse_args
from active_inference.efe.core import EFESettings, imagine_step
from active_inference.envs.tmaze import CENTER, CUE
from active_inference.train import make_env, train

TERMS = ("prag", "state_ig", "param_ig")


def _obs(env, pos: int, context: int, rng):
    mean, std = env.y_params(pos, context)
    one_hot = np.zeros(env.n_pos, np.float32)
    one_hot[pos] = 1.0
    y = mean + std * rng.standard_normal()
    return {"position": jnp.asarray(one_hot), "y": jnp.asarray([y], jnp.float32)}, float(y)


def terms_per_action(agent, state, settings, n_act: int, key, n_keys: int) -> dict[int, dict[str, tuple[float, float]]]:
    out = {}
    for a in range(n_act):
        action = jnp.zeros(n_act).at[a].set(1.0)
        keys = jax.random.split(jax.random.fold_in(key, a), n_keys)
        terms = jax.jit(jax.vmap(lambda k: imagine_step(agent, state, action, settings, k)[1]))(keys)
        out[a] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in terms._asdict().items()}
    return out


def probe(agent, env, config, n_keys: int = 64, seed: int = 0) -> list[dict]:
    settings = EFESettings.from_config(config)
    oracle = make_oracle(env, config.update({"oracle": {"learn": False}}))
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed + 123)
    zero = jnp.zeros(env.n_pos)
    rows = []
    for context in (0, 1):
        obs0, _ = _obs(env, CENTER, context, rng)
        s0 = get_posterior_state(agent, agent.rssm.initial(), zero, obs0, key, is_first=True)
        obs1, y1 = _obs(env, CUE, context, rng)
        s1 = get_posterior_state(agent, s0, zero.at[CUE].set(1.0), obs1, jax.random.fold_in(key, 1), is_first=False)
        for label, state, saw_cue in (("開始時", s0, False), ("手がかりの直後", s1, True)):
            oracle.reset_belief()
            if saw_cue:
                oracle.observe({"position": np.eye(env.n_pos)[CUE], "y": np.array([y1])}, CUE)
            model = terms_per_action(agent, state, settings, env.n_pos, jax.random.fold_in(key, 10 + context), n_keys)
            for a in range(env.n_pos):
                ot, _, _ = oracle.step_terms(oracle.plan_belief(), a)
                rows.append({
                    "context": "LR"[context], "situation": label, "action": env.positions[a],
                    **{f"model_{t}": model[a][t][0] for t in TERMS},
                    **{f"model_{t}_std": model[a][t][1] for t in TERMS},
                    **{f"oracle_{t}": float(ot[t]) for t in TERMS},
                })
    return rows


def print_rows(rows: list[dict]) -> None:
    last = None
    for r in rows:
        head = (r["context"], r["situation"])
        if head != last:
            print(f"-- 文脈 {r['context']} / {r['situation']}")
            print(f"   {'行動':8s} {'model state_ig':>16s} {'oracle':>7s} | {'model prag':>15s} {'oracle':>7s} | {'model param_ig':>17s} {'oracle':>7s}")
            last = head
        print(f"   {r['action']:8s} {r['model_state_ig']:7.3f} ±{r['model_state_ig_std']:6.3f}  {r['oracle_state_ig']:7.3f} | "
              f"{r['model_prag']:6.3f} ±{r['model_prag_std']:5.3f}  {r['oracle_prag']:7.3f} | "
              f"{r['model_param_ig']:7.4f} ±{r['model_param_ig_std']:6.4f}  {r['oracle_param_ig']:7.3f}")


def summarize(rows: list[dict]) -> dict[str, float]:
    """手がかりと、ほかの位置（腕を除く）の state_ig の差。開始時だけ（手がかりの直後は oracle も 0 に近い）。"""
    start = [r for r in rows if r["situation"] == "開始時"]
    cue = [r["model_state_ig"] for r in start if r["action"] == "cue"]
    other = [r["model_state_ig"] for r in start if r["action"] not in ("cue", "left", "right")]
    std = float(np.mean([r["model_state_ig_std"] for r in start]))
    return {"cue_minus_other": float(np.mean(cue) - np.mean(other)), "single_estimate_std": std,
            "oracle_cue": float(np.mean([r["oracle_state_ig"] for r in start if r["action"] == "cue"]))}


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--keys", type=int, default=64)
    p.add_argument("--out", type=str, default="")
    args, rest = p.parse_known_args(argv)
    config = parse_args(rest)
    env = make_env(config)
    t0 = time.time()
    agent = train(env, config)
    print(f"\n学習 {time.time() - t0:.0f}s（state_ig={config.efe_mode}, param_ig={config.efe.param_ig}, "
          f"train_ratio={config.train_ratio}, lr={config.lr}, pretrain={config.run.pretrain}）")
    rows = probe(agent, env, config, n_keys=args.keys, seed=int(config.seed))
    print_rows(rows)
    summary = summarize(rows)
    print(f"開始時の state_ig: 手がかり − ほかの情報なし位置 = {summary['cue_minus_other']:+.3f}"
          f"（1 回の推定のばらつき ±{summary['single_estimate_std']:.3f}、oracle の手がかり = {summary['oracle_cue']:.3f}）")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"argv": rest, "summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
