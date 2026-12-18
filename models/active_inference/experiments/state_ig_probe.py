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
  5. 状態の情報利得の推定法を、設定の efe_mode に依らず並べる（実験計画.md の A4-1）。
       kl_mc     エンコーダで事後を作り直す今の推定（KL の平均）
       infonce   デコーダの尤度だけから出す下界（エンコーダを通らない）
       loo       同じ尤度行列から出す上界
     それぞれ --ms の標本数 M で、--keys 個の乱数キーの平均。あわせて、その行動のあとにデコーダが予測する
     y の標準偏差（dec_std_y）を出す。正解は手がかり・おとり σ_cue、ノイズTV σ_big、ほか σ。
     kl_mc だけが正解より高い → エンコーダの過信。infonce・loo も高い → z が観測ノイズを抱えている。

使い方（コンテナで）
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.state_ig_probe \\
      --configs tmaze tmaze_learn terms_all --run.pretrain scripted
  結果は表を標準出力に出し、--out があれば JSON でも書く。

  手がかり・おとり・ノイズTV を全部入れる（A4-1）:
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.state_ig_probe --ms 16 64 \\
      --configs tmaze terms_state --run.pretrain scripted --env.tmaze.decoy True --env.tmaze.noise_tv True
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
from active_inference.efe import state_ig as sig
from active_inference.efe.core import EFESettings, imagine_step
from active_inference.envs.tmaze import CENTER, CUE
from active_inference.train import make_env, train

TERMS = ("prag", "state_ig", "param_ig")
ESTIMATORS = ("kl_mc", "infonce", "loo")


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


def estimators_per_action(agent, state, n_act: int, key, n_keys: int, ms=(16, 64)) -> dict[int, dict[str, float]]:
    """各行動について、想像の 1 歩先の h' で kl_mc・infonce・loo を M ごとに出す（キーの平均と標準偏差）。

    imagine_step と同じく、p(z'|h') と h' は rssm.prior(state, action) で作る。y のデコーダの標準偏差は
    z' を引いたときの平均（分散を出すヘッドのときだけ。そうでなければ nan）。
    """
    rssm, enc, dec = agent.rssm, agent.encoder, agent.obs_decoder

    def one(action, k, m):
        k_prior, k_est = jax.random.split(k)
        next_state, prior = rssm.prior(state, action, k_prior)
        deter = next_state["deter"]
        kl = sig.kl_mc(rssm, enc, dec, deter, prior, k_est, m)
        nce, loo = sig.mi_bounds(rssm, dec, deter, prior, k_est, m)
        dist_y = dec(rssm.feature(next_state)).get("y")
        std = getattr(dist_y, "_std", None)
        std = jnp.float32(jnp.nan) if std is None or isinstance(std, float) else jnp.mean(std)
        return kl, nce, loo, std

    out = {}
    for a in range(n_act):
        action = jnp.zeros(n_act).at[a].set(1.0)
        keys = jax.random.split(jax.random.fold_in(key, 1000 + a), n_keys)
        row = {}
        for m in ms:
            kl, nce, loo, std = jax.jit(jax.vmap(lambda k: one(action, k, m)))(keys)
            for name, v in zip(ESTIMATORS, (kl, nce, loo)):
                row[f"{name}_m{m}"] = float(np.mean(v))
                row[f"{name}_m{m}_std"] = float(np.std(v))
            row["dec_std_y"] = float(np.nanmean(np.asarray(std)))
        out[a] = row
    return out


def probe(agent, env, config, n_keys: int = 64, seed: int = 0, ms=(16, 64)) -> list[dict]:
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
            est = estimators_per_action(agent, state, env.n_pos, jax.random.fold_in(key, 20 + context), n_keys, ms)
            for a in range(env.n_pos):
                ot, _, _ = oracle.step_terms(oracle.plan_belief(), a)
                rows.append({
                    "context": "LR"[context], "situation": label, "action": env.positions[a],
                    **{f"model_{t}": model[a][t][0] for t in TERMS},
                    **{f"model_{t}_std": model[a][t][1] for t in TERMS},
                    **{f"oracle_{t}": float(ot[t]) for t in TERMS},
                    **{f"est_{k}": v for k, v in est[a].items()},
                    "true_std_y": float(env.y_params(a, context)[1]),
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


def print_estimators(rows: list[dict], ms) -> None:
    last = None
    for r in rows:
        head = (r["context"], r["situation"])
        if head != last:
            print(f"-- 推定法の比較 / 文脈 {r['context']} / {r['situation']}")
            cols = " ".join(f"{n + '_m' + str(m):>13s}" for m in ms for n in ESTIMATORS)
            print(f"   {'行動':8s} {cols} {'oracle':>7s} | {'dec σ_y':>8s} {'真の σ_y':>8s}")
            last = head
        vals = " ".join(f"{r[f'est_{n}_m{m}']:13.3f}" for m in ms for n in ESTIMATORS)
        print(f"   {r['action']:8s} {vals} {r['oracle_state_ig']:7.3f} | {r['est_dec_std_y']:8.3f} {r['true_std_y']:8.3f}")


def summarize_estimators(rows: list[dict], ms) -> dict[str, float]:
    """手がかり（開始時、正解 ≈ ln2）・おとり・ノイズTV（開始時、正解 0）・手がかりの再訪問（手がかりの直後、正解 0）。"""
    out = {}
    pick = {
        "cue": ("開始時", "cue"),
        "decoy": ("開始時", "decoy"),
        "tv": ("開始時", "tv"),
        "center": ("開始時", "center"),
        "revisit": ("手がかりの直後", "cue"),
    }
    for label, (sit, act) in pick.items():
        sel = [r for r in rows if r["situation"] == sit and r["action"] == act]
        if not sel:
            continue
        out[f"oracle_{label}"] = float(np.mean([r["oracle_state_ig"] for r in sel]))
        out[f"dec_std_{label}"] = float(np.mean([r["est_dec_std_y"] for r in sel]))
        for m in ms:
            for n in ESTIMATORS:
                out[f"{n}_m{m}_{label}"] = float(np.mean([r[f"est_{n}_m{m}"] for r in sel]))
    return out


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
    p.add_argument("--ms", type=int, nargs="+", default=[16, 64], help="推定法の比較で使う標本数 M")
    args, rest = p.parse_known_args(argv)
    config = parse_args(rest)
    env = make_env(config)
    t0 = time.time()
    agent = train(env, config)
    print(f"\n学習 {time.time() - t0:.0f}s（state_ig={config.efe_mode}, param_ig={config.efe.param_ig}, "
          f"train_ratio={config.train_ratio}, lr={config.lr}, pretrain={config.run.pretrain}）")
    ms = tuple(args.ms)
    rows = probe(agent, env, config, n_keys=args.keys, seed=int(config.seed), ms=ms)
    print_rows(rows)
    print_estimators(rows, ms)
    summary = {**summarize(rows), **summarize_estimators(rows, ms)}
    print("推定法のまとめ:", json.dumps({k: round(v, 3) for k, v in summary.items()}, ensure_ascii=False))
    print(f"開始時の state_ig: 手がかり − ほかの情報なし位置 = {summary['cue_minus_other']:+.3f}"
          f"（1 回の推定のばらつき ±{summary['single_estimate_std']:.3f}、oracle の手がかり = {summary['oracle_cue']:.3f}）")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"argv": rest, "summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
