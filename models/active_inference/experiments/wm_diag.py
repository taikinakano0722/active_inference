"""世界モデルが報酬の構造を学べるかを測る（探索を外した診断）。T 迷路・バンディット・Nav2D。

EFE検証実験の conditions スイープで、モデルは手がかりを見ても左右の腕の報酬予測を変えなかった。
これが学習量・学習率・モデルの大きさのどれで決まるかを切り分ける（reports/ の診断レポート）。

やること（設定の組ごとに）
  1. スクリプトの方策（analytic/scripted.py。手がかりを見てから腕へ入るエピソードを多く含む）で
     random_episodes 本集め、その場で世界モデルだけを学習する（n_rounds 1、run.pretrain scripted）。
     行動は選ばないので、EFE の項は使わない。更新回数は train_ratio で決まる。
  2. 学習した世界モデルで、文脈ごとに y をサンプルして
       開始（中央）→ 手がかりへ移動して y を見る → 左右の腕へ移る（事前分布で想像）
     をたどり、報酬ヘッドの予測を見る。
       sens   = E[r̂(正しい腕) − r̂(逆の腕)]   手がかりを見たあと。正解は reward − punish = 2
       nocue  = E[|r̂(左) − r̂(右)|]          中央から直接腕へ。文脈が分からないので正解は 0
     バンディット（--configs bandit）: 開始時と、全腕を 2 周引いたあとの状態から、各腕を引いたときの
       報酬予測 r̂_k を真の期待報酬（λ μ_k）と比べる。
       mae = E|r̂_k − 真値|、corr = 腕をまたいだ相関、best = argmax r̂ が最良の腕なら 1（状態で平均）
     Nav2D（--configs nav2d）: 全マスから 5 つの行動それぞれで移った先の報酬予測を、真の報酬
       （選好の対数。観測ノイズは除く）と比べる。
       mae、corr、best = argmax r̂ が真に最良の行動（同点を含む）に入るマスの割合
     ほかに学習時間（JIT のコンパイルを含む）と更新回数を出す。

使い方（コンテナで）
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.wm_diag \\
      --grid train_ratio=64,512,2048 lr=3e-4,1e-3 --episodes 200
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.wm_diag --configs bandit \
      --grid train_ratio=16,128,512 --episodes 5
  エピソード数は環境の長さに合わせる（バンディットは 1 本 100 回、Nav2D は 20 歩、T 迷路は 2〜4 歩）。
  格子のキーは configs.yaml のキー（ドット区切りも可。例 ensemble.units=32,128）。
  --set で全組に共通の上書きを足せる（例: --set deter_dim=64 seq_len=8）。
  結果は 1 組 1 行の JSON で --out に追記する（既定 results/wm_diag/<日時>.jsonl）。
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from active_inference.agent import get_posterior_state
from active_inference.config import parse_args
from active_inference.envs.tmaze import CENTER, CUE, LEFT, RIGHT
from active_inference.train import make_env, train

RESULTS = Path(__file__).resolve().parents[1] / "results" / "wm_diag"


def _obs(env, pos: int, context: int, rng) -> dict:
    mean, std = env.y_params(pos, context)
    one_hot = np.zeros(env.n_pos, np.float32)
    one_hot[pos] = 1.0
    return {"position": jnp.asarray(one_hot), "y": jnp.asarray([mean + std * rng.standard_normal()], jnp.float32)}


def _arm_rewards(agent, state, n_pos: int, key, n_keys: int) -> dict[int, float]:
    """state から各腕へ動いたときの報酬予測（事前分布のサンプルで平均）。"""
    out = {}
    for arm in (LEFT, RIGHT):
        action = jnp.zeros(n_pos).at[arm].set(1.0)

        def one(k):
            nxt, _ = agent.rssm.prior(state, action, k)
            return agent.reward_decoder(agent.rssm.feature(nxt)).mean()

        out[arm] = float(jnp.mean(jax.vmap(one)(jax.random.split(jax.random.fold_in(key, arm), n_keys))))
    return out


def _predict_rewards(agent, state, n_act: int, key, n_keys: int) -> np.ndarray:
    """state から各行動を取ったときの報酬予測 (n_act,)（事前分布のサンプルで平均）。"""

    def per_action(a):
        action = jnp.zeros(n_act).at[a].set(1.0)

        def one(k):
            nxt, _ = agent.rssm.prior(state, action, k)
            return agent.reward_decoder(agent.rssm.feature(nxt)).mean()

        return jnp.mean(jax.vmap(one)(jax.random.split(jax.random.fold_in(key, a), n_keys)))

    return np.array([float(per_action(a)) for a in range(n_act)])


def _corr(x, y) -> float:
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_bandit(agent, env, seed: int = 0, n_keys: int = 8) -> dict[str, float]:
    rng = np.random.default_rng(seed + 999)
    key = jax.random.PRNGKey(seed + 999)
    k = env.k
    true = np.array([env.expected_reward(a) for a in range(k)])
    zero = jnp.zeros(k)
    state = get_posterior_state(agent, agent.rssm.initial(), zero, {"value": jnp.zeros(1)}, key, is_first=True)
    states = [state]
    for t in range(2 * k):  # 全腕を 2 周引いた状態も見る
        a = t % k
        r = env.means[a] + env.stds[a] * rng.standard_normal()
        state = get_posterior_state(agent, state, zero.at[a].set(1.0), {"value": jnp.asarray([r], jnp.float32)},
                                    jax.random.fold_in(key, 100 + t), is_first=False)
        if t in (k - 1, 2 * k - 1):
            states.append(state)
    preds = np.stack([_predict_rewards(agent, st, k, jax.random.fold_in(key, 7 + i), n_keys) for i, st in enumerate(states)])
    return {
        "mae": float(np.mean(np.abs(preds - true[None]))),
        "corr": float(np.mean([_corr(p, true) for p in preds])),
        "best": float(np.mean([int(np.argmax(p)) == env.best_arm for p in preds])),
    }


def evaluate_nav2d(agent, env, seed: int = 0, n_keys: int = 8) -> dict[str, float]:
    key = jax.random.PRNGKey(seed + 999)
    zero = jnp.zeros(5)
    preds, trues, best = [], [], []
    for x in range(env.size):
        for y in range(env.size):
            p = (x, y)
            obs = {"pos": jnp.asarray(env.normalize(p), jnp.float32)}
            k = jax.random.fold_in(key, x * env.size + y)
            st = get_posterior_state(agent, agent.rssm.initial(), zero, obs, k, is_first=True)
            pred = _predict_rewards(agent, st, 5, jax.random.fold_in(k, 1), n_keys)
            true = np.array([env.log_pref(env.normalize(env.move(p, a))) for a in range(5)])
            preds.append(pred)
            trues.append(true)
            best.append(float(true[int(np.argmax(pred))] >= true.max() - 1e-9))
    preds, trues = np.array(preds), np.array(trues)
    return {
        "mae": float(np.mean(np.abs(preds - trues))),
        "corr": _corr(preds, trues),
        "best": float(np.mean(best)),
    }


def evaluate_any(agent, env, seed: int = 0) -> dict[str, float]:
    from active_inference.envs.bandit import GaussianBandit
    from active_inference.envs.nav2d import Nav2D
    from active_inference.envs.tmaze import TMaze

    if isinstance(env, TMaze):
        return evaluate(agent, env, seed)
    if isinstance(env, GaussianBandit):
        return evaluate_bandit(agent, env, seed)
    if isinstance(env, Nav2D):
        return evaluate_nav2d(agent, env, seed)
    raise ValueError(f"{type(env).__name__} の診断はありません。")


def evaluate(agent, env, seed: int = 0, n_samples: int = 32, n_keys: int = 8) -> dict[str, float]:
    rng = np.random.default_rng(seed + 999)
    key = jax.random.PRNGKey(seed + 999)
    zero = jnp.zeros(env.n_pos)
    to_cue = zero.at[CUE].set(1.0)
    sens, nocue, correct_sign = [], [], []
    for i in range(n_samples):
        for context in (0, 1):
            k = jax.random.fold_in(key, 2 * i + context)
            k0, k1, k2, k3 = jax.random.split(k, 4)
            s0 = get_posterior_state(agent, agent.rssm.initial(), zero, _obs(env, CENTER, context, rng), k0, is_first=True)
            r0 = _arm_rewards(agent, s0, env.n_pos, k2, n_keys)
            nocue.append(abs(r0[LEFT] - r0[RIGHT]))
            s1 = get_posterior_state(agent, s0, to_cue, _obs(env, CUE, context, rng), k1, is_first=False)
            r1 = _arm_rewards(agent, s1, env.n_pos, k3, n_keys)
            good, bad = (LEFT, RIGHT) if context == 0 else (RIGHT, LEFT)
            sens.append(r1[good] - r1[bad])
            correct_sign.append(float(r1[good] > r1[bad]))
    return {
        "sens": float(np.mean(sens)),
        "sens_std": float(np.std(sens)),
        "acc": float(np.mean(correct_sign)),  # 正しい腕の予測の方が高い割合（0.5 で偶然）
        "nocue": float(np.mean(nocue)),
    }


def _parse_grid(items: list[str]) -> list[tuple[str, list[str]]]:
    grid = []
    for item in items:
        k, v = item.split("=", 1)
        grid.append((k, v.split(",")))
    return grid


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=["tmaze"])
    p.add_argument("--grid", nargs="*", default=[], help="key=v1,v2 ...（直積を回す）")
    p.add_argument("--set", nargs="*", default=[], help="key=v（全組に共通の上書き）")
    p.add_argument("--episodes", type=int, default=200, help="スクリプトで集めて学習するエピソード数")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", type=str, default="")
    args = p.parse_args(argv)

    out = Path(args.out) if args.out else RESULTS / f"{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid = _parse_grid(args.grid)
    fixed = [tuple(s.split("=", 1)) for s in args.set]
    keys = [k for k, _ in grid]
    combos = list(itertools.product(*[vs for _, vs in grid])) or [()]

    print("正解: T 迷路 sens=2 acc=1 nocue=0 / バンディット・Nav2D mae=0 corr=1 best=1")
    for combo in combos:
        for seed in args.seeds:
            overrides = list(fixed) + list(zip(keys, combo))
            argv_train = ["--configs", *args.configs, "--seed", str(seed), "--n_rounds", "1",
                          "--run.pretrain", "scripted", "--random_episodes", str(args.episodes),
                          "--run.eval_episodes", "0"]
            for k, v in overrides:
                argv_train += [f"--{k}", v]
            config = parse_args(argv_train)
            env = make_env(config)
            counter = {"steps": 0}

            def count(tran, counter=counter):
                if not tran["is_last"]:
                    counter["steps"] += 1

            t0 = time.time()
            agent = train(env, config, callbacks=[count])
            elapsed = time.time() - t0
            res = evaluate_any(agent, env, seed)
            n_steps = counter["steps"]
            # train.TrainRatio と同じ式（端数の繰り越しで ±1 ずれることがある）
            updates = int(float(config.train_ratio) * n_steps / (config.batch_size * config.seq_len))
            row = {"configs": args.configs, "seed": seed, "episodes": args.episodes,
                   **{k: v for k, v in overrides}, "steps": n_steps, "updates": updates,
                   "time_s": round(elapsed, 1), **res}
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            vals = " ".join(f"{k}={v}" for k, v in zip(keys, combo))
            metrics = " ".join(f"{k}={v:.3f}" for k, v in res.items() if not k.endswith("_std"))
            print(f"{vals} seed={seed} updates={updates} time={elapsed:.0f}s  {metrics}", flush=True)
    print(f"結果: {out}")


if __name__ == "__main__":
    main()
