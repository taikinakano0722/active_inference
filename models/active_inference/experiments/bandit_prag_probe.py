"""バンディットで、活用項（報酬予測）と行動の選び方を、パラメータの項と切り離して調べる。

総括（reports/2026-12-08_summary の 7 章）の「バンディットの活用の頭打ち」の原因を分ける。
深層モデルは最良の腕を 0.7〜0.8 しか引かず、高ノイズの腕（σ=3）を 0.2 ほど引く。
パラメータの項がほぼ 0 の計器でも同じなので、活用項だけ（terms_prag）で調べる。

疑う原因
  (a) 報酬予測の平均がずれている（腕の順位が違う）。データの経験平均からのずれか、データ自体の偏りか
  (b) 予測が状態（直前の r など）に引きずられる
  (c) 行動の選び方: 候補プランナーは各腕を z′ のサンプル 1 個で評価する（efe/core.imagine_step）。
      z′ が r のばらつきを持っていれば、実用項は E[r] ではなく r の 1 サンプルになり、
      σ の大きい腕がたまたま高く出て選ばれる（トンプソン抽出に近い）

やること
  1. terms_prag で世界モデルを学習する。データは 2 通り
       uniform  全腕を順番に引いたデータ（--episodes 本 = 各腕 20×本数 回）だけで学習（探索の影響を除く）
       loop     通常の学習ループ（1 周目ランダム、以後モデル自身が集める）。学習中に引いた腕も記録
  2. 評価用に、一様ランダムに腕を引いた 1 エピソードの事後状態 S 個（開始時を含む）を作る
  3. 各状態・各腕について、想像の 1 歩の実用項を M 個の乱数で出す（プランナーと同じ imagine_step）
       pred_mean   全状態・全乱数の平均。真の μ と、学習データの経験平均と比べる
       state_sd    状態ごとの平均の、状態の間の標準偏差（(b)）
       sample_sd   同じ状態での乱数の間の標準偏差。真の σ に近いほど z′ が r のばらつきを持つ（(c)）
  4. 行動の選び方を比べる
       planner     実際の CandidatePlanner.plan が選んだ腕の割合（状態 × --plan-keys 個の乱数）
       mean@k      各腕の実用項を k 個のサンプルの平均にしてから argmax（k=1 がプランナーの再現）
       mean@all    状態ごとに全サンプルの平均で argmax（予測の平均の順位だけで決めた場合）
       data        学習データの経験平均で argmax（モデルが完全に当てはまった場合の上限）

使い方（コンテナで。GPU を 1 枚指定）
  CUDA_VISIBLE_DEVICES=3 python -m active_inference.experiments.bandit_prag_probe --data uniform loop --seeds 0 1 2
  --set で設定を上書きできる（例: --set train_ratio=128）。結果は --out（既定 results/bandit_prag_probe/<日時>.json）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from active_inference.agent import get_posterior_state
from active_inference.config import make_config
from active_inference.efe.core import EFESettings, imagine_step
from active_inference.experiments.param_ig_probe import _deep_update, _parse_set
from active_inference.planners.candidate import CandidatePlanner
from active_inference.train import make_env, train

RESULTS = Path(__file__).resolve().parents[1] / "results" / "bandit_prag_probe"
MEAN_KS = (1, 2, 4, 16, 64)


class PullRecorder:
    """学習中に引いた腕と r を記録する（Driver の callback）。"""

    def __init__(self):
        self.arms: list[int] = []
        self.rs: list[float] = []

    def __call__(self, tran: dict) -> None:
        if "log/arm" in tran and not bool(tran.get("is_first", False)):
            self.arms.append(int(tran["log/arm"]))
            self.rs.append(float(np.asarray(tran["value"]).reshape(-1)[0]))


def _config(seed: int, data: str, episodes: int, overrides: dict):
    cfg: dict = {"seed": seed, "run": {"eval_episodes": 0}}
    if data == "uniform":
        cfg.update(n_rounds=1, random_episodes=episodes)
        cfg["run"]["pretrain"] = "scripted"
    elif data != "loop":
        raise ValueError(f"--data は uniform か loop: {data}")
    _deep_update(cfg, overrides)
    return make_config("bandit", "terms_prag", **cfg)


def _eval_states(agent, env, n_steps: int, seed: int):
    """一様ランダムに腕を引いた 1 エピソードの事後状態（開始時を含む n_steps+1 個）を積む。"""
    rng = np.random.default_rng(seed + 4242)
    key = jax.random.PRNGKey(seed + 4242)
    k = env.k
    zero = jnp.zeros(k)
    state = get_posterior_state(agent, agent.rssm.initial(), zero, {"value": jnp.zeros(1)}, key, is_first=True)
    states, last_arm = [state], [-1]
    for t in range(n_steps):
        a = int(rng.integers(k))
        r = env.means[a] + env.stds[a] * rng.standard_normal()
        state = get_posterior_state(agent, state, zero.at[a].set(1.0), {"value": jnp.asarray([r], jnp.float32)},
                                    jax.random.fold_in(key, t + 1), is_first=False)
        states.append(state)
        last_arm.append(a)
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states), np.array(last_arm)


def _prag_samples(agent, states, k: int, settings: EFESettings, n_keys: int, key) -> np.ndarray:
    """(S, A, M) の実用項。プランナーと同じ imagine_step で、腕ごと・乱数ごとに 1 サンプル。"""
    actions = jnp.eye(k)

    @jax.jit
    def run(states, key):
        def per_state(st, ks):
            def per_arm(a, ka):
                keys = jax.random.split(ka, n_keys)
                return jax.vmap(lambda kk: imagine_step(agent, st, a, settings, kk)[1].prag)(keys)

            return jax.vmap(per_arm)(actions, jax.random.split(ks, k))

        n = jax.tree.leaves(states)[0].shape[0]
        return jax.vmap(per_state)(states, jax.random.split(key, n))

    return np.asarray(run(states, key))


def _planner_choices(agent, states, config, n_keys: int, key) -> np.ndarray:
    """実際の CandidatePlanner.plan が選ぶ腕。(S, n_keys)。"""
    planner = CandidatePlanner()

    @jax.jit
    def run(states, key):
        def per_state(st, ks):
            def one(kk):
                a, _ = planner.plan(agent, st, agent.act_space, config, kk)
                return jnp.argmax(a)

            return jax.vmap(one)(jax.random.split(ks, n_keys))

        n = jax.tree.leaves(states)[0].shape[0]
        return jax.vmap(per_state)(states, jax.random.split(key, n))

    return np.asarray(run(states, key))


def _rule_stats(choices: np.ndarray, env) -> dict:
    choices = np.asarray(choices).reshape(-1)
    best, noisy = env.best_arm, int(np.argmax(env.stds))
    regret = np.array([env.expected_reward(best) - env.expected_reward(a) for a in range(env.k)])
    return {"best": float(np.mean(choices == best)), "noisy": float(np.mean(choices == noisy)),
            "regret_per_pull": float(np.mean(regret[choices])),
            "arm_frac": [float(np.mean(choices == a)) for a in range(env.k)]}


def _streak_stats(arms: np.ndarray, rs: np.ndarray, noisy: int, length: int) -> dict:
    """モデル自身が引いた列で、高ノイズの腕を続けて引くか。エピソードの境目はまたがない。

    p_after_noisy      直前が高ノイズの腕のとき、また高ノイズの腕を引く割合
    p_after_other      直前がそれ以外のとき、高ノイズの腕を引く割合
    r_prev_if_repeat   続けて引いたときの、直前の r の平均（高い r のあとに続けるなら大きい）
    r_prev_if_leave    離れたときの、直前の r の平均
    """
    t = np.arange(1, len(arms))
    t = t[t % length != 0]  # エピソードの先頭は直前がない
    prev, cur = arms[t - 1], arms[t]
    after_noisy = prev == noisy
    rep = after_noisy & (cur == noisy)
    leave = after_noisy & (cur != noisy)
    nan = float("nan")
    return {
        "p_after_noisy": float(np.mean(cur[after_noisy] == noisy)) if after_noisy.any() else nan,
        "p_after_other": float(np.mean(cur[~after_noisy] == noisy)) if (~after_noisy).any() else nan,
        "n_after_noisy": int(after_noisy.sum()),
        "r_prev_if_repeat": float(rs[t[rep] - 1].mean()) if rep.any() else nan,
        "r_prev_if_leave": float(rs[t[leave] - 1].mean()) if leave.any() else nan,
    }


def probe_once(seed: int, data: str, episodes: int, overrides: dict, n_keys: int, n_states: int,
               plan_keys: int) -> dict:
    config = _config(seed, data, episodes, overrides)
    env = make_env(config)
    rec = PullRecorder()
    t0 = time.time()
    agent = train(env, config, callbacks=[rec])
    elapsed = time.time() - t0
    k = env.k
    arms, rs = np.array(rec.arms), np.array(rec.rs)

    eval_env = make_env(config)
    states, last_arm = _eval_states(agent, eval_env, n_states, seed)
    settings = EFESettings.from_config(config)
    key = jax.random.PRNGKey(seed + 777)
    samples = _prag_samples(agent, states, k, settings, n_keys, key)  # (S, A, M)
    planner = _planner_choices(agent, states, config, plan_keys, jax.random.fold_in(key, 1))

    per_arm = []
    for a in range(k):
        sel = arms == a
        per_arm.append({
            "arm": a, "mu": float(env.means[a]), "sigma": float(env.stds[a]),
            "data_n": int(sel.sum()), "data_mean": float(rs[sel].mean()) if sel.any() else float("nan"),
            "pred_mean": float(samples[:, a].mean()),
            "state_sd": float(samples[:, a].mean(-1).std()),
            "sample_sd": float(samples[:, a].std(-1).mean()),
            # 直前に引いた腕ごとの予測の平均（状態への引きずられ方。-1 は開始時）
            "pred_by_last_arm": {int(b): float(samples[last_arm == b, a].mean()) for b in np.unique(last_arm)},
        })

    rules = {"planner": _rule_stats(planner, env)}
    m = samples.shape[-1]
    for kk in MEAN_KS:
        if kk > m:
            continue
        g = samples[..., : (m // kk) * kk].reshape(*samples.shape[:2], m // kk, kk).mean(-1)  # (S, A, G)
        rules[f"mean@{kk}"] = _rule_stats(g.argmax(1), env)
    rules["mean@all"] = _rule_stats(samples.mean(-1).argmax(1), env)
    data_means = np.array([r["data_mean"] for r in per_arm])
    rules["data"] = _rule_stats(np.array([np.nanargmax(data_means)]), env)

    out = {"seed": seed, "data": data, "time_s": round(elapsed, 1), "per_arm": per_arm, "rules": rules}
    if data == "loop":
        n_rand = int(config.random_episodes) * eval_env.length
        own = arms[n_rand:]
        last = own[-3 * eval_env.length:]
        out["train_pulls"] = {"own": _rule_stats(own, env), "last_300": _rule_stats(last, env),
                              "streak": _streak_stats(arms[n_rand:], rs[n_rand:], int(np.argmax(env.stds)),
                                                      eval_env.length)}
    return out


def _print(res: dict) -> None:
    print(f"\n== data {res['data']}  seed {res['seed']}（学習 {res['time_s']}s）")
    cols = ["arm", "mu", "sigma", "data_n", "data_mean", "pred_mean", "state_sd", "sample_sd"]
    print("  " + " ".join(f"{c:>10s}" for c in cols))
    for r in res["per_arm"]:
        print("  " + " ".join(f"{r[c]:>10.3f}" if isinstance(r[c], float) else f"{r[c]:>10d}" for c in cols))
    print(f"  {'選び方':<12s} {'最良':>6s} {'高ノイズ':>8s} {'regret/回':>9s}  腕の割合")
    for name, s in res["rules"].items():
        print(f"  {name:<12s} {s['best']:>6.3f} {s['noisy']:>8.3f} {s['regret_per_pull']:>9.3f}  "
              + " ".join(f"{x:.2f}" for x in s["arm_frac"]))
    for name, s in res.get("train_pulls", {}).items():
        if name == "streak":
            print("  学習中の高ノイズの腕の連続: " + ", ".join(f"{k} {v:.3g}" for k, v in s.items()))
            continue
        print(f"  学習中({name}) 最良 {s['best']:.3f} 高ノイズ {s['noisy']:.3f} regret/回 {s['regret_per_pull']:.3f}")


def summarize(results: list[dict]) -> dict:
    out: dict = {}
    for data in sorted({r["data"] for r in results}):
        rs = [r for r in results if r["data"] == data]
        rules = {}
        for name in rs[0]["rules"]:
            vals = np.array([[r["rules"][name][m] for m in ("best", "noisy", "regret_per_pull")] for r in rs])
            rules[name] = {"best": [float(vals[:, 0].mean()), float(vals[:, 0].std())],
                           "noisy": [float(vals[:, 1].mean()), float(vals[:, 1].std())],
                           "regret_per_pull": [float(vals[:, 2].mean()), float(vals[:, 2].std())]}
        arms = []
        for a in range(len(rs[0]["per_arm"])):
            arms.append({c: float(np.mean([r["per_arm"][a][c] for r in rs]))
                         for c in ("mu", "sigma", "data_n", "data_mean", "pred_mean", "state_sd", "sample_sd")})
        out[data] = {"rules": rules, "per_arm": arms}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", default=["uniform", "loop"], choices=["uniform", "loop"])
    p.add_argument("--episodes", type=int, default=3, help="uniform のときのエピソード数（各腕 20×本数 回）")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--keys", type=int, default=256, help="状態・腕ごとの実用項のサンプル数 M")
    p.add_argument("--states", type=int, default=100, help="評価に使う事後状態の歩数 S（開始時を足す）")
    p.add_argument("--plan-keys", type=int, default=64, help="状態ごとにプランナーを回す回数")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    overrides = _parse_set(args.set)
    out = Path(args.out) if args.out else RESULTS / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for data in args.data:
        for seed in args.seeds:
            res = probe_once(seed, data, args.episodes, overrides, args.keys, args.states, args.plan_keys)
            results.append(res)
            _print(res)
            with out.open("w") as f:  # 途中で止まっても残るよう毎回書く
                json.dump({"args": vars(args), "results": results}, f, ensure_ascii=False, indent=1)
    summ = summarize(results)
    print("\n######## 要約（seed 平均 ± 標準偏差）")
    for data, s in summ.items():
        print(f"  [{data}]")
        for name, v in s["rules"].items():
            print(f"    {name:<10s} 最良 {v['best'][0]:.3f}±{v['best'][1]:.3f}  高ノイズ {v['noisy'][0]:.3f}±{v['noisy'][1]:.3f}"
                  f"  regret/回 {v['regret_per_pull'][0]:.3f}")
    with out.open("w") as f:
        json.dump({"args": vars(args), "summary": summ, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\n結果: {out}")


if __name__ == "__main__":
    main()
