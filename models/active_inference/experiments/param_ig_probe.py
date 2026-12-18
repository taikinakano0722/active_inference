"""バンディットで、深層モデルのパラメータの情報利得が「試した回数」に応じて下がるかを調べる。

EFE検証実験では、パラメータの項（bald_cat）を入れても行動がほとんど変わらなかった
（reports/2026-12-07_efe_bench_wm_learning の 3 章）。原因を次の 2 つに分ける。
  (a) 値が小さすぎて、活用項などに埋もれている
  (b) そもそも「あまり試していない行動ほど大きい」という順序になっていない

やること
  1. 腕ごとに引く回数を決めたデータ（既定 0, 5, 20, 75, 300 回。合計 400 回 = 4 エピソード）を
     スクリプトで作り、世界モデルとアンサンブル（計器）を学習する。回数と腕の対応は seed ごとにずらし、
     腕の平均 μ と回数が重ならないようにする。全腕の σ はそろえる（既定 0.5）。
  2. 学習後、開始時と、何回か引いたあとの状態から各腕を想像し、次を出す。
       param_ig   モデルのパラメータの情報利得（--estimators で選んだ推定器。既定 bald_cat ほか）
       oracle     ½ log(1 + v_n/σ²)。v_n は事前 N(0, 1) で n 回観測したあとの事後分散
       prag       報酬の予測（活用項）。腕の間の差の大きさを、param_ig と比べるため
       z_entropy  次の事後 z′ のエントロピー（変数 × log クラス数が一様。z′ が使われているか）
       member_H   計器の K 個の予測のエントロピーの平均
  3. 回数と param_ig の順位相関（Spearman）を出す。負なら「試していない腕ほど大きい」。

使い方（コンテナで）
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.param_ig_probe --seeds 0 1 2
  --set で設定を上書きできる（例: --set ensemble.units=32 train_ratio=128）。
  --grid で値の格子を回せる（例: --grid ensemble.prior_scale=0,1,3,10 ensemble.bootstrap_keep=1.0,0.5）。
  格子のときは、組ごとに seed 平均の要約（未試行の腕の値、最多の腕の値、その比、順位相関）を出す。
  結果は --out（既定 results/param_ig_probe/<日時>.json）。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from active_inference.agent import get_posterior_state
from active_inference.config import make_config
from active_inference.efe.core import EFESettings, ensemble_input, imagine_step
from active_inference.efe.param_ig import param_ig_from_prediction
from active_inference.train import make_env, train

RESULTS = Path(__file__).resolve().parents[1] / "results" / "param_ig_probe"


def _schedule(counts_by_arm: list[int], rng) -> list[int]:
    arms = [a for a, n in enumerate(counts_by_arm) for _ in range(n)]
    rng.shuffle(arms)
    return arms


def _patch_scripted_policy(schedule: list[int], k: int) -> None:
    """train の 1 周目が使うスクリプトの方策を、決めた順に腕を引く方策に差し替える。"""
    import active_inference.analytic.scripted as scripted

    queue = list(schedule)

    def make(env, seed=0):
        def policy(carry, obs):
            a = queue.pop(0) if queue else 0
            onehot = np.zeros(k, np.float32)
            onehot[a] = 1.0
            return carry, {"action": onehot}, {}

        return policy

    scripted.make_scripted_policy = make


def _spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def probe_once(seed: int, counts: list[int], sigma: float, estimators: list[str], overrides: dict, n_keys: int) -> dict:
    k = len(counts)
    counts_by_arm = list(np.roll(counts, seed))  # seed ごとに回数と腕の対応をずらす
    total = sum(counts)
    if total % 100:
        raise ValueError("回数の合計は 100 の倍数にしてください（1 エピソード 100 回）。")
    cfg = {
        "seed": seed, "n_rounds": 1, "random_episodes": total // 100,
        "run": {"pretrain": "scripted", "eval_episodes": 0},
        "env": {"bandit": {"stds": [sigma] * k}},
    }
    _deep_update(cfg, overrides)
    config = make_config("bandit", "terms_param", **cfg)
    env = make_env(config)
    _patch_scripted_policy(_schedule(counts_by_arm, np.random.default_rng(seed)), k)
    t0 = time.time()
    agent = train(env, config)
    elapsed = time.time() - t0

    settings = EFESettings.from_config(config)
    key = jax.random.PRNGKey(seed + 2024)
    rng = np.random.default_rng(seed + 2024)
    zero = jnp.zeros(k)
    state = get_posterior_state(agent, agent.rssm.initial(), zero, {"value": jnp.zeros(1)}, key, is_first=True)
    states = [state]
    for t in range(10):  # よく引いた腕を何回か引いたあとの状態も見る
        a = int(np.argmax(counts_by_arm))
        r = env.means[a] + sigma * rng.standard_normal()
        state = get_posterior_state(agent, state, zero.at[a].set(1.0), {"value": jnp.asarray([r], jnp.float32)},
                                    jax.random.fold_in(key, 100 + t), is_first=False)
    states.append(state)

    per_arm = []
    for a in range(k):
        action = zero.at[a].set(1.0)
        row = {"arm": a, "count": int(counts_by_arm[a]), "mu": float(env.means[a])}
        n = counts_by_arm[a]
        v = 1.0 / (1.0 + n / sigma**2)
        row["oracle"] = 0.5 * math.log1p(v / sigma**2)
        vals = {e: [] for e in estimators}
        prag, z_ent, member_h = [], [], []
        for i, st in enumerate(states):
            keys = jax.random.split(jax.random.fold_in(key, 1000 * i + a), n_keys)
            terms = jax.vmap(lambda kk: imagine_step(agent, st, action, settings, kk)[1])(keys)
            prag.append(float(np.mean(terms.prag)))
            x = ensemble_input(agent.rssm, st, action, agent.ensemble.inputs)
            pred = agent.ensemble.predict(x, key)
            for e in estimators:
                vals[e].append(float(param_ig_from_prediction(e, pred, key, bald_samples=256)))
            logp = jax.nn.log_softmax(pred["logits"], -1)
            member_h.append(float(jnp.mean(jnp.sum(-jnp.exp(logp) * logp, axis=(-1, -2)))))
            # 実際に引いたときの次の事後 z′ のエントロピー（観測 r は真の分布から 1 つ）
            r = env.means[a] + sigma * rng.standard_normal()
            _, _, post = agent.rssm.posterior(st, action, agent.encoder({"value": jnp.asarray([r], jnp.float32)}), key)
            z_ent.append(float(post.entropy()))
        row.update({e: float(np.mean(v)) for e, v in vals.items()})
        row.update(prag=float(np.mean(prag)), z_entropy=float(np.mean(z_ent)), member_H=float(np.mean(member_h)))
        per_arm.append(row)

    counts_arr = np.array([r["count"] for r in per_arm])
    summary = {e: _spearman(counts_arr, [r[e] for r in per_arm]) for e in estimators}
    summary["prag_range"] = float(np.ptp([r["prag"] for r in per_arm]))
    for e in estimators:
        summary[f"{e}_range"] = float(np.ptp([r[e] for r in per_arm]))
    summary["oracle_range"] = float(np.ptp([r["oracle"] for r in per_arm]))
    s, c = agent.rssm.stoch_dim, agent.rssm.stoch_classes
    return {"seed": seed, "time_s": round(elapsed, 1), "z_entropy_max": s * math.log(c),
            "per_arm": per_arm, "spearman_count": summary}


def _deep_update(d: dict, u: dict) -> None:
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v


def _parse_set(items: list[str]) -> dict:
    out: dict = {}
    for item in items:
        key, value = item.split("=", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def _grid(items: list[str]) -> list[dict]:
    """["a.b=1,2", "c=x,y"] → 直積の上書き辞書のリスト。"""
    import itertools

    axes = []
    for item in items:
        key, values = item.split("=", 1)
        axes.append([f"{key}={v}" for v in values.split(",")])
    return [_parse_set(list(combo)) | {"_label": " ".join(combo)} for combo in itertools.product(*axes)] or [{"_label": ""}]


def summarize(results: list[dict], estimators: list[str]) -> dict:
    """seed をまたいだ要約。未試行（回数最少）と最多の腕の値、その比、順位相関の平均。"""
    out = {}
    for e in [*estimators, "oracle"]:
        lo = [min(r["per_arm"], key=lambda x: x["count"])[e] for r in results]
        hi = [max(r["per_arm"], key=lambda x: x["count"])[e] for r in results]
        out[e] = {"untried": float(np.mean(lo)), "most": float(np.mean(hi)),
                  "ratio": float(np.mean(lo) / max(np.mean(hi), 1e-12))}
        if e != "oracle":
            out[e]["spearman"] = float(np.nanmean([r["spearman_count"][e] for r in results]))
    out["prag_range"] = float(np.mean([r["spearman_count"]["prag_range"] for r in results]))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--counts", type=int, nargs="+", default=[0, 5, 20, 75, 300])
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--estimators", nargs="+", default=["bald_cat", "bald_cat_mc", "p2e"])
    p.add_argument("--keys", type=int, default=16)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--grid", nargs="*", default=[], help="key=v1,v2 ...（直積を回す）")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    overrides = _parse_set(args.set)
    out = Path(args.out) if args.out else RESULTS / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    for cell in _grid(args.grid):
        label = cell.pop("_label")
        cell_over = json.loads(json.dumps(overrides))
        _deep_update(cell_over, cell)
        if label:
            print(f"\n######## {label}")
        results = _run_seeds(args, cell_over)
        summ = summarize(results, args.estimators)
        cells.append({"label": label, "overrides": cell_over, "summary": summ, "results": results})
        print("  要約（seed 平均）: " + "; ".join(
            f"{e} 未試行 {v['untried']:.4g} / 最多 {v['most']:.4g} = {v['ratio']:.3g} 倍"
            + (f", ρ {v['spearman']:+.2f}" if "spearman" in v else "")
            for e, v in summ.items() if isinstance(v, dict)))
    with out.open("w") as f:
        json.dump({"args": vars(args), "cells": cells, "results": cells[0]["results"] if len(cells) == 1 else []},
                  f, ensure_ascii=False, indent=1)
    print(f"\n結果: {out}")


def _run_seeds(args, overrides: dict) -> list[dict]:
    results = []
    for seed in args.seeds:
        res = probe_once(seed, args.counts, args.sigma, args.estimators, overrides, args.keys)
        results.append(res)
        print(f"\n== seed {seed}（学習 {res['time_s']}s、z の一様エントロピー {res['z_entropy_max']:.2f}）")
        cols = ["count", "mu", "oracle", *args.estimators, "prag", "z_entropy", "member_H"]
        print("  " + " ".join(f"{c:>11s}" for c in cols))
        for r in sorted(res["per_arm"], key=lambda r: r["count"]):
            print("  " + " ".join(f"{r[c]:>11.4g}" if isinstance(r[c], float) else f"{r[c]:>11d}" for c in cols))
        sm = res["spearman_count"]
        print("  回数との順位相関（−1 が理想）: " + ", ".join(f"{e} {sm[e]:+.2f}" for e in args.estimators))
        print("  腕の間の幅: " + ", ".join(f"{e} {sm[e + '_range']:.4g}" for e in args.estimators)
              + f", oracle {sm['oracle_range']:.3g}, prag {sm['prag_range']:.3g}")
    return results


if __name__ == "__main__":
    main()
