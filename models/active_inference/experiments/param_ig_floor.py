"""ランダムな事前関数を入れたときの、パラメータ情報利得の「下限」がどこから来るかを切り分ける。

報告 2026-12-08_summary の 5.7 節では、事前関数（β = 10）を入れると、一度試した腕の
bald_cat が回数で下がらない下限（約 0.015）に留まった。下限の出どころを 2 つに分けて測る。

  (A) 定数のずれ   メンバー k の予測が、その腕のデータ全体で一様にずれている部分
                    （出力層のバイアスで吸収できるはず。事前関数の中心化が効くのはこちら）
  (B) 入力による変化 同じ腕でも h, z によってずれ方が変わる部分
                    （f_k が β p_k(x) の形を追いきれていない。中心化では消えない）

やること（param_ig_probe と同じバンディットと、腕ごとの回数を決めたデータ）
  1. 学習に使ったリプレイバッファから、学習と同じ形（seq_len の区間、区間の先頭でリセット）で
     系列を引き、計器の入力 x = (h, z, a) を作る。腕ごとに集める。
  2. 各 x で、メンバーの対数確率 ℓ_k(x)（unimix 後、log_softmax）を出し、メンバー平均からの
     ずれ d_k(x) = ℓ_k(x) − mean_j ℓ_j(x) を作る。腕 a のデータ X_a の上で
       d_k(x) = c_k^a + e_k(x)、 c_k^a = mean_{x∈X_a} d_k(x)
     に分ける。エネルギー（K と x で平均した二乗和）は ||d||² = ||c||² + ||e||² と厳密に分かれる。
  3. bald_cat を 4 通りで出し、X_a で平均する。
       full      そのまま（学習データ上の値。下限そのもの）
       no_const  ℓ̄ + e（腕ごとの定数のずれを消したら残る値。中心化の効果の上限）
       no_glob   ℓ̄ + d − c^全体（データ全体の定数だけを消す。事前関数の中心化に相当）
       const     ℓ̄ + c（定数のずれだけの値）
  4. 生のロジット（クラス方向に中心化してから）で、β p_k のメンバー間のずれのうち、
     f_k が打ち消せずに残った割合を、定数の部分と入力による部分に分けて出す。
       残る割合 = ||(f+βp) のずれ||² / ||βp のずれ||²
  5. 同じ入力 x の上の「正しいベイズ推論」の基準（neural-linear）。報酬を x の線形関数
     r = wᵀx + ε（ε ~ N(0, σ²)、w ~ N(0, s² I)）とみてベイズ線形回帰を解き、
       nl = ½ log(1 + xᵀ Σ_n x / σ²)、 Σ_n = (I/s² + Σ_a (n_a/|X_a|) X_aᵀ X_a / σ²)⁻¹
     を出す。Σ_n は報酬の値に依らず、入力と回数だけで決まる。n_a は腕 a の本当の観測回数で、
     復元抽出で引いた X_a の重みを n_a に合わせる。s² は事前の予測分散 s²·E||x||² が 1
     （oracle の事前 N(0, 1)）になるように決める。表現 x を腕の one-hot にすると oracle と一致する
     （nl_onehot、検算）。計器と同じ表現・同じ回数のまま、事後分布が正しく縮んだ場合の値。

使い方（コンテナで）
  CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.param_ig_floor --seeds 0 1 2 \
      --grid ensemble.prior_scale=0,10
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import active_inference.train as train_mod
from active_inference.agent import _actions_to_array, _world_model_forward, get_posterior_state
from active_inference.components.latent import unimix_logits
from active_inference.config import make_config
from active_inference.efe.core import ensemble_input
from active_inference.efe.param_ig import bald_categorical_factorized
from active_inference.experiments.param_ig_probe import (
    _deep_update,
    _grid,
    _parse_set,
    _patch_scripted_policy,
    _schedule,
)
from active_inference.train import batch_to_jax, make_env

RESULTS = Path(__file__).resolve().parents[1] / "results" / "param_ig_floor"

_CAPTURED: dict = {}


def _capture_buffers() -> None:
    """train が作るリプレイバッファを横取りして、学習後に読めるようにする。"""
    for name in ("ReplayBuffer", "StreamReplayBuffer"):
        base = getattr(train_mod, name)
        if getattr(base, "_captured", False):
            continue

        class Cap(base):  # type: ignore[misc, valid-type]
            _captured = True

            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                _CAPTURED["buffer"] = self

        Cap.__name__ = name
        setattr(train_mod, name, Cap)


def _data_inputs(agent, config, buffer, n_batches: int, rng, key):
    """学習と同じ形で系列を引き、(x, arm) を返す。x: (N, F)、arm: (N,)。"""
    # 使うのは outs だけ。n_data は ensemble.anchor の損失の係数にしか効かないので 1 でよい。
    fwd = eqx.filter_jit(
        lambda ag, b, k: _world_model_forward(
            ag, b["obs"], b["act"], b["rew"], b["reset"], config, k, b.get("sid"), None, jnp.float32(1.0)
        )[2]
    )
    xs, arms = [], []
    for i in range(n_batches):
        b = batch_to_jax(buffer.sample_paths(config.batch_size, config.seq_len, rng))
        outs = fwd(agent, b, jax.random.fold_in(key, i))
        actions = _actions_to_array(b["act"], agent.act_space)
        prev = {"deter": outs["deter"][:, :-1], "stoch": outs["stoch"][:, :-1]}
        x = jax.vmap(jax.vmap(lambda st, a: ensemble_input(agent.rssm, st, a, agent.ensemble.inputs)))(prev, actions[:, 1:])
        valid = ~np.asarray(b["reset"][:, 1:], bool)
        xs.append(np.asarray(x)[valid])
        arms.append(np.asarray(jnp.argmax(actions[:, 1:], -1))[valid])
    return np.concatenate(xs), np.concatenate(arms)


@eqx.filter_jit
def _member_parts(ens, x):
    """(N, F) → f: (N, K, S, C)、βp: (N, K, S, C)（生のロジット）、ℓ: (N, K, S, C)（予測の対数確率）。"""
    def one(xi):
        f = eqx.filter_vmap(lambda m: m(xi))(ens.members)
        if ens.priors is None:
            p = jnp.zeros_like(f)
        else:
            p = ens.prior_scale * eqx.filter_vmap(lambda m: m(xi))(jax.lax.stop_gradient(ens.priors))
        k = f.shape[0]
        shape = (k, ens.stoch_dim, ens.classes)
        f, p = f.reshape(shape), p.reshape(shape)
        logp = jax.nn.log_softmax(unimix_logits(f + p, ens.unimix), -1)
        return f, p, logp

    return jax.vmap(one)(x)


def _energy(v):
    """メンバーとクラス・変数の二乗和を K で割る（x の軸があれば x でも平均）。"""
    k = v.shape[-3]
    return float(np.sum(np.square(v)) / k / (v.size // (k * v.shape[-2] * v.shape[-1])))


def _cdev(v):
    """クラス方向に中心化し（softmax の不定性を消す）、メンバー平均からのずれにする。"""
    v = v - v.mean(-1, keepdims=True)
    return v - v.mean(-3, keepdims=True)


def _neural_linear(x, arm, counts_by_arm, sigma, queries):
    """入力 x の上のベイズ線形回帰の情報利得。queries: {名前: (M, F)} → {名前: (M,)}。"""
    x = np.asarray(x, np.float64)
    s2 = 1.0 / float(np.mean(np.sum(x**2, -1)))
    prec = np.eye(x.shape[1]) / s2
    for a, n in enumerate(counts_by_arm):
        xa = x[arm == a]
        if len(xa) and n:
            prec += (n / len(xa)) * xa.T @ xa / sigma**2
    cov = np.linalg.inv(prec)
    return {k: 0.5 * np.log1p(np.einsum("mf,fg,mg->m", q, cov, q) / sigma**2)
            for k, q in ((k, np.asarray(q, np.float64)) for k, q in queries.items())}


def _bald(logp) -> float:
    return float(jnp.mean(jax.vmap(bald_categorical_factorized)(jnp.asarray(logp))))


def floor_once(seed: int, counts: list[int], sigma: float, overrides: dict, n_batches: int) -> dict:
    k = len(counts)
    counts_by_arm = list(np.roll(counts, seed))
    total = sum(counts)
    cfg = {
        "seed": seed, "n_rounds": 1, "random_episodes": total // 100,
        "run": {"pretrain": "scripted", "eval_episodes": 0},
        "env": {"bandit": {"stds": [sigma] * k}},
    }
    _deep_update(cfg, overrides)
    config = make_config("bandit", "terms_param", **cfg)
    env = make_env(config)
    _patch_scripted_policy(_schedule(counts_by_arm, np.random.default_rng(seed)), k)
    _capture_buffers()
    t0 = time.time()
    agent = train_mod.train(env, config)
    elapsed = time.time() - t0
    buffer = _CAPTURED["buffer"]

    key = jax.random.PRNGKey(seed + 2024)
    rng = np.random.default_rng(seed + 2024)
    x, arm = _data_inputs(agent, config, buffer, n_batches, rng, key)
    f, p, logp = (np.asarray(v) for v in _member_parts(agent.ensemble, jnp.asarray(x)))

    d = logp - logp.mean(1, keepdims=True)  # (N, K, S, C)
    c_glob = d.mean(0)  # データ全体の定数のずれ
    raw_dev = _cdev(f + p)
    prior_dev = _cdev(p)

    zero = jnp.zeros(k)
    start = get_posterior_state(agent, agent.rssm.initial(), zero, {"value": jnp.zeros(1)}, key, is_first=True)

    starts = np.stack([np.asarray(ensemble_input(agent.rssm, start, zero.at[a].set(1.0), agent.ensemble.inputs))
                       for a in range(k)])
    nl = _neural_linear(x, arm, counts_by_arm, sigma, {"data": x, "start": starts})
    nl1 = _neural_linear(np.eye(k)[arm], arm, counts_by_arm, sigma, {"q": np.eye(k)})["q"]

    per_arm = []
    for a in range(k):
        n = int(counts_by_arm[a])
        row = {"arm": a, "count": n, "oracle": 0.5 * math.log1p(1.0 / (1.0 + n / sigma**2) / sigma**2)}
        pred = agent.ensemble.predict(ensemble_input(agent.rssm, start, zero.at[a].set(1.0), agent.ensemble.inputs))
        row["bald_start"] = float(bald_categorical_factorized(pred["logits"]))
        row["nl_onehot"] = float(nl1[a])
        row["nl_start"] = float(nl["start"][a])
        sel = arm == a
        if sel.any():
            row["nl_data"] = float(nl["data"][sel].mean())
        row["n_data"] = int(sel.sum())
        if row["n_data"] >= 2:
            la, da = logp[sel], d[sel]
            mean_a = la.mean(1, keepdims=True)
            c_a = da.mean(0)
            e_a = da - c_a
            row.update(
                E_total=_energy(da), E_const=_energy(c_a), E_var=_energy(e_a),
                bald_full=_bald(la),
                bald_no_const=_bald(mean_a + e_a),
                bald_no_glob=_bald(mean_a + da - c_glob),
                bald_const=_bald(mean_a + c_a),
            )
            # 生のロジットで、β p のずれのうち打ち消されずに残った割合（定数 / 入力による変化）
            rd, pd = raw_dev[sel], prior_dev[sel]
            rc, pc = rd.mean(0), pd.mean(0)
            row.update(
                P_const=_energy(pc), P_var=_energy(pd - pc),
                R_const=_energy(rc), R_var=_energy(rd - rc),
            )
        per_arm.append(row)
    return {"seed": seed, "time_s": round(elapsed, 1), "n_inputs": int(len(x)), "per_arm": per_arm}


COLS = ["count", "n_data", "oracle", "nl_onehot", "nl_start", "nl_data", "bald_start", "bald_full", "bald_no_const", "bald_no_glob", "bald_const",
        "E_const", "E_var", "P_const", "P_var", "R_const", "R_var"]


def _print(res: dict) -> None:
    print(f"\n== seed {res['seed']}（学習 {res['time_s']}s、データの入力 {res['n_inputs']} 個）")
    print("  " + " ".join(f"{c:>13s}" for c in COLS))
    for r in sorted(res["per_arm"], key=lambda r: r["count"]):
        print("  " + " ".join(
            (f"{r[c]:>13d}" if isinstance(r[c], int) else f"{r[c]:>13.4g}") if c in r else f"{'-':>13s}" for c in COLS))


def summarize(results: list[dict]) -> list[dict]:
    """回数ごとに seed 平均。"""
    rows = []
    for n in sorted({r["count"] for res in results for r in res["per_arm"]}):
        sub = [r for res in results for r in res["per_arm"] if r["count"] == n]
        row = {"count": n}
        for c in COLS[1:]:
            vals = [r[c] for r in sub if c in r]
            if vals:
                row[c] = float(np.mean(vals))
        rows.append(row)
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--counts", type=int, nargs="+", default=[0, 5, 20, 75, 300])
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--batches", type=int, default=20, help="学習データから引くバッチの数")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--grid", nargs="*", default=[])
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    overrides = _parse_set(args.set)
    out = Path(args.out) if args.out else RESULTS / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    for cell in _grid(args.grid):
        label = cell.pop("_label")
        over = json.loads(json.dumps(overrides))
        _deep_update(over, cell)
        print(f"\n######## {label}")
        results = []
        for seed in args.seeds:
            res = floor_once(seed, args.counts, args.sigma, over, args.batches)
            _print(res)
            results.append(res)
        summ = summarize(results)
        print(f"\n  要約（seed 平均）{label}")
        print("  " + " ".join(f"{c:>13s}" for c in COLS))
        for r in summ:
            print("  " + " ".join(f"{r[c]:>13.4g}" if c in r else f"{'-':>13s}" for c in COLS))
        cells.append({"label": label, "overrides": over, "summary": summ, "results": results})
    with out.open("w") as fp:
        json.dump({"args": vars(args), "cells": cells}, fp, ensure_ascii=False, indent=1)
    print(f"\n結果: {out}")


if __name__ == "__main__":
    main()
