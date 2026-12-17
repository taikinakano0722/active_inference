"""DreamerV3 の部品：私たちの JAX 実装を golden と照合する。

関数の約束（README.md「JAX 側の関数の約束」）:
  unimix_logits(logits, unimix)     (..., C) → (..., C)  一様分布を混ぜた確率の対数
  symlog(x), symexp(x)
  twohot_bins(n)                    → (n,)   DreamerV3 の symexp_twohot と同じ bins
  twohot_target(x, bins)            (...,) → (..., n)  隣り合う 2 つの bin への重み
  twohot_mean(logits, bins)         (..., n) → (...,)
  lambda_return(last, term, rew, val, boot, disc, lam)  (B, T) → (B, T-1)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import api
from ._io import load_case


def _close(actual, expected, rtol=1e-5, atol=1e-5, msg=""):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=rtol, atol=atol, err_msg=msg)


@pytest.mark.parametrize("unimix", [0.0, 0.01, 0.1])
def test_unimix_logits(unimix):
    fn = api.get("unimix_logits")
    inp, out, _ = load_case("dreamerv3_unimix")
    tag = f"u{int(unimix * 100):02d}"
    lp = fn(jnp.asarray(inp["logits_p"]), unimix)
    lq = fn(jnp.asarray(inp["logits_q"]), unimix)
    # 元の Categorical は unimix=0 のとき生のロジットを残す。比べるのは正規化した対数確率。
    _close(jax.nn.log_softmax(lp), jax.nn.log_softmax(out[f"logits_{tag}"]), msg="logits")
    logp, logq = jax.nn.log_softmax(lp), jax.nn.log_softmax(lq)
    p = jnp.exp(logp)
    _close(-(p * logp).sum(-1), out[f"entropy_{tag}"], msg="entropy")
    _close((p * (logp - logq)).sum(-1), out[f"kl_{tag}"], msg="kl")
    _close((logp * inp["events"]).sum(-1), out[f"logp_{tag}"], msg="logp")


def test_symlog_symexp():
    symlog, symexp = api.get("symlog"), api.get("symexp")
    inp, out, _ = load_case("dreamerv3_symlog")
    y = symlog(jnp.asarray(inp["x"]))
    _close(y, out["symlog"], rtol=1e-6, atol=1e-6)
    _close(symexp(y), out["symexp_of_symlog"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n", [255, 8, 7])
def test_twohot(n):
    bins_fn = api.get("twohot_bins")
    target_fn = api.get("twohot_target")
    mean_fn = api.get("twohot_mean")
    inp, out, _ = load_case(f"dreamerv3_twohot_n{n}")
    bins = bins_fn(n)
    _close(bins, out["bins"], rtol=1e-5, atol=0.0, msg="bins")  # GPU の expm1 は CPU と 2e-6 程度ずれる
    logits = jnp.asarray(inp["logits"])
    log_pred = jax.nn.log_softmax(logits, -1)
    for t_idx, t in enumerate(inp["targets"]):
        weights = target_fn(jnp.full((logits.shape[0],), t, jnp.float32), bins)
        _close(weights.sum(-1), 1.0, atol=1e-6, msg="重みの和")
        loss = -(weights * log_pred).sum(-1)
        _close(loss, out["loss"][t_idx], rtol=1e-5, atol=1e-5, msg=f"loss target={t}")
    # pred は最大 ±4.8e8 の bins の重み付き和で桁落ちするので、誤差は bins の大きさに比例させて見る。
    pred_atol = 1e-6 * float(np.abs(out["bins"]).max())
    _close(mean_fn(logits, bins), out["pred"], rtol=1e-5, atol=pred_atol, msg="pred")


def test_lambda_return():
    fn = api.get("lambda_return")
    inp, out, meta = load_case("dreamerv3_lambda_return")
    args = [jnp.asarray(inp[k]) for k in ("last", "term", "rew", "val", "boot")]
    disc, lam = float(meta["disc"]), float(meta["lam"])
    _close(fn(*args, disc, lam), out["ret"], msg="lam")
    _close(fn(*args, disc, 0.0), out["ret_lam0"], msg="lam=0")
