"""状態の情報利得と、論文ごとの EFE の組み立て：私たちの JAX 実装を golden と照合する。

関数の約束（README.md「JAX 側の関数の約束」）:
  gaussian_kl(post_mean, post_std, prior_mean, prior_std)   (..., D) → (...,)   LBS
  categorical_kl(post_logits, prior_logits)                 (..., S, C) → (...,)
  fountas2020_terms(log_pref, ps1_logvar, qs1_logvar, po_theta, po_s)
      先頭の軸 S（サンプル）で平均し、{"G", "term0", "term1", "term2"} を返す。
  fountas2020_dsprites_log_pref(o)                          (B, 3, 64, W) → (B,)
  daif_efe_terms(predicted_obs, preferred_obs, prior, posterior, pref_std, use_logprob)
      prior / posterior は {"mean", "std"} か {"logits"}。{"extrinsic", "epistemic", "loss"} を返す。
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from . import api
from ._io import load_case


def _close(actual, expected, rtol=1e-5, atol=1e-5, msg=""):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=rtol, atol=atol, err_msg=msg)


def _j(d):
    return {k: jnp.asarray(v) for k, v in d.items()}


def test_gaussian_kl_matches_lbs():
    fn = api.get("gaussian_kl")
    inp, out, _ = load_case("lbs_curiosity")
    i = _j(inp)
    _close(fn(i["post_mean"], i["post_std"], i["prior_mean"], i["prior_std"]), out["curiosity"])


def test_categorical_kl_matches_daif():
    fn = api.get("categorical_kl")
    inp, out, _ = load_case("daif_efe_categorical")
    got = fn(jnp.log(jnp.asarray(inp["post_probs"])), jnp.log(jnp.asarray(inp["prior_probs"])))
    _close(got, out["epistemic"], rtol=1e-4, atol=1e-5)


def test_fountas2020_terms():
    fn = api.get("fountas2020_terms")
    inp, out, _ = load_case("fountas2020_terms")
    i = _j(inp)
    got = fn(i["log_pref"], i["ps1_logvar"], i["qs1_logvar"], i["po_theta"], i["po_s"])
    for key in ("G", "term0", "term1", "term2"):
        _close(got[key], out[key], rtol=1e-4, atol=1e-3, msg=key)


def test_fountas2020_dsprites_log_pref():
    fn = api.get("fountas2020_dsprites_log_pref")
    inp, out, _ = load_case("fountas2020_dsprites_log_pref")
    _close(fn(jnp.asarray(inp["o"])), out["log_pref"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("use_logprob", [False, True])
def test_daif_efe_terms_normal(use_logprob):
    fn = api.get("daif_efe_terms")
    inp, out, meta = load_case(f"daif_efe_normal_logprob{int(use_logprob)}")
    i = _j(inp)
    got = fn(
        i["predicted_obs"],
        i["preferred_obs"],
        prior={"mean": i["prior_mean"], "std": i["prior_std"]},
        posterior={"mean": i["post_mean"], "std": i["post_std"]},
        pref_std=float(meta["pref_std"]),
        use_logprob=use_logprob,
    )
    for key in ("extrinsic", "epistemic", "loss"):
        _close(got[key], out[key], rtol=1e-4, atol=1e-2, msg=key)


def test_daif_efe_terms_categorical():
    fn = api.get("daif_efe_terms")
    inp, out, meta = load_case("daif_efe_categorical")
    i = _j(inp)
    got = fn(
        i["predicted_obs"],
        i["preferred_obs"],
        prior={"logits": jnp.log(i["prior_probs"])},
        posterior={"logits": jnp.log(i["post_probs"])},
        pref_std=float(meta["pref_std"]),
        use_logprob=False,
    )
    for key in ("extrinsic", "epistemic", "loss"):
        _close(got[key], out[key], rtol=1e-4, atol=1e-2, msg=key)
