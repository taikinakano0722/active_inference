"""パラメータの情報利得：私たちの JAX 実装を、元の実装の golden と照合する。

関数の約束（README.md「JAX 側の関数の約束」）:
  jrd_gaussian(mean, var)                       (K, ..., D) → (...,)   MAX の JRD
  p2e_disagreement(mean)                        (K, ..., D) → (...,)   Plan2Explore
  opax_reward(mean, std, use_log, use_aleatoric) (K, ..., D) → (...,)  OPAX
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from . import api
from ._io import load_case


def _close(actual, expected, rtol=1e-5, atol=1e-5, msg=""):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=rtol, atol=atol, err_msg=msg)


def test_jrd_gaussian_matches_max():
    fn = api.get("jrd_gaussian")
    inp, out, _ = load_case("max_jrd")
    # 元は (n_actors, K, D)。私たちの約束は K が先頭。
    mean = jnp.swapaxes(jnp.asarray(inp["mean"]), 0, 1)
    var = jnp.swapaxes(jnp.asarray(inp["var"]), 0, 1)
    _close(fn(mean, var), out["jrd"], rtol=1e-4, atol=1e-5)


def test_jrd_gaussian_extra_batch_axes():
    fn = api.get("jrd_gaussian")
    inp, out, _ = load_case("max_jrd")
    mean = jnp.swapaxes(jnp.asarray(inp["mean"]), 0, 1)[:, None]  # (K, 1, n, D)
    var = jnp.swapaxes(jnp.asarray(inp["var"]), 0, 1)[:, None]
    _close(fn(mean, var)[0], out["jrd"], rtol=1e-4, atol=1e-5)


def test_p2e_disagreement_matches_plan2explore():
    fn = api.get("p2e_disagreement")
    inp, out, _ = load_case("p2e_disagreement")
    _close(fn(jnp.asarray(inp["predictions"])), out["reward"])


@pytest.mark.parametrize("use_log", [True, False])
@pytest.mark.parametrize("use_al", [True, False])
def test_opax_reward_matches_opax(use_log, use_al):
    fn = api.get("opax_reward")
    inp, out, _ = load_case(f"opax_reward_log{int(use_log)}_al{int(use_al)}")
    got = fn(
        jnp.asarray(inp["mean"]),
        jnp.asarray(inp["std"]),
        use_log=use_log,
        use_aleatoric=use_al,
    )
    _close(got, out["reward"], rtol=1e-4, atol=1e-5)
