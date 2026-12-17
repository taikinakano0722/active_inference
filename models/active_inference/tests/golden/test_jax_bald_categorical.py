"""離散潜在の BALD（bald_cat）。

参考にした論文の元実装はない（MAX の公式コードはガウスの JRD だけ）。
そのため、小さな場合を総当たりで数え上げた厳密な相互情報量を正解にする。

関数の約束:
  bald_categorical_factorized(logits)              (K, ..., S, C) → (...,)
      変数ごとの H[平均の確率] - 平均の H を S で和。同時分布の相互情報量の上界。
  bald_categorical_mc(logits, key, num_samples)    (K, ..., S, C) → (...,)
      混合分布から z を引き、logsumexp で同時分布の相互情報量を推定する（偏りなし）。
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from . import api

K, S, C = 4, 3, 3


def _logits(rng, batch=()):
    return rng.normal(scale=2.0, size=(K, *batch, S, C)).astype(np.float32)


def _probs(logits):
    p = np.exp(logits - logits.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def _entropy(p):
    return -(p * np.log(np.clip(p, 1e-30, None))).sum(-1)


def _exact_joint_mi(logits):
    """(K, S, C) の 1 件について、C^S 通りを数え上げた I(z; θ)。"""
    p = _probs(logits.astype(np.float64))  # (K, S, C)
    joint = []
    for combo in itertools.product(range(C), repeat=S):
        joint.append(np.prod(p[:, np.arange(S), combo], axis=-1))  # (K,)
    joint = np.stack(joint, -1)  # (K, C^S)
    mix = joint.mean(0)
    return _entropy(mix) - _entropy(joint).mean()


def _factorized_mi(logits):
    p = _probs(logits.astype(np.float64))  # (K, ..., S, C)
    per_factor = _entropy(p.mean(0)) - _entropy(p).mean(0)  # (..., S)
    return per_factor.sum(-1)


def test_factorized_matches_closed_form():
    fn = api.get("bald_categorical_factorized")
    rng = np.random.default_rng(10)
    logits = _logits(rng, batch=(5, 2))
    np.testing.assert_allclose(
        np.asarray(fn(jnp.asarray(logits))), _factorized_mi(logits), rtol=1e-4, atol=1e-5
    )


def test_factorized_is_upper_bound_of_joint():
    fn = api.get("bald_categorical_factorized")
    rng = np.random.default_rng(11)
    for _ in range(10):
        logits = _logits(rng)
        upper = float(fn(jnp.asarray(logits)))
        exact = _exact_joint_mi(logits)
        assert upper >= exact - 1e-5


def test_zero_when_members_agree():
    fn = api.get("bald_categorical_factorized")
    rng = np.random.default_rng(12)
    one = rng.normal(size=(1, 2, S, C)).astype(np.float32)
    logits = np.repeat(one, K, axis=0)
    np.testing.assert_allclose(np.asarray(fn(jnp.asarray(logits))), 0.0, atol=1e-6)


def test_mc_matches_exact_joint():
    fn = api.get("bald_categorical_mc")
    rng = np.random.default_rng(13)
    logits = _logits(rng, batch=(3,))
    exact = np.array([_exact_joint_mi(logits[:, i]) for i in range(3)])
    got = np.asarray(fn(jnp.asarray(logits), jax.random.PRNGKey(0), 20000))
    np.testing.assert_allclose(got, exact, atol=0.03)


def test_mc_is_jittable():
    fn = api.get("bald_categorical_mc")
    rng = np.random.default_rng(14)
    logits = jnp.asarray(_logits(rng, batch=(2,)))
    jitted = jax.jit(fn, static_argnums=(2,))
    assert jitted(logits, jax.random.PRNGKey(1), 64).shape == (2,)
