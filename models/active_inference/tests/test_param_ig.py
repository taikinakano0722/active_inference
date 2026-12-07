"""パラメータの情報利得: 解析解との照合と、計器（アンサンブル）の学習。"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from active_inference.components.ensemble import DropoutHead, EnsembleHead
from active_inference.efe.param_ig import (
    bald_categorical_factorized,
    bald_categorical_mc,
    jrd_gaussian,
    opax_reward,
    p2e_disagreement,
    param_ig_from_prediction,
)

SIGMA2 = 0.5  # 観測ノイズの分散


def _posterior_var(n, v0=2.0):
    """ガウスのバンディット: θ ~ N(m, v0)、y ~ N(θ, σ²) を n 回見たあとの事後分散。"""
    return 1.0 / (1.0 / v0 + n / SIGMA2)


def _ensemble_from_posterior(v, k=4000, seed=0):
    """事後から θ を K 個引き、各予測器を N(θ_k, σ²) とみなす（理想的なアンサンブル）。"""
    theta = np.random.default_rng(seed).normal(0.0, np.sqrt(v), size=(k, 1)).astype(np.float32)
    mean = jnp.asarray(theta)
    std = jnp.full_like(mean, np.sqrt(SIGMA2))
    return mean, std


@pytest.mark.parametrize("n", [0, 1, 2, 4, 8])
def test_estimators_match_bandit_closed_form(n):
    """次の観測の情報利得 ½ log(1 + v/σ²) と照合する。

    - JRD（Rényi 2 次）はガウスの事後で厳密に ½ log(1 + v/σ²) に近づく
    - OPAX（log, aleatoric）は Σ log(1 + σ_epi²/σ_al²) = その 2 倍
    - Plan2Explore は平均の分散 = v
    """
    v = _posterior_var(n)
    exact = 0.5 * np.log(1 + v / SIGMA2)
    mean, std = _ensemble_from_posterior(v)
    np.testing.assert_allclose(float(jrd_gaussian(mean[:, None], jnp.square(std)[:, None])[0]), exact, rtol=0.08)
    np.testing.assert_allclose(float(opax_reward(mean[:, None], std[:, None])[0]) / 2, exact, rtol=0.08)
    np.testing.assert_allclose(float(p2e_disagreement(mean[:, None])[0]), v, rtol=0.08)


def test_estimators_decrease_with_observations():
    prev = {"jrd": np.inf, "opax": np.inf, "p2e": np.inf}
    for n in range(0, 10):
        v = _posterior_var(n)
        mean, std = _ensemble_from_posterior(v, seed=1)
        cur = {
            "jrd": float(jrd_gaussian(mean[:, None], jnp.square(std)[:, None])[0]),
            "opax": float(opax_reward(mean[:, None], std[:, None])[0]),
            "p2e": float(p2e_disagreement(mean[:, None])[0]),
        }
        for k in cur:
            assert cur[k] < prev[k], (k, n, cur[k], prev[k])
        prev = cur


def test_bald_mc_agrees_with_factorized_for_single_variable():
    """変数が 1 個なら、変数ごとの BALD は同時分布の BALD と一致する。"""
    logits = jax.random.normal(jax.random.PRNGKey(0), (5, 3, 1, 4)) * 2
    fac = bald_categorical_factorized(logits)
    mc = bald_categorical_mc(logits, jax.random.PRNGKey(1), 20000)
    np.testing.assert_allclose(np.asarray(mc), np.asarray(fac), atol=0.03)


def test_dispatch_matches_direct_calls():
    key = jax.random.PRNGKey(0)
    mean = jax.random.normal(key, (4, 6))
    std = jnp.full((4, 6), 0.5)
    pred = {"mean": mean, "std": std}
    np.testing.assert_allclose(param_ig_from_prediction("jrd", pred, key), jrd_gaussian(mean, std**2), rtol=1e-6)
    np.testing.assert_allclose(param_ig_from_prediction("p2e", pred, key), p2e_disagreement(mean), rtol=1e-6)
    logits = jax.random.normal(key, (4, 3, 5))
    np.testing.assert_allclose(
        param_ig_from_prediction("bald_cat", {"logits": logits}, key),
        bald_categorical_factorized(logits),
        rtol=1e-6,
    )
    with pytest.raises(ValueError):
        param_ig_from_prediction("bald_cat", pred, key)


def _train_head(head, xs, targets, steps=300):
    opt = optax.adam(3e-3)
    state = opt.init(eqx.filter(head, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(head, state, key):
        def loss_fn(h):
            keys = jax.random.split(key, xs.shape[0])
            return jax.vmap(h.loss)(xs, targets, keys).mean()

        loss, grads = eqx.filter_value_and_grad(loss_fn)(head)
        updates, state = opt.update(grads, state, eqx.filter(head, eqx.is_inexact_array))
        return eqx.apply_updates(head, updates), state, loss

    key = jax.random.PRNGKey(0)
    for _ in range(steps):
        key, k = jax.random.split(key)
        head, state, _ = step(head, state, k)
    return head


@pytest.mark.parametrize(
    "latent,kind,cls",
    [
        ("categorical", "bald_cat", EnsembleHead),
        ("categorical", "bald_cat_mc", EnsembleHead),
        ("categorical", "mc_dropout", DropoutHead),
        ("gaussian", "jrd", EnsembleHead),
        ("gaussian", "p2e", EnsembleHead),
        ("gaussian", "opax", EnsembleHead),
        ("gaussian", "mc_dropout", DropoutHead),
    ],
)
def test_ensemble_learns_and_information_gain_drops_on_seen_inputs(latent, kind, cls):
    """学習した入力の近くでは情報利得が下がり、遠い入力では高いまま。"""
    s, c, in_dim = 3, 4, 4
    kw = dict(in_dim=in_dim, stoch_dim=s, latent=latent, classes=c, size=6, units=32, layers=2, key=jax.random.PRNGKey(3))
    head = cls(rate=0.2, **kw) if cls is DropoutHead else cls(**kw)
    rng = np.random.default_rng(0)
    xs = jnp.asarray(rng.normal(0, 0.3, size=(64, in_dim)).astype(np.float32))
    if latent == "categorical":
        # 決定的な遷移: どの入力でも同じ one-hot（に近い）事後
        target_logits = jnp.log(jax.nn.one_hot(jnp.arange(s) % c, c) * 0.97 + 0.03 / c).reshape(-1)
        targets = jnp.broadcast_to(target_logits, (64, s * c))
    else:
        targets = jnp.broadcast_to(jnp.concatenate([jnp.ones(s), jnp.full((s,), 0.1)]), (64, 2 * s))

    def ig(h, x):
        return float(param_ig_from_prediction(kind, h.predict(x, jax.random.PRNGKey(5)), jax.random.PRNGKey(6), bald_samples=512))

    seen = xs[0]
    far = jnp.full((in_dim,), 6.0)
    before = ig(head, seen)
    head = _train_head(head, xs, targets)
    after_seen = ig(head, seen)
    after_far = ig(head, far)
    if not (kind == "mc_dropout" and latent == "gaussian"):
        # MC Dropout のガウスでは、学習で予測の標準偏差が縮むぶん、Dropout による平均の
        # ばらつきが相対的に大きくなり、JRD は学習前より大きくなりうる（Dropout 率が固定のため）。
        assert after_seen < before, (before, after_seen)
    assert after_seen < after_far, (after_seen, after_far)
