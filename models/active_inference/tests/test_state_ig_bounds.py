"""状態の情報利得の InfoNCE 下界と LOO 上界（efe/state_ig.mi_bounds）。実験計画.md の A4-1。

線形ガウス z ~ N(0, σ_s² I)、o = z + ε、ε ~ N(0, σ_o² I) では I(z; o) = (D/2) log(1 + σ_s²/σ_o²) と解析的に決まる。
InfoNCE ≤ 正解 ≤ LOO が（乱数キーの平均で）成り立つことと、InfoNCE が ln M を超えないことを確かめる。
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.components.heads import LearnedGauss
from active_inference.config import make_config
from active_inference.efe import EFESettings, evaluate_sequences_terms
from active_inference.efe.state_ig import kl_mc, mi_bounds


class _Rssm:
    """feature は z そのもの。h' は使わない。"""

    def feature(self, state):
        return state["stoch"]


class _Dec:
    def __init__(self, sigma_o: float):
        self.sigma_o = sigma_o

    def __call__(self, feat):
        return {"y": LearnedGauss(feat, jnp.full_like(feat, self.sigma_o))}


def _bounds(sigma_s, sigma_o, dim, m, n_keys=64):
    prior = distrax.MultivariateNormalDiag(jnp.zeros(dim), jnp.full(dim, sigma_s))
    keys = jax.random.split(jax.random.PRNGKey(0), n_keys)
    f = jax.jit(jax.vmap(lambda k: mi_bounds(_Rssm(), _Dec(sigma_o), jnp.zeros(1), prior, k, m)))
    nce, loo = f(keys)
    return float(jnp.mean(nce)), float(jnp.mean(loo))


@pytest.mark.parametrize("sigma_s,sigma_o,dim", [(1.0, 0.3, 1), (1.0, 1.0, 1), (0.5, 1.0, 2)])
def test_bounds_sandwich_linear_gauss(sigma_s, sigma_o, dim):
    true = 0.5 * dim * math.log1p(sigma_s**2 / sigma_o**2)
    nce, loo = _bounds(sigma_s, sigma_o, dim, m=64)
    assert nce <= true + 0.02
    assert loo >= true - 0.02
    # M=64 なら、この範囲の真値では両方とも正解のそばにある
    assert abs(nce - true) < 0.25 and abs(loo - true) < 0.35


def test_infonce_saturates_at_log_m():
    # 真値 ½ log(1 + 100²) ≈ 4.6 > ln 8 ≈ 2.08
    nce, loo = _bounds(1.0, 0.01, 1, m=8)
    assert nce <= math.log(8) + 1e-4
    assert loo > math.log(8)


def test_zero_information_gives_near_zero():
    # σ_s が σ_o よりずっと小さいと、観測は z についてほぼ何も言わない
    nce, loo = _bounds(1e-3, 1.0, 1, m=32)
    assert abs(nce) < 0.02 and abs(loo) < 0.05


def test_same_samples_as_kl_mc():
    """同じ key なら kl_mc と同じ (z, o) を使う。z の事後が厳密なら kl_mc も上下界の間に入る。"""
    sigma_s, sigma_o, m = 1.0, 0.5, 64
    prior = distrax.MultivariateNormalDiag(jnp.zeros(1), jnp.full(1, sigma_s))
    post_var = 1.0 / (1.0 / sigma_s**2 + 1.0 / sigma_o**2)

    class _Enc:
        def __call__(self, obs):
            return obs["y"]

    class _RssmPost(_Rssm):
        def posterior_from_embed(self, deter, embed):
            mean = post_var / sigma_o**2 * embed
            return distrax.MultivariateNormalDiag(mean, jnp.full(1, math.sqrt(post_var)))

    dec = _Dec(sigma_o)
    dec.to_obs = lambda values: values
    keys = jax.random.split(jax.random.PRNGKey(1), 64)
    kl = jax.vmap(lambda k: kl_mc(_RssmPost(), _Enc(), dec, jnp.zeros(1), prior, k, m))(keys)
    nce, loo = jax.vmap(lambda k: mi_bounds(_RssmPost(), dec, jnp.zeros(1), prior, k, m))(keys)
    true = 0.5 * math.log1p(sigma_s**2 / sigma_o**2)
    assert abs(float(jnp.mean(kl)) - true) < 0.05
    assert float(jnp.mean(nce)) <= float(jnp.mean(kl)) + 0.02 <= float(jnp.mean(loo)) + 0.04


@pytest.mark.parametrize("mode", ["infonce", "loo"])
def test_modes_run_in_rollout(mode):
    from active_inference.agent import Agent
    from active_inference.envs.point1d import Point1DEnv
    from active_inference.planners.candidate import sample_action_sequences

    cfg = make_config("tiny", efe_mode=mode)
    env = Point1DEnv(discrete=True, max_steps=10, seed=0)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    seqs = sample_action_sequences(env.act_space, cfg.horizon, cfg.candidate_count, jax.random.PRNGKey(1))
    terms = evaluate_sequences_terms(agent, agent.rssm.initial(), seqs, cfg, jax.random.PRNGKey(2))
    assert np.all(np.isfinite(np.asarray(terms.state_ig)))
    assert EFESettings.from_config(cfg).state_ig == mode


def test_shared_gauss_head_learns_one_std():
    """obs_head.vector=shared_gauss: σ は特徴に依らず、学習で動く（実験計画.md の A4-2）。"""
    from active_inference.train import make_env, train

    cfg = make_config("tmaze", "tiny", **{"obs_head.vector": "shared_gauss", "obs_head.max_std": 5.0,
                                          "n_rounds": 2, "random_episodes": 20, "collect_episodes": 2,
                                          "train_ratio": 64.0})
    env = make_env(cfg)
    agent = train(env, cfg)
    dec = agent.obs_decoder
    assert set(dec.shared_std) == {"position", "y"}
    assert abs(float(dec.shared_std["y"])) > 1e-4
    feat_dim = agent.rssm.feature(agent.rssm.initial()).shape[0]
    stds = [np.asarray(dec(jax.random.normal(jax.random.PRNGKey(i), (feat_dim,)))["y"]._std) for i in range(3)]
    np.testing.assert_allclose(stds[0], stds[1])
    np.testing.assert_allclose(stds[0], stds[2])
