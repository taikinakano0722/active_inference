"""パラメータの情報利得の同時評価（efe.param_joint）。実験計画.md の A4-4。

行動列の中で事後を縮めながら数えると、歩の値の和が列全体の同時の情報利得に一致する。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, _PartsWithAux
from active_inference.analytic.oracle import make_oracle
from active_inference.config import make_config
from active_inference.efe import EFESettings, evaluate_sequences_terms
from active_inference.efe.core import _laplace_phi, rollout_terms
from active_inference.train import make_env, make_param_source


def _cfg(param_ig, joint, horizon=4, **over):
    base = dict(n_rounds=2, random_episodes=1, collect_episodes=1, train_ratio=8.0, horizon=horizon)
    base.update(over)
    presets = ["laplace"] if param_ig == "laplace" else []
    extra = {"efe.param_ig": param_ig, "efe.param_joint": joint, "env.bandit.length": 12}
    return make_config("bandit", "tiny", "terms_param", *presets, **extra, **base)


def _laplace_parts(cfg, seed=0):
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(seed))
    aux = make_param_source(env, cfg).aux(agent)
    dim = aux["cov"].shape[0]
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)).astype(np.float32) * 0.3
    aux = {**aux, "cov": jnp.asarray(m @ m.T + 0.1 * np.eye(dim, dtype=np.float32)), "noise": jnp.float32(0.25)}
    return env, agent, _PartsWithAux(agent, aux)


def test_laplace_joint_sum_equals_logdet():
    cfg = _cfg("laplace", True)
    env, agent, parts = _laplace_parts(cfg)
    settings = EFESettings.from_config(cfg)
    acts = jax.nn.one_hot(jnp.array([3, 3, 5, 3]), env.k)
    terms = rollout_terms(parts, agent.rssm.initial(), acts, settings, jax.random.PRNGKey(1))

    # 同じ乱数で状態をたどり直し、各歩の φ を集めて ½ log det(I + Φ Σ Φᵀ / σ²) を出す
    flat = EFESettings.from_config(_cfg("laplace", False))
    state, key, phis = agent.rssm.initial(), jax.random.PRNGKey(1), []
    for a in acts:
        key, k_use = jax.random.split(key)
        phis.append(_laplace_phi(parts, state, a, flat))
        state, _ = agent.rssm.prior(state, a, k_use)
    phi = jnp.stack(phis)
    cov, noise = parts.param_aux["cov"], parts.param_aux["noise"]
    gram = np.asarray(phi @ cov @ phi.T, np.float64) / float(noise)
    expect = 0.5 * np.linalg.slogdet(np.eye(len(acts)) + gram)[1]
    np.testing.assert_allclose(float(jnp.sum(terms.param_ig)), expect, rtol=2e-3)


def test_joint_off_is_unchanged_and_joint_is_smaller():
    cfg_off, cfg_on = _cfg("laplace", False), _cfg("laplace", True)
    env, agent, parts = _laplace_parts(cfg_off)
    seqs = jax.nn.one_hot(jnp.array([[1, 1, 1, 1], [0, 1, 2, 3]]), env.k)
    off = evaluate_sequences_terms(parts, agent.rssm.initial(), seqs, cfg_off, jax.random.PRNGKey(2))
    on = evaluate_sequences_terms(parts, agent.rssm.initial(), seqs, cfg_on, jax.random.PRNGKey(2))
    # 実用項と状態の項は同じ乱数で同じ値。パラメータの項は先頭の歩だけ同じで、以降は縮む
    np.testing.assert_array_equal(np.asarray(off.prag), np.asarray(on.prag))
    np.testing.assert_array_equal(np.asarray(off.state_ig), np.asarray(on.state_ig))
    np.testing.assert_allclose(np.asarray(off.param_ig[:, 0]), np.asarray(on.param_ig[:, 0]), rtol=1e-5)
    assert np.all(np.asarray(on.param_ig[:, 1:]) <= np.asarray(off.param_ig[:, 1:]) + 1e-6)


def test_oracle_count_joint_matches_bandit_oracle():
    """φ が腕の one-hot の正解（oracle_count）なら、oracle の step_terms を H 歩たどった値と一致する。"""
    cfg = _cfg("oracle_count", True, **{"oracle.prior_var": 1.0})
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    src = make_param_source(env, cfg)
    oracle = make_oracle(env, cfg)
    # 同じ観測履歴を両方に見せる
    rng = np.random.default_rng(0)
    table = next(s for s in getattr(src, "sources", [src]) if hasattr(s, "counts"))
    for a in [0, 0, 2, 4, 4, 4]:
        oracle.observe({"value": np.array([float(rng.normal())]), "is_first": False}, a)
        table.counts[a] += 1
    parts = _PartsWithAux(agent, src.aux(agent))
    seq = [4, 4, 1, 4]
    terms = rollout_terms(parts, agent.rssm.initial(), jax.nn.one_hot(jnp.array(seq), env.k),
                          EFESettings.from_config(cfg), jax.random.PRNGKey(0))
    belief, expect = oracle.plan_belief(), []
    for a in seq:
        t, belief, _ = oracle.step_terms(belief, a)
        expect.append(t["param_ig"])
    np.testing.assert_allclose(np.asarray(terms.param_ig), np.array(expect), rtol=1e-4)


def test_param_joint_validation():
    with pytest.raises(ValueError, match="param_joint"):
        make_config("bandit", "tiny", "terms_param", **{"efe.param_ig": "bald_cat", "efe.param_joint": True})
