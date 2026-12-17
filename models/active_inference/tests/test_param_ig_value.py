"""実験 1・2 のオプション（reports/2026-12-10_param_ig_value、2026-12-09_param_ig_floor）。

- efe.prag_samples: 実用項を z' の M サンプル平均にする。M = 1 は今までと同じ値。
- efe.param_ig=oracle_count: 腕の回数から出した正解の情報利得の表を、計画に渡す。
- ensemble.anchor: 計器の重みを事前分布へ引き戻す正則化（係数は 1/N）。
"""

from __future__ import annotations

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, _PartsWithAux, step_latent_and_action
from active_inference.analytic.oracle import make_oracle
from active_inference.analytic.param_table import OracleParamTable
from active_inference.components.ensemble import EnsembleHead
from active_inference.config import make_config
from active_inference.efe import EFESettings, evaluate_sequences_terms
from active_inference.efe.core import imagine_step
from active_inference.envs.bandit import GaussianBandit
from active_inference.envs.point1d import Point1DEnv
from active_inference.planners.candidate import sample_action_sequences
from active_inference.train import make_env, train


def _point_agent(cfg):
    env = Point1DEnv(discrete=True, max_steps=10, seed=0)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    seqs = sample_action_sequences(env.act_space, cfg.horizon, cfg.candidate_count, jax.random.PRNGKey(1))
    return env, agent, seqs


# --- efe.prag_samples -------------------------------------------------------------------------


def test_prag_samples_one_is_unchanged():
    cfg = make_config("tiny")
    _env, agent, seqs = _point_agent(cfg)
    a = evaluate_sequences_terms(agent, agent.rssm.initial(), seqs, cfg, jax.random.PRNGKey(2))
    b = evaluate_sequences_terms(
        agent, agent.rssm.initial(), seqs, cfg.update({"efe": {"prag_samples": 1}}), jax.random.PRNGKey(2)
    )
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_prag_samples_is_mean_over_samples():
    cfg = make_config("tiny", **{"efe.prag_samples": 4})
    _env, agent, _seqs = _point_agent(cfg)
    settings = EFESettings.from_config(cfg)
    state = agent.rssm.initial()
    action = jax.nn.one_hot(1, 3)
    key = jax.random.PRNGKey(5)
    next_state, terms = imagine_step(agent, state, action, settings, key)
    # 手で同じ 4 個を作る: 1 個目はロールアウトのサンプル、残りは fold_in(fold_in(key, 3), i)
    _, prior = agent.rssm.prior(state, action, key)
    stochs = [next_state["stoch"]] + [
        agent.rssm._sample(prior, jax.random.fold_in(jax.random.fold_in(key, 3), i)) for i in range(3)
    ]
    rewards = [
        float(agent.reward_decoder(agent.rssm.feature({"deter": next_state["deter"], "stoch": s})).mean())
        for s in stochs
    ]
    np.testing.assert_allclose(float(terms.prag), np.mean(rewards), rtol=1e-5, atol=1e-6)
    # ロールアウトの続きは M に依らない
    s1, _ = imagine_step(agent, state, action, EFESettings.from_config(make_config("tiny")), key)
    np.testing.assert_array_equal(np.asarray(s1["stoch"]), np.asarray(next_state["stoch"]))


# --- efe.param_ig=oracle_count ----------------------------------------------------------------


def _bandit_cfg(**over):
    base = dict(n_rounds=2, random_episodes=1, collect_episodes=1, train_ratio=8.0)
    base.update(over)
    return make_config("bandit", "tiny", "terms_param", **{"efe.param_ig": "oracle_count", "env.bandit.length": 12}, **base)


def test_oracle_count_reads_table_and_needs_it():
    cfg = _bandit_cfg()
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    assert agent.ensemble is None  # 計器は作らない
    settings = EFESettings.from_config(cfg)
    table = jnp.arange(env.k, dtype=jnp.float32) * 0.1
    parts = _PartsWithAux(agent, {"table": table})
    for a in range(env.k):
        _, terms = imagine_step(parts, agent.rssm.initial(), jax.nn.one_hot(a, env.k), settings, jax.random.PRNGKey(0))
        assert float(terms.param_ig) == pytest.approx(0.1 * a)
    with pytest.raises(ValueError, match="param_aux"):
        imagine_step(agent, agent.rssm.initial(), jax.nn.one_hot(0, env.k), settings, jax.random.PRNGKey(0))


def test_param_table_matches_bandit_oracle():
    """同じ行動列を見た BanditOracle の param_ig と、表の値が一致する（観測の値に依らない）。"""
    cfg = _bandit_cfg()
    env = GaussianBandit(length=50, seed=0)
    oracle = make_oracle(env, cfg)
    src = OracleParamTable(env, cfg)
    rng = np.random.default_rng(0)
    obs = {"value": np.zeros(1, np.float32), "is_first": True}
    for t in range(40):
        a = int(rng.integers(env.k))
        # 方策が obs_t を見る時点: oracle は obs_t まで観測済み、表は a_{t-1} まで数え済み
        oracle._see(obs)
        belief = oracle.plan_belief()
        expect = [oracle.step_terms(belief, b)[0]["param_ig"] for b in range(env.k)]
        np.testing.assert_allclose(src.table(), expect, rtol=1e-5)
        src.on_step({**obs, "action": np.eye(env.k, dtype=np.float32)[a], "is_last": False})
        oracle._prev_action = a
        obs = {"value": np.array([rng.normal()], np.float32), "is_first": False}


def test_oracle_count_rejects_other_envs():
    with pytest.raises(ValueError, match="バンディット"):
        make_config("tmaze", "tiny", **{"efe.param_ig": "oracle_count"})


def test_oracle_count_trains_and_logs_true_value():
    cfg = _bandit_cfg(**{"efe.prag_samples": 2})
    env = make_env(cfg)
    seen = []
    train(env, cfg, callbacks=[lambda tran: seen.append(tran)])
    vals = [float(t["efe/param_ig_first"]) for t in seen if "efe/param_ig_first" in t and not t["is_first"]]
    assert vals and all(np.isfinite(v) and v > 0 for v in vals)
    assert max(vals) <= 0.5 * np.log1p(1.0 / 0.25) + 1e-6  # 未試行の腕の値が上限


# --- ensemble.anchor ----------------------------------------------------------------------------


def _head(anchor):
    return EnsembleHead(in_dim=4, stoch_dim=3, latent="categorical", classes=4, size=3, units=16, layers=2,
                        anchor=anchor, key=jax.random.PRNGKey(3))


def test_anchor_none_keeps_members_and_init_penalty_is_zero():
    none, init, zero = _head("none"), _head("init"), _head("zero")
    assert none.anchor is None
    for x, y in zip(jax.tree.leaves(none.members), jax.tree.leaves(init.members)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(none.anchor_penalty()), 0.0)
    np.testing.assert_allclose(np.asarray(init.anchor_penalty()), 0.0, atol=1e-6)
    # zero: 葉ごとに Σ φ0² / (2 mean φ0²) = 要素数 / 2
    n = sum(int(np.prod(w.shape[1:])) for w in jax.tree.leaves(eqx.filter(zero.members, eqx.is_inexact_array)))
    np.testing.assert_allclose(np.asarray(zero.anchor_penalty()), n / 2, rtol=1e-4)


def test_anchor_gets_no_gradient():
    head = _head("init")
    head = eqx.tree_at(lambda h: h.members, head, jax.tree.map(lambda w: w + 0.1, head.members))
    grads = eqx.filter_grad(lambda h: h.anchor_penalty().sum())(head)
    assert all(float(jnp.abs(g).max()) == 0.0 for g in jax.tree.leaves(eqx.filter(grads.anchor, eqx.is_inexact_array)))
    assert any(float(jnp.abs(g).max()) > 0.0 for g in jax.tree.leaves(eqx.filter(grads.members, eqx.is_inexact_array)))


def test_anchor_coef_scales_with_n_data():
    from active_inference.agent import _aux_losses

    cfg = make_config("bandit", "tiny", "terms_param", "anchor", **{"env.bandit.length": 12})
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    agent = eqx.tree_at(lambda a: a.ensemble.members, agent,
                        jax.tree.map(lambda w: w + 0.05, agent.ensemble.members))
    B, T, F = 2, 3, agent.rssm.feature_dim()
    outs = {
        "deter": jnp.zeros((B, T, agent.rssm.deter_dim)),
        "stoch": jnp.zeros((B, T, agent.rssm.stoch_dim, agent.rssm.stoch_classes)),
        "post_stats": jnp.zeros((B, T, agent.rssm.stoch_dim * agent.rssm.stoch_classes)),
    }
    actions = jnp.zeros((B, T, env.k))
    reset = jnp.zeros((B, T), bool)
    args = (agent, outs, actions, None, reset, cfg, jax.random.PRNGKey(0), None)
    _, m100 = _aux_losses(*args, jnp.float32(100.0))
    _, m200 = _aux_losses(*args, jnp.float32(200.0))
    assert float(m100["ensemble/anchor_penalty"]) > 0
    np.testing.assert_allclose(float(m200["ensemble/anchor_coef"]), 0.5 * float(m100["ensemble/anchor_coef"]), rtol=1e-6)
    with pytest.raises(ValueError, match="n_data"):
        _aux_losses(*args, None)


@pytest.mark.parametrize("preset", ["anchor", "rpf_anchor"])
def test_agent_training_with_anchor(preset):
    cfg = make_config("bandit", "tiny", "terms_param", preset, n_rounds=2, random_episodes=1, collect_episodes=1,
                      train_ratio=8.0, **{"env.bandit.length": 12})
    env = make_env(cfg)
    agent0 = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    logs = []
    agent = train(env, cfg, agent=agent0, logger=lambda step, m: logs.append(m))
    assert logs and all("ensemble/anchor_penalty" in m for m in logs)
    for x, y in zip(jax.tree.leaves(agent0.ensemble.anchor), jax.tree.leaves(agent.ensemble.anchor)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for m in logs:
        for k, v in m.items():
            assert np.isfinite(v), (k, v)


def test_anchor_config_validation():
    with pytest.raises(ValueError, match="anchor"):
        make_config("tiny", **{"ensemble.anchor": "bad"})
    with pytest.raises(ValueError, match="anchor"):
        make_config("tiny", **{"efe.param_ig": "mc_dropout", "ensemble.anchor": "init"})
