"""EFE の項（EFETerms）、状態の情報利得の推定器、プリセットごとの学習ループ、CLI。"""

from __future__ import annotations

import json

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, select_action
from active_inference.config import make_config
from active_inference.efe import EFESettings, EFETerms, combine, compute_efe_from_parts, evaluate_sequences_terms
from active_inference.efe.state_ig import categorical_kl, gaussian_kl
from active_inference.envs.info_grid import InfoGridEnv
from active_inference.envs.point1d import Point1DEnv
from active_inference.envs.point1d_image import Point1DImageEnv
from active_inference.planners.candidate import sample_action_sequences
from active_inference.train import main, train


def test_combine_matches_old_formula():
    cfg = make_config(pragmatic_weight=2.0, epistemic_weight=0.5)
    r, h = jnp.float32(0.3), jnp.float32(1.7)
    old = compute_efe_from_parts(r, h, None, cfg)
    new = combine(EFETerms(r, h, jnp.float32(0.0)), 2.0, 0.5, 1.0)
    np.testing.assert_allclose(float(old), float(new), rtol=1e-6)
    np.testing.assert_allclose(float(new), -(2.0 * 0.3 + 0.5 * 1.7), rtol=1e-6)


def test_kl_functions_match_distrax():
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)
    m1, m2 = jax.random.normal(k1, (5,)), jax.random.normal(k2, (5,))
    s1, s2 = jnp.exp(jax.random.normal(k3, (5,)) * 0.3), jnp.exp(jax.random.normal(k4, (5,)) * 0.3)
    ref = distrax.MultivariateNormalDiag(m1, s1).kl_divergence(distrax.MultivariateNormalDiag(m2, s2))
    np.testing.assert_allclose(float(gaussian_kl(m1, s1, m2, s2)), float(ref), rtol=1e-5)
    l1, l2 = jax.random.normal(k1, (3, 4)), jax.random.normal(k2, (3, 4))
    ref = distrax.Independent(distrax.OneHotCategorical(logits=l1), 1).kl_divergence(
        distrax.Independent(distrax.OneHotCategorical(logits=l2), 1)
    )
    np.testing.assert_allclose(float(categorical_kl(l1, l2)), float(ref), rtol=1e-5)


STATE_IG = ["none", "entropy", "kl", "kl_mc", "kl_mc_embed", "latent_kl"]
PARAM_IG_GAUSS = ["none", "p2e", "jrd", "opax", "mc_dropout"]
PARAM_IG_CAT = ["bald_cat", "bald_cat_mc", "p2e", "mc_dropout"]


def _terms(config, env=None):
    env = env or Point1DEnv(discrete=True, max_steps=10, seed=0)
    agent = Agent.create(env.obs_space, env.act_space, config, jax.random.PRNGKey(0))
    seqs = sample_action_sequences(env.act_space, config.horizon, config.candidate_count, jax.random.PRNGKey(1))
    terms = evaluate_sequences_terms(agent, agent.rssm.initial(), seqs, config, jax.random.PRNGKey(2))
    return agent, seqs, terms


@pytest.mark.parametrize("state_ig", STATE_IG)
def test_state_ig_estimators_are_finite(state_ig):
    cfg = make_config("tiny", efe_mode=state_ig)
    _agent, seqs, terms = _terms(cfg)
    for v in terms:
        assert v.shape == seqs.shape[:2]
        assert np.all(np.isfinite(np.asarray(v)))
    if state_ig in ("kl", "kl_mc", "kl_mc_embed"):
        assert float(terms.state_ig.min()) >= -1e-5  # KL は非負
    if state_ig == "none":
        assert float(jnp.abs(terms.state_ig).max()) == 0.0


@pytest.mark.parametrize("stoch,param_ig", [("gaussian", p) for p in PARAM_IG_GAUSS] + [("categorical", p) for p in PARAM_IG_CAT])
def test_param_ig_estimators_in_rollout(stoch, param_ig):
    cfg = make_config("tiny", stoch_type=stoch, **{"efe.param_ig": param_ig})
    agent, seqs, terms = _terms(cfg)
    assert (agent.ensemble is None) == (param_ig == "none")
    ig = np.asarray(terms.param_ig)
    assert np.all(np.isfinite(ig))
    if param_ig != "none":
        assert float(ig.max()) > 0.0


def test_kl_mc_works_with_image_heads():
    env = Point1DImageEnv(image_size=16, discrete=True, max_steps=10, seed=0)
    for head in ("fixed_gauss", "bernoulli", "binned_cat", "learned_gauss"):
        cfg = make_config("tiny", efe_mode="kl_mc", img_depths=[8, 16], **{"obs_head.image": head})
        _agent, _seqs, terms = _terms(cfg, env)
        assert np.all(np.isfinite(np.asarray(terms.state_ig)))


def test_cem_planner_returns_valid_action():
    env = Point1DEnv(discrete=False, max_steps=10, seed=0)
    cfg = make_config("tiny", action_mode="candidate", **{"planner.kind": "cem", "planner.cem_iters": 2, "planner.cem_elites": 3})
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    action, info = select_action(agent, agent.rssm.initial(), cfg, jax.random.PRNGKey(1))
    a = next(iter(action.values()))
    assert a.shape == (1,) and np.all(np.abs(a) <= 1.0 + 1e-6)
    assert set(info["best_terms"]) == {"prag", "state_ig", "param_ig"}
    env_d = Point1DEnv(discrete=True, max_steps=10, seed=0)
    agent_d = Agent.create(env_d.obs_space, env_d.act_space, cfg, jax.random.PRNGKey(0))
    action_d, _ = select_action(agent_d, agent_d.rssm.initial(), cfg, jax.random.PRNGKey(1))
    assert float(next(iter(action_d.values())).sum()) == pytest.approx(1.0)


def _run(config, env):
    logs = []
    agent = train(env, config, logger=lambda step, m: logs.append(m))
    assert logs, "更新が 1 回も記録されなかった"
    for m in logs:
        for k, v in m.items():
            assert np.isfinite(v), (k, v)
    return agent, logs


@pytest.mark.parametrize("preset", ["max_discrete", "full_aif", "p2e", "lbs"])
def test_presets_train_on_info_grid(preset):
    cfg = make_config(preset, "tiny", n_rounds=2, random_episodes=2, collect_episodes=1, seq_len=4)
    env = InfoGridEnv(mode="reward", seed=0, max_steps=8)
    _agent, logs = _run(cfg, env)
    if cfg.efe.param_ig != "none":
        assert "loss/ensemble" in logs[-1]
    if cfg.action_mode == "actor_critic":
        assert "policy/critic" in logs[-1]


def test_fountas2020_preset_trains_on_images():
    cfg = make_config(
        "fountas2020", "tiny", img_depths=[8, 16], n_rounds=2, random_episodes=2, collect_episodes=1, seq_len=4
    )
    env = Point1DImageEnv(image_size=16, discrete=True, max_steps=8, seed=0)
    _run(cfg, env)


@pytest.mark.parametrize("state_ig", ["entropy", "kl_mc", "kl_mc_embed"])
def test_policy_and_actor_critic_with_param_ig(state_ig):
    for mode in ("policy", "actor_critic"):
        cfg = make_config(
            "tiny", action_mode=mode, efe_mode=state_ig, stoch_type="categorical",
            n_rounds=2, random_episodes=2, collect_episodes=1,
            **{"efe.param_ig": "bald_cat"},
        )
        env = Point1DEnv(discrete=True, max_steps=8, seed=0)
        _run(cfg, env)


def test_actor_critic_continuous_actions():
    cfg = make_config("tiny", action_mode="actor_critic", n_rounds=2, random_episodes=2, collect_episodes=1,
                      **{"efe.param_ig": "jrd", "actor_critic.critic_head": "twohot"})
    env = Point1DEnv(discrete=False, max_steps=8, seed=0)
    agent, _ = _run(cfg, env)
    assert agent.retnorm is not None and np.all(np.isfinite(np.asarray(agent.retnorm)))


def test_cli_writes_config_and_metrics(tmp_path):
    logdir = tmp_path / "run"
    main([
        "--configs", "max_discrete", "info_grid", "tiny",
        "--env.max_steps", "8", "--n_rounds", "1", "--random_episodes", "2",
        "--logdir", str(logdir),
    ])
    saved = (logdir / "config.yaml").read_text()
    assert "bald_cat" in saved
    rows = [json.loads(l) for l in (logdir / "metrics.jsonl").read_text().strip().splitlines()]
    # DreamerV3 と同じ形式。学習の指標は train/、エピソードは episode/。step は環境ステップ数
    assert any("train/loss/ensemble" in r for r in rows)
    assert any("episode/score" in r for r in rows)
    assert all("step" in r for r in rows)
    assert (logdir / "scores.jsonl").read_text().strip()
    assert any((logdir / "scope").iterdir())


def test_settings_from_config_is_hashable():
    s = EFESettings.from_config(make_config("full_aif"))
    assert s.state_ig == "kl_mc" and s.param_ig == "bald_cat"
    hash(s)
