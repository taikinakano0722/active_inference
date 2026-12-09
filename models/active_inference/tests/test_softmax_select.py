"""行動の選び方 planner.select（argmin | softmax(−γ G)）。planners/candidate.py の select_sequence。"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, select_action
from active_inference.config import make_config
from active_inference.envs.bandit import GaussianBandit
from active_inference.planners.candidate import select_sequence


def test_default_is_argmin_and_ignores_key():
    cfg = make_config("tiny")
    assert cfg.planner.select == "argmin"
    g = jnp.array([0.3, -1.0, 0.2, -1.0])
    for s in range(5):
        i, p = select_sequence(g, cfg, jax.random.PRNGKey(s))
        assert int(i) == 1 and float(p) == 1.0  # 同点は最初の候補（今までと同じ）


def test_softmax_matches_distribution():
    gamma = 2.0
    cfg = make_config("tiny", **{"planner.select": "softmax", "planner.gamma": gamma})
    g = jnp.array([0.0, 0.5, 1.0, 0.0])
    keys = jax.random.split(jax.random.PRNGKey(0), 20000)
    idx, p = jax.vmap(lambda k: select_sequence(g, cfg, k))(keys)
    want = np.exp(-gamma * np.asarray(g))
    want /= want.sum()
    freq = np.bincount(np.asarray(idx), minlength=4) / len(keys)
    np.testing.assert_allclose(freq, want, atol=0.015)
    np.testing.assert_allclose(np.asarray(p), want[np.asarray(idx)], rtol=1e-5)


def test_large_gamma_is_argmin():
    cfg = make_config("tiny", **{"planner.select": "softmax", "planner.gamma": 1e4})
    g = jnp.array([0.3, -1.0, 0.2])
    for s in range(20):
        assert int(select_sequence(g, cfg, jax.random.PRNGKey(s))[0]) == 1


def test_invalid_settings_raise():
    with pytest.raises(ValueError):
        make_config("tiny", **{"planner.select": "sample"})
    with pytest.raises(ValueError):
        make_config("tiny", **{"planner.select": "softmax", "planner.gamma": 0.0})


@pytest.mark.parametrize("kind", ["candidate", "cem"])
def test_softmax_planner_spreads_actions(kind):
    """γ が小さいとき、同じ状態でも乱数ごとにほぼ一様に腕を選ぶ。argmin の選んだ列の確率は 1。"""
    env = GaussianBandit(seed=0)
    over = {"horizon": 1, "candidate_count": 16, "planner.kind": kind, "planner.cem_iters": 2, "planner.cem_elites": 3}
    agent = None
    arms = {}
    for select in ("argmin", "softmax"):
        cfg = make_config("tiny", action_mode="candidate", **over,
                          **{"planner.select": select, "planner.gamma": 1e-3})
        agent = agent or Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
        chosen = []
        for s in range(40):
            action, info = select_action(agent, agent.rssm.initial(), cfg, jax.random.PRNGKey(s))
            chosen.append(int(np.argmax(action["action"])))
            p = float(info["p_select"])
            assert p == 1.0 if select == "argmin" else 0.0 < p < 1.0
        arms[select] = set(chosen)
    # argmin でも、各腕を z′ のサンプル 1 個で評価するので乱数で腕が変わりうる。ここでは softmax だけ見る
    assert len(arms["softmax"]) >= 4
