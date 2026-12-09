"""Driver と、DreamerV3 方式の収集ループ（train.collect_episode）。

fixtures/collect_v1.npz は、環境の契約を DreamerV3 方式に変える前の collect_episode /
collect_chunks / train の出力。同じ seed と乱数キーで、同じエピソードと同じ学習結果になることを確かめる。
train_* の項目だけは 2026-12-09 に作り直した（学習のバッチを観測にそろえた並びに変え、方策モードを
DreamerV3 と同じ actor-critic にしたため）。
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest

from active_inference.agent import Agent
from active_inference.config import Config, make_config
from active_inference.envs.base import reset_action, reset_env
from active_inference.envs.driver import Driver
from active_inference.envs.info_grid import InfoGridEnv
from active_inference.envs.point1d import Point1DEnv
from active_inference.envs.point1d_image import Point1DImageEnv
from active_inference.train import collect_chunks, collect_episode, train

FIXTURE = Path(__file__).parent / "fixtures" / "collect_v1.npz"


@pytest.fixture(scope="module")
def fx():
    return np.load(FIXTURE)


def _assert_episode(fx, prefix, ep):
    for k, v in ep["obs"].items():
        np.testing.assert_array_equal(np.stack(v), fx[f"{prefix}/obs/{k}"], err_msg=f"{prefix} obs {k}")
    for k, v in ep["act"].items():
        np.testing.assert_array_equal(np.stack(v), fx[f"{prefix}/act/{k}"], err_msg=f"{prefix} act {k}")
    np.testing.assert_array_equal(np.asarray(ep["rew"], np.float32), fx[f"{prefix}/rew"])
    np.testing.assert_array_equal(np.asarray(ep["done"], bool), fx[f"{prefix}/done"])
    # 観測キーは移行前と同じ（reward / is_* / log/* は入らない）
    keys = {f.split("/obs/")[1] for f in fx.files if f.startswith(f"{prefix}/obs/")}
    assert set(ep["obs"]) == keys


@pytest.mark.parametrize(
    "prefix,make_env",
    [
        ("rand_p1d", lambda: Point1DEnv(discrete=True, max_steps=10, seed=0)),
        ("rand_p1d_cont", lambda: Point1DEnv(discrete=False, max_steps=10, seed=1)),
        ("rand_p1d_img", lambda: Point1DImageEnv(image_size=16, discrete=True, max_steps=6, seed=2)),
        ("rand_grid", lambda: InfoGridEnv(mode="reward", seed=3)),
        ("rand_grid_nr", lambda: InfoGridEnv(mode="no_reward", seed=4)),
    ],
)
def test_random_episode_matches_fixture(fx, prefix, make_env):
    ep, _, _ = collect_episode(make_env(), None, Config(), jax.random.PRNGKey(0), random=True)
    _assert_episode(fx, prefix, ep)


def test_step_chunks_match_fixture(fx):
    chunks, _, _ = collect_chunks(
        Point1DEnv(discrete=True, max_steps=6, seed=1), None, Config(), jax.random.PRNGKey(1),
        episodes=0, steps=15, random=True,
    )
    assert len(chunks) == int(fx["n_chunks"])
    for i, c in enumerate(chunks):
        _assert_episode(fx, f"chunks{i}", c)


@pytest.mark.parametrize(
    "prefix,mode,make_env",
    [
        ("model_cand", "candidate", lambda: InfoGridEnv(mode="reward", seed=5)),
        ("model_pol", "policy", lambda: Point1DEnv(discrete=True, max_steps=8, seed=6)),
    ],
)
def test_model_episode_matches_fixture(fx, prefix, mode, make_env):
    env = make_env()
    c = make_config("tiny", action_mode=mode, seed=0)
    agent = Agent.create(env.obs_space, env.act_space, c, jax.random.PRNGKey(7))
    ep, _, _ = collect_episode(env, agent, c, jax.random.PRNGKey(8))
    _assert_episode(fx, prefix, ep)


def _leaf_sums(agent):
    leaves = jax.tree.leaves(eqx.filter(agent, eqx.is_inexact_array))
    return np.asarray([float(np.asarray(l, np.float64).sum()) for l in leaves])


@pytest.mark.parametrize(
    "name,extra",
    [
        ("train_cand", dict(action_mode="candidate", efe_mode="kl_mc", stoch_type="categorical",
                            **{"efe.param_ig": "bald_cat"})),
        ("train_pol", dict(action_mode="policy")),
    ],
)
def test_train_matches_fixture(fx, name, extra):
    c = make_config("tiny", "info_grid", random_initial=True, random_episodes=2, collect_episodes=1, n_rounds=2,
                    seq_len=4, batch_size=4, train_ratio=4.0, **extra)
    logs = []
    agent = train(InfoGridEnv(mode="reward", seed=9), c, logger=lambda s, m: logs.append(m["loss/total"]))
    np.testing.assert_allclose(np.asarray(logs, np.float64), fx[f"{name}/loss_total"], rtol=1e-6)
    np.testing.assert_allclose(_leaf_sums(agent), fx[f"{name}/leaf_sums"], rtol=1e-6)


# --- Driver の契約 ---------------------------------------------------------


def test_reset_after_last_and_logs_hidden_from_policy():
    env = InfoGridEnv(mode="no_reward", seed=0, max_steps=3)
    driver = Driver(env)
    trans, seen = [], []
    driver.on_step(trans.append)

    def policy(carry, obs):
        seen.append(set(obs))
        return carry, env.sample_action(), {"out/x": np.float32(1.0)}

    n_steps, n_eps = driver(policy, episodes=2)
    assert n_eps == 2
    # 方策は log/* を見ない。コールバックは見る
    assert all(not any(k.startswith("log/") for k in s) for s in seen)
    assert any(k.startswith("log/") for k in trans[0])
    # is_last の次は is_first（Driver が reset を送る）
    for a, b in zip(trans, trans[1:]):
        if a["is_last"]:
            assert b["is_first"]
    # is_last の観測では方策を呼ばない（outs が無い）
    assert all("out/x" not in t for t in trans if t["is_last"])
    assert len(seen) == n_steps


def test_steps_limit_resumes_without_reset():
    env = Point1DEnv(discrete=True, max_steps=10, seed=0)
    driver = Driver(env)
    trans = []
    driver.on_step(trans.append)
    policy = lambda carry, obs: (carry, env.sample_action(), {})
    assert driver(policy, steps=3) == (3, 0)
    assert driver(policy, steps=3) == (3, 0)
    # 続きから進むので、やり直しは最初の 1 回だけ。歩数は 6
    assert sum(bool(t["is_first"]) for t in trans) == 1
    assert len(trans) == 7


def test_reserved_keys_and_reset_action():
    env = Point1DEnv(discrete=True, max_steps=2, seed=0)
    assert {"reward", "is_first", "is_last", "is_terminal"} <= set(env.obs_space)
    assert "reset" in env.act_space
    obs = reset_env(env, seed=3)
    assert obs["is_first"] and not obs["is_last"] and obs["reward"] == 0.0
    obs = env.step(env.sample_action())
    assert not obs["is_first"]
    obs = env.step(env.sample_action())
    assert obs["is_last"] and not obs["is_terminal"]  # 時間切れは打ち切り
    # 終わったあとは、reset を送らなくてもやり直す（DreamerV3 と同じ）
    obs = env.step(env.sample_action())
    assert obs["is_first"]
    obs = env.step(reset_action(env))
    assert obs["is_first"]
