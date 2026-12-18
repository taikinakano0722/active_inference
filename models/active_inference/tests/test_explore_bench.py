"""Deep Sea とコンビネーションロック（探索のベンチマーク）: 力学、oracle、train からの起動、最初の行動の学習。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from active_inference.analytic import dirichlet as D
from active_inference.analytic.oracle import CombinationLockOracle, DeepSeaOracle, make_oracle, run_oracle
from active_inference.config import make_config
from active_inference.envs.combo_lock import BAD, CombinationLock
from active_inference.envs.deep_sea import DeepSea
from active_inference.replay_buffer import ReplayBuffer, StreamReplayBuffer
from active_inference.tests._envutil import reset, step
from active_inference.train import _store_episode, main, make_env

ENVS = ("deep_sea", "combo_lock")


def test_deep_sea_goal_only_by_always_right():
    env = DeepSea(size=6, slip_prob=0.0, reward=True, seed=0)
    reset(env)
    for i in range(5):
        _, r, done, _ = step(env, int(env.right_action[env.position]))
    assert env.position == (5, 5) and done and r == 1.0
    reset(env)
    step(env, 1 - int(env.right_action[0, 0]))  # 1 歩目を間違えると、もう届かない
    for i in range(4):
        _, r, done, _ = step(env, int(env.right_action[env.position]))
    assert done and r == 0.0 and env.position == (5, 4)


def test_combo_lock_goal_and_bad_is_absorbing():
    env = CombinationLock(horizon=4, n_actions=3, reward=True, seed=0)
    reset(env)
    for _ in range(4):
        _, r, done, _ = step(env, int(env.lock[env.state]))
    assert done and r == 1.0 and env.state[1] != BAD
    reset(env)
    step(env, (int(env.lock[env.state]) + 1) % 3)
    for _ in range(3):
        assert env.state[1] == BAD
        _, r, done, _ = step(env, 0)
    assert done and r == 0.0


def test_dirichlet_info_gain_matches_monte_carlo():
    alpha = np.array([0.5, 2.0, 1.0])
    theta = np.random.default_rng(0).dirichlet(alpha, 200_000)
    want = D.entropy(D.mean(alpha)) - D.entropy(theta).mean()
    assert D.info_gain(alpha) == pytest.approx(want, abs=5e-3)


@pytest.mark.parametrize("name", ENVS)
def test_table_is_not_drawn_from_the_env_stream(name):
    """正解の表は config.seed から決まるが、環境の乱数（一様な行動）とは別の列から作る。"""
    config = make_config(name, seed=1)
    a, b = make_env(config), make_env(config)
    key = "right_action" if name == "deep_sea" else "lock"
    table = getattr(a, key)
    np.testing.assert_array_equal(table, getattr(b, key))
    same_stream = np.random.default_rng(1).integers(0, int(table.max()) + 1, size=table.shape)
    assert not np.array_equal(table, same_stream)
    seed_key = "mapping_seed" if name == "deep_sea" else "lock_seed"
    f0 = make_env(make_config(name, seed=0, **{f"env.{name}.{seed_key}": 7}))
    f1 = make_env(make_config(name, seed=1, **{f"env.{name}.{seed_key}": 7}))
    np.testing.assert_array_equal(getattr(f0, key), getattr(f1, key))


@pytest.mark.parametrize("name,cls", [("deep_sea", DeepSeaOracle), ("combo_lock", CombinationLockOracle)])
def test_param_only_oracle_explores_more_than_random(name, cls):
    cov = {}
    for agent, w in (("param", 1.0), ("random", 0.0)):
        config = make_config(name, "terms_param_only", efe={"param_weight": w})
        env = make_env(config)
        oracle = make_oracle(env, config)
        assert isinstance(oracle, cls) and oracle.prior_alpha == pytest.approx(0.1)
        run_oracle(env, config, 30, oracle=oracle)
        cov[agent] = env.coverage()
    assert cov["param"] >= cov["random"] + 0.05


@pytest.mark.parametrize("mode", ["stream", "episode"])
def test_learn_first_action_keeps_first_action(mode):
    """learn_first_action: reset に当たるのは仮の 1 歩だけで、a_0 は (o_0 → o_1) の組でそのまま残る。"""
    T = 3
    ep = {
        "obs": {"x": [np.float32([10 + t]) for t in range(T + 1)]},
        "act": {"action": [np.float32([t + 1, 0]) for t in range(T)]},
        "rew": [1.0, 2.0, 3.0],
        "done": [False, False, True],
    }
    for flag, n in ((True, T + 1), (False, T)):
        buf = StreamReplayBuffer(100) if mode == "stream" else ReplayBuffer(10)
        _store_episode(buf, ep, mode, flag)
        b = buf.sample_paths(1, n, np.random.default_rng(0))
        assert b["reset"][0].tolist() == [True] + [False] * (n - 1)
        if flag:
            assert b["obs"]["x"][0, :, 0].tolist() == [10, 10, 11, 12, 13]
            assert b["act"]["action"][0, :, 0].tolist() == [0, 1, 2, 3]
            assert b["rew"][0].tolist() == [0, 1, 2, 3]
        else:
            assert b["obs"]["x"][0, :, 0].tolist() == [10, 11, 12, 13]
    assert len(ep["rew"]) == T  # 元のエピソードは変えない


@pytest.mark.parametrize("name", ENVS)
def test_main_runs_model_with_shadow_oracle(name, tmp_path):
    main([
        "--configs", name, "terms_param_only", "tiny", "--random_episodes", "2", "--n_rounds", "2",
        "--run.shadow_oracle", "True", "--logdir", str(tmp_path),
    ])
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    eps = [r for r in rows if "episode/count" in r]
    assert len(eps) == 3
    assert 0.0 < eps[-1]["epstats/log/coverage/max"] <= 1.0
    assert "epstats/efe/param_ig_first" in eps[-1] and "epstats/oracle/param_ig_first" in eps[-1]
    assert eps[-1]["epstats/efe/g"] == pytest.approx(-eps[-1]["epstats/efe/param_ig"], rel=1e-4)
