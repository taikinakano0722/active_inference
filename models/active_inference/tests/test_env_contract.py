"""すべての環境が DreamerV3 の契約（envs/base.py）を守ること。新しい検証環境の力学。"""

from __future__ import annotations

import numpy as np
import pytest

from active_inference.config import make_config
from active_inference.envs.bandit import GaussianBandit
from active_inference.envs.base import reset_env
from active_inference.envs.combo_lock import CombinationLock
from active_inference.envs.deep_sea import DeepSea
from active_inference.envs.info_grid import InfoGridEnv
from active_inference.envs.mountain_car import MountainCar
from active_inference.envs.nav2d import Nav2D
from active_inference.envs.point1d import Point1DEnv
from active_inference.envs.point1d_image import Point1DImageEnv
from active_inference.envs.tmaze import CUE, LEFT, RIGHT, TMaze
from active_inference.spaces import RESERVED_OBS_KEYS, agent_act_space
from active_inference.tests._envutil import reset, step
from active_inference.train import make_env

ENVS = {
    "point1d": lambda s: Point1DEnv(discrete=True, max_steps=6, seed=s),
    "point1d_cont": lambda s: Point1DEnv(discrete=False, max_steps=6, seed=s),
    "point1d_image": lambda s: Point1DImageEnv(image_size=8, max_steps=6, seed=s),
    "info_grid": lambda s: InfoGridEnv(mode="reward", seed=s),
    "tmaze": lambda s: TMaze(noise_tv=True, decoy=True, seed=s),
    "bandit": lambda s: GaussianBandit(length=7, seed=s),
    "nav2d": lambda s: Nav2D(max_steps=6, seed=s),
    "mountain_car": lambda s: MountainCar(max_steps=6, seed=s),
    "deep_sea": lambda s: DeepSea(size=5, seed=s),
    "deep_sea_hadamard": lambda s: DeepSea(size=5, obs_mode="hadamard", noise_std=0.1, seed=s),
    "combo_lock": lambda s: CombinationLock(horizon=5, n_actions=3, seed=s),
}


def _one_hot(i, n):
    a = np.zeros(n, np.float32)
    a[i] = 1.0
    return a


def _rollout(env, n_episodes=2):
    """一様な行動で回し、観測の列を返す。"""
    out = []
    obs = env.step({**{k: v.zeros() for k, v in agent_act_space(env.act_space).items()}, "reset": True})
    out.append(obs)
    episodes = 0
    while episodes < n_episodes:
        obs = env.step({**env.sample_action(), "reset": False})
        out.append(obs)
        episodes += int(obs["is_last"])
        if obs["is_last"]:
            obs = env.step({**env.sample_action(), "reset": False})  # 終わったあとは自動でやり直す
            assert obs["is_first"]
            out.append(obs)
    return out


@pytest.mark.parametrize("name", list(ENVS))
def test_contract(name):
    env = ENVS[name](0)
    assert set(RESERVED_OBS_KEYS) <= set(env.obs_space)
    assert "reset" in env.act_space
    assert not any(k.startswith("log/") for k in env.obs_space)
    for obs in _rollout(env):
        for k, space in env.obs_space.items():
            assert k in obs, (name, k)
            assert np.asarray(obs[k]).shape == space.shape, (name, k, np.asarray(obs[k]).shape)
        for k, v in obs.items():
            if k.startswith("log/"):
                assert np.asarray(v).ndim == 0, (name, k)
        if obs["is_first"]:
            assert obs["reward"] == 0.0 and not obs["is_last"]
        if obs["is_terminal"]:
            assert obs["is_last"]
    img = env.render()
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[-1] == 3


@pytest.mark.parametrize("name", list(ENVS))
def test_seed_reproducible(name):
    a, b = ENVS[name](3), ENVS[name](3)
    ra, rb = _rollout(a, 1), _rollout(b, 1)
    assert len(ra) == len(rb)
    for x, y in zip(ra, rb):
        for k in x:
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]))


@pytest.mark.parametrize(
    "configs",
    [("tmaze",), ("tmaze", "tmaze_tv"), ("tmaze", "tmaze_learn"), ("bandit",), ("bandit", "bandit_swap"),
     ("nav2d",), ("mountain_car",), ("deep_sea",), ("combo_lock",)],
)
def test_make_env_from_config(configs):
    env = make_env(make_config(*configs))
    reset_env(env, seed=0)
    assert env.step(env.sample_action())["is_first"] == False  # noqa: E712


# --- T 迷路 -----------------------------------------------------------------


def test_tmaze_cue_reveals_context_and_arms_end_episode():
    env = TMaze(noise_tv=True, decoy=True, sigma_cue=0.3, seed=0)
    n = env.n_pos
    hits = 0
    for ep in range(200):
        reset(env)
        ctx = env.context
        obs, r, done, info = step(env, _one_hot(CUE, n))
        assert info["position"] == "cue" and not done and r == 0.0
        guess = 0 if obs["y"][0] < 0 else 1  # 手がかりの符号で文脈を当てる
        hits += int(guess == ctx)
        arm = LEFT if guess == 0 else RIGHT
        obs, r, done, info = step(env, _one_hot(arm, n))
        assert done and env.step({**env.sample_action(), "reset": False})["is_first"]
        assert r == (1.0 if guess == ctx else -1.0)
    assert hits >= 195  # σ_cue = 0.3 なら手がかりで文脈がほぼ分かる


def test_tmaze_information_per_arm_and_truncation():
    env = TMaze(noise_tv=True, decoy=True, max_steps=3, seed=1)
    info = {name: env.y_information(env.index[name]) for name in env.positions}
    assert info["cue"] > 0.6  # log 2 ≈ 0.69 に近い
    assert info["tv"] < 1e-6 and info["decoy"] < 1e-6 and info["center"] < 1e-6
    raw = reset_env(env)
    for _ in range(3):
        raw = env.step({"action": _one_hot(env.index["tv"], env.n_pos), "reset": False})
    assert raw["is_last"] and not raw["is_terminal"]  # 腕に入らず時間切れ
    assert raw["log/at_tv"] == 1.0


# --- バンディット ------------------------------------------------------------


def test_bandit_regret_and_swap():
    env = GaussianBandit(means=[0.0, 1.0], stds=[0.1, 0.1], length=5, swap_at=6, seed=0)
    reset(env)
    _, r, _, info = step(env, _one_hot(1, 2))
    assert info["regret"] == 0.0 and info["best"] and abs(r - 1.0) < 0.5
    _, _, _, info = step(env, _one_hot(0, 2))
    assert info["regret"] == pytest.approx(1.0)
    for _ in range(3):
        _, _, done, _ = step(env, _one_hot(0, 2))
    assert done
    reset(env)
    _, _, _, _ = step(env, _one_hot(0, 2))  # 合計 6 回目で入れ替わる
    assert env.swapped and env.best_arm == 0


def test_bandit_gauss_preference():
    env = GaussianBandit(means=[0.0, 1.0], stds=[0.1, 0.1], pref="gauss", pref_target=0.0, pref_std=0.5)
    assert env.best_arm == 0  # 目標 r* = 0 に近い腕が良い
    assert env.reward_of(0.0) == 0.0 and env.reward_of(1.0) < 0.0


# --- Nav2D ------------------------------------------------------------------


def test_nav2d_deterministic_and_preference_sign():
    env = Nav2D(size=5, goal=(3, 3), start=(1, 1), obs_std=0.0, max_steps=10, seed=0)
    reset(env)
    path = [1, 1, 2, 2]  # 右右上上
    rewards = []
    for a in path:
        _, r, _, info = step(env, _one_hot(a, 5))
        rewards.append(r)
    assert info["position"] == (3, 3) and info["t_reach"] == 4 and info["optimal_len"] == 4
    assert rewards == sorted(rewards) and rewards[-1] == 0.0  # 近づくほど報酬が高く、goal で最大
    # 外へは出ない
    for _ in range(3):
        _, _, _, info = step(env, _one_hot(1, 5))
    assert info["position"] == (4, 3)
    # 符号を反転すると、goal が最も低い
    inv = Nav2D(size=5, goal=(3, 3), pref_sign=-1.0, obs_std=0.0)
    assert inv.log_pref(inv.normalize((3, 3))) == 0.0 and inv.log_pref(inv.normalize((0, 0))) > 0.0


# --- Mountain Car -----------------------------------------------------------


def test_mountain_car_energy_pumping_reaches_flag():
    """速度の向きに押し続ければ旗に着く（環境が正しく包めていること）。"""
    env = MountainCar(max_steps=200, seed=0)
    obs, _, _ = reset(env)
    for t in range(200):
        a = 2 if obs["state"][1] >= 0 else 0
        obs, r, done, info = step(env, _one_hot(a, 3))
        assert r == -1.0
        if done:
            break
    assert info["success"] and done
    raw = env.step({**env.sample_action(), "reset": False})
    assert raw["is_first"]
