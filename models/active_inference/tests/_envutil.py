"""テスト用の近道。DreamerV3 方式の環境を、(観測, 報酬, 終わったか, info) の形で 1 歩ずつ動かす。"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.envs.base import reset_env
from active_inference.spaces import is_agent_obs_key


def agent_obs(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: v for k, v in obs.items() if is_agent_obs_key(k)}


def reset(env, seed: int | None = None):
    """(エージェントが見る観測, 生の観測, info)。"""
    raw = reset_env(env, seed)
    assert raw["is_first"]
    return agent_obs(raw), raw, env.info


def step(env, action):
    """(エージェントが見る観測, 報酬, is_last, info)。action は辞書でも配列・int でもよい。"""
    raw = env.step(action if isinstance(action, dict) else {"action": action})
    assert not raw["is_first"]
    return agent_obs(raw), float(raw["reward"]), bool(raw["is_last"]), env.info
