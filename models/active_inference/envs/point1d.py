"""1 次元の位置積分環境。

観測キーは position と goal。行動は速度。速さに上限があり、
1 ステップでは目標に届かない。離散は負方向・停止・正方向の 3 つ。
max_steps で打ち切る（is_last は真、is_terminal は偽）。

契約は DreamerV3 と同じ（envs/base.py）。obs = env.step({"action": ..., "reset": ...})。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.envs.base import ResetStepEnv
from active_inference.spaces import Space


class Point1DEnv(ResetStepEnv):
    """自分の位置を速度で動かし、目標に近づくほど報酬が高い環境。"""

    def __init__(
        self,
        discrete: bool = False,
        max_speed: float = 0.1,
        world_low: float = -1.0,
        world_high: float = 1.0,
        max_steps: int = 100,
        seed: int | None = None,
    ):
        if max_speed <= 0:
            raise ValueError("max_speed は正である必要があります。")
        self.discrete = discrete
        self.max_speed = float(max_speed)
        self.world_low = float(world_low)
        self.world_high = float(world_high)
        self.max_steps = int(max_steps)
        self._rng = np.random.default_rng(seed)

        self._obs_spaces: dict[str, Space] = {
            "position": Space(np.float32, (1,)),
            "goal": Space(np.float32, (1,)),
        }
        if discrete:
            # one-hot: [負方向, 停止, 正方向]
            self._act_spaces: dict[str, Space] = {
                "action": Space(np.float32, (3,), discrete=True, n=3),
            }
            self._discrete_speeds = np.array(
                [-self.max_speed, 0.0, self.max_speed], dtype=np.float32
            )
        else:
            self._act_spaces = {
                "action": Space(
                    np.float32,
                    (1,),
                    discrete=False,
                    low=-self.max_speed,
                    high=self.max_speed,
                ),
            }

        self._position = 0.0
        self._goal = 0.0
        self._t = 0
        self._done = True
        self._info = {}

    def _obs(self) -> dict[str, np.ndarray]:
        return {
            "position": np.array([self._position], dtype=np.float32),
            "goal": np.array([self._goal], dtype=np.float32),
        }

    def _reward(self) -> float:
        # 近いほど高い。距離 0 で 1、離れるほど減衰。
        dist = abs(self._position - self._goal)
        return float(np.exp(-(dist ** 2) / 0.1))

    def _reset(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._position = float(self._rng.uniform(self.world_low, self.world_high))
        self._goal = float(self._rng.uniform(self.world_low, self.world_high))
        # 目標が近すぎると 1 ステップ判定になりやすいので、最低距離を確保する。
        min_gap = 2.5 * self.max_speed
        while abs(self._position - self._goal) < min_gap:
            self._goal = float(self._rng.uniform(self.world_low, self.world_high))
        self._t = 0
        return self._obs(), {"distance": abs(self._position - self._goal)}

    def _action_to_speed(self, action: np.ndarray | dict[str, np.ndarray]) -> float:
        if isinstance(action, dict):
            action = action["action"]
        action = np.asarray(action, dtype=np.float32)
        if self.discrete:
            if action.ndim == 0:
                idx = int(action)
            elif action.shape[-1] == 3:
                idx = int(np.argmax(action))
            else:
                idx = int(action.reshape(-1)[0])
            idx = int(np.clip(idx, 0, 2))
            return float(self._discrete_speeds[idx])
        speed = float(action.reshape(-1)[0])
        return float(np.clip(speed, -self.max_speed, self.max_speed))

    def _step(
        self, action: np.ndarray | dict[str, np.ndarray]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        speed = self._action_to_speed(action)
        self._position = float(
            np.clip(self._position + speed, self.world_low, self.world_high)
        )
        self._t += 1
        reward = self._reward()
        is_last = self._t >= self.max_steps
        info = {
            "speed": speed,
            "distance": abs(self._position - self._goal),
        }
        # 時間切れの打ち切りなので is_terminal は偽。
        return self._obs(), reward, is_last, False, info

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        return {"distance": float(info["distance"])}

    def render(self) -> np.ndarray:
        """横長の帯に、目標（緑）と位置（白）を描く。"""
        h, w = 16, 64
        img = np.full((h, w, 3), 32, dtype=np.uint8)

        def col(x: float) -> int:
            t = (x - self.world_low) / (self.world_high - self.world_low)
            return int(np.clip(t * (w - 1), 0, w - 1))

        img[:, col(self._goal)] = (0, 200, 0)
        img[4:12, col(self._position)] = (255, 255, 255)
        return img
