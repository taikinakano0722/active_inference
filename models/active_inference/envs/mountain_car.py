"""Mountain Car（実装したい環境.md の 3 章。計画ホライズンの検証用）。

gymnasium の MountainCar-v0 を、DreamerV3 の embodied/envs/from_gym.py と同じ要領で包む。
行動は 左に押す・押さない・右に押す の 3 つ（one-hot）。

観測
  state  (2,)。位置 [-1.2, 0.6] と速度 [-0.07, 0.07] を [-1, 1] に正規化したもの
報酬
  reward=native    gymnasium の報酬（毎歩 −1）。旗（位置 0.5 以上）に着くと終端
  reward=position  正規化した位置（右ほど高い）。選好 C を位置に置いた形。旗で終端なのは同じ
終了
  旗で終端（is_terminal）。max_steps で打ち切り
log
  pos（位置）、max_pos（エピソードで max を取ると最高到達点）、success
失敗の原因は活用項より計画ホライズンであることが多い（谷から出るには、いったん逆へ振る必要がある）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.envs.base import ResetStepEnv
from active_inference.spaces import Space

POS_LOW, POS_HIGH = -1.2, 0.6
VEL_LOW, VEL_HIGH = -0.07, 0.07
GOAL_POS = 0.5


class MountainCar(ResetStepEnv):
    def __init__(self, reward: str = "native", max_steps: int = 200, seed: int | None = None):
        import gymnasium

        if reward not in ("native", "position"):
            raise ValueError(f"reward は native か position: {reward}")
        self.reward_mode = reward
        self.max_steps = int(max_steps)
        self.gym_env = gymnasium.make("MountainCar-v0", max_episode_steps=self.max_steps)
        self._rng = np.random.default_rng(seed)
        self._pending_seed: int | None = None if seed is None else int(seed)
        self._obs_spaces = {"state": Space(np.float32, (2,))}
        self._act_spaces = {"action": Space(np.float32, (3,), discrete=True, n=3)}
        self._done = True
        self._info = {}
        self._raw = np.zeros(2)

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._pending_seed = int(seed)

    @staticmethod
    def normalize(raw) -> np.ndarray:
        pos, vel = float(raw[0]), float(raw[1])
        return np.array(
            [
                (pos - POS_LOW) / (POS_HIGH - POS_LOW) * 2 - 1,
                (vel - VEL_LOW) / (VEL_HIGH - VEL_LOW) * 2 - 1,
            ],
            dtype=np.float32,
        )

    def _reset(self):
        seed, self._pending_seed = self._pending_seed, None
        raw, info = self.gym_env.reset(seed=seed)
        self._raw = np.asarray(raw)
        return {"state": self.normalize(raw)}, {"pos": float(raw[0]), "success": False}

    def _step(self, action: Any):
        if isinstance(action, dict):
            action = action["action"]
        a = np.asarray(action)
        idx = int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))
        raw, reward, terminated, truncated, _ = self.gym_env.step(idx)
        self._raw = np.asarray(raw)
        obs = {"state": self.normalize(raw)}
        if self.reward_mode == "position":
            reward = float(obs["state"][0])
        info = {"pos": float(raw[0]), "success": bool(terminated)}
        return obs, float(reward), bool(terminated or truncated), bool(terminated), info

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        return {"pos": info["pos"], "max_pos": info["pos"], "success": float(info["success"])}

    def render(self) -> np.ndarray:
        """谷の曲線（sin(3x)）と車の位置。"""
        h, w = 32, 64
        img = np.full((h, w, 3), 30, dtype=np.uint8)
        xs = np.linspace(POS_LOW, POS_HIGH, w)
        ys = np.sin(3 * xs)
        rows = ((1 - (ys + 1) / 2) * (h - 4) + 2).astype(int)
        img[rows, np.arange(w)] = (120, 120, 120)
        goal_c = int((GOAL_POS - POS_LOW) / (POS_HIGH - POS_LOW) * (w - 1))
        img[:, goal_c] = (40, 180, 40)
        pos = float(self._raw[0])
        c = int(np.clip((pos - POS_LOW) / (POS_HIGH - POS_LOW) * (w - 1), 0, w - 1))
        r = int((1 - (np.sin(3 * pos) + 1) / 2) * (h - 4) + 2)
        img[max(r - 2, 0) : r + 1, max(c - 1, 0) : c + 2] = (255, 255, 255)
        return img

    def close(self) -> None:
        self.gym_env.close()
