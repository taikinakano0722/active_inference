"""既知で決定的な 2D ナビゲーション（実装したい環境.md の 3 章）。

遷移は決定的で、観測は位置に小さなガウスノイズを足しただけなので、情報利得の項はほぼ 0。
活用項（選好 C）だけで行動が決まるかを見る。

格子は size × size。行動は 左・右・上・下・停止 の 5 つ。外へ出る行動はその場に留まる。
観測
  pos  (2,)。位置を [-1, 1] に正規化し、N(0, σ_obs²) を足したもの
報酬（選好 p̃(o) = N(o; goal, pref_std²) の対数から定数を除いたもの）
  pref_sign · (−‖o − goal‖² / (2 pref_std²))
  goal（C の平均）、pref_sign（符号。−1 にすると goal を避ける）、pref_std（C の精度の逆）を設定で変える。
終了
  max_steps で打ち切り（終端はない）。goal に着いても終わらない。
log
  dist（goal までのマンハッタン距離）、at_goal、t_reach（初めて着いた時刻。着くまでは −1）、
  optimal_len（開始位置からの最短歩数。障害物がないのでマンハッタン距離）
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from active_inference.envs.base import ResetStepEnv
from active_inference.spaces import Space

# 行動番号: 0=左, 1=右, 2=上, 3=下, 4=停止
MOVES = ((-1, 0), (1, 0), (0, 1), (0, -1), (0, 0))


class Nav2D(ResetStepEnv):
    def __init__(
        self,
        size: int = 7,
        goal: Sequence[int] = (5, 5),
        start: Sequence[int] | None = (1, 1),
        pref_sign: float = 1.0,
        pref_std: float = 0.5,
        obs_std: float = 0.02,
        max_steps: int = 20,
        seed: int | None = None,
    ):
        self.size = int(size)
        self.goal = (int(goal[0]), int(goal[1]))
        # start が None なら毎回ランダム（goal 以外）
        self.start = None if start is None or len(start) == 0 else (int(start[0]), int(start[1]))
        self.pref_sign = float(pref_sign)
        self.pref_std = float(pref_std)
        self.obs_std = float(obs_std)
        self.max_steps = int(max_steps)
        self._rng = np.random.default_rng(seed)
        self._obs_spaces = {"pos": Space(np.float32, (2,))}
        self._act_spaces = {"action": Space(np.float32, (5,), discrete=True, n=5)}
        self._done = True
        self._info = {}
        self._p = (0, 0)
        self._t = 0
        self._t_reach = -1
        self._start = (0, 0)

    def normalize(self, p) -> np.ndarray:
        return np.asarray(p, dtype=np.float64) / (self.size - 1) * 2.0 - 1.0

    def move(self, p: tuple[int, int], a: int) -> tuple[int, int]:
        """決定的な遷移。oracle も使う。"""
        dx, dy = MOVES[a]
        x = int(np.clip(p[0] + dx, 0, self.size - 1))
        y = int(np.clip(p[1] + dy, 0, self.size - 1))
        return (x, y)

    def log_pref(self, o) -> float:
        """観測 o（正規化座標）の選好の対数（定数を除く）。報酬になる。"""
        d2 = float(np.sum(np.square(np.asarray(o, np.float64) - self.normalize(self.goal))))
        return self.pref_sign * (-d2 / (2.0 * self.pref_std**2))

    def manhattan(self, p) -> int:
        return abs(p[0] - self.goal[0]) + abs(p[1] - self.goal[1])

    def _obs(self) -> dict[str, np.ndarray]:
        o = self.normalize(self._p) + self._rng.normal(0.0, self.obs_std, size=2)
        return {"pos": o.astype(np.float32)}

    def _reset(self):
        if self.start is None:
            while True:
                p = (int(self._rng.integers(self.size)), int(self._rng.integers(self.size)))
                if p != self.goal:
                    break
        else:
            p = self.start
        self._p = self._start = p
        self._t = 0
        self._t_reach = 0 if p == self.goal else -1
        return self._obs(), self._make_info()

    def _step(self, action: Any):
        if isinstance(action, dict):
            action = action["action"]
        a = np.asarray(action)
        idx = int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))
        self._p = self.move(self._p, int(np.clip(idx, 0, 4)))
        self._t += 1
        if self._p == self.goal and self._t_reach < 0:
            self._t_reach = self._t
        obs = self._obs()
        reward = self.log_pref(obs["pos"])
        return obs, reward, self._t >= self.max_steps, False, self._make_info()

    def _make_info(self) -> dict[str, Any]:
        return {
            "position": self._p,
            "dist": self.manhattan(self._p),
            "t_reach": self._t_reach,
            "optimal_len": self.manhattan(self._start),
        }

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        return {
            "dist": float(info["dist"]),
            "at_goal": float(info["dist"] == 0),
            "t_reach": float(info["t_reach"]),
            "optimal_len": float(info["optimal_len"]),
        }

    def render(self) -> np.ndarray:
        cell = 6
        n = self.size
        img = np.full((n * cell, n * cell, 3), 30, dtype=np.uint8)

        def paint(p, color, pad=1):
            r = (n - 1 - p[1]) * cell
            c = p[0] * cell
            img[r + pad : r + cell - pad, c + pad : c + cell - pad] = color

        paint(self.goal, (40, 180, 40) if self.pref_sign > 0 else (180, 40, 40))
        paint(self._p, (255, 255, 255), pad=2)
        return img
