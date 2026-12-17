"""連続観測の T 迷路（実装したい環境.md の 1 章と 4 章）。

位置は 中央・手がかり腕・左腕・右腕 の 4 つに、任意でノイズTV腕とおとり手がかり腕を足す。
行動は移動先（one-hot）。どの位置からどの位置へも 1 歩で動ける（pymdp の T 迷路と同じ）。
隠れ状態は文脈 c ∈ {L, R}。エピソードごとに等確率で決まり、報酬のある腕を決める。

観測
  position  今いる位置の one-hot（位置は見えている）
  y         連続値 (1,)。位置ごとに分布が違う
              手がかり腕   N(μ_c, σ_cue²)。μ_L = −cue_mean、μ_R = +cue_mean。c について情報がある
              ノイズTV腕   N(0, σ_big²)。分散は大きいが c とは無関係（情報利得は 0）
              おとり腕     N(decoy_mean, σ_cue²)。平均が c に依らない（情報利得は 0。4 章）
              それ以外     N(0, σ²)
報酬と終了
  左右の腕に入ったら終わる（終端）。正しい腕は +reward、逆の腕は punish。
  max_steps 歩で腕に入らなければ打ち切り。
log（エピソードで max を取ると「訪れたか」になる）
  context（L=0, R=1）、at_cue、at_tv、at_decoy、at_left、at_right、success、fail、
  y_info（その位置の y が c について持つ情報量 I(c; y)。手がかり腕だけ正）
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic.gaussian import mixture_mi
from active_inference.envs.base import ResetStepEnv
from active_inference.spaces import Space

CENTER, CUE, LEFT, RIGHT = 0, 1, 2, 3
NAMES = ("center", "cue", "left", "right", "tv", "decoy")


class TMaze(ResetStepEnv):
    def __init__(
        self,
        sigma: float = 0.1,
        sigma_cue: float = 0.3,
        sigma_big: float = 3.0,
        cue_mean: float = 1.0,
        decoy_mean: float = 0.5,
        noise_tv: bool = False,
        decoy: bool = False,
        reward: float = 1.0,
        punish: float = -1.0,
        max_steps: int = 4,
        seed: int | None = None,
    ):
        self.sigma = float(sigma)
        self.sigma_cue = float(sigma_cue)
        self.sigma_big = float(sigma_big)
        self.cue_mean = float(cue_mean)
        self.decoy_mean = float(decoy_mean)
        self.noise_tv = bool(noise_tv)
        self.decoy = bool(decoy)
        self.reward_value = float(reward)
        self.punish = float(punish)
        self.max_steps = int(max_steps)
        self._rng = np.random.default_rng(seed)

        # 位置の番号。TV とおとりは、あるときだけ後ろに足す。
        names = ["center", "cue", "left", "right"]
        if self.noise_tv:
            names.append("tv")
        if self.decoy:
            names.append("decoy")
        self.positions: tuple[str, ...] = tuple(names)
        self.index = {n: i for i, n in enumerate(names)}
        self.n_pos = len(names)

        self._obs_spaces = {
            "position": Space(np.float32, (self.n_pos,)),
            "y": Space(np.float32, (1,)),
        }
        self._act_spaces = {
            "action": Space(np.float32, (self.n_pos,), discrete=True, n=self.n_pos),
        }
        # 位置ごとの I(c; y)。log/y_info に使う。分布は固定なので先に計算しておく。
        self._y_info = [self.y_information(p) for p in range(self.n_pos)]
        self._done = True
        self._info = {}
        self._pos = CENTER
        self._context = 0
        self._t = 0

    # --- 観測の分布（oracle と scripted も使う） ---

    def y_params(self, pos: int, context: int) -> tuple[float, float]:
        """位置 pos・文脈 context での y の (平均, 標準偏差)。"""
        name = self.positions[pos]
        if name == "cue":
            return (-self.cue_mean if context == 0 else self.cue_mean), self.sigma_cue
        if name == "tv":
            return 0.0, self.sigma_big
        if name == "decoy":
            return self.decoy_mean, self.sigma_cue
        return 0.0, self.sigma

    def y_information(self, pos: int) -> float:
        """位置 pos の y が文脈について持つ情報量 I(c; y)（文脈が等確率のとき）。"""
        (m0, s0), (m1, s1) = self.y_params(pos, 0), self.y_params(pos, 1)
        return mixture_mi([0.5, 0.5], [m0, m1], [s0, s1])

    @property
    def context(self) -> int:
        return self._context

    def _obs(self) -> dict[str, np.ndarray]:
        one_hot = np.zeros(self.n_pos, dtype=np.float32)
        one_hot[self._pos] = 1.0
        mean, std = self.y_params(self._pos, self._context)
        y = np.array([self._rng.normal(mean, std)], dtype=np.float32)
        return {"position": one_hot, "y": y}

    def _reset(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._context = int(self._rng.random() < 0.5)
        self._pos = CENTER
        self._t = 0
        return self._obs(), self._make_info(outcome=None)

    def _action_to_pos(self, action: Any) -> int:
        if isinstance(action, dict):
            action = action["action"]
        a = np.asarray(action)
        idx = int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))
        return int(np.clip(idx, 0, self.n_pos - 1))

    def _step(self, action: Any):
        self._pos = self._action_to_pos(action)
        self._t += 1
        reward, outcome, terminal = 0.0, None, False
        if self._pos in (LEFT, RIGHT):
            correct = (self._pos == LEFT) == (self._context == 0)
            reward = self.reward_value if correct else self.punish
            outcome = "success" if correct else "fail"
            terminal = True
        is_last = terminal or self._t >= self.max_steps
        return self._obs(), reward, is_last, terminal, self._make_info(outcome)

    def _make_info(self, outcome: str | None) -> dict[str, Any]:
        return {
            "position": self.positions[self._pos],
            "context": "L" if self._context == 0 else "R",
            "outcome": outcome,
            "t": self._t,
        }

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        pos = info["position"]
        return {
            "context": float(self._context),
            "at_cue": float(pos == "cue"),
            "at_tv": float(pos == "tv"),
            "at_decoy": float(pos == "decoy"),
            "at_left": float(pos == "left"),
            "at_right": float(pos == "right"),
            "success": float(info["outcome"] == "success"),
            "fail": float(info["outcome"] == "fail"),
            "y_info": float(self._y_info[self._pos]),
        }

    def render(self) -> np.ndarray:
        """T 字の絵。1 マス 8 画素。左右の腕は正解が緑・不正解が赤、自分は白。"""
        cell = 8
        # 列: 左腕, 中央, 右腕, TV, おとり / 行: 上段（腕）, 中段（中央）, 下段（手がかり）
        layout = {"left": (0, 0), "right": (0, 2), "center": (1, 1), "cue": (2, 1), "tv": (1, 3), "decoy": (2, 3)}
        img = np.full((3 * cell, 4 * cell, 3), 30, dtype=np.uint8)
        colors = {
            "center": (90, 90, 90),
            "cue": (60, 60, 220),
            "tv": (200, 120, 0),
            "decoy": (150, 60, 150),
            "left": (40, 180, 40) if self._context == 0 else (180, 40, 40),
            "right": (40, 180, 40) if self._context == 1 else (180, 40, 40),
        }
        for name in self.positions:
            r, c = layout[name]
            img[r * cell + 1 : (r + 1) * cell - 1, c * cell + 1 : (c + 1) * cell - 1] = colors[name]
        r, c = layout[self.positions[self._pos]]
        img[r * cell + 3 : (r + 1) * cell - 3, c * cell + 3 : (c + 1) * cell - 3] = (255, 255, 255)
        return img
