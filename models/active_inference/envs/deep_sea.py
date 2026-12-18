"""Deep Sea（Osband et al. 2020「Behaviour Suite for Reinforcement Learning」）。

bsuite の bsuite/environments/deep_sea.py（Copyright 2019 DeepMind Technologies Limited、
Apache License 2.0。reference_codes/bsuite）をもとに、このプロジェクトの環境の契約（envs/base.py）で書き直した。

構造
  N×N の格子。左上 (行 0, 列 0) から始まり、毎歩かならず 1 行下に落ちる。
  行動は 2 つ。どちらが「右」かはマスごとにランダムに決まっていて（right_action[行, 列]）、
  エピソードをまたいで変わらない（mapping_seed で決まる）。
    右   確率 1 − slip_prob で列 +1。slip_prob で列はそのまま（bsuite の確率版の「右の失敗」）
    左   列 −1（列 0 では 0 のまま）
  右下 (N−1, N−1) に着くには、N−1 回続けて「右」を選び、しかも 1 回も失敗しない必要がある。
  一様な行動で着く確率は (½ (1 − slip_prob))^(N−1)。

bsuite との違い
  - エピソードは N−1 歩で、最後の観測は最下行の位置（bsuite は N 歩で、最後の観測はすべて 0）。
    最後の歩の遷移も観測で分かるようにするため。
  - slip_prob を引数にした（bsuite は決定的か 1/N の二択）。0 で決定的。既定は bsuite と同じ 1/N。
    決定的だと RSSM の z に情報が乗らない（InfoGrid と同じ）ので、検証では 0.1〜0.2 を勧める。
  - 報酬は既定で常に 0（reward=False）。reward=True なら右下に着いた歩で +1。
    bsuite の移動コストと、確率版で両端に足す N(0, 1) のノイズは入れていない。

観測 "grid"
  obs_mode="onehot"   位置の one-hot（N² 次元。行 × N + 列）に、noise_std のガウスノイズを足したもの
  obs_mode="hadamard" それを正規化した Hadamard 行列で混ぜたもの（envs/rich_obs.py。2 のべき乗の次元）
  decode(x) で観測から (行, 列) を読める（oracle が使う）。

log
  row、col、on_path（列 = 行。ここまで右を選び続け、失敗もしていない）、at_goal（右下に着いた）、
  slipped（この歩で右が失敗した）、went_right（この歩で右を選んだ）、
  coverage（行ける (行, 列, 行動) のうち、これまでの全エピソードで一度でも試したものの割合）
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from active_inference.envs.base import ResetStepEnv
from active_inference.envs.rich_obs import RichObs
from active_inference.spaces import Space

__all__ = ["DeepSea"]


class DeepSea(ResetStepEnv):
    def __init__(
        self,
        size: int = 10,
        slip_prob: float | None = None,
        mapping_seed: int | None = None,
        randomize_actions: bool = True,
        reward: bool = False,
        obs_mode: Literal["onehot", "hadamard"] = "onehot",
        noise_std: float = 0.0,
        seed: int | None = None,
    ):
        if size < 2:
            raise ValueError("size は 2 以上にしてください。")
        if obs_mode not in ("onehot", "hadamard"):
            raise ValueError("obs_mode は 'onehot' か 'hadamard' にしてください。")
        self.size = n = int(size)
        self.slip_prob = 1.0 / n if slip_prob is None else float(slip_prob)
        if not 0.0 <= self.slip_prob < 1.0:
            raise ValueError("slip_prob は [0, 1) にしてください。")
        self.reward = bool(reward)
        self.obs_mode = obs_mode
        self.max_steps = n - 1
        self._rng = np.random.default_rng(seed)

        # right_action[行, 列]: そのマスで「右」になる行動の番号。エピソードをまたいで固定。
        if randomize_actions:
            mrng = np.random.default_rng(seed if mapping_seed is None else mapping_seed)
            self.right_action = mrng.integers(0, 2, size=(n, n))
        else:
            self.right_action = np.ones((n, n), dtype=np.int64)

        self.rich = RichObs(n * n, noise_std=noise_std, mix=obs_mode == "hadamard")
        self._obs_spaces = {"grid": Space(np.float32, (self.rich.dim,))}
        self._act_spaces = {"action": Space(np.float32, (2,), discrete=True, n=2)}

        # 記録用: これまでに試した (行, 列, 行動)。エピソードをまたいで残す。
        self._tried = np.zeros((n, n, 2), bool)
        self._row = 0
        self._col = 0
        self._done = True
        self._info = {}

    # --- 構造（oracle とテストも使う） ---

    @property
    def obs_key(self) -> str:
        return "grid"

    def next_cols(self, col: int) -> tuple[int, ...]:
        """列 col から 1 歩で行ける列（行動と失敗によらない候補の集合）。"""
        return tuple(sorted({max(col - 1, 0), col, min(col + 1, self.size - 1)}))

    def transition_probs(self, row: int, col: int, action: int) -> np.ndarray:
        """真の遷移確率。次の列についての (N,) の配列（次の行は row + 1）。"""
        p = np.zeros(self.size)
        if int(action) == int(self.right_action[row, col]):
            p[min(col + 1, self.size - 1)] += 1.0 - self.slip_prob
            p[col] += self.slip_prob
        else:
            p[max(col - 1, 0)] += 1.0
        return p

    def decode(self, x: np.ndarray) -> tuple[int, int]:
        """観測から (行, 列) を読む。"""
        idx = int(np.argmax(self.rich.decode(x)))
        return divmod(idx, self.size)

    @property
    def position(self) -> tuple[int, int]:
        return (self._row, self._col)

    def coverage(self) -> float:
        """行ける (行, 列, 行動)（列 ≤ 行、最下行を除く）のうち、一度でも試したものの割合。"""
        rows, cols = np.tril_indices(self.size - 1)
        return float(self._tried[rows, cols].mean())

    # --- 契約 ---

    def _obs(self) -> dict[str, np.ndarray]:
        v = np.zeros(self.size * self.size)
        v[self._row * self.size + self._col] = 1.0
        return {"grid": self.rich.encode(v, self._rng)}

    def _action_to_idx(self, action: Any) -> int:
        if isinstance(action, dict):
            action = action["action"]
        a = np.asarray(action)
        idx = int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))
        return int(np.clip(idx, 0, 1))

    def _reset(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._row, self._col = 0, 0
        return self._obs(), self._make_info(went_right=False, slipped=False)

    def _step(self, action: Any):
        a = self._action_to_idx(action)
        self._tried[self._row, self._col, a] = True
        went_right = a == int(self.right_action[self._row, self._col])
        slipped = False
        if went_right:
            if self._rng.random() < self.slip_prob:
                slipped = True
            else:
                self._col = min(self._col + 1, self.size - 1)
        else:
            self._col = max(self._col - 1, 0)
        self._row += 1
        at_goal = self._row == self.size - 1 and self._col == self.size - 1
        reward = 1.0 if (self.reward and at_goal) else 0.0
        is_last = self._row >= self.size - 1
        return self._obs(), reward, is_last, is_last, self._make_info(went_right, slipped)

    def _make_info(self, went_right: bool, slipped: bool) -> dict[str, Any]:
        return {
            "position": (self._row, self._col),
            "went_right": bool(went_right),
            "slipped": bool(slipped),
        }

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        row, col = info["position"]
        return {
            "row": float(row),
            "col": float(col),
            "on_path": float(row == col),
            "at_goal": float(row == self.size - 1 and col == self.size - 1),
            "slipped": float(info["slipped"]),
            "went_right": float(info["went_right"]),
            "coverage": self.coverage(),
        }

    def render(self) -> np.ndarray:
        """1 マス 8 画素。行けるマス（列 ≤ 行）は灰、右下は緑、自分は白。"""
        cell, n = 8, self.size
        img = np.full((n * cell, n * cell, 3), 20, dtype=np.uint8)
        for r in range(n):
            for c in range(r + 1):
                color = (40, 160, 40) if (r, c) == (n - 1, n - 1) else (70, 70, 70)
                img[r * cell + 1 : (r + 1) * cell - 1, c * cell + 1 : (c + 1) * cell - 1] = color
        r, c = self._row, self._col
        img[r * cell + 2 : (r + 1) * cell - 2, c * cell + 2 : (c + 1) * cell - 2] = (255, 255, 255)
        return img
