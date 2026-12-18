"""Diabolical Combination Lock（Misra, Henaff, Krishnamurthy, Langford 2020「Kinematic State
Abstraction and Provably Efficient Rich-Observation Reinforcement Learning」）。

構造
  段 h = 0, 1, …, H。各段に状態が 3 つ: 良い状態 A・B と、悪い状態 C。
  段 0 は A か B から等確率で始まる。行動は K 個。
    良い状態 (h, A/B)  正解の行動 lock[h, A/B] なら、次の段の A か B へ等確率で進む。
                       それ以外の行動なら次の段の C へ落ちる。
    悪い状態 (h, C)    どの行動でも次の段の C（二度と戻れない）。
  正解の行動表 lock は lock_seed で決まり、エピソードをまたいで変わらない。
  H 歩で終わる（stop_on_bad=True なら C に落ちた歩で終わる）。
  一様な行動で最後まで良い状態にいる確率は (1/K)^H。

観測 "x"
  v = [状態の one-hot（A, B, C の 3 次元）, 段の one-hot（H+1 次元）] を、2 のべき乗の次元 d に 0 で埋め、
  分散 noise_var のガウスノイズを足して、正規化した Hadamard 行列で混ぜる（envs/rich_obs.py）。
  d = 2^⌈log₂(H+4)⌉（論文と同じ）。mix=False なら混ぜない（デバッグ用）。
  decode(x) で観測から (段, 状態) を読める（oracle が使う）。

論文との違い
  - 報酬は既定で常に 0（reward=False）。reward=True なら、最後の段で良い状態にいる歩で +1。
    論文の、C に落ちたときの小さな報酬（反形成報酬）は入れていない。
  - Hadamard 行列を正規化した（逆変換を転置で書くため。envs/rich_obs.py）。

log
  depth（今の段）、alive（良い状態にいるか）、good_depth（このエピソードで良い状態にいた最も深い段）、
  at_goal（最後の段で良い状態）、fell（この歩で C に落ちた）、correct（この歩で正解の行動を選んだ）、
  coverage（良い状態での (段, 状態, 行動) のうち、これまでの全エピソードで一度でも試したものの割合）
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.envs.base import ResetStepEnv
from active_inference.envs.rich_obs import RichObs, next_pow2
from active_inference.spaces import Space

__all__ = ["CombinationLock", "GOOD_A", "GOOD_B", "BAD"]

GOOD_A, GOOD_B, BAD = 0, 1, 2
NAMES = ("A", "B", "C")


class CombinationLock(ResetStepEnv):
    def __init__(
        self,
        horizon: int = 8,
        n_actions: int = 4,
        noise_var: float = 0.1,
        mix: bool = True,
        lock_seed: int | None = None,
        reward: bool = False,
        stop_on_bad: bool = False,
        seed: int | None = None,
    ):
        if horizon < 1 or n_actions < 2:
            raise ValueError("horizon は 1 以上、n_actions は 2 以上にしてください。")
        self.horizon = int(horizon)
        self.n_actions = int(n_actions)
        self.noise_var = float(noise_var)
        self.reward = bool(reward)
        self.stop_on_bad = bool(stop_on_bad)
        self.max_steps = self.horizon
        self._rng = np.random.default_rng(seed)

        # lock[h, k]: 段 h の良い状態 k（A=0, B=1）での正解の行動。エピソードをまたいで固定。
        lrng = np.random.default_rng(seed if lock_seed is None else lock_seed)
        self.lock = lrng.integers(0, self.n_actions, size=(self.horizon, 2))

        n = 3 + self.horizon + 1
        dim = next_pow2(n) if mix else n
        self.rich = RichObs(n, noise_std=float(np.sqrt(self.noise_var)), mix=mix, dim=dim)
        self._obs_spaces = {"x": Space(np.float32, (self.rich.dim,))}
        self._act_spaces = {"action": Space(np.float32, (self.n_actions,), discrete=True, n=self.n_actions)}

        # 記録用: これまでに試した (段, 良い状態, 行動)。エピソードをまたいで残す。
        self._tried = np.zeros((self.horizon, 2, self.n_actions), bool)
        self._h = 0
        self._k = GOOD_A
        self._good_depth = 0
        self._done = True
        self._info = {}

    # --- 構造（oracle とテストも使う） ---

    @property
    def obs_key(self) -> str:
        return "x"

    def transition_probs(self, h: int, k: int, action: int) -> np.ndarray:
        """真の遷移確率。次の段の (A, B, C) についての (3,) の配列。"""
        if k != BAD and int(action) == int(self.lock[h, k]):
            return np.array([0.5, 0.5, 0.0])
        return np.array([0.0, 0.0, 1.0])

    def decode(self, x: np.ndarray) -> tuple[int, int]:
        """観測から (段, 状態) を読む。"""
        v = self.rich.decode(x)
        k = int(np.argmax(v[:3]))
        h = int(np.argmax(v[3 : 3 + self.horizon + 1]))
        return h, k

    @property
    def state(self) -> tuple[int, int]:
        return (self._h, self._k)

    def coverage(self) -> float:
        """良い状態での (段, 状態, 行動) のうち、一度でも試したものの割合。"""
        return float(self._tried.mean())

    # --- 契約 ---

    def _obs(self) -> dict[str, np.ndarray]:
        v = np.zeros(self.rich.n)
        v[self._k] = 1.0
        v[3 + self._h] = 1.0
        return {"x": self.rich.encode(v, self._rng)}

    def _action_to_idx(self, action: Any) -> int:
        if isinstance(action, dict):
            action = action["action"]
        a = np.asarray(action)
        idx = int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))
        return int(np.clip(idx, 0, self.n_actions - 1))

    def _reset(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._h = 0
        self._k = int(self._rng.integers(0, 2))
        self._good_depth = 0
        return self._obs(), self._make_info(correct=False, fell=False)

    def _step(self, action: Any):
        a = self._action_to_idx(action)
        was_good = self._k != BAD
        if was_good:
            self._tried[self._h, self._k, a] = True
        correct = was_good and a == int(self.lock[self._h, self._k])
        if correct:
            self._k = int(self._rng.integers(0, 2))
        else:
            self._k = BAD
        self._h += 1
        if self._k != BAD:
            self._good_depth = self._h
        fell = was_good and self._k == BAD
        at_goal = self._h == self.horizon and self._k != BAD
        reward = 1.0 if (self.reward and at_goal) else 0.0
        is_last = self._h >= self.horizon or (self.stop_on_bad and self._k == BAD)
        return self._obs(), reward, is_last, is_last, self._make_info(correct, fell)

    def _make_info(self, correct: bool, fell: bool) -> dict[str, Any]:
        return {
            "state": (self._h, NAMES[self._k]),
            "good_depth": self._good_depth,
            "correct": bool(correct),
            "fell": bool(fell),
        }

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        h, name = info["state"]
        alive = name != "C"
        return {
            "depth": float(h),
            "alive": float(alive),
            "good_depth": float(info["good_depth"]),
            "at_goal": float(alive and h == self.horizon),
            "fell": float(info["fell"]),
            "correct": float(info["correct"]),
            "coverage": self.coverage(),
        }

    def render(self) -> np.ndarray:
        """横に段、縦に A・B・C。A・B は灰、C は赤、自分は白。1 マス 8 画素。"""
        cell, w = 8, self.horizon + 1
        img = np.full((3 * cell, w * cell, 3), 20, dtype=np.uint8)
        for h in range(w):
            for k in range(3):
                color = (150, 40, 40) if k == BAD else (70, 70, 70)
                img[k * cell + 1 : (k + 1) * cell - 1, h * cell + 1 : (h + 1) * cell - 1] = color
        h, k = self._h, self._k
        img[k * cell + 2 : (k + 1) * cell - 2, h * cell + 2 : (h + 1) * cell - 2] = (255, 255, 255)
        return img
