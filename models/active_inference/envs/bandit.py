"""ガウス多腕バンディット（実装したい環境.md の 2 章）。

選んだ腕は行動そのもので分かっているので、隠れ状態はない（状態の情報利得は構造上 0）。
未知なのは腕ごとの平均 μ_k だけで、パラメータの情報利得だけを取り出せる。

観測
  value  直前に引いた腕の結果 r ~ N(μ_k, σ_k²)。(1,)。やり直し直後は 0。
         世界モデルの潜在に r が入るよう、報酬とは別に観測にも入れる（報酬はエンコードしない）。
報酬（選好 p̃(r) の対数。実用項はこの期待値になる）
  pref=linear  λ r（p̃(r) ∝ exp(λ r)）
  pref=gauss   log N(r; r*, σ_C²) から定数を除いたもの −(r − r*)² / (2 σ_C²)
終了
  length 回引いたら打ち切り。μ_k はエピソードをまたいで変わらない（学習が持ち越せる）。
  swap_at > 0 なら、環境を作ってから合計 swap_at 回引いた時点で μ を逆順に並べ替える（非定常テスト）。
log
  arm（引いた腕）、regret（μ* − μ_a）、best（最良の腕なら 1）、noisy（最も σ の大きい腕なら 1）、swapped、
  info_gain_true（σ_k と事前から計算した、その腕の 1 回目の情報利得 ½ log(1 + v/σ_k²)）
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from active_inference.envs.base import ResetStepEnv
from active_inference.spaces import Space

DEFAULT_MEANS = (0.0, 0.3, 0.6, 1.0, 0.5)
# 最後の腕は「高ノイズで平均は凡庸」。正しいベイズ学習なら引き寄せられない。
DEFAULT_STDS = (0.5, 0.5, 0.5, 0.5, 3.0)


class GaussianBandit(ResetStepEnv):
    def __init__(
        self,
        means: Sequence[float] = DEFAULT_MEANS,
        stds: Sequence[float] = DEFAULT_STDS,
        length: int = 100,
        pref: str = "linear",
        lam: float = 1.0,
        pref_target: float = 1.0,
        pref_std: float = 0.5,
        prior_var: float = 1.0,
        swap_at: int = 0,
        seed: int | None = None,
    ):
        if len(means) != len(stds):
            raise ValueError("means と stds の長さをそろえてください。")
        if pref not in ("linear", "gauss"):
            raise ValueError(f"pref は linear か gauss: {pref}")
        self.means = np.asarray(means, dtype=np.float64)
        self.stds = np.asarray(stds, dtype=np.float64)
        self.k = len(self.means)
        self.length = int(length)
        self.pref = pref
        self.lam = float(lam)
        self.pref_target = float(pref_target)
        self.pref_std = float(pref_std)
        self.prior_var = float(prior_var)
        self.swap_at = int(swap_at)
        self._rng = np.random.default_rng(seed)
        self._obs_spaces = {"value": Space(np.float32, (1,))}
        self._act_spaces = {"action": Space(np.float32, (self.k,), discrete=True, n=self.k)}
        self._done = True
        self._info = {}
        self._t = 0
        self.total_pulls = 0
        self.swapped = False

    def reward_of(self, r: float) -> float:
        """観測 r の選好の対数（報酬）。"""
        if self.pref == "linear":
            return self.lam * r
        return -((r - self.pref_target) ** 2) / (2.0 * self.pref_std**2)

    def expected_reward(self, arm: int) -> float:
        """腕 arm の報酬の期待値（真の μ・σ で）。regret の基準。"""
        m, s = self.means[arm], self.stds[arm]
        if self.pref == "linear":
            return self.lam * m
        return -((m - self.pref_target) ** 2 + s**2) / (2.0 * self.pref_std**2)

    @property
    def best_arm(self) -> int:
        return int(np.argmax([self.expected_reward(a) for a in range(self.k)]))

    def _reset(self):
        self._t = 0
        return {"value": np.zeros(1, np.float32)}, {"arm": None}

    def _step(self, action: Any):
        if isinstance(action, dict):
            action = action["action"]
        a = np.asarray(action)
        arm = int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))
        r = float(self._rng.normal(self.means[arm], self.stds[arm]))
        best = self.best_arm
        regret = self.expected_reward(best) - self.expected_reward(arm)
        self._t += 1
        self.total_pulls += 1
        if self.swap_at > 0 and not self.swapped and self.total_pulls >= self.swap_at:
            self.means = self.means[::-1].copy()
            self.stds = self.stds[::-1].copy()
            self.swapped = True
        info = {"arm": arm, "r": r, "regret": regret, "best": arm == best}
        is_last = self._t >= self.length
        return {"value": np.array([r], np.float32)}, self.reward_of(r), is_last, False, info

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        if info["arm"] is None:
            return {}
        arm = info["arm"]
        return {
            "arm": float(arm),
            "regret": float(info["regret"]),
            "best": float(info["best"]),
            "noisy": float(arm == int(np.argmax(self.stds))),
            "swapped": float(self.swapped),
            "info_gain_true": float(0.5 * np.log1p(self.prior_var / self.stds[arm] ** 2)),
        }

    def render(self) -> np.ndarray:
        """腕ごとの棒。高さは μ（0 を中央）、直前に引いた腕は白。"""
        h, w = 32, 8 * self.k
        img = np.full((h, w, 3), 30, dtype=np.uint8)
        lo, hi = min(self.means.min(), -1.0), max(self.means.max(), 1.0)
        arm = self._info.get("arm") if self._info else None
        for k, m in enumerate(self.means):
            top = int((hi - m) / (hi - lo) * (h - 1))
            color = (255, 255, 255) if k == arm else (60, 160, 220)
            img[top:, 8 * k + 1 : 8 * k + 7] = color
        return img
