"""カテゴリ分布の確率 θ に Dirichlet 事前 Dir(α) を置いたときの式（Sun, Gomez, Schmidhuber 2011）。

次の状態 s' ~ Cat(θ)、θ ~ Dir(α) のとき

  予測分布          p̄_i = α_i / α_0                 （α_0 = Σ_i α_i）
  θ についての情報利得  I(θ; s') = H[p̄] − E_θ H[Cat(θ)]
                    = −Σ_i p̄_i ln p̄_i − ψ(α_0 + 1) + Σ_i p̄_i ψ(α_i + 1)

ψ はディガンマ関数。E_θ[θ_i ln θ_i] = p̄_i (ψ(α_i + 1) − ψ(α_0 + 1)) から出る。
一度も観測していない（α が事前のまま）ときが最大で、同じ結果を n 回観測すると、n が大きいところで
およそ 1/n で減る。

α_i = 0 の成分は「起こりえない結果」として扱う（p̄_i = 0 で、和に寄与しない）。
遷移の候補が状態ごとに違うとき、候補でない成分を 0 にした配列をそのまま渡せる。
すべての関数は最後の軸を結果の軸とし、前の軸はそのまま残す。単位は nats。
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma

__all__ = ["mean", "entropy", "expected_entropy", "info_gain"]


def mean(alpha: np.ndarray) -> np.ndarray:
    """予測分布 p̄ = α / α_0。"""
    a = np.asarray(alpha, np.float64)
    return a / a.sum(-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    """カテゴリ分布のエントロピー H[p]（0 の成分は 0 ln 0 = 0）。"""
    p = np.asarray(p, np.float64)
    pos = p > 0
    return -np.sum(np.where(pos, p * np.log(np.where(pos, p, 1.0)), 0.0), -1)


def expected_entropy(alpha: np.ndarray) -> np.ndarray:
    """E_θ H[Cat(θ)] = ψ(α_0 + 1) − Σ_i p̄_i ψ(α_i + 1)。"""
    a = np.asarray(alpha, np.float64)
    a0 = a.sum(-1)
    p = a / a0[..., None]
    return digamma(a0 + 1.0) - np.sum(np.where(a > 0, p * digamma(a + 1.0), 0.0), -1)


def info_gain(alpha: np.ndarray) -> np.ndarray:
    """次の結果を 1 つ観測したときの、θ についての期待情報利得 I(θ; s')。"""
    return np.maximum(entropy(mean(alpha)) - expected_entropy(alpha), 0.0)
