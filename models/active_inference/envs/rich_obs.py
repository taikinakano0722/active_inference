"""離散の状態を連続のベクトル観測にする部品（Misra et al. 2020 の Block MDP 型の観測）。

    x = W (v + ε),   ε ~ N(0, noise_std² I)

v は状態を表す疎なベクトル（one-hot を並べたもの）を d 次元まで 0 で埋めたもの。
W は正規化した Hadamard 行列 H_d / √d（直交行列なので、W^T x で v + ε に戻せる）。
d は 2 のべき乗。ε は等方的なので、W を掛ける前に足しても後に足しても分布は同じ。

Misra et al. は正規化しない Hadamard 行列を使うが、ここでは逆変換を W^T で書けるよう正規化した。
"""

from __future__ import annotations

import numpy as np

__all__ = ["next_pow2", "hadamard", "RichObs"]


def next_pow2(n: int) -> int:
    """n 以上の最小の 2 のべき乗。"""
    return 1 << max(0, int(n) - 1).bit_length()


def hadamard(d: int) -> np.ndarray:
    """正規化した Hadamard 行列 (d, d)。Sylvester の作り方。d は 2 のべき乗。"""
    if d < 1 or d & (d - 1):
        raise ValueError(f"d は 2 のべき乗にしてください（d={d}）。")
    h = np.ones((1, 1))
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


class RichObs:
    """長さ n の疎なベクトルを、d 次元の観測に写す。mix=False なら Hadamard を掛けない（埋めるだけ）。"""

    def __init__(self, n: int, noise_std: float = 0.0, mix: bool = True, dim: int | None = None):
        self.n = int(n)
        self.noise_std = float(noise_std)
        self.mix = bool(mix)
        if dim is None:
            dim = next_pow2(self.n) if self.mix else self.n
        if dim < self.n:
            raise ValueError(f"dim={dim} は n={self.n} 以上にしてください。")
        self.dim = int(dim)
        self.w = hadamard(self.dim) if self.mix else None

    def encode(self, v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = np.zeros(self.dim, np.float64)
        x[: self.n] = v
        if self.noise_std > 0:
            x = x + rng.normal(0.0, self.noise_std, self.dim)
        if self.w is not None:
            x = self.w @ x
        return x.astype(np.float32)

    def decode(self, x: np.ndarray) -> np.ndarray:
        """観測から v（＋ノイズ）を戻し、先頭 n 個を返す。"""
        x = np.asarray(x, np.float64).reshape(-1)
        if self.w is not None:
            x = self.w.T @ x
        return x[: self.n]
