"""EFE の各項の閉形式（実装したい環境.md の 0 章）。単位は nats。

深層モデルの推定器（efe/state_ig.py、efe/param_ig.py）と、oracle（analytic/oracle/）が
正しい値を出しているかを照合するための正解。numpy だけで書く。

| 関数 | 量 |
|---|---|
| state_ig_linear          | 線形ガウス s ~ N(m, σ_s²), o = s + ε, ε ~ N(0, σ_o²) の I(s; o) = ½ log(1 + σ_s²/σ_o²) |
| posterior_var            | 平均が未知（事前 N(m, v)、ノイズ σ² 既知）で n 回観測したあとの分散 |
| param_ig_mean            | 上の状況で、次の 1 回の観測が平均について与える情報 ½ log(1 + v_n/σ²) |
| expected_log_gauss_pref  | E_{o ~ N(m_q, v_q)}[log N(o; μ_C, σ_C²)]（ガウス選好の実用項） |
| mixture_entropy          | 1 次元の混合ガウスのエントロピー（Gauss–Hermite 求積） |
| mixture_mi               | 文脈 c が重み w で、y | c ~ N(μ_c, σ_c²) のときの I(c; y) = H[混合] − Σ w_c H[N_c] |
| mixture_mi_mc            | 同じ量のモンテカルロ推定（log p(y|c) − log p(y) の平均） |
"""

from __future__ import annotations

import numpy as np

LOG_2PI = float(np.log(2.0 * np.pi))

# Gauss–Hermite の節点と重み（∫ e^{-x²} f(x) dx ≈ Σ w_i f(x_i)）。
_GH_N = 64
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(_GH_N)


def gaussian_entropy(std) -> np.ndarray:
    """N(·, std²) のエントロピー ½ log(2πe σ²)。"""
    std = np.asarray(std, dtype=np.float64)
    return 0.5 * (LOG_2PI + 1.0) + np.log(std)


def gaussian_logpdf(x, mean, std) -> np.ndarray:
    x, mean, std = (np.asarray(a, dtype=np.float64) for a in (x, mean, std))
    return -0.5 * (LOG_2PI + 2.0 * np.log(std) + np.square((x - mean) / std))


def state_ig_linear(var_s, var_o) -> np.ndarray:
    """線形ガウスの状態の情報利得 I(s; o) = ½ log(1 + σ_s²/σ_o²)。"""
    return 0.5 * np.log1p(np.asarray(var_s, np.float64) / np.asarray(var_o, np.float64))


def posterior_var(v, sigma2, n) -> np.ndarray:
    """事前 N(m, v) の平均を、ノイズ σ² の観測 n 回で更新したあとの分散 1 / (1/v + n/σ²)。"""
    v, sigma2, n = (np.asarray(a, dtype=np.float64) for a in (v, sigma2, n))
    return 1.0 / (1.0 / v + n / sigma2)


def posterior_update(m, v, y, sigma2) -> tuple[float, float]:
    """平均が未知のガウスの共役更新。観測 y 1 つで (平均, 分散) を返す。"""
    v_new = 1.0 / (1.0 / v + 1.0 / sigma2)
    m_new = v_new * (m / v + y / sigma2)
    return float(m_new), float(v_new)


def param_ig_mean(v, sigma2, n=0) -> np.ndarray:
    """n 回観測したあと、次の 1 回が平均について与える情報 ½ log(1 + v_n/σ²)。n について単調に減る。"""
    return 0.5 * np.log1p(posterior_var(v, sigma2, n) / np.asarray(sigma2, np.float64))


def expected_log_gauss_pref(m_q, v_q, mu_c, var_c) -> np.ndarray:
    """E_{o ~ N(m_q, v_q)}[log N(o; μ_C, σ_C²)] = −½ log(2π σ_C²) − ((m_q − μ_C)² + v_q) / (2 σ_C²)。"""
    m_q, v_q, mu_c, var_c = (np.asarray(a, dtype=np.float64) for a in (m_q, v_q, mu_c, var_c))
    return -0.5 * (LOG_2PI + np.log(var_c)) - (np.square(m_q - mu_c) + v_q) / (2.0 * var_c)


def _mixture_logpdf(y, weights, means, stds) -> np.ndarray:
    """y: (...,) → (...,)。log Σ_c w_c N(y; μ_c, σ_c²)。"""
    y = np.asarray(y, dtype=np.float64)[..., None]
    w = np.asarray(weights, dtype=np.float64)
    comp = gaussian_logpdf(y, means, stds) + np.log(np.maximum(w, 1e-300))
    mx = np.max(comp, axis=-1, keepdims=True)
    return (mx + np.log(np.sum(np.exp(comp - mx), axis=-1, keepdims=True)))[..., 0]


def mixture_entropy(weights, means, stds) -> float:
    """1 次元の混合ガウスのエントロピー H[Σ w_c N(μ_c, σ_c²)]。成分ごとに Gauss–Hermite で積分する。"""
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    sd = np.asarray(stds, dtype=np.float64)
    total = 0.0
    for wc, mc, sc in zip(w, mu, sd):
        if wc <= 0:
            continue
        # E_{y~N(mc, sc²)}[log p(y)] = (1/√π) Σ_i w_i log p(mc + √2 sc x_i)
        y = mc + np.sqrt(2.0) * sc * _GH_X
        total += wc * np.sum(_GH_W * _mixture_logpdf(y, w, mu, sd)) / np.sqrt(np.pi)
    return float(-total)


def mixture_mi(weights, means, stds) -> float:
    """I(c; y) = H[Σ w_c N(μ_c, σ_c²)] − Σ_c w_c H[N(μ_c, σ_c²)]。平均が同じなら 0（ノイズTV）。"""
    w = np.asarray(weights, dtype=np.float64)
    cond = float(np.sum(w * gaussian_entropy(np.asarray(stds, np.float64))))
    return max(mixture_entropy(weights, means, stds) - cond, 0.0)


def mixture_mi_mc(weights, means, stds, n: int, rng: np.random.Generator) -> float:
    """I(c; y) のモンテカルロ推定。c ~ w, y ~ N(μ_c, σ_c²) を n 個引き、log p(y|c) − log p(y) を平均する。"""
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    sd = np.asarray(stds, dtype=np.float64)
    c = rng.choice(len(w), size=n, p=w / w.sum())
    y = rng.normal(mu[c], sd[c])
    return float(np.mean(gaussian_logpdf(y, mu[c], sd[c]) - _mixture_logpdf(y, w, mu, sd)))
