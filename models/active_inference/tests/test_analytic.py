"""実装したい環境.md の 0 章。EFE の各項の数値を、線形ガウスの解析解と照合する。

- 状態の情報利得: 深層モデルの kl_mc と同じ形（観測を引き、KL(事後‖事前) を平均する）を
  efe/state_ig.gaussian_kl で計算し、½ log(1 + σ_s²/σ_o²) と比べる。サンプル数を変えて偏りとばらつきも見る。
- 混合ガウス（T 迷路の手がかり）の I(c; y): 求積とモンテカルロが一致し、平均が同じならノイズが大きくても 0。
- パラメータの情報利得: ½ log(1 + v_n/σ²) が観測回数 n について単調に減る。
  推定器（JRD・OPAX・P2E）との照合は tests/test_param_ig.py が済ませているので、ここでは繰り返さない。
- 活用項: ガウスどうしの E_Q[log p̃(o)] の閉形式とモンテカルロ。
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.analytic import gaussian as G
from active_inference.efe.state_ig import gaussian_kl


def _kl_mc_linear(m, var_s, var_o, n, rng):
    """o ~ p(o) を n 個引き、厳密な事後 q(s|o) と事前 p(s) の KL を平均する（kl_mc と同じ形）。"""
    s = rng.normal(m, np.sqrt(var_s), size=n)
    o = s + rng.normal(0.0, np.sqrt(var_o), size=n)
    v_post = 1.0 / (1.0 / var_s + 1.0 / var_o)
    m_post = v_post * (m / var_s + o / var_o)
    kl = gaussian_kl(
        jnp.asarray(m_post[:, None], jnp.float32),
        jnp.full((n, 1), np.sqrt(v_post), jnp.float32),
        jnp.full((n, 1), m, jnp.float32),
        jnp.full((n, 1), np.sqrt(var_s), jnp.float32),
    )
    return np.asarray(kl, np.float64)


@pytest.mark.parametrize("var_s,var_o", [(1.0, 1.0), (4.0, 0.25), (0.1, 2.0)])
def test_state_ig_matches_linear_gaussian(var_s, var_o):
    exact = float(G.state_ig_linear(var_s, var_o))
    est = _kl_mc_linear(0.3, var_s, var_o, 200_000, np.random.default_rng(0)).mean()
    assert abs(est - exact) < 0.01 * max(exact, 0.05), (est, exact)


def test_state_ig_mc_bias_and_spread_shrink_with_samples():
    """M 個の平均で推定したときの偏りとばらつき。ばらつきは 1/√M で縮み、偏りは無い（不偏推定）。"""
    exact = float(G.state_ig_linear(2.0, 0.5))
    rng = np.random.default_rng(1)
    spreads, biases = [], []
    for m in (8, 64, 512):
        ests = np.array([_kl_mc_linear(0.0, 2.0, 0.5, m, rng).mean() for _ in range(400)])
        spreads.append(ests.std())
        biases.append(abs(ests.mean() - exact))
    assert spreads[0] > spreads[1] > spreads[2]
    # 64 倍で 1/8 程度（±30%）
    assert 0.09 < spreads[2] / spreads[0] < 0.17
    assert max(biases) < 3 * spreads[0] / np.sqrt(400)


def test_mixture_mi_quadrature_matches_mc():
    w, mu, sd = [0.5, 0.5], [-1.0, 1.0], [0.7, 0.7]
    exact = G.mixture_mi(w, mu, sd)
    mc = G.mixture_mi_mc(w, mu, sd, 400_000, np.random.default_rng(2))
    assert 0.0 < exact < np.log(2)
    assert abs(mc - exact) < 0.005


def test_mixture_mi_limits_and_noise_tv():
    # 分離が大きければ log 2（文脈が完全に分かる）、小さければ 0
    assert abs(G.mixture_mi([0.5, 0.5], [-1, 1], [0.01, 0.01]) - np.log(2)) < 1e-6
    assert G.mixture_mi([0.5, 0.5], [-1, 1], [100.0, 100.0]) < 1e-4
    # ノイズTV: 平均が文脈に依らなければ、分散がどれだけ大きくても情報利得は 0。
    # 予測エントロピー（曖昧さを引き忘れた量）は大きいので、それを使うと TV に引き寄せられる。
    assert G.mixture_mi([0.5, 0.5], [0, 0], [3.0, 3.0]) < 1e-9
    assert G.mixture_entropy([0.5, 0.5], [0, 0], [3.0, 3.0]) > G.mixture_entropy([0.5, 0.5], [-1, 1], [0.3, 0.3])


def test_mixture_mi_decreases_with_cue_noise():
    """手がかりのノイズ σ_cue を大きくすると情報利得は単調に減る（1 章の予測の元）。"""
    sig = [0.1, 0.3, 0.5, 1.0, 2.0, 4.0]
    mi = [G.mixture_mi([0.5, 0.5], [-1, 1], [s, s]) for s in sig]
    assert all(a > b for a, b in zip(mi, mi[1:]))


def test_param_ig_decreases_and_matches_posterior():
    v, s2 = 2.0, 0.5
    ig = [float(G.param_ig_mean(v, s2, n)) for n in range(10)]
    assert all(a > b for a, b in zip(ig, ig[1:]))
    assert abs(ig[0] - 0.5 * np.log(1 + v / s2)) < 1e-12
    # 共役更新を n 回くり返した分散は posterior_var に一致する
    m, var = 0.0, v
    for _ in range(5):
        m, var = G.posterior_update(m, var, 1.0, s2)
    assert abs(var - float(G.posterior_var(v, s2, 5))) < 1e-12
    # 高ノイズの腕は、同じ事前でも 1 回あたりの情報利得が小さい（2 章）
    assert G.param_ig_mean(v, 10.0) < G.param_ig_mean(v, 0.5)


def test_expected_log_gauss_pref():
    m_q, v_q, mu_c, var_c = 0.4, 0.3, 1.0, 0.2
    exact = float(G.expected_log_gauss_pref(m_q, v_q, mu_c, var_c))
    o = np.random.default_rng(3).normal(m_q, np.sqrt(v_q), 400_000)
    mc = G.gaussian_logpdf(o, mu_c, np.sqrt(var_c)).mean()
    assert abs(mc - exact) < 0.01
