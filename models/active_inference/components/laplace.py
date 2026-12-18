"""報酬を予測する最終層ベイズ（ラプラス近似）の計器（efe.param_ig=laplace）。

入力 x_t = ensemble_input(s_{t−1}, a_{t−1})（アンサンブルの計器と同じ並び）から、obs[t] と一緒に届いた
報酬 rew[t] を、特徴 φ(x) = [g(x), 1] の線形回帰
    w ~ N(0, s² I)、 r ~ N(wᵀφ, σ²)
で予測する。ガウス尤度なので、最終層のラプラス近似は厳密な事後になる（Plou et al. 2026 の
部分ネットワークのラプラス近似を、最後の線形層だけにしたもの。Riquelme et al. 2018 の neural-linear）。
    精度 A = I/s² + ΦᵀΦ/σ²、 平均 m = A⁻¹ Φᵀ r / σ²
    情報利得 IG(x) = ½ log1p(φᵀ A⁻¹ φ / σ²)、 予測の平均 mᵀφ
IG は報酬の値に依らず、特徴と回数だけで決まる。φ を腕の one-hot にすると、バンディットの oracle の
½ log(1 + v_a/σ²)（v_a = 1/(1/prior_var + n_a/σ²)）と一致する（テストで確認）。

- g(x) は laplace.features で選ぶ。input なら g(x) = x（下限問題の実験の nl_data と同じ）。
  head なら、報酬を当てる小さな MLP（LaplaceHead）の最後の隠れ層。MLP は世界モデルの損失に
  足して二乗誤差で学習する（agent._aux_losses。入力と教師の勾配は止める）。
- s² は事前の予測分散がデータの上で laplace.prior_var になるよう、s² = prior_var / mean‖φ‖² とする。
- σ² は laplace.noise。0 なら自動で、エビデンス近似（MacKay）の再推定 σ² = RSS / (N − γ)、
  γ = F − tr(A⁻¹)/s² を 3 回繰り返す（下限 1e-3）。
- 事後（BayesLinear）は numpy の float64 で、Agent の pytree には入れない（勾配で更新しないため）。
  efe/param_source.LaplaceParamSource が、チャンクごとにリプレイ全体から作り直し（refit）、
  行動のたびに 1 件ずつ足す（add）。JIT へは arrays() の {"cov", "mean", "noise"} を渡す。
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..networks import MLP


class LaplaceHead(eqx.Module):
    """x → 特徴 φ（最後の隠れ層）→ 報酬。laplace.features=head のときだけ作る。"""

    body: MLP
    out: eqx.nn.Linear
    inputs: str = eqx.field(static=True)

    def __init__(self, in_dim: int, units: int = 64, layers: int = 2, feat_dim: int = 32,
                 inputs: str = "feat", key: jax.Array | None = None):
        if key is None:
            key = jax.random.PRNGKey(0)
        k1, k2 = jax.random.split(key)
        self.body = MLP(in_dim, feat_dim, units, layers, key=k1)
        self.out = eqx.nn.Linear(feat_dim, 1, key=k2)
        self.inputs = inputs

    def features(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.elu(self.body(x))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """報酬の予測（スカラー）。二乗誤差の学習用。行動選択には事後平均 mᵀφ を使う。"""
        return self.out(self.features(x))[0]


def laplace_features(head: LaplaceHead | None, x: jnp.ndarray) -> jnp.ndarray:
    """φ(x) = [g(x), 1]。head が None なら g(x) = x。"""
    g = x if head is None else head.features(x)
    return jnp.concatenate([g.astype(jnp.float32), jnp.ones(g.shape[:-1] + (1,), jnp.float32)], axis=-1)


def laplace_ig(phi: jnp.ndarray, post: dict) -> jnp.ndarray:
    """½ log1p(φᵀ Σ φ / σ²)。post は BayesLinear.arrays() の値。"""
    q = jnp.dot(phi, post["cov"] @ phi)
    return 0.5 * jnp.log1p(jnp.maximum(q, 0.0) / post["noise"])


def laplace_mean(phi: jnp.ndarray, post: dict) -> jnp.ndarray:
    return jnp.dot(phi, post["mean"])


class BayesLinear:
    """特徴 φ (F,) の上のベイズ線形回帰の事後。numpy の float64。"""

    NOISE_FLOOR = 1e-3

    def __init__(self, dim: int, prior_var: float = 1.0, noise: float = 0.0):
        if prior_var <= 0:
            raise ValueError(f"laplace.prior_var は正にしてください: {prior_var}")
        if noise < 0:
            raise ValueError(f"laplace.noise は 0（自動）以上にしてください: {noise}")
        self.dim = int(dim)
        self.prior_var = float(prior_var)
        self.fixed_noise = float(noise)
        # データが無いうちの仮の値。最初の refit で置き換わる。
        self.s2 = self.prior_var / self.dim
        self.sigma2 = self.fixed_noise if self.fixed_noise > 0 else 1.0
        self.n = 0
        self._set(np.eye(self.dim) / self.s2, np.zeros(self.dim))

    def _set(self, prec: np.ndarray, b: np.ndarray) -> None:
        self.prec = prec
        self.b = b
        self.cov = np.linalg.inv(prec)
        self.cov = 0.5 * (self.cov + self.cov.T)
        self.mean = self.cov @ b

    def refit(self, phi: np.ndarray, r: np.ndarray) -> None:
        """全データ (N, F) と (N,) から作り直す。s² と（自動なら）σ² も決め直す。"""
        phi = np.asarray(phi, np.float64).reshape(-1, self.dim)
        r = np.asarray(r, np.float64).reshape(-1)
        n = len(r)
        self.n = n
        if n == 0:
            self.s2 = self.prior_var / self.dim
            self._set(np.eye(self.dim) / self.s2, np.zeros(self.dim))
            return
        self.s2 = self.prior_var / max(float(np.mean(np.sum(phi**2, -1))), 1e-8)
        gram, xr = phi.T @ phi, phi.T @ r
        eye = np.eye(self.dim)
        if self.fixed_noise > 0:
            self.sigma2 = self.fixed_noise
        else:
            self.sigma2 = max(float(np.var(r)) if n > 1 else 1.0, self.NOISE_FLOOR)
            for _ in range(3):
                cov = np.linalg.inv(eye / self.s2 + gram / self.sigma2)
                m = cov @ xr / self.sigma2
                gamma = self.dim - float(np.trace(cov)) / self.s2
                rss = float(np.sum((r - phi @ m) ** 2))
                self.sigma2 = max(rss / max(n - gamma, 1.0), self.NOISE_FLOOR)
        self._set(eye / self.s2 + gram / self.sigma2, xr / self.sigma2)

    def add(self, phi: np.ndarray, r: float) -> None:
        """1 件足す（Sherman–Morrison）。s² と σ² は次の refit まで固定。"""
        phi = np.asarray(phi, np.float64).reshape(self.dim)
        self.n += 1
        self.prec = self.prec + np.outer(phi, phi) / self.sigma2
        self.b = self.b + phi * float(r) / self.sigma2
        cp = self.cov @ phi
        self.cov = self.cov - np.outer(cp, cp) / (self.sigma2 + float(phi @ cp))
        self.cov = 0.5 * (self.cov + self.cov.T)
        self.mean = self.cov @ self.b

    def ig(self, phi: np.ndarray) -> np.ndarray:
        """(..., F) → (...,)。½ log1p(φᵀΣφ/σ²)。"""
        phi = np.asarray(phi, np.float64)
        q = np.einsum("...f,fg,...g->...", phi, self.cov, phi)
        return 0.5 * np.log1p(np.maximum(q, 0.0) / self.sigma2)

    def arrays(self) -> dict:
        return {
            "cov": jnp.asarray(self.cov, jnp.float32),
            "mean": jnp.asarray(self.mean, jnp.float32),
            "noise": jnp.asarray(self.sigma2, jnp.float32),
        }
