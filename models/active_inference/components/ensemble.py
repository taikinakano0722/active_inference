"""パラメータ情報利得の計器: (h_t, z_t, a_t) から次の事後 z_{t+1} を当てる K 個の予測器。

RSSM 本体とは別のネットワークで、想像のロールアウトには使わない（方針.md 1.2）。
予測が食い違うほど「この遷移はまだ学習が足りない」とみなす。測るのは遷移 B の不確かさ。

- EnsembleHead: K 個の MLP。既定では初期値だけが違う（Plan2Explore・MAX と同じ）。
  K 個のパラメータを積み重ね、eqx.filter_vmap 1 回で全員を計算する。
  prior_scale > 0 のときは、ランダムな事前関数（Osband et al. 2018 の式 (5)）を足す。
  メンバー k の出力は f_k(x) + prior_scale * p_k(x)。p_k は学習しない固定のランダムな MLP。
  データのある所では和が教師に合わせられて一致し、データの無い所では p_k の違いが残る。
  ensemble.inputs が deter のときは、入力を (h_t, a_t) にする（z_t を入れない。Plan2Explore と同じ）。
- DropoutHead: 1 個の MLP を Dropout 付きで K 回通す（MC Dropout、Fountas 2020 の考え方）。

教師は勾配を止めた事後分布。損失は事後 q に対する交差エントロピー E_q[-log p_k(z)]。
事後のサンプルに対する NLL の期待値なので、最適解は同じで分散が小さい。

予測の形:
  ガウス     {"mean": (K, D), "std": (K, D)}
  カテゴリ   {"logits": (K, S, C)}（unimix を混ぜた対数確率）
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp

from ..networks import MLP
from .latent import unimix_logits

_LOG_2PI = math.log(2.0 * math.pi)


def _out_dim(latent: str, stoch_dim: int, classes: int) -> int:
    return 2 * stoch_dim if latent == "gaussian" else stoch_dim * classes


def _to_pred(raw: jnp.ndarray, latent: str, stoch_dim: int, classes: int, min_std: float, unimix: float):
    """(K, out) → 予測の辞書。"""
    if latent == "gaussian":
        mean, raw_std = jnp.split(raw, 2, axis=-1)
        return {"mean": mean, "std": jax.nn.softplus(raw_std) + min_std}
    logits = raw.reshape(raw.shape[0], stoch_dim, classes)
    return {"logits": unimix_logits(logits, unimix)}


def _cross_entropy(pred: dict, target_stats: jnp.ndarray, latent: str, stoch_dim: int, classes: int):
    """(K,) の E_q[-log p_k(z)]。target_stats は RSSM._dist_stats の値（勾配は止めておく）。"""
    target_stats = jax.lax.stop_gradient(target_stats)
    if latent == "gaussian":
        q_mean, q_std = jnp.split(target_stats, 2, axis=-1)
        mean, std = pred["mean"], pred["std"]
        ce = jnp.log(std) + 0.5 * _LOG_2PI + (jnp.square(q_mean - mean) + jnp.square(q_std)) / (2 * jnp.square(std))
        return ce.sum(-1)
    q = jax.nn.softmax(target_stats.reshape(stoch_dim, classes), -1)
    logp = jax.nn.log_softmax(pred["logits"], -1)
    return -(q[None] * logp).sum((-2, -1))


class EnsembleHead(eqx.Module):
    members: MLP  # 先頭の軸 K に積み重ねたパラメータ
    priors: MLP | None  # 学習しない事前関数 p_k（prior_scale == 0 なら None）
    prior_scale: float = eqx.field(static=True)
    inputs: str = eqx.field(static=True)
    latent: str = eqx.field(static=True)
    size: int = eqx.field(static=True)
    stoch_dim: int = eqx.field(static=True)
    classes: int = eqx.field(static=True)
    min_std: float = eqx.field(static=True)
    unimix: float = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        stoch_dim: int,
        latent: str = "gaussian",
        classes: int = 32,
        size: int = 5,
        units: int = 128,
        layers: int = 2,
        min_std: float = 0.1,
        unimix: float = 0.01,
        prior_scale: float = 0.0,
        prior_units: int = 0,
        prior_layers: int = 0,
        inputs: str = "feat",
        key: jax.Array | None = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        if size < 1:
            raise ValueError("ensemble.size は 1 以上にしてください。")
        if prior_scale < 0:
            raise ValueError("ensemble.prior_scale は 0 以上にしてください。")
        out = _out_dim(latent, stoch_dim, classes)
        keys = jax.random.split(key, size)
        self.members = eqx.filter_vmap(lambda k: MLP(in_dim, out, units, layers, key=k))(keys)
        self.prior_scale = float(prior_scale)
        if prior_scale > 0:
            # members のキーの使い方は変えない（prior_scale == 0 で今までとビット単位で同じ）。
            # ガウスでは平均の半分にだけ足すので、出力は stoch_dim でよい。
            p_out = stoch_dim if latent == "gaussian" else out
            p_units = prior_units or units
            p_layers = prior_layers or layers
            pkeys = jax.random.split(jax.random.fold_in(key, 1), size)
            self.priors = eqx.filter_vmap(lambda k: MLP(in_dim, p_out, p_units, p_layers, key=k))(pkeys)
        else:
            self.priors = None
        self.latent = latent
        self.inputs = inputs
        self.size = int(size)
        self.stoch_dim = int(stoch_dim)
        self.classes = int(classes)
        self.min_std = float(min_std)
        self.unimix = float(unimix)

    def _raw(self, x: jnp.ndarray) -> jnp.ndarray:
        out = eqx.filter_vmap(lambda m: m(x))(self.members)  # (K, out)
        if self.priors is None:
            return out
        # 勾配を止めるので p_k の勾配は 0。Adam の更新量も厳密に 0 になり、p_k は初期値のまま。
        priors = jax.lax.stop_gradient(self.priors)
        prior = self.prior_scale * eqx.filter_vmap(lambda m: m(x))(priors)
        if self.latent == "gaussian":
            # 平均にだけ足す。std に足すと偶然の不確かさが見かけ上増えるため。
            return out.at[:, : self.stoch_dim].add(prior)
        return out + prior  # カテゴリ: unimix の前の logits に足す

    def predict(self, x: jnp.ndarray, key: jax.Array | None = None) -> dict:
        return _to_pred(self._raw(x), self.latent, self.stoch_dim, self.classes, self.min_std, self.unimix)

    def member_loss(self, x: jnp.ndarray, target_stats: jnp.ndarray) -> jnp.ndarray:
        """(K,) のメンバーごとの交差エントロピー。ブートストラップのマスクを掛けるのに使う。"""
        return _cross_entropy(self.predict(x), target_stats, self.latent, self.stoch_dim, self.classes)

    def loss(self, x: jnp.ndarray, target_stats: jnp.ndarray, key: jax.Array | None = None) -> jnp.ndarray:
        pred = self.predict(x)
        return _cross_entropy(pred, target_stats, self.latent, self.stoch_dim, self.classes).mean()


class DropoutHead(eqx.Module):
    """Dropout 付きの MLP。予測は Dropout のマスクを K 通り変えた前向き計算。"""

    layers: tuple[eqx.nn.Linear, ...]
    rate: float = eqx.field(static=True)
    inputs: str = eqx.field(static=True)
    latent: str = eqx.field(static=True)
    size: int = eqx.field(static=True)
    stoch_dim: int = eqx.field(static=True)
    classes: int = eqx.field(static=True)
    min_std: float = eqx.field(static=True)
    unimix: float = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        stoch_dim: int,
        latent: str = "gaussian",
        classes: int = 32,
        size: int = 5,
        units: int = 128,
        layers: int = 2,
        rate: float = 0.1,
        min_std: float = 0.1,
        unimix: float = 0.01,
        inputs: str = "feat",
        key: jax.Array | None = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        if not 0.0 < rate < 1.0:
            raise ValueError("ensemble.dropout は 0 より大きく 1 未満にしてください。")
        out = _out_dim(latent, stoch_dim, classes)
        dims = [in_dim] + [units] * (layers - 1) + [out]
        keys = jax.random.split(key, len(dims) - 1)
        self.layers = tuple(eqx.nn.Linear(a, b, key=k) for a, b, k in zip(dims[:-1], dims[1:], keys))
        self.rate = float(rate)
        self.latent = latent
        self.inputs = inputs
        self.size = int(size)
        self.stoch_dim = int(stoch_dim)
        self.classes = int(classes)
        self.min_std = float(min_std)
        self.unimix = float(unimix)

    def _forward(self, x: jnp.ndarray, key: jax.Array) -> jnp.ndarray:
        keys = jax.random.split(key, max(len(self.layers) - 1, 1))
        for i, layer in enumerate(self.layers[:-1]):
            x = jax.nn.elu(layer(x))
            keep = jax.random.bernoulli(keys[i], 1.0 - self.rate, x.shape)
            x = jnp.where(keep, x / (1.0 - self.rate), 0.0)
        return self.layers[-1](x)

    def predict(self, x: jnp.ndarray, key: jax.Array | None = None) -> dict:
        if key is None:
            key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, self.size)
        raw = jax.vmap(lambda k: self._forward(x, k))(keys)
        return _to_pred(raw, self.latent, self.stoch_dim, self.classes, self.min_std, self.unimix)

    def loss(self, x: jnp.ndarray, target_stats: jnp.ndarray, key: jax.Array | None = None) -> jnp.ndarray:
        if key is None:
            key = jax.random.PRNGKey(0)
        raw = self._forward(x, key)[None]
        pred = _to_pred(raw, self.latent, self.stoch_dim, self.classes, self.min_std, self.unimix)
        return _cross_entropy(pred, target_stats, self.latent, self.stoch_dim, self.classes).mean()
