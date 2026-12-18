"""観測・報酬・価値のヘッドが出す分布と、DreamerV3 の数値の部品。

DreamerV3 から移した部品（golden テストで元の実装と照合する）:
  symlog, symexp           embodied/jax/nets.py
  twohot_bins              embodied/jax/heads.py の symexp_twohot
  twohot_target            embodied/jax/outs.py の TwoHot.loss の教師の作り方
  twohot_mean              embodied/jax/outs.py の TwoHot.pred（対称な和）

観測の分布（パラメータ情報利得の方針.md 1.3）。どれも「平坦にした 1 件分」を扱う。
  fixed_gauss    分散 1 固定のガウス。損失は二乗誤差の半分（今までの挙動）
  learned_gauss  分散も出すガウス。標準偏差は [min_std, max_std]。損失は β-NLL
  symlog_mse     symlog 空間で分散 1 固定のガウス（DreamerV3 のベクトル観測）
  binned_cat     次元ごとに一様な bin のカテゴリ分布。教師は twohot
  bernoulli      次元ごとのベルヌーイ。教師は [0, 1] の連続値でもよい（Fountas 2020 の画像）
  categorical    最後の軸をクラスとみなすカテゴリ分布（one-hot の記号観測）

各分布は次のメソッドを持つ。値はすべて「モデルの空間」（画像は [0, 1]）。
  log_prob(x) → スカラー    loss(x) → スカラー（学習に使う。fixed_gauss などでは -log_prob）
  mean() / mode() → (D,)    sample(key) → (D,)    entropy() → スカラー
"""

from __future__ import annotations

import math

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp

from ..networks import MLP

_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# DreamerV3 の部品
# ---------------------------------------------------------------------------


def symlog(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sign(x) * jnp.expm1(jnp.abs(x))


def twohot_bins(n: int) -> jnp.ndarray:
    """DreamerV3 の symexp_twohot の bins。[-20, 0] を等間隔にして symexp し、0 で折り返す。"""
    n = int(n)
    if n % 2 == 1:
        half = jnp.linspace(-20, 0, (n - 1) // 2 + 1, dtype=jnp.float32)
        half = symexp(half)
        return jnp.concatenate([half, -half[:-1][::-1]], 0)
    half = jnp.linspace(-20, 0, n // 2, dtype=jnp.float32)
    half = symexp(half)
    return jnp.concatenate([half, -half[::-1]], 0)


def uniform_bins(n: int, low: float, high: float) -> jnp.ndarray:
    """[low, high] を n 点に等分した bins（binned_cat 用）。"""
    return jnp.linspace(float(low), float(high), int(n), dtype=jnp.float32)


def twohot_target(x: jnp.ndarray, bins: jnp.ndarray) -> jnp.ndarray:
    """(...,) → (..., n)。x を挟む 2 つの bin に、距離に反比例した重みを置く（和は 1）。

    DreamerV3 の TwoHot.loss の教師と同じ。範囲外の x は端の bin 1 つに重み 1。
    """
    x = jax.lax.stop_gradient(x.astype(jnp.float32))
    n = bins.shape[0]
    below = (bins <= x[..., None]).astype(jnp.int32).sum(-1) - 1
    above = n - (bins > x[..., None]).astype(jnp.int32).sum(-1)
    below = jnp.clip(below, 0, n - 1)
    above = jnp.clip(above, 0, n - 1)
    equal = below == above
    dist_to_below = jnp.where(equal, 1, jnp.abs(bins[below] - x))
    dist_to_above = jnp.where(equal, 1, jnp.abs(bins[above] - x))
    total = dist_to_below + dist_to_above
    weight_below = dist_to_above / total
    weight_above = dist_to_below / total
    return (
        jax.nn.one_hot(below, n) * weight_below[..., None]
        + jax.nn.one_hot(above, n) * weight_above[..., None]
    )


def twohot_mean(logits: jnp.ndarray, bins: jnp.ndarray) -> jnp.ndarray:
    """(..., n) → (...,)。bins の期待値。一様な確率でちょうど 0 になるよう、対称に足す。"""
    probs = jax.nn.softmax(logits.astype(jnp.float32), -1)
    n = logits.shape[-1]
    if n % 2 == 1:
        m = (n - 1) // 2
        p1, p2, p3 = probs[..., :m], probs[..., m : m + 1], probs[..., m + 1 :]
        b1, b2, b3 = bins[..., :m], bins[..., m : m + 1], bins[..., m + 1 :]
        return (p2 * b2).sum(-1) + ((p1 * b1)[..., ::-1] + (p3 * b3)).sum(-1)
    p1, p2 = probs[..., : n // 2], probs[..., n // 2 :]
    b1, b2 = bins[..., : n // 2], bins[..., n // 2 :]
    return ((p1 * b1)[..., ::-1] + (p2 * b2)).sum(-1)


# ---------------------------------------------------------------------------
# 観測の分布
# ---------------------------------------------------------------------------


def _gauss_logp(x, mean, std):
    return -0.5 * jnp.square((x - mean) / std) - jnp.log(std) - 0.5 * _LOG_2PI


class FixedGauss:
    def __init__(self, mean: jnp.ndarray, std: float = 1.0):
        self._mean = mean
        self._std = std

    def log_prob(self, x):
        return _gauss_logp(x, self._mean, self._std).sum()

    def loss(self, x):
        return -self.log_prob(x)

    def mean(self):
        return self._mean

    def mode(self):
        return self._mean

    def sample(self, key):
        return self._mean + self._std * jax.random.normal(key, self._mean.shape)

    def entropy(self):
        d = self._mean.size
        return jnp.float32(d * (0.5 * (1.0 + _LOG_2PI) + math.log(self._std)))


class LearnedGauss:
    """分散を出すガウス。損失は β-NLL（Seitzer et al. 2022）: -Σ sg(σ²)^β · log N(x; μ, σ)。

    β=0 で普通の NLL、β=1 で平均の勾配が二乗誤差と同じ大きさになる。β>0 にすると、
    分散を大きくして難しい点を無視する偏りが減る。
    """

    def __init__(self, mean, std, beta: float = 0.5):
        self._mean = mean
        self._std = std
        self._beta = float(beta)

    def log_prob(self, x):
        return _gauss_logp(x, self._mean, self._std).sum()

    def loss(self, x):
        logp = _gauss_logp(x, self._mean, self._std)
        if self._beta:
            logp = logp * jax.lax.stop_gradient(jnp.square(self._std)) ** self._beta
        return -logp.sum()

    def mean(self):
        return self._mean

    def mode(self):
        return self._mean

    def sample(self, key):
        return self._mean + self._std * jax.random.normal(key, self._mean.shape)

    def entropy(self):
        return (0.5 * (1.0 + _LOG_2PI) + jnp.log(self._std)).sum()


class SymlogGauss:
    """symlog 空間で分散 1 固定のガウス。mean は symlog 空間の値。"""

    def __init__(self, mean):
        self._inner = FixedGauss(mean, 1.0)

    def log_prob(self, x):
        return self._inner.log_prob(symlog(x))

    def loss(self, x):
        return self._inner.loss(symlog(x))

    def mean(self):
        return symexp(self._inner.mean())

    def mode(self):
        return self.mean()

    def sample(self, key):
        return symexp(self._inner.sample(key))

    def entropy(self):
        return self._inner.entropy()


class BinnedCat:
    """次元ごとに、一様な bins 上のカテゴリ分布。logits は (D, n)。

    log_prob は twohot の交差エントロピーの符号反転から、bin の幅 Δ で密度に直した値
    （-CE - D·log Δ）。幅が一定なので、情報量の差では log Δ が打ち消し合う。
    """

    def __init__(self, logits, bins):
        self._logits = logits
        self._bins = bins
        self._width = (bins[-1] - bins[0]) / max(bins.shape[0] - 1, 1)

    def _ce(self, x):
        target = twohot_target(jnp.clip(x, self._bins[0], self._bins[-1]), self._bins)
        return -(target * jax.nn.log_softmax(self._logits, -1)).sum()

    def log_prob(self, x):
        return -self._ce(x) - self._logits.shape[0] * jnp.log(self._width)

    def loss(self, x):
        return self._ce(x)

    def mean(self):
        return (jax.nn.softmax(self._logits, -1) * self._bins).sum(-1)

    def mode(self):
        return self._bins[jnp.argmax(self._logits, -1)]

    def sample(self, key):
        idx = jax.random.categorical(key, self._logits, -1)
        return self._bins[idx]

    def entropy(self):
        logp = jax.nn.log_softmax(self._logits, -1)
        h = -(jnp.exp(logp) * logp).sum()
        return h + self._logits.shape[0] * jnp.log(self._width)


class Bernoulli:
    """次元ごとのベルヌーイ。x は [0, 1] の連続値でもよい（交差エントロピーになる）。"""

    def __init__(self, logits):
        self._logits = logits

    def log_prob(self, x):
        return (x * jax.nn.log_sigmoid(self._logits) + (1 - x) * jax.nn.log_sigmoid(-self._logits)).sum()

    def loss(self, x):
        return -self.log_prob(x)

    def mean(self):
        return jax.nn.sigmoid(self._logits)

    def mode(self):
        return (self._logits > 0).astype(jnp.float32)

    def sample(self, key):
        return jax.random.bernoulli(key, jax.nn.sigmoid(self._logits)).astype(jnp.float32)

    def entropy(self):
        p = jax.nn.sigmoid(self._logits)
        return -(p * jax.nn.log_sigmoid(self._logits) + (1 - p) * jax.nn.log_sigmoid(-self._logits)).sum()


class Categorical:
    """最後の軸をクラスとみなすカテゴリ分布。logits は (G, C)、値は (G*C,) の one-hot を平坦にしたもの。"""

    def __init__(self, logits):
        self._logits = logits

    def _x(self, x):
        return x.reshape(self._logits.shape)

    def log_prob(self, x):
        return (self._x(x) * jax.nn.log_softmax(self._logits, -1)).sum()

    def loss(self, x):
        return -self.log_prob(x)

    def mean(self):
        return jax.nn.softmax(self._logits, -1).reshape(-1)

    def mode(self):
        c = self._logits.shape[-1]
        return jax.nn.one_hot(jnp.argmax(self._logits, -1), c).reshape(-1)

    def sample(self, key):
        c = self._logits.shape[-1]
        return jax.nn.one_hot(jax.random.categorical(key, self._logits, -1), c).reshape(-1)

    def entropy(self):
        logp = jax.nn.log_softmax(self._logits, -1)
        return -(jnp.exp(logp) * logp).sum()


class DistSpec(eqx.Module):
    """観測 1 キーの分布の作り方。ネットの生の出力 (D * outputs_per_dim,) から分布を作る。

    画像のデコーダは最後の層で outputs_per_dim 倍のチャンネルを出す。並びは
    [第 1 ブロック C チャンネル, 第 2 ブロック C チャンネル, ...]。
    """

    kind: str = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    classes: int = eqx.field(static=True)
    bins: int = eqx.field(static=True)
    low: float = eqx.field(static=True)
    high: float = eqx.field(static=True)
    min_std: float = eqx.field(static=True)
    max_std: float = eqx.field(static=True)
    beta_nll: float = eqx.field(static=True)
    image: bool = eqx.field(static=True)

    def __init__(
        self,
        kind: str,
        dim: int,
        *,
        image: bool = False,
        classes: int = 0,
        bins: int = 32,
        low: float = -1.0,
        high: float = 1.0,
        min_std: float = 0.05,
        max_std: float = 1.0,
        beta_nll: float = 0.5,
    ):
        valid = ("fixed_gauss", "learned_gauss", "shared_gauss", "symlog_mse", "binned_cat", "bernoulli", "categorical")
        if kind not in valid:
            raise ValueError(f"未知の観測の分布: {kind}。使える値: {valid}")
        if kind == "categorical" and (classes < 2 or dim % classes):
            raise ValueError("categorical は最後の軸をクラスとみなします。観測の形を確かめてください。")
        self.kind = kind
        self.dim = int(dim)
        self.classes = int(classes)
        self.bins = int(bins)
        self.low = float(low)
        self.high = float(high)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.beta_nll = float(beta_nll)
        self.image = bool(image)

    @property
    def outputs_per_dim(self) -> int:
        if self.kind == "learned_gauss":
            return 2
        if self.kind == "binned_cat":
            return self.bins
        return 1

    @property
    def decoder_activation(self) -> str:
        """画像デコーダの最後の活性化。fixed_gauss だけは今までどおり sigmoid で平均を [0, 1] に収める。"""
        return "sigmoid" if (self.image and self.kind == "fixed_gauss") else "none"

    def split_image(self, raw: jnp.ndarray) -> jnp.ndarray:
        """(H, W, C*m) → (H*W*C, m)。"""
        h, w, cm = raw.shape
        m = self.outputs_per_dim
        c = cm // m
        return jnp.moveaxis(raw.reshape(h, w, m, c), 2, 3).reshape(h * w * c, m)

    def make(self, raw: jnp.ndarray, shared_std: jnp.ndarray | None = None):
        """raw: ベクトルなら (D*m,)、画像なら split_image 済みの (D, m) でもよい。

        shared_gauss では、標準偏差は特徴に依らない学習パラメータ shared_std（スカラー。ObsDecoder が持つ）から作る。
        キーの全次元・全状態で 1 つの σ を共有する（σ-VAE、Rybkin et al. 2021）。範囲は learned_gauss と同じ。
        """
        m = self.outputs_per_dim
        raw = raw.reshape(self.dim, m)
        if self.kind == "fixed_gauss":
            return FixedGauss(raw[:, 0], 1.0)
        if self.kind == "shared_gauss":
            if shared_std is None:
                raise ValueError("shared_gauss には ObsDecoder の shared_std が要ります。")
            unit = jax.nn.sigmoid(shared_std + 2.0)
            std = jnp.broadcast_to(self.min_std + (self.max_std - self.min_std) * unit, (self.dim,))
            return LearnedGauss(raw[:, 0], std, self.beta_nll)
        if self.kind == "learned_gauss":
            mean = jax.nn.sigmoid(raw[:, 0]) if self.image else raw[:, 0]
            unit = jax.nn.sigmoid(raw[:, 1] + 2.0)
            std = self.min_std + (self.max_std - self.min_std) * unit
            return LearnedGauss(mean, std, self.beta_nll)
        if self.kind == "symlog_mse":
            return SymlogGauss(raw[:, 0])
        if self.kind == "binned_cat":
            low, high = (0.0, 1.0) if self.image else (self.low, self.high)
            return BinnedCat(raw, uniform_bins(self.bins, low, high))
        if self.kind == "bernoulli":
            return Bernoulli(raw[:, 0])
        return Categorical(raw[:, 0].reshape(-1, self.classes))


# ---------------------------------------------------------------------------
# スカラーのヘッド（報酬・価値・latent_kl）
# ---------------------------------------------------------------------------


class TwoHotDist:
    """DreamerV3 の TwoHot（squash なし）。mean は対称な和、log_prob は交差エントロピーの符号反転。"""

    def __init__(self, logits, bins):
        self.logits = logits
        self.bins = bins

    def mean(self):
        return twohot_mean(self.logits, self.bins)

    def mode(self):
        return self.mean()

    def log_prob(self, x):
        target = twohot_target(x, self.bins)
        return (target * jax.nn.log_softmax(self.logits, -1)).sum(-1)


class ScalarHead(eqx.Module):
    """潜在特徴 → スカラーの分布。kind は normal（分散 1 固定）か twohot（symexp の bins）。

    twohot のときは DreamerV3 と同じく最終層の重みを 0 にして、最初の予測を 0 にする。
    """

    mlp: MLP
    kind: str = eqx.field(static=True)
    n_bins: int = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 200,
        layers: int = 2,
        kind: str = "normal",
        bins: int = 255,
        outscale: float = 1.0,
        key: jax.Array | None = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        if kind not in ("normal", "twohot"):
            raise ValueError(f"未知のスカラーヘッド: {kind}")
        self.kind = kind
        self.n_bins = int(bins)
        out = 1 if kind == "normal" else self.n_bins
        mlp = MLP(in_dim, out, hidden_dim, layers, key=key)
        if kind == "twohot":
            # DreamerV3 と同じく出力層を重みもバイアスも 0 にする。ロジットが一様になり、最初の予測は 0。
            last = mlp.layers[-1]
            mlp = eqx.tree_at(
                lambda m: (m.layers[-1].weight, m.layers[-1].bias),
                mlp,
                (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)),
            )
        elif outscale != 1.0:
            mlp = eqx.tree_at(lambda m: m.layers[-1].weight, mlp, mlp.layers[-1].weight * float(outscale))
        self.mlp = mlp

    def __call__(self, feat: jnp.ndarray):
        out = self.mlp(feat)
        if self.kind == "normal":
            return distrax.Normal(loc=out.reshape(()), scale=1.0)
        return TwoHotDist(out, twohot_bins(self.n_bins))


class BinaryHead(eqx.Module):
    """潜在特徴 → 1 つの logit。DreamerV3 の継続ヘッド（con、出力 binary）にあたる。

    prob(feat) は継続確率 σ(logit)。loss(feat, target) は教師が [0, 1] の連続値でもよい交差エントロピー
    （embodied/jax/outs.py の Binary.logp と同じ式）。
    """

    mlp: MLP

    def __init__(self, in_dim: int, hidden_dim: int = 200, layers: int = 2, key: jax.Array | None = None):
        if key is None:
            key = jax.random.PRNGKey(0)
        self.mlp = MLP(in_dim, 1, hidden_dim, layers, key=key)

    def logit(self, feat: jnp.ndarray) -> jnp.ndarray:
        return self.mlp(feat).reshape(())

    def prob(self, feat: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.sigmoid(self.logit(feat))

    def loss(self, feat: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
        logit = self.logit(feat)
        target = jnp.asarray(target, jnp.float32)
        return -(target * jax.nn.log_sigmoid(logit) + (1 - target) * jax.nn.log_sigmoid(-logit))
