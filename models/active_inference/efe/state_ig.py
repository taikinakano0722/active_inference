"""状態の情報利得 I(z'; o' | π) の推定器。

想像の 1 歩で、GRU が出した deter h' と事前分布 p(z'|h') が決まったあとに呼ぶ。

| 名前（efe_mode）      | 中身                                                                              |
|-----------------------|-----------------------------------------------------------------------------------|
| none                  | 0                                                                                 |
| prior_entropy (entropy)| H[p(z'|h')]。事後のエントロピーを引いていないので、観測のノイズも好む（比較用）   |
| kl_mean (kl)          | 平均の観測を 1 つデコードしてエンコードし直し、KL(q‖p)。旧方式（探索の課題.md 1.3）|
| kl_mc                 | z_m ~ p(z'|h') → o_m ~ p(o|h', z_m) → q(z'|h', e(o_m))。M 個の KL(q‖p) の平均       |
| kl_mc_embed           | z_m ~ p → 埋め込みを予測する頭 ê(h', z_m) → q(z'|h', ê)。画素を通らない（DAIf）     |
| latent_kl             | 実データの KL(事後‖事前) を回帰した頭の予測（LBS）                                 |
| infonce               | kl_mc と同じ M 組 (z_m, o_m) の尤度行列から出す I(z'; o') の下界。エンコーダを通らない |
| loo                   | 同じ行列から出す Leave-One-Out の上界（Poole et al. 2019）                         |

kl_mc は E_o[KL(q(z|o) ‖ p(z))] = I(z'; o') のモンテカルロ推定（q が正しい事後なら厳密）。
観測のランダムさは q と p の両方に入るので打ち消され、noisy TV を好まない。

infonce / loo はデコーダの尤度 p(o|h', z) だけを使う。エンコーダの過信（償却の誤差）による偏りは入らない。
z が観測ノイズを抱えているぶん（モデルの中の I(z'; o') が大きいこと）は、こちらにも残る。
kl_mc との差を見ると、過大評価のうちエンコーダのぶんと z のぶんを分けられる（実験計画.md の A4-1）。
InfoNCE は ln M を超えない。

golden テストで元の実装と照合する関数:
  gaussian_kl     LBS（Mazzaglia et al. 2022）lbs.py の LBS.curiosity
  categorical_kl  DAIf（Fujii & Murata 2025）loss.py の KL(事後‖事前)（カテゴリ潜在）
"""

from __future__ import annotations

import distrax
import jax
import jax.numpy as jnp


def gaussian_kl(
    post_mean: jnp.ndarray,
    post_std: jnp.ndarray,
    prior_mean: jnp.ndarray,
    prior_std: jnp.ndarray,
) -> jnp.ndarray:
    """(..., D) → (...,)。対角ガウスの KL(事後 ‖ 事前) を D で足す。"""
    var_ratio = jnp.square(post_std / prior_std)
    t1 = jnp.square((post_mean - prior_mean) / prior_std)
    return 0.5 * jnp.sum(var_ratio + t1 - 1.0 - jnp.log(var_ratio), axis=-1)


def categorical_kl(post_logits: jnp.ndarray, prior_logits: jnp.ndarray) -> jnp.ndarray:
    """(..., S, C) → (...,)。変数ごとのカテゴリ KL(事後 ‖ 事前) を S で足す。"""
    logq = jax.nn.log_softmax(post_logits.astype(jnp.float32), -1)
    logp = jax.nn.log_softmax(prior_logits.astype(jnp.float32), -1)
    return jnp.sum(jnp.exp(logq) * (logq - logp), axis=(-2, -1))


def dist_kl(post: distrax.Distribution, prior: distrax.Distribution) -> jnp.ndarray:
    """RSSM の分布（MultivariateNormalDiag か Independent(OneHotCategorical)）どうしの KL。"""
    if isinstance(post, distrax.MultivariateNormalDiag):
        return gaussian_kl(post.loc, post.scale_diag, prior.loc, prior.scale_diag)
    return categorical_kl(post.distribution.logits, prior.distribution.logits)


def _sample_stoch(rssm, prior, key):
    """事前分布から z を 1 つ引く（勾配は要らないので straight-through は使わない）。"""
    return prior.sample(seed=key).astype(jnp.float32)


def kl_mean(rssm, encoder, obs_decoder, deter, stoch, prior) -> jnp.ndarray:
    """旧 efe_mode='kl'。今の z（想像で引いた 1 個）から観測の平均をデコードし、エンコードし直す。"""
    feat = rssm.feature({"deter": deter, "stoch": stoch})
    dists = obs_decoder(feat)
    obs = obs_decoder.to_obs({k: d.mean() for k, d in dists.items()})
    post = rssm.posterior_from_embed(deter, encoder(obs))
    return dist_kl(post, prior)


def kl_mc(rssm, encoder, obs_decoder, deter, prior, key, num_samples: int) -> jnp.ndarray:
    """観測を M 個サンプルしてエンコードし直し、KL(q(z'|h', e(o_m)) ‖ p(z'|h')) を平均する。"""
    keys = jax.random.split(key, num_samples)

    def one(k):
        k_z, k_o = jax.random.split(k)
        z = _sample_stoch(rssm, prior, k_z)
        feat = rssm.feature({"deter": deter, "stoch": z})
        dists = obs_decoder(feat)
        names = sorted(dists)
        obs_keys = jax.random.split(k_o, len(names))
        values = {name: dists[name].sample(kk) for name, kk in zip(names, obs_keys)}
        post = rssm.posterior_from_embed(deter, encoder(obs_decoder.to_obs(values)))
        return dist_kl(post, prior)

    return jnp.mean(jax.vmap(one)(keys))


def kl_mc_embed(rssm, embed_head, deter, prior, key, num_samples: int) -> jnp.ndarray:
    """潜在を M 個引き、埋め込みを予測する頭から事後を作って KL を平均する（DAIf の embed_beta 型）。"""
    keys = jax.random.split(key, num_samples)

    def one(k):
        z = _sample_stoch(rssm, prior, k)
        feat = rssm.feature({"deter": deter, "stoch": z})
        post = rssm.posterior_from_embed(deter, embed_head(feat))
        return dist_kl(post, prior)

    return jnp.mean(jax.vmap(one)(keys))


def mi_bounds(rssm, obs_decoder, deter, prior, key, num_samples: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """I(z'; o' | h') の InfoNCE 下界と Leave-One-Out 上界（Poole et al. 2019 の式 (12)・(13)）。

    kl_mc と同じ乱数の分け方で (z_m, o_m) を M 組引くので、同じ key なら kl_mc と同じ標本の上の値になる。
    L[i, j] = log p(o_i | h', z_j) として
        InfoNCE = mean_i [ L[i,i] − log( (1/M)     Σ_j      exp L[i,j] ) ]
        LOO     = mean_i [ L[i,i] − log( (1/(M−1)) Σ_{j≠i} exp L[i,j] ) ]
    """
    m = int(num_samples)
    if m < 2:
        raise ValueError(f"infonce / loo には 2 個以上の標本が要ります（efe.kl_samples）: {m}")
    keys = jax.random.split(key, m)

    def draw(k):
        k_z, k_o = jax.random.split(k)
        z = _sample_stoch(rssm, prior, k_z)
        feat = rssm.feature({"deter": deter, "stoch": z})
        dists = obs_decoder(feat)
        names = sorted(dists)
        obs_keys = jax.random.split(k_o, len(names))
        values = {name: dists[name].sample(kk) for name, kk in zip(names, obs_keys)}
        return feat, values

    feats, values = jax.vmap(draw)(keys)

    def logp(feat, vals):
        dists = obs_decoder(feat)
        return sum(dists[name].log_prob(vals[name]) for name in sorted(dists))

    # L[i, j] = log p(o_i | z_j)
    lmat = jax.vmap(lambda v: jax.vmap(lambda f: logp(f, v))(feats))(values)
    lmat = lmat.astype(jnp.float32)
    diag = jnp.diagonal(lmat)
    nce = diag - (jax.scipy.special.logsumexp(lmat, axis=1) - jnp.log(m))
    off = jnp.where(jnp.eye(m, dtype=bool), -jnp.inf, lmat)
    loo = diag - (jax.scipy.special.logsumexp(off, axis=1) - jnp.log(m - 1))
    return jnp.mean(nce), jnp.mean(loo)
