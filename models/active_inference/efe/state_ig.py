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

kl_mc は E_o[KL(q(z|o) ‖ p(z))] = I(z'; o') のモンテカルロ推定（q が正しい事後なら厳密）。
観測のランダムさは q と p の両方に入るので打ち消され、noisy TV を好まない。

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
