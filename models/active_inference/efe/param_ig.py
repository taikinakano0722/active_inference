"""パラメータの情報利得 I(θ; z' | π) の推定器。

入力はアンサンブル（または MC Dropout）の K 個の予測で、軸はすべて先頭が K。
どれも nats（OPAX と Plan2Explore は情報量ではなく「不確かさの大きさ」なので単位は参考）。

| 関数                          | 元の論文・コード                                      | 入力                 |
|-------------------------------|-------------------------------------------------------|----------------------|
| jrd_gaussian                  | MAX（Shyam et al. 2019）utilities.py の JRD（速い版） | 平均と分散 (K,...,D) |
| p2e_disagreement              | Plan2Explore（Sekar et al. 2020）utility.py 601-602 行 | 平均 (K,...,D)       |
| opax_reward                   | OPAX（Sukhija et al. 2023）evaluate_for_exploration   | 平均と標準偏差       |
| bald_categorical_factorized   | BALD（Houlsby et al. 2011）を変数ごとに計算した上界    | ロジット (K,...,S,C) |
| bald_categorical_mc           | 同時分布の BALD のモンテカルロ推定（偏りなし）         | ロジット (K,...,S,C) |
| gauss_ig                      | モーメントを合わせたガウスの情報利得（OPAX の値の 1/2） | 平均と標準偏差       |

gauss_ig は ½ Σ_d log(1 + Var_k(μ_k) / mean_k σ_k²)。メンバーの平均のばらつきを認識的な分散、
σ² の平均を偶然の分散とみなした、ガウスの観測モデルでの情報利得。計器が報酬を予測するとき
（ensemble.target=reward）に、ベイズ線形回帰（laplace）や正解（oracle_count）と同じ単位で比べるために使う。
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

_OPAX_EPS = 1e-6  # opax/models/active_learning_model.py の EPS


def jrd_gaussian(mean: jnp.ndarray, var: jnp.ndarray) -> jnp.ndarray:
    """(K, ..., D) → (...,)。ガウスの混合の Rényi 2 次エントロピー − 各ガウスの Rényi エントロピーの平均。

    MAX の JensenRenyiDivergenceUtilityMeasure.compute_utility と同じ式（2π の定数は打ち消し合うので省く）。
      H2[混合] = -log( (1/K²) Σ_ij N(μ_i; μ_j, Σ_i + Σ_j) )
      H2[N_i]  = ½ Σ_d log σ²_id + (D/2) log 2   （+ 定数）
    """
    mean = mean.astype(jnp.float32)
    var = var.astype(jnp.float32)
    k, d = mean.shape[0], mean.shape[-1]
    mu_diff = mean[:, None] - mean[None, :]  # (K, K, ..., D)
    var_sum = var[:, None] + var[None, :]
    err = jnp.sum(mu_diff * mu_diff / var_sum, axis=-1)
    det = jnp.sum(jnp.log(var_sum), axis=-1)
    log_z = (-0.5 * (err + det)).reshape((k * k,) + err.shape[2:])
    entropy_mean = -(jax.scipy.special.logsumexp(log_z, axis=0) - math.log(k * k))
    mean_entropy = jnp.mean(jnp.sum(jnp.log(var), axis=-1), axis=0) / 2 + d * math.log(2) / 2
    return entropy_mean - mean_entropy


def p2e_disagreement(mean: jnp.ndarray) -> jnp.ndarray:
    """(K, ..., D) → (...,)。K での分散（ddof=0）を D で平均する。"""
    return jnp.mean(jnp.var(mean.astype(jnp.float32), axis=0), axis=-1)


def opax_reward(
    mean: jnp.ndarray,
    std: jnp.ndarray,
    use_log: bool = True,
    use_aleatoric: bool = True,
) -> jnp.ndarray:
    """(K, ..., D) → (...,)。OPAX の探索報酬。

    認識的な不確かさ σ_epi = std_K(平均)、偶然の不確かさ σ_al = sqrt(mean_K(σ²))。
    use_log かつ use_aleatoric のとき Σ_d log(1 + σ_epi² / σ_al²)。これはガウスの
    観測モデルでの情報利得 ½ Σ log(1 + σ_epi²/σ_al²) の 2 倍にあたる。
    """
    eps_u = jnp.std(mean.astype(jnp.float32), axis=0)
    al_u = jnp.sqrt(jnp.mean(jnp.square(std.astype(jnp.float32)), axis=0))
    if use_log:
        if use_aleatoric:
            frac = eps_u / (al_u + _OPAX_EPS)
            return jnp.sum(jnp.log(1 + jnp.square(frac)), axis=-1)
        return jnp.sum(jnp.log(_OPAX_EPS + jnp.square(eps_u)), axis=-1)
    if use_aleatoric:
        frac = eps_u / (al_u + _OPAX_EPS)
        return jnp.sum(jnp.square(frac), axis=-1)
    return jnp.sum(jnp.square(eps_u), axis=-1)


def gauss_ig(mean: jnp.ndarray, std: jnp.ndarray) -> jnp.ndarray:
    """(K, ..., D) → (...,)。½ Σ_d log1p(Var_k(μ_k) / mean_k σ_k²)。opax_reward（log・偶然あり）のちょうど 1/2。"""
    epi = jnp.var(mean.astype(jnp.float32), axis=0)
    al = jnp.mean(jnp.square(std.astype(jnp.float32)), axis=0)
    return 0.5 * jnp.sum(jnp.log1p(epi / (al + _OPAX_EPS**2)), axis=-1)


def _entropy_from_logp(logp: jnp.ndarray) -> jnp.ndarray:
    return -jnp.sum(jnp.exp(logp) * logp, axis=-1)


def bald_categorical_factorized(logits: jnp.ndarray) -> jnp.ndarray:
    """(K, ..., S, C) → (...,)。変数ごとの H[平均の確率] − 平均の H を S で足す。

    各予測器の中では S 個の変数が独立なので、同時分布の相互情報量の上界になる
    （混合分布の同時エントロピー ≤ 周辺エントロピーの和）。
    """
    logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    k = logp.shape[0]
    log_mix = jax.scipy.special.logsumexp(logp, axis=0) - math.log(k)
    per_var = _entropy_from_logp(log_mix) - jnp.mean(_entropy_from_logp(logp), axis=0)
    return jnp.sum(per_var, axis=-1)


def bald_categorical_mc(logits: jnp.ndarray, key: jax.Array, num_samples: int) -> jnp.ndarray:
    """(K, ..., S, C) → (...,)。同時分布の I(z; θ) = H[混合] − E_k H[p_k] のモンテカルロ推定。

    H[p_k] は変数が独立なので厳密に Σ_s H[p_ks]。H[混合] だけを、混合分布から z を
    num_samples 個引いて −mean log( (1/K) Σ_j p_j(z) ) で推定する（偏りなし）。
    num_samples は jit で static にする。
    """
    logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    k, s, c = logp.shape[0], logp.shape[-2], logp.shape[-1]
    batch_shape = logp.shape[1:-2]
    flat = logp.reshape((k, -1, s, c))  # (K, N, S, C)
    n = flat.shape[1]
    keys = jax.random.split(key, n)

    def one(lp, kk):  # lp: (K, S, C)
        k_member, k_z = jax.random.split(kk)
        members = jax.random.randint(k_member, (num_samples,), 0, k)
        z = jax.random.categorical(k_z, lp[members], axis=-1)  # (M, S)
        # 各予測器での log p_j(z) = Σ_s log p_js(z_s)
        gathered = jnp.take_along_axis(
            lp[:, None, :, :], z[None, :, :, None], axis=-1
        )[..., 0]  # (K, M, S)
        log_pj = gathered.sum(-1)  # (K, M)
        log_mix = jax.scipy.special.logsumexp(log_pj, axis=0) - math.log(k)
        h_mix = -jnp.mean(log_mix)
        h_members = jnp.mean(jnp.sum(_entropy_from_logp(lp), axis=-1))
        return h_mix - h_members

    out = jax.vmap(one, in_axes=(1, 0))(flat, keys)
    return out.reshape(batch_shape)


def param_ig_from_prediction(
    kind: str,
    pred: dict[str, jnp.ndarray],
    key: jax.Array,
    *,
    bald_samples: int = 64,
    opax_log: bool = True,
    opax_aleatoric: bool = True,
) -> jnp.ndarray:
    """アンサンブルの予測 pred から、選んだ推定器でパラメータの情報利得を出す。

    pred はガウスなら {"mean", "std"}（各 (K, D)）、カテゴリなら {"logits"}（(K, S, C)）。
    mc_dropout はガウスなら JRD、カテゴリなら変数ごとの BALD を使う。
    """
    gaussian = "mean" in pred
    if kind == "none":
        return jnp.float32(0.0)
    if kind == "p2e":
        if gaussian:
            return p2e_disagreement(pred["mean"])
        probs = jax.nn.softmax(pred["logits"], -1)
        return p2e_disagreement(probs.reshape(probs.shape[0], -1))
    if kind == "jrd" or (kind == "mc_dropout" and gaussian):
        if not gaussian:
            raise ValueError("jrd はガウス潜在用です。")
        return jrd_gaussian(pred["mean"], jnp.square(pred["std"]))
    if kind == "gauss_ig":
        if not gaussian:
            raise ValueError("gauss_ig はガウスの予測（ガウス潜在か ensemble.target=reward）用です。")
        return gauss_ig(pred["mean"], pred["std"])
    if kind == "opax":
        if not gaussian:
            raise ValueError("opax はガウス潜在用です。")
        return opax_reward(pred["mean"], pred["std"], opax_log, opax_aleatoric)
    if kind in ("bald_cat", "mc_dropout"):
        if gaussian:
            raise ValueError("bald_cat はカテゴリ潜在用です。")
        return bald_categorical_factorized(pred["logits"])
    if kind == "bald_cat_mc":
        if gaussian:
            raise ValueError("bald_cat_mc はカテゴリ潜在用です。")
        return bald_categorical_mc(pred["logits"], key, bald_samples)
    raise ValueError(f"未知の param_ig: {kind}")
