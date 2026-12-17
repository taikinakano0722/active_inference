"""論文の元の実装と同じ式で EFE の各項を組み立てる関数（golden テストで照合する）。

ネットワークは含まない。分布のパラメータ（とデコードした画像）を受け取り、式の部分だけを計算する。
私たちのエージェントの EFE（efe/core.py）は、これらとは別に EFETerms で組み立てる。
ここは「元の論文の EFE がどういう量か」を確かめ、比べるための写しである。
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from .state_ig import categorical_kl, gaussian_kl

_LOG_2PI_E = math.log(2.0 * math.pi * math.e)
_DISPLACEMENT = 1e-5  # deep-active-inference-mc/src/torchutils.py の displacement


# ---------------------------------------------------------------------------
# Fountas et al. 2020（deep-active-inference-mc/src/torchmodel.py）
# ---------------------------------------------------------------------------


def _entropy_normal_from_logvar(logvar):
    return 0.5 * (_LOG_2PI_E + logvar)


def _entropy_bernoulli(p, displacement=_DISPLACEMENT):
    return -(1 - p) * jnp.log(displacement + 1 - p) - p * jnp.log(displacement + p)


def _log_bernoulli(x, p, displacement=_DISPLACEMENT):
    return x * jnp.log(displacement + p) + (1 - x) * jnp.log(displacement + 1 - p)


def fountas2020_terms(
    log_pref: jnp.ndarray,
    ps1_logvar: jnp.ndarray,
    qs1_logvar: jnp.ndarray,
    po_theta: jnp.ndarray,
    po_s: jnp.ndarray,
) -> dict[str, jnp.ndarray]:
    """ActiveInferenceModel.calculate_G の組み立て。先頭の軸 S（サンプル）で平均し、各 (B,) を返す。

    log_pref (S, B)、*_logvar (S, B, D)、po_* (S, B, 3, 64, W)。
      term0 = E[log p̃(o)]                         （check_reward）
      term1 = -E[Σ_d (H[p(s)] + H[q(s|o)])]          ※ 元のコードの符号のまま（README.md）
      term2 = E_θ,s Σ H_bern(po_θ) - E_s Σ H_bern(po_s)  （BALD ではなく個別エントロピーの平均の差）
      G = -term0 + term1 + term2
    """
    term0 = jnp.mean(log_pref, axis=0)
    h = _entropy_normal_from_logvar(ps1_logvar) + _entropy_normal_from_logvar(qs1_logvar)
    term1 = jnp.mean(-jnp.sum(h, axis=-1), axis=0)
    term2_1 = jnp.mean(jnp.sum(_entropy_bernoulli(po_theta), axis=(-3, -2, -1)), axis=0)
    term2_2 = jnp.mean(jnp.sum(_entropy_bernoulli(po_s), axis=(-3, -2, -1)), axis=0)
    term2 = term2_1 - term2_2
    return {"G": -term0 + term1 + term2, "term0": term0, "term1": term1, "term2": term2}


def fountas2020_dsprites_log_pref(o: jnp.ndarray, resolution: int = 64) -> jnp.ndarray:
    """check_reward（resolution=64）。(B, 3, 64, W) → (B,)。

    上半分が 1 の目標画像を「確率」、o を「サンプル」として log_bernoulli を取り、平均して 10 倍する。
    """
    target = jnp.zeros((3, resolution, 1), jnp.float32).at[:, : resolution // 2].set(1.0)
    logp = _log_bernoulli(o[:, 0:3, 0:resolution, :], target)
    return jnp.mean(logp, axis=(1, 2, 3)) * 10.0


# ---------------------------------------------------------------------------
# DAIf（Fujii & Murata 2025、DAIf-TemporallyHierarchicalWM/src/utils/loss.py）
# ---------------------------------------------------------------------------


def daif_efe_terms(
    predicted_obs: jnp.ndarray,
    preferred_obs: jnp.ndarray,
    prior: dict[str, jnp.ndarray],
    posterior: dict[str, jnp.ndarray],
    pref_std: float = 0.1,
    use_logprob: bool = False,
) -> dict[str, jnp.ndarray]:
    """CalcFreeEnergy.likelihood_expected。各 (N, A) を返す。

    predicted_obs (N, A, C, H, W)、preferred_obs (1, C, H, W)。
    prior / posterior は {"mean", "std"}（対角ガウス）か {"logits"}（(…, S, C) のカテゴリ）。
      extrinsic = -Σ_CHW (予測 - 目標)² / pref_std²         （use_logprob=False）
                = Σ_CHW log N(予測; 目標, pref_std)          （use_logprob=True）
      epistemic = KL(事後 ‖ 事前)
      loss      = -extrinsic - epistemic
    """
    pred = predicted_obs.astype(jnp.float32)
    pref = jnp.broadcast_to(preferred_obs.astype(jnp.float32), pred.shape)
    if use_logprob:
        logp = (
            -0.5 * jnp.square((pred - pref) / pref_std)
            - math.log(pref_std)
            - 0.5 * math.log(2.0 * math.pi)
        )
        extrinsic = jnp.sum(logp, axis=(-3, -2, -1))
    else:
        mse = jnp.sum(jnp.square(pred - pref), axis=(-3, -2, -1))
        extrinsic = -mse / (pref_std**2)
    if "logits" in prior:
        epistemic = categorical_kl(posterior["logits"], prior["logits"])
    else:
        epistemic = gaussian_kl(posterior["mean"], posterior["std"], prior["mean"], prior["std"])
    epistemic = epistemic.reshape(extrinsic.shape)
    return {"extrinsic": extrinsic, "epistemic": epistemic, "loss": -extrinsic - epistemic}
