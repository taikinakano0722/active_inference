"""DAIf（Fujii & Murata 2025）の EFE の組み立て。

元: reference_codes/DAIf-TemporallyHierarchicalWM/src/utils/loss.py の
    CalcFreeEnergy.likelihood_expected と、src/utils/states.py の get_dist / NormalStoch / CategoricStoch。

  extrinsic: use_logprob=False なら -MSE(予測画像, 目標画像) / pref_std²（画像の 3 軸で和）
             use_logprob=True なら Normal(目標画像, pref_std) の対数尤度
  epistemic: KL(事後 ‖ 事前)
  loss     : -extrinsic - epistemic

src/utils/utils.py は pytorch_lightning などを import するので、代役を置く
（states.py がそこから使うのは mytorch だけで、get_dist では使わない）。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from .._io import record_or_compare  # noqa: E402
from ._ref import isolated_import, stub_module  # noqa: E402

N, A, C, H, W = 4, 3, 3, 8, 8  # サンプル数、行動候補、画像
DZ = 6  # ガウス潜在の次元
SZ, CZ = 4, 5  # カテゴリ潜在の変数の数とクラス数


def _load():
    stubs = {"src.utils.utils": stub_module("src.utils.utils", mytorch=None)}
    return isolated_import("DAIf-TemporallyHierarchicalWM", "src.utils.loss", stubs=stubs)


def _images(rng):
    pred = rng.uniform(-1, 1, size=(N, A, C, H, W)).astype(np.float32)
    pref = rng.uniform(-1, 1, size=(1, C, H, W)).astype(np.float32)
    return pred, pref


def _run(loss_mod, pred, pref, prior, post, use_logprob, pref_std):
    out = loss_mod.CalcFreeEnergy.likelihood_expected(
        torch.from_numpy(pred),
        prior,
        post,
        torch.from_numpy(pref),
        torch.distributions.Normal,
        pref_std=pref_std,
        use_logprob=use_logprob,
    )
    return {k: v.detach().numpy() for k, v in out.items()}


@pytest.mark.parametrize("use_logprob", [False, True])
def test_likelihood_expected_normal_golden(use_logprob):
    loss_mod = _load()
    NormalStoch = _states_attr(loss_mod, "NormalStoch")
    rng = np.random.default_rng(5)
    pred, pref = _images(rng)
    prior_mean = rng.normal(size=(N, A, DZ)).astype(np.float32)
    prior_std = np.exp(rng.normal(scale=0.3, size=(N, A, DZ))).astype(np.float32)
    post_mean = rng.normal(size=(N, A, DZ)).astype(np.float32)
    post_std = np.exp(rng.normal(scale=0.3, size=(N, A, DZ))).astype(np.float32)
    t = lambda x: torch.from_numpy(x)  # noqa: E731
    prior = NormalStoch(t(prior_mean), t(prior_std), t(prior_mean))
    post = NormalStoch(t(post_mean), t(post_std), t(post_mean))
    pref_std = 0.1
    out = _run(loss_mod, pred, pref, prior, post, use_logprob, pref_std)
    np.testing.assert_allclose(out["loss"], -out["extrinsic"] - out["epistemic"], rtol=1e-5)
    record_or_compare(
        f"daif_efe_normal_logprob{int(use_logprob)}",
        inputs={
            "predicted_obs": pred,
            "preferred_obs": pref,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
            "post_mean": post_mean,
            "post_std": post_std,
        },
        outputs=out,
        meta={
            "layout": "predicted_obs (N, A, C, H, W)、preferred_obs (1, C, H, W)、潜在 (N, A, D)。出力 (N, A)",
            "pref_std": pref_std,
            "use_logprob": use_logprob,
        },
        rtol=1e-5,
        atol=1e-3,
    )


def test_likelihood_expected_categorical_golden():
    loss_mod = _load()
    CategoricStoch = _states_attr(loss_mod, "CategoricStoch")
    rng = np.random.default_rng(6)
    pred, pref = _images(rng)

    def probs(shape):
        logits = rng.normal(size=shape)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        return (p / p.sum(-1, keepdims=True)).astype(np.float32)

    prior_probs = probs((N, A, SZ, CZ))
    post_probs = probs((N, A, SZ, CZ))
    t = lambda x: torch.from_numpy(x)  # noqa: E731
    prior = CategoricStoch(t(np.log(prior_probs)), t(prior_probs), t(prior_probs))
    post = CategoricStoch(t(np.log(post_probs)), t(post_probs), t(post_probs))
    out = _run(loss_mod, pred, pref, prior, post, use_logprob=False, pref_std=0.1)
    record_or_compare(
        "daif_efe_categorical",
        inputs={
            "predicted_obs": pred,
            "preferred_obs": pref,
            "prior_probs": prior_probs,
            "post_probs": post_probs,
        },
        outputs=out,
        meta={
            "layout": "潜在の確率 (N, A, S, C)。KL は S で和。出力 (N, A)",
            "pref_std": 0.1,
            "use_logprob": False,
        },
        rtol=1e-5,
        atol=1e-3,
    )


def _states_attr(loss_mod, name):
    # loss.py は `from src.utils.states import StochState, get_dist` をしている。
    # NormalStoch などは get_dist の globals（= states モジュール）から取る。
    return loss_mod.get_dist.__globals__[name]
