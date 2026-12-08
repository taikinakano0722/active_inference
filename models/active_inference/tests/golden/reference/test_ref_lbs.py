"""LBS（Mazzaglia et al. 2022, Latent Bayesian Surprise）の内的報酬。

元: reference_codes/lbs-exploration/exploration/models/lbs.py の LBS.curiosity
    （out_type='distribution'、cur_acc=False の場合。curiosity = KL(表現の予測 ‖ 遷移の予測)）

LBS を本物の __init__ で作り、forward だけを差し替えて、決めた分布を渡す。
stable_baselines3 は RunningMeanStd の import にしか使わないので代役を置く。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
D = torch.distributions

from .._io import record_or_compare  # noqa: E402
from ._ref import isolated_import, stub_module  # noqa: E402


def _load_lbs_class():
    sb3 = stub_module("stable_baselines3")
    sb3_common = stub_module("stable_baselines3.common")
    sb3_rms = stub_module("stable_baselines3.common.running_mean_std", RunningMeanStd=object)
    mod = isolated_import(
        "lbs-exploration",
        "exploration.models.lbs",
        stubs={
            "stable_baselines3": sb3,
            "stable_baselines3.common": sb3_common,
            "stable_baselines3.common.running_mean_std": sb3_rms,
        },
        purge=("exploration",),
    )
    return mod.LBS


def _cases():
    rng = np.random.default_rng(3)
    b, d = 8, 5
    post_mean = rng.normal(size=(b, d)).astype(np.float32)
    post_std = np.exp(rng.normal(scale=0.3, size=(b, d))).astype(np.float32)
    prior_mean = rng.normal(size=(b, d)).astype(np.float32)
    prior_std = np.exp(rng.normal(scale=0.3, size=(b, d))).astype(np.float32)
    # 1 行目は事後 = 事前（KL 0）
    post_mean[0], post_std[0] = prior_mean[0], prior_std[0]
    return post_mean, post_std, prior_mean, prior_std


def test_curiosity_golden():
    LBS = _load_lbs_class()
    post_mean, post_std, prior_mean, prior_std = _cases()
    b, d = post_mean.shape
    model = LBS(
        obs_size=(d,),
        act_size=2,
        state_size=d,
        hidden_size=8,
        device="cpu",
        out_type="distribution",
        cur_acc=False,
    )

    trans = D.independent.Independent(
        D.Normal(torch.from_numpy(prior_mean), torch.from_numpy(prior_std)), 1
    )
    repr_ = D.independent.Independent(
        D.Normal(torch.from_numpy(post_mean), torch.from_numpy(post_std)), 1
    )
    target = torch.zeros(b, d)
    model.forward = lambda obs, act, next_obs: (target, trans, repr_)

    with torch.no_grad():
        curiosity = model.curiosity(None, None, None).numpy()
    assert curiosity.shape == (b,)
    assert abs(curiosity[0]) < 1e-6
    assert np.all(curiosity >= -1e-6)
    record_or_compare(
        "lbs_curiosity",
        inputs={
            "post_mean": post_mean,
            "post_std": post_std,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
        },
        outputs={"curiosity": curiosity},
        meta={"layout": "各入力 (B, D)。出力 (B,) = KL(事後‖事前) を D で和"},
        rtol=1e-5,
        atol=1e-6,
    )
