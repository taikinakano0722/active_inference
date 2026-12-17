"""Fountas et al. 2020（Deep active inference agents using Monte-Carlo methods）の EFE。

元: reference_codes/deep-active-inference-mc/src/torchmodel.py の
    ActiveInferenceModel.calculate_G と check_reward（resolution=64）、src/torchutils.py。

calculate_G はネットワークを呼びながら 3 項を組み立てる。ネットワークの呼び出しを
「決めた配列を呼ばれた順に返す代役」に差し替えて、組み立ての部分だけを golden にする。

calculate_G(s0, pi0, samples=S) が呼ぶ順番:
  1 周目（S 回）: transition_with_sample → decoder(ps1) → encoder_with_sample(po1)
      term0 += check_reward(po1)
      term1 += -sum(H[N(ps1_logvar)] + H[N(qs1_logvar)])
  2 周目（S 回）: decoder(transition_with_sample(...)[0]) → po_theta
                  decoder(reparameterize(ps1_mean, ps1_logvar)) → po_s
      term2_1 += sum H_bernoulli(po_theta),  term2_2 += sum H_bernoulli(po_s)
  G = -term0 + term1 + (term2_1 - term2_2)   （どれも S で平均）

注意: term1 の符号。コードは -(H[p(s)] + H[q(s|o)]) だが、同じファイルの
calculate_G_mean のコメントの式 E[log Q(s|pi) - log Q(s|o,pi)] は H[q] を引く形。
golden はコードのとおりに作る（README.md 参照）。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from .._io import record_or_compare  # noqa: E402
from ._ref import isolated_import  # noqa: E402

S, B, D, W = 3, 4, 5, 6  # サンプル数、行動候補、潜在次元、画像の幅（高さは 64、色は 3）


def _load():
    return isolated_import("deep-active-inference-mc", "src.torchmodel")


class _Replay:
    def __init__(self, items):
        self.items = list(items)
        self.calls = 0

    def __call__(self, *args, **kwargs):
        item = self.items[self.calls]
        self.calls += 1
        return item


def _cases():
    rng = np.random.default_rng(4)
    f32 = np.float32

    def sig(x):
        return (1.0 / (1.0 + np.exp(-x))).astype(f32)

    img = (S, B, 3, 64, W)
    return {
        "po1": sig(rng.normal(scale=2.0, size=img)),
        "ps1_logvar": rng.normal(scale=0.5, size=(S, B, D)).astype(f32),
        "qs1_logvar": rng.normal(scale=0.5, size=(S, B, D)).astype(f32),
        "po_theta": sig(rng.normal(scale=2.0, size=img)),
        "po_s": sig(rng.normal(scale=2.0, size=img)),
    }


def _run_calculate_G(tm, c):
    model = tm.ActiveInferenceModel(
        s_dim=D, pi_dim=4, gamma=1.0, beta_s=1.0, beta_o=1.0, colour_channels=3, resolution=64
    )
    t = {k: torch.from_numpy(v) for k, v in c.items()}
    zeros = torch.zeros(B, D)
    # transition_with_sample: 1 周目 S 回 + 2 周目 S 回。2 周目は ps1 だけが decoder に渡る（値は使わない）。
    trans = [(zeros, zeros, t["ps1_logvar"][i]) for i in range(S)] + [
        (zeros, zeros, zeros) for _ in range(S)
    ]
    # decoder: 1 周目 po1、2 周目は po_theta と po_s が交互
    dec = [t["po1"][i] for i in range(S)]
    for i in range(S):
        dec += [t["po_theta"][i], t["po_s"][i]]
    enc = [(zeros, zeros, t["qs1_logvar"][i]) for i in range(S)]

    model.model_mid.transition_with_sample = _Replay(trans)
    model.model_down.decoder = _Replay(dec)
    model.model_down.encoder_with_sample = _Replay(enc)
    model.model_down.reparameterize = lambda mean, logvar: mean

    with torch.no_grad():
        G, (term0, term1, term2), *_ = model.calculate_G(zeros, torch.zeros(B, 4), samples=S)
    assert model.model_mid.transition_with_sample.calls == 2 * S
    assert model.model_down.decoder.calls == 3 * S
    assert model.model_down.encoder_with_sample.calls == S
    return model, {k: v.numpy() for k, v in dict(G=G, term0=term0, term1=term1, term2=term2).items()}


def test_calculate_G_golden():
    tm = _load()
    c = _cases()
    model, out = _run_calculate_G(tm, c)
    # 1 サンプルごとの選好の対数尤度（check_reward）も入力として保存する
    with torch.no_grad():
        log_pref = np.stack(
            [model.check_reward(torch.from_numpy(c["po1"][i])).numpy() for i in range(S)]
        )
    np.testing.assert_allclose(log_pref.mean(0), out["term0"], rtol=1e-5)
    record_or_compare(
        "fountas2020_terms",
        inputs={**c, "log_pref": log_pref},
        outputs=out,
        meta={
            "layout": "po*: (S, B, 3, 64, W)、*_logvar: (S, B, D)、log_pref: (S, B)。出力 (B,)",
            "term1_note": "元のコードどおり -(H[p(s)] + H[q(s|o)]) の S 平均",
        },
        rtol=1e-5,
        atol=1e-4,
    )


def test_dsprites_log_pref_golden():
    tm = _load()
    c = _cases()
    model = tm.ActiveInferenceModel(
        s_dim=D, pi_dim=4, gamma=1.0, beta_s=1.0, beta_o=1.0, colour_channels=3, resolution=64
    )
    o = c["po1"][0]
    with torch.no_grad():
        log_pref = model.check_reward(torch.from_numpy(o)).numpy()
    record_or_compare(
        "fountas2020_dsprites_log_pref",
        inputs={"o": o},
        outputs={"log_pref": log_pref},
        meta={
            "layout": "o: (B, 3, 64, W)。出力 (B,)",
            "note": "log_bernoulli(o, target): o をサンプル、上半分が 1 の目標画像を確率として扱う。"
            "平均 × 10。目標が 0/1 なので値は log(1e-5) に支配される",
        },
        rtol=1e-5,
        atol=1e-5,
    )


def test_term1_sign_matches_code_not_comment():
    """元のコードの term1 が -(H_p + H_q) であることを記録しておく（コメントの式とは違う）。"""
    tm = _load()
    c = _cases()
    _, out = _run_calculate_G(tm, c)
    log_2_pi_e = np.log(2.0 * np.pi * np.e)
    h_p = 0.5 * (log_2_pi_e + c["ps1_logvar"]).sum(-1)
    h_q = 0.5 * (log_2_pi_e + c["qs1_logvar"]).sum(-1)
    np.testing.assert_allclose(out["term1"], (-(h_p + h_q)).mean(0), rtol=1e-5)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(out["term1"], (-(h_p - h_q)).mean(0), rtol=1e-5)
