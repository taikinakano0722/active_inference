"""DreamerV3（Hafner et al.）の部品。

元: reference_codes/dreamerv3/
  - embodied/jax/outs.py: Categorical（unimix）、OneHot、TwoHot（loss と pred）
  - embodied/jax/nets.py: symlog、symexp（AST で取り出す）
  - embodied/jax/heads.py: symexp_twohot の bins の作り方（メソッドの中なので写す）
  - dreamerv3/agent.py: lambda_return（AST で取り出す）

outs.py は jax と functools しか import しないので、ファイルから直接読み込む。
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
chex = pytest.importorskip("chex")

from .._io import record_or_compare  # noqa: E402
from ._ref import extract_functions, ref_path  # noqa: E402

f32 = jnp.float32
# TwoHot の pred の許容誤差（bins の絶対値の最大に掛ける）。GPU と CPU の差は 3e-8 程度。
PRED_ATOL_PER_BIN = 1e-6

HEADS_LINES = [
    "half = jnp.linspace(-20, 0, (self.bins - 1) // 2 + 1, dtype=f32)",
    "half = nets.symexp(half)",
    "bins = jnp.concatenate([half, -half[:-1][::-1]], 0)",
    "half = jnp.linspace(-20, 0, self.bins // 2, dtype=f32)",
    "bins = jnp.concatenate([half, -half[::-1]], 0)",
]


def _outs():
    path = ref_path("dreamerv3", "embodied", "jax", "outs.py")
    spec = importlib.util.spec_from_file_location("_dreamerv3_outs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nets_fns():
    ns = {"jax": jax, "jnp": jnp}
    return extract_functions(ref_path("dreamerv3", "embodied", "jax", "nets.py"), ["symlog", "symexp"], ns)


def _lambda_return():
    ns = {"jax": jax, "jnp": jnp, "chex": chex, "f32": f32}
    return extract_functions(ref_path("dreamerv3", "dreamerv3", "agent.py"), ["lambda_return"], ns)[
        "lambda_return"
    ]


def _bins(n):
    """heads.py の symexp_twohot の bins の写し。"""
    symexp = _nets_fns()["symexp"]
    if n % 2 == 1:
        half = jnp.linspace(-20, 0, (n - 1) // 2 + 1, dtype=f32)
        half = symexp(half)
        bins = jnp.concatenate([half, -half[:-1][::-1]], 0)
    else:
        half = jnp.linspace(-20, 0, n // 2, dtype=f32)
        half = symexp(half)
        bins = jnp.concatenate([half, -half[::-1]], 0)
    return bins


def test_heads_lines_unchanged():
    text = ref_path("dreamerv3", "embodied", "jax", "heads.py").read_text(encoding="utf-8")
    stripped = [line.strip() for line in text.splitlines()]
    for line in HEADS_LINES:
        assert line in stripped, f"元のコードが変わった可能性: {line}"


def test_unimix_categorical_golden():
    outs = _outs()
    rng = np.random.default_rng(7)
    logits_p = rng.normal(scale=3.0, size=(4, 6, 8)).astype(np.float32)
    logits_q = rng.normal(scale=3.0, size=(4, 6, 8)).astype(np.float32)
    events = np.eye(8, dtype=np.float32)[rng.integers(0, 8, size=(4, 6))]
    out = {}
    for unimix in (0.0, 0.01, 0.1):
        p = outs.OneHot(jnp.asarray(logits_p), unimix)
        q = outs.OneHot(jnp.asarray(logits_q), unimix)
        tag = f"u{int(unimix * 100):02d}"
        out[f"logits_{tag}"] = np.asarray(p.dist.logits)
        out[f"entropy_{tag}"] = np.asarray(p.entropy())
        out[f"kl_{tag}"] = np.asarray(p.kl(q))
        out[f"logp_{tag}"] = np.asarray(p.logp(jnp.asarray(events)))
        if unimix:
            probs = np.exp(out[f"logits_{tag}"])
            assert probs.min() >= unimix / 8 - 1e-7  # 確率が unimix/クラス数 を下回らない
    record_or_compare(
        "dreamerv3_unimix",
        inputs={"logits_p": logits_p, "logits_q": logits_q, "events": events},
        outputs=out,
        meta={"layout": "logits (..., classes)。unimix は 0, 0.01, 0.1（タグ u00, u01, u10）"},
        rtol=1e-5,
        atol=1e-6,
    )


def test_symlog_golden():
    fns = _nets_fns()
    x = np.array([-1e4, -10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0, 1e4], np.float32)
    y = np.asarray(fns["symlog"](jnp.asarray(x)))
    back = np.asarray(fns["symexp"](jnp.asarray(y)))
    np.testing.assert_allclose(back, x, rtol=1e-5)
    record_or_compare(
        "dreamerv3_symlog",
        inputs={"x": x},
        outputs={"symlog": y, "symexp_of_symlog": back},
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("n", [255, 8, 7])
def test_twohot_golden(n):
    outs = _outs()
    bins = _bins(n)
    rng = np.random.default_rng(8 + n)
    logits = rng.normal(size=(5, n)).astype(np.float32)
    # bins の範囲内外、bins ちょうど（奇数個なら 0 が bin）の値を混ぜる。
    # 入力は bins から計算せず固定する（bins の値は CPU と GPU で 1e-6 程度ずれるため）。
    b = np.asarray(bins)
    targets = np.array([0.0, 0.3, -2.5, 17.0, 745.0, 1e9, -1e9], np.float32)
    assert abs(targets[-2]) > np.abs(b).max()
    losses = []
    for i in range(len(targets)):
        dist = outs.TwoHot(jnp.asarray(logits), bins)
        tgt = jnp.full((logits.shape[0],), targets[i], f32)
        losses.append(np.asarray(dist.loss(tgt)))
    losses = np.stack(losses)  # (targets, batch)
    pred = np.asarray(outs.TwoHot(jnp.asarray(logits), bins).pred())
    # 一様な確率なら pred はちょうど 0（DreamerV3 が対称な和にしている理由）
    uniform_pred = np.asarray(outs.TwoHot(jnp.zeros((1, n), f32), bins).pred())
    assert abs(uniform_pred[0]) < 1e-6
    record_or_compare(
        f"dreamerv3_twohot_n{n}",
        inputs={"logits": logits, "targets": targets},
        outputs={"bins": b, "loss": losses, "pred": pred},
        meta={"layout": "logits (B, n)、targets (T,)。loss (T, B) = 各 target を全行に使った交差エントロピー"},
        rtol=1e-5,
        atol=1e-5,
        # pred は最大 ±4.8e8 の bins の重み付き和で桁落ちする。誤差は bins の大きさに比例させて見る。
        tols={"pred": (1e-5, PRED_ATOL_PER_BIN * float(np.abs(b).max()))},
    )


def test_lambda_return_golden():
    lam_ret = _lambda_return()
    rng = np.random.default_rng(9)
    b, t = 3, 7
    rew = rng.normal(size=(b, t)).astype(np.float32)
    val = rng.normal(size=(b, t)).astype(np.float32)
    boot = val.copy()
    term = np.zeros((b, t), bool)
    term[1, 4] = True  # 途中で本当に終わる系列
    last = np.zeros((b, t), bool)
    last[2, 3] = True  # 途中で区切れる系列
    disc, lam = 0.99, 0.95
    ret = np.asarray(lam_ret(last, term, rew, val, boot, disc, lam))
    assert ret.shape == (b, t - 1)
    # λ=0 なら 1 歩の TD 目標 r_{t+1} + γ V_{t+1}
    ret0 = np.asarray(lam_ret(last, term, rew, val, boot, disc, 0.0))
    live = (1 - term[:, 1:]) * disc
    np.testing.assert_allclose(ret0, rew[:, 1:] + live * boot[:, 1:], rtol=1e-5)
    record_or_compare(
        "dreamerv3_lambda_return",
        inputs={"last": last, "term": term, "rew": rew, "val": val, "boot": boot},
        outputs={"ret": ret, "ret_lam0": ret0},
        meta={"layout": "各入力 (B, T)。出力 (B, T-1)", "disc": disc, "lam": lam},
        rtol=1e-5,
        atol=1e-6,
    )
