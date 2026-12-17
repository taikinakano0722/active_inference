"""Plan2Explore（Sekar et al. 2020）のアンサンブルの不一致。

元: reference_codes/plan2explore/plan2explore/training/utility.py の compute_intrinsic_reward
    （config.use_max_objective が偽の分岐、601-602 行）

    mean, variance = tf.nn.moments(predictions, axes=[0])
    reward, _ = tf.nn.moments(variance, axes=[2])

TF1 は動かせないので、この 2 行を numpy に写して golden を作る（tf.nn.moments の分散は ddof=0）。
写し間違いがないかは、test_source_lines_unchanged で元のファイルの行を照合して確かめる。
reward の正規化（normalize_reward）と intrinsic_reward_scale は含めない。
"""

from __future__ import annotations

import numpy as np

from .._io import record_or_compare
from ._ref import ref_path

SOURCE = ("plan2explore", "plan2explore", "training", "utility.py")
EXPECTED_LINES = [
    "mean, variance = tf.nn.moments(predictions, axes=[0])",
    "reward, _ = tf.nn.moments(variance, axes=[2])",
]


def _tf_moments(x, axes):
    mean = x.mean(axis=tuple(axes))
    var = ((x - np.expand_dims(mean, tuple(axes))) ** 2).mean(axis=tuple(axes))
    return mean, var


def _original(predictions):
    # 元の 2 行の写し
    mean, variance = _tf_moments(predictions, axes=[0])
    reward, _ = _tf_moments(variance, axes=[2])
    return reward


def test_source_lines_unchanged():
    text = ref_path(*SOURCE).read_text(encoding="utf-8")
    stripped = [line.strip() for line in text.splitlines()]
    for line in EXPECTED_LINES:
        assert line in stripped, f"元のコードが変わった可能性: {line}"


def test_disagreement_golden():
    rng = np.random.default_rng(1)
    k, b, t, d = 5, 3, 4, 6
    preds = rng.normal(size=(k, b, t, d)).astype(np.float64)
    preds[:, 0, 0] = preds[0, 0, 0]  # 全員が同じ予測 → 0
    reward = _original(preds)
    assert reward.shape == (b, t)
    assert abs(reward[0, 0]) < 1e-12
    record_or_compare(
        "p2e_disagreement",
        inputs={"predictions": preds.astype(np.float32)},
        outputs={"reward": reward.astype(np.float32)},
        meta={"layout": "predictions: (K, B, T, D)。出力 (B, T)"},
        rtol=1e-5,
        atol=1e-6,
    )
