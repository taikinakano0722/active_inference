"""golden の fixture（.npz）の読み書き。numpy だけに依存する。

1 つの fixture は「入力」「出力」「メタ情報」の 3 つの辞書からなる。
npz のキーは `in__名前`、`out__名前`、`meta__名前` とする。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

_PREFIXES = ("in", "out", "meta")


def fixture_path(name: str) -> Path:
    return FIXTURE_DIR / f"{name}.npz"


def save_case(
    name: str,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
    meta: dict | None = None,
) -> Path:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for prefix, d in zip(_PREFIXES, (inputs, outputs, meta or {})):
        for key, value in d.items():
            arrays[f"{prefix}__{key}"] = np.asarray(value)
    path = fixture_path(name)
    np.savez(path, **arrays)
    return path


def load_case(name: str) -> tuple[dict, dict, dict]:
    path = fixture_path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"fixture がありません: {path}。"
            "reference/ のテストを GOLDEN_WRITE=1 で実行して作ってください（README.md）。"
        )
    out: dict[str, dict] = {p: {} for p in _PREFIXES}
    with np.load(path) as data:
        for key in data.files:
            prefix, name_ = key.split("__", 1)
            out[prefix][name_] = data[key]
    return out["in"], out["out"], out["meta"]


def writing_enabled() -> bool:
    return os.environ.get("GOLDEN_WRITE", "") == "1"


def record_or_compare(
    name: str,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
    meta: dict | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-7,
    tols: dict[str, tuple[float, float]] | None = None,
) -> None:
    """GOLDEN_WRITE=1 なら保存する。そうでなければ、保存済みの値と元の実装の出力を比べる。

    比べることで、fixture が今の参考コードから作られたものであることを確かめる。
    tols は出力ごとの (rtol, atol)。指定のない出力には rtol と atol を使う。
    """
    if writing_enabled():
        save_case(name, inputs, outputs, meta)
        return
    saved_in, saved_out, _ = load_case(name)
    for key, value in inputs.items():
        np.testing.assert_array_equal(
            saved_in[key], np.asarray(value), err_msg=f"{name}: 入力 {key} が fixture と違う"
        )
    for key, value in outputs.items():
        r, a = (tols or {}).get(key, (rtol, atol))
        np.testing.assert_allclose(
            np.asarray(value),
            saved_out[key],
            rtol=r,
            atol=a,
            err_msg=f"{name}: 出力 {key} が fixture と違う",
        )
