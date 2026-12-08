"""golden テストが呼ぶ、私たちの JAX 実装の関数の一覧。

実装の場所や名前を変えたら、ここの対応表だけを直す。テスト本体は変えない。
各関数の引数と戻り値の約束は README.md の「JAX 側の関数の約束」にある。

まだ実装がない関数のテストは skip になる。
GOLDEN_STRICT=1 のときは skip ではなく失敗にする（実装完了の判定に使う）。
GOLDEN_API_MODULE=モジュール名 のときは、対応表を使わず、そのモジュールから同じ名前の関数を取る。
"""

from __future__ import annotations

import importlib
import os

import pytest

API: dict[str, str] = {
    # パラメータの情報利得（ensemble の軸はすべて先頭 K）
    "jrd_gaussian": "active_inference.efe.param_ig:jrd_gaussian",
    "p2e_disagreement": "active_inference.efe.param_ig:p2e_disagreement",
    "opax_reward": "active_inference.efe.param_ig:opax_reward",
    "bald_categorical_factorized": "active_inference.efe.param_ig:bald_categorical_factorized",
    "bald_categorical_mc": "active_inference.efe.param_ig:bald_categorical_mc",
    # 状態の情報利得
    "gaussian_kl": "active_inference.efe.state_ig:gaussian_kl",
    "categorical_kl": "active_inference.efe.state_ig:categorical_kl",
    # 論文ごとの EFE の組み立て
    "fountas2020_terms": "active_inference.efe.papers:fountas2020_terms",
    "fountas2020_dsprites_log_pref": "active_inference.efe.papers:fountas2020_dsprites_log_pref",
    "daif_efe_terms": "active_inference.efe.papers:daif_efe_terms",
    # DreamerV3 の部品
    "unimix_logits": "active_inference.components.latent:unimix_logits",
    "symlog": "active_inference.components.heads:symlog",
    "symexp": "active_inference.components.heads:symexp",
    "twohot_bins": "active_inference.components.heads:twohot_bins",
    "twohot_target": "active_inference.components.heads:twohot_target",
    "twohot_mean": "active_inference.components.heads:twohot_mean",
    "lambda_return": "active_inference.planners.actor_critic:lambda_return",
}


def _strict() -> bool:
    return os.environ.get("GOLDEN_STRICT", "") == "1"


def _missing(target: str, reason: str):
    msg = f"未実装: {target}（{reason}）"
    if _strict():
        pytest.fail(msg)
    pytest.skip(msg)


def get(name: str):
    """対応表の関数を返す。モジュールや関数がまだなければ skip する。

    モジュールの中で別のモジュールが見つからない場合（実装のバグ）は、skip せずにそのまま失敗させる。
    """
    override = os.environ.get("GOLDEN_API_MODULE", "")
    if override:
        # 試作の実装を 1 つのモジュールにまとめて試すとき用。関数名は対応表のキーと同じにする。
        module = importlib.import_module(override)
        if not hasattr(module, name):
            _missing(f"{override}:{name}", f"{override} に {name} がない")
        return getattr(module, name)
    target = API[name]
    module_name, attr = target.split(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        missing = e.name or ""
        if module_name == missing or module_name.startswith(missing + "."):
            _missing(target, f"モジュール {missing} がない")
        raise
    if not hasattr(module, attr):
        _missing(target, f"{module_name} に {attr} がない")
    return getattr(module, attr)
