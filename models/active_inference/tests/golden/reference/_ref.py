"""参考コードを、改変せずに読み込むための道具。

- `isolated_import`: 参考リポジトリを sys.path に足して import する。
  Fountas と DAIf はどちらもトップレベルのパッケージ名が `src` なので、
  import の前後で `src` 系のモジュールを sys.modules から退避して衝突を防ぐ。
- `extract_functions`: 依存が重すぎて import できないファイルから、
  指定した関数の定義だけを AST で原文のまま取り出して実行する。
  型注釈は定義時に評価されると古い API（例: jax.random.PRNGKeyArray）で落ちるので取り除く。
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import sys
import types
from pathlib import Path

# models/active_inference/tests/golden/reference/_ref.py から proposed_model/ へ
PROJECT_ROOT = Path(__file__).resolve().parents[5]
REF_ROOT = PROJECT_ROOT / "reference_codes"


def ref_path(*parts: str) -> Path:
    """参考コードのパス。reference_codes は git に入っていないので、なければ skip する。"""
    import pytest

    path = REF_ROOT.joinpath(*parts)
    if not path.exists():
        pytest.skip(f"参考コードがありません: {path}")
    return path


@contextlib.contextmanager
def _swapped_modules(prefixes: tuple[str, ...]):
    saved = {
        k: v
        for k, v in sys.modules.items()
        if any(k == p or k.startswith(p + ".") for p in prefixes)
    }
    for k in saved:
        del sys.modules[k]
    try:
        yield
    finally:
        for k in list(sys.modules):
            if any(k == p or k.startswith(p + ".") for p in prefixes):
                del sys.modules[k]
        sys.modules.update(saved)


def isolated_import(
    repo: str,
    module: str,
    stubs: dict[str, types.ModuleType] | None = None,
    purge: tuple[str, ...] = ("src",),
):
    """reference_codes/<repo> を sys.path の先頭に足して module を import し、モジュールを返す。

    stubs は、元のコードが import するが今回の関数では使わない重いモジュールの代役。
    """
    root = str(ref_path(repo))
    stub_names = tuple((stubs or {}).keys())
    with _swapped_modules(purge + stub_names):
        sys.modules.update(stubs or {})
        sys.path.insert(0, root)
        try:
            return importlib.import_module(module)
        finally:
            sys.path.remove(root)


def stub_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


class _StripAnnotations(ast.NodeTransformer):
    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.generic_visit(node)
        node.returns = None
        all_args = node.args.args + node.args.kwonlyargs + node.args.posonlyargs
        for a in all_args:
            a.annotation = None
        if node.args.vararg:
            node.args.vararg.annotation = None
        if node.args.kwarg:
            node.args.kwarg.annotation = None
        return node


def extract_functions(path: Path, names: list[str], namespace: dict) -> dict:
    """path のトップレベル関数 names を原文のまま取り出し、namespace をグローバルにして定義する。

    クラスのメソッドは `クラス名.メソッド名` で指定する（self を含めた関数として返す）。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    found[f"{node.name}.{sub.name}"] = sub
    missing = [n for n in names if n not in found]
    if missing:
        raise KeyError(f"{path} に関数がありません: {missing}")
    result = {}
    for name in names:
        fn_node = _StripAnnotations().visit(found[name])
        fn_node.decorator_list = []
        module = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(module)
        code = compile(module, filename=str(path), mode="exec")
        exec(code, namespace)
        result[name] = namespace[fn_node.name]
    return result
