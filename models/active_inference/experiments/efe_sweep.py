"""EFE の各項の検証実験をまとめて回す（EFE検証実験.md）。

1 本の実行は `python -m active_inference.train ...` と同じ。ここは条件の組み合わせを作り、
run ごとに logdir を分けて順に（--jobs で並列に）起動するだけ。

    python -m active_inference.experiments.efe_sweep --sweep sigma_cue --agent oracle
    python -m active_inference.experiments.efe_sweep --sweep conditions --agent both --seeds 0 1 2
    python -m active_inference.experiments.efe_sweep --sweep beta --agent model --dry_run

出力  <root>/<sweep>/<run>/  （config.yaml、metrics.jsonl、scores.jsonl、scope/）
      <root>/<sweep>/runs.jsonl  （run ごとの条件。efe_plot.py が読む）
scope_viewer の basedir は <root>（実験 = sweep、run = 条件）。
すでに scores.jsonl がある run は飛ばす（--force でやり直す。やり直す run のフォルダは消してから回す）。

スイープ（実装したい環境.md の章）
  sigma_cue   1 章。手がかりの σ を変え、手がかり訪問率が下がるか。状態の項と、曖昧さ抜き（バグ）
  gamma       1 章。方策精度 γ（oracle だけ。モデルの候補型は最良の列を選ぶ）
  tv          1 章。ノイズTV があるとき、状態の項 / 曖昧さ抜き / 活用のみ
  bandit      2 章。パラメータの項 / 曖昧さ抜き / 活用のみ、と非定常（bandit_swap、忘却）
  nav2d       3 章。選好の符号と精度（pref_sign、pref_std）
  conditions  4 章。学習ありの T 迷路で 2³ = 8 条件。モデルはデータ（self / scripted）も振る
  beta        4 章。β_state × β_param の格子
  mountain_car  3 章（ホライズン）。モデルだけ
  ig_value    パラメータ情報利得の上限の確認（reports/2026-12-10_param_ig_value）。バンディットで、
              実用項の 1 サンプル / 16 サンプル平均、正解の値（oracle_count）、計器（rpf）を比べる
  ig_many     同じ比較を 20 本の腕（bandit_many）で。ランダムは 40 回だけで、探索の余地が残る。rpf_boot も足す
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODELS_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = "/workspace/logs/efe_bench"


@dataclass
class Run:
    name: str
    agent: str  # model | oracle
    configs: list[str]
    overrides: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    tags: dict[str, Any] = field(default_factory=dict)  # 図で使う条件（runs.jsonl に書く）

    def argv(self, logdir: Path) -> list[str]:
        args = ["--configs", *self.configs, "--seed", str(self.seed), "--logdir", str(logdir)]
        args += ["--run.agent", self.agent]
        for k, v in self.overrides.items():
            args += [f"--{k}", str(v)]
        return args


def terms(prag: float, state: float, param: float, bug: bool = False) -> dict[str, Any]:
    """項の重み。configs.yaml の terms_* と同じ切り方（活用 ＋ 状態の情報利得 ＋ パラメータの情報利得）。"""
    return {
        "pragmatic_weight": prag,
        "epistemic_weight": state,
        "efe_mode": "entropy" if bug else "kl_mc",
        "efe.param_ig": "bald_cat" if param > 0 else "none",
        "efe.param_weight": param,
    }


# 項の名前 → 重み。図の凡例にもこの名前を使う。
TERM_SETS = {
    "prag": terms(1, 0, 0),
    "state": terms(1, 1, 0),
    "param": terms(1, 0, 1),
    "all": terms(1, 1, 1),
    "bug": terms(1, 1, 0, bug=True),
}
# 4 章の 8 条件。名前は オンの項の頭文字（P=活用、S=状態、T=パラメータ θ。オフは x）。例: PSx
EIGHT = {
    ("P" if p else "x") + ("S" if s else "x") + ("T" if q else "x"): terms(p, s, q)
    for p, s, q in itertools.product((1, 0), repeat=3)
}


def _agents(agent: str, oracle_ok: bool = True) -> list[str]:
    if agent == "both":
        return ["oracle", "model"] if oracle_ok else ["model"]
    if agent == "oracle" and not oracle_ok:
        return []
    return [agent]


def build(sweep: str, agent: str, seeds: list[int], data: list[str]) -> list[Run]:
    runs: list[Run] = []

    def add(name, ag, configs, overrides, tags, datas=("self",)):
        for seed in seeds:
            for d in datas if ag == "model" else ("self",):
                o = dict(overrides)
                if ag == "model":
                    o["run.pretrain"] = "scripted" if d == "scripted" else "none"
                    if d == "scripted_frozen":
                        o["run.pretrain"], o["run.freeze_wm"] = "scripted", True
                    if configs[0] != "mountain_car":  # oracle のある環境では、同じ軌道の oracle/* も記録
                        o.setdefault("run.shadow_oracle", True)
                runs.append(
                    Run(
                        f"{ag}_{name}_{d}_s{seed}" if ag == "model" else f"{ag}_{name}_s{seed}",
                        ag,
                        list(configs),
                        o,
                        seed,
                        {**tags, "agent": ag, "data": d if ag == "model" else "-", "seed": seed},
                    )
                )

    if sweep == "sigma_cue":
        for ag in _agents(agent):
            for cond in ("state", "bug"):
                for sc in (0.1, 0.3, 0.6, 1.0, 2.0, 4.0):
                    add(f"{cond}_sc{sc}", ag, ["tmaze"], {**TERM_SETS[cond], "env.tmaze.sigma_cue": sc},
                        {"cond": cond, "sigma_cue": sc}, data)
    elif sweep == "gamma":
        for g in (0.5, 1, 2, 4, 8, 16, 64):
            for cond in ("state", "prag"):
                add(f"{cond}_g{g}", "oracle", ["tmaze"], {**TERM_SETS[cond], "oracle.gamma": g},
                    {"cond": cond, "gamma": g})
    elif sweep == "tv":
        for ag in _agents(agent):
            for cond in ("prag", "state", "bug"):
                add(cond, ag, ["tmaze", "tmaze_tv"], TERM_SETS[cond], {"cond": cond}, data)
    elif sweep == "bandit":
        for ag in _agents(agent):
            for cond in ("prag", "param", "bug"):
                add(cond, ag, ["bandit"], TERM_SETS[cond], {"cond": cond, "swap": False}, data)
            for forget in (0.0, 0.01):
                add(f"swap_f{forget}", ag, ["bandit", "bandit_swap"],
                    {**TERM_SETS["param"], "oracle.forget": forget},
                    {"cond": f"swap f={forget}", "swap": True}, data)
    elif sweep == "nav2d":
        for ag in _agents(agent):
            for sign in (1.0, -1.0):
                for std in (0.25, 0.5, 1.0):
                    add(f"sign{sign:+.0f}_std{std}", ag, ["nav2d"],
                        {**TERM_SETS["prag"], "env.nav2d.pref_sign": sign, "env.nav2d.pref_std": std},
                        {"cond": f"sign {sign:+.0f}", "pref_std": std}, data)
    elif sweep == "conditions":
        for ag in _agents(agent):
            for cond, w in EIGHT.items():
                add(cond, ag, ["tmaze", "tmaze_learn"], w, {"cond": cond}, data)
    elif sweep == "beta":
        for ag in _agents(agent):
            for bs, bp in itertools.product((0.0, 0.5, 1.0, 2.0), repeat=2):
                add(f"bs{bs}_bp{bp}", ag, ["tmaze", "tmaze_learn"], terms(1, bs, bp),
                    {"beta_state": bs, "beta_param": bp}, data)
    elif sweep in ("rpf", "rpf_tmaze"):
        # パラメータ情報利得の計器の比較（Osband 2018）。cond は計器の名前（configs.yaml のプリセット）。
        # oracle は cond="oracle" で 1 本だけ並べる（計器を持たないため）。
        instruments = {"none": [], "rpf": ["rpf"], "boot": ["boot"], "rpf_boot": ["rpf_boot"]}
        if sweep == "rpf":
            settings = [(swap, ["bandit"] + (["bandit_swap"] if swap else []), "param", pw)
                        for swap in (False, True) for pw in (1, 10)]
        else:
            settings = [(False, ["tmaze", "tmaze_learn"], t, 1) for t in ("param", "all")]
        for swap, envs, t, pw in settings:
            tag = {"swap": swap, "terms": t}
            sfx = f"{t}{'_swap' if swap else ''}"
            if "oracle" in _agents(agent) and pw == 1:
                add(sfx, "oracle", envs, TERM_SETS[t], {**tag, "cond": "oracle", "pw": 1})
            if "model" in _agents(agent):
                w = terms(1, 1 if t == "all" else 0, pw)
                for inst, extra in instruments.items():
                    add(f"{inst}_{sfx}_pw{pw}", "model", envs + extra, w, {**tag, "cond": inst, "pw": pw}, data)
    elif sweep in ("ig_value", "ig_many"):
        # 正しい情報利得を入れたら、深層エージェントの行動は良くなるか。世界モデルとプランナーは同じ。
        # ig_many は 20 本の腕（bandit_many）。ランダムでは集めきれず、探索の余地が残る。
        envs = ["bandit"] if sweep == "ig_value" else ["bandit", "bandit_many"]
        m16 = {"efe.prag_samples": 16}
        conds = {
            "prag_m16": ([], {**TERM_SETS["prag"], **m16}),
            "oracle_ig": ([], {**TERM_SETS["param"], **m16, "efe.param_ig": "oracle_count"}),
            "rpf_ig": (["rpf"], {**TERM_SETS["param"], **m16}),
        }
        if sweep == "ig_value":
            conds = {"prag_m1": ([], TERM_SETS["prag"]), **conds}
        else:
            conds["rpf_boot_ig"] = (["rpf_boot"], {**TERM_SETS["param"], **m16})
        if "oracle" in _agents(agent):
            add("param", "oracle", envs, TERM_SETS["param"], {"cond": "oracle"})
            if sweep == "ig_many":
                add("prag", "oracle", envs, TERM_SETS["prag"], {"cond": "oracle_prag"})
        if "model" in _agents(agent):
            for cond, (extra, w) in conds.items():
                add(cond, "model", [*envs, *extra], w, {"cond": cond}, data)
    elif sweep == "mountain_car":
        for h in (1, 5, 10, 20):
            for cond in ("prag", "state"):
                add(f"{cond}_h{h}", "model", ["mountain_car"], {**TERM_SETS[cond], "horizon": h},
                    {"cond": cond, "horizon": h}, data)
    else:
        raise ValueError(f"未知の sweep: {sweep}")
    return runs


SWEEPS = ("sigma_cue", "gamma", "tv", "bandit", "nav2d", "conditions", "beta", "mountain_car", "rpf", "rpf_tmaze", "ig_value", "ig_many")


def launch(run: Run, root: Path, extra: list[str], force: bool, dry_run: bool) -> tuple[str, int]:
    logdir = root / run.name
    if (logdir / "scores.jsonl").exists() and not force:
        return run.name, 0
    cmd = [sys.executable, "-m", "active_inference.train", *run.argv(logdir), *extra]
    if dry_run:
        print(" ".join(cmd))
        return run.name, 0
    if logdir.exists():
        # metrics.jsonl は追記なので、残すと前の実行と混ざる（--force のとき、または途中で止まった run）
        shutil.rmtree(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if run.agent == "oracle":
        env["JAX_PLATFORMS"] = "cpu"  # oracle は numpy だけで動く。GPU を取らない
    else:
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    with open(logdir / "stdout.txt", "w") as out:
        code = subprocess.call(cmd, cwd=MODELS_DIR, env=env, stdout=out, stderr=subprocess.STDOUT)
    return run.name, code


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", required=True, choices=SWEEPS)
    p.add_argument("--agent", default="oracle", choices=("oracle", "model", "both"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--data", nargs="+", default=["self"], choices=("self", "scripted", "scripted_frozen"),
                   help="モデルの 1 周目のデータ。self: 自分で集める、scripted: 良いデータ、"
                        "scripted_frozen: 良いデータで学習して世界モデルを固定")
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args, extra = p.parse_known_args(argv)  # 残りは train にそのまま渡す（例: --n_rounds 3）

    runs = build(args.sweep, args.agent, args.seeds, args.data)
    root = Path(args.root) / args.sweep
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "runs.jsonl", "a") as f:
            for r in runs:
                f.write(json.dumps({"name": r.name, "agent": r.agent, **r.tags}) + "\n")
    print(f"{args.sweep}: {len(runs)} run → {root}")
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for name, code in pool.map(lambda r: launch(r, root, extra, args.force, args.dry_run), runs):
            status = "ok" if code == 0 else f"失敗（{code}。{root / name / 'stdout.txt'}）"
            if not args.dry_run:
                print(f"  {name}: {status}")
    if not args.dry_run:
        print(f"図: python -m active_inference.experiments.efe_plot --sweep {args.sweep} --root {args.root}")


if __name__ == "__main__":
    main()
