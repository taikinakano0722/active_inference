"""EFE の各項の検証実験をまとめて回す（EFE検証実験.md）。

1 本の実行は `python -m active_inference.train ...` と同じ。ここは条件の組み合わせを作り、
run ごとに logdir を分けて順に（--jobs で並列に）起動するだけ。

    python -m active_inference.experiments.efe_sweep --sweep sigma_cue --agent oracle
    python -m active_inference.experiments.efe_sweep --sweep conditions --agent both --seeds 0 1 2
    python -m active_inference.experiments.efe_sweep --sweep beta --agent model --dry_run

出力  <root>/<sweep>/<run>/  （config.yaml、metrics.jsonl、scores.jsonl、scope/）
      <root>/<sweep>/runs.jsonl  （run ごとの条件。efe_plot.py が読む）
scope_viewer の basedir は <root>（実験 = sweep、run = 条件）。
すでに scores.jsonl があり、.running（実行中の印。正常終了で消す）が無い run は飛ばす（--force でやり直す。やり直す run のフォルダは消してから回す）。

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
  ig_tune_inst / ig_tune_weight / ig_final
              報酬を当てる計器（laplace、アンサンブル・MC Dropout の報酬版）と z' 版のアンサンブルを、
              ハイパーパラメータを合わせて比べる（reports/2026-12-11_param_ig_laplace）。腕 20 本だけ。
                ig_tune_inst    計器の設定の格子（param_weight=1、prag_source=decoder）。seed は調整用（100〜104）
                ig_tune_weight  計器ごとの最良の設定で、param_weight と prag_source を振る
                ig_final        選んだ設定で最終比較（seed 0〜9。決めておいた規則で 10〜19 を足した）
  ig_explore  パラメータの項が効くかを確かめる（reports/2026-12-11_param_ig_explore）。環境の 3 版
              （len20_subset、len1_random、len1_subset。IG_ENV_VARIANTS）× 8 条件。--match で版や条件を絞れる
                ig_ablate       実用項を計器の平均にした条件で、パラメータの項を 0 にした対照（--root の
                                ig_final と seed を合わせ、ig_compare --sweep ig_final --extra ig_ablate で並べる）
              前の段で選んだ設定は ig_compare --select が results/ig_compare/selected_*.json に書き、次の段が読む。
  ig_joint    パラメータの情報利得を行動列の中で縮めるか（efe.param_joint。実験計画.md の A4-4）。len20_subset で、
              ホライズン 1 / 3 / 5 × {prag_lap_input、laplace_input、＋joint、oracle_ig_lap、＋joint、oracle}。
              候補数はホライズンに合わせて増やす（IG_JOINT_CANDIDATES）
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
SELECTED_DIR = Path(__file__).resolve().parents[1] / "results" / "ig_compare"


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
                    if d == "self":
                        o.setdefault("run.pretrain", "none")  # 条件が pretrain を指定していれば（arms など）それを使う
                    else:
                        o["run.pretrain"] = "scripted"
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
    elif sweep == "ig_explore":
        for cond, configs, over, tags in ig_explore_conditions():
            ag = "oracle" if "oracle_agent" in cond else "model"
            if ag not in _agents(agent):
                continue
            tags = {**tags, "configs": configs, "overrides": over}
            add(cond, ag, ["bandit", "bandit_many", *configs], over, tags, data)
    elif sweep == "ig_joint":
        for cond, configs, over, tags in ig_joint_conditions():
            ag = "oracle" if "oracle_agent" in cond else "model"
            if ag not in _agents(agent):
                continue
            tags = {**tags, "configs": configs, "overrides": over}
            add(cond, ag, ["bandit", "bandit_many", *configs], over, tags, data)
    elif sweep in ("ig_tune_inst", "ig_tune_weight", "ig_final", "ig_ablate"):
        for cond, configs, over, tags in ig_conditions(sweep):
            ag = "oracle" if cond.startswith("oracle_agent") else "model"
            if ag not in _agents(agent):
                continue
            tags = {"cond": tags.pop("family", cond), **tags, "configs": configs, "overrides": over}
            add(cond, ag, ["bandit", "bandit_many", *configs], over, tags, data)
    elif sweep == "mountain_car":
        for h in (1, 5, 10, 20):
            for cond in ("prag", "state"):
                add(f"{cond}_h{h}", "model", ["mountain_car"], {**TERM_SETS[cond], "horizon": h},
                    {"cond": cond, "horizon": h}, data)
    else:
        raise ValueError(f"未知の sweep: {sweep}")
    return runs


SWEEPS_EXTRA = ("ig_joint",)
SWEEPS = ("sigma_cue", "gamma", "tv", "bandit", "nav2d", "conditions", "beta", "mountain_car", "rpf", "rpf_tmaze", "ig_value",
          "ig_many", "ig_tune_inst", "ig_tune_weight", "ig_final", "ig_ablate", "ig_explore", *SWEEPS_EXTRA)

# --- 報酬を当てる計器の比較（ig_tune_inst / ig_tune_weight / ig_final） ---

# 全条件に共通: 実用項 16 サンプル、パラメータの項だけ（状態の項なし）、毎歩の較正の記録。
IG_COMMON = {**TERM_SETS["param"], "efe.prag_samples": 16, "run.log_ig_pairs": True}
# 計器の族 → 調整 1 の格子。値は (名前, configs.yaml のプリセット, 上書き)。
IG_FAMILIES = ("laplace", "ens_reward", "drop_reward", "ens_z")


def _num(v: float) -> str:
    return f"{v:g}"


def ig_inst_grid() -> dict[str, list[tuple[str, list[str], dict[str, Any]]]]:
    grid: dict[str, list] = {f: [] for f in IG_FAMILIES}
    for feat in ("input", "head"):
        for pv in (0.25, 1.0, 4.0):
            for noise in (0.0, 0.25):
                grid["laplace"].append((
                    f"lap_{feat}_pv{_num(pv)}_n{_num(noise)}", [],
                    {"efe.param_ig": "laplace", "laplace.features": feat, "laplace.prior_var": pv, "laplace.noise": noise},
                ))
    for ps in (0.0, 0.3, 1.0, 3.0):
        for keep in (1.0, 0.5):
            grid["ens_reward"].append((
                f"ensr_ps{_num(ps)}_k{_num(keep)}", [],
                {"efe.param_ig": "gauss_ig", "ensemble.target": "reward", "ensemble.prior_scale": ps,
                 "ensemble.bootstrap_keep": keep},
            ))
    for rate in (0.05, 0.1, 0.2):
        grid["drop_reward"].append((
            f"dropr_r{_num(rate)}", [],
            {"efe.param_ig": "mc_dropout", "ensemble.target": "reward", "ensemble.dropout": rate},
        ))
    for ps in (1.0, 3.0, 10.0):
        for keep in (1.0, 0.5):
            grid["ens_z"].append((
                f"ensz_ps{_num(ps)}_k{_num(keep)}", [],
                {"efe.param_ig": "bald_cat", "ensemble.prior_scale": ps, "ensemble.bootstrap_keep": keep},
            ))
    return grid


# --- パラメータの項が効くかを確かめる（ig_explore、reports/2026-12-11_param_ig_explore） ---

# 環境の版 → (プリセット, 上書き)。pretrain は efe_sweep の add が "none" を入れないよう上書きにも書く。
IG_ENV_VARIANTS: dict[str, tuple[list[str], dict[str, Any]]] = {
    "len20_subset": (["pretrain_subset"], {"run.pretrain": "arms"}),
    "len1_random": (["bandit_one"], {}),
    "len1_subset": (["bandit_one", "pretrain_subset"], {"run.pretrain": "arms"}),
}


def ig_explore_conditions() -> list[tuple[str, list[str], dict[str, Any], dict[str, Any]]]:
    """版 × 条件。条件の中身は計画（plans/…）の表のとおり。ラプラスと ens_z の設定は selected_final.json。"""
    sel = load_selected("final")
    lap = {k: v for k, v in sel["laplace"]["overrides"].items() if k.startswith("laplace.")}
    log = {"run.log_steps": True, "run.log_arm_values": True}
    prag = {**TERM_SETS["prag"], "efe.prag_samples": 16, **log}
    param = {**TERM_SETS["param"], "efe.prag_samples": 16, **log}
    conds = {
        "prag_m16": prag,
        "prag_lap": {**prag, "efe.prag_source": "laplace", **lap},
        "oracle_ig": {**param, "efe.param_ig": "oracle_count", "efe.param_weight": 1.0},
        "oracle_ig_lap": {**param, "efe.param_ig": "oracle_count", "efe.param_weight": 1.0,
                          "efe.prag_source": "laplace", **lap},
        "laplace": {**param, **sel["laplace"]["overrides"], **log},
        "ens_z": {**param, **sel["ens_z"]["overrides"], **log},
        # 事後に足した条件（最初の結果を見てから）: 学習した特徴（head）は未試行の腕を見分けなかった（IG が試した腕の
        # 1.1 倍）ので、生の入力 [h, z, a] の上のラプラス。重みは oracle_ig_lap と同じ 1。
        "laplace_input": {**param, "efe.param_ig": "laplace", "efe.param_weight": 1.0, "efe.prag_source": "laplace",
                          "laplace.features": "input", "laplace.prior_var": 1.0, "laplace.noise": 0.0},
        # その対照: 同じ入力特徴のラプラスの平均を実用項にし、パラメータの項は 0（laplace_input の実用項と同じ）。
        "prag_lap_input": {**prag, "efe.prag_source": "laplace", "laplace.features": "input", "laplace.prior_var": 1.0,
                           "laplace.noise": 0.0},
        "oracle_agent_param": {**TERM_SETS["param"], "run.log_steps": True},
        "oracle_agent_prag": {**TERM_SETS["prag"], "run.log_steps": True},
    }
    out = []
    for variant, (presets, vover) in IG_ENV_VARIANTS.items():
        for cond, over in conds.items():
            o = {**over, **vover}
            if "oracle_agent" in cond:
                o = {k: v for k, v in o.items() if not k.startswith(("efe.prag_samples", "run.log_arm_values"))}
            name = f"{variant}_{cond}"
            out.append((name, list(presets), o, {"cond": cond.replace("oracle_agent_param", "oracle").replace(
                "oracle_agent_prag", "oracle_prag"), "variant": variant, "setting": cond}))
    return out


IG_JOINT_HORIZONS = (1, 3, 5)
# 腕 20 本。ホライズン 1 は全列挙（32 ≥ 20）。3・5 は列を一様に引くので、先頭の行動がどの腕にも十分行き渡る数にする。
IG_JOINT_CANDIDATES = {1: 32, 3: 512, 5: 1024}


def ig_joint_conditions() -> list[tuple[str, list[str], dict[str, Any], dict[str, Any]]]:
    """ig_explore の len20_subset の条件から、ラプラス（生の入力）と正解の表の系統を取り出し、joint 版を足す。"""
    base = {name.split("len20_subset_", 1)[1]: (configs, over, tags)
            for name, configs, over, tags in ig_explore_conditions() if name.startswith("len20_subset_")}
    picks = {
        "prag_lap_input": ("prag_lap_input", {}),
        "laplace_input": ("laplace_input", {}),
        "laplace_input_joint": ("laplace_input", {"efe.param_joint": True}),
        "oracle_ig_lap": ("oracle_ig_lap", {}),
        "oracle_ig_lap_joint": ("oracle_ig_lap", {"efe.param_joint": True}),
        "oracle_agent_param": ("oracle_agent_param", {}),
    }
    out = []
    for h in IG_JOINT_HORIZONS:
        hz = {"horizon": h, "candidate_count": IG_JOINT_CANDIDATES[h]}
        for cond, (src, extra) in picks.items():
            configs, over, tags = base[src]
            o = {**over, **extra, **hz}
            name = f"h{h}_{cond}"
            out.append((name, list(configs), o, {**tags, "cond": cond.replace("oracle_agent_param", "oracle"),
                                                 "variant": f"h{h}", "setting": cond, "horizon": h}))
    return out


def load_selected(stage: str) -> dict[str, dict[str, Any]]:
    """ig_compare --select が書いた {族: {"name", "overrides"}}。"""
    path = SELECTED_DIR / f"selected_{stage}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} がありません。前の段のあとで ig_compare --select を回してください。")
    return json.loads(path.read_text())


def ig_conditions(sweep: str) -> list[tuple[str, list[str], dict[str, Any], dict[str, Any]]]:
    """(条件名, プリセット, 上書き, タグ) の並び。"""
    out = []
    base_prag = {**TERM_SETS["prag"], "efe.prag_samples": 16, "run.log_ig_pairs": False}
    if sweep == "ig_tune_inst":
        for fam, cells in ig_inst_grid().items():
            for name, configs, over in cells:
                out.append((name, configs, {**IG_COMMON, **over}, {"family": fam, "setting": name}))
        return out
    if sweep == "ig_tune_weight":
        out.append(("prag_m16", [], base_prag, {"family": "prag_m16", "setting": "prag_m16"}))
        for fam, sel in load_selected("inst").items():
            weights = (0.25, 0.5, 1.0, 2.0) if fam == "ens_z" else (0.5, 1.0, 2.0)
            sources = ("decoder",) if fam == "ens_z" else ("decoder", "instrument")
            for w in weights:
                for src in sources:
                    name = f"{sel['name']}_w{_num(w)}_{src}"
                    over = {**IG_COMMON, **sel["overrides"], "efe.param_weight": w, "efe.prag_source": src}
                    out.append((name, [], over, {"family": fam, "setting": name}))
        return out
    if sweep == "ig_ablate":
        # ig_final で効いた条件の切り分け: 実用項を計器の平均にしたまま、パラメータの項を 0 にする
        for fam, sel in load_selected("final").items():
            if sel["overrides"].get("efe.prag_source") == "instrument":
                over = {**IG_COMMON, **sel["overrides"], "efe.param_weight": 0.0}
                out.append((f"{fam}_prag_only", [], over, {"family": f"{fam}_prag_only", "setting": f"{sel['name']}_w0"}))
        return out
    # ig_final
    out.append(("oracle_agent_param", [], TERM_SETS["param"], {"family": "oracle"}))
    out.append(("oracle_agent_prag", [], TERM_SETS["prag"], {"family": "oracle_prag"}))
    out.append(("prag_m16", [], base_prag, {"family": "prag_m16"}))
    out.append(("oracle_ig", [], {**IG_COMMON, "efe.param_ig": "oracle_count"}, {"family": "oracle_ig"}))
    out.append(("rpf_ig", ["rpf"], dict(IG_COMMON), {"family": "rpf_ig"}))  # 12-10 の調整前の設定
    for fam, sel in load_selected("final").items():
        out.append((fam, [], {**IG_COMMON, **sel["overrides"]}, {"family": fam, "setting": sel["name"]}))
    return out


def launch(run: Run, root: Path, extra: list[str], force: bool, dry_run: bool, gpu: str | None = None) -> tuple[str, int]:
    logdir = root / run.name
    # scores.jsonl はエピソードごとに書かれるので、途中で止めた run にもある。.running が残っていたら終わっていない。
    if (logdir / "scores.jsonl").exists() and not (logdir / ".running").exists() and not force:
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
        # 並列に回すと numpy（BLAS）と XLA の CPU スレッドが取り合って極端に遅くなる（12 コアで 6 並列のとき
        # 1 run が 5 分 → 30 分）。run ごとのスレッドを絞る。
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(var, "2")
        env.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
    (logdir / ".running").touch()
    with open(logdir / "stdout.txt", "w") as out:
        code = subprocess.call(cmd, cwd=MODELS_DIR, env=env, stdout=out, stderr=subprocess.STDOUT)
    if code == 0:
        (logdir / ".running").unlink()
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
    p.add_argument("--gpus", nargs="*", default=[], help="モデルの run に順番に割り当てる GPU の番号（CUDA_VISIBLE_DEVICES）")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--match", default="", help="run の名前がこの正規表現に合うものだけ回す（例: 'len1_.*laplace'）")
    args, extra = p.parse_known_args(argv)  # 残りは train にそのまま渡す（例: --n_rounds 3）

    runs = build(args.sweep, args.agent, args.seeds, args.data)
    if args.match:
        import re

        runs = [r for r in runs if re.search(args.match, r.name)]
    root = Path(args.root) / args.sweep
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "runs.jsonl", "a") as f:
            for r in runs:
                f.write(json.dumps({"name": r.name, "agent": r.agent, **r.tags}) + "\n")
    print(f"{args.sweep}: {len(runs)} run → {root}")
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        gpus = [str(g) for g in args.gpus]
        jobs = [(r, gpus[i % len(gpus)] if gpus else None) for i, r in enumerate(runs)]
        for name, code in pool.map(lambda rg: launch(rg[0], root, extra, args.force, args.dry_run, rg[1]), jobs):
            status = "ok" if code == 0 else f"失敗（{code}。{root / name / 'stdout.txt'}）"
            if not args.dry_run:
                print(f"  {name}: {status}")
    if not args.dry_run:
        print(f"図: python -m active_inference.experiments.efe_plot --sweep {args.sweep} --root {args.root}")


if __name__ == "__main__":
    main()
