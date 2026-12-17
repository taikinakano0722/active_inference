"""状態の情報利得の過大評価の、設定スイープ（実験計画.md の A4-2）。

state_ig_probe を、観測ヘッドと KL の設定を振って回し、手がかり・おとり・ノイズTV・中央・手がかりの再訪問で、
kl_mc / infonce / loo（M=64）とデコーダの σ_y を seed で平均する。

環境は手がかり・おとり・ノイズTV を全部入れた T 迷路（真の σ_y：手がかり・おとり 0.3、ノイズTV 3.0、ほか 0.1）。

    python -m active_inference.experiments.state_ig_bias --seeds 0 1 2 3 4 --gpus 1 2 3 --jobs 6
    python -m active_inference.experiments.state_ig_bias --summarize-only

書くもの  results/state_ig_bias/<条件>_s<seed>.json（probe の出力）と summary_<grid>.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results" / "state_ig_bias"
BASE = ["--configs", "tmaze", "terms_state", "--run.pretrain", "scripted",
        "--env.tmaze.decoy", "True", "--env.tmaze.noise_tv", "True", "--obs_head.vector", "learned_gauss"]
KL_SETS = {"kl_dflt": {"free_nats": 0.1, "rep_scale": 0.1}, "kl_strong": {"free_nats": 0.0, "rep_scale": 1.0}}
PLACES = ("cue", "decoy", "tv", "center", "revisit")
COLS = ("oracle", "kl_mc_m64", "infonce_m64", "loo_m64", "dec_std")


def conditions(grid: str = "g1") -> dict[str, dict]:
    if grid == "g2":
        return conditions_g2()
    out = {}
    for mn, mx, (kname, kl) in itertools.product((0.05, 0.1), (1.0, 5.0), KL_SETS.items()):
        out[f"lg_min{mn:g}_max{mx:g}_{kname}"] = {"obs_head.min_std": mn, "obs_head.max_std": mx, **kl}
    for kname, kl in KL_SETS.items():
        out[f"shared_max5_{kname}"] = {"obs_head.vector": "shared_gauss", "obs_head.min_std": 0.05,
                                       "obs_head.max_std": 5.0, **kl}
    return out


def conditions_g2() -> dict[str, dict]:
    """g1 の続き。強い KL（free_nats 0・rep_scale 1）は手がかりの情報まで消した（z が文脈を持たない）。
    KL の強さを中間に振り、β-NLL（再構成の重みが σ に比例して小さくなる）を外した条件も見る。max_std は 5。"""
    out = {}
    for fn, rep, beta in itertools.product((0.0, 0.1), (0.1, 0.3, 1.0), (0.0, 0.5)):
        out[f"g2_fn{fn:g}_rep{rep:g}_beta{beta:g}"] = {
            "obs_head.min_std": 0.05, "obs_head.max_std": 5.0, "obs_head.beta_nll": beta,
            "free_nats": fn, "rep_scale": rep}
    return out


def _run(name: str, over: dict, seed: int, gpu: int) -> None:
    path = OUT / f"{name}_s{seed}.json"
    if path.exists():
        return
    argv = [sys.executable, "-m", "active_inference.experiments.state_ig_probe", "--ms", "64", "--keys", "32",
            "--out", str(path), *BASE, "--seed", str(seed)]
    for k, v in over.items():
        argv += [f"--{k}", str(v)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    with open(OUT / f"{name}_s{seed}.log", "w") as log:
        subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)


BEHAV_SETTINGS = {
    "current": "lg_min0.05_max1_kl_dflt",
    "compromise": "g2_fn0_rep0.3_beta0.5",
    "strong_kl": "g2_fn0_rep1_beta0",
}
BEHAV_EST = ("kl_mc", "infonce")


def _all_conditions() -> dict[str, dict]:
    return {**conditions("g1"), **conditions("g2")}


def _run_behav(setting: str, est: str, seed: int, gpu: int) -> None:
    """活用項 ＋ 状態の項（terms_state）で、自分で集めたデータから学習し、評価エピソードの行動を記録する。"""
    logdir = OUT / "behav" / f"{setting}_{est}_s{seed}"
    metrics = logdir / "metrics.jsonl"
    if metrics.exists() and "eval_epstats/log/success/max" in metrics.read_text():
        return
    if logdir.exists():
        shutil.rmtree(logdir)  # 途中で落ちた run（GPU の取り合いなど）はやり直す
    over = {**_all_conditions()[BEHAV_SETTINGS[setting]], "efe_mode": est}
    base = [b for b in BASE if b not in ("--run.pretrain", "scripted")]
    argv = [sys.executable, "-m", "active_inference.train", *base, "--seed", str(seed), "--logdir", str(logdir)]
    for k, v in over.items():
        argv += [f"--{k}", str(v)]
    logdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    with open(logdir / "stdout_runner.txt", "w") as log:
        subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)


def summarize_behav() -> list[dict]:
    """評価エピソード（eval_ の行）の、成功・手がかり・おとり・ノイズTV を訪れた割合。seed で平均 ± 標準誤差。"""
    keys = {"success": "eval_epstats/log/success/max", "cue": "eval_epstats/log/at_cue/max",
            "decoy": "eval_epstats/log/at_decoy/max", "tv": "eval_epstats/log/at_tv/max"}
    rows = []
    for setting, est in itertools.product(BEHAV_SETTINGS, BEHAV_EST):
        per_seed = []
        for f in sorted((OUT / "behav").glob(f"{setting}_{est}_s*/metrics.jsonl")):
            lines = [json.loads(x) for x in open(f) if '"eval_epstats/log/success/max"' in x]
            if lines:
                per_seed.append({k: float(np.mean([ln.get(v, np.nan) for ln in lines])) for k, v in keys.items()})
        if not per_seed:
            continue
        row = {"setting": setting, "est": est, "n": len(per_seed)}
        for k in keys:
            v = np.array([p[k] for p in per_seed])
            row[k] = round(float(np.nanmean(v)), 3)
            row[f"{k}_se"] = round(float(np.nanstd(v) / np.sqrt(len(v))), 3)
        rows.append(row)
    if rows:
        with open(OUT / "summary_behav.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"{r['setting']:11s} {r['est']:8s} n={r['n']:2d} " + " ".join(
                f"{k}={r[k]:.2f}±{r[k + '_se']:.2f}" for k in ("success", "cue", "decoy", "tv")))
    return rows


def summarize(grid: str = "g1") -> list[dict]:
    rows = []
    for name in conditions(grid):
        files = sorted(OUT.glob(f"{name}_s*.json"))
        if not files:
            continue
        sums = [json.load(open(f))["summary"] for f in files]
        row = {"cond": name, "n": len(sums)}
        for place, col in itertools.product(PLACES, COLS):
            v = np.array([s[f"{col}_{place}"] for s in sums if f"{col}_{place}" in s])
            row[f"{place}/{col}"] = round(float(v.mean()), 3) if len(v) else float("nan")
        rows.append(row)
    if rows:
        with open(OUT / f"summary_{grid}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{'条件':28s} n " + " ".join(f"{p + ':kl/nce/σ':>22s}" for p in PLACES))
        for r in rows:
            cells = " ".join(f"{r[f'{p}/kl_mc_m64']:6.2f}/{r[f'{p}/infonce_m64']:5.2f}/{r[f'{p}/dec_std']:5.2f}    "
                             for p in PLACES)
            print(f"{r['cond']:28s} {r['n']} {cells}")
        print("正解: cue 0.69（σ 0.3）、decoy 0（0.3）、tv 0（3.0）、center 0（0.1）、revisit 0（0.3）")
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--gpus", type=int, nargs="+", default=[1])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--match", default="", help="条件名にこの文字列を含むものだけ")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--grid", default="g1", choices=["g1", "g2"])
    p.add_argument("--behav", action="store_true", help="値ではなく行動を比べる（BEHAV_SETTINGS × BEHAV_EST）")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.behav:
        if not args.summarize_only:
            jobs = [(st, e, sd) for st in BEHAV_SETTINGS for e in BEHAV_EST for sd in args.seeds]
            with ThreadPoolExecutor(args.jobs) as ex:
                for i, (st, e, sd) in enumerate(jobs):
                    ex.submit(_run_behav, st, e, sd, args.gpus[i % len(args.gpus)])
        summarize_behav()
        return
    if not args.summarize_only:
        jobs = [(n, o, s) for n, o in conditions(args.grid).items() if args.match in n for s in args.seeds]
        with ThreadPoolExecutor(args.jobs) as ex:
            for i, (n, o, s) in enumerate(jobs):
                ex.submit(_run, n, o, s, args.gpus[i % len(args.gpus)])
    summarize(args.grid)


if __name__ == "__main__":
    main()
