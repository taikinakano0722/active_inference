"""efe_sweep.py の結果から図を作る（DreamerV3 の plot.py に当たる。EFE検証実験.md）。

    python -m active_inference.experiments.efe_plot --sweep sigma_cue
    python -m active_inference.experiments.efe_plot --sweep conditions --root /workspace/logs/efe_bench

読むもの  <root>/<sweep>/runs.jsonl と、各 run の metrics.jsonl（1 エピソード 1 行）
書くもの  <root>/<sweep>/plots/*.png
          <root>/<sweep>/plots/summary.csv（run ごとの最終値）
          <root>/<sweep>/summary/scope/  （同じ図を画像として。scope_viewer で run「summary」を開く）

「最終値」は、評価（eval_*）があればその平均、なければ学習の最後の 20% のエピソードの平均。
seed をまたいで平均し、ひげは標準偏差。
図の色は条件（cond）ごとに固定。oracle は実線、モデルは破線。
コンテナに日本語フォントがないので、図の中の文字は英語（条件名の対応は COND_LABEL）。
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_ROOT = "/workspace/logs/efe_bench"

# --- 見た目（dataviz の既定パレット。色は条件に固定し、並び順では決めない） ---
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COND_ORDER = [
    "state", "bug", "prag", "param", "all",
    "PST", "PSx", "PxT", "Pxx", "xST", "xSx", "xxT", "xxx",
    "swap f=0.0", "swap f=0.01", "sign +1", "sign -1",
    "oracle", "none", "rpf", "boot", "rpf_boot",  # rpf / rpf_tmaze スイープの計器
    "prag_m1", "prag_m16", "oracle_ig", "rpf_ig", "rpf_boot_ig", "oracle_prag",  # ig_value / ig_many スイープ
    "laplace", "ens_reward", "drop_reward", "ens_z",  # ig_tune_* / ig_final スイープ（報酬を当てる計器）
]
COND_LABEL = {
    "state": "prag+state", "bug": "no ambiguity (bug)", "prag": "prag only", "param": "prag+param",
    "all": "all", "PST": "all (P+S+T)", "PSx": "prag+state", "PxT": "prag+param", "Pxx": "prag only",
    "xST": "state+param", "xSx": "state only", "xxT": "param only", "xxx": "none",
    "oracle": "oracle", "none": "ensemble (init only)", "rpf": "+ random prior",
    "boot": "+ bootstrap", "rpf_boot": "+ prior + bootstrap",
    "prag_m1": "prag (1 sample)", "prag_m16": "prag (16 samples)",
    "oracle_ig": "prag16 + true param IG", "rpf_ig": "prag16 + ensemble (rpf)",
    "rpf_boot_ig": "prag16 + ensemble (rpf+boot)", "oracle_prag": "oracle (prag only)",
    "laplace": "prag16 + Laplace (reward)", "ens_reward": "prag16 + ensemble (reward)",
    "drop_reward": "prag16 + MC dropout (reward)", "ens_z": "prag16 + ensemble (z', tuned)",
}
RPF_CONDS = ["oracle", "none", "rpf", "boot", "rpf_boot"]
AGENT_STYLE = {"oracle": "-", "model": "--"}
METRIC_COLOR = {"cue": SERIES[0], "decoy": SERIES[1], "success": SERIES[2], "tv": SERIES[4]}

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "lines.linewidth": 1.5, "lines.markersize": 6, "legend.frameon": False,
    "figure.dpi": 110, "savefig.bbox": "tight",
})


def cond_color(cond: str) -> str:
    if cond in COND_ORDER:
        return SERIES[COND_ORDER.index(cond) % len(SERIES)]
    return "#888888"  # 知らない条件は灰色（色を巡回させない）


def label(cond: Any) -> str:
    return COND_LABEL.get(cond, str(cond))


# --- 読み込み ---

KEYS = {
    "cue": "epstats/log/at_cue/max",
    "tv": "epstats/log/at_tv/max",
    "decoy": "epstats/log/at_decoy/max",
    "success": "epstats/log/success/max",
    "score": "episode/score",
    "length": "episode/length",
    "regret": "epstats/log/regret/sum",
    "best": "epstats/log/best/avg",
    "noisy": "epstats/log/noisy/avg",
    "dist": "epstats/log/dist/avg",
    "at_goal": "epstats/log/at_goal/avg",
    "t_reach": "epstats/log/t_reach/max",
    "optimal_len": "epstats/log/optimal_len/max",
    "max_pos": "epstats/log/max_pos/max",
}


class RunData:
    def __init__(self, meta: dict[str, Any], logdir: Path):
        self.meta = meta
        self.name = meta["name"]
        self.train: list[dict[str, float]] = []
        self.eval: list[dict[str, float]] = []
        path = logdir / "metrics.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if "episode/score" in row:
                    self.train.append(row)
                elif "eval_episode/score" in row:
                    self.eval.append({k[len("eval_"):]: v for k, v in row.items() if k.startswith("eval_")})

    @property
    def ok(self) -> bool:
        return bool(self.train)

    def series(self, key: str, mode: str = "train") -> np.ndarray:
        rows = self.train if mode == "train" else self.eval
        k = KEYS.get(key, key)
        return np.array([r.get(k, np.nan) for r in rows], dtype=float)

    def final_values(self, key: str) -> np.ndarray:
        """final と同じ区間（eval があれば eval、なければ学習の最後の 20%）のエピソードごとの値。"""
        if self.eval:
            return self.series(key, "eval")
        vals = self.series(key)
        return vals[-max(1, len(vals) // 5):]

    def final(self, key: str) -> float:
        if self.eval:
            vals = self.series(key, "eval")
        else:
            vals = self.series(key)
            vals = vals[-max(1, len(vals) // 5):]
        vals = vals[~np.isnan(vals)]
        return float(vals.mean()) if len(vals) else np.nan

    def late(self, key: str, n: int = 30) -> float:
        vals = self.series(key)[-n:]
        vals = vals[~np.isnan(vals)]
        return float(vals.mean()) if len(vals) else np.nan


def load(root: Path) -> list[RunData]:
    metas: dict[str, dict[str, Any]] = {}
    for line in (root / "runs.jsonl").read_text().splitlines():
        m = json.loads(line)
        metas[m["name"]] = m  # 何度も回したときは最後の行
    runs = [RunData(m, root / name) for name, m in metas.items()]
    missing = [r.name for r in runs if not r.ok]
    if missing:
        print(f"結果のない run を飛ばします: {len(missing)} 本（例: {missing[0]}）")
    return [r for r in runs if r.ok]


def group(runs: list[RunData], *keys: str) -> dict[tuple, list[RunData]]:
    out: dict[tuple, list[RunData]] = defaultdict(list)
    for r in runs:
        out[tuple(r.meta.get(k) for k in keys)].append(r)
    return dict(out)


def mean_sd(values: list[float]) -> tuple[float, float]:
    a = np.array([v for v in values if not np.isnan(v)])
    if not len(a):
        return np.nan, np.nan
    return float(a.mean()), float(a.std())


def smooth(x: np.ndarray, w: int = 10) -> np.ndarray:
    """移動平均。値のないエピソード（例: 1 周目のランダム行動には efe/* がない）は数えない。"""
    if len(x) < w:
        return x
    ok = ~np.isnan(x)
    num = np.convolve(np.where(ok, x, 0.0), np.ones(w), mode="valid")
    den = np.convolve(ok.astype(float), np.ones(w), mode="valid")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def stack_curves(runs: list[RunData], key: str, w: int = 10) -> tuple[np.ndarray, np.ndarray]:
    curves = [smooth(r.series(key), w) for r in runs]
    n = min(len(c) for c in curves)
    a = np.stack([c[:n] for c in curves])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 全 seed で値のない区間は nan のまま
        return np.nanmean(a, 0), np.nanstd(a, 0)


def agents_of(runs: list[RunData]) -> list[str]:
    return [a for a in ("oracle", "model") if any(r.meta["agent"] == a for r in runs)]


def series_label(cond: str, agent: str, data: str | None = None) -> str:
    s = f"{label(cond)} ({agent}"
    if agent == "model" and data and data != "self":
        s += f", {data}"
    return s + ")"


# --- 図 ---


def line_vs_param(runs, param, metrics, xlabel, logx=False):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), squeeze=False)
    groups = group(runs, "cond", "agent", "data")
    for ax, (metric, title) in zip(axes[0], metrics):
        for (cond, agent, data), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            by_x = group(rs, param)
            xs = sorted(x for (x,) in by_x)
            ms = [mean_sd([r.final(metric) for r in by_x[(x,)]]) for x in xs]
            ax.errorbar(xs, [m for m, _ in ms], yerr=[s for _, s in ms], color=cond_color(cond),
                        ls=AGENT_STYLE[agent], marker="o", capsize=2, label=series_label(cond, agent, data))
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.05, 1.05)
        if logx:
            ax.set_xscale("log")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    return fig


def bars(runs, metrics, conds=None):
    groups = group(runs, "cond", "agent", "data")
    conds = conds or [c for c in COND_ORDER if any(k[0] == c for k in groups)]
    variants = sorted({(a, d) for (_, a, d) in groups}, key=lambda t: (t[0] != "oracle", str(t[1])))
    width_in = max(3.2, 0.35 * len(conds) * len(variants) + 1.0)
    fig, axes = plt.subplots(1, len(metrics), figsize=(width_in * len(metrics), 3.6), squeeze=False)
    width = 0.8 / len(variants)
    for ax, (metric, title) in zip(axes[0], metrics):
        for j, (agent, data) in enumerate(variants):
            for i, cond in enumerate(conds):
                rs = groups.get((cond, agent, data), [])
                if not rs:
                    continue
                m, s = mean_sd([r.final(metric) for r in rs])
                ax.bar(i + (j - (len(variants) - 1) / 2) * width, m, width * 0.92, yerr=s, capsize=2,
                       color=cond_color(cond), edgecolor="white", linewidth=1,
                       hatch=None if agent == "oracle" else "//", alpha=1.0 if agent == "oracle" else 0.75)
        ax.set_xticks(range(len(conds)), [label(c) for c in conds], rotation=30, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#999999", hatch=None if a == "oracle" else "//",
                             edgecolor="white") for a, _ in variants]
    axes[0][-1].legend(handles, [a if a == "oracle" else f"model ({d})" for a, d in variants],
                       loc="center left", bbox_to_anchor=(1.02, 0.5))
    return fig


def learning_curves(runs, metrics, w=10):
    """条件ごとの小さな図（small multiples）。線は指標、線種は agent。"""
    groups = group(runs, "cond")
    conds = [c for c in COND_ORDER if (c,) in groups] + sorted(c for (c,) in groups if c not in COND_ORDER)
    cols = min(4, len(conds))
    rows = (len(conds) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.8 * rows), squeeze=False, sharey=True)
    for ax in axes.flat[len(conds):]:
        ax.axis("off")
    for ax, cond in zip(axes.flat, conds):
        by_agent = group(groups[(cond,)], "agent", "data")
        for (agent, data), rs in sorted(by_agent.items(), key=lambda kv: kv[0][0] != "oracle"):
            for metric in metrics:
                m, s = stack_curves(rs, metric, w)
                x = np.arange(len(m)) + w
                ax.plot(x, m, color=METRIC_COLOR[metric], ls=AGENT_STYLE[agent])
                ax.fill_between(x, m - s, m + s, color=METRIC_COLOR[metric], alpha=0.12, linewidth=0)
        ax.set_title(label(cond))
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("episode")
    handles = [plt.Line2D([], [], color=METRIC_COLOR[m]) for m in metrics]
    handles += [plt.Line2D([], [], color=TEXT2, ls=AGENT_STYLE[a]) for a in agents_of(runs)]
    names = {"cue": "cue visit", "decoy": "decoy visit", "success": "success", "tv": "TV visit"}
    fig.legend(handles, [names[m] for m in metrics] + agents_of(runs), loc="upper center",
               ncol=len(handles), bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return fig


def heatmaps(runs, metrics):
    agents = agents_of(runs)
    fig, axes = plt.subplots(len(agents), len(metrics), figsize=(3.4 * len(metrics), 3.0 * len(agents)),
                             squeeze=False)
    for i, agent in enumerate(agents):
        rs = [r for r in runs if r.meta["agent"] == agent]
        bs = sorted({r.meta["beta_state"] for r in rs})
        bp = sorted({r.meta["beta_param"] for r in rs})
        g = group(rs, "beta_state", "beta_param")
        for ax, (metric, title) in zip(axes[i], metrics):
            z = np.full((len(bs), len(bp)), np.nan)
            for a, s in enumerate(bs):
                for b, p in enumerate(bp):
                    if (s, p) in g:
                        z[a, b] = mean_sd([r.late(metric) for r in g[(s, p)]])[0]
            ax.imshow(z, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for a in range(len(bs)):
                for b in range(len(bp)):
                    if not np.isnan(z[a, b]):
                        ax.text(b, a, f"{z[a, b]:.2f}", ha="center", va="center", fontsize=8,
                                color="white" if z[a, b] > 0.6 else TEXT)
            ax.set_xticks(range(len(bp)), bp)
            ax.set_yticks(range(len(bs)), bs)
            ax.set_xlabel("beta_param")
            ax.set_ylabel("beta_state")
            ax.set_title(f"{title} ({agent})")
            ax.grid(False)
    fig.tight_layout()
    return fig


def bandit_figs(runs):
    figs = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for (cond, agent, data), rs in sorted(group(runs, "cond", "agent", "data").items(), key=lambda kv: str(kv[0])):
        color, ls, lab = cond_color(cond), AGENT_STYLE[agent], series_label(cond, agent, data)
        cum = [np.cumsum(np.nan_to_num(r.series("regret"))) for r in rs]
        n = min(len(c) for c in cum)
        length = np.nanmean(rs[0].series("length"))
        x = np.arange(1, n + 1) * length
        axes[0].plot(x, np.mean([c[:n] for c in cum], 0), color=color, ls=ls, label=lab)
        for ax, key in ((axes[1], "noisy"), (axes[2], "best")):
            vals = np.stack([r.series(key)[:n] for r in rs])
            ax.plot(x, np.nanmean(vals, 0), color=color, ls=ls, marker="o", markersize=3)
    axes[0].set_title("cumulative regret")
    axes[1].set_title("fraction: high-noise arm")
    axes[2].set_title("fraction: best arm")
    for ax in axes:
        ax.set_xlabel("pulls")
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=8)
    figs["bandit"] = fig
    figs["terms"] = terms_figure(runs, "param_ig")
    return figs


def _reach_stats(r) -> tuple[float, float]:
    """(goal に着いたエピソードの割合, 着いたエピソードでの「最短より何歩多いか」の平均)。

    t_reach は着かなかったエピソードで −1 なので、エピソードごとに分けてから平均する
    （run の平均を取ってから引くと、着かなかった回が混ざってマイナスになる）。
    """
    t = r.final_values("t_reach")
    opt = r.final_values("optimal_len")
    ok = ~np.isnan(t) & ~np.isnan(opt)
    t, opt = t[ok], opt[ok]
    if not len(t):
        return np.nan, np.nan
    reached = t >= 0
    excess = float(np.mean(t[reached] - opt[reached])) if reached.any() else np.nan
    return float(reached.mean()), excess


def nav2d_fig(runs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for (cond, agent, data), rs in sorted(group(runs, "cond", "agent", "data").items(), key=lambda kv: str(kv[0])):
        by = group(rs, "pref_std")
        xs = sorted(x for (x,) in by)
        for ax, key in ((axes[0], "dist"), (axes[1], "reach"), (axes[2], "excess")):
            vals = []
            for x in xs:
                if key == "reach":
                    vals.append(mean_sd([_reach_stats(r)[0] for r in by[(x,)]]))
                elif key == "excess":
                    vals.append(mean_sd([_reach_stats(r)[1] for r in by[(x,)]]))
                else:
                    vals.append(mean_sd([r.final("dist") for r in by[(x,)]]))
            ax.errorbar(xs, [m for m, _ in vals], yerr=[s for _, s in vals], color=cond_color(cond),
                        ls=AGENT_STYLE[agent], marker="o", capsize=2, label=series_label(cond, agent, data))
    axes[0].set_title("mean distance to goal (Manhattan)")
    axes[1].set_title("fraction of episodes reaching goal")
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_title("steps beyond shortest path (reached episodes)")
    for ax in axes:
        ax.set_xlabel("pref_std (width of preference C)")
    axes[0].legend(fontsize=8)
    return fig


def terms_figure(runs, *terms):
    """shadow の run で、モデルの見積もり（efe/*_first）と oracle の値（oracle/*_first）を並べる。"""
    terms = terms or ("prag", "state_ig", "param_ig")
    model = [r for r in runs if r.meta["agent"] == "model" and f"epstats/oracle/{terms[0]}_first" in r.train[0]]
    if not model:
        return None
    by = group(model, "cond", "data")
    keys = list(by)[:6]
    fig, axes = plt.subplots(len(keys), len(terms), figsize=(3.6 * len(terms), 2.6 * len(keys)), squeeze=False)
    for i, k in enumerate(keys):
        for j, t in enumerate(terms):
            ax = axes[i][j]
            for src, color in (("efe", SERIES[0]), ("oracle", SERIES[1])):
                m, s = stack_curves(by[k], f"epstats/{src}/{t}_first", 5)
                x = np.arange(len(m)) + 5
                ax.plot(x, m, color=color, label="model (efe/*)" if src == "efe" else "oracle, same action (oracle/*)")
                ax.fill_between(x, m - s, m + s, color=color, alpha=0.12, linewidth=0)
            ax.set_title(f"{label(k[0])}, data={k[1]}: {t}", fontsize=9)
    axes[0][-1].legend(fontsize=8)
    axes[-1][0].set_xlabel("episode")
    fig.tight_layout()
    return fig


def mountain_car_fig(runs):
    return line_vs_param(runs, "horizon", [("success", "success rate"), ("max_pos", "max position")],
                         "horizon")


# --- sweep ごとの組み立て ---


def make_figures(sweep: str, runs: list[RunData]) -> dict[str, Any]:
    figs: dict[str, Any] = {}
    if sweep == "sigma_cue":
        figs["cue_vs_sigma"] = line_vs_param(
            runs, "sigma_cue", [("cue", "cue visit rate"), ("success", "success rate")], "sigma_cue", logx=True)
    elif sweep == "gamma":
        figs["cue_vs_gamma"] = line_vs_param(
            runs, "gamma", [("cue", "cue visit rate"), ("success", "success rate")], "gamma (policy precision)", logx=True)
    elif sweep == "tv":
        figs["tv"] = bars(runs, [("cue", "cue visit rate"), ("tv", "noisy-TV visit rate"), ("success", "success rate")])
    elif sweep in ("bandit", "ig_value", "ig_many"):
        figs.update(bandit_figs(runs))
        if sweep in ("ig_value", "ig_many"):
            figs["terms_prag"] = terms_figure(runs, "prag")
    elif sweep == "nav2d":
        figs["nav2d"] = nav2d_fig(runs)
    elif sweep == "conditions":
        for data in sorted({r.meta.get("data") for r in runs if r.meta["agent"] == "model"} or {"-"}):
            sel = [r for r in runs if r.meta["agent"] == "oracle" or r.meta.get("data") == data]
            suffix = "" if data == "-" else f"_{data}"
            figs[f"curves{suffix}"] = learning_curves(sel, ["cue", "decoy", "success"])
        figs["late"] = bars(runs, [("cue", "cue visit rate"), ("decoy", "decoy visit rate"), ("success", "success rate")])
    elif sweep == "beta":
        figs["beta"] = heatmaps(runs, [("cue", "cue visit, late"), ("decoy", "decoy visit, late"), ("success", "success, late")])
    elif sweep == "mountain_car":
        figs["mountain_car"] = mountain_car_fig(runs)
    elif sweep == "rpf":
        # 計器ごとの比較。param_weight と swap の組ごとに 1 枚。oracle はどの図にも重ねる。
        pws = sorted({r.meta["pw"] for r in runs if r.meta["agent"] == "model"})
        for swap in (False, True):
            for pw in pws:
                sel = [r for r in runs if bool(r.meta.get("swap")) == swap
                       and (r.meta["agent"] == "oracle" or r.meta.get("pw") == pw)]
                if sel:
                    fig = bandit_figs(sel)["bandit"]
                    fig.suptitle(f"{'swap' if swap else 'stationary'}, param_weight={pw}", y=1.02)
                    figs[f"bandit{'_swap' if swap else ''}_pw{pw}"] = fig
        figs["terms"] = terms_figure([r for r in runs if not r.meta.get("swap") and r.meta.get("pw") == 1],
                                     "param_ig")
    elif sweep == "rpf_tmaze":
        for t in sorted({r.meta["terms"] for r in runs}):
            sel = [r for r in runs if r.meta["terms"] == t]
            fig = bars(sel, [("cue", "cue visit rate"), ("decoy", "decoy visit rate"), ("success", "success rate")],
                       conds=RPF_CONDS)
            fig.suptitle(f"T-maze (learn), terms={t}", y=1.02)
            figs[f"late_{t}"] = fig
            figs[f"curves_{t}"] = learning_curves(sel, ["cue", "decoy", "success"])
    if sweep not in ("bandit", "rpf", "ig_value", "ig_many"):
        figs["terms"] = terms_figure(runs)
    return {k: v for k, v in figs.items() if v is not None}


SUMMARY_KEYS = ("score", "cue", "tv", "decoy", "success", "regret", "noisy", "best", "dist", "max_pos")


def write_summary(runs: list[RunData], path: Path) -> None:
    tag_keys = sorted({k for r in runs for k in r.meta} - {"name"})
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", *tag_keys, *SUMMARY_KEYS, "reach", "excess", "episodes"])
        for r in runs:
            # reach: goal に着いたエピソードの割合、excess: 着いたときに最短より多かった歩数（Nav2D だけ）
            reach, excess = _reach_stats(r)
            w.writerow([r.name, *[r.meta.get(k, "") for k in tag_keys],
                        *[f"{r.final(k):.4g}" for k in SUMMARY_KEYS], f"{reach:.4g}", f"{excess:.4g}", len(r.train)])


def write_scope(images: dict[str, Path], logdir: Path) -> None:
    """図を scope に画像として書く（scope_viewer で見られるように）。"""
    import scope

    logdir.mkdir(parents=True, exist_ok=True)
    writer = scope.Writer(logdir)
    for name, png in images.items():
        img = plt.imread(png)
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        writer.add(0, {f"plots/{name}": img[..., :3]})
    writer.flush()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", required=True)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--no_scope", action="store_true")
    args = p.parse_args(argv)

    root = Path(args.root) / args.sweep
    runs = load(root)
    if not runs:
        raise SystemExit(f"{root} に結果がありません。先に efe_sweep.py を回してください。")
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    write_summary(runs, out / "summary.csv")
    images = {}
    for name, fig in make_figures(args.sweep, runs).items():
        path = out / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        images[name] = path
        print(f"  {path}")
    print(f"  {out / 'summary.csv'}")
    if not args.no_scope and images:
        write_scope(images, root / "summary" / "scope")
        print(f"  scope: {root / 'summary'}（scope_viewer で run「summary」を開く）")


if __name__ == "__main__":
    main()
