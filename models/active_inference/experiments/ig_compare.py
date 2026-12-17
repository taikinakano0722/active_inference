"""報酬を当てる計器の比較（efe_sweep の ig_tune_inst / ig_tune_weight / ig_final）の集計と、設定の選択。

    python -m active_inference.experiments.ig_compare --sweep ig_tune_inst --select inst
    python -m active_inference.experiments.ig_compare --sweep ig_tune_weight --select final
    python -m active_inference.experiments.ig_compare --sweep ig_final
    python -m active_inference.experiments.ig_compare --sweep ig_explore --group variant --base prag_lap

読むもの  <root>/<sweep>/runs.jsonl、各 run の metrics.jsonl（1 エピソード 1 行）、steps.csv（毎歩の行動と較正。
          無ければ旧形式の ig_pairs.csv）、arm_values.csv（各周の終わりの腕ごとの予測）、config.yaml
書くもの  results/ig_compare/<sweep>/summary.csv（条件ごと）、runs.csv（run ごと）、*.png
          --select のとき results/ig_compare/selected_<inst|final>.json（efe_sweep の次の段が読む）

行動の指標（run ごと → 条件ごとに seed で平均 ± 標準誤差）
  regret        学習の累積 regret（評価のエピソードは除く）
  best_last     最後の 500 回で最良の腕を引いた割合
  arms_200      モデルが行動した最初の 200 回で引いた腕の種類の数（探索の広さ）
  d_prag        同じ seed（と同じ版 variant）の基準（--base、既定 prag_m16）との regret の差
探索の指標（steps.csv。1 周目の pretrain の歩を除いた、エージェントが選んだ歩）
  regret_post   1 周目の後の累積 regret
  unseen_tried  run.pretrain=arms のとき、1 周目に引かなかった腕のうち試した本数
  first_best    最良の腕を初めて引くまでの歩数（引かなければ歩数の合計。打ち切り）
  pred_gap      1 周目の終わりに、モデルが予測した報酬（arm_values の prag）の、未試行の腕の最大 − 試した腕の最大。
                正なら、パラメータの項が無くても未試行の腕へ行く理由がある（偶然の楽観）
較正の指標（ig_pairs.csv。モデルが行動した歩の、選んだ腕の計器の値と正解の値）
  ratio         計器 / 正解 の中央値（1 なら大きさが合っている）
  spearman      計器と正解の順位相関
  slope         log 計器 を log 正解 に回帰した傾き（1 なら回数での縮み方が正解と同じ形）

選び方（--select）: 族（cond）ごとに regret の平均が最小の設定。最小との差が標準誤差以内の設定が
複数あるときは、|log ratio| が最小（大きさが最も合っている）ものを選ぶ。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from active_inference.experiments.efe_plot import SERIES, RunData, plt
from active_inference.experiments.efe_sweep import DEFAULT_ROOT, SELECTED_DIR

BEST_LAST = 500
ARMS_FIRST = 200


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _f(x: str) -> float:
    return float(x) if x not in ("", None) else float("nan")


def load_steps(logdir: Path) -> dict[str, np.ndarray] | None:
    """学習中の毎歩の記録 {actor, arm, regret, model, oracle}。steps.csv（評価の歩は除く）か、旧形式の ig_pairs.csv。"""
    path = logdir / "steps.csv"
    if path.exists() and path.stat().st_size > 0:
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("mode", "train") == "train"]
        if not rows:
            return None
        return {
            "actor": np.array([r["actor"] for r in rows]),
            "arm": np.array([int(r["arm"]) for r in rows]),
            "regret": np.array([_f(r["regret"]) for r in rows]),
            "model": np.array([_f(r["model_param_ig"]) for r in rows]),
            "oracle": np.array([_f(r["oracle_param_ig"]) for r in rows]),
        }
    path = logdir / "ig_pairs.csv"
    if not path.exists() or path.stat().st_size == 0:  # 途中で止めた run は空のことがある
        return None
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if not data.size:
        return None
    return {"actor": np.array(["model"] * len(data)), "arm": data["arm"].astype(int),
            "regret": np.full(len(data), np.nan), "model": data["model"], "oracle": data["oracle"]}


load_pairs = load_steps  # 図の関数が使う名前


def _run_config(logdir: Path) -> dict[str, Any]:
    path = logdir / "config.yaml"
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text()) or {}


def exploration_metrics(steps: dict[str, np.ndarray], cfg: dict[str, Any], logdir: Path) -> dict[str, float]:
    run = cfg.get("run", {}) or {}
    means = np.asarray(((cfg.get("env", {}) or {}).get("bandit", {}) or {}).get("means", []), float)
    out: dict[str, float] = {}
    post = steps["actor"] != "pre"
    arms = steps["arm"][post]
    if np.isfinite(steps["regret"]).any():  # 旧形式の ig_pairs.csv には regret が無い
        out["regret_post"] = float(np.nansum(steps["regret"][post]))
    if means.size:
        best = int(np.argmax(means))
        hit = np.flatnonzero(arms == best)
        out["first_best"] = float(hit[0]) if hit.size else float(len(arms))
    seen: list[int] = []
    if str(run.get("pretrain", "none")) == "arms":
        from active_inference.analytic.scripted import parse_arms

        seen = parse_arms(run.get("pretrain_arms", ""))
        unseen = sorted(set(range(len(means))) - set(seen)) if means.size else []
        out["unseen_tried"] = float(len(set(arms.tolist()) & set(unseen)))
    av = logdir / "arm_values.csv"
    if seen and av.exists():
        with av.open() as f:
            r0 = [r for r in csv.DictReader(f) if r["round"] == "0"]
        if r0:
            pred = {int(r["arm"]): float(r["prag"]) for r in r0}
            uns = [pred[a] for a in pred if a not in seen]
            sn = [pred[a] for a in pred if a in seen]
            if uns and sn:
                out["pred_gap"] = float(max(uns) - max(sn))
    return out


def run_metrics(meta: dict[str, Any], logdir: Path) -> dict[str, Any] | None:
    rd = RunData(meta, logdir)
    if not rd.ok:
        return None
    regret = rd.series("regret")
    best = rd.series("best")
    length = rd.series("length")
    row: dict[str, Any] = {
        "name": meta["name"], "agent": meta["agent"], "cond": meta.get("cond"), "variant": meta.get("variant", ""),
        "setting": meta.get("setting", meta.get("cond")), "seed": meta.get("seed"),
        "regret": float(np.nansum(regret)),
        "steps": float(np.nansum(length)),
    }
    # 最後の 500 回: 後ろのエピソードから長さを足して 500 回分
    acc, num, den = 0.0, 0.0, 0.0
    for b, n in zip(best[::-1], length[::-1]):
        if acc >= BEST_LAST:
            break
        num += b * n
        den += n
        acc += n
    row["best_last"] = num / den if den else float("nan")
    steps = load_steps(logdir)
    if steps is not None:
        acted = steps["actor"] != "pre"
        row["arms_200"] = float(len(np.unique(steps["arm"][acted][:ARMS_FIRST])))
        row.update(exploration_metrics(steps, _run_config(logdir), logdir))
        model_rows = steps["actor"] == "model"
        m, o = steps["model"][model_rows], steps["oracle"][model_rows]
        ok = (m > 0) & (o > 0) & np.isfinite(m) & np.isfinite(o)
        if ok.sum() >= 3:
            row["ratio"] = float(np.median(m[ok] / o[ok]))
            row["spearman"] = _spearman(m[ok], o[ok])
            lo = np.log(o[ok])
            row["slope"] = float(np.polyfit(lo, np.log(m[ok]), 1)[0]) if lo.std() > 0 else float("nan")
    return row


def load_sweep(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    metas: dict[str, dict[str, Any]] = {}
    for line in (root / "runs.jsonl").read_text().splitlines():
        meta = json.loads(line)
        metas[meta["name"]] = meta  # やり直した run は後の行で上書き
    rows = []
    for name, meta in metas.items():
        r = run_metrics(meta, root / name)
        if r is not None:
            rows.append(r)
    return rows, metas


def _mean_se(vals: list[float]) -> tuple[float, float, int]:
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return float(v.mean()), se, len(v)


METRICS = ("regret", "regret_post", "best_last", "arms_200", "unseen_tried", "first_best", "pred_gap",
           "ratio", "spearman", "slope")


def summarize(rows: list[dict[str, Any]], base_setting: str = "prag_m16", key_reg: str = "regret") -> list[dict[str, Any]]:
    """条件ごとの平均 ± 標準誤差と、同じ版・同じ seed の基準（base_setting）との key_reg の差（d_prag）。"""
    base = {(r.get("variant", ""), r["seed"]): r[key_reg] for r in rows
            if r["setting"] == base_setting and r["agent"] == "model" and key_reg in r}
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r.get("variant", ""), r["agent"], r["cond"], r["setting"])].append(r)
    out = []
    for (variant, agent, cond, setting), rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        s: dict[str, Any] = {"variant": variant, "agent": agent, "cond": cond, "setting": setting}
        for key in METRICS:
            m, se, n = _mean_se([r.get(key, float("nan")) for r in rs])
            s[key], s[f"{key}_se"] = m, se
            if key == "regret":
                s["n"] = n
        diffs = [r[key_reg] - base[(variant, r["seed"])] for r in rs
                 if (variant, r["seed"]) in base and key_reg in r and agent == "model"]
        if diffs and setting != base_setting:
            m, se, n = _mean_se(diffs)
            s["d_prag"], s["d_prag_se"], s["wins"], s["n_pair"] = m, se, int(sum(d < 0 for d in diffs)), n
        out.append(s)
    return out


def select(summary: list[dict[str, Any]], metas: dict[str, dict[str, Any]], families: list[str]) -> dict[str, Any]:
    over = {}
    for meta in metas.values():
        if "overrides" in meta:
            over.setdefault(meta.get("setting"), meta["overrides"])
    chosen = {}
    for fam in families:
        cands = [s for s in summary if s["cond"] == fam and s["agent"] == "model" and np.isfinite(s["regret"])]
        if not cands:
            continue
        best = min(cands, key=lambda s: s["regret"])
        tol = best["regret_se"] if np.isfinite(best["regret_se"]) else 0.0
        near = [s for s in cands if s["regret"] - best["regret"] <= tol]

        def mis(s):
            r = s.get("ratio", float("nan"))
            return abs(np.log(r)) if np.isfinite(r) and r > 0 else np.inf

        pick = min(near, key=lambda s: (mis(s), s["regret"]))
        chosen[fam] = {"name": pick["setting"], "overrides": over[pick["setting"]],
                       "regret": pick["regret"], "regret_se": pick["regret_se"], "ratio": pick.get("ratio")}
    return chosen


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("agent", "cond", "setting", "name", "seed"), k))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_regret(roots: dict[str, Path], metas: dict[str, dict[str, Any]], summary: list[dict[str, Any]], out: Path) -> None:
    """条件ごとの累積 regret（seed 平均と標準誤差の帯）。"""
    curves: dict[str, list[np.ndarray]] = defaultdict(list)
    for name, meta in metas.items():
        rd = RunData(meta, roots[name] / name)
        if rd.ok and meta.get("cond") != "oracle_prag":  # 1 桁大きく、他の線が読めなくなる（表には載せる）
            key = f"{meta['agent']}:{meta.get('cond')}"
            curves[key].append(np.cumsum(np.nan_to_num(rd.series("regret"))))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    order = sorted(curves, key=lambda k: -np.mean([c[-1] for c in curves[k]]))
    for i, key in enumerate(order):
        cs = curves[key]
        n = min(len(c) for c in cs)
        arr = np.stack([c[:n] for c in cs])
        m = arr.mean(0)
        se = arr.std(0, ddof=1) / np.sqrt(len(cs)) if len(cs) > 1 else np.zeros_like(m)
        x = np.arange(1, n + 1)
        color = SERIES[i % len(SERIES)]
        style = "-" if key.startswith("oracle") else "--"
        ax.plot(x, m, style, color=color, label=f"{key.split(':', 1)[1]} ({key.split(':')[0]})")
        ax.fill_between(x, m - se, m + se, color=color, alpha=0.15, linewidth=0)
        ax.annotate(f"{m[-1]:.0f}", (x[-1], m[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=color)
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative regret")
    ax.set_title("cumulative regret (mean ± se over seeds; oracle prag-only omitted)")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(out / "regret.png")
    plt.close(fig)


def plot_paired(rows: list[dict[str, Any]], out: Path, base_setting: str = "prag_m16", key: str = "regret") -> None:
    """基準との同じ seed どうしの累積 regret の差。点は seed、青丸と線は平均 ± 2 標準誤差。0 より左が良い。"""
    base = {r["seed"]: r[key] for r in rows if r["setting"] == base_setting and r["agent"] == "model" and key in r}
    diffs: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["agent"] == "model" and r["setting"] != base_setting and r["seed"] in base and key in r:
            diffs[str(r["cond"])].append(r[key] - base[r["seed"]])
    if not diffs:
        return
    order = sorted(diffs, key=lambda c: np.mean(diffs[c]))
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(order) + 1.4))
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        d = np.asarray(diffs[c])
        ax.scatter(d, i + rng.uniform(-0.12, 0.12, len(d)), s=10, color="#9aa4b2", linewidths=0, zorder=2)
        m = d.mean()
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        ax.errorbar(m, i, xerr=2 * se, fmt="o", color=SERIES[0], markersize=7, elinewidth=2, capsize=0, zorder=3)
        ax.annotate(f"{m:+.0f} ± {2 * se:.0f}  ({int((d < 0).sum())}/{len(d)} wins)", (m, i), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(0, color="#666666", linewidth=1, zorder=1)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(f"{key} − {base_setting} (same seed); left is better")
    ax.set_title(f"paired difference vs {base_setting} (mean ± 2 se, dots = seeds)")
    fig.savefig(out / "paired.png")
    plt.close(fig)


def plot_calibration(roots: dict[str, Path], metas: dict[str, dict[str, Any]], out: Path, max_runs: int = 3) -> None:
    """条件ごとに、選んだ腕の計器の値と正解の値の散布（seed を最大 3 本重ねる）。対角線が正しい大きさ。"""
    by: dict[str, list[np.ndarray]] = defaultdict(list)
    for name, meta in sorted(metas.items()):
        if meta["agent"] != "model":
            continue
        pairs = load_pairs(roots[name] / name)
        if pairs is not None and len(by[meta.get("cond")]) < max_runs:
            by[meta.get("cond")].append(pairs)
    conds = [c for c in by if any((p["model"] > 0).any() for p in by[c])]  # パラメータの項がある条件だけ（無い条件は 0）
    if not conds:
        return
    cols = min(3, len(conds))
    rows = int(np.ceil(len(conds) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax, cond in zip(axes.flat, conds):
        for i, p in enumerate(by[cond]):
            ok = (p["model"] > 0) & (p["oracle"] > 0)
            ax.scatter(p["oracle"][ok], p["model"][ok], s=4, alpha=0.3, color=SERIES[i % len(SERIES)], linewidths=0)
        lim = [1e-3, 1.0]
        ax.plot(lim, lim, color="#666666", linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(str(cond))
        ax.set_xlabel("true param IG")
        ax.set_ylabel("instrument")
    for ax in list(axes.flat)[len(conds):]:
        ax.axis("off")
    fig.savefig(out / "calibration.png")
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", required=True)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--select", choices=("inst", "final"), default=None,
                   help="inst: ig_tune_inst から計器の設定を選ぶ。final: ig_tune_weight から重みと実用項を選ぶ")
    p.add_argument("--out", default="")
    p.add_argument("--extra", nargs="*", default=[], help="同じ seed の別のスイープ（ig_ablate など）の run も並べる")
    p.add_argument("--base", default="prag_m16", help="同じ seed で差を取る基準の条件（setting）")
    p.add_argument("--metric", default="regret", choices=("regret", "regret_post"),
                   help="基準との差に使う regret。regret_post は 1 周目（pretrain）の歩を除く")
    p.add_argument("--group", default="", help="この列（例: variant）の値ごとに表と図を分ける")
    args = p.parse_args(argv)
    root = Path(args.root) / args.sweep
    out = Path(args.out) if args.out else SELECTED_DIR / args.sweep
    out.mkdir(parents=True, exist_ok=True)
    rows, metas = load_sweep(root)
    roots = {name: root for name in metas}
    for ex in args.extra:
        r2, m2 = load_sweep(Path(args.root) / ex)
        rows += r2
        metas.update(m2)
        roots.update({name: Path(args.root) / ex for name in m2})
    summary = summarize(rows, args.base, args.metric)
    _write_csv(out / "runs.csv", rows)
    _write_csv(out / "summary.csv", summary)
    cols = ("variant", "agent", "setting", "n", args.metric, f"{args.metric}_se", "d_prag", "d_prag_se", "wins",
            "best_last", "unseen_tried", "first_best", "pred_gap", "ratio", "spearman", "slope")
    print("  ".join(f"{c:>12.12s}" for c in cols))
    for s in summary:
        print("  ".join(
            f"{str(s.get(c, '')):>12.12s}" if not isinstance(s.get(c), float) else f"{s[c]:>12.3g}" for c in cols))
    if args.select:
        from active_inference.experiments.efe_sweep import IG_FAMILIES

        chosen = select(summary, metas, list(IG_FAMILIES))
        path = SELECTED_DIR / f"selected_{args.select}.json"
        path.write_text(json.dumps(chosen, ensure_ascii=False, indent=1))
        print(f"\n選んだ設定 → {path}")
        for fam, c in chosen.items():
            print(f"  {fam}: {c['name']}  regret {c['regret']:.1f} ± {c['regret_se']:.1f}  ratio {c['ratio']}")
    groups = sorted({str(r.get(args.group, "")) for r in rows}) if args.group else [""]
    for g in groups:
        sub_out = out / g if g else out
        sub_out.mkdir(parents=True, exist_ok=True)
        sub_rows = [r for r in rows if not g or str(r.get(args.group, "")) == g]
        sub_metas = {n: m for n, m in metas.items() if not g or str(m.get(args.group, "")) == g}
        plot_regret(roots, sub_metas, summary, sub_out)
        plot_paired(sub_rows, sub_out, args.base, args.metric)
        plot_calibration(roots, sub_metas, sub_out)
    print(f"\n結果: {out}")


if __name__ == "__main__":
    main()
