"""Deep Sea とコンビネーションロックの実行（train.py の logdir）を並べて表にする。

    python -m active_inference.experiments.explore_summary /workspace/logs/explore/*

報酬は既定で常に 0 なので、scores.jsonl ではなく metrics.jsonl の log/* を見る。
  初到達     最後の段（Deep Sea は右下）に初めて着いたエピソードの番号（1 から数える）。"-" は一度も着かない
  到達率     最後の段に着いたエピソードの割合
  深さ       正しい道を続けられた歩数の平均（最後の 50 エピソード）
  cov@n      n エピソード目までに試した（状態, 行動）の割合
評価（eval_*）のエピソードは数えない。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(logdir: Path) -> dict[str, np.ndarray]:
    rows = [json.loads(line) for line in open(logdir / "metrics.jsonl")]
    rows = [r for r in rows if "episode/count" in r and "epstats/log/coverage/max" in r]
    if not rows:
        raise ValueError(f"{logdir}: log/coverage の記録がありません（deep_sea / combo_lock の実行だけが対象）。")
    if "epstats/log/good_depth/max" in rows[0]:
        depth = [r["epstats/log/good_depth/max"] for r in rows]
    else:  # Deep Sea: 対角線上にいた観測の数 − 1（開始位置の分）
        depth = [r["epstats/log/on_path/sum"] - 1 for r in rows]
    return {
        "goal": np.array([r["epstats/log/at_goal/max"] for r in rows]),
        "coverage": np.array([r["epstats/log/coverage/max"] for r in rows]),
        "depth": np.array(depth),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logdirs", nargs="+", type=Path)
    p.add_argument("--at", type=int, nargs="+", default=[20, 50, 100, 200], help="カバレッジを見るエピソード数")
    args = p.parse_args(argv)
    print("| 実行 | 本数 | 初到達 | 到達率 | 深さ | " + " | ".join(f"cov@{n}" for n in args.at) + " |")
    print("|---" * (5 + len(args.at)) + "|")
    for d in args.logdirs:
        if not (d / "metrics.jsonl").exists():
            continue
        r = load(d)
        hit = np.nonzero(r["goal"] > 0)[0]
        cov = [f"{r['coverage'][n - 1]:.2f}" if n <= len(r["goal"]) else "" for n in args.at]
        print(f"| {d.name} | {len(r['goal'])} | {hit[0] + 1 if len(hit) else '-'} | {r['goal'].mean():.2f} | "
              f"{r['depth'][-50:].mean():.2f} | " + " | ".join(cov) + " |")


if __name__ == "__main__":
    main()
