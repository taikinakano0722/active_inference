"""パラメータの情報利得を入れた候補型（全列挙）の実験。離散行動・連続（ベクトル）観測。

環境: InfoGrid の報酬版（3x5、行動は上下左右の 4 つ、20 歩）。手がかりのマス (2, 0) を見れば
報酬のある側（L/R）が分かる。ホライズン 4 で 4^4 = 256 列を全列挙する（candidate_count=256）。

条件（configs.yaml の max_discrete / full_aif をもとに、重みだけを変える）:
  random        一様な行動（比較用。世界モデルは学習するが行動には使わない）
  prag          実用項だけ（情報利得の重み 0）
  entropy       実用項 + 事前エントロピー（今までの既定）
  bald_cat      実用項 + パラメータの情報利得（変数ごとの BALD）
  full_aif      実用項 + 状態の情報利得（kl_mc）+ パラメータの情報利得（bald_cat）

記録するもの（周ごと）: 1 エピソードで訪れたマスの数の平均、それまでに訪れたマスの数（累計）、
平均リターン、手がかりマスに行ったエピソードの割合。学習の最後に、開始状態から 256 列を評価した
パラメータの情報利得の平均（学習が進むと下がるはず）。

    docker exec nakano_infant_project bash -lc 'cd /workspace/models && \
      python -m active_inference.experiments.param_ig_grid --condition bald_cat --seed 0'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

from active_inference.agent import Agent
from active_inference.config import make_config
from active_inference.efe import evaluate_sequences_terms
from active_inference.envs.info_grid import CUE, InfoGridEnv
from active_inference.planners.candidate import sample_action_sequences
from active_inference.train import train

CONDITIONS = ("random", "prag", "entropy", "bald_cat", "full_aif")
ROUNDS = 12
EPISODES_PER_ROUND = 4


def make_condition_config(condition: str, seed: int):
    common = dict(
        seed=seed,
        horizon=4,
        candidate_count=256,
        n_rounds=ROUNDS,
        random_initial=True,
        random_episodes=EPISODES_PER_ROUND,
        collect_episodes=EPISODES_PER_ROUND,
        seq_len=16,
        batch_size=16,
        train_ratio=128.0,
        pragmatic_weight=1.0,
    )
    if condition == "random":
        # 一様な行動で同じ本数（4 × 12 = 48）を 1 周目に集める。学習の量（train_ratio）は同じ。
        common.update(n_rounds=1, random_episodes=ROUNDS * EPISODES_PER_ROUND)
        return make_config("max_discrete", "info_grid", **common)
    if condition == "prag":
        return make_config("max_discrete", "info_grid", **common, **{"efe.param_weight": 0.0})
    if condition == "entropy":
        return make_config(
            "max_discrete", "info_grid", **common, efe_mode="entropy", epistemic_weight=1.0,
            **{"efe.param_ig": "none"},
        )
    if condition == "bald_cat":
        return make_config("max_discrete", "info_grid", **common, **{"efe.param_weight": 1.0})
    if condition == "full_aif":
        return make_config("full_aif", "info_grid", **common, epistemic_weight=1.0, **{"efe.param_weight": 1.0})
    raise ValueError(condition)


class EpisodeRecorder:
    """Driver のコールバック。訪れた位置とリターンをエピソードごとに記録する（位置は env.info）。"""

    def __init__(self, env: InfoGridEnv):
        self._env = env
        self.episodes: list[dict[str, Any]] = []

    def __call__(self, tran: dict[str, Any]) -> None:
        pos = self._env.info["position"]
        if tran["is_first"]:
            self.episodes.append({"cells": {pos}, "ret": 0.0})
            return
        ep = self.episodes[-1]
        ep["cells"].add(pos)
        ep["ret"] += float(tran["reward"])


def summarize(episodes: list[dict[str, Any]], per_round: list[int]) -> list[dict[str, float]]:
    out = []
    start = 0
    seen: set = set()
    for i, n in enumerate(per_round):
        eps = episodes[start : start + n]
        start += n
        for e in eps:
            seen |= e["cells"]
        out.append(
            {
                "round": i + 1,
                "cells_per_episode": float(np.mean([len(e["cells"]) for e in eps])),
                "cells_cumulative": len(seen),
                "return": float(np.mean([e["ret"] for e in eps])),
                "cue_visit_rate": float(np.mean([CUE in e["cells"] for e in eps])),
            }
        )
    return out


def run(condition: str, seed: int) -> dict[str, Any]:
    config = make_condition_config(condition, seed)
    env = InfoGridEnv(mode="reward", seed=seed)
    recorder = EpisodeRecorder(env)
    logs: list[dict[str, float]] = []
    t0 = time.time()
    agent = train(
        env, config, logger=lambda step, m: logs.append({"update": step, **m}), callbacks=[recorder]
    )
    elapsed = time.time() - t0

    per_round = [EPISODES_PER_ROUND] * ROUNDS
    rounds = summarize(recorder.episodes, per_round)

    # 学習後、開始状態から全 256 列を評価したときの各項の平均（パラメータの情報利得は計器だけで決まる）
    probe = config.update({"efe.param_ig": "bald_cat", "efe.param_weight": 1.0})
    seqs = sample_action_sequences(env.act_space, config.horizon, config.candidate_count, jax.random.PRNGKey(0))
    final_ig = None
    if agent.ensemble is not None:
        terms = evaluate_sequences_terms(agent, agent.rssm.initial(), seqs, probe, jax.random.PRNGKey(1))
        final_ig = {
            "param_ig_mean": float(terms.param_ig.mean()),
            "param_ig_first_step": float(terms.param_ig[:, 0].mean()),
            "param_ig_last_step": float(terms.param_ig[:, -1].mean()),
        }
    ens_losses = [m["loss/ensemble"] for m in logs if "loss/ensemble" in m]
    return {
        "condition": condition,
        "seed": seed,
        "elapsed_sec": elapsed,
        "rounds": rounds,
        "ensemble_loss_first": ens_losses[0] if ens_losses else None,
        "ensemble_loss_last": ens_losses[-1] if ens_losses else None,
        "final_ig": final_ig,
        "config": json.loads(json.dumps(dict(config))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = run(args.condition, args.seed)
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "results" / "param_ig_grid" / f"{args.condition}_s{args.seed}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    last = result["rounds"][-1]
    print(
        f"{args.condition} seed={args.seed}: 累計マス={last['cells_cumulative']} "
        f"1エピソードのマス={last['cells_per_episode']:.2f} リターン={last['return']:.3f} "
        f"手がかり={last['cue_visit_rate']:.2f} 時間={result['elapsed_sec']:.0f}s → {out}"
    )


if __name__ == "__main__":
    main()
