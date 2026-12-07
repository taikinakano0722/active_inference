"""EFE検証実験の実行の入口（run.agent / run.pretrain / run.freeze_wm、efe_sweep、efe_plot）。"""

from __future__ import annotations

import json

import equinox as eqx
import jax
import numpy as np

from active_inference.config import make_config, parse_args
from active_inference.experiments import efe_plot, efe_sweep
from active_inference.train import main, make_env, train


def test_every_sweep_run_has_a_valid_config():
    """スイープが作る引数が、すべて設定として通る（キーの綴りと組み合わせの検査）。"""
    for sweep in efe_sweep.SWEEPS:
        runs = efe_sweep.build(sweep, "both", [0], ["self", "scripted", "scripted_frozen"])
        assert runs, sweep
        assert len({r.name for r in runs}) == len(runs), sweep
        for r in runs:
            parse_args(r.argv(efe_sweep.Path("/tmp/x")))


def _tiny(**overrides):
    base = dict(n_rounds=2, random_episodes=8, collect_episodes=2, train_ratio=32.0)
    base.update(overrides)
    return make_config("tmaze", "tiny", "terms_prag", **base)


def _leaves(agent):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(agent, eqx.is_inexact_array))]


def test_freeze_wm_skips_updates_after_first_round():
    frozen = train(make_env(_tiny(run={"freeze_wm": True})), _tiny(run={"freeze_wm": True}))
    one_round = train(make_env(_tiny(n_rounds=1)), _tiny(n_rounds=1))
    for a, b in zip(_leaves(frozen), _leaves(one_round)):
        np.testing.assert_array_equal(a, b)


def test_scripted_pretrain_uses_scripted_policy():
    """T 迷路のスクリプトは最初に必ず情報のある位置を見る（ランダムなら半分は腕へ入る）。"""
    config = _tiny(n_rounds=1, random_episodes=12, run={"pretrain": "scripted"}, train_ratio=0.0)
    first_actions = []

    def watch(tran):
        if tran["is_first"]:
            first_actions.append(int(np.argmax(tran["action"])))

    from active_inference.envs.tmaze import LEFT, RIGHT

    train(make_env(config), config, callbacks=[watch])
    assert len(first_actions) == 12
    assert not any(a in (LEFT, RIGHT) for a in first_actions)


def test_cli_oracle_and_plot(tmp_path):
    root = tmp_path / "bench"
    logdir = root / "tv" / "oracle_state_s0"
    main([
        "--configs", "tmaze", "tmaze_tv", "terms_state", "--run.agent", "oracle",
        "--n_rounds", "2", "--random_episodes", "5", "--collect_episodes", "5",
        "--run.eval_episodes", "3", "--logdir", str(logdir),
    ])
    rows = [json.loads(l) for l in (logdir / "metrics.jsonl").read_text().splitlines()]
    assert sum("episode/score" in r for r in rows) == 10
    assert sum("eval_episode/score" in r for r in rows) == 3
    assert any("epstats/oracle/state_ig" in r for r in rows)
    (root / "tv" / "runs.jsonl").write_text(
        json.dumps({"name": "oracle_state_s0", "agent": "oracle", "cond": "state", "data": "-", "seed": 0}) + "\n"
    )
    efe_plot.main(["--sweep", "tv", "--root", str(root)])
    assert (root / "tv" / "plots" / "tv.png").exists()
    assert (root / "tv" / "plots" / "summary.csv").read_text().count("\n") == 2
    assert any((root / "tv" / "summary" / "scope").iterdir())
