"""oracle（analytic/oracle）が 実装したい環境.md の予測表を再現するか。

深層モデルの結果を読む前に、「正しいベイズ EFE エージェントならこう動く」を確かめておく。
しきい値は、seed 0 で実際に測った値に余裕を持たせたもの。
"""

from __future__ import annotations

import numpy as np
import pytest

from active_inference.analytic.oracle import make_oracle, run_oracle, value_iteration
from active_inference.config import make_config
from active_inference.train import make_env


def _run(blocks, n, agent=None, **overrides):
    """oracle で n エピソード回し、エピソードごとの log/* の最大値と、各歩の tran を返す。"""
    config = make_config(*blocks, **overrides)
    env = make_env(config)
    oracle = agent or make_oracle(env, config)
    episodes, steps, cur = [], [], {}

    def record(tran):
        if tran["is_first"]:
            cur.clear()
        for k, v in tran.items():
            if k.startswith("log/"):
                cur[k] = max(cur.get(k, -np.inf), float(v))
        steps.append(dict(tran))
        if tran["is_last"]:
            episodes.append(dict(cur))

    run_oracle(env, config, n, callbacks=[record], oracle=oracle)
    return episodes, steps, env, oracle


def _rate(episodes, key, sl=slice(None)):
    return float(np.mean([e.get(key, 0.0) for e in episodes[sl]]))


# --- 1 章: 状態の情報利得（T 迷路、パラメータ既知） ---


def test_tmaze_state_ig_visits_cue_not_tv():
    eps, _, _, _ = _run(["tmaze", "tmaze_tv", "terms_state"], 60)
    assert _rate(eps, "log/at_cue") >= 0.95
    assert _rate(eps, "log/at_tv") <= 0.05
    assert _rate(eps, "log/success") >= 0.9


def test_tmaze_without_ambiguity_goes_to_noise_tv():
    eps, _, _, _ = _run(["tmaze", "tmaze_tv", "ig_bug"], 40)
    assert _rate(eps, "log/at_tv") >= 0.95
    assert _rate(eps, "log/at_cue") <= 0.1


def test_tmaze_cue_visits_fall_with_sigma_cue():
    rates = []
    for sigma_cue in (0.3, 2.0, 4.0):
        eps, _, _, _ = _run(["tmaze", "terms_state"], 80, env={"tmaze": {"sigma_cue": sigma_cue}})
        rates.append(_rate(eps, "log/at_cue"))
    assert rates[0] >= rates[1] - 0.05 >= rates[2] - 0.1
    assert rates[0] - rates[2] >= 0.3


def test_tmaze_pragmatic_only_does_not_seek_cue():
    eps, _, _, _ = _run(["tmaze", "terms_prag"], 80)
    # 情報の価値を数えないので、手がかりへ行く理由がない（G が同点のときに偶然行くだけ）
    assert _rate(eps, "log/at_cue") <= 0.6
    assert _rate(eps, "log/success") <= 0.8


def test_tmaze_recorded_state_ig_matches_true_information():
    _, steps, env, _ = _run(["tmaze", "terms_state"], 10)
    from active_inference.envs.tmaze import CENTER, CUE

    first_moves = [
        s for s in steps if s["is_first"] and int(np.argmax(s["action"])) == CUE and "oracle/state_ig_first" in s
    ]
    assert first_moves
    want = env.y_information(CUE)
    for s in first_moves:
        assert float(s["oracle/state_ig_first"]) == pytest.approx(want, rel=1e-4)
    assert env.y_information(CENTER) == pytest.approx(0.0, abs=1e-6)


# --- 4 章: 学習ありの T 迷路 ＋ おとり ---


def test_tmaze_learn_point_estimate_cue_looks_uninformative_before_learning():
    config = make_config("tmaze", "tmaze_learn", "terms_state")
    env = make_env(config)
    oracle = make_oracle(env, config)
    from active_inference.envs.tmaze import CUE

    oracle.reset_belief()
    terms, _, _ = oracle.step_terms(oracle.plan_belief(), CUE)
    assert terms["state_ig"] == pytest.approx(0.0, abs=1e-6)


def test_tmaze_learn_all_terms_decoy_early_cue_always():
    eps, _, _, _ = _run(["tmaze", "tmaze_learn", "terms_all"], 100)
    early, late = slice(0, 10), slice(-30, None)
    # おとりはパラメータの項で序盤だけ訪れる（σ_cue が小さく 1 回で学べるので、数エピソードで止まる）
    assert _rate(eps, "log/at_decoy", early) >= 0.2
    assert _rate(eps, "log/at_decoy", late) <= 0.05
    assert _rate(eps, "log/at_cue", late) >= 0.95
    assert _rate(eps, "log/success", late) >= 0.9


def test_tmaze_learn_param_only_stops_visiting():
    eps, _, _, _ = _run(["tmaze", "tmaze_learn", "terms_param"], 100)
    early, late = slice(0, 10), slice(-30, None)
    assert _rate(eps, "log/at_decoy", early) >= _rate(eps, "log/at_decoy", late)
    assert _rate(eps, "log/at_cue", early) - _rate(eps, "log/at_cue", late) >= 0.3
    assert _rate(eps, "log/success", late) <= 0.75


def test_tmaze_learn_large_param_weight_still_learns():
    """β_param が大きくても、残りの歩数で計画を切るので「あと 1 回見てから」を先延ばしし続けない。"""
    eps, _, _, _ = _run(["tmaze", "tmaze_learn", "terms_all"], 60, efe={"param_weight": 2.0})
    assert _rate(eps, "log/success", slice(-30, None)) >= 0.9


def test_tmaze_learn_state_only_never_visits_decoy_late():
    eps, _, _, _ = _run(["tmaze", "tmaze_learn", "terms_state"], 60)
    assert _rate(eps, "log/at_decoy", slice(-30, None)) <= 0.1
    assert _rate(eps, "log/at_cue", slice(-30, None)) >= 0.9


# --- 2 章: パラメータの情報利得（バンディット） ---


def _bandit_pulls(blocks, n_episodes=2):
    _, steps, env, oracle = _run(["bandit", *blocks], n_episodes)
    acted = [s for s in steps if not s["is_last"]]
    arms = np.array([int(np.argmax(s["action"])) for s in acted])
    return acted, arms, env, oracle


def test_bandit_param_ig_matches_closed_form_and_decreases():
    acted, arms, env, oracle = _bandit_pulls(["terms_param"], 1)
    prior = oracle.s.prior_var
    count = np.zeros(env.k)
    per_arm: dict[int, list[float]] = {}
    for s, a in zip(acted, arms):
        sd2 = float(env.stds[a]) ** 2
        v = prior / (1 + count[a] * prior / sd2)  # n 回観測したあとの事後分散
        assert float(s["oracle/param_ig_first"]) == pytest.approx(0.5 * np.log1p(v / sd2), rel=1e-4)
        per_arm.setdefault(int(a), []).append(float(s["oracle/param_ig_first"]))
        count[a] += 1
    for values in per_arm.values():
        assert all(x > y for x, y in zip(values, values[1:]))


def test_bandit_param_ig_ignores_noisy_arm_and_finds_best():
    _, arms, env, _ = _bandit_pulls(["terms_param"], 2)
    noisy = int(np.argmax(env.stds))
    best = int(np.argmax(env.means))
    late = arms[-50:]
    assert np.mean(arms == noisy) <= 0.05
    assert np.mean(late == best) >= 0.7


def test_bandit_without_ambiguity_prefers_noisy_arm():
    _, arms, env, _ = _bandit_pulls(["ig_bug"], 1)
    noisy = int(np.argmax(env.stds))
    assert np.mean(arms == noisy) >= 0.5


# --- 3 章: 活用項（Nav2D） ---


def test_nav2d_reaches_goal_by_shortest_path():
    eps, _, env, _ = _run(["nav2d", "terms_prag"], 5, oracle={"gamma": 1000.0})
    steps = value_iteration(env)
    assert steps[env.start] == abs(env.goal[0] - env.start[0]) + abs(env.goal[1] - env.start[1])
    for e in eps:
        assert e["log/t_reach"] == pytest.approx(e["log/optimal_len"])


def test_nav2d_negative_preference_avoids_goal():
    eps, _, _, _ = _run(["nav2d", "terms_prag"], 5, env={"nav2d": {"pref_sign": -1.0}})
    for e in eps:
        assert e["log/at_goal"] == 0.0
        assert e["log/t_reach"] == -1.0


def test_shadow_step_writes_terms_for_model_actions():
    """shadow では、別の方策が選んだ行動の項が tran に書き足される。"""
    from active_inference.analytic.scripted import make_scripted_policy
    from active_inference.train import collect_episode

    config = make_config("tmaze", "terms_state")
    env = make_env(config)
    oracle = make_oracle(env, config)
    seen = []
    import jax

    collect_episode(
        env,
        None,
        config,
        jax.random.PRNGKey(0),
        policy=make_scripted_policy(env, 0),
        callbacks=[oracle.shadow_step, lambda t: seen.append(dict(t))],
    )
    acted = [t for t in seen if not t["is_last"]]
    assert acted and all("oracle/g_first" in t for t in acted)
