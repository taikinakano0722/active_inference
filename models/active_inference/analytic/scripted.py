"""世界モデルの学習用に「良いデータ」を作る方策（実装したい環境.md の冒頭）。

探索の能力と学習の能力を分けるため、データ集めを自分でやらせる条件（run.pretrain: none / random）と、
ここで作った網羅的なデータで世界モデルを学習させる条件（run.pretrain: scripted）を比べる。
1 周目の行動にだけ使う。run.freeze_wm を真にすると、そのあと世界モデルを更新しない
（「パラメータ既知」の近似。1 章）。

方策の形は Driver の policy(carry, obs) -> (carry, acts, outs)。環境の正解（log/*）は見ない。
  TMaze     情報のある腕（手がかり・TV・おとり・中央）を 1〜2 回見てから、左右の腕へ入る。
            腕は半分が「手がかりの y の符号に合う側」、半分が一様。当たりと外れの両方が残る
  Bandit    腕を順番に引く（全腕を同じ回数）
  Nav2D     半分の確率で goal へ近づく手、残りは一様
  MountainCar  速度の向きに押す（ε=0.2 で一様）。谷から出る軌道を含める
  それ以外  一様

make_subset_policy（run.pretrain: arms）はバンディット専用。指定した腕だけを、シャッフルした総当たりで引く
（各ブロックが腕のリストの並べ替え。どの腕もちょうど同じ回数になり、順番の偏りもない）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.spaces import agent_act_space


def _one_hot(i: int, n: int) -> np.ndarray:
    a = np.zeros(n, np.float32)
    a[int(i)] = 1.0
    return a


def make_scripted_policy(env: Any, seed: int = 0):
    from active_inference.envs.bandit import GaussianBandit
    from active_inference.envs.mountain_car import MountainCar
    from active_inference.envs.nav2d import Nav2D
    from active_inference.envs.tmaze import CUE, LEFT, RIGHT, TMaze

    rng = np.random.default_rng(seed + 777)

    if isinstance(env, TMaze):
        info_pos = [i for i, n in enumerate(env.positions) if n not in ("left", "right")]
        plan: list[Any] = []

        def tmaze(carry, obs):
            if obs["is_first"]:
                looks = list(rng.choice(info_pos, size=int(rng.integers(1, 3))))
                plan[:] = looks + ["arm"]
            pos = int(np.argmax(obs["position"]))
            nxt = plan.pop(0)
            if nxt == "arm":
                if pos == CUE and rng.random() < 0.5:
                    a = LEFT if float(obs["y"][0]) < 0 else RIGHT
                else:
                    a = int(rng.choice([LEFT, RIGHT]))
            else:
                a = int(nxt)
            return carry, {"action": _one_hot(a, env.n_pos)}, {}

        return tmaze

    if isinstance(env, GaussianBandit):
        counter = [0]

        def bandit(carry, obs):
            a = counter[0] % env.k
            counter[0] += 1
            return carry, {"action": _one_hot(a, env.k)}, {}

        return bandit

    if isinstance(env, Nav2D):

        def nav(carry, obs):
            if rng.random() < 0.5:
                p = np.rint((np.asarray(obs["pos"]) + 1) / 2 * (env.size - 1)).astype(int)
                gx, gy = env.goal
                options = []
                if p[0] < gx:
                    options.append(1)
                if p[0] > gx:
                    options.append(0)
                if p[1] < gy:
                    options.append(2)
                if p[1] > gy:
                    options.append(3)
                a = int(rng.choice(options)) if options else 4
            else:
                a = int(rng.integers(5))
            return carry, {"action": _one_hot(a, 5)}, {}

        return nav

    if isinstance(env, MountainCar):

        def car(carry, obs):
            if rng.random() < 0.2:
                a = int(rng.integers(3))
            else:
                a = 2 if float(obs["state"][1]) >= 0 else 0
            return carry, {"action": _one_hot(a, 3)}, {}

        return car

    spaces = agent_act_space(env.act_space)

    def uniform(carry, obs):
        return carry, {k: v.sample(rng) for k, v in spaces.items()}, {}

    return uniform


def parse_arms(arms: Any) -> list[int]:
    """run.pretrain_arms（"0,1,12" かリスト）→ 腕の番号のリスト。"""
    if isinstance(arms, str):
        return [int(a) for a in arms.replace(" ", "").split(",") if a != ""]
    return [int(a) for a in arms]


def make_subset_policy(env: Any, arms: Any, seed: int = 0):
    """バンディットで、arms の腕だけを引く方策（run.pretrain: arms、最初に触れる腕の限定）。"""
    from active_inference.envs.bandit import GaussianBandit

    if not isinstance(env, GaussianBandit):
        raise ValueError(f"run.pretrain=arms はバンディット専用です（{type(env).__name__}）。")
    arms = parse_arms(arms)
    if not arms:
        raise ValueError("run.pretrain=arms には run.pretrain_arms（腕の番号のリスト）が要ります。")
    bad = [a for a in arms if not 0 <= a < env.k]
    if bad:
        raise ValueError(f"run.pretrain_arms の番号は 0〜{env.k - 1}: {bad}")
    rng = np.random.default_rng(seed + 778)
    queue: list[int] = []

    def subset(carry, obs):
        if not queue:
            queue.extend(int(a) for a in rng.permutation(arms))
        return carry, {"action": _one_hot(queue.pop(0), env.k)}, {}

    return subset


def make_pretrain_policy(env: Any, config: Any):
    """run.pretrain に応じた 1 周目の方策。none / random は None（呼び出し側が一様かモデルにする）。"""
    kind = str(config.run.pretrain)
    if kind == "scripted":
        return make_scripted_policy(env, int(config.seed))
    if kind == "arms":
        return make_subset_policy(env, config.run.pretrain_arms, int(config.seed))
    return None
