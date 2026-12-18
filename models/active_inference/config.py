"""設定。DreamerV3 の main.py と同じく configs.yaml と elements.Flags で組み立てる。

- 既定値は configs.yaml の defaults だけに書く（ここには書かない）。
- `Config(**上書き)` は defaults に上書きした設定を返す。既存のテストと実験の書き方を残すため。
- `make_config("ブロック", ..., **上書き)` は defaults の上に名前付きブロックを順に重ねる。
- `parse_args(argv)` は `--configs a b` と `--key value` を読む（train.py の main が使う）。

Config は elements.Config の派生で、変更できない。値を変えるときは
`config = config.update(horizon=4)` や `config.update({"efe.param_ig": "bald_cat"})`。
ハッシュ可能なので、eqx.filter_jit の static な引数にそのまま渡せる。
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Sequence

import elements

CONFIGS_PATH = Path(__file__).resolve().parent / "configs.yaml"

from .efe.names import PARAM_IG_KINDS, STATE_IG_ALIASES, resolve_state_ig  # noqa: E402,F401

VECTOR_HEADS = (
    "fixed_gauss",
    "learned_gauss",
    "shared_gauss",
    "binned_cat",
    "symlog_mse",
    "categorical",
    "bernoulli",
)
IMAGE_HEADS = ("fixed_gauss", "learned_gauss", "binned_cat", "bernoulli")
ACTION_MODES = ("policy", "candidate")


@functools.lru_cache(maxsize=None)
def _load_yaml_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_blocks(path: str | Path = CONFIGS_PATH) -> dict[str, dict]:
    """configs.yaml のすべてのブロックを辞書で返す。"""
    from ruamel.yaml import YAML

    return YAML(typ="safe").load(_load_yaml_text(str(path)))


class Config(elements.Config):
    """変更できない設定。属性でもドットの付いたキーでも読める（config.efe.param_ig）。

    位置引数なしで呼ぶと defaults に上書きする（Config(horizon=4)）。
    位置引数に辞書を渡すと、その辞書そのものを設定にする（elements.Config の内部が使う）。
    """

    def __init__(self, *args, **kwargs):
        if args:
            super().__init__(*args, **kwargs)
            return
        base = load_blocks()["defaults"]
        super().__init__(base)
        if kwargs:
            updated = self.update(kwargs)
            super().__init__(dict(updated))

    def update(self, *args, **kwargs) -> "Config":
        """elements.Config.update と同じ。ただし extras.* だけは新しいキーを足せる。"""
        inputs = self._flatten(dict(*args, **kwargs))
        extras = {k: v for k, v in inputs.items() if k.startswith("extras.")}
        known = {k: v for k, v in inputs.items() if not k.startswith("extras.")}
        result = super().update(known) if known else type(self)(dict(self))
        if extras:
            flat = result.flat
            flat.update(extras)
            result = type(self)(flat)
        return result

    def __hash__(self) -> int:  # 変更できないので、平坦化した中身でハッシュを取る
        return hash(tuple(sorted((k, _hashable(v)) for k, v in self.flat.items())))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, elements.Config):
            return NotImplemented
        return self.flat == other.flat

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __deepcopy__(self, memo) -> "Config":
        return type(self)(dict(self))

    # --- よく使う解釈 ---

    # プロパティ名は設定のキーとぶつからない名前にする（入れ子の Config にも同じクラスが使われるため）。
    @property
    def state_ig_kind(self) -> str:
        """efe_mode を内部の名前（none, prior_entropy, kl_mean, kl_mc, kl_mc_embed, latent_kl, infonce, loo）にする。"""
        return resolve_state_ig(self["efe_mode"])

    @property
    def extras(self) -> dict:
        try:
            return dict(self["extras"])
        except KeyError:
            return {}


def _hashable(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(v)
    return v


def make_config(*names: str, **overrides: Any) -> Config:
    """defaults の上に、名前付きブロックを順に重ね、最後に overrides で上書きする。"""
    blocks = load_blocks()
    config = Config(blocks["defaults"])
    for name in names:
        if name not in blocks:
            raise KeyError(f"configs.yaml にブロック {name} がありません。")
        config = config.update(blocks[name])
    if overrides:
        config = config.update(overrides)
    validate_config(config)
    return config


def parse_args(argv: Sequence[str] | None = None) -> Config:
    """DreamerV3 の main.py と同じ順で、コマンドライン引数から設定を作る。"""
    blocks = load_blocks()
    parsed, other = elements.Flags(configs=["defaults"]).parse_known(argv)
    config = Config(blocks["defaults"])
    for name in parsed.configs:
        if name not in blocks:
            raise KeyError(f"configs.yaml にブロック {name} がありません。")
        config = config.update(blocks[name])
    config = Config(dict(elements.Flags(config).parse(other)))
    validate_config(config)
    return config


def validate_config(config: Config) -> None:
    """組み合わせられない選択肢を、学習を始める前に弾く。"""
    resolve_state_ig(config.efe_mode)
    if config.efe.param_ig not in PARAM_IG_KINDS:
        raise ValueError(f"未知の efe.param_ig: {config.efe.param_ig}。使える値: {PARAM_IG_KINDS}")
    if config.stoch_type not in ("gaussian", "categorical"):
        raise ValueError(f"未知の stoch_type: {config.stoch_type}")
    if config.efe.param_ig in ("jrd", "opax") and config.stoch_type != "gaussian":
        raise ValueError(f"efe.param_ig={config.efe.param_ig} はガウス潜在（stoch_type=gaussian）用です。")
    if config.efe.param_ig in ("bald_cat", "bald_cat_mc") and config.stoch_type != "categorical":
        raise ValueError(
            f"efe.param_ig={config.efe.param_ig} はカテゴリ潜在（stoch_type=categorical）用です。"
        )
    if config.obs_head.vector not in VECTOR_HEADS:
        raise ValueError(f"未知の obs_head.vector: {config.obs_head.vector}。使える値: {VECTOR_HEADS}")
    if config.obs_head.image not in IMAGE_HEADS:
        raise ValueError(f"未知の obs_head.image: {config.obs_head.image}。使える値: {IMAGE_HEADS}")
    if config.reward_head not in ("normal", "twohot"):
        raise ValueError(f"未知の reward_head: {config.reward_head}")
    if config.action_mode not in ACTION_MODES:
        raise ValueError(f"action_mode は {ACTION_MODES} のどれかにしてください。受け取った値: {config.action_mode}")
    ac = config.actor_critic
    if ac.critic_head not in ("normal", "twohot"):
        raise ValueError(f"未知の actor_critic.critic_head: {ac.critic_head}")
    for name in ("retnorm", "valnorm", "advnorm"):
        impl = getattr(ac, name).impl
        if impl not in ("none", "meanstd", "perc"):
            raise ValueError(f"actor_critic.{name}.impl は none / meanstd / perc のどれか: {impl}")
    if ac.repval_reward not in ("real", "model"):
        raise ValueError(f"actor_critic.repval_reward は real か model: {ac.repval_reward}")
    if int(ac.imag_last) < 0 or int(ac.slow_every) < 1:
        raise ValueError("actor_critic.imag_last は 0 以上、slow_every は 1 以上にしてください。")
    if ac.repval and int(ac.imag_last) == 1:
        raise ValueError("actor_critic.repval は実系列の 2 時刻以上を使うので、imag_last を 0 か 2 以上にするか repval を切ってください。")
    if config.planner.kind not in ("candidate", "cem"):
        raise ValueError(f"未知の planner.kind: {config.planner.kind}")
    if config.planner.select not in ("argmin", "softmax"):
        raise ValueError(f"planner.select は argmin か softmax: {config.planner.select}")
    if config.planner.select == "softmax" and not float(config.planner.gamma) > 0:
        raise ValueError(f"planner.gamma は正にしてください: {config.planner.gamma}")
    if config.efe.param_ig == "oracle_count" and config.env.name != "bandit":
        raise ValueError("efe.param_ig=oracle_count はバンディット（env.name=bandit）専用です（腕の回数から正解の値を出す）。")
    if int(config.efe.prag_samples) < 1:
        raise ValueError(f"efe.prag_samples は 1 以上にしてください: {config.efe.prag_samples}")
    if config.ensemble.size < 2 and config.efe.param_ig not in ("none", "oracle_count", "laplace"):
        raise ValueError("パラメータの情報利得には ensemble.size >= 2 が必要です。")
    ens = config.ensemble
    if ens.prior_scale < 0:
        raise ValueError(f"ensemble.prior_scale は 0 以上にしてください: {ens.prior_scale}")
    if not 0.0 < ens.bootstrap_keep <= 1.0:
        raise ValueError(f"ensemble.bootstrap_keep は 0 より大きく 1 以下にしてください: {ens.bootstrap_keep}")
    if ens.prior_units < 0 or ens.prior_layers < 0:
        raise ValueError("ensemble.prior_units と prior_layers は 0 以上にしてください（0 は units / layers と同じ）。")
    if config.efe.param_ig == "mc_dropout" and (ens.prior_scale > 0 or ens.bootstrap_keep < 1.0):
        raise ValueError("mc_dropout には ensemble.prior_scale と bootstrap_keep は使えません（EnsembleHead 専用）。")
    if ens.anchor not in ("none", "init", "zero"):
        raise ValueError(f"ensemble.anchor は none / init / zero のどれか: {ens.anchor}")
    if ens.anchor != "none" and config.efe.param_ig == "mc_dropout":
        raise ValueError("mc_dropout には ensemble.anchor は使えません（EnsembleHead 専用）。")
    if not float(ens.anchor_scale) >= 0:
        raise ValueError(f"ensemble.anchor_scale は 0 以上にしてください: {ens.anchor_scale}")
    if ens.inputs not in ("feat", "deter"):
        raise ValueError(f"ensemble.inputs は feat か deter: {ens.inputs}")
    param_ig = config.efe.param_ig
    if ens.target not in ("stoch", "reward"):
        raise ValueError(f"ensemble.target は stoch か reward: {ens.target}")
    reward_ens = ens.target == "reward" and param_ig not in ("none", "oracle_count", "laplace")
    if reward_ens and param_ig in ("bald_cat", "bald_cat_mc"):
        raise ValueError(f"efe.param_ig={param_ig} はカテゴリの予測用です。報酬を当てる計器（ensemble.target=reward）には gauss_ig などを使ってください。")
    if param_ig == "gauss_ig" and not (reward_ens or config.stoch_type == "gaussian"):
        raise ValueError("efe.param_ig=gauss_ig はガウスの予測（ensemble.target=reward か stoch_type=gaussian）用です。")
    if config.efe.prag_source not in ("decoder", "instrument", "laplace"):
        raise ValueError(f"efe.prag_source は decoder / instrument / laplace: {config.efe.prag_source}")
    if config.efe.prag_source == "instrument" and not (param_ig == "laplace" or reward_ens):
        raise ValueError("efe.prag_source=instrument には efe.param_ig=laplace か、報酬を当てる計器（ensemble.target=reward）が要ります。")
    lap = config.laplace
    if lap.features not in ("input", "head"):
        raise ValueError(f"laplace.features は input か head: {lap.features}")
    if lap.inputs not in ("feat", "deter"):
        raise ValueError(f"laplace.inputs は feat か deter: {lap.inputs}")
    if not float(lap.prior_var) > 0 or float(lap.noise) < 0:
        raise ValueError("laplace.prior_var は正、laplace.noise は 0（自動）以上にしてください。")
    if int(lap.units) < 1 or int(lap.layers) < 1 or int(lap.feat_dim) < 1:
        raise ValueError("laplace.units / layers / feat_dim は 1 以上にしてください。")
    uses_laplace = param_ig == "laplace" or config.efe.prag_source == "laplace"
    if int(lap.refit_every) < 0:
        raise ValueError(f"laplace.refit_every は 0（チャンクごと）以上: {lap.refit_every}")
    if param_ig in ("laplace", "oracle_count") or config.efe.prag_source in ("instrument", "laplace"):
        # 方策モードの学習（想像の中の EFE）には外から渡す値が届かないので、候補モードだけにする。
        if config.action_mode != "candidate":
            raise ValueError(f"efe.param_ig={param_ig}（と prag_source=instrument / laplace）は action_mode=candidate 専用です。")
    if uses_laplace and config.replay_mode != "stream":
        raise ValueError("efe.param_ig=laplace と prag_source=laplace は replay_mode=stream 専用です（リプレイ全体から事後を作り直すため）。")
    if bool(config.efe.param_joint) and param_ig not in ("laplace", "oracle_count"):
        raise ValueError(f"efe.param_joint は efe.param_ig が laplace か oracle_count のときだけ使えます: {param_ig}")
    if config.efe.kl_samples < 1:
        raise ValueError("efe.kl_samples は 1 以上にしてください。")
    run = config.run
    if run.agent not in ("model", "oracle"):
        raise ValueError(f"run.agent は model か oracle: {run.agent}")
    if run.pretrain not in ("none", "random", "scripted", "arms"):
        raise ValueError(f"run.pretrain は none / random / scripted / arms のどれか: {run.pretrain}")
    if run.pretrain == "arms":
        if config.env.name != "bandit":
            raise ValueError("run.pretrain=arms はバンディット専用です。")
        from active_inference.analytic.scripted import parse_arms

        try:
            arms = parse_arms(run.pretrain_arms)
        except ValueError as e:
            raise ValueError(f"run.pretrain_arms は腕の番号のカンマ区切り: {run.pretrain_arms!r}") from e
        if not arms or min(arms) < 0:
            raise ValueError("run.pretrain=arms には run.pretrain_arms（腕の番号のリスト）が要ります。")
    if run.agent == "oracle" and run.shadow_oracle:
        raise ValueError("run.shadow_oracle はモデルが行動するとき（run.agent=model）だけ使えます。")
    if config.oracle.state_ig not in ("point", "marginal"):
        raise ValueError(f"oracle.state_ig は point か marginal: {config.oracle.state_ig}")
