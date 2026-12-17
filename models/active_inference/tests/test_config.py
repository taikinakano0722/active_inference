"""configs.yaml と elements.Flags による設定（DreamerV3 と同じ書き方）。"""

from __future__ import annotations

import copy

import pytest

from active_inference.config import Config, load_blocks, make_config, parse_args


def test_defaults_and_overrides():
    c = Config()
    assert c.deter_dim == 200
    assert c.efe.param_ig == "none"
    c2 = Config(deter_dim=32, efe={"param_ig": "p2e"})
    assert c2.deter_dim == 32 and c2.efe.param_ig == "p2e"
    # 元の設定は変わらない
    assert c.deter_dim == 200


def test_immutable_and_hashable():
    c = Config()
    with pytest.raises(AttributeError):
        c.deter_dim = 3
    d = c.update(horizon=3)
    assert d.horizon == 3 and c.horizon == 5
    assert hash(c) == hash(Config()) and c == Config()
    assert hash(c) != hash(d)
    assert copy.deepcopy(d) == d


def test_unknown_key_is_rejected_but_extras_are_allowed():
    c = Config()
    with pytest.raises(KeyError):
        c.update(no_such_key=1)
    e = c.update(extras={"ig_mode": "x"})
    assert e.extras == {"ig_mode": "x"}
    assert c.extras == {}


def test_state_ig_aliases():
    assert Config(efe_mode="entropy").state_ig_kind == "prior_entropy"
    assert Config(efe_mode="kl").state_ig_kind == "kl_mean"
    assert Config(efe_mode="kl_mc").state_ig_kind == "kl_mc"


@pytest.mark.parametrize("name", ["fountas2020", "p2e", "max_discrete", "lbs", "full_aif"])
def test_presets_are_valid(name):
    c = make_config(name, "tiny")
    assert c.deter_dim == 16


def test_invalid_combinations_raise():
    with pytest.raises(ValueError):
        make_config(**{"efe.param_ig": "bald_cat"})  # ガウス潜在に BALD（カテゴリ用）
    with pytest.raises(ValueError):
        make_config("max_discrete", **{"efe.param_ig": "jrd"})
    with pytest.raises(ValueError):
        make_config(**{"obs_head.vector": "nope"})


def test_parse_args_layers_blocks_then_flags():
    c = parse_args(["--configs", "max_discrete", "info_grid", "--efe.param_ig", "bald_cat_mc", "--horizon", "3"])
    assert c.stoch_type == "categorical"
    assert c.env.name == "info_grid"
    assert c.efe.param_ig == "bald_cat_mc"
    assert c.horizon == 3


def test_all_blocks_load():
    blocks = load_blocks()
    assert "defaults" in blocks
    for name in blocks:
        if name.startswith("terms_") or name == "ig_bug":
            # 項の条件は環境ブロックに重ねる前提（bald_cat はカテゴリ潜在が要る）
            make_config("tmaze", name)
        elif name in ("laplace", "laplace_head", "ens_reward", "drop_reward", "bandit_one", "pretrain_subset"):
            # 報酬を当てる計器は候補型・stream の環境ブロックに重ねる前提（laplace は stream 専用）
            make_config("bandit", name)
        elif name != "defaults":
            make_config(name)


def test_save_and_reload(tmp_path):
    c = make_config("full_aif", "tiny")
    path = tmp_path / "config.yaml"
    c.save(str(path))
    loaded = Config.load(str(path))
    assert loaded.flat == c.flat
