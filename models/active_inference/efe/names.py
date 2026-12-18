"""推定器の名前。config.py（elements に依存）と efe/（依存しない）の両方が使う。"""

from __future__ import annotations

# 状態の情報利得の推定器。左が受け付ける名前（efe_mode）、右が内部の名前。
STATE_IG_ALIASES = {
    "none": "none",
    "entropy": "prior_entropy",
    "prior_entropy": "prior_entropy",
    "kl": "kl_mean",
    "kl_mean": "kl_mean",
    "kl_mc": "kl_mc",
    "kl_mc_embed": "kl_mc_embed",
    "latent_kl": "latent_kl",
    "infonce": "infonce",
    "loo": "loo",
}
PARAM_IG_KINDS = (
    "none", "p2e", "bald_cat", "bald_cat_mc", "jrd", "opax", "mc_dropout", "oracle_count", "gauss_ig", "laplace",
)
# 計器の外から値を受け取る推定器（アンサンブルを作らない）。oracle_count は正解の表、laplace はベイズ線形回帰の事後。
EXTERNAL_PARAM_IG = ("oracle_count", "laplace")


def resolve_state_ig(name: str) -> str:
    if name not in STATE_IG_ALIASES:
        raise ValueError(f"未知の efe_mode: {name}。使える値: {sorted(STATE_IG_ALIASES)}")
    return STATE_IG_ALIASES[name]
