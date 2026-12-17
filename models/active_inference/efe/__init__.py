"""期待自由エネルギー（実用項 + 状態の情報利得 + パラメータの情報利得）。

- terms.py      EFETerms と重み付きの和
- state_ig.py   状態の情報利得の推定器（prior_entropy, kl_mean, kl_mc, kl_mc_embed, latent_kl, infonce, loo）
- param_ig.py   パラメータの情報利得の推定器（p2e, bald_cat, bald_cat_mc, jrd, opax, mc_dropout）
- papers.py     論文の元の実装と同じ式（Fountas 2020、DAIf）。golden テストで照合する
- core.py       想像の 1 歩と行動列の評価。旧 efe.py の関数もここにある
"""

from .core import (
    EFESettings,
    compute_efe_from_parts,
    evaluate_action_sequence,
    evaluate_action_sequences,
    evaluate_sequences_terms,
    imagine_step,
    rollout_terms,
)
from .terms import EFETerms, combine

__all__ = [
    "EFESettings",
    "EFETerms",
    "combine",
    "compute_efe_from_parts",
    "evaluate_action_sequence",
    "evaluate_action_sequences",
    "evaluate_sequences_terms",
    "imagine_step",
    "rollout_terms",
]
