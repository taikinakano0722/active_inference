# パラメータの情報利得の同時評価（実験計画.md の A4-4）

2026-12-18。ブランチ `feature/a_chapter`。

## 要約

- **問い**：ホライズン H の行動列で，各歩のパラメータの情報利得を同じ事後で評価して足すと，同じ未試行の腕を繰り返す列を H 倍に数える（二重計上）．事後を列の中で縮めながら数える「同時の情報利得」にすると行動は良くなるか．
- **実装**：`efe.param_joint: True`．ラプラス（`laplace`）では各歩で IG = ½ log1p(φᵀΣφ/σ²) を出してから Σ を 1 件ぶん縮める．回数の表（`oracle_count`）では ρ_a ← ρ_a/(1+ρ_a)．歩ごとの和は同時の値 ½ log det(I + ΦΣΦᵀ/σ²) に一致する（テスト済み）．
- **結果**（バンディット 20 本の len20_subset，20 seed，regret_post）
  - **同時評価の効果は，どのホライズンでも標準誤差の範囲だった．** H=3 のラプラスで 408 → 377（差 −31，各条件の標準誤差は 20 程度），H=5 では 551 → 558．回数の表でも 461 → 473（H=3），625 → 609（H=5）．H=1 では設計どおり完全に同じ値．
  - **それよりずっと大きいのは，ホライズンを伸ばすと深層モデルが悪くなること．** 実用項だけの対照でも regret が 249（H=1）→ 429（H=3）→ 585（H=5）と増える．oracle エージェントは 114 → 121 でほぼ変わらない．
  - パラメータの項の効き（対照との差）は H=1 では −94（ラプラス），−70（回数の表）だが，H=3・5 では消えるか逆になる．
- **結論**
  1. 二重計上は理屈では起きているが，今のバンディットでは行動の差になっていない．同時評価は残す（既定は False のまま）が，優先度は下げる．アンサンブルへの拡張（計画 N3）は，H>1 の悪化を直したあとに，H>1 が本当に要る環境（B の CommunicationEnv）で確かめる．
  2. H>1 の悪化の原因として最もありそうなのは，候補の行動列の作り方である（下の 3 節）．こちらを先に確かめる．

## 1. 条件

`efe_sweep --sweep ig_joint`．ig_explore の len20_subset（最初の周で 20 本のうち一部の腕だけを引く）を土台に，ホライズン 1 / 3 / 5（候補の列の数 32 / 512 / 1024）で次を比べた．

| 条件 | 中身 |
|---|---|
| prag_lap_input | 実用項だけ（ラプラスの事後平均）．対照 |
| laplace_input | ＋ラプラスの param_ig（入力の上のラプラス），歩ごとに同じ事後 |
| laplace_input_joint | 同上，同時評価 |
| oracle_ig_lap | ＋正解の param_ig（回数の表），歩ごとに同じ事後 |
| oracle_ig_lap_joint | 同上，同時評価 |
| oracle_agent_param | oracle エージェント（行動列を全列挙） |

## 2. 結果

regret_post（1 周目のあとの累積 regret．小さいほど良い），20 seed の平均 ± 標準誤差．d は同じ seed の対照（prag_lap_input）との差．

| H | 条件 | regret_post | d（対照との差） | best_last | first_best |
|---|---|---|---|---|---|
| 1 | prag_lap_input | 249 ± 32 | — | 0.38 | 1240 |
| 1 | laplace_input | 155 ± 17 | −94 ± 36 | 0.62 | 208 |
| 1 | laplace_input_joint | 155 ± 17 | −94 ± 36 | 0.62 | 208 |
| 1 | oracle_ig_lap | 179 ± 15 | −70 ± 38 | 0.47 | 3.4 |
| 1 | oracle_ig_lap_joint | 179 ± 15 | −70 ± 38 | 0.47 | 3.4 |
| 1 | oracle エージェント | 114 ± 7 | | 0.68 | 21 |
| 3 | prag_lap_input | 429 ± 20 | — | 0.32 | 152 |
| 3 | laplace_input | 408 ± 23 | −21 ± 29 | 0.32 | 83 |
| 3 | laplace_input_joint | 377 ± 20 | −52 ± 26 | 0.32 | 173 |
| 3 | oracle_ig_lap | 461 ± 16 | +32 ± 24 | 0.26 | 4.9 |
| 3 | oracle_ig_lap_joint | 473 ± 11 | +44 ± 23 | 0.25 | 6.9 |
| 3 | oracle エージェント | 121 ± 7 | | 0.62 | 19 |
| 5 | prag_lap_input | 585 ± 13 | — | 0.24 | 56 |
| 5 | laplace_input | 551 ± 15 | −34 ± 16 | 0.26 | 28 |
| 5 | laplace_input_joint | 558 ± 11 | −27 ± 16 | 0.26 | 38 |
| 5 | oracle_ig_lap | 625 ± 13 | +40 ± 16 | 0.17 | 6.4 |
| 5 | oracle_ig_lap_joint | 609 ± 11 | +25 ± 18 | 0.20 | 8.0 |
| 5 | oracle エージェント | 打ち切り（1 run 約 40 時間の見込み．6 run の途中の best_last は 0.25） | | | |

- best_last は最後の 500 回で最良の腕を引いた割合，first_best は最良の腕を初めて引くまでの歩数．
- 正解の param_ig（oracle_ig_lap）では first_best が 3〜8 歩で，未試行の腕はすぐに試している．それでも H>1 では regret が対照より悪い．探索ではなく，見つけた最良の腕を使い続けること（活用）が H>1 で崩れている．

## 3. H>1 で深層モデルが悪くなる理由（仮説．未検証）

- 深層モデルの計画（planners/candidate.py）は，候補の列を一様乱数で作る（H=3 で 8,000 通りから 512 本，H=5 で 320 万通りから 1024 本）．
- バンディットで一番良い列は「最良の腕を H 回」だが，これが候補に入る確率はほぼ 0 である．各候補の先頭の行動の評価は，ランダムな続き（ほかの腕）の価値で薄まり，揺れる．先頭が最良の腕でも，続きが悪ければ選ばれない．
- oracle エージェントは全列挙なので，この問題が無い（H を伸ばしても 114 → 121）．
- **確かめ方**：候補に「同じ行動を H 回」の列（20 本）を必ず入れる，または候補の続きを先頭と同じ行動にそろえる．実用項だけの対照で H=3・5 の regret が H=1 に近づけば，この仮説が正しい．同時評価の比較はそのあとでやり直す．
- この問題は，H>1 を使う B（CommunicationEnv）と D でも起きうる．CEM（`planner.kind: cem`）でも同じかは別に確かめる．

## 4. 実行の記録

- 360 run のうち，84 run が GPU のメモリの取り合い（別の runner が preallocate を切っていなかった）で起動時に落ち，やり直した．詳しくは [2026-12-18_a_chapter_progress](../2026-12-18_a_chapter_progress/README.md) の 3 節．
- oracle エージェントの H=5 は全列挙（20^5 本を Python で 1 本ずつ）で 1 run 約 40 時間かかる見込みのため，6 run の途中で打ち切った．

## 再現

```bash
# コンテナ内，PYTHONPATH=<worktree>/models
python -m active_inference.experiments.efe_sweep --sweep ig_joint --agent model --seeds $(seq 0 19) --jobs 6 --gpus 1 2 3
python -m active_inference.experiments.efe_sweep --sweep ig_joint --agent oracle --seeds $(seq 0 19) --jobs 6 --match 'oracle_h[13]_'
python -m active_inference.experiments.ig_compare --sweep ig_joint --group variant --base prag_lap_input --metric regret_post
```

結果は `results/ig_compare/ig_joint/`（summary.csv，runs.csv，h1・h3・h5 の図）．このフォルダの summary.csv はその写し．

## 変更したファイル

| ファイル | 内容 |
|---|---|
| `efe/core.py` | `param_joint`，`joint_param_init`，`joint_param_step`，`rollout_terms` の同時評価の分岐 |
| `config.py`，`configs.yaml` | `efe.param_joint`（laplace と oracle_count だけ） |
| `experiments/efe_sweep.py` | `ig_joint` スイープ |
| `tests/test_param_ig_joint.py`（新規） | 歩ごとの和 = log det，既定でのビット一致，oracle の step_terms との一致，設定の検証 |
