# EFE 各項の検証環境：実装計画（実装済み）

> **実装済み（2026-12-06）。使い方と結果は [EFE検証実験.md](EFE検証実験.md) を参照。** 下は計画時の記録で、「決めてほしいこと」の結論は EFE検証実験.md と実装に反映した（深層モデルに項は足さない、環境と収集ループは DreamerV3 の形、Mountain Car は入れて Light-Dark は入れない、oracle を作る）。scope のキー名の「スラッシュは 1 つまで」は誤りで、先頭だけを見る。

作成日: 2026-12-06

[実装したい環境.md](実装したい環境.md) の要件を満たす環境、記録と可視化、実験の説明書を作る計画。**先にパラメータの情報利得項を実装するため、この計画には未着手。** コード、`requirements.txt`、コンテナはまだ変更していない。

## 1. 依頼内容

- [実装したい環境.md](実装したい環境.md) の環境を実装する。今の [info_grid.py](envs/info_grid.py)、[point1d.py](envs/point1d.py)、[point1d_image.py](envs/point1d_image.py) では要件を満たせない。
- 環境の書き方と結果の見方は、なるべく `reference_codes/dreamerv3` に寄せる。
- 結果を記録して見る方法を作る。可能な範囲で DreamerV3 に合わせ、scope を使う。
- 実験の始め方、実験の内容とわかること、結果の見方をまとめたマークダウンを作る。
- 必要なライブラリを [requirements.txt](../../requirements.txt) に加え、コンテナを建て直す。

## 2. 現状の調査結果

### モデル側

- 今の EFE（[efe.py](efe.py)）にあるのは二つだけ。実用項（−予測報酬）と、状態の情報利得（事前エントロピー、または想像観測の KL）。
- 曖昧さ項、パラメータの情報利得、選好分布 C はない。
- 観測と報酬のデコーダは分散 1 固定のガウス（[decoder.py](decoder.py)）。
- `kl` モードはデコーダの平均 1 点だけをエンコーダに戻している。

### 環境の書き方の違い

| | このプロジェクト | DreamerV3（`embodied.Env`） |
|---|---|---|
| リセット | `reset()` | `step(action)` に `action['reset']` を渡す |
| 戻り値 | `(obs, reward, done, info)` | 観測の辞書 1 つ |
| 報酬と終了 | 戻り値で返す | 観測の `reward` / `is_first` / `is_last` / `is_terminal` |
| 記録専用の値 | `info` | `log/*` キー（エージェントは読まない） |

### scope

- コンテナの `scope==0.7.1` は書き込み側だけで、ビューアがない。
- `scope==0.8.1` には `scope_viewer` が同梱され、`python -m scope_viewer` で起動する。`SCOPE_BASEDIR` または `--basedir` が必須。
- 0.8.1 の依存は `av`、`elements>=3.16.6`、`fastapi`、`filelock`、`mediapy`、`numpy`、`orjson`、`pillow`、`uvicorn[standard]`。
- `elements.logger.ScopeOutput` はコンテナの `elements` 3.22.4 にある。
- scope のキー名は `[a-z0-9_]+(/[a-z0-9_]+)?`。スラッシュは 1 つまで（`efe/state_ig` は可、`efe/state_ig/arm0` は不可）。
- `docker-compose.yml` はビューア用の 8000 番をすでに割り当てている。
- **未確認**: 0.8.1 のビューアの起動と、`ScopeOutput` から 0.8.1 で書けること。パッケージの中身を読んだだけで、動かしていない。

## 3. 計画

### 3.1 環境（`envs/`）

DreamerV3 の形で書き、今の `train.py` と Agent につなぐ変換層 `envs/compat.py` を置く。既存の 3 環境は残す。正解の文脈や真の情報量は `log/*` に入れ、エージェントには渡さない。

| ファイル | 実装したい環境.md の章 | 中身 |
|---|---|---|
| `tmaze.py` | 1, 4 | 位置は中央・手がかり・左・右・ノイズTV の 5 つ。行動は移動先。観測は `position`（one-hot）と連続値 `y`。オプションは `sigma_cue`、`sigma_big`、`noise_tv`、`decoy`、`params_known`（偽なら μ が未知で、エピソードをまたいで学習） |
| `bandit.py` | 2 | K 本の腕、r ~ N(μ_k, σ_k²)。高ノイズの腕と、途中で μ を入れ替える `swap_at` |
| `nav2d.py` | 3 | 決定的な遷移、位置＋ガウスノイズの観測、上下左右と停止。目標の位置と符号は設定で変える |
| `mountain_car.py` | 3（ホライズンの検証） | gymnasium の MountainCar を `from_gym.py` 風に包む。行動は左・なし・右 |

### 3.2 解析解と基準エージェント（`analytic/`）

- `gaussian.py`: 0 章の閉形式。状態の情報利得 ½log(1+σ_s²/σ_o²)、パラメータの情報利得 ½log(1+v/σ²)、ガウスどうしの E_Q[log p̃]、混合ガウスの相互情報量のモンテカルロ推定。
- `oracle.py`: 各環境の厳密なベイズ EFE エージェント。
  - β_state、β_param、β_prag、方策精度 γ、ホライズンを設定できる。
  - 曖昧さ項を抜く「バグ再現モード」を持つ（ノイズTV に寄ることを示す）。
  - 状態の情報利得を「点推定」と「周辺化」の二方式で切り替えられる（4 章の注）。
  - 実装したい環境.md の予測表を再現できるかで、環境の正しさを確かめる。
- `scripted.py`: 良いデータを自動で作る収集器。返す形式は今の [ig_data.py](experiments/ig_data.py) に合わせる。

### 3.3 実行と記録（`experiments/`）

- `efe_bench.py`: 入口を 1 本にする。例: `--configs tmaze noise_tv --agent oracle|model --data scripted|self --terms prag,state,param --logdir ...`
- 設定は `efe_configs.yaml` に置き、DreamerV3 と同じく `elements.Flags` で上書きする。
- ロガーは DreamerV3 の `make_logger` と同じ構成（標準出力、`metrics.jsonl`、`scores.jsonl`、`ScopeOutput`）。
- 記録するキー（情報量は nats）:

| 単位 | キー |
|---|---|
| ステップ | `efe/prag`、`efe/state_ig`、`efe/param_ig`、`efe/ambiguity`、`efe/total` |
| エピソード | `episode/score`、`episode/success`、`episode/visit_cue`、`episode/visit_tv`、`episode/visit_decoy` |
| バンディット | `bandit/regret`、`bandit/pulls_k0` など |
| 正解値 | `oracle/*` |
| 画像と動画 | 訪問ヒートマップ、軌跡 |

- `efe_sweep.py` と `plot.py`: σ_cue を振った曲線、β の 2 次元相図、γ のスイープ。PNG に保存し、scope にも画像で送る。
- テスト: `tests/test_efe_envs.py`（環境の契約と力学）、`tests/test_analytic.py`（0 章の照合。サンプル数ごとの偏りとばらつき、n 回観測で情報利得が単調に減ること）。

### 3.4 説明書

`EFE検証実験.md` を作る。

- 始め方: コンテナでの実行コマンドと、ビューアの起動（`SCOPE_BASEDIR=/workspace/logdir/efe python -m scope_viewer`、ホストの 8000 番で見る）
- 各実験の構成、項を切り替えたときの予測、わかること
- 結果の見方: 読むキー、合格の基準、oracle とモデルの比べ方

### 3.5 ライブラリとコンテナ

- [requirements.txt](../../requirements.txt): `scope==0.7.1` を `0.8.1` に上げ、`matplotlib` と `scipy` を明記する。
- `docker compose build && docker compose up -d` で建て直す。**コンテナ `nakano_infant_project` は作り直されるので、中で何か動いていれば止まる。** 実行の直前に確認する。
- 建て直し後に、ビューアが起動することと scope に書けることを確かめる。

### 3.6 実装の順番

0. **パラメータの情報利得項の実装（先に行う）**
1. ライブラリとコンテナ（3.5）
2. 解析解とテスト（3.2 の `gaussian.py`）
3. 環境（3.1）
4. oracle で予測表を再現（3.2）
5. 記録と実行（3.3）
6. 深層モデルとの接続
7. 説明書（3.4）

## 4. 決めてほしいこと（未決定）

| # | 質問 | 推奨 |
|---|---|---|
| 1 | 深層モデル側はどこまでやるか。環境・oracle・記録・説明書までにして、モデルは今ある項だけを記録するか | 推奨は分離（曖昧さ項、パラメータの情報利得、選好 C の追加は別作業）。**パラメータの情報利得は先に実装することになった。曖昧さ項と選好 C を含めるかは未定** |
| 2 | 環境を DreamerV3 の形で書き、変換層で今のループにつなぐ方針でよいか | よい |
| 3 | 任意の環境（Mountain Car、Light-Dark）を入れるか | Mountain Car は入れ、Light-Dark は今回は見送る |

## 5. パラメータの情報利得を実装するときに関係すること

この計画の環境で検証する際に効いてくる点。詳しい背景は [探索の課題.md](探索の課題.md) にある。

- **照合先**: 実装したい環境.md の 0 章と 2 章。平均が未知で観測ノイズ σ² が既知なら ½log(1+v/σ²) になり、観測を重ねると単調に減る。高ノイズの腕には引き寄せられないはず。
- **近似との差**: アンサンブルの不一致などの近似では、値が閉形式と一致するとは限らない。閉形式と数値を合わせるのか、大小関係と減り方を見るのかを先に決める。
- **デコーダの分散**: 1 固定のままでは、観測ノイズの大きい腕と小さい腕を区別できない（探索の課題.md 1.2）。
- **状態の情報利得との分担**: 4 章の予測は、状態の情報利得を点推定で計算するか周辺化するかで変わる。どちらにするかを決めておく。
- **`kl` モード**: 平均 1 点ではなく、観測を複数サンプルして KL を平均する必要がある（探索の課題.md 1.3）。
- **方策モード**: `policy_loss` は 1 歩先の EFE しか使っていない（探索の課題.md 1.4）。長い計画が要る環境では、項が正しくても行動に出ない可能性がある。
- **記録**: 項ごとの値を nats で別々に返せる形にしておくと、3.3 の `efe/*` にそのままつなげる。
