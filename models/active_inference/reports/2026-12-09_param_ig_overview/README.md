# パラメータの情報利得：このモデルでの求め方と、既存研究での提案

2026-12-09。パラメータの情報利得（novelty）について、いったん整理するための文書。

- 1〜2 章：情報利得の基礎と、期待自由エネルギーの中での位置づけ（初学者向け）。oracle と深層モデルを比べてよい範囲は 1.6 節
- 3 章：**このモデルでの求め方**の詳細（式・コード・設定・仮定）
- 4 章：**既存研究での提案**（能動的推論と、探索の強化学習）
- 5 章：このモデルと既存研究の対応と違い
- 付録：用語集、参考文献

関連するレポート：
- [2026-12-07_param_ig_rpf](../2026-12-07_param_ig_rpf/README.md)：ランダムな事前関数とブートストラップを入れた
- [2026-12-08_summary](../2026-12-08_summary/README.md)：12-06〜07 の総括
- [2026-12-09_param_ig_floor](../2026-12-09_param_ig_floor/README.md)：「回数で下がらない下限」の調査（継続中）

論文の引用は、`references/model/` にあるものは [Fountas 2020] のように略称で書き、付録 B にファイルの場所を載せる。`references/` に無い論文は「（references に無い）」と書いて区別する。

---

## 要約

- **パラメータの情報利得**とは、「この行動をとって結果を見ると、世界モデルのパラメータについて、どれだけ分かるか」を表す量。式は相互情報量 $I(\theta;\, \text{結果} \mid \text{行動})$。まだ試していない行動ほど大きく、何度も試した行動ほど小さくなるのが正しい振る舞い。
- **このモデルでの求め方**：世界モデル（RSSM）とは別に、「今の状態 $(h, z)$ と行動 $a$ から、次の潜在 $z'$ を当てる小さなネット」を K = 5 個持つ（計器）。K 個の予測の食い違いを BALD の式で測り、パラメータの情報利得とする。測っているのは遷移のパラメータの不確かさだけ。
- **既存研究**は大きく 3 系統に分かれる。
  1. テーブル型の能動的推論：Dirichlet 分布の数え上げで、閉じた形で計算できる [Friston 2025]、[Heins 2025]。
  2. 深層の能動的推論：ベイズニューラルネット [Tschantz 2019]、MC Dropout [Fountas 2020]、[Yeganeh 2025]、アンサンブル [Nguyen 2024] で近似する。
  3. 探索の強化学習：アンサンブルの食い違い（JSD [Shyam 2019]、分散 [Sekar 2020]、[Pathak 2019]）、較正した認識的分散 [Sukhija 2023]、Laplace 近似 [Plou 2026]、ランダムな事前関数 [Osband 2018]。
- **理論上の注意点**：アンサンブルの BALD が情報利得になるのは、メンバーがパラメータの事後分布からのサンプルになっているときだけ。今の学習はその条件を満たしていない（3.7 節）。「回数で下がらない下限」は、ここから説明できる。

---

## 1. 基礎：情報利得とは何か

### 1.1 エントロピー：どれだけ分からないか

確率変数 $X$ のエントロピーは、その値がどれだけ予想しにくいかを表す。

$$
H[X] = -\sum_x p(x)\log p(x) \qquad(\text{連続なら } -\!\int p(x)\log p(x)\,dx)
$$

- 値がほぼ決まっている（例：表が 99% のコイン）と小さい。
- どの値も同じくらいありうる（例：公平なサイコロ）と大きい。
- 単位は、自然対数なら nats、2 を底にすると bits。このモデルはすべて nats。

ガウス分布 $\mathcal N(\mu, \sigma^2)$ のエントロピーは $\tfrac12\log(2\pi e \sigma^2)$ で、分散だけで決まる。

### 1.2 KL ダイバージェンス：2 つの分布がどれだけ違うか

$$
D_{\mathrm{KL}}[q\,\|\,p] = \sum_x q(x)\log\frac{q(x)}{p(x)} \;\ge 0
$$

$q = p$ のときだけ 0 になる。「事前の信念 $p$ から事後の信念 $q$ へ、どれだけ書き換わったか」を表すのに使う。これを**ベイズ的驚き**（Bayesian surprise）と呼ぶ。

### 1.3 相互情報量：一方を知ると、もう一方がどれだけ分かるか

$$
I(X; Y) = H[X] - \mathbb{E}_{y}\,H[X \mid Y=y] = H[Y] - \mathbb{E}_{x}\,H[Y \mid X=x]
$$

「$Y$ を観測する前の $X$ の分からなさ」から「観測した後の分からなさ（の平均）」を引いたもの。つまり、**観測で減る分からなさの期待値**である。次の 3 つの性質が大事になる。

1. **対称性**：$I(X;Y) = I(Y;X)$。上の 2 つの書き方が等しい。3 章の BALD はこれを使う。
2. **KL での書き方**：$I(X;Y) = \mathbb{E}_y\, D_{\mathrm{KL}}[p(X\mid y)\,\|\,p(X)]$。「事後と事前の KL の期待値」すなわち期待ベイズ的驚きと同じものである。
3. **連鎖律**：$I(X, Y; Z) = I(X; Z) + I(Y; Z \mid X)$。2.2 節で、情報利得を状態の分とパラメータの分に分けるのに使う。

### 1.4 情報利得：行動を選ぶ基準として

行動 $a$ をとって結果 $y$ を見ると、未知の量 $\theta$ について分かることがある。その量を、結果を見る**前に**見積もったものが**期待情報利得**である。

$$
\mathrm{IG}(a) = I(\theta;\, y \mid a) = \mathbb{E}_{y \sim p(y\mid a)}\, D_{\mathrm{KL}}\big[p(\theta \mid y, a)\,\|\,p(\theta)\big]
$$

これを最大にする行動を選ぶのが、最適実験計画（Lindley 1956、MacKay 1992。references に無い）の考え方である。

### 1.5 具体例：バンディットの腕の平均（このプロジェクトの oracle）

腕の報酬の平均 $\mu$ が分からず、報酬は $r \sim \mathcal N(\mu, \sigma^2)$ で出るとする。事前分布を $\mu \sim \mathcal N(0, 1)$ とし、その腕をすでに $n$ 回引いたとする。

1. ガウス同士の共役なので、事後分布もガウスで、その分散は
   $$
   v_n = \left(1 + \frac{n}{\sigma^2}\right)^{-1}
   $$
   回数 $n$ が増えるほど小さくなる。
2. 次に引いたときの報酬の予測分布は $\mathcal N(m_n,\; v_n + \sigma^2)$。分散は「$\mu$ が分からない分 $v_n$」と「報酬そのもののばらつき $\sigma^2$」の和である。
3. 対称性の書き方を使うと、
   $$
   I(\mu;\, r) = H[r] - \mathbb{E}_\mu H[r\mid \mu]
   = \tfrac12\log\big(2\pi e (v_n+\sigma^2)\big) - \tfrac12\log(2\pi e\sigma^2)
   = \tfrac12\log\!\left(1 + \frac{v_n}{\sigma^2}\right)
   $$

この式から、次のことが読み取れる。

- **試した回数が増えるほど小さくなる**。$n$ が大きいと $v_n \approx \sigma^2/n$ なので、$I \approx \tfrac{1}{2n}$。回数が 10 倍になると値は約 1/10 になる（両対数で傾き −1）。
- **ノイズの大きい腕は小さくなる**。$\sigma^2$ が大きいと、1 回引いてもあまり分からない。
- 回数と値の関係：$\sigma = 0.5$ のとき、0 回で 0.80、5 回で 0.087、300 回で 0.0017。これがこのプロジェクトの検証で使っている正解（oracle）である。

**「全体の分からなさ − 偶然の分からなさ」という形**（$H[r] - \mathbb{E}H[r\mid\mu]$）が、以降すべての推定法の土台になる。

| 名前 | 意味 | 例 |
|---|---|---|
| **認識的な不確かさ**（epistemic） | 知識が足りないための不確かさ。データで減る | $v_n$ |
| **偶然的な不確かさ**（aleatoric） | 世界そのもののランダムさ。データでは減らない | $\sigma^2$ |

情報利得は認識的な不確かさにだけ反応し、偶然的な不確かさには反応しない。ノイズの大きいテレビの前で立ち止まってしまう問題（noisy TV）を避けられるのは、この性質による。

### 1.6 「パラメータ」が違うモデルどうしを比べてよいか

1.5 節の oracle のパラメータは**腕の平均 $\mu$**（報酬の分布そのもののパラメータ）である。一方、深層モデルのパラメータは**ネットワークの重み $\theta$** で、数も意味もまったく違う。それでも oracle を正解として比べてよいのか。結論は「比べるものを選べば、よい」である。

#### 情報利得は、重みには予測を通してしか依存しない

入力 $x$（バンディットなら腕）での予測分布を $f_\theta(x) = p(o \mid x, \theta)$ と書く。観測 $o$ は、重みに予測分布を通してだけ依存する（$\theta \to f_\theta(x) \to o$ の鎖）。連鎖律（1.3 節）から

$$
I(\theta; o \mid x) = I(f_\theta(x); o \mid x) + \underbrace{I(\theta; o \mid f_\theta(x), x)}_{=0\ (\text{予測が決まれば } o \text{ は } \theta \text{ に依らない})}
$$

となる。つまり、**重みについての情報利得は、「その入力での予測」についての情報利得と同じ**である。

- 重みが何個あっても、入力 $x$ での予測を変えない方向（冗長な重みや、別の入力にしか効かない重み）は、$x$ での値に何も足さない。
- 実際、BALD（2.4 節、3.5 節）は予測分布だけから計算していて、重みには一度も触れない。

したがって oracle は、「腕の平均というパラメータ」の基準ではない。**「正しくベイズ推論する学習者なら、その腕での予測の不確かさがどれだけ減るか」の基準**として読む。

#### どんなパラメータ化でも成り立つこと：同じ入力を何度も見れば 0 に近づく

ベイズ推論が正しく行われていれば、同じ入力 $x$ で観測を $n$ 回得ると、$x$ での予測の事後分布は縮み（正則なモデルでは分散がおよそ $1/n$）、$I(\theta; o \mid x) \to 0$ になる。

- 重みの事後分布に縮まない方向（データで決まらない方向）があっても、上の等式から $x$ での値には効かない。
- モデルが真の分布を表しきれない場合でも、事後分布は「最も近いパラメータ」の周りに縮む。

だから「**回数を増やしても下がらない**」ことは、パラメータが重みであることでは説明できない。比べてよいのは、**0 に近づくか、どの速さで下がるか（両対数の傾き）、腕の順位**である。

#### 値の大きさは、厳密には比べられない

oracle と計器の `bald_cat`（3 章）は、別の量を測っている。

| | oracle | 計器（`bald_cat`） |
|---|---|---|
| 観測の変数 | 報酬 $r$（ガウス、$\sigma = 0.5$） | 次の潜在 $z'$（8 × 8 のカテゴリ） |
| 事前分布 | $\mu \sim \mathcal N(0, 1)$ | ネットワークの暗黙の事前分布 ＋ 事前関数 $\beta p_k$ |
| 腕どうし | 独立 | 重みを共有するので、ある腕のデータが他の腕にも効く |
| 入力 | 腕だけ（固定） | $(h, z)$ と行動。世界モデルの学習とともに動く |

報酬が $z'$ を通して作られる（$\theta \to z' \to r$）なら、データ処理不等式から $I(\theta; z') \ge I(\theta; r)$ である。$z'$ は報酬以外のことも表しているので、$z'$ で測った値は報酬で測った値より大きくてよい。逆に、事前分布の広さが違えば 0 回の値も変わる。**値の桁が oracle と合うかどうかは、正しさの基準にならない。**

#### 同じ表現の上の基準（neural-linear）

表現の違いを除いて比べるには、計器と同じ入力 $x$ の上で正しいベイズ推論をした値を基準にすればよい。報酬を $r = w^\top x + \varepsilon$（$w \sim \mathcal N(0, s^2 I)$、$\varepsilon \sim \mathcal N(0, \sigma^2)$）とみてベイズ線形回帰を解くと、

$$
\mathrm{IG}_{\text{nl}}(x) = \tfrac12 \log\!\left(1 + \frac{x^\top \Sigma_n x}{\sigma^2}\right), \qquad
\Sigma_n = \Big(\tfrac{1}{s^2} I + \tfrac{1}{\sigma^2}\sum_{i=1}^{n} x_i x_i^\top\Big)^{-1}
$$

となる。$x$ を腕の one-hot にすると 1.5 節の oracle と一致する。$x$ を計器の入力にすると、重みの共有や表現 $(h, z)$ の揺れを含んだまま、「事後分布が正しく縮んだらどうなるか」が分かる。この基準での測定は [param_ig_floor](../2026-12-09_param_ig_floor/README.md) 6 章にある。結果をまとめると、次のとおりである。

- 計器と同じ入力の上でも、正しいベイズ推論の傾きは −0.22（入力 $[h, a]$ では −0.40）にとどまる。腕の中で $(h, z)$ が揺れるので、300 回の観測は、腕だけを見る学習者の 17 回分（$[h, a]$ では 40 回分）にしか効かない。
- 計器の傾きは、それよりさらに平ら（−0.01〜−0.04）だった。

oracle との食い違いのうち、一部は表現から、残りは計器の学習から来ている。この考え方は、Riquelme ら（2018、references に無い）の neural-linear と同じものである。

---

## 2. 期待自由エネルギーと 2 つの情報利得

### 2.1 期待自由エネルギーの分解

能動的推論では、行動の列（方策）$\pi$ を、期待自由エネルギー $G(\pi)$ が小さいものほど選びやすくする。1 時刻分は、[Friston 2025] の式 (2) で次のように分けられている。

$$
G(\pi) = -\underbrace{\mathbb{E}_Q\big[\ln Q(A\mid s, o, \pi) - \ln Q(A\mid s, \pi)\big]}_{\text{パラメータの情報利得（novelty）}}
\;-\;\underbrace{\mathbb{E}_Q\big[\ln Q(s\mid o,\pi) - \ln Q(s\mid\pi)\big]}_{\text{状態の情報利得（salience）}}
\;-\;\underbrace{\mathbb{E}_Q\big[\ln P(o\mid c)\big]}_{\text{実用項（選好）}}
$$

| 記号 | 意味 |
|---|---|
| $s$ | 隠れ状態（直接は見えない、世界の状態） |
| $o$ | 観測 |
| $A$ | 尤度 $P(o\mid s)$ のパラメータ。遷移 $P(s'\mid s, a)$ のパラメータは $B$ と書く |
| $c$ | 選好（どんな観測が好ましいか） |
| $Q$ | エージェントの信念（近似事後分布） |

$G$ を**小さく**したいので、2 つの情報利得は**大きい**ほど良い。[Fountas 2020] の式 (7)、[Mazzaglia 2022b] の式 (4)、[Tschantz 2019] の式 (6) も同じ 3 項の形をとる。

- **状態の情報利得**：「観測すると、今どこにいるか（隠れ状態）がどれだけ分かるか」。部分観測の環境で、手がかりを見に行く行動を生む。
- **パラメータの情報利得**：「観測すると、世界のしくみ（モデルのパラメータ）がどれだけ分かるか」。まだ試していない行動を試す動機を生む。novelty、active learning、curiosity とも呼ばれる [Fountas 2020]。

### 2.2 2 つに分けられる理由と、平均場近似

状態とパラメータを合わせた情報利得は、連鎖律（1.3 節）で、近似なしに 2 つに分けられる。

$$
I(s, \theta;\, o \mid \pi) = \underbrace{I(s;\, o\mid\pi)}_{\text{状態}} + \underbrace{I(\theta;\, o \mid s, \pi)}_{\text{パラメータ}}
$$

ただし、実際に各項を計算するときには近似が入る。[Friston 2025] は、信念を状態・経路・パラメータの積に分ける**平均場近似**

$$
Q(s, u, A) \approx Q(s)\,Q(u)\,Q(A)
$$

を置いている（同論文 図 1 の説明。「この平均場の分解が、更新を推論・計画・学習に分ける」）。$s$ と $\theta$ の相関を無視するので、2 つの項は別々に計算できる。その代わり、厳密な $I(s,\theta; o)$ とはずれる。

### 2.3 テーブル型での計算（Dirichlet の数え上げ）

状態と観測が離散のとき、尤度 $A$ の各列（状態ごとの観測の分布）に Dirichlet 分布を置く。Dirichlet 分布の数（カウント）$a_{ij}$ は、「状態 $j$ で観測 $i$ を見た回数」の累計になる [Friston 2025]（式 (6)：$a \leftarrow a + o \otimes s$）。

このときパラメータの情報利得は閉じた形で書ける。よく使われる近似は次のとおり（[Friston 2025] の式 (5) の $W$。digamma 関数を展開した形）。

$$
\text{novelty} \approx \mathbb{E}\big[o^\top W s\big],\qquad W_{ij} \approx \frac{1}{2}\left(\frac{1}{a_{ij}} - \frac{1}{a_{0j}}\right),\quad a_{0j} = \sum_i a_{ij}
$$

- カウントが小さい（あまり見ていない）組み合わせほど $W$ が大きく、情報利得が大きい。
- 回数に対しておおむね $1/a$ で減る。1.5 節の oracle と同じ振る舞いである。
- [Friston 2025] は「Dirichlet のカウントが小さい尤度の列を知らせる観測を、探しに行く」と説明している。カウントに大きな数を掛けると novelty を抑えられる（同論文では 512 倍の例）。

[Heins 2025]（AXIOM）も同じ考え方で、報酬混合モデルの Dirichlet のカウントから、パラメータの情報利得を $D_{\mathrm{KL}}[q(\alpha\mid O,\pi)\,\|\,q(\alpha)]$ として計算している（同論文の式 (10)）。

### 2.4 深層モデルでの難しさ

ニューラルネットの世界モデルでは、パラメータは数十万から数百万個の重みである。テーブル型のように数え上げることはできない。難しさは主に 3 つある。

1. **重みは普通「確率変数」として扱われていない。** 普通の学習は重みを 1 点に決める（点推定）。[Champion 2023] は、深層能動的推論の多くが、EFE では $\theta$ を確率変数として扱う一方、変分自由エネルギーではただのネットの重みとして扱っている、という不整合を指摘している（同論文 2.2 節：「θ はパラメータと確率変数の両方ではありえない。確率変数なら $P(\theta)$ を定義しなければならない」）。
2. **事後分布の更新が重い。** 「この観測を見たら重みの分布がどう変わるか」を行動の候補ごとに計算するのは、ほぼ不可能である。[Tschantz 2019] は「架空の更新をすることになり、候補ごと・時刻ごとには重すぎる」と書いている。[Mazzaglia 2022a] も、重みの分布を更新前後で比べる VIME 型の方法（Houthooft 2016。references に無い）を「非常に重い」としている。
3. **そのため、何らかの近似で $Q(\theta)$ を表すことになる**：アンサンブル、MC Dropout、変分ベイズ、Laplace 近似など（4 章）。

多くの深層の方法は、1.3 節の対称性を使って計算を軽くしている。

$$
I(\theta;\, y \mid x) = \underbrace{H\big[\mathbb{E}_{q(\theta)}\, p(y\mid x,\theta)\big]}_{\text{全体の不確かさ}} - \underbrace{\mathbb{E}_{q(\theta)}\, H\big[p(y\mid x,\theta)\big]}_{\text{偶然の不確かさ}}
$$

右辺は「重みのサンプルごとの予測分布」だけで計算でき、重みの事後分布を更新しなくて済む。これを **BALD**（Bayesian Active Learning by Disagreement。Houlsby 2011。references に無い）と呼ぶ。

---

## 3. このモデルでの求め方

### 3.1 全体像

```text
                 ┌──────────── 世界モデル（RSSM、1 個）────────────┐
 (h_t, z_t), a_t │  GRU: h_{t+1} = f(h_t, z_t, a_t)                │
 ───────────────▶│  事前: p(z_{t+1} | h_{t+1})                      │──▶ 想像の次の状態
                 │  報酬: p(r | h_{t+1}, z_{t+1})  → 実用項          │
                 │  （状態の情報利得もここから）                      │
                 └──────────────────────────────────────────────┘
                 ┌──────────── 計器（アンサンブル、K=5 個）─────────┐
 (h_t, z_t), a_t │  g_1, …, g_K: (h_t, z_t, a_t) → p_k(z_{t+1})      │──▶ パラメータの情報利得
 ───────────────▶│  K 個の予測の食い違い（BALD）                      │
                 └──────────────────────────────────────────────┘
```

- 想像のロールアウト（行動列の評価）に使うのは、世界モデル 1 個だけ。
- **計器**は、同じ入力から次の潜在 $z_{t+1}$ を当てる別の小さなネットを K 個まとめたもの。ロールアウトには使わず、「ここはまだ学習が足りていそうか」を測るためだけに横に置く。Plan2Explore [Sekar 2020] と MAX [Shyam 2019] と同じ作りである。
- 設計の経緯は [パラメータ情報利得の方針.md](../../パラメータ情報利得の方針.md)、実装の一覧は [実装まとめ_パラメータ情報利得.md](../../実装まとめ_パラメータ情報利得.md)。

### 3.2 何についての情報利得か

能動的推論の POMDP には、学習するパラメータが 2 種類ある（[Friston 2025] の $A$ と $B$）。

| | 意味 | このモデルでの対応 | 計器で測るか |
|---|---|---|---|
| $B$（遷移） | $p(s'\mid s, a)$ | GRU ＋ 事前ネット | **測る**（の代わりを測る） |
| $A$（尤度） | $p(o\mid s)$ | デコーダ | 測らない |

計器が推定しているのは次の量である。

$$
\mathrm{IG}_{\text{param}}(s_t, a_t) \;\approx\; I(\phi;\, z_{t+1} \mid h_t, z_t, a_t)
$$

ここで $\phi$ は**計器自身の重み**であり、世界モデルの重みではない。「同じデータで学習した別のネットがどれだけ迷っているか」を、世界モデルの遷移の不確かさの代わり（代理）として使っている（3.7 節 (b)）。

- バンディットでは観測が報酬の値そのもので、腕の平均の情報は事後の $z'$ に入る。そのため、遷移側で測っても筋は通る。
- 決定 1・2（2026-12-06）：予測の対象は潜在 $z'$、対象のパラメータはとりあえず $B$ だけ（[方針.md](../../パラメータ情報利得の方針.md) 5 章）。

### 3.3 計器の構造（`components/ensemble.py` の `EnsembleHead`）

**入力**

$$
x_t = [\,h_t,\; z_t,\; a_t\,] \quad(\texttt{ensemble.inputs = feat}、既定)
\qquad\text{または}\qquad
x_t = [\,h_t,\; a_t\,] \quad(\texttt{inputs = deter})
$$

$h_t$ は GRU の決定的な状態、$z_t$ はカテゴリ潜在（one-hot を平らにしたもの）、$a_t$ は行動（離散なら one-hot）。入力を作る関数は `efe/core.py` の `ensemble_input`。

**メンバー $k$ の出力**（カテゴリ潜在。$S$ 変数 × $C$ クラス）

$$
\ell_k(x) = f_k(x) + \beta\, p_k(x) \in \mathbb{R}^{S\times C}
$$

$$
p_k(z'_s = c \mid x) = (1-u)\,\mathrm{softmax}\big(\ell_k(x)_{s}\big)_c + \frac{u}{C}
$$

| 記号 | 意味 | 既定値 |
|---|---|---|
| $K$ | メンバーの数 | 5（`ensemble.size`） |
| $f_k$ | 学習する MLP。初期値だけがメンバーごとに違う | 2 層、幅 128 |
| $p_k$ | 学習しない固定のランダムな MLP（ランダムな事前関数 [Osband 2018]） | 無効（$\beta = 0$） |
| $\beta$ | 事前関数の大きさ | 0（`ensemble.prior_scale`。プリセット `rpf` で 10） |
| $u$ | 一様分布を混ぜる割合（unimix。DreamerV3 と同じ）。確率 0 を防ぎ、対数とエントロピーを有限に保つ | 0.01 |
| $S \times C$ | 潜在の形 | バンディットでは 8 × 8、既定は 32 × 32 |

K 個の MLP のパラメータを先頭の軸に積み重ね、`eqx.filter_vmap` 1 回で全員を計算する。ガウス潜在の場合は平均と標準偏差を出す（事前関数は平均にだけ足す）。

### 3.4 計器の学習

世界モデルの更新と同じ JIT の中で、世界モデルの損失に足して学習する（`agent.py` の `_aux_losses`）。

**教師**：実データの系列を世界モデルで推論した、次の時刻の**事後分布** $q(z_{t+1}\mid h_{t+1}, o_{t+1})$。

**損失**：事後分布に対する交差エントロピーを、メンバーと時刻で平均する。

$$
\mathcal L_{\text{ens}} = \frac{1}{|\mathcal B|}\sum_{(b,t)\in\mathcal B} \frac{1}{K}\sum_{k=1}^{K} \underbrace{\Big(-\sum_{s=1}^{S}\sum_{c=1}^{C} q(z'_s = c)\,\log p_k(z'_s = c\mid x_t)\Big)}_{\mathrm{CE}_k}
$$

- $\mathcal B$ はバッチ内の（系列、時刻）の組。エピソードの先頭（前の状態が無い時刻）は除く。
- 事後のサンプル 1 個に対する負の対数尤度の期待値と同じ最適解を持ち、分散が小さい。
- 入力と教師の勾配は止めている（`stop_gradient`）。世界モデル本体には影響しない。
- オプティマイザは世界モデルと共有（Adam、勾配のノルムの切り詰め）。重みの減衰（weight decay）は無い。損失の係数は `ensemble.loss_scale`（1.0）。

**ブートストラップ**（任意。`ensemble.bootstrap_keep` < 1）：遷移ごとに、各メンバーが確率 `bootstrap_keep` でその遷移を学習に使う。マスクはリプレイの通し番号から決まり、同じ遷移には毎回同じマスクが出る（[Osband 2018] の ensemble_buffer）。

$$
\mathcal L_{\text{ens}} = \frac{\sum_{(b,t)}\sum_k w_{btk}\,\mathrm{CE}_k}{\sum_{(b,t)}\sum_k w_{btk}},\qquad w_{btk}\sim\mathrm{Bernoulli}(\texttt{keep})\ \text{（遷移ごとに固定）}
$$

### 3.5 食い違いから情報利得を出す（`efe/param_ig.py`）

アンサンブルを、重みの事後分布の粗い近似とみなす。

$$
q(\phi) \approx \frac{1}{K}\sum_{k=1}^{K}\delta(\phi - \phi_k)
$$

2.4 節の BALD に入れると、次のようになる。

$$
\mathrm{IG}_{\text{param}}(x) = H\Big[\frac1K\sum_k p_k(z'\mid x)\Big] - \frac1K\sum_k H\big[p_k(z'\mid x)\big]
$$

右辺は「K 個の予測の平均の分からなさ」から「1 個ずつの予測の分からなさの平均」を引いたもの。全員が同じ予測をしていれば 0 になり、ばらばらなほど大きくなる。

$z'$ は $S$ 個の変数の組で、同時分布は $C^S$ 通りあるので、そのままでは計算できない。そこで推定器を選べるようにしている（設定 `efe.param_ig`）。

**(1) `bald_cat`（既定）：変数ごとに計算して足す**

$$
\mathrm{IG}_{\text{fact}} = \sum_{s=1}^{S}\left( H\Big[\frac1K\sum_k p_{k,s}\Big] - \frac1K\sum_k H[p_{k,s}] \right)
$$

閉じた形で、速い。**同時分布の BALD の上界**になる。以下で示す。

**前提**：メンバー $k$ の中では、$S$ 個の変数は独立である。

$$
p_k(z) = \prod_{s=1}^{S} p_{k,s}(z_s), \qquad \bar p(z) = \frac1K\sum_k p_k(z)\ (\text{混合分布}), \qquad \bar p_s = \frac1K \sum_k p_{k,s}
$$

比べるのは次の 2 つである。

| | 式 |
|---|---|
| 本来の BALD（同時分布） | $\mathrm{IG}_{\text{joint}} = H[\bar p] - \frac1K\sum_k H[p_k]$ |
| `bald_cat` | $\mathrm{IG}_{\text{fact}} = \sum_s \big( H[\bar p_s] - \frac1K\sum_k H[p_{k,s}] \big)$ |

**手順 0：$\bar p_s$ は混合分布の周辺分布である。** $\bar p(z)$ を $z_s$ 以外の変数について足すと、各 $p_k(z)$ は $p_{k,s}(z_s)$ になる。それを平均したものが $\bar p_s$ である。つまり `bald_cat` の第 1 項は、混合分布の**周辺エントロピーの和**である。

**手順 1：第 2 項（各メンバーの分からなさ）は等しい。** メンバーの中では変数が独立なので、同時エントロピーは各変数のエントロピーの和になる。

$$
H[p_k] = \sum_s H[p_{k,s}]
$$

**手順 2：第 1 項（混合分布の分からなさ）は、`bald_cat` の方が大きい。** エントロピーは次の性質（劣加法性）を持つ。

$$
H[Z_1, \dots, Z_S] \le \sum_s H[Z_s]
$$

2 変数なら、$H[Z_1, Z_2] = H[Z_1] + H[Z_2 \mid Z_1]$ であり、条件を付けるとエントロピーは増えない（$H[Z_2\mid Z_1] \le H[Z_2]$）ことから出る。等号は変数が独立のときだけ成り立つ。混合分布では、変数どうしは独立ではない。「どのメンバーが出したか」という隠れた共通の原因があるので、$z_1$ を見るとメンバーの見当がつき、$z_2$ も読めるようになる。

**結論**：2 つの式の差は、第 1 項の差だけになる。

$$
\mathrm{IG}_{\text{fact}} - \mathrm{IG}_{\text{joint}} = \sum_s H[\bar p_s] - H[\bar p] \;\ge\; 0
$$

この差は、混合分布の変数どうしの依存の強さ（全相関、total correlation）である。メンバーの番号を $\theta$ と書けば、$\mathrm{IG}_{\text{fact}} = \sum_s I(\theta; z_s)$、$\mathrm{IG}_{\text{joint}} = I(\theta; z_1, \dots, z_S)$ である。変数ごとに測って足すと、**どの変数からも分かる同じ「メンバーの番号」の情報を、何度も数えてしまう**。

**例**：$K = 2$、$S = 2$ 個の 2 値変数。メンバー 1 は必ず $(0, 0)$、メンバー 2 は必ず $(1, 1)$ を出す。

| 量 | 値 |
|---|---|
| 混合分布 | $(0,0)$ と $(1,1)$ が半々。$H[\bar p] = \log 2$ |
| 周辺分布 | どちらも 0 と 1 が半々。$\sum_s H[\bar p_s] = 2\log 2$ |
| 各メンバーのエントロピー | 0 |
| $\mathrm{IG}_{\text{joint}}$ / $\mathrm{IG}_{\text{fact}}$ | $\log 2$ / $2\log 2$ |

$z_1$ を見ればメンバーが分かり、$z_2$ からは新しいことは何も分からない。それでも `bald_cat` は 2 回数える。

**実用上の帰結**：$\theta$ は $K$ 通りしかないので、$\mathrm{IG}_{\text{joint}} \le H[\theta] = \log K$（$K = 5$ なら約 1.61 nats）である。`bald_cat` にはこの上限が無く、最大で $S\log K$ まで大きくなりうる。変数の数 $S$ が多いほど、過大になりうる。

この「点ごとの BALD を足すと、重複して数えて過大になる」ことは、能動学習でデータをまとめて選ぶ場面で BatchBALD（Kirsch ら 2019、references に無い）が指摘したことと同じである。BatchBALD の $b$ 個のデータ点のラベルが、ここでの $S$ 個の潜在変数に当たる。

**(2) `bald_cat_mc`：同時分布をモンテカルロで**

第 2 項は手順 1 のとおり厳密に計算し、第 1 項 $H[\bar p]$ だけをサンプルで推定する（`efe/param_ig.py` の `bald_categorical_mc`）。

1. メンバーを一様に選び、そのメンバーの分布から $z$ を引く。これで混合分布からのサンプル $z^{(m)}$ を $M$ 個（`efe.bald_samples`、既定 64）作る。
2. 各サンプルで $\log \bar p(z) = \mathrm{logsumexp}_k\!\big(\sum_s \log p_{k,s}(z_s)\big) - \log K$ を計算する。$K$ 個の和なので厳密に計算できる。
3. $H[\bar p] \approx -\frac1M \sum_m \log \bar p(z^{(m)})$。

$\log \bar p$ を厳密に計算しているので、$H[\bar p]$ の推定に偏りは無い。ただし $M$ 個のサンプルによるばらつきがあり、ごくまれに値がわずかに負になったり、$\log K$ を超えたりする。

**元の論文**：名前と実装はこのプロジェクト独自だが、考え方は BatchBALD（Kirsch ら 2019、references に無い）と同じである。

| BatchBALD | このモデル |
|---|---|
| $b$ 個のデータ点のラベル $y_1, \dots, y_b$ | $S$ 個の潜在変数 $z_1, \dots, z_S$ |
| 重みのサンプル（MC Dropout）ごとに、ラベルは独立 | メンバーごとに、変数は独立 |
| 点ごとの BALD の和（top-b）は重複して数える | `bald_cat` は上界（上の証明） |
| 同時エントロピーは、$b$ が小さいと全通りを数え、大きいとサンプルで推定する | `bald_cat_mc` はサンプルで推定する |

**(3) その他の推定器**（比較用）

| `efe.param_ig` | 式 | 潜在 | 元 | 備考 |
|---|---|---|---|---|
| `p2e` | $\frac1D\sum_d \mathrm{Var}_k[\mu_{k,d}]$（カテゴリでは確率の分散） | 両方 | [Sekar 2020] | 単位は nats ではない |
| `jrd` | Rényi 2 次の Jensen–Rényi ダイバージェンス（閉じた形） | ガウス | [Shyam 2019] | |
| `opax` | $\sum_d \log\!\big(1 + \sigma_{\text{epi},d}^2/\sigma_{\text{al},d}^2\big)$ | ガウス | [Sukhija 2023] | 情報利得の約 2 倍 |
| `mc_dropout` | Dropout 付きの 1 個のネットを K 回通し、上の式に入れる | 両方 | [Fountas 2020] の考え方 | 学習では減りにくい（3.7 節 (e)） |

### 3.6 期待自由エネルギーへの組み込み（`efe/core.py`）

行動列 $a_{0:T-1}$ の評価は、想像の 1 歩 `imagine_step` を $T$ 回繰り返して行う。

1. **パラメータの情報利得**：今の状態 $(h_t, z_t)$ と行動 $a_t$ を計器に入れて、$\mathrm{IG}_{\text{param},t}$ を出す。
2. 世界モデルの事前分布で $h_{t+1}$ と $p(z_{t+1}\mid h_{t+1})$ を作り、$z_{t+1}$ を 1 つ引く。
3. **実用項**：報酬ヘッドの平均 $\hat r_{t+1}$（報酬を選好の対数尤度とみなす）。
4. **状態の情報利得**：`efe_mode` で選んだ推定器（`kl_mc` など）。

1 本の行動列の期待自由エネルギーは、各時刻の項の重み付き和を時刻で足したもの。

$$
G(a_{0:T-1}) = \sum_{t=0}^{T-1} -\Big( w_{\text{prag}}\,\hat r_{t+1} + w_{\text{state}}\,\mathrm{IG}_{\text{state},t} + w_{\text{param}}\,\mathrm{IG}_{\text{param},t} \Big)
$$

| 重み | 設定 | 既定 |
|---|---|---|
| $w_{\text{prag}}$ | `pragmatic_weight` | 1.0 |
| $w_{\text{state}}$ | `epistemic_weight` | 1.0 |
| $w_{\text{param}}$ | `efe.param_weight` | 1.0（ただし `efe.param_ig` の既定は `none`） |

候補型の計画器（`planners/candidate.py`）は、候補の行動列ごとに $G$ を計算し、最小のもの（`argmin`）を選ぶか、$\mathrm{softmax}(-\gamma G)$ から引く（`planner.select: softmax`）。

**注意**：手順 1 の計器の入力 $z_t$ は、最初の時刻では実データの事後、2 歩目以降は世界モデルの事前から引いたものになる。一方、学習では常に事後を入力にしている。この入力の分布のずれも、食い違いに混ざる。

### 3.7 この推定が置いている仮定（理論上の位置づけ）

3.5 節の式が本当に $I(\theta; z'\mid x)$ になるには、いくつかの仮定が要る。今の実装がどの仮定を満たし、どれを満たしていないかを整理する。

#### (a) メンバーが事後分布からのサンプルであること ― **満たしていない**

BALD は、$\phi_k \sim p(\phi\mid\mathcal D)$ のときに情報利得の推定になる。[Osband 2018] の補題 3 は、線形ガウスのモデル $f_\theta(x) = x^\top\theta$ で、事後分布からのサンプルを**計算で作る方法**を示している。

$$
\tilde\theta \;=\; \arg\min_\theta\; \sum_{i=1}^{n}\big\|\tilde y_i - (f_{\theta_0} + f_\theta)(x_i)\big\|^2 + \frac{\sigma^2}{\lambda}\|\theta\|^2 \quad\text{（同論文の式 (5)）}
$$

$$
\tilde y_i \sim \mathcal N(y_i, \sigma^2)\ \text{（データにノイズを足す）},\qquad \theta_0 \sim \mathcal N(0, \lambda I)\ \text{（事前分布からのサンプル）}
$$

これは「ノイズを足したデータに合わせつつ、ランダムな事前関数 $f_{\theta_0}$ を足し、重みを正則化する」という手順である。必要な要素と、今の実装の対応は次のとおり。

| 要素 | 役割 | 今の実装 |
|---|---|---|
| データ項が **$n$ 個の和** | データが増えるほど、事前分布より効くようになる | バッチの**平均**。$n$ に依らない |
| 正則化（事前分布への引き戻し） | データが少ない所で、事前の散らばりを残す | **無い**（Adam のみ、weight decay も無い） |
| データのノイズ $\tilde y_i$、またはブートストラップ | $\sigma^2/n$ で縮むばらつきを作る | 既定では無い（`bootstrap_keep` で入る） |
| ランダムな事前関数 $f_{\theta_0}$ | データの無い所の散らばり | 既定では無い（`prior_scale` で入る） |

この 4 つがそろうと、同じ入力を $n$ 回見たときのメンバーの散らばりは $1/n$ で縮み、1.5 節の oracle と同じ振る舞いになる（線形ガウスの場合）。今の実装は「和」と「正則化」を欠くので、事前の散らばりとデータの釣り合いが $n$ によって変わらない。残る食い違いは、関数近似と最適化の誤差だけで決まる。

これは実験の結果と合う（[2026-12-09_param_ig_floor](../2026-12-09_param_ig_floor/README.md)）。

- 事前関数を入れると、回数で下がらない下限が残る（打ち消せない割合が約 44% で、回数によらない）
- 下限は $\beta^2$ に比例する
- ブートストラップ（＝データのノイズの役）を入れたときだけ、回数とともに下がる傾き（−0.4）が付いた

素のアンサンブル（初期値だけが違う）について、[Sekar 2020] は「初期値が違い、データを見る順番が違うので、見ていない入力では予測が食い違い、データを足すと一致していく」と説明している。これは経験則で、「どれだけ一致するか」が回数の関数になる保証は無い。

#### (b) 計器の重みが、世界モデルの重みの代わりになること ― 近似

測っているのは計器の重み $\phi$ の不確かさで、世界モデルの重み $\theta$ ではない。Plan2Explore [Sekar 2020] と同じ割り切りで、GRU の重みの不確かさ（$h$ が正しく作られているか）は入らない。

#### (c) 遷移 $B$ だけで十分なこと ― 近似

尤度 $A$（デコーダ）の不確かさは測っていない。[Fountas 2020] は観測の空間で測っており、$A$ と $B$ の両方を含む（4.2 節）。

#### (d) 予測の対象 $z'$ が固定された確率変数であること ― 満たしていない

$z'$ は学習中の世界モデルの潜在で、その意味は学習とともに変わる。計器の入力 $(h, z)$ も動き続ける。更新を 4 倍にすると下限が上がったのは、このためと考えている（[param_ig_floor](../2026-12-09_param_ig_floor/README.md) 3 章）。[Berger 2026] は、RSSM の潜在空間でのアンサンブルの食い違いは局所的な不確かさは捉えるが、長い想像のロールアウトでは、学習データの多い領域へ引き寄せられる（アトラクタ）ために、累積した誤差を反映しないと報告している。

#### (e) 偶然的な不確かさの扱い ― `bald_cat` は仮定しない

- 平均の分散だけを使う `p2e` は、**偶然的な分散が一定**であることを仮定している。[Sekar 2020] は「分散を固定しているので、条件付きエントロピーは状態や行動に依らない」と書いている。[Champion 2023] が紹介している Schneider ら（2022）の導出も、「遷移の分散がパラメータに依らない」ことを仮定している。
- `bald_cat` と `jrd` は、各メンバーが予測分布を丸ごと出し、偶然的な不確かさ $\frac1K\sum_k H[p_k]$ を入力ごとに引くので、この仮定は要らない。
- MC Dropout については、[Osband 2018] の補題 1 が「Dropout の分布はデータを何倍に複製しても変わらない」ことを示している。データが増えても不確かさが縮む保証が無い。

#### (f) 変数ごとの計算 ― 上界

`bald_cat` は同時分布の BALD の上界（3.5 節）。差は混合分布の変数どうしの依存（全相関）で、本来の値は $\log K$ 以下なのに、`bald_cat` は最大 $S \log K$ まで大きくなりうる。厳密に近い値が要るときは `bald_cat_mc` を使う。

### 3.8 ここまでの実験で分かっていること（2026-12-09 時点）

数値は、バンディット・腕ごとに回数を決めたデータ・seed 3 本で、開始状態などでの `bald_cat`。

| 設定 | 0 回 | 5 回 | 300 回 | 傾き | 出典 |
|---|---|---|---|---|---|
| oracle | 0.80 | 0.087 | 0.0017 | −0.97 | 1.5 節 |
| 素のアンサンブル | 0.0018 | 0.00037 | 0.00017 | −0.18 | [param_ig_floor](../2026-12-09_param_ig_floor/README.md) 5 章 |
| ＋事前関数（β = 10） | 0.22 | 0.015 | 0.011 | −0.08 | 同上 |
| ＋事前関数、入力 $[h, a]$ | 0.41 | 0.028 | 0.016 | −0.13 | 同上 |

- 向き（試していない腕ほど大きい）は正しい。順位相関は −0.93〜−1.00。
- 回数に対する下がり方（傾き）が oracle と合っていない。値の大きさは、観測の変数（$z'$ と報酬）も事前分布も違うので、oracle と合わなくても誤りとは言えない（1.6 節）。
- 行動の実験では、どの設定でもパラメータの項が行動を良くしなかった（[2026-12-08_summary](../2026-12-08_summary/README.md) 主張 7）。

---

## 4. 既存研究での提案

### 4.1 テーブル型の能動的推論

| 研究 | パラメータの表し方 | 情報利得の計算 |
|---|---|---|
| [Friston 2025] | 尤度 $A$（と遷移 $B$）の各列に Dirichlet 分布 | $\mathbb{E}[D_{\mathrm{KL}}[Q(A\mid s,o)\,\|\,Q(A\mid s)]]$。カウントから閉じた形（2.3 節の $W$） |
| [Heins 2025]（AXIOM） | 混合モデルの各成分に共役な事前分布（Dirichlet、正規逆 Wishart） | 報酬混合モデルの Dirichlet のカウントから $D_{\mathrm{KL}}[q(\alpha\mid O,\pi)\,\|\,q(\alpha)]$ |

- 共役な事前分布を使うので、データを見るたびの事後の更新が「カウントを足す」だけで済む。情報利得は回数に対して正しく縮む。
- [Heins 2025] は、情報利得の項を入れると早く報酬を得られるゲームがある一方で、「情報は多いが報酬が負の状態」に行ってしまい、報酬の伸びが遅くなるゲームもあったと報告している。クラスタを早めに統合（ベイズモデル縮約）すると、情報利得が割り引かれて探索が減ることもある。

### 4.2 深層の能動的推論

#### [Tschantz 2019] Scaling active inference ― ベイズニューラルネット

- 遷移のネットの重み $\theta$ を確率変数として扱い、近似事後分布 $q(\theta)$（ガウス）を変分推論で学習する。事前分布は標準ガウスで、「学習の正則化として働く」。
- 計画では、$\theta$ を $B$ 個、状態を $J$ 個サンプルして、粒子でロールアウトする。
- パラメータの情報利得は
  $$
  H[q(s_\tau\mid\pi)] - \mathbb{E}_{q(\theta)}H[q(s_\tau\mid\pi,\theta)]
  $$
  で、状態についての BALD と同じ形。エントロピーは**最近傍推定**（サンプル間の距離から推定する方法）で計算している。
- ベイズ的驚き（事後の更新前後の KL）として計算する方法もあるが、「候補ごと・時刻ごとの架空の更新が重い」としている。
- 実装：reference_codes の Scaling-Active-Inference はこの論文とは別の実装で、パラメータの項を持たない（KL による状態の項だけ）。

#### [Fountas 2020] ― MC Dropout、観測の空間で測る

- EFE を 3 項（同論文の式 (7)）に分け、計算できる形（式 (8)）に書き直している。パラメータの項は
  $$
  \text{(8c)}\quad \mathbb{E}_{Q(\theta)Q(s\mid\theta)}\, H(o\mid s,\theta) - \mathbb{E}_{Q(s)}\,H(o\mid s)
  $$
  で、$-I(\theta;\, o\mid s)$ にあたる（$G$ に足すので、情報利得が大きいほど $G$ が小さくなる）。
- $\theta$ のサンプルは MC Dropout（Gal & Ghahramani 2016。references に無い）で作る。遷移ネットにもデコーダにも Dropout（率 0.5）が入っていて、計画中も効かせる。
- 測っている空間は**観測 $o$**（画素ごとのベルヌーイ）なので、遷移 $B$ と尤度 $A$ の両方の不確かさを含む。
- コードとの関係（reference_codes の `src/torchmodel.py:285-296`）：コードの $H(o\mid s)$ は、「θ を固定して $s$ だけ引いたときの、予測のエントロピーの平均」で計算されている。混合分布のエントロピー（式の意味どおりの BALD）ではない。[Champion 2023] は、この論文のコードを詳しく調べ、同じサンプルを別の分布のパラメータとして使い回していること、EFE の式の符号がコードで 1 か所逆になっていることなどを指摘している（同論文の付録）。
- [Champion 2023] はさらに、dSprites 環境では情報利得を報酬に 1% 足しただけでも課題を解けなくなったと報告している。

#### [Yeganeh 2025] ― MC Dropout（Fountas 型）

- EFE の 3 項（同論文の式 (4)）のうち、パラメータの項（4c）を「新しい観測で得られる、モデルのパラメータについての期待情報利得」とする。
- [Fountas 2020] にならって、祖先サンプリングと Dropout で予測を作り、エントロピーを計算する。

#### [Nguyen 2024]（R-AIF）― アンサンブル

- 方策の学習に使う認識的な信号の 1 つとして、パラメータの不確かさ（同論文の式 (7b)）を使う。「Plan2Explore などと同じく、ニューラルネットのアンサンブルで情報利得を計算する」。

#### [Mazzaglia 2022b] サーベイ ― 位置づけ

- EFE を「状態の情報利得 ＋ パラメータの情報利得 ＋ 外的価値」（式 (4)）、または「曖昧さ ＋ リスク − パラメータの情報利得」（式 (5)(6)）と書く。どちらの形でもパラメータの項は残る。
- パラメータの情報利得を「パラメータと状態の相互情報量」と説明している。

#### [Champion 2023] ― 深層能動的推論の検証

- 2.4 節の不整合（$\theta$ が確率変数かただの重みか）を指摘している。
- [Fountas 2020] のコードの近似のずれを詳しく示している。
- Schneider ら（2022）が情報利得の項から EFE を導いたときの仮定を整理している。尤度がデルタ分布であること、遷移の分散が $\theta$ に依らないこと、など（同論文 2.9 節）。

#### パラメータの項を持たない深層の能動的推論

| 研究 | 認識的な項 |
|---|---|
| [Mazzaglia 2021]（Contrastive AIF） | KL(事後‖事前) を正規化して足す（状態の項だけ） |
| [Fujii 2026]（DAIf） | 想像した観測から作った事後と事前の比較（状態の項だけ） |
| [Yokozawa 2025] | 状態の認識的価値と外的価値の 2 項 |
| [Kim 2025]（Self-Prior） | 自己の事前分布に基づく内発的な動機。外部の情報利得を足さない条件でも行動が生まれることを示す |

### 4.3 探索の強化学習（モデルベース）

能動的推論ではないが、パラメータの情報利得を近似する方法の大部分はここから来ている。

#### [Shyam 2019]（MAX）― ブートストラップのアンサンブルと JSD

- 遷移 $T$ についての情報利得 $\mathrm{IG}(s,a,s') = D_{\mathrm{KL}}[P(T\mid\phi)\,\|\,P(T)]$ の期待値が、次の量に等しいことを示した（同論文の式 (5)、付録 B）。
  $$
  u(s,a) = \mathrm{JSD}\big\{P(S\mid s,a,t) \mid t\sim P(T)\big\}
  $$
  JSD（Jensen–Shannon ダイバージェンス）は、BALD と同じ「混合のエントロピー − エントロピーの平均」である。
- $P(T)$ を「履歴の別々の部分集合で独立に学習したモデルのアンサンブル」（ブートストラップ）で近似する。
- 連続の状態では JSD が計算できないので、Rényi 2 次エントロピーを使った Jensen–Rényi ダイバージェンス（閉じた形）にする。このモデルの `jrd`。
- 実装（reference_codes の MAX）：探索中、25 歩ごとにアンサンブルを作り直して一から学習する。入力は正規化した生の状態。

#### [Sekar 2020]（Plan2Explore）― 予測の分散

- 世界モデルの状態から次の観測の**埋め込み**を当てる 1 歩のモデルを K 個（既定 5）持ち、平均の分散を内的報酬にする。
  $$
  D(s_t, a_t) = \frac{1}{K-1}\sum_k\big(\mu(w_k, s_t, a_t) - \bar\mu\big)^2
  $$
- 正当化（同論文 3.2 節）：各メンバーを分散固定のガウス $\mathcal N(\mu(w_k,\cdot), \sigma^2)$、アンサンブルを点質量の混合 $p(w) = \frac1K\sum_k\delta(w - w_k)$ とみなす。すると情報利得 $I(h_{t+1}; w\mid s_t, a_t)$ の第 2 項（条件付きエントロピー）は定数になり、第 1 項（混合のエントロピー）を最大にすることは、平均どうしを離すことになる。混合のエントロピーは閉じた形で書けないので、平均の分散で代用する。
- 「分散が一定でない環境でも、平均の予測についての情報利得を測る」と注記している。
- 実装（reference_codes の plan2explore）：入力は GRU の決定的な状態 $h$ と行動だけ（`ensemble_model_type=1`）で、$z$ は入れない。バッチの中で復元抽出のブートストラップをする。

#### [Pathak 2019] ― 予測の分散（モデルフリー）

- 順方向モデルのアンサンブルの予測の分散を、内的報酬にする。「データを集めると、アンサンブルの予測が平均に収束し、分散が減る」。
- 確率的な遷移でも、ノイズのように見える所に引き寄せられにくいことを示した。

#### [Sukhija 2023]（OPAX）― 較正した認識的不確かさ

- 観測ノイズがガウス $\mathcal N(0, \sigma^2)$ のとき、情報利得が認識的不確かさの和で上から抑えられることを示した（同論文の補題 1）。
  $$
  I(f^*_{\tau^\pi};\, y_{\tau^\pi}\mid\mathcal D_{1:n-1}) \le \frac12\sum_{t=0}^{T-1}\sum_{j=1}^{d_x}\log\!\left(1 + \frac{\sigma^2_{n-1,j}(z_t)}{\sigma^2}\right)
  $$
  このモデルの `opax`（の 2 倍）にあたる。
- モデルが**較正されている**（真の関数が、信頼区間 $\mu \pm \beta\sigma$ に高い確率で入る）ことを仮定する（同論文の仮定 1）。実装では、検証データで認識的な標準偏差の倍率 $\alpha$ を決める。
- 理論として、データが増えると認識的不確かさが 0 に収束することを示している（ガウス過程などの関数クラスで）。

#### [Plou 2026] ― Laplace 近似・MC Dropout・アンサンブルの比較

- ロボット操作の能動的なモデル学習で、深層アンサンブル、MC Dropout、Laplace 近似を比べた。Laplace 近似と MC Dropout は、アンサンブルと同程度の性能で、学習時間とメモリがずっと少ないと報告している。
- 探索の効用は、予測分布の（相対）シャノンエントロピーに基づく。実装（reference_codes の BayesianActiveExploration）では、認識的な分散だけのガウスのエントロピーを、シグモイドで抑えて使う。
- Laplace 近似は、学習した重み（MAP）の周りで、重みの事後分布をガウス $\mathcal N(\theta_{\text{MAP}}, H^{-1})$ で近似する（$H$ は損失のヘッセ行列）。$H$ はデータの数とともに大きくなるので、不確かさはデータとともに縮む。

#### [Osband 2018] ― ランダムな事前関数

- アンサンブルの各メンバーに、学習しない固定のランダムな関数を足す（3.7 節 (a) の式 (5)）。データの無い所で食い違いを保つ。
- 補題 1：MC Dropout の分布はデータの重複に依らない（データが増えても縮まない）。
- 補題 3：線形ガウスでは、「ノイズを足したデータ ＋ ランダムな事前関数 ＋ 正則化」で、正確な事後サンプルが作れる。
- アルゴリズム 1：各メンバーが、ノイズを足したデータまたはブートストラップしたデータで学習する。

#### [Mazzaglia 2022a]（LBS）― パラメータではなく潜在での驚き

- パラメータ空間でのベイズ的驚き $I(\theta; s_{t+1}\mid s_t, a_t)$ は、重みの分布の更新が要って重い、またはアンサンブルを何個も学習しなければならない、と指摘する。
- 代わりに、潜在変数 $z_{t+1}$ を挟んだ遷移モデルを作り、潜在空間でのベイズ的驚き（事後と事前の KL）を内的報酬にする。確率的な遷移でも、パラメータ空間の方法より詳しく探索し、計算も軽いと報告している。
- このモデルの `latent_kl`（状態の情報利得の推定器の 1 つ）。

#### [Berger 2026] ― 潜在の世界モデルでの限界

- RSSM の外に 1 歩先のアンサンブル（K = 5）を置き、食い違いを測った（Plan2Explore と同じ作り）。
- 食い違いは**局所的な**不確かさは捉える。しかし長い想像のロールアウトでは、潜在の遷移が学習データの多い領域へ引き寄せられ（アトラクタ）、真の環境から離れていくのに食い違いは小さくなる。
- 結論：固有感覚の状態（生の状態）で確立したアンサンブルの不確かさ推定は、潜在の世界モデルにはそのまま移せない。

#### その他（参考）

[深層調査] は、深層能動的推論と世界モデルでの情報利得の近似を整理したサーベイ（このプロジェクト用に作成したもの）。パラメータ側について、アンサンブル＋BALD の変形（分散固定、モーメントマッチング、Rényi エントロピー、離散の JSD）が事実上の標準になっていること、Laplace 近似、Amortized SVGD、Epistemic Neural Networks、Evidential Deep Learning などへ広がっていることをまとめている。一次資料ではないので、個々の主張は原論文で確かめて使う。

### 4.4 比較表

| 研究 | $\theta$ の分布の表し方 | 何についての情報利得か | 値の出し方 | データ量に対して正しく縮む仕組み |
|---|---|---|---|---|
| [Friston 2025]、[Heins 2025] | Dirichlet（共役） | 尤度 $A$ など | 閉じた形 | あり（カウント） |
| [Tschantz 2019] | 変分ベイズ（ガウス） | 遷移の次の状態 $s$ | 混合のエントロピー − 平均のエントロピー（最近傍推定） | 変分事後と事前分布の正則化 |
| [Fountas 2020]、[Yeganeh 2025] | MC Dropout | 観測 $o$（$A$ と $B$） | エントロピーの平均の差 | 弱い（[Osband 2018] 補題 1） |
| [Nguyen 2024] | アンサンブル | 状態 | 情報利得 | 明記なし |
| [Shyam 2019] MAX | ブートストラップのアンサンブル | 次の状態 | JSD / JRD | ブートストラップ、定期的な作り直し |
| [Sekar 2020] Plan2Explore | アンサンブル（＋ブートストラップ） | 次の観測の埋め込み | 平均の分散（分散固定を仮定） | 経験則 |
| [Pathak 2019] | アンサンブル | 次の状態の特徴 | 平均の分散 | 経験則 |
| [Sukhija 2023] OPAX | 確率的アンサンブル（較正） | 次の状態 | $\sum\log(1+\sigma_{\text{epi}}^2/\sigma^2)$ | 較正の倍率 |
| [Plou 2026] | アンサンブル / MC Dropout / Laplace | 状態の差分 | 認識的分散のエントロピー | Laplace はヘッセ行列で縮む |
| [Osband 2018] | アンサンブル＋ランダムな事前関数 | （価値関数） | （Thompson サンプリング） | ノイズ＋事前関数＋正則化（線形で厳密） |
| **このモデル** | アンサンブル（＋事前関数、＋ブートストラップを選べる） | 次の潜在 $z'$（遷移 $B$） | BALD（変数ごと） | **無い**（3.7 節 (a)） |

---

## 5. このモデルと既存研究の対応と違い

### 5.1 どの研究に近いか

- 計器の作り（RSSM の外に 1 歩先のアンサンブルを置く）は **Plan2Explore** [Sekar 2020] と同じ。
- 値の出し方（BALD、偶然的な不確かさを引く）は **MAX** [Shyam 2019] の考え方を、カテゴリ潜在にそのまま当てはめたもの。カテゴリなら JSD が閉じた形で書ける（変数ごと）。
- EFE への組み込み方（3 項の重み付き和）は、**深層の能動的推論** [Tschantz 2019]、[Fountas 2020] と同じ形。

### 5.2 違い

| 観点 | このモデル | 既存研究 |
|---|---|---|
| 予測の対象 | 次の事後の潜在 $z'$（カテゴリ） | 生の次の状態（MAX、OPAX、Plou）、観測の埋め込み（Plan2Explore）、観測（Fountas） |
| 計器の入力 | $[h, z, a]$（既定）または $[h, a]$ | 生の状態（MAX、OPAX）、$[h, a]$（Plan2Explore） |
| 縮む仕組み | なし（3.7 節 (a)） | カウント（テーブル型）、変分事後（Tschantz）、ブートストラップと作り直し（MAX）、較正（OPAX）、ヘッセ行列（Laplace） |
| 測るパラメータ | 遷移 $B$ の代理だけ | $A$ と $B$ の両方（Fountas）など |

### 5.3 整理して見えること

1. **既存の深層の方法で、「データ量に対して正しく縮む」ことを確かめたものは少ない。** 正しく縮むことが保証されているのは、テーブル型（共役な事前分布）、変分ベイズ・Laplace 近似のように事前分布とデータの釣り合いを明示的に持つもの、そして線形の場合の [Osband 2018] だけである。
2. **このモデルの「回数で下がらない下限」は、アンサンブルという仕組みより、事後サンプルになる学習（和の損失、正則化、データのノイズ）をしていないことから来ている**と考えられる（3.7 節 (a)）。
3. **潜在空間で測ることには、固有の難しさがある**（[Berger 2026]、3.7 節 (d)）。予測の対象も入力も、学習中に動き続ける。

---

## 付録 A：用語集

| 用語 | 意味 |
|---|---|
| 期待自由エネルギー（EFE） | 行動列の評価値。小さいほど良い。実用項と情報利得の項から成る |
| 状態の情報利得（salience） | 観測で、隠れ状態についての分からなさがどれだけ減るか |
| パラメータの情報利得（novelty） | 観測で、モデルのパラメータについての分からなさがどれだけ減るか |
| 認識的な不確かさ | 知識が足りないための不確かさ。データで減る |
| 偶然的な不確かさ | 世界そのもののランダムさ。データでは減らない |
| BALD | 「混合のエントロピー − エントロピーの平均」で相互情報量を出す式 |
| JSD | Jensen–Shannon ダイバージェンス。分布の集まりの食い違い。BALD と同じ形 |
| アンサンブル | 同じ問題を学習した複数のネット。食い違いを不確かさとして使う |
| ブートストラップ | メンバーごとに、データを部分的に選び直して学習させること |
| ランダムな事前関数 | 各メンバーに足す、学習しない固定のランダムなネット |
| MC Dropout | Dropout を推論時にも効かせ、何回も通して予測のばらつきを見る方法 |
| Laplace 近似 | 学習した重みの周りで、重みの事後分布をガウスで近似する方法 |
| 平均場近似 | 同時分布を、変数ごとの分布の積で近似すること |
| 共役な事前分布 | 事後分布が事前分布と同じ形になる組み合わせ（Dirichlet とカテゴリ、ガウスとガウスなど） |
| 計器 | このモデルで、パラメータの情報利得を測るためだけに置いたアンサンブル（`EnsembleHead`） |
| oracle | 正解の情報利得（1.5 節の式）を計算して行動するエージェント。検証の基準 |
| unimix | カテゴリ分布に一様分布を少し混ぜること（DreamerV3） |

## 付録 B：参考文献

`references/model/` にある論文（このファイルからの相対パス）。

| 略称 | 論文 | ファイル |
|---|---|---|
| [Friston 2025] | Friston, Da Costa, Tschantz, Heins, Buckley, Verbelen, Parr. *Active inference and artificial reasoning.* | [PDF](<../../../../references/model/active_inference/Friston et al. - Active inference and artificial reasoning.pdf>) |
| [Heins 2025] | Heins et al. *AXIOM: Learning to Play Games in Minutes with Expanding Object-Centric Models.* 2025 | [PDF](<../../../../references/model/active_inference/Heins et al. - 2025 - AXIOM Learning to Play Games in Minutes with Expanding Object-Centric Models.pdf>) |
| [Tschantz 2019] | Tschantz, Baltieri, Seth, Buckley. *Scaling active inference.* arXiv:1911.10601, 2019 | [PDF](<../../../../references/model/active_inference/Tschantz et al. - 2019 - Scaling active inference.pdf>) |
| [Fountas 2020] | Fountas, Sajid, Mediano, Friston. *Deep active inference agents using Monte-Carlo methods.* NeurIPS 2020 | [PDF](<../../../../references/model/active_inference/Fountas et al. - Deep active inference agents using Monte-Carlo methods.pdf>) |
| [Champion 2023] | Champion et al. *Deconstructing deep active inference.* 2023 | [PDF](<../../../../references/model/active_inference/Champion et al. - 2023 - Deconstructing deep active inference.pdf>) |
| [Mazzaglia 2021] | Mazzaglia, Verbelen, Dhoedt. *Contrastive Active Inference.* NeurIPS 2021 | [PDF](<../../../../references/model/active_inference/Mazzaglia et al. - 2021 - Contrastive Active Inference.pdf>) |
| [Mazzaglia 2022a] | Mazzaglia, Çatal, Verbelen, Dhoedt. *Curiosity-Driven Exploration via Latent Bayesian Surprise.* AAAI 2022 | [PDF](<../../../../references/model/active_inference/Mazzaglia et al. - 2022 - Curiosity-Driven Exploration via Latent Bayesian Surprise.pdf>) |
| [Mazzaglia 2022b] | Mazzaglia, Verbelen, Çatal, Dhoedt. *The Free Energy Principle for Perception and Action: A Deep Learning Perspective.* Entropy 2022 | [PDF](<../../../../references/model/active_inference/Mazzaglia et al. - 2022 - The Free Energy Principle for Perception and Action A Deep Learning Perspective.pdf>) |
| [Nguyen 2024] | Nguyen et al. *R-AIF: Solving Sparse-Reward Robotic Tasks from Pixels with Active Inference and World Models.* 2024 | [PDF](<../../../../references/model/active_inference/Nguyen et al. - 2024 - R-AIF Solving Sparse-Reward Robotic Tasks from Pixels with Active Inference and World Models.pdf>) |
| [Yeganeh 2025] | Yeganeh et al. *Deep Active Inference Agents for Delayed and Long-Horizon Environments.* 2025 | [PDF](<../../../../references/model/active_inference/Yeganeh et al. - 2025 - Deep Active Inference Agents for Delayed and Long-Horizon Environments.pdf>) |
| [Yokozawa 2025] | Yokozawa et al. *Deep Active Inference with Diffusion Policy and Multiple Timescale World Model for Real-World Exploration and Navigation.* 2025 | [PDF](<../../../../references/model/active_inference/Yokozawa et al. - 2025 - Deep Active Inference with Diffusion Policy and Multiple Timescale World Model for Real-World Explor.pdf>) |
| [Kim 2025] | Kim et al. *Emergence of Goal-Directed Behaviors via Active Inference with Self-Prior.* 2025 | [PDF](<../../../../references/model/active_inference/Kim et al. - 2025 - Emergence of Goal-Directed Behaviors via Active Inference with Self-Prior.pdf>) |
| [Fujii 2026] | Fujii, Murata. *Real-World Robot Control by Deep Active Inference With a Temporally Hierarchical World Model.* IEEE RA-L 2025 | [PDF](<../../../../references/model/active_inference/Fujii と Murata - 2026 - Real-World Robot Control by Deep Active Inference With a Temporally Hierarchical World Model.pdf>) |
| [Shyam 2019] | Shyam, Jaśkowski, Gomez. *Model-Based Active Exploration.* ICML 2019 | [PDF](<../../../../references/model/active_inference/Shyam et al. - 2019 - Model-Based Active Exploration.pdf>) |
| [Sekar 2020] | Sekar, Rybkin, Daniilidis, Abbeel, Hafner, Pathak. *Planning to Explore via Self-Supervised World Models.* ICML 2020 | [PDF](<../../../../references/model/active_inference/Sekar et al. - 2020 - Planning to Explore via Self-Supervised World Models.pdf>) |
| [Pathak 2019] | Pathak, Gandhi, Gupta. *Self-Supervised Exploration via Disagreement.* ICML 2019 | [PDF](<../../../../references/model/active_inference/Pathak et al. - 2019 - Self-Supervised Exploration via Disagreement.pdf>) |
| [Sukhija 2023] | Sukhija, Treven, Sancaktar, Blaes, Coros, Krause. *Optimistic Active Exploration of Dynamical Systems.* NeurIPS 2023 | [PDF](<../../../../references/model/active_inference/Sukhija et al. - 2023 - Optimistic Active Exploration of Dynamical Systems.pdf>) |
| [Plou 2026] | Plou, Murillo, Martinez-Cantin. *Active Exploration in Bayesian Model-based Reinforcement Learning for Robot Manipulation.* 2026 | [PDF](<../../../../references/model/active_inference/Plou et al. - 2026 - Active Exploration in Bayesian Model-based Reinforcement Learning for Robot Manipulation.pdf>) |
| [Osband 2018] | Osband, Aslanides, Cassirer. *Randomized Prior Functions for Deep Reinforcement Learning.* NeurIPS 2018 | [PDF](<../../../../references/model/active_inference/Osband et al. - 2018 - Randomized Prior Functions for Deep Reinforcement Learning.pdf>) |
| [Berger 2026] | Berger, Frauenknecht, Trimpe, Leibe. *Biased Dreams: Limitations to Epistemic Uncertainty Quantification in Latent Dynamics Models.* RLJ 2026 | [PDF](<../../../../references/model/active_inference/Berger et al. - 2026 - Biased Dreams Limitations to Epistemic Uncertainty Quantification in Latent Dynamics Models.pdf>) |
| [深層調査] | 深層能動的推論と世界モデルにおける情報利得の近似・実装サーベイ | [PDF](<../../../../references/model/active_inference/深層能動的推論の情報利得実装調査.pdf>) |
| [Hafner 2024] | Hafner, Pasukonis, Ba, Lillicrap. *Mastering Diverse Domains through World Models.*（DreamerV3） | [PDF](<../../../../references/model/basic_world_model/Hafner et al. - 2024 - Mastering Diverse Domains through World Models.pdf>) |

`references/` に無い論文（本文で名前だけ出したもの）：

- Houlsby, Huszár, Ghahramani, Lengyel. *Bayesian Active Learning for Classification and Preference Learning.* 2011（BALD）
- Kirsch, van Amersfoort, Gal. *BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning.* NeurIPS 2019（同時分布の BALD。`bald_cat_mc` の考え方）
- Gal, Ghahramani. *Dropout as a Bayesian Approximation.* ICML 2016（MC Dropout）
- Houthooft et al. *VIME: Variational Information Maximizing Exploration.* NeurIPS 2016
- Lindley. *On a Measure of the Information Provided by an Experiment.* 1956
- MacKay. *Information-Based Objective Functions for Active Data Selection.* 1992
- Riquelme, Tucker, Snoek. *Deep Bayesian Bandits Showdown.* ICLR 2018（neural-linear）
- Schneider et al. 2022（[Champion 2023] 2.9 節で紹介されているロボット操作の能動的探索）
