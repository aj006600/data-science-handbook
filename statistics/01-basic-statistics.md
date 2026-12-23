# 基本統計知識

## 速記

- **OLS 公式**： $\hat\beta = (X^\top X)^{-1} X^\top y$ 。迴歸的六大假設中，前五個成立時 OLS 是 BLUE（Gauss–Markov 定理）。
- **該用哪個檢定**：比 2 組平均用 **t-test**；比 3 組以上的平均用 **ANOVA**（ $F = MSB / MSW$ ）；比類別變數的出現頻率用 **卡方檢定**。
- 兩獨立樣本比平均時，預設用 **Welch t-test**，不必先跑 Levene 再決定。
- **卡方三種檢定**（適合度 / 同質性 / 獨立性）的公式都是 $\sum (O-E)^2 / E$ ，只差在假設和抽樣設計。
- **PCA** 就是對共變異數矩陣做特徵分解，推導會用到 Lagrange multiplier。

---

## 一、線性迴歸（Linear Regression）

### 1. OLS 推導

模型： $y = X\beta + \varepsilon$ ，目標是最小化殘差平方和：

```math
\min_\beta \; \lVert y - X\beta \rVert^2
```

對 $\beta$ 微分並令其為 0：

```math
-2X^\top (y - X\beta) = 0 \;\Rightarrow\; X^\top X \beta = X^\top y \;\Rightarrow\; \hat\beta = (X^\top X)^{-1} X^\top y
```

- $X^\top X$ 必須可逆，也就是不能有完全共線性。
- 簡單迴歸（單一 $x$ ）的版本：

```math
\hat\beta_1 = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2}, \qquad \hat\beta_0 = \bar y - \hat\beta_1 \bar x
```

### 2. 六大假設

| # | 假設 | 白話 | 違反時會怎樣 | 怎麼檢查 |
|---|---|---|---|---|
| 1 | 線性（對參數線性） | $y$ 和 $X$ 的關係可以用線性組合表示 | 係數有偏誤 | 殘差 vs. 預測值圖 |
| 2 | 隨機抽樣 / 觀測值獨立 | 樣本之間互不影響 | 標準誤低估，檢定失準 | Durbin–Watson（時間序列） |
| 3 | 無完全共線性 | 自變數之間不能完全線性相關 | 完全共線：無解。高度共線：係數變異大、正負號亂跳 | VIF（> 10 要注意） |
| 4 | 外生性 $E[\varepsilon \mid X]=0$ | 誤差和 $X$ 無關 | 係數有偏（例如遺漏變數偏誤） | 主要靠理論與領域知識 |
| 5 | 同質變異 $Var(\varepsilon \mid X)=\sigma^2$ | 誤差的變異數固定 | 係數仍不偏，但標準誤錯，要改用 robust SE | 殘差圖、Breusch–Pagan |
| 6 | 誤差常態 | $\varepsilon \sim N(0, \sigma^2)$ | 小樣本時 t / F 檢定不準；大樣本可以靠 CLT | Q-Q plot、Shapiro–Wilk |

> [!NOTE]
> 假設 1–5 成立時，OLS 是 **BLUE**（Best Linear Unbiased Estimator）。假設 6 只在「小樣本做推論」時才需要。

### 3. 怎麼評估迴歸模型

見 [常見統計問題 §四](02-interview-questions.md#四迴歸分析的基本概念常見)：包含 $R^2$ 、adjusted $R^2$ 、t-test / F-test、殘差分析與正規化。

> 參考：[線性回歸 (Linear Regression)](https://chih-sheng-huang821.medium.com/%E7%B7%9A%E6%80%A7%E5%9B%9E%E6%AD%B8-linear-regression-3a271a7453e)

---

## 二、假設檢定

流程：設定 $H_0 / H_1$ → 決定顯著水準 $\alpha$ → 計算檢定統計量 → 得到 p-value → 判斷是否拒絕 $H_0$ 。

p-value、型一 / 型二錯誤、檢定力的定義，見 [常見統計問題 §一](02-interview-questions.md#一假設檢定的基本概念常見)。

### 1. t-test：比較平均數（1 或 2 組）

| 類型 | 情境 | 統計量 | 自由度 |
|---|---|---|---|
| 單一樣本 | 樣本平均是否等於某個值 $\mu_0$ | $t = \dfrac{\bar x - \mu_0}{s / \sqrt n}$ | $n-1$ |
| 獨立樣本（Student） | 兩組不同樣本的平均是否不同，且假設變異數相等 | $t = \dfrac{\bar x_1 - \bar x_2}{s_p \sqrt{1/n_1 + 1/n_2}}$ | $n_1+n_2-2$ |
| 獨立樣本（Welch） | 同上，但不假設變異數相等 | $t = \dfrac{\bar x_1 - \bar x_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}$ | Welch–Satterthwaite 公式 |
| 成對樣本 | 同一組人的前測 vs. 後測 | $t = \dfrac{\bar d}{s_d / \sqrt n}$ ，其中 $d_i$ 為差值 | $n-1$ |

其中合併變異數 $s_p^2 = \dfrac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}$ 。

- 例：A、B 兩班成績是否有差異 → 獨立樣本；同一批學生上課前後的成績 → 成對樣本。
- 前提假設：觀測值獨立、近似常態（或樣本夠大）；Student 版另外要求兩組變異數相等。

> [!WARNING]
> **「同質性檢定」（Levene test）檢查的是兩組的「變異數」是否相等**，不是檢查兩班學生的「基礎、程度」是否相同。舊筆記把它解釋成後者，是錯的。
>
> 實務上直接用 **Welch t-test** 就好。「先跑 Levene，再決定用哪種 t-test」這種兩階段做法反而會影響型一錯誤率。

### 2. ANOVA（變異數分析）：比較 3 組以上的平均數

- **情境**：檢定 A、B、C 三個班級的考試成績是否有顯著差異。
- **為什麼不兩兩做 t-test**：做多次檢定會累積型一錯誤（見 [事後檢定](02-interview-questions.md#3-困難五個選項各-1000-個樣本怎麼分析哪個最好為什麼要做事後檢定)）。
- **假設**： $H_0: \mu_1 = \mu_2 = \dots = \mu_k$ ； $H_1$ ：至少有一組不同。

**變異拆解**（ $k$ 組，總樣本數 $N$ ，第 $i$ 組有 $n_i$ 個樣本）：

```math
\underbrace{\sum_{i}\sum_{j}(x_{ij}-\bar x)^2}_{SST\ \text{總變異}}
= \underbrace{\sum_{i} n_i(\bar x_i-\bar x)^2}_{SSB\ \text{組間變異}}
+ \underbrace{\sum_{i}\sum_{j}(x_{ij}-\bar x_i)^2}_{SSW\ \text{組內變異}}
```

**檢定統計量**：

```math
F = \frac{MSB}{MSW} = \frac{SSB/(k-1)}{SSW/(N-k)} \sim F(k-1,\; N-k)
```

| 來源 | SS | df | MS | F |
|---|---|---|---|---|
| 組間（Between） | SSB | $k-1$ | $MSB = SSB/(k-1)$ | $MSB/MSW$ |
| 組內（Within） | SSW | $N-k$ | $MSW = SSW/(N-k)$ | |
| 總和 | SST | $N-1$ | | |

- **直覺**：組間差異遠大於組內的隨機波動時， $F$ 會變大，代表各組平均確實不同。
- **前提假設**：觀測值獨立、各組近似常態、各組變異數相等。變異數不等時改用 Welch's ANOVA；不符合常態時改用 Kruskal–Wallis。
- ANOVA 顯著只代表「至少一組不同」。要知道是哪幾組不同，需要做 **事後檢定**（例如 Tukey HSD）。

#### One-Way ANOVA vs. Two-Way ANOVA vs. MANOVA

| 方法 | 自變數（因子） | 依變數 | 例子 |
|---|---|---|---|
| One-Way ANOVA | 1 個 | 1 個 | A、B、C 三個班級的成績是否不同 |
| Two-Way ANOVA | 2 個（可以檢定交互作用） | 1 個 | 教學方法（傳統 / 線上 / 放任式）× 班級（A / B / C）對成績的影響 |
| MANOVA | 1 個以上 | **2 個以上** | 三個班級在國文、英文、數學「三科一起看」是否不同 |

### 3. 卡方檢定（Chi-square）：比較類別變數的出現頻率

核心想法：**觀察到的次數 $O$ 和「假設成立時」預期的次數 $E$ 差多少**。

```math
\chi^2 = \sum \frac{(O - E)^2}{E}
```

| 檢定 | 問題 | 期望次數 $E$ | 自由度 | 例子 |
|---|---|---|---|---|
| 適合度（Goodness-of-fit） | 一個類別變數的分佈是否符合宣稱的分佈 | $E_i = n \cdot p_i$ | $k-1$ | 台北市男女人口是否為 1:1 |
| 同質性（Homogeneity） | 好幾個母體，在某個類別變數上的分佈是否相同 | $E_{ij} = \dfrac{R_i \cdot C_j}{N}$ | $(r-1)(c-1)$ | 不同國家的吸菸比例；A/B test 新舊按鈕的點擊率 |
| 獨立性（Independence） | 同一個母體裡，兩個類別變數有沒有關聯 | 同上 | $(r-1)(c-1)$ | 居住縣市 vs. 支持政黨；身高是否超過 170 vs. 是否喜歡籃球 |

（ $R_i$ 、 $C_j$ 分別是列總和與欄總和。）

> [!NOTE]
> **同質性 vs. 獨立性**：計算方式完全一樣，差在抽樣設計。同質性是「每組分別抽樣」，所以列總和是固定的；獨立性是「從同一個母體抽樣後，再依兩個變數交叉分類」。

**為什麼這個統計量服從卡方分佈**：每格的次數近似 Poisson / 常態，變異數約為 $E$ ，所以 $(O-E)/\sqrt E$ 近似標準常態。 $k$ 個標準常態的平方和服從 $\chi^2(k)$ ，再扣掉限制條件（總數固定、從資料估計的參數）就得到自由度。

**例 1：適合度檢定**。台北市抽 1000 人，男 470、女 530。 $H_0$ ：男女比例為 1:1 → $E = 500, 500$ 。

```math
\chi^2 = \frac{(470-500)^2}{500} + \frac{(530-500)^2}{500} = 1.8 + 1.8 = 3.6
```

$df = 1$ ，臨界值 3.84，所以 **不拒絕 $H_0$** （p ≈ 0.058）。

**例 2：同質性檢定（A/B test）**

| | 點擊 | 未點擊 | 合計 |
|---|---|---|---|
| 舊版 | 100 | 900 | 1000 |
| 新版 | 130 | 870 | 1000 |
| 合計 | 230 | 1770 | 2000 |

期望次數：點擊欄每組 $1000 \times 230 / 2000 = 115$ ，未點擊欄每組 $885$ 。

```math
\chi^2 = \frac{15^2}{115}\times 2 + \frac{15^2}{885}\times 2 \approx 3.91 + 0.51 = 4.42
```

$df=1$ ，p ≈ 0.035 < 0.05，所以 **拒絕 $H_0$** ：新舊版的點擊率有顯著差異。這和雙比例 z-test 等價（ $z^2 = \chi^2$ ）。

- **one-way / two-way 卡方**：one-way 是只看單一類別變數的分佈（等於適合度檢定，例如「職務類別」的分佈）；two-way 是兩個變數的列聯表（例如「開發項目 × 職務類別」，用獨立性或同質性檢定）。
- **前提**：每格的期望次數 ≥ 5。不滿足時，合併類別或改用 Fisher's exact test。

---

## 三、PCA（主成分分析）

**目標**：找一組彼此正交的方向，讓資料投影上去後的變異數最大。

**推導**：先把資料置中，共變異數矩陣為 $\Sigma = \frac{1}{n-1}X^\top X$ 。

```math
\max_w \; w^\top \Sigma w \quad \text{s.t.} \quad w^\top w = 1
```

用 Lagrange multiplier（見下一節）：

```math
\mathcal L = w^\top \Sigma w - \lambda (w^\top w - 1), \qquad
\frac{\partial \mathcal L}{\partial w} = 2\Sigma w - 2\lambda w = 0 \;\Rightarrow\; \Sigma w = \lambda w
```

所以 $w$ 是 $\Sigma$ 的 **特徵向量**，投影後的變異數是 $w^\top \Sigma w = \lambda$ 。依特徵值由大到小取前 $k$ 個方向，解釋變異比例為 $\lambda_i / \sum_j \lambda_j$ 。

- **實務做法**：先標準化（PCA 對尺度敏感），用 SVD 計算。 $k$ 可以看累積解釋變異（例如 90–95%）或 scree plot 的轉折點來選。
- **限制**：只能抓線性結構；對尺度和離群值敏感；主成分不容易解釋。
- **其他選擇**：非線性降維用 Kernel PCA；只是要「視覺化」可以用 t-SNE / UMAP（不適合拿來當模型特徵，見 [資料分析流程](../data-analysis/01-analysis-workflow.md#4-前處理與特徵工程)）。

---

## 四、有限制條件的最佳化：Lagrange Multiplier

> [!NOTE]
> 舊筆記把這段放在「Linear Programming」底下。Lagrange multiplier 處理的是 **等式限制** 下的一般最佳化問題。Linear Programming（線性目標 + 線性不等式限制）通常用圖形法（兩個變數時）、Simplex 或內點法來解。

- 想在 $g(x,y)=c$ 的限制下求 $f(x,y)$ 的極值，等同於對下式的每個變數微分並令其為 0：

```math
F(x,y,\lambda) = f(x,y) + \lambda\,(g(x,y)-c)
```

- **例**：在 $x+y=10$ 的限制下，求 $f=xy$ 的最大值。
  $F = xy + \lambda(x+y-10)$ → $y+\lambda=0$ 、 $x+\lambda=0$ 、 $x+y=10$ → $x=y=5$ ，最大值 $f=25$ 。
- **不等式限制**：推廣成 KKT 條件，SVM 的對偶問題就是用它推導的。
- **應用**：PCA（上一節）、SVM、最大熵模型。
