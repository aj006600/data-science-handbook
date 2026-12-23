# 統計常見問題

題目整理自 [如何準備資料科學面試 1：統計、機率與機器學習篇](https://medium.com/@taweihuang1/%E5%A6%82%E4%BD%95%E6%BA%96%E5%82%99%E8%B3%87%E6%96%99%E7%A7%91%E5%AD%B8%E9%9D%A2%E8%A9%A6-1-%E7%B5%B1%E8%A8%88-%E6%A9%9F%E7%8E%87%E8%88%87%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AF%87-2c5b9d970d67)，答案是自己整理的。

## 一、假設檢定的基本概念（常見）

### 1. （簡單）什麼是 p-value？什麼是型一 / 型二錯誤？什麼是檢定力？

- **p-value**：假設 $H_0$ 為真，看到「和目前一樣或更極端」結果的機率。p < $\alpha$ （例如 0.05）就拒絕 $H_0$ 。

| | $H_0$ 為真 | $H_0$ 為假（ $H_1$ 為真） |
|---|---|---|
| 拒絕 $H_0$ | **型一錯誤** $\alpha$ （偽陽） | 正確，機率 = **Power** $= 1-\beta$ |
| 不拒絕 $H_0$ | 正確，機率 = $1-\alpha$ | **型二錯誤** $\beta$ （偽陰） |

- **Power**：效果真的存在時，抓得到它的機率。
- **常見誤解**：p-value **不是**「 $H_0$ 為真的機率」，也不代表效果大小；沒有拒絕 $H_0$ **不等於** 證明 $H_0$ 為真；型一錯誤 **不一定** 比型二錯誤嚴重。

<details>
<summary>詳細</summary>

**型一、型二錯誤哪個嚴重，看情境**：癌症篩檢時漏診（型二錯誤）的代價很大；上線一個其實沒效果的功能（型一錯誤）也有成本。傳統做法是把「比較嚴重的錯誤」設成型一錯誤，用固定的 $\alpha$ 控制，所以 $H_0$ 怎麼設定很重要。

</details>

### 2. （中等）如果實驗的樣本不夠多，可能會遇到什麼問題？

- **Power 太低**：效果真的存在也測不到。
- **估計不穩**：信賴區間很寬。
- **顯著的結果反而會高估效果**（winner's curse）：樣本小時，只有「剛好估得特別大」的結果才會過門檻。
- → 實驗前先做 **power analysis** 決定樣本數（見 [§二.2](#2-中等樣本數計算器的-mdeαpower-和樣本數有什麼關係)）。

<details>
<summary>詳細</summary>

- 估計的變異大，結論不穩定。
- Winner's curse 又稱 Type M error（magnitude error）。
- 樣本可能不具代表性；CLT 的近似不準，t-test 等方法對前提假設更敏感。
- 樣本切成子群後太少，沒辦法做子群分析。

</details>

### 3. （困難）預計跑三週的實驗，第一週實驗組就已經顯著優於對照組，PM 想直接 launch。要怎麼說明風險？背後的統計概念是什麼？

- **Peeking problem**：一邊跑一邊看、一顯著就停，等於做了很多次檢定，實際的型一錯誤率會遠高於 5%。
- **樣本數是事先算好的**：三週是用 MDE、 $\alpha$ 、power 算出來的；提早停，power 不夠，效果也容易被高估。
- **時間效應**：新奇效應（一開始比較有興趣，之後回落）、平日和週末的行為不同。
- **建議**：跑完預定的期間。真的需要提早決策，要 **在實驗開始前** 就改用 sequential testing，不能中途臨時改規則。

<details>
<summary>詳細</summary>

1. **Peeking problem（重複檢定）**：每看一次結果就是一次檢定機會，看越多次，至少一次「剛好顯著」的機率越高。
2. **提早停止的後果**：實際 power 不足，而且觀察到的效果量容易被高估。
3. **時間效應**：
   - novelty effect（新奇效應）：使用者一開始對新東西比較有興趣，之後會回落；
   - 週期性：平日和週末的行為不同；
   - 第一週進來的使用者組成不一定有代表性（例如重度使用者會比較早出現）。
4. **Sequential testing 的做法**：alpha spending、O'Brien–Fleming 邊界、mSPRT，或改用貝氏方法。

</details>

---

## 二、樣本數的決定（普通）

### 1. （簡單）要做使用者滿意度問卷，你會怎麼抽樣？

- **分層抽樣**：依新 / 舊用戶、方案、地區分層，各層內再抽。不同族群的滿意度通常差很多，分層可以降低估計的變異，也能做分群比較。
- **注意無反應偏誤**：願意填問卷的人，往往是特別滿意或特別不滿意的人。

<details>
<summary>詳細</summary>

| 方法 | 做法 | 優點 | 缺點 |
|---|---|---|---|
| 簡單隨機抽樣 | 每個使用者被抽中的機率相同 | 簡單、不偏 | 小族群可能抽不到，估計的變異較大 |
| 分層抽樣（Stratified） | 依特徵分層，各層內再按比例或指定數量抽 | 確保每層都有代表；**層內同質、層間差異大時，估計變異更小** | 需要事先知道母體的分層資訊，比較複雜 |
| 集群抽樣（Cluster） | 隨機抽「群」（例如某幾個城市），群內全查 | 成本低 | 群內相似時變異大 |
| 系統抽樣（Systematic） | 每隔 k 個抽一個 | 操作簡單 | 名單有週期性時會偏 |

</details>

### 2. （中等）樣本數計算器的 MDE、α、power 和樣本數有什麼關係？

以兩組平均的比較為例，每組需要的樣本數：

```math
n = \frac{2\sigma^2 \left(z_{1-\alpha/2} + z_{1-\beta}\right)^2}{\delta^2}
```

- **MDE（ $\delta$ ）越小，樣本數越多**，而且是平方關係：MDE 減半 → 樣本數 ×4。
- $\alpha$ 越嚴格、power 越高、資料變異 $\sigma^2$ 越大 → 都需要更多樣本。
- **快速估算**： $\alpha = 0.05$ 、power = 0.8 時，每組約 $n \approx 16\sigma^2/\delta^2$ （Lehr's rule）。

<details>
<summary>詳細</summary>

| 參數 | 方向 | 樣本數 |
|---|---|---|
| MDE（minimum detectable difference） $\delta$ | 想偵測更小的差異 | ↑（ $\propto 1/\delta^2$ ） |
| 顯著水準 $\alpha$ | 更嚴格（ $\alpha$ 變小） | ↑ |
| Power $1-\beta$ | 更高 | ↑ |
| 資料變異 $\sigma^2$ | 更大 | ↑ |

Lehr's rule 的由來： $(1.96+0.84)^2 \approx 7.84$ ，乘上 2 約等於 16。

</details>

### 3. （困難）母體點擊率為 p，樣本點擊率為 $\hat p$ 。N 要多大，才能讓估計誤差的絕對值小於 d？

```math
N \ge \frac{z_{1-\alpha/2}^2\, p(1-p)}{d^2}
```

- **p 未知時**：因為 $p(1-p) \le 1/4$ ，取保守值 $N \ge z^2 / 4d^2$ 。95% 信心、d = 1% → **N ≥ 9604**。
- **點擊率很低時，用相對誤差比較合理**：p = 2% 時，「絕對誤差 1%」等於 ±50%，太寬鬆了。

<details>
<summary>詳細</summary>

由 CLT， $`\hat p \approx N\!\left(p,\; \frac{p(1-p)}{N}\right)`$ 。要讓 $P(\lvert \hat p - p \rvert \lt d) \ge 1-\alpha$ ：

$`\displaystyle z_{1-\alpha/2}\sqrt{\frac{p(1-p)}{N}} \le d \;\Rightarrow\; N \ge \frac{z_{1-\alpha/2}^2\, p(1-p)}{d^2}`$

- **p 已知很小時**：例如 p ≈ 2%，代入得 $N \ge 1.96^2 \times 0.0196 / 0.0001 \approx 753$ 。
- **相對誤差**：令 $d = r \cdot p$ ，得 $N \ge \dfrac{z^2(1-p)}{r^2 p}$ 。例如 r = 10%、p = 2% 時，N ≈ 18,824。

</details>

---

## 三、常用的統計檢定（偶爾）

### 1. （簡單）舉例說明什麼時候用 one-way ANOVA，什麼時候用 two-way ANOVA

- **One-way**：只有 **一個** 因子。例：A、B、C 三種肥料對玉米產量的影響。
- **Two-way**：有 **兩個** 因子，還能看 **交互作用**。例：肥料類型 × 澆水頻率，看「某種肥料是否搭配某種澆水頻率特別有效」。

<details>
<summary>詳細</summary>

- One-way 的因子是肥料類型（3 個水準），依變數是產量。
- Two-way 可以分析肥料、澆水各自的主效應，以及兩者的交互作用。

詳細公式見 [基本統計知識：ANOVA](01-basic-statistics.md#2-anova變異數分析比較-3-組以上的平均數)。

</details>

### 2. （中等）要檢定「使用者滿意度」（五個等級）和「是否願意推薦給朋友」（是/否）的關係，用什麼檢定？

- **卡方獨立性檢定**（5×2 列聯表）可以用，但它 **忽略了滿意度的順序**。
- **更好的選擇**（用上順序資訊，檢定力更高）：Mann–Whitney U test、Cochran–Armitage trend test；要控制其他變數時用 logistic regression。

<details>
<summary>詳細</summary>

- **Mann–Whitney U test**：比較「推薦 vs. 不推薦」兩組的滿意度分佈。
- **Cochran–Armitage trend test**：檢定推薦比例是否隨滿意度單調變化。
- **Logistic regression**：推薦 ~ 滿意度 + 其他變數。
- 卡方檢定要求每格期望次數 ≥ 5；人數太少的等級可以合併。

</details>

### 3. （困難）五個選項各 1000 個樣本，怎麼分析哪個最好？為什麼要做事後檢定？

- **先做整體檢定**：連續值（停留時間）用 ANOVA；比例（轉換率）用 5×2 卡方檢定。
- **整體顯著只代表「至少一組不同」**，要知道是哪一組，就要做事後檢定。
- **為什麼不能直接兩兩比**：5 組兩兩比 10 次，至少一次誤判的機率是 $1 - 0.95^{10} \approx$ **40%**。
- **校正方法**：Tukey HSD（兩兩比）、Bonferroni（最保守）、Dunnett（只和控制組比）、Benjamini–Hochberg（控制 FDR）。

<details>
<summary>詳細</summary>

- **Tukey HSD**：所有組別兩兩比較，搭配 ANOVA；
- **Bonferroni**：每次檢定用 $\alpha/m$ ，最保守；
- **Holm**：逐步校正，比 Bonferroni 寬鬆；
- **Dunnett**：每組只和控制組比；
- **Benjamini–Hochberg**：假設很多時改為控制 FDR。

除了 p-value，也要報告 **效果量和信賴區間**，再從業務角度判斷差異值不值得。

</details>

---

## 四、迴歸分析的基本概念（常見）

### 1. （簡單）多元迴歸是怎麼估計參數的？怎麼評估模型好壞？

- **估計**：OLS， $\hat\beta = (X^\top X)^{-1}X^\top y$ （推導見 [基本統計知識](01-basic-statistics.md#1-ols-推導)）。
- **$R^2$ 加變數一定上升**，比較不同模型要看 adjusted $R^2$ 、AIC / BIC，或用 CV 看樣本外的 RMSE。
- **t-test** 檢定單一係數；**F-test** 檢定所有係數是否同時為 0。
- **殘差分析**：檢查線性、同質變異、常態、自相關、共線性。

<details>
<summary>詳細</summary>

- $R^2 = 1 - SS_{res}/SS_{tot}$ ：模型解釋了多少變異。
- F-test 的 $H_0: \beta_1=\beta_2=\dots=\beta_p=0$ 。
- **殘差分析**：
  - 殘差 vs. 預測值圖：檢查線性、同質變異；
  - Q-Q plot：檢查常態；
  - Durbin–Watson：檢查自相關（時間序列特別重要）；
  - Cook's distance：找影響力大的點；
  - VIF：檢查共線性。

</details>

### 2. （中等）什麼是正規化？在目標函數加入 L1 / L2 norm 對參數估計有什麼影響？

```math
\text{Lasso (L1)}:\; \min_\beta \lVert y-X\beta\rVert^2 + \lambda\lVert\beta\rVert_1
\qquad
\text{Ridge (L2)}:\; \min_\beta \lVert y-X\beta\rVert^2 + \lambda\lVert\beta\rVert_2^2
```

- **共同效果**：把係數往 0 縮，用一點 bias 換來較低的 variance，降低 overfitting。
- **L1**：部分係數會 **剛好變成 0** → 稀疏解，等於自動做特徵選擇（限制區域是菱形，最佳解容易落在角上）。
- **L2**：係數變小但很少剛好為 0；有共線性時，權重會分散到相關的特徵上，比較穩定。
- **要先標準化特徵**，不然懲罰不公平； $\lambda$ 用 CV 選。

<details>
<summary>詳細</summary>

- **貝氏觀點**：L1 等於 Laplace prior；L2 等於 Gaussian prior。
- **Ridge 有封閉解**： $(X^\top X + \lambda I)^{-1}X^\top y$ 。
- **Elastic Net**：L1 + L2。特徵高度相關時，L1 會隨機只留一個，Elastic Net 比較穩定。
- 截距項不懲罰。

</details>

### 3. （困難）什麼是 kernel regression？怎麼得到預測值？優缺點？跟 nearest neighbor regression 差在哪？

- **Kernel regression**：預測某個點時，對附近樣本的 $y$ 依距離加權平均，越近權重越大。頻寬 $h$ 控制平滑程度： $h$ 小 → 曲線抖； $h$ 大 → 過度平滑。
- **優點**：不需要假設函數形式，可以抓非線性。**缺點**：維度詛咒、預測要用到全部資料、不會外插。

| | Kernel regression | KNN regression |
|---|---|---|
| 鄰居範圍 | 固定頻寬 $h$ | 固定鄰居數 $k$ （範圍隨密度變化） |
| 權重 | 依距離平滑遞減 | 通常等權重 |
| 預測曲線 | 平滑 | 階梯狀 |
| 資料稀疏區 | 可能沒有點落在頻寬內 | 一定有 $k$ 個鄰居 |

<details>
<summary>詳細</summary>

Nadaraya–Watson 估計式：

$`\displaystyle \hat y(x) = \frac{\sum_i K_h(x - x_i)\, y_i}{\sum_i K_h(x - x_i)}`$

- 其他缺點：邊界有偏誤；對 $h$ 敏感；預測複雜度 $O(n)$ 。
- 這裡的 kernel regression 和 SVM / kernel ridge 的「kernel trick」名字很像，但是不同的概念。kernel trick 是把內積換成 kernel 函數，隱式地映射到高維空間。

</details>
