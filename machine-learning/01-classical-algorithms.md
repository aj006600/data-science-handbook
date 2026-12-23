# 傳統機器學習演算法：Tree-based、Ensemble、Boosting

## 總覽

```mermaid
flowchart LR
    DT["Decision Tree"] -->|"Bagging"| RF["Random Forest"]
    DT -->|"Gradient Boosting"| GBDT["GBDT"]
    GBDT --> XGB["XGBoost"]
    GBDT --> LGB["LightGBM"]
    GBDT --> CAT["CatBoost"]
```

- 單一的決策樹不是太深（variance 高）就是太淺（bias 高），所以實務上都用 **ensemble**：
  - **Bagging** 平行訓練很多棵樹再平均，降低 variance → Random Forest；
  - **Boosting** 一棵接一棵修正前面的錯，降低 bias → GBDT，以及它的三個實作 XGBoost、LightGBM、CatBoost。
- **表格資料上，GBDT 系列通常是最強的 baseline**，常常比深度學習好。

<details>
<summary>詳細：林軒田《機器學習技法》的分類</summary>

Aggregation（Ensemble）類似投票，綜合多個子模型 $g_t$ 的結果：

| | Uniform（等權重） | Non-uniform（加權） | Conditional（依條件） |
|---|---|---|---|
| **Blending**：先訓練好 $g_t$ ，再組合 | 投票 / 平均 | Linear blending | Stacking |
| **Learning**：邊訓練 $g_t$ 邊組合 | Bagging | AdaBoost、Gradient Boost | Decision Tree |

林軒田課程裡的「blending」泛指「先訓練好子模型再組合」，和 Kaggle 社群說的「Blending」（用 holdout set 做的 Stacking 簡化版）是不同的東西，要分清楚指的是哪一個。

</details>

---

## 一、單一模型

### 1. Linear / Logistic Regression

**是什麼**：Linear regression 預測數值；Logistic regression 名字有 regression，其實是 **分類**：把特徵的線性組合過 sigmoid，變成機率。

- **優點**：簡單、快，係數可以直接解釋（logistic 的 $e^{\beta_j}$ 是 **odds ratio**： $x_j$ 加 1，勝算變成幾倍）。
- **缺點**：決策邊界是線性的，非線性和交互作用要自己做特徵。
- **適用**：baseline；需要解釋的場合，例如信用評分。

<details>
<summary>詳細</summary>

- **Linear Regression**： $y = X\beta + \varepsilon$ ，用 OLS 最小化 MSE。假設與推導見 [基本統計知識](../statistics/01-basic-statistics.md#一線性迴歸linear-regression)。
- **Logistic Regression**：

$`\displaystyle p(y=1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1+e^{-(w^\top x + b)}}`$

- log-odds 和 $x$ 呈線性關係，所以決策邊界是線性的。
- loss 是 binary cross-entropy，等於做最大概似估計（MLE）。

</details>

### 2. SVM（Support Vector Machine）

**是什麼**：找一條離兩類都 **最遠** 的邊界（最大化 margin）。只有靠近邊界的那些點（support vectors）會決定邊界在哪。

- **Kernel trick**：用 RBF、polynomial 等 kernel，隱式地把資料映射到高維空間，就能處理非線性。
- **$C$**：越大越不容忍分錯，越容易 overfit。
- **缺點**：要特徵縮放；不直接輸出機率；訓練約 $O(n^2)$ – $O(n^3)$ ，資料量大時很慢。
- **適用**：中小型、高維的資料，例如文字分類。

<details>
<summary>詳細</summary>

- Margin 是 $2/\lVert w\rVert$ ；soft margin 的 loss 是 hinge loss。
- **SVR**：用 $\varepsilon$ -insensitive tube 做迴歸，誤差在 $\varepsilon$ 以內不計 loss。

> 參考：[支援向量機 (SVM) 介紹](https://medium.com/jameslearningnote/%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%AC%AC3-4%E8%AC%9B-%E6%94%AF%E6%8F%B4%E5%90%91%E9%87%8F%E6%A9%9F-support-vector-machine-%E4%BB%8B%E7%B4%B9-9c6c6925856b)

</details>

### 3. KNN（K-Nearest Neighbors）

**是什麼**：找出最近的 $k$ 個鄰居，分類就投票、迴歸就取平均。沒有訓練階段。

- **$k$ 小** → 容易 overfit； **$k$ 大** → 太平滑、bias 高。
- **缺點**：要特徵縮放；維度一高距離就失去意義（維度詛咒）；預測時要和所有點算距離，很慢。
- **適用**：小資料、baseline、找相似的東西（推薦）。
- KNN 是監督式學習；分群（非監督式）是 K-Means，兩個不要搞混。

<details>
<summary>詳細</summary>

- **Lazy learner**：訓練時只把資料存起來，預測時才和所有點算距離（ $O(n)$ ）。

> 參考：[KNN (K Nearest Neighbor)](https://medium.com/@SCU.Datascientist/python%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-knn-k-nearest-neighbor-531a95336f71)

</details>

### 4. Decision Tree

**是什麼**：一連串的 if-else。每次挑一個特徵切一刀，選讓兩邊資料變得最「純」的切法（information gain 或 Gini 下降最多），一層一層往下切。

```mermaid
flowchart TD
    A{"收入 > 50k？"} -->|是| B{"負債比 < 0.4？"}
    A -->|否| C["拒絕"]
    B -->|是| D["核准"]
    B -->|否| E["拒絕"]
```

- **優點**：好解釋；不需要特徵縮放；能抓非線性和交互作用；數值、類別特徵都能用。
- **缺點**：variance 高、容易 overfit，要剪枝；資料稍微變動，樹的結構就可能大變 → 所以實務上多用 ensemble（Random Forest、GBDT）。

<details>
<summary>詳細</summary>

$`\displaystyle \text{Entropy}: H = -\sum_k p_k \log_2 p_k \qquad \text{Gini}: G = 1 - \sum_k p_k^2`$

$`\displaystyle IG = H(\text{parent}) - \sum_{c \in \text{children}} \frac{n_c}{n} H(c)`$

- **迴歸樹**：改用「MSE 下降量」決定怎麼切。
- **常見演算法**：ID3（information gain）、C4.5（gain ratio，修正 IG 偏好多值特徵的問題）、CART（Gini、二元切分，也能做迴歸）。
- **Decision Stump**：只切一刀的樹（深度 1），常被拿來當 boosting 的弱學習器。
- **剪枝**：`max_depth`、`min_samples_leaf`、cost-complexity pruning。
- 切分邊界只能和座標軸平行。

> 參考：[決策樹以及隨機森林介紹](https://medium.com/jameslearningnote/%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%AC%AC3-5%E8%AC%9B-%E6%B1%BA%E7%AD%96%E6%A8%B9-decision-tree-%E4%BB%A5%E5%8F%8A%E9%9A%A8%E6%A9%9F%E6%A3%AE%E6%9E%97-random-forest-%E4%BB%8B%E7%B4%B9-7079b0ddfbda)、[決策樹 (Decision Tree)](https://blog.csdn.net/yinjieer379/article/details/123225056)

</details>

---

## 二、Ensemble：Bagging vs. Boosting

**為什麼需要**：單一模型不是 variance 太高（深樹，資料一變結果就變），就是 bias 太高（淺樹，學不起來）。把很多個模型組合起來，可以截長補短。

| | Bagging | Boosting |
|---|---|---|
| 訓練方式 | **平行**：每個模型用一份 bootstrap 樣本（抽出放回）各自訓練 | **串連**：每一輪專心修正前一輪做錯的地方 |
| 主要降低 | **variance** | **bias** |
| 適合的子模型 | 強但不穩的模型（沒剪枝的深樹） | 弱學習器（淺樹） |
| 代表 | Random Forest | AdaBoost、GBDT、XGBoost |
| 缺點 | 降不了 bias | 對雜訊、離群值敏感；輪數太多會 overfit |

```mermaid
flowchart TB
    subgraph BAG["Bagging：平行"]
        direction LR
        D1["資料"] --> B1["模型 1"] & B2["模型 2"] & B3["模型 3"]
        B1 & B2 & B3 --> V1["投票 / 平均"]
    end
    subgraph BOOST["Boosting：串連"]
        direction LR
        D2["資料"] --> M1["模型 1"] -->|"做錯的加重"| M2["模型 2"] -->|"做錯的加重"| M3["模型 3"]
        M1 & M2 & M3 --> V2["加權組合"]
    end
    BAG ~~~ BOOST
```

<details>
<summary>詳細</summary>

- **Bagging（Bootstrap Aggregating）**：抽 $B$ 組、每組 $n$ 筆的 bootstrap 樣本，平行訓練 $B$ 個模型；分類用多數決，迴歸取平均。每份 bootstrap 樣本大約有 $`(1-1/n)^n \to 1/e \approx 36.8\%`$ 的資料沒被抽到，這些 **OOB（out-of-bag）樣本** 可以直接拿來當驗證集。
- **Boosting**：概念是「知錯能改的三個臭皮匠，勝過一個諸葛亮」。因為會一直加強做錯的資料，所以對雜訊和離群值很敏感；要搭配 learning rate 和 early stopping。

> 參考：[Bagging 演算法最全解析](https://blog.csdn.net/weixin_40803688/article/details/107022171)、[Bagging 與 Boosting 的差異與聯繫](https://blog.csdn.net/qq_31267769/article/details/108311743)

</details>

### Stacking 與 Blending

**是什麼**：用一個 **meta-model** 學「怎麼組合」好幾個不同模型的預測。

```mermaid
flowchart LR
    D["訓練資料"] --> M1["Base model 1"] & M2["Base model 2"] & M3["Base model 3"]
    M1 & M2 & M3 -->|"OOF 預測"| META["Meta-model"]
    META --> P["最終預測"]
```

- **Stacking**：用 K-fold 讓每個 base model 對「沒參與訓練的那一折」做預測（**out-of-fold 預測**），再拿來訓練 meta-model。不用 OOF 會資料洩漏。
- **Blending**：Stacking 的 **簡化版**，用一份 holdout set 取代 K-fold；比較簡單，但 meta-model 只看得到那一小份資料，容易 overfit。
- 通常能擠出最好的分數，但流程複雜、難解釋，Kaggle 比較常見。

<details>
<summary>詳細</summary>

**Stacking 步驟**：

1. 用 **K-fold** 訓練多個 base model（可以是不同種類的模型），每個 base model 對沒參與訓練的那一折做預測，得到 OOF 預測。
2. 把這些 OOF 預測當作特徵，訓練一個 meta-model（通常用簡單的模型，例如 logistic regression）。

**Blending 步驟**：從訓練資料切出一份 holdout set（例如 10–20%）。base model 用剩下的資料訓練，對 holdout set 做預測，meta-model 再用這些預測來訓練。

> 參考：[Stacking 堆疊法](https://blog.csdn.net/weixin_46803857/article/details/128700297)、[Blending 混合法](https://blog.csdn.net/weixin_46803857/article/details/128706208)

</details>

### AdaBoost

**是什麼**：最經典的 Boosting。每一輪把 **上一輪做錯的樣本權重調高**，讓下一個弱學習器專心學那些；最後依每個學習器的準確率加權投票。

- **直覺**（林軒田）：調整權重，讓上一輪的分類器在新權重下的錯誤率 **剛好等於 0.5**（跟亂猜一樣），下一個分類器就被迫學到不一樣的東西，子模型之間才有多樣性。
- **缺點**：等價於最小化 exponential loss，對雜訊和離群值非常敏感。

<details>
<summary>詳細</summary>

每一輪 $t$ ：

$`\displaystyle \varepsilon_t = \frac{\sum_i w_i \,\mathbb 1[h_t(x_i)\ne y_i]}{\sum_i w_i}, \qquad \alpha_t = \frac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t}`$

$`\displaystyle w_i \leftarrow w_i \cdot \exp\!\big(-\alpha_t\, y_i\, h_t(x_i)\big)`$ （做錯的樣本權重變大，做對的變小，再正規化）

最終模型： $H(x) = \text{sign}\left(\sum_t \alpha_t h_t(x)\right)$ 。準確率越高的弱學習器， $\alpha_t$ 越大。

> 參考：[Ensemble learning 之 Bagging、Boosting 和 AdaBoost](https://chih-sheng-huang821.medium.com/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-ensemble-learning%E4%B9%8Bbagging-boosting%E5%92%8Cadaboost-af031229ebc3)

</details>

### Gradient Boosting

**是什麼**：每一棵新樹去擬合「目前的模型還差多少」，再把它加到模型上。正式的說法是擬合 **loss 對目前預測的負梯度**；loss 是 MSE 時，負梯度剛好就是殘差 $y - F(x)$ 。

```mermaid
flowchart LR
    F0["F₀<br/>所有 y 的平均"] -->|"+ η × 樹 1<br/>擬合殘差"| F1["F₁"] -->|"+ η × 樹 2<br/>擬合新的殘差"| F2["F₂"] -->|"……"| FM["F_M"]
```

- **為什麼叫 gradient**：換成任何可微分的 loss（log loss、Huber……），同一套方法就能做分類、迴歸、排序。
- **$\eta$ （shrinkage）**：每棵樹只加一小步。小 $\eta$ 搭配多棵樹，泛化通常比較好。
- **不是訓練到殘差全部變 0**：那就是 overfitting，要用驗證集做 early stopping。

<details>
<summary>詳細</summary>

$`\displaystyle r_i = -\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}, \qquad F_m(x) = F_{m-1}(x) + \eta\, h_m(x)`$

**步驟**：

1. 初始化 $F_0$ （例如所有 $y$ 的平均）；
2. 算出目前模型的 pseudo-residual，訓練 $h_1$ 擬合它；
3. 更新 $F_1 = F_0 + \eta h_1$ ，再算新的 pseudo-residual，訓練 $h_2$ ……；
4. 重複到指定的輪數，或驗證集的表現不再進步（early stopping）。

> 參考：[Gradient Boosting 簡介](https://medium.com/@cwchang/gradient-boosting-%E7%B0%A1%E4%BB%8B-f3a578ae7205)

</details>

---

## 三、Random Forest

**是什麼**：Bagging + 決策樹，再加一個技巧：**每次分裂只從隨機挑出的部分特徵裡選**（分類常用 $\sqrt d$ 個）。樹和樹之間比較不像，平均之後 variance 降得更多。

```mermaid
flowchart LR
    D["資料"] --> T1["樹 1<br/>bootstrap + 隨機特徵"] & T2["樹 2<br/>bootstrap + 隨機特徵"] & T3["樹 k<br/>bootstrap + 隨機特徵"]
    T1 & T2 & T3 --> V["多數決 / 平均"]
```

- **樹變多不會 overfit**，只是效益遞減、變慢；真正要調的是 `max_features` 和樹的深度（`max_depth`、`min_samples_leaf`）。
- **OOB 樣本**（每棵樹約 36.8% 沒抽到的資料）可以直接當驗證集。
- **特徵重要性**：impurity-based 會偏好取值很多的特徵，permutation importance 比較可靠。

<details>
<summary>詳細</summary>

**步驟**：

1. 用 bootstrap 抽出大小為 $n$ 的樣本；
2. 訓練一棵樹，每個節點隨機選 $d$ 個特徵，從中找最佳切分；
3. 重複 $k$ 次；
4. 分類用多數決，迴歸取平均。

> 參考：[隨機森林 (Random Forest)](https://medium.com/chung-yi/ml%E5%85%A5%E9%96%80-%E5%8D%81%E4%B8%83-%E9%9A%A8%E6%A9%9F%E6%A3%AE%E6%9E%97-random-forest-6afc24871857)、[分類演算法之隨機森林](https://blog.csdn.net/ex_6450/article/details/126150219)、[隨機森林詳解](https://blog.csdn.net/weixin_41907245/article/details/120037954)

</details>

---

## 四、GBDT：XGBoost vs. LightGBM vs. CatBoost

**是什麼**：GBDT = Gradient Boosting + 迴歸樹（分類問題也用迴歸樹，因為每棵樹擬合的是連續的梯度）。XGBoost、LightGBM、CatBoost 是三個實作，差別在怎麼做得更快、更準。

| | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| 一句話 | 二階展開 + 正規化的目標函數 | 為了 **速度和大資料** 設計 | 為了 **類別特徵** 設計 |
| 樹的成長方式 | level-wise（一層一層切，預設） | leaf-wise（每次切增益最大的葉子） | 對稱樹（同一層用同一個條件） |
| 找切分點 | exact / approx / hist | histogram + GOSS | histogram |
| 類別特徵 | 傳統上要自己編碼（新版也支援原生類別特徵） | 原生支援 | 原生支援（ordered target statistics），是主要強項 |
| 要注意 | 參數多 | 小資料時 leaf-wise 容易 overfit | CPU 上訓練有時比較慢 |

- **XGBoost**：用 loss 的一、二階導數近似目標函數，加上「葉子數」和「葉子權重」的正規化，所以最佳葉子值和分裂增益都有公式可算；增益小於 0 就不切，等於內建剪枝。缺失值會自動學一個預設走向。
- **LightGBM**：特徵先分箱成直方圖，只在箱子邊界找切點；**GOSS** 保留梯度大的樣本（還沒學好的），梯度小的只抽一部分並放大權重；**EFB** 把很少同時出現的稀疏特徵綁在一起。
- **CatBoost**：類別特徵轉成 target 的統計量，但只用「排在前面」的樣本來算，避免 target leakage；對稱樹讓推論很快，預設參數就很好。

<details>
<summary>詳細：GBDT</summary>

- 以迴歸為例：第一棵樹分完之後，用各葉節點的平均值算出殘差；下一棵樹接著擬合這些殘差，再算新的殘差，一棵接一棵。
- **控制 overfitting**：`n_estimators`、`learning_rate`、`max_depth`、`subsample`、early stopping。

> 參考：[Gradient boost 與 AdaBoost 簡單區別](https://blog.csdn.net/LIYUAN123ZHOUHUI/article/details/66968406)、[Gradient Boosting (1)](https://medium.com/@gary1346aa/%E6%A9%9F%E6%A2%B0%E5%AD%B8%E7%BF%92-gradient-boosting-1-272e8d7b17e1)

</details>

<details>
<summary>詳細：XGBoost</summary>

**(1) 二階泰勒展開 + 正規化的目標函數**。第 $t$ 棵樹 $f$ 的目標：

$`\displaystyle \mathcal L^{(t)} \approx \sum_i \Big[g_i f(x_i) + \tfrac12 h_i f(x_i)^2\Big] + \gamma T + \tfrac12\lambda\sum_{j=1}^{T} w_j^2`$

其中 $g_i$ 、 $h_i$ 是 loss 的一階、二階導數， $T$ 是葉子數， $w_j$ 是葉子的輸出值。

**(2) 最佳葉子權重與分裂增益有封閉解**（ $G$ 、 $H$ 是落在該葉子的 $g$ 、 $h$ 總和）：

$`\displaystyle w_j^{\ast} = -\frac{G_j}{H_j+\lambda}, \qquad \text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma`$

$\gamma$ 是「多一片葉子」的懲罰：Gain 小於 0 就不切，等於內建剪枝。

**(3) 找切分點的方法**：

| 方法 | 做法 | 特性 |
|---|---|---|
| Exact greedy | 對每個特徵的 **每個取值** 都算一次 Gain，選最大的 | 最精確，但資料大時很慢 |
| Approximate | 只在 **分位數切點** 上算 Gain。切點用 weighted quantile sketch 產生，以 $h_i$ 當權重 | 快很多，精確度損失小 |
| Hist | 先把特徵值分箱成直方圖，只在箱子邊界試切（和 LightGBM 類似） | 最快、最省記憶體 |

- **為什麼用 $h_i$ 當分位數的權重**：目標函數可以改寫成以 $h_i$ 為權重的加權平方誤差， $h_i$ 越大的樣本對 loss 的影響越大，所以切點應該依 $h_i$ 的分佈來決定，而不是依樣本數。
- **「Greedy」的意思是「每次只選當下最好的切分」**（局部最佳）。它常被說成「暴力搜尋」，但這不精確：exact greedy 確實會窮舉所有候選切點，但 greedy 指的是逐層做局部最佳決策這件事。
- **其他特點**：sparsity-aware（缺失值自動學預設走向）；shrinkage、column subsampling；在特徵層級平行運算、cache-aware 存取。

> 參考：[XGBoost 簡介：陳天奇論文筆記](https://zhuanlan.zhihu.com/p/580202662)、[XGBoost](https://fuhailin.github.io/XGBoost/)、[XGBoost 演算法介紹](https://blog.csdn.net/qq_18293213/article/details/123965029)

</details>

<details>
<summary>詳細：LightGBM</summary>

- **Histogram-based**：兄弟節點的直方圖可以用「父節點 − 另一個子節點」直接算出來，省一半計算。
- **Leaf-wise（best-first）成長**：葉子數相同時 leaf-wise 的 loss 比 level-wise 低，但小資料容易 overfit，要用 `num_leaves`、`max_depth`、`min_data_in_leaf` 限制。
- **GOSS（Gradient-based One-Side Sampling）**：保留梯度最大的前 $`a\%`$ ，再從剩下的樣本隨機抽 $`b\%`$ ，抽到的小梯度樣本權重乘上 $\frac{1-a}{b}$ ，讓資料分佈的估計維持不偏。**不是把梯度小的樣本全部丟掉**，否則資料分佈會被扭曲。
- **EFB（Exclusive Feature Bundling）**：把很少同時非零的稀疏特徵（例如 one-hot）綁成一個特徵，減少特徵數。

> 參考：[LightGBM 介紹與原理](https://chwang12341.medium.com/machine-learning-%E7%B5%A6%E8%87%AA%E5%B7%B1%E7%9A%84%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-kaggle%E7%AB%B6%E8%B3%BD%E5%BF%85%E5%82%99-86305848a0c4)、[LightGBM 實作演練](https://chwang12341.medium.com/machine-learning-%E7%B5%A6%E8%87%AA%E5%B7%B1%E7%9A%84%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-kaggle%E7%AB%B6%E8%B3%BD%E5%BF%85%E5%82%99-f295aaf8368c)、[輕量化的梯度提升機 - LightGBM](https://ithelp.ithome.com.tw/articles/10274577)

</details>

<details>
<summary>詳細：CatBoost</summary>

- **Ordered target statistics**：把類別特徵轉成目標值的統計量（target encoding），但只用隨機排列中「排在前面」的樣本來算，避免 target leakage。
- **Ordered boosting**：減少 gradient boosting 的 prediction shift（用同一批資料算梯度又訓練造成的偏差）。
- **對稱樹（oblivious trees）**：同一層的所有節點用同一個切分條件，推論很快，也有正規化效果。
- **適用**：類別特徵很多（例如使用者 ID、商品類別、地區）的表格資料。

> 參考：[從結構到效能，一文概述 XGBoost、Light GBM 和 CatBoost 的同與不同](https://www.jiqizhixin.com/articles/2018-03-18-4)

</details>
