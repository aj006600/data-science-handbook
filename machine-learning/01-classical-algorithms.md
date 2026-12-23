# 傳統機器學習演算法：Tree-based、Ensemble、Boosting

## 速記

- **Bagging 降低 variance**：平行訓練，每個模型用一份 bootstrap 樣本。**Boosting 降低 bias**：串連訓練，後面的模型修正前面的錯誤。
- **Random Forest** = Bagging + Decision Tree + 每次分裂時隨機選一部分特徵（讓樹之間的相關性降低）。
- **Gradient Boosting**：每一輪擬合 loss 的 **負梯度**（pseudo-residual）。用 MSE 當 loss 時，負梯度剛好等於殘差。
- **XGBoost**：二階泰勒展開 + 正規化 + 處理缺失值的分裂。**LightGBM**：直方圖 + leaf-wise 成長 + GOSS + EFB。**CatBoost**：類別特徵用 ordered target statistics + ordered boosting + 對稱樹。
- **Stacking**：用 out-of-fold 預測訓練 meta-model。**Blending**：用 holdout set 的預測訓練 meta-model，是 Stacking 的簡化版。

---

## 簡述與演進

- **單一模型**：最基本的是迴歸。Linear regression 處理數值預測，logistic regression 處理分類。SVM / SVR 用最大化 margin 的方式，找出分開不同類別的最佳超平面。
- **Aggregation（Ensemble）**：類似投票，綜合多個子模型 $g_t$ 的結果，讓整體表現更好。林軒田《機器學習技法》把它整理成下表：

| | Uniform（等權重） | Non-uniform（加權） | Conditional（依條件） |
|---|---|---|---|
| **Blending**：先訓練好 $g_t$ ，再組合 | 投票 / 平均 | Linear blending | Stacking |
| **Learning**：邊訓練 $g_t$ 邊組合 | Bagging | AdaBoost、Gradient Boost | Decision Tree |

- 延伸：Random Forest = Bagging + Decision Tree；GBDT = Gradient Boost + Decision Tree；GBDT 再延伸出 XGBoost、LightGBM、CatBoost。

> [!NOTE]
> 林軒田課程裡的「blending」泛指「先訓練好子模型再組合」，和 Kaggle 社群說的「Blending」（用 holdout set 做的 Stacking 簡化版，見下文）是不同的東西，面試時要講清楚指哪一個。

---

## 一、單一模型

### 1. Linear / Logistic Regression（線性）

- **Linear Regression**： $y = X\beta + \varepsilon$ ，用 OLS 最小化 MSE。假設與推導見 [基本統計知識](../statistics/01-basic-statistics.md#一線性迴歸linear-regression)。
- **Logistic Regression**：雖然名字有 regression，其實是 **分類模型**。

```math
p(y=1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1+e^{-(w^\top x + b)}}
```

- log-odds 和 $x$ 呈線性關係，所以決策邊界是線性的。
- loss 是 binary cross-entropy，等於做最大概似估計（MLE）。
- 係數的解釋： $e^{\beta_j}$ 是 **odds ratio**，代表 $x_j$ 增加 1 單位時，勝算變成原本的幾倍。

### 2. Support Vector Machine（SVM，可處理非線性分類）

- 找一個能 **最大化 margin**（ $2/\lVert w\rVert$ ）的超平面，把兩類分開。決定邊界的只有靠近邊界的 **support vectors**。
- **Soft margin**：參數 $C$ 越大，越不容忍分錯，容易 overfit；loss 是 hinge loss。
- **Kernel trick**：用 RBF、polynomial 等 kernel，隱式地映射到高維空間，就能處理非線性。
- **注意**：需要特徵縮放；本身不輸出機率；訓練複雜度約 $O(n^2)$ – $O(n^3)$ ，資料量大時很慢。
- **SVR**：用 $\varepsilon$ -insensitive tube 做迴歸，誤差在 $\varepsilon$ 以內不計 loss。

> 參考：[支援向量機 (SVM) 介紹](https://medium.com/jameslearningnote/%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%AC%AC3-4%E8%AC%9B-%E6%94%AF%E6%8F%B4%E5%90%91%E9%87%8F%E6%A9%9F-support-vector-machine-%E4%BB%8B%E7%B4%B9-9c6c6925856b)

### 3. K-Nearest Neighbors（KNN，非參數）

- 找出和新資料點最近的 $k$ 個鄰居：分類用多數決，迴歸取平均。
- **Lazy learner**：沒有訓練階段，但預測時要和所有點算距離（ $O(n)$ ）。
- $k$ 小 → 高變異（容易 overfit）； $k$ 大 → 高偏誤。
- 依賴距離，所以 **需要特徵縮放**，也容易受維度詛咒影響。

> 參考：[KNN (K Nearest Neighbor)](https://medium.com/@SCU.Datascientist/python%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-knn-k-nearest-neighbor-531a95336f71)

### 4. Decision Tree（非線性）

每一層做一次切分（切一刀），選擇讓 **資訊增益（Information Gain）** 最大、也就是讓不純度下降最多的切法，一層一層往下分。

```math
\text{Entropy}: H = -\sum_k p_k \log_2 p_k
\qquad
\text{Gini}: G = 1 - \sum_k p_k^2
```

```math
IG = H(\text{parent}) - \sum_{c \in \text{children}} \frac{n_c}{n} H(c)
```

- **迴歸樹**：改用「MSE 下降量」決定怎麼切。
- **常見演算法**：ID3（information gain）、C4.5（gain ratio，修正 IG 偏好多值特徵的問題）、CART（Gini、二元切分，也能做迴歸）。
- **Decision Stump**：只切一刀的樹（深度 1），常被拿來當 boosting 的弱學習器。

```mermaid
flowchart TD
    A{"收入 > 50k？"} -->|是| B{"負債比 < 0.4？"}
    A -->|否| C["拒絕"]
    B -->|是| D["核准"]
    B -->|否| E["拒絕"]
```

- **優點**：可解釋性高、直觀；不需要特徵縮放；能處理非線性和交互作用；數值、類別特徵都能用。
- **缺點**：高變異、容易 overfit，需要剪枝（`max_depth`、`min_samples_leaf`、cost-complexity pruning）；資料稍微變動，樹的結構就可能大變；切分邊界只能和座標軸平行。

> 參考：[決策樹以及隨機森林介紹](https://medium.com/jameslearningnote/%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%AC%AC3-5%E8%AC%9B-%E6%B1%BA%E7%AD%96%E6%A8%B9-decision-tree-%E4%BB%A5%E5%8F%8A%E9%9A%A8%E6%A9%9F%E6%A3%AE%E6%9E%97-random-forest-%E4%BB%8B%E7%B4%B9-7079b0ddfbda)、[決策樹 (Decision Tree)](https://blog.csdn.net/yinjieer379/article/details/123225056)

---

## 二、Ensemble Learning

### 類別一：先分別訓練完子模型，最後再組合

#### 1. Stacking

1. 用 **K-fold** 訓練多個 base model（可以是不同種類的模型）。每個 base model 對「沒參與訓練的那一折」做預測，得到 **out-of-fold（OOF）預測**。
2. 把這些 OOF 預測當作特徵，訓練一個 **meta-model**（通常用簡單的模型，例如 logistic regression），由它決定怎麼組合出最終預測。

```mermaid
flowchart LR
    D["訓練資料"] --> M1["Base model 1"] & M2["Base model 2"] & M3["Base model 3"]
    M1 & M2 & M3 -->|"OOF 預測"| META["Meta-model"]
    META --> P["最終預測"]
```

- **優點**：通常能擠出最好的表現，也能結合不同類型的模型。
- **缺點**：流程複雜、訓練慢、難解釋；沒有用 OOF 預測的話，會有資料洩漏（leakage）。

> 參考：[Stacking 堆疊法](https://blog.csdn.net/weixin_46803857/article/details/128700297)

#### 2. Blending

- 從訓練資料切出一份 **holdout set**（例如 10–20%）。base model 用剩下的資料訓練，對 holdout set 做預測，meta-model 再用這些預測來訓練。
- **優點**：比 Stacking 簡單，不用做 CV，比較不容易洩漏。
- **缺點**：meta-model 只看得到 holdout 那一小份資料，容易 overfit 到 holdout set。

> [!WARNING]
> 舊筆記寫「Blending 是 Stacking 的簡化、進化版」。Blending 是 **簡化版**（用 holdout 取代 K-fold），不是進化版。

> 參考：[Blending 混合法](https://blog.csdn.net/weixin_46803857/article/details/128706208)

### 類別二：一邊訓練子模型，一邊組合

#### 1. Bagging（Bootstrap Aggregating）

- 用 **bootstrap**（抽出放回）抽 $B$ 組、每組 $n$ 筆的樣本，平行訓練 $B$ 個模型。分類用多數決，迴歸取平均。
- **主要效果是降低 variance**，最適合本身高變異的模型（例如沒剪枝的深樹）。
- 每份 bootstrap 樣本大約有 $(1-1/n)^n \to 1/e \approx 36.8\%$ 的資料沒被抽到。這些 **OOB（out-of-bag）樣本** 可以直接拿來當驗證集。

```mermaid
flowchart LR
    D["原始資料"] --> B1["Bootstrap 1"] & B2["Bootstrap 2"] & B3["Bootstrap B"]
    B1 --> M1["模型 1"]
    B2 --> M2["模型 2"]
    B3 --> M3["模型 B"]
    M1 & M2 & M3 --> V["投票 / 平均"]
```

> 參考：[Bagging 演算法最全解析](https://blog.csdn.net/weixin_40803688/article/details/107022171)

#### 2. Boosting

- 和 Bagging 一樣是把多個弱學習器組合成強學習器，差別是：**Bagging 平行訓練，Boosting 串連訓練**。每一輪都把重點放在前一輪做錯的地方，最後加權組合。概念是「知錯能改的三個臭皮匠，勝過一個諸葛亮」。
- **主要效果是降低 bias**，所以常用淺樹（弱學習器）當子模型。
- **缺點**：因為會一直加強做錯的資料，**對雜訊和離群值很敏感**；訓練輪數太多也會 overfit，要搭配 learning rate 和 early stopping。

```mermaid
flowchart LR
    D["資料"] --> M1["模型 1"] -->|"做錯的樣本權重 ↑"| M2["模型 2"] -->|"做錯的樣本權重 ↑"| M3["模型 3"]
    M1 & M2 & M3 --> S["加權組合"]
```

> 參考：[Bagging 與 Boosting 的差異與聯繫](https://blog.csdn.net/qq_31267769/article/details/108311743)

#### 3. AdaBoost

AdaBoost 是 **最經典的 Boosting 演算法**（等價於最小化 exponential loss）。舊筆記說它是「Boosting 的改進型」，不太精確。

每一輪 $t$ ：

```math
\varepsilon_t = \frac{\sum_i w_i \,\mathbb 1[h_t(x_i)\ne y_i]}{\sum_i w_i},
\qquad
\alpha_t = \frac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t}
```

```math
w_i \leftarrow w_i \cdot \exp\!\big(-\alpha_t\, y_i\, h_t(x_i)\big)
\quad\text{（做錯的樣本權重變大，做對的變小，再正規化）}
```

最終模型： $H(x) = \text{sign}\left(\sum_t \alpha_t h_t(x)\right)$ 。準確率越高的弱學習器， $\alpha_t$ 越大。

- **直覺**（林軒田）：調整權重，讓上一輪的分類器 $h_t$ 在新權重下的錯誤率 **剛好等於 0.5**（跟亂猜一樣）。這樣下一個分類器就被迫學到不一樣的東西，子模型之間才會有多樣性。
- **優點**：簡單、超參數少。**缺點**：exponential loss 對雜訊和離群值非常敏感。

> 參考：[Ensemble learning 之 Bagging、Boosting 和 AdaBoost](https://chih-sheng-huang821.medium.com/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-ensemble-learning%E4%B9%8Bbagging-boosting%E5%92%8Cadaboost-af031229ebc3)

#### 4. Gradient Boosting

每一輪用新的模型 $h_m$ 去擬合 **loss 對目前預測的負梯度**（pseudo-residual），再加到模型上：

```math
r_i = -\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)},
\qquad
F_m(x) = F_{m-1}(x) + \eta\, h_m(x)
```

- 當 $L$ 是 MSE 時， $r_i = y_i - F(x_i)$ ，剛好就是殘差，所以才會有「擬合殘差」的直覺說法。
- 換成其他可微分的 loss（log loss、Huber 等），同一套方法就能處理 Regression / Classification / Ranking。
- $\eta$ 是 **shrinkage（learning rate）**：小 $\eta$ 搭配多棵樹，泛化通常比較好。
- **步驟**：
  1. 初始化 $F_0$ （例如所有 $y$ 的平均）；
  2. 算出目前模型的 pseudo-residual，訓練 $h_1$ 擬合它；
  3. 更新 $F_1 = F_0 + \eta h_1$ ，再算新的 pseudo-residual，訓練 $h_2$ ……；
  4. 重複到指定的輪數，或驗證集的表現不再進步（early stopping）。

> 參考：[Gradient Boosting 簡介](https://medium.com/@cwchang/gradient-boosting-%E7%B0%A1%E4%BB%8B-f3a578ae7205)

---

## 三、Aggregation Model 延伸

### 1. Random Forest

Bagging + Decision Tree，再加上 **每次分裂時只從隨機挑出的部分特徵裡選**（分類常用 $\sqrt d$ 個），讓樹之間的相關性降低，平均後的變異就更小。

```mermaid
flowchart LR
    D["資料"] --> T1["樹 1<br/>bootstrap + 隨機特徵"] & T2["樹 2<br/>bootstrap + 隨機特徵"] & T3["樹 k<br/>bootstrap + 隨機特徵"]
    T1 & T2 & T3 --> V["多數決 / 平均"]
```

- **步驟**：
  1. 用 bootstrap 抽出大小為 $n$ 的樣本；
  2. 訓練一棵樹，每個節點隨機選 $d$ 個特徵，從中找最佳切分；
  3. 重複 $k$ 次；
  4. 分類用多數決，迴歸取平均。
- **主要超參數**：
  - `n_estimators`：樹越多越穩定，**樹變多不會 overfit**，只是效益遞減、運算變慢；
  - `max_features`：每次分裂可選的特徵數；
  - `max_depth`、`min_samples_leaf`：控制每棵樹的複雜度。
- **特徵重要性**：impurity-based importance 會偏好高基數（取值很多）的特徵，permutation importance 比較可靠。

> [!WARNING]
> 舊筆記寫「需要關心的參數主要只有 `n_estimators`」。`max_features` 和樹的深度相關參數同樣重要。

> 參考：[隨機森林 (Random Forest)](https://medium.com/chung-yi/ml%E5%85%A5%E9%96%80-%E5%8D%81%E4%B8%83-%E9%9A%A8%E6%A9%9F%E6%A3%AE%E6%9E%97-random-forest-6afc24871857)、[分類演算法之隨機森林](https://blog.csdn.net/ex_6450/article/details/126150219)、[隨機森林詳解](https://blog.csdn.net/weixin_41907245/article/details/120037954)

### 2. Gradient Boosting Decision Tree（GBDT）

- Gradient Boosting + 迴歸樹。即使是分類問題，每棵樹擬合的也是梯度（連續值），所以用的是迴歸樹。
- 以迴歸為例：第一棵樹分完之後，用各葉節點的平均值算出殘差；下一棵樹接著擬合這些殘差，再算新的殘差，一棵接一棵。
- **控制 overfitting**：`n_estimators`、`learning_rate`、`max_depth`、`subsample`、early stopping。

> [!WARNING]
> 舊筆記寫「直到所有人的殘差都變成 0」。訓練資料的殘差全部變 0 就是 **overfitting**。實務上要用驗證集做 early stopping。

> 參考：[Gradient boost 與 AdaBoost 簡單區別](https://blog.csdn.net/LIYUAN123ZHOUHUI/article/details/66968406)、[Gradient Boosting (1)](https://medium.com/@gary1346aa/%E6%A9%9F%E6%A2%B0%E5%AD%B8%E7%BF%92-gradient-boosting-1-272e8d7b17e1)

### 3. XGBoost

GBDT 的工程化與正規化版本，核心有三點：

**(1) 二階泰勒展開 + 正規化的目標函數**。第 $t$ 棵樹 $f$ 的目標：

```math
\mathcal L^{(t)} \approx \sum_i \Big[g_i f(x_i) + \tfrac12 h_i f(x_i)^2\Big] + \gamma T + \tfrac12\lambda\sum_{j=1}^{T} w_j^2
```

其中 $g_i$ 、 $h_i$ 是 loss 的一階、二階導數， $T$ 是葉子數， $w_j$ 是葉子的輸出值。

**(2) 最佳葉子權重與分裂增益有封閉解**（ $G$ 、 $H$ 是落在該葉子的 $g$ 、 $h$ 總和）：

```math
w_j^{\ast} = -\frac{G_j}{H_j+\lambda},
\qquad
\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma
```

$\gamma$ 是「多一片葉子」的懲罰：Gain 小於 0 就不切，等於內建剪枝。

**(3) 找切分點的方法**：

| 方法 | 做法 | 特性 |
|---|---|---|
| Exact greedy | 對每個特徵的 **每個取值** 都算一次 Gain，選最大的 | 最精確，但資料大時很慢 |
| Approximate | 只在 **分位數切點** 上算 Gain。切點用 weighted quantile sketch 產生，以 $h_i$ 當權重 | 快很多，精確度損失小 |
| Hist | 先把特徵值分箱成直方圖，只在箱子邊界試切（和 LightGBM 類似） | 最快、最省記憶體 |

> [!NOTE]
> **舊筆記「沒有很懂」的部分**：Approximate algorithm 的意思是「不必試每一個值，只試幾個代表性切點」。為什麼用 $h_i$ 當分位數的權重？因為目標函數可以改寫成以 $h_i$ 為權重的加權平方誤差， $h_i$ 越大的樣本對 loss 的影響越大，所以切點應該依 $h_i$ 的分佈來決定，而不是依樣本數。
>
> 另外，**「Greedy」的意思是「每次只選當下最好的切分」**（局部最佳）。舊筆記說它是「暴力搜尋」並不精確：exact greedy 確實會窮舉所有候選切點，但 greedy 指的是逐層做局部最佳決策這件事。

**其他特點**：
- sparsity-aware：缺失值會自動學一個預設走向；
- shrinkage、column subsampling；
- 在特徵層級平行運算、cache-aware 存取。

> 參考：[XGBoost 簡介：陳天奇論文筆記](https://zhuanlan.zhihu.com/p/580202662)、[XGBoost](https://fuhailin.github.io/XGBoost/)、[XGBoost 演算法介紹](https://blog.csdn.net/qq_18293213/article/details/123965029)

### 4. LightGBM

GBDT 的高效實作，速度快、記憶體用量低：

- **Histogram-based**：特徵先分箱，只在箱子邊界找切點。兄弟節點的直方圖可以用「父節點 − 另一個子節點」直接算出來，省一半計算。
- **Leaf-wise（best-first）成長**：每次挑「分裂增益最大」的葉子去切。XGBoost 預設是 level-wise，一層一層切。葉子數相同時 leaf-wise 的 loss 更低，但小資料容易 overfit，要用 `num_leaves`、`max_depth`、`min_data_in_leaf` 限制。
- **GOSS（Gradient-based One-Side Sampling）**：梯度大的樣本（還沒學好）資訊量大。保留梯度最大的前 $a\%$ ，再從剩下的樣本隨機抽 $b\%$ ，抽到的小梯度樣本權重乘上 $\frac{1-a}{b}$ ，讓資料分佈的估計維持不偏。
- **EFB（Exclusive Feature Bundling）**：把很少同時非零的稀疏特徵（例如 one-hot）綁成一個特徵，減少特徵數。
- 原生支援類別特徵。

> [!WARNING]
> 舊筆記寫 GOSS「省略掉梯度較小的資料點」。小梯度的樣本是 **抽樣保留一部分並放大權重**，不是全部丟掉，否則資料分佈會被扭曲。

> 參考：[LightGBM 介紹與原理](https://chwang12341.medium.com/machine-learning-%E7%B5%A6%E8%87%AA%E5%B7%B1%E7%9A%84%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-kaggle%E7%AB%B6%E8%B3%BD%E5%BF%85%E5%82%99-86305848a0c4)、[LightGBM 實作演練](https://chwang12341.medium.com/machine-learning-%E7%B5%A6%E8%87%AA%E5%B7%B1%E7%9A%84%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-kaggle%E7%AB%B6%E8%B3%BD%E5%BF%85%E5%82%99-f295aaf8368c)、[輕量化的梯度提升機 - LightGBM](https://ithelp.ithome.com.tw/articles/10274577)

### 5. CatBoost

- **特點**：
  - **Ordered target statistics**：把類別特徵轉成目標值的統計量（target encoding），但只用隨機排列中「排在前面」的樣本來算，避免 target leakage；
  - **Ordered boosting**：減少 gradient boosting 的 prediction shift（用同一批資料算梯度又訓練造成的偏差）；
  - **對稱樹（oblivious trees）**：同一層的所有節點用同一個切分條件，推論很快，也有正規化效果。
- **適用**：類別特徵很多（例如使用者 ID、商品類別、地區）的表格資料；預設參數就有不錯的表現。
- **缺點**：CPU 上訓練有時比 LightGBM 慢；模型比較不直觀。

### XGBoost vs. LightGBM vs. CatBoost

| | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| 樹的成長方式 | level-wise（預設） | leaf-wise | 對稱樹 |
| 找切分點 | exact / approx / hist | histogram + GOSS | histogram |
| 類別特徵 | 傳統上要自己編碼（新版也支援原生類別特徵） | 原生支援 | 原生支援（ordered TS），是主要強項 |
| 亮點 | 正規化目標、缺失值處理 | 速度、大資料 | 類別特徵、預設參數就很好 |

> 參考：[從結構到效能，一文概述 XGBoost、Light GBM 和 CatBoost 的同與不同](https://www.jiqizhixin.com/articles/2018-03-18-4)
