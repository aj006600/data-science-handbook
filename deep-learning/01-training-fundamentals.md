# 深度學習訓練基礎：Gradient Descent、Backpropagation、梯度消失 / 爆炸、Over/Underfitting

## 1. 什麼是 Deep Learning？和傳統 ML 差在哪？

**是什麼**：很多層的神經網路。訓練只有三步：

1. 寫出一個有未知參數 $\theta$ 的 function（就是模型）；
2. 定義 loss，用來判斷一組 $\theta$ 好不好；
3. Optimization：找出讓 loss 最小的 $\theta^*$ 。用 **backpropagation** 算梯度，再用 **gradient descent** 更新。

| | 傳統 ML | Deep Learning |
|---|---|---|
| 特徵 | 依賴人工設計（feature engineering） | 端到端，自動學出表徵（representation） |
| 資料量 | 少量資料也能有不錯的表現 | 需要大量資料（或預訓練模型） |
| 擅長的資料 | **表格資料**（GBDT 常常還是最強） | **非結構資料**：影像、文字、語音 |
| 運算資源 | CPU 就夠 | 通常需要 GPU |
| 可解釋性 | 較高（線性模型、樹） | 較低，要靠 XAI 工具 |

---

## 2. Gradient Descent

**是什麼**：找讓 loss 最小的參數。算出 loss 對參數的斜率（梯度），往下坡方向（梯度的反方向）走一小步，重複到走不動為止。

```math
W_{t+1} = W_t - \eta \,\frac{\partial L}{\partial W}
```

```mermaid
flowchart LR
    A["隨機初始化 W"] --> B["算梯度 ∂L/∂W"] --> C["W ← W − η × 梯度"] --> D{"該停了嗎？"}
    D -->|"還沒"| B
    D -->|"梯度≈0 / 次數到了 /<br/>val loss 不再下降"| E["停止"]
```

- **Learning rate $\eta$** ：太大會在谷底兩側來回震盪、甚至發散；太小走得很慢。通常是影響最大的超參數。
- **走不動不一定是到谷底**：梯度為 0 的點（critical point）可能是 local minimum，也可能是 **saddle point**（鞍點，旁邊還有路可走）。參數維度很高時，saddle point 比 local minimum 常見得多。
- **Loss 不降也不一定是梯度為 0**：可能只是在山谷兩側來回震盪 → 用 adaptive learning rate（Adam）。
- **Batch**：每次只拿一小批資料算梯度、更新一次。小 batch 的梯度比較 noisy，反而有助於跳出 critical point、泛化也比較好；大 batch 可以平行運算，跑完一個 epoch 比較快。
- 各種 optimizer（Momentum、Adam……）見 [激活函數與優化器](02-activation-and-optimizer.md#二optimizer)。

<details>
<summary>詳細</summary>

### 停止條件

- 梯度趨近 0（到達 critical point）；
- 達到設定的迭代次數上限；
- 驗證集的 loss 不再下降（early stopping）。

### 計算範例：learning rate 的影響

$L(w) = (w-3)^2$ ，梯度 $\frac{dL}{dw} = 2(w-3)$ ， $w_0 = 0$ ， $\eta = 0.1$ ：

| t | $w_t$ | 梯度 $2(w_t-3)$ | $w_{t+1} = w_t - 0.1 \times$ 梯度 |
|---|---|---|---|
| 0 | 0 | −6 | 0.6 |
| 1 | 0.6 | −4.8 | 1.08 |
| 2 | 1.08 | −3.84 | 1.464 |

一般式是 $w_{t+1} - 3 = (1 - 2\eta)(w_t - 3)$ ：

- $0 \lt \eta \lt 0.5$ ：單調收斂到 3；
- $0.5 \lt \eta \lt 1$ ：在 3 的兩側來回震盪，但仍會收斂；
- $\eta = 1$ ：在 0 和 6 之間來回跳，永遠不收斂；
- $\eta \gt 1$ ：發散。

### 怎麼分辨 local minimum 和 saddle point

在 critical point 附近把 loss 做二階泰勒展開，梯度那一項是 0，只剩 Hessian $H$ （二階微分）那一項：

- $H$ 的特徵值 **全部為正** → local minimum；
- **全部為負** → local maximum；
- **有正有負** → saddle point，沿著負特徵值的特徵向量走，loss 還能再降。

實務上不會真的去算 Hessian（太貴），而是靠小 batch 的 noise 和 momentum 自然跨過 saddle point。

### Batch size 的取捨

| | 小 batch | 大 batch |
|---|---|---|
| 每次更新 | 快，但梯度 noisy | 慢（沒有 GPU 時），梯度穩定 |
| 一個 epoch 的時間（有 GPU） | 比較長（更新次數多） | 比較短（平行運算） |
| 優化 | noise 幫忙跳出 critical point | 容易卡住 |
| 泛化 | 比較好（傾向停在平坦的盆地） | 比較差（傾向停在狹窄的峽谷） |

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（類神經網路訓練不起來怎麼辦）

</details>

---

## 3. Backpropagation

**是什麼**：有效率地算出「loss 對每個參數的梯度」。先 forward 算出每一層的輸出，再從 loss 往回，用 **chain rule** 一層層把梯度乘回去；每層都重複利用後面那層算好的結果，所以成本和一次 forward 差不多。

```mermaid
flowchart LR
    W["w"] --> Z["z = wx + b"] --> A["a = σ(z)"] --> L["Loss"]
    L -.->|"∂L/∂a"| A
    A -.->|"∂a/∂z"| Z
    Z -.->|"∂z/∂w"| W
```

```math
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w}
```

- 實線是 forward，虛線是 backward：每往回一層就多乘一個導數。
- Sigmoid 的導數最大只有 0.25：每經過一層 sigmoid，梯度至少縮小 4 倍 → 這就是 [梯度消失](#4-梯度消失vanishing與梯度爆炸exploding) 的來源。

<details>
<summary>詳細</summary>

### 計算範例：單一神經元

設定： $x = 1$ ， $w = 0.5$ ， $b = 0$ ，真實值 $y = 1$ 。 $z = wx + b$ ， $a = \sigma(z)$ ， $L = \frac12(a-y)^2$ 。

**Forward**：

$`\displaystyle z = 0.5, \quad a = \sigma(0.5) \approx 0.6225, \quad L = \tfrac12(0.6225-1)^2 \approx 0.0713`$

**Backward**（chain rule）：

$`\displaystyle \frac{\partial L}{\partial w} = \underbrace{\frac{\partial L}{\partial a}}_{a-y\,=\,-0.3775} \cdot \underbrace{\frac{\partial a}{\partial z}}_{a(1-a)\,=\,0.2350} \cdot \underbrace{\frac{\partial z}{\partial w}}_{x\,=\,1} \approx -0.0887`$

**更新**（ $\eta = 0.5$ ）： $w \leftarrow 0.5 - 0.5 \times (-0.0887) \approx 0.5444$ 。

### 一般式（矩陣形式）

令 $\delta^{(l)} = \partial L / \partial z^{(l)}$ ：

$`\displaystyle \delta^{(l)} = \left(W^{(l+1)\top}\delta^{(l+1)}\right) \odot \sigma'\!\left(z^{(l)}\right), \qquad \frac{\partial L}{\partial W^{(l)}} = \delta^{(l)}\, a^{(l-1)\top}`$

每一層的 $\delta$ 都由後一層的 $\delta$ 算出來（概念上就是 dynamic programming）。

</details>

---

## 4. 梯度消失（Vanishing）與梯度爆炸（Exploding）

**為什麼會發生**：backprop 時，前面那層的梯度 = 後面每一層「權重 × 激活函數導數」的 **連乘**。乘的數一直小於 1 → 梯度指數變小（**消失**，前面幾層學不動）；一直大於 1 → 指數變大（**爆炸**，loss 變成 NaN）。

```mermaid
flowchart RL
    L["Loss"] -->|"× W₄ σ′"| H4["第 4 層"] -->|"× W₃ σ′"| H3["第 3 層"] -->|"× W₂ σ′"| H2["第 2 層"] -->|"× W₁ σ′"| H1["第 1 層<br/>梯度 = 一路連乘"]
```

- **Sigmoid / tanh 最容易消失**：導數最大分別只有 0.25、1。
- **不只是激活函數**：權重本身的大小也一起連乘，初始化不好時，就算用 ReLU 也可能爆炸或消失。
- **RNN 更嚴重**：每個時間點都乘同一個 $W_{hh}$ ，序列越長乘越多次。
- **解法**：
  - **ReLU**（正區間導數為 1）
  - **He / Xavier 初始化**（讓每層輸出的變異數穩定）
  - **BN / LN**
  - **Residual connection**（梯度走捷徑直接往回）
  - **Gradient clipping**（爆炸時把梯度縮小）
  - **LSTM / GRU**（RNN 用加法更新記憶）

<details>
<summary>詳細</summary>

| 方法 | 主要解決 | 說明 |
|---|---|---|
| ReLU 家族 | 消失 | $x \gt 0$ 時導數為 1。缺點是 dying ReLU，可改用 Leaky ReLU、GELU |
| 好的權重初始化 | 兩者 | 讓每層輸出的變異數維持穩定。Xavier： $Var(W)=\frac{2}{n_{in}+n_{out}}$ （tanh / sigmoid）；He： $Var(W)=\frac{2}{n_{in}}$ （ReLU） |
| Batch / Layer Normalization | 兩者 | 穩定每層輸入的分佈，可以用較大的 learning rate（見 [Normalization](03-normalization-and-dropout.md)） |
| Residual connection | 消失 | 提供恆等路徑讓梯度直接往回流（ResNet、Transformer） |
| Gradient clipping | 爆炸 | 梯度的 norm 超過閾值時等比例縮小，RNN / Transformer 常用 |
| 權重正規化（L2 / weight decay） | 爆炸 | 限制權重變大 |
| LSTM / GRU | RNN 的梯度消失 | cell state 用 **加法** 更新，梯度比較不會衰減；但序列非常長時仍然會消失 |
| 降低 learning rate / warmup | 爆炸 | 訓練初期先用小 learning rate |

- **RNN 的梯度**：MLP / CNN 每一層有各自的參數。RNN 每個 time step **共用同一組權重**，最終的梯度是各個 time step 梯度的總和；長距離的那幾項要連乘很多次 $W_{hh}$ ，所以長期依賴很難學。
- **Dying ReLU**：輸入一直落在負區間的神經元，輸出永遠是 0，梯度也是 0，就再也不會更新。常見原因是 learning rate 太大或初始化不好。解法：Leaky ReLU / PReLU、降低 learning rate。

> 參考：[梯度消失與梯度爆炸產生原因及解決方法](https://blog.csdn.net/u013069552/article/details/108307491)

</details>

---

## 5. Overfitting 與 Underfitting

**怎麼判斷**：先看 **training loss**，再看 **validation loss**，問題出在哪就對症下藥。

```mermaid
flowchart TB
    A{"training loss 大？"} -->|"大"| B{"深的模型比淺的還差？"}
    B -->|"是"| C["Optimization 沒做好<br/>調 learning rate、換 optimizer"]
    B -->|"否"| D["Model bias（underfitting）<br/>模型加大、加特徵"]
    A -->|"小"| E{"validation loss 大？"}
    E -->|"大"| F["Overfitting<br/>加資料、限制模型"]
    E -->|"小"| G["完成"]
```

- **Model bias 還是 optimization？** training loss 降不下來時，先跑一個淺的模型（或非 DL 方法）當參考。深的模型彈性明明比較大，loss 卻比淺的高 → 是 optimization 的問題，不是模型不夠大。
- **Overfitting**：模型彈性太大，在沒看過的地方亂畫。解法：
  - **加資料**，或做 data augmentation（翻轉、裁切等，要合理）；
  - **限制模型**：減少參數、共用參數（像 CNN）、少用特徵、early stopping、regularization、dropout。
- **限制太多又會變成 model bias**：用 validation set（或 N-fold CV）挑模型，不要依 test set 的分數挑。
- **Mismatch**：訓練和測試資料的分佈本來就不一樣，加資料也沒用，要靠對資料的理解處理。

<details>
<summary>詳細</summary>

| 狀況 | train loss | val loss | 對策 |
|---|---|---|---|
| Underfit | 高 | 高 | 加大模型、加特徵、訓練更久、減少正規化、調高 learning rate |
| Overfit | 低 | 高（而且開始上升） | 增加資料 / data augmentation、L2 / weight decay、dropout、early stopping、簡化模型 |
| 剛好 | 低 | 低，且和 train 接近 | — |

- **Bias-complexity trade-off**：模型越複雜，training loss 越低；validation loss 先降後升，選在轉折點附近。
- **N-fold cross validation**：把訓練資料切成 N 份，輪流拿一份當 validation，N 次的結果平均後挑模型，最後用全部訓練資料重新訓練選出來的模型。

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（機器學習任務攻略）

</details>

---

## 6. 模型訓練思路

1. **先確認資料**：label 品質、有沒有洩漏（leakage）、切分方式是否合理（時間序列要依時間切）。
2. **選對 loss 和指標**：要和業務目標一致，例如不平衡資料不要看 accuracy。
3. **先跑 baseline**：用已知可行的架構 + 預設 optimizer（Adam / AdamW），先拿到一個參考分數。
4. **Sanity check**：先讓模型 **overfit 一個很小的 batch**（loss 應該降到接近 0）。做不到代表 pipeline 有 bug。
5. **先調 learning rate**：它通常是影響最大的超參數，可以用 LR finder，搭配 warmup、cosine decay 等 schedule。
6. **看 learning curve**：依上一節的流程圖判斷是 optimization、model bias 還是 overfitting，再決定下一步。
7. **一次只改一個變因**：固定 random seed，記錄每次實驗（例如 MLflow、W&B），才知道是哪個改動有效。
