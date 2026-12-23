# 深度學習訓練基礎：Gradient Descent、Backpropagation、梯度消失 / 爆炸、Over/Underfitting

## 速記

- **更新公式**： $W \leftarrow W - \eta \,\partial L / \partial W$ 。learning rate 太大會震盪或發散，太小會收斂很慢。
- **Backprop** = 由輸出往輸入套 chain rule，並重複利用已經算好的中間梯度，所以計算量和一次 forward 差不多。
- **梯度消失 / 爆炸**：反向傳播時，梯度是很多層 **權重 × 激活函數導數** 的連乘。連乘的值 < 1 會指數衰減，> 1 會指數爆炸。
- **對策**：ReLU、He / Xavier 初始化、BN / LN、residual connection、gradient clipping、LSTM / GRU。
- **Overfit**：train loss 低、val loss 高。**Underfit**：兩者都高。

---

## 1. 什麼是 Deep Learning？和傳統 ML 差在哪？

- Deep learning 就是 **很多層** 的類神經網路：每一層有很多神經元，每個神經元做 $z = Wx + b$ ，再經過激活函數 $a = \sigma(z)$ ，把結果傳給下一層，最後輸出到 output layer。
- 訓練方式：定義 loss function 作為模型追求的目標，用 **backpropagation** 算出 loss 對每個權重的梯度，再用 **gradient descent** 更新權重，找出讓 loss 最小的參數。

| | 傳統 ML | Deep Learning |
|---|---|---|
| 特徵 | 依賴人工設計（feature engineering） | 端到端，自動學出表徵（representation） |
| 資料量 | 少量資料也能有不錯的表現 | 需要大量資料（或預訓練模型） |
| 擅長的資料 | **表格資料**（GBDT 常常還是最強） | **非結構資料**：影像、文字、語音 |
| 運算資源 | CPU 就夠 | 通常需要 GPU |
| 可解釋性 | 較高（線性模型、樹） | 較低，要靠 XAI 工具 |

---

## 2. Gradient Descent

### 步驟

1. 設定初始值 $W_0$ 。
2. 計算 loss 對 $W$ 的微分（梯度）。
3. 往梯度的 **反方向** 更新：

```math
W_{t+1} = W_t - \eta \,\frac{\partial L}{\partial W}\bigg|_{W_t}
```

   一次走多大步，取決於 (a) 梯度的大小 (b) learning rate $\eta$ 的大小。

4. 停止條件：
   - 梯度趨近 0（到達極值點）；
   - 達到設定的迭代次數上限；
   - 驗證集的 loss 不再下降（early stopping）。

BGD / SGD / mini-batch 的差異和各種 optimizer，見 [激活函數與優化器](02-activation-and-optimizer.md#二optimizer)。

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

> [!NOTE]
> 深度學習的 loss 不是凸函數，GD 可能停在局部最小值或 **鞍點**（saddle point）。在高維空間裡，鞍點比局部最小值常見得多。Momentum、Adam 這類 optimizer 能幫忙跨過去。

---

## 3. Backpropagation

利用 **chain rule**，從 loss 一路往輸入層算回去。每一層的梯度都可以重複利用上一層已經算好的結果（概念上就是 dynamic programming），所以算出所有參數的梯度，成本和一次 forward pass 差不多。

### 計算範例：單一神經元

設定： $x = 1$ ， $w = 0.5$ ， $b = 0$ ，真實值 $y = 1$ 。 $z = wx + b$ ， $a = \sigma(z)$ ， $L = \frac12(a-y)^2$ 。

**Forward**：

```math
z = 0.5, \quad a = \sigma(0.5) \approx 0.6225, \quad L = \tfrac12(0.6225-1)^2 \approx 0.0713
```

**Backward**（chain rule）：

```math
\frac{\partial L}{\partial w}
= \underbrace{\frac{\partial L}{\partial a}}_{a-y\,=\,-0.3775}
\cdot \underbrace{\frac{\partial a}{\partial z}}_{a(1-a)\,=\,0.2350}
\cdot \underbrace{\frac{\partial z}{\partial w}}_{x\,=\,1}
\approx -0.0887
```

**更新**（ $\eta = 0.5$ ）： $w \leftarrow 0.5 - 0.5 \times (-0.0887) \approx 0.5444$ 。

注意 $\sigma'(z) = a(1-a) \le 0.25$ ：每經過一層 sigmoid，梯度至少被乘上 0.25，這就是 sigmoid 網路容易梯度消失的原因。

### 一般式（矩陣形式）

令 $\delta^{(l)} = \partial L / \partial z^{(l)}$ ：

```math
\delta^{(l)} = \left(W^{(l+1)\top}\delta^{(l+1)}\right) \odot \sigma'\!\left(z^{(l)}\right),
\qquad
\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)}\, a^{(l-1)\top}
```

---

## 4. 梯度消失（Vanishing）與梯度爆炸（Exploding）

### 原因

由上面的一般式，第 $l$ 層的梯度是後面所有層的 **權重矩陣 × 激活函數導數** 的連乘。

- 連乘的值一直小於 1 → 梯度隨層數 **指數衰減** → 梯度消失。前幾層幾乎學不到東西，loss 卡住不動。
- 連乘的值一直大於 1 → 梯度 **指數成長** → 梯度爆炸。權重更新幅度巨大，loss 變成 NaN / inf。
- Sigmoid 的導數最大只有 0.25，tanh 最大 1，所以深層的 sigmoid / tanh 網路特別容易梯度消失。

> [!WARNING]
> 舊筆記只說「激活函數的切線斜率大於 1 會爆炸、小於 1 會消失」。實際上 **權重本身的大小** 也一起連乘，權重初始化不好時，就算用 ReLU 也可能爆炸或消失。

**RNN 的情況不一樣**：MLP / CNN 每一層有各自的參數，梯度也各算各的。RNN 在每個 time step **共用同一組權重**，最終的梯度 $g$ 是各個 time step 梯度 $g_t$ 的總和；長距離的 $g_t$ 要連乘很多次 $W_{hh}$ ，所以長期依賴很難學。

### 解決方法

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

> [!NOTE]
> **Dying ReLU**：輸入一直落在負區間的神經元，輸出永遠是 0，梯度也是 0，就再也不會更新。常見原因是 learning rate 太大或初始化不好。解法：Leaky ReLU / PReLU、降低 learning rate。

> 參考：[梯度消失與梯度爆炸產生原因及解決方法](https://blog.csdn.net/u013069552/article/details/108307491)

---

## 5. Overfitting 與 Underfitting

- **Underfitting（高 bias）**：模型太簡單，連訓練資料都學不好。
- **Overfitting（高 variance）**：模型把訓練資料的雜訊也背下來，遇到沒看過的資料就表現差。
- 畫 **learning curve**（train / val loss 隨 epoch 的變化）就能判斷：

| 狀況 | train loss | val loss | 對策 |
|---|---|---|---|
| Underfit | 高 | 高 | 加大模型、加特徵、訓練更久、減少正規化、調高 learning rate |
| Overfit | 低 | 高（而且開始上升） | 增加資料 / data augmentation、L2 / weight decay、dropout、early stopping、簡化模型 |
| 剛好 | 低 | 低，且和 train 接近 | — |

---

## 6. 模型訓練思路

1. **先確認資料**：label 品質、有沒有洩漏（leakage）、切分方式是否合理（時間序列要依時間切）。
2. **選對 loss 和指標**：要和業務目標一致，例如不平衡資料不要看 accuracy。
3. **先跑 baseline**：用已知可行的架構 + 預設 optimizer（Adam / AdamW），先拿到一個參考分數。
4. **Sanity check**：先讓模型 **overfit 一個很小的 batch**（loss 應該降到接近 0）。做不到代表 pipeline 有 bug。
5. **先調 learning rate**：它通常是影響最大的超參數，可以用 LR finder，搭配 warmup、cosine decay 等 schedule。
6. **看 learning curve**：依上一節的表判斷是 overfit 還是 underfit，再決定下一步。
7. **一次只改一個變因**：固定 random seed，記錄每次實驗（例如 MLflow、W&B），才知道是哪個改動有效。
