# Shape 與參數量計算

先記住每種層「參數量為什麼是這個數」，公式就不用硬背。

## 一、全連接層（Dense / Linear）

- **Shape**： $(B, F) \to (B, U)$ （ $B$ ：batch size、 $F$ ：輸入特徵數、 $U$ ：神經元數）。
- **參數量**： $F \cdot U + U$ 。每個輸出神經元都連到每個輸入，再加一個 bias。

<details>
<summary>詳細</summary>

- 權重矩陣的 shape 在不同框架裡是反過來的：Keras 是 $(F, U)$ ，PyTorch `nn.Linear` 的 `weight` 是 $(U, F)$ （out_features, in_features）。
- **例**：輸入 784 → Dense(128) → Dense(10)： $(784 \cdot 128 + 128) + (128 \cdot 10 + 10) = 100{,}480 + 1{,}290 = 101{,}770$ 。

</details>

---

## 二、CNN

**輸出大小**（ $k$ ：kernel size、 $p$ ：padding、 $s$ ：stride）：

```math
H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1
```

- **有餘數時無條件捨去（floor）**，不是進位。
- **參數量**： $(k_h k_w C_{in} + 1) \cdot C_{out}$ 。每個 filter 看所有輸入 channel、再加一個 bias，有幾個 filter 就有幾個輸出 channel。**和影像大小無關**，因為同一個 filter 掃過整張圖（權重共享）。
- **Pooling 沒有參數**；kernel size 和 pool size 是兩種不同層的設定。

<details>
<summary>詳細</summary>

### 符號

| 符號 | 意義 |
|---|---|
| kernel size $k$ | 卷積核的大小，通常是 $k_h \times k_w$ |
| filters $C_{out}$ | kernel 的個數 = **輸出的 channel 數** |
| padding $p$ | 在外圍補幾圈值。Keras 可選 `valid`（不補）或 `same`（stride 為 1 時，輸出和輸入一樣大） |
| stride $s$ | 每次滑動幾格（步長） |
| dilation $d$ | kernel 元素之間的間隔（空洞卷積），預設 1 |
| pooling | **另一種層**，有自己的 pool size 和 stride，**沒有參數**。用途：降低解析度、減少運算、緩解 overfitting、降低對位置的敏感度。Max pooling 取最大值，average pooling 取平均 |

### 含 dilation 的完整公式

$`\displaystyle H_{out} = \left\lfloor \frac{H_{in} + 2p - d\,(k_h - 1) - 1}{s} \right\rfloor + 1`$

$W_{out}$ 同理，輸出 shape 是 $(H_{out}, W_{out}, C_{out})$ 。

- **Same padding**（ $s=1$ 、 $k$ 為奇數）： $p = \frac{k-1}{2}$ 。這個公式只在這個條件下成立，不是通用的。

### 例子

- **ResNet 的第一層**：
  - 輸入 224×224×3，Conv 7×7、64 個 filter、stride 2、padding 3 → $\lfloor (224+6-7)/2 \rfloor + 1 = 112$ → **112×112×64**；
  - 接 MaxPool 3×3、stride 2、padding 1 → $\lfloor (112+2-3)/2 \rfloor + 1 = 56$ → **56×56×64**。
- **參數量**：Conv 3×3、 $C_{in}=64$ 、 $C_{out}=128$ ： $(9 \cdot 64 + 1) \cdot 128 = 73{,}856$ 。
- **Depthwise separable conv**（MobileNet）： $k_h k_w C_{in} + C_{in} C_{out}$ （不含 bias），比一般卷積省很多。

</details>

---

## 三、RNN / LSTM

- **Shape**：輸入 $(B, T, F)$ （ $T$ ：序列長度）。**PyTorch 預設是 $(T, B, F)$** ，要設 `batch_first=True` 才是 $(B, T, F)$ 。
- **參數量**：SimpleRNN 是 $U(F + U) + U$ ：輸入和上一步的 hidden state 都要接到 $U$ 個神經元。**LSTM 有 4 組**（3 個 gate + 1 個 candidate），所以乘以 4；**GRU 有 3 組**，乘以 3。

<details>
<summary>詳細</summary>

### 符號

| 符號 | 意義 |
|---|---|
| $B$ | batch size |
| $T$ | 序列長度（time step、window、sequence length） |
| $F$ | 每個時間點的特徵數 |
| $L$ | RNN 層數（只算 RNN 層） |
| $U$ | hidden units |
| $D$ | 方向數（雙向為 2，否則為 1） |

### Shape

| | PyTorch（`batch_first=True`） | Keras |
|---|---|---|
| 輸入 | $(B, T, F)$ （預設 `batch_first=False` 時是 $(T, B, F)$ ） | $(B, T, F)$ |
| 輸出 | $(B, T, D \cdot U)$ | `return_sequences=True`： $(B, T, U)$ ；`False`： $(B, U)$ |
| hidden state $h_n$ | $(D \cdot L, B, U)$ （**不受 `batch_first` 影響**） | `return_state=True` 時回傳 $(B, U)$ |
| cell state $c_n$ | $(D \cdot L, B, U)$ | 同上 |

### 參數量

| 層 | 參數量 | 說明 |
|---|---|---|
| SimpleRNN | $U(F + U) + U$ | |
| LSTM（Keras） | $`4\,[U(F+U) + U]`$ | 4 組 = 3 個 gate + 1 個 candidate |
| LSTM（PyTorch） | $`4\,[UF + U^2 + 2U]`$ | PyTorch 有 `bias_ih`、`bias_hh` 兩組 bias |
| GRU | $`3\,[U(F+U) + U]`$ | Keras 預設 `reset_after=True`、PyTorch 都是兩組 bias： $`3\,[U(F+U) + 2U]`$ |

**例**： $F = 10$ 、 $U = 32$ ：

- Keras： $4 \times (32 \cdot 42 + 32) = 5{,}504$ ；
- PyTorch： $4 \times (320 + 1024 + 64) = 5{,}632$ 。

</details>

---

## 四、Transformer

- **Shape**：每一層輸入、輸出都是 $(B, n, d)$ （ $n$ ：序列長度、 $d$ ：d_model），所以能一直疊。中間的 attention 分數是 $(B, h, n, n)$ ，**這就是 $O(n^2)$ 記憶體的來源**。
- **拆 head**： $(B, n, d)$ → reshape 成 $(B, n, h, d_k)$ → **再** transpose 成 $(B, h, n, d_k)$ ，順序不能反（ $d_k = d / h$ ）。
- **參數量**：一層約 $4d^2$ （ $W_Q, W_K, W_V, W_O$ 四個 $d \times d$ ） $+ 2 d \cdot d_{ff}$ （FFN 兩層）。 $d_{ff} = 4d$ 時約 **$12d^2$** 。
- **BERT-base**（ $d = 768$ 、12 層）≈ **110M**。快速估算 LLM： $12 L d^2$ + embedding。

<details>
<summary>詳細</summary>

### 符號

| 符號 | 意義 |
|---|---|
| $B$ | batch size |
| $n$ | 序列長度（seq_len） |
| $d$ | 隱藏維度（d_model） |
| $h$ | head 數（num_heads） |
| $d_k = d / h$ | 每個 head 的維度 |
| $d_{ff}$ | FFN 隱藏層的維度（通常是 $4d$ ） |

### Multi-Head Attention 的 shape

| 步驟 | 運算 | Shape |
|---|---|---|
| 1 | 輸入 $X$ | $(B, n, d)$ |
| 2 | $`Q = XW_Q,\ K = XW_K,\ V = XW_V`$ （ $W$ 都是 $d \times d$ ） | $(B, n, d)$ |
| 3 | reshape，拆成 $h$ 個 head | $(B, n, h, d_k)$ |
| 4 | transpose，把 head 移到前面 | $(B, h, n, d_k)$ |
| 5 | $\text{scores} = QK^\top / \sqrt{d_k}$ | $(B, h, n, n)$ |
| 6 | $\text{weights} = \text{softmax}(\text{scores})$ （最後一維；需要時先加 mask） | $(B, h, n, n)$ |
| 7 | $\text{out} = \text{weights} \cdot V$ | $(B, h, n, d_k)$ |
| 8 | transpose + reshape，把 head 接回來（concat） | $(B, n, d)$ |
| 9 | 輸出投影 $W_O$ | $(B, n, d)$ |

### Feed-Forward Network 的 shape

$(B, n, d)$ → Linear( $d \to d_{ff}$ ) → $(B, n, d_{ff})$ → 激活函數 → Linear( $d_{ff} \to d$ ) → $(B, n, d)$ 。殘差連接和 LayerNorm 不改變 shape。

### 一層 encoder 的精確參數量

| 子層 | 參數量 |
|---|---|
| Multi-head attention（ $W_Q, W_K, W_V, W_O$ ，含 bias） | $4(d^2 + d)$ |
| FFN（兩層 Linear） | $`2\,d\,d_{ff} + d_{ff} + d`$ |
| 2 個 LayerNorm | $4d$ |
| **合計** | $`4d^2 + 2\,d\,d_{ff} + 9d + d_{ff}`$ |

### BERT-base 的拆解

$d=768$ 、 $d_{ff}=3072$ 、12 層、詞彙表 30,522：

- 每層 7,087,872 個參數，12 層共 85,054,464；
- Embedding（token + position + segment + LayerNorm）23,837,184；
- Pooler 590,592；
- **總計 109,482,240 ≈ 110M**。

</details>

---

## 五、其他層的參數量

| 層 | 參數量 | 說明 |
|---|---|---|
| BatchNorm | $4C$ （可訓練的只有 $2C$ ） | $\gamma, \beta$ 可訓練；running mean / var 不可訓練 |
| LayerNorm | $2d$ | $\gamma, \beta$ |
| Embedding | $V \cdot d$ | $V$ 是詞彙表大小 |
| Pooling、Dropout、激活函數 | 0 | |

---

## 延伸：其他推導題

- Gradient Descent 計算 → [訓練基礎 §2](01-training-fundamentals.md#2-gradient-descent)
- Back Propagation 計算 → [訓練基礎 §3](01-training-fundamentals.md#3-backpropagation)
- PCA 推導 → [基本統計知識 §三](../statistics/01-basic-statistics.md#三pca主成分分析)
- 卡方推導 → [基本統計知識 §二.3](../statistics/01-basic-statistics.md#3-卡方檢定chi-square比較類別變數的出現頻率)
- 迴歸推導 → [基本統計知識 §一](../statistics/01-basic-statistics.md#1-ols-推導)

> 參考：[Convolutional Neural Network (CNN)](https://medium.com/ching-i/%E5%8D%B7%E7%A9%8D%E7%A5%9E%E7%B6%93%E7%B6%B2%E7%B5%A1-convolutional-neural-network-cnn-d7246d24ff3e)、[卷積計算中的步伐 (stride) 和填充 (padding)](https://chih-sheng-huang821.medium.com/%E5%8D%B7%E7%A9%8D%E7%A5%9E%E7%B6%93%E7%B6%B2%E8%B7%AF-convolutional-neural-network-cnn-%E5%8D%B7%E7%A9%8D%E8%A8%88%E7%AE%97%E4%B8%AD%E7%9A%84%E6%AD%A5%E4%BC%90-stride-%E5%92%8C%E5%A1%AB%E5%85%85-padding-94449e638e82)
