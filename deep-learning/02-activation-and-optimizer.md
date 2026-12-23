# 激活函數（Activation Function）與優化器（Optimizer）

## 一、Activation Function

**為什麼需要**：沒有非線性，疊再多層都只等於一層線性轉換（ $W_2(W_1x) = (W_2W_1)x$ ），學不到複雜的關係。

**怎麼選**：

| 位置 | 任務 | 選擇 |
|---|---|---|
| 隱藏層 | CNN / MLP | ReLU（有 dying ReLU 問題就換 Leaky ReLU） |
| 隱藏層 | Transformer | GELU、SwiGLU |
| 隱藏層 | RNN | tanh（gate 用 sigmoid） |
| 輸出層 | 迴歸 | Linear（不加激活函數） |
| 輸出層 | 二元分類 | Sigmoid |
| 輸出層 | 多分類（互斥） | Softmax |
| 輸出層 | 多標籤（不互斥） | 每個類別各一個 Sigmoid |

- **Sigmoid / tanh 兩端會飽和**：輸入很大或很小時導數接近 0 → 梯度消失，所以隱藏層改用 ReLU。
- **ReLU**：正區間導數是 1、計算快；負區間梯度是 0，神經元可能永遠不更新（**dying ReLU**）→ Leaky ReLU 讓負區間保留一點斜率。
- **GELU / SwiGLU**：平滑版的 ReLU，Transformer、LLM 都用這類。
- **Softmax**：把一排分數變成加起來等於 1 的機率。搭配 cross-entropy 時梯度就是 $p - y$ 。PyTorch 的 `nn.CrossEntropyLoss` 直接吃 **logits**，最後一層不要再自己加 softmax。

<details>
<summary>詳細</summary>

### 各種激活函數

| 函數 | 公式 | 值域 | 優點 | 缺點 | 常見用途 |
|---|---|---|---|---|---|
| Sigmoid | $\sigma(x)=\frac{1}{1+e^{-x}}$ | (0, 1) | 輸出可以當機率 | 導數 $\sigma(1-\sigma)\le 0.25$ ，兩端飽和 → 梯度消失；輸出不以 0 為中心 | 二元 / 多標籤的輸出層；LSTM、GRU 的 gate |
| Tanh | $\frac{e^x-e^{-x}}{e^x+e^{-x}}$ | (−1, 1) | 以 0 為中心（改善 sigmoid 的缺點） | 兩端仍會飽和 → 梯度消失 | RNN 的隱藏層 |
| ReLU | $\max(0, x)$ | [0, ∞) | $x \gt 0$ 時導數為 1，緩解梯度消失；計算快；輸出稀疏 | $x \lt 0$ 時梯度為 0 → **dying ReLU**；不以 0 為中心 | CNN、MLP 的隱藏層（預設） |
| Leaky ReLU / PReLU | $x \gt 0$ 時為 $x$ ，否則 $\alpha x$ | (−∞, ∞) | 負區間仍有梯度，解決 dying ReLU | 多一個超參數（PReLU 的 $\alpha$ 是學出來的） | ReLU 的替代方案 |
| ELU | $x \gt 0$ 時為 $x$ ，否則 $\alpha(e^x-1)$ | (−α, ∞) | 輸出平均更接近 0，負區間平滑 | 要算指數，比較慢 | |
| GELU | $`x\,\Phi(x)`$ | ≈(−0.17, ∞) | 平滑的 ReLU，實務表現好 | 計算稍貴 | **Transformer**（BERT、GPT） |
| Swish / SiLU | $`x\,\sigma(x)`$ | ≈(−0.28, ∞) | 平滑、非單調 | 計算稍貴 | EfficientNet；SwiGLU 用在 LLaMA 等 LLM |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | (0, 1)，總和為 1 | 輸出一個機率分佈 | 只適合類別互斥的情況 | **多分類** 的輸出層 |

### 常見誤解

- **ReLU**：
  - 「 $x \le 0$ 時學習速度變慢」→ 實際上梯度是 **0**，神經元 **完全不更新**；
  - 「不會梯度爆炸」→ ReLU 只是本身的導數不會讓梯度變小，**權重太大時一樣會爆炸**。
- **Softmax**：「負數梯度為 0、零點不可微、X 很大時梯度爆炸」其實是把 ReLU 的特性混了進來。正確的是：
  - softmax **處處平滑可微**；
  - $z$ 很大時的問題是 $e^{z}$ **數值溢位（overflow）**，不是梯度爆炸。解法是先減掉最大值： $\text{softmax}(z) = \text{softmax}(z - \max z)$ ；
  - 某個 logit 特別大時 softmax 會飽和，梯度反而變小。

### Softmax + Cross-Entropy

$`\displaystyle L = -\sum_i y_i \log p_i,\qquad \frac{\partial L}{\partial z_i} = p_i - y_i`$

框架通常會把 log-softmax 和 NLL 合併計算，數值比較穩定。

> 參考：[常用的激活函數合集（詳細版）](https://blog.csdn.net/caip12999203000/article/details/127067360)、[激活函數 (Activation Function)](https://blog.csdn.net/weixin_39910711/article/details/114849349)

</details>

---

## 二、Optimizer

**為什麼需要**：固定 learning rate 的 gradient descent 有兩個問題：

1. 走到梯度接近 0 的地方（saddle point、平原）就停住；
2. 參數空間像一條狹長的山谷：陡的方向一步就跨過頭、來回震盪，平的方向又幾乎走不動。**一個 learning rate 不可能同時適合所有方向。**

**兩個改進方向，合起來就是 Adam**：

| 問題 | 解法 | 怎麼做 |
|---|---|---|
| 卡住、來回震盪 | **Momentum** | 更新方向 = 這次的梯度 + 過去方向的累積，像有慣性的球：方向一致越走越快，來回的部分互相抵消 |
| 每個方向陡峭程度不同 | **Adaptive learning rate**（AdaGrad → RMSProp） | 每個參數各自的 learning rate：梯度一直很大（陡）就走小步，一直很小（平）就走大步 |
| 兩個都要 | **Adam** | Momentum + RMSProp |
| L2 被自適應 learning rate 一起縮放，效果打折 | **AdamW** | weight decay 直接作用在權重上，和梯度分開 |

```mermaid
flowchart LR
    SGD["SGD"] --> MOM["Momentum<br/>累積方向"]
    SGD --> ADA["AdaGrad<br/>每個參數自己的 learning rate"]
    ADA --> RMS["RMSProp<br/>只看最近的梯度"]
    MOM --> ADAM["Adam<br/>Momentum + RMSProp"]
    RMS --> ADAM
    ADAM --> ADAMW["AdamW<br/>weight decay 解耦"]
```

- **AdaGrad 的問題**：把過去所有梯度平方加總，只增不減，learning rate 最後縮到接近 0 → RMSProp 改用移動平均，只看最近的梯度。
- **Adam 是很好的預設**，用框架的預設參數通常就不錯；但不保證最好，例如 ResNet + ImageNet 這類 CV 任務，**SGD + Momentum 的泛化常常更好**。
- **AdamW** 是目前訓練 Transformer / LLM 的預設。
- **Learning rate schedule**：
  - **Warmup**：一開始先用小 learning rate。Adam 對梯度大小的統計一開始還不準，先小步探索；
  - **Decay**：接近終點時把步伐縮小，避免在谷底附近來回跳。

<details>
<summary>詳細</summary>

### 1. Gradient Descent 的三種版本

| 版本 | 每次更新用的資料 | 特性 |
|---|---|---|
| BGD（Batch GD） | 整個訓練集 | 梯度穩定，但很慢，記憶體也放不下大資料 |
| SGD（Stochastic GD） | 隨機 1 筆 | 很快但雜訊大；雜訊有時反而能幫忙跳出局部最小值 |
| Mini-batch GD | 一小批（例如 32–512 筆） | 折衷，**實務上都用這個**。框架裡的 `SGD` 其實就是 mini-batch |

更新公式： $`\theta \leftarrow \theta - \eta\, g`$ 。

### 2. Momentum

$`\displaystyle v \leftarrow \beta v + g, \qquad \theta \leftarrow \theta - \eta v \quad(\beta \approx 0.9)`$

**NAG（Nesterov）**：先往動量方向「預看」一步，在那個位置算梯度，修正更即時。

### 3. AdaGrad

$`\displaystyle G \leftarrow G + g^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{G}+\epsilon}\, g`$

很少更新的參數（例如稀疏特徵、罕見詞的 embedding）learning rate 相對大，這是 AdaGrad 的優點。

### 4. RMSProp

$`\displaystyle E[g^2] \leftarrow \rho\, E[g^2] + (1-\rho)\, g^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{E[g^2]}+\epsilon}\, g`$

$\rho \approx 0.9$ ：越大代表越重視過去的梯度。在非凸、非穩態的問題（例如 RNN）表現不錯。

### 5. Adam

$`\displaystyle m \leftarrow \beta_1 m + (1-\beta_1) g,\qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2`$

$`\displaystyle \hat m = \frac{m}{1-\beta_1^t},\qquad \hat v = \frac{v}{1-\beta_2^t},\qquad \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}`$

- 預設值： $\beta_1=0.9$ 、 $\beta_2=0.999$ 、 $\epsilon=10^{-8}$ 。
- **為什麼要偏差修正**： $m$ 、 $v$ 從 0 開始，訓練初期會偏向 0，除以 $1-\beta^t$ 才能拉回來。

### 6. AdamW

- 在 Adam 裡把 L2 正規化加進梯度，這一項會被自適應的 learning rate 一起縮放，效果 **不等於真正的 weight decay**。
- AdamW 把 weight decay **直接作用在權重上**（ $\theta \leftarrow \theta - \eta\lambda\theta$ ），和梯度更新分開。

### 7. Learning Rate Schedule

- **Step decay**：每隔固定 epoch 乘上一個係數。
- **Cosine annealing**：learning rate 依 cosine 曲線平滑下降。
- **Warmup**：一開始先用很小的 learning rate 再慢慢升高（Transformer 幾乎必用）。
- **ReduceLROnPlateau**：驗證集的 loss 不再下降時，自動調低 learning rate。

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（類神經網路訓練不起來怎麼辦）、[優化器 (SGD、Momentum、AdaGrad、RMSProp、Adam)](https://blog.csdn.net/tcn760/article/details/123965374)、[PyTorch 優化器全總結：常用優化器性能對比](https://blog.csdn.net/xian0710830114/article/details/128658682)

</details>
