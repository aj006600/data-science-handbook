# 激活函數（Activation Function）與優化器（Optimizer）

## 速記

- **隱藏層**：CNN 預設用 ReLU，Transformer 用 GELU / SwiGLU。**輸出層**：迴歸用 linear、二元分類用 sigmoid、多分類用 softmax、多標籤用每類各一個 sigmoid。
- **Sigmoid / tanh 會飽和**，容易梯度消失。**ReLU** 在 $x \gt 0$ 時導數為 1，但有 dying ReLU 的問題。
- **Softmax** 處處平滑可微。數值上要先減掉最大值，避免 overflow；搭配 cross-entropy 時梯度是 $p - y$ 。
- **Optimizer 演進**：SGD → Momentum（累積方向）；AdaGrad → RMSProp（每個參數各自的 learning rate）；兩者合起來是 **Adam**，再把 weight decay 解耦出來就是 **AdamW**（目前訓練 Transformer 的預設）。

---

## 一、Activation Function

為什麼需要激活函數：沒有非線性的話，疊再多層都等價於一層線性轉換。

| 函數 | 公式 | 值域 | 優點 | 缺點 | 常見用途 |
|---|---|---|---|---|---|
| Sigmoid | $\sigma(x)=\frac{1}{1+e^{-x}}$ | (0, 1) | 輸出可以當機率 | 導數 $\sigma(1-\sigma)\le 0.25$ ，兩端飽和 → 梯度消失；輸出不以 0 為中心 | 二元 / 多標籤的輸出層；LSTM、GRU 的 gate |
| Tanh | $\frac{e^x-e^{-x}}{e^x+e^{-x}}$ | (−1, 1) | 以 0 為中心（改善 sigmoid 的缺點） | 兩端仍會飽和 → 梯度消失 | RNN 的隱藏層 |
| ReLU | $\max(0, x)$ | [0, ∞) | $x \gt 0$ 時導數為 1，緩解梯度消失；計算快；輸出稀疏 | $x \lt 0$ 時梯度為 0 → **dying ReLU**；不以 0 為中心 | CNN、MLP 的隱藏層（預設） |
| Leaky ReLU / PReLU | $x \gt 0$ 時為 $x$ ，否則 $\alpha x$ | (−∞, ∞) | 負區間仍有梯度，解決 dying ReLU | 多一個超參數（PReLU 的 $\alpha$ 是學出來的） | ReLU 的替代方案 |
| ELU | $x \gt 0$ 時為 $x$ ，否則 $\alpha(e^x-1)$ | (−α, ∞) | 輸出平均更接近 0，負區間平滑 | 要算指數，比較慢 | |
| GELU | $x\,\Phi(x)$ | ≈(−0.17, ∞) | 平滑的 ReLU，實務表現好 | 計算稍貴 | **Transformer**（BERT、GPT） |
| Swish / SiLU | $x\,\sigma(x)$ | ≈(−0.28, ∞) | 平滑、非單調 | 計算稍貴 | EfficientNet；SwiGLU 用在 LLaMA 等 LLM |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | (0, 1)，總和為 1 | 輸出一個機率分佈 | 只適合類別互斥的情況 | **多分類** 的輸出層 |

> [!WARNING]
> **舊筆記的錯誤**
> - **ReLU**：
>   - 「 $x \le 0$ 時學習速度變慢」→ 實際上梯度是 **0**，神經元 **完全不更新**；
>   - 「不會梯度爆炸」→ ReLU 只是本身的導數不會讓梯度變小，**權重太大時一樣會爆炸**。
> - **Softmax**：舊筆記寫的「負數梯度為 0、零點不可微、X 很大時梯度爆炸」其實是把 ReLU 的特性混了進來。正確的是：
>   - softmax **處處平滑可微**；
>   - $z$ 很大時的問題是 $e^{z}$ **數值溢位（overflow）**，不是梯度爆炸。解法是先減掉最大值： $\text{softmax}(z) = \text{softmax}(z - \max z)$ ；
>   - 某個 logit 特別大時 softmax 會飽和，梯度反而變小。

### Softmax + Cross-Entropy

多分類時，softmax 幾乎都搭配 cross-entropy loss，因為兩者合起來的梯度非常簡潔：

```math
L = -\sum_i y_i \log p_i,\qquad \frac{\partial L}{\partial z_i} = p_i - y_i
```

框架通常會把 log-softmax 和 NLL 合併計算，數值比較穩定。例如 PyTorch 的 `nn.CrossEntropyLoss` 直接吃 **logits**，模型最後一層不要再自己加 softmax。

### 怎麼選

| 位置 | 任務 | 選擇 |
|---|---|---|
| 隱藏層 | CNN / MLP | ReLU（有 dying ReLU 問題就換 Leaky ReLU） |
| 隱藏層 | Transformer | GELU、SwiGLU |
| 隱藏層 | RNN | tanh（gate 用 sigmoid） |
| 輸出層 | 迴歸 | Linear（不加激活函數） |
| 輸出層 | 二元分類 | Sigmoid |
| 輸出層 | 多分類（互斥） | Softmax |
| 輸出層 | 多標籤（不互斥） | 每個類別各一個 Sigmoid |

> 參考：[常用的激活函數合集（詳細版）](https://blog.csdn.net/caip12999203000/article/details/127067360)、[激活函數 (Activation Function)](https://blog.csdn.net/weixin_39910711/article/details/114849349)

---

## 二、Optimizer

```mermaid
flowchart LR
    SGD["SGD"] --> MOM["Momentum / NAG<br/>累積方向"]
    SGD --> ADA["AdaGrad<br/>每個參數自己的 learning rate"]
    ADA --> RMS["RMSProp<br/>改用指數移動平均"]
    MOM --> ADAM["Adam<br/>Momentum + RMSProp"]
    RMS --> ADAM
    ADAM --> ADAMW["AdamW<br/>weight decay 解耦"]
```

### 1. Gradient Descent 的三種版本

| 版本 | 每次更新用的資料 | 特性 |
|---|---|---|
| BGD（Batch GD） | 整個訓練集 | 梯度穩定，但很慢，記憶體也放不下大資料 |
| SGD（Stochastic GD） | 隨機 1 筆 | 很快但雜訊大；雜訊有時反而能幫忙跳出局部最小值 |
| Mini-batch GD | 一小批（例如 32–512 筆） | 折衷，**實務上都用這個**。框架裡的 `SGD` 其實就是 mini-batch |

更新公式： $\theta \leftarrow \theta - \eta\, g$ 。

- 對 learning rate 敏感：太小收斂慢，太大會越過最佳值。
- 在狹長的山谷裡會來回震盪。
- 遇到鞍點或平坦區域時梯度接近 0，容易停滯。

### 2. Momentum（動量法）

```math
v \leftarrow \beta v + g, \qquad \theta \leftarrow \theta - \eta v \quad(\beta \approx 0.9)
```

- 更新方向同時考慮 **這一次的梯度和過去累積的方向**，就像有慣性的球。
- 方向一致時越走越快；方向來回反覆時會互相抵消，減少震盪；也比較容易衝過鞍點。
- **NAG（Nesterov）**：先往動量方向「預看」一步，在那個位置算梯度，修正更即時。

### 3. AdaGrad（自適應 learning rate）

```math
G \leftarrow G + g^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{G}+\epsilon}\, g
```

- **每個參數有各自的 learning rate**：過去梯度累積大的參數，learning rate 變小；很少更新的參數（例如稀疏特徵、罕見詞的 embedding），learning rate 相對大。
- **缺點**： $G$ 只會一直累加，learning rate 單調遞減到接近 0，訓練後期會提早停止學習。

### 4. RMSProp

```math
E[g^2] \leftarrow \rho\, E[g^2] + (1-\rho)\, g^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{E[g^2]}+\epsilon}\, g
```

- 把 AdaGrad 的「全部累加」改成 **指數移動平均**（ $\rho \approx 0.9$ ），只記得最近的梯度大小，解決 learning rate 衰減到 0 的問題。
- 在非凸、非穩態的問題（例如 RNN）表現不錯。

### 5. Adam

Momentum（一階動差）+ RMSProp（二階動差）+ **偏差修正**：

```math
m \leftarrow \beta_1 m + (1-\beta_1) g,\qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2
```

```math
\hat m = \frac{m}{1-\beta_1^t},\qquad \hat v = \frac{v}{1-\beta_2^t},\qquad \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}
```

- 預設值： $\beta_1=0.9$ 、 $\beta_2=0.999$ 、 $\epsilon=10^{-8}$ 。
- **為什麼要偏差修正**： $m$ 、 $v$ 從 0 開始，訓練初期會偏向 0，除以 $1-\beta^t$ 才能拉回來。

### 6. AdamW

- 在 Adam 裡把 L2 正規化加進梯度，這一項會被自適應的 learning rate 一起縮放，效果 **不等於真正的 weight decay**。
- AdamW 把 weight decay **直接作用在權重上**（ $\theta \leftarrow \theta - \eta\lambda\theta$ ），和梯度更新分開，是目前訓練 Transformer / LLM 的預設選擇。

> [!WARNING]
> 舊筆記寫 Adam「理論上是最常用且最好用的」。Adam **收斂快、對超參數不敏感，是很好的預設選擇**，但不保證最好：在一些 CV 任務（例如經典的 ResNet + ImageNet），**SGD + Momentum 的泛化表現常常更好**。

### 7. Learning Rate Schedule

- **Step decay**：每隔固定 epoch 乘上一個係數。
- **Cosine annealing**：learning rate 依 cosine 曲線平滑下降。
- **Warmup**：一開始先用很小的 learning rate 再慢慢升高（Transformer 幾乎必用），避免初期梯度不穩。
- **ReduceLROnPlateau**：驗證集的 loss 不再下降時，自動調低 learning rate。

> 參考：[優化器 (SGD、Momentum、AdaGrad、RMSProp、Adam)](https://blog.csdn.net/tcn760/article/details/123965374)、[PyTorch 優化器全總結：常用優化器性能對比](https://blog.csdn.net/xian0710830114/article/details/128658682)
