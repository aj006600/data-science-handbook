# 經典架構：MLP、RNN、CNN、Attention、Transformer

## 一、MLP（Multi-Layer Perceptron）

- **是什麼**：好幾層全連接層疊起來，層和層之間加非線性激活函數。最基本的神經網路。
- **優點**：簡單、通用，什麼資料都能套。
- **缺點**：不懂資料的結構（影像的空間、文字的順序），影像攤平後參數會暴增；表格資料上通常打不贏 GBDT。
- **適用**：表格資料；接在 CNN / Transformer 後面當分類頭。

```mermaid
flowchart LR
    I["輸入層<br/>x₁ … x₃"] -->|"全連接"| H["隱藏層<br/>h₁ … h₄ + 激活函數"] -->|"全連接"| O["輸出層<br/>y₁、y₂"]
```

<details>
<summary>詳細</summary>

- 「ANN」是類神經網路的泛稱，MLP 是其中最基本的一種，屬於 feedforward 神經網路。
- **Universal approximation theorem**：只要隱藏層夠寬，一層隱藏層就能逼近任意連續函數。但「理論上逼近得到」不代表「學得出來」。
- Transformer 裡的 FFN 其實就是一個 MLP。
- 除了 TensorFlow、PyTorch，scikit-learn 也有現成的 `MLPClassifier` / `MLPRegressor`。

> 參考：[神經網路－MLP](https://blog.csdn.net/hzk427/article/details/111995723)、[多層感知機 (MLP)](https://blog.csdn.net/zhx111111111/article/details/119239667)

</details>

---

## 二、RNN（Recurrent Neural Network）

- **是什麼**：一個時間點一個時間點讀序列，每一步都把「記憶」（hidden state）傳給下一步；所有時間點共用同一組權重。
- **優點**：能處理長度不固定的序列，天生考慮順序。
- **缺點**：要依序計算、不能平行，訓練慢；序列一長就容易梯度消失，記不住太前面的東西（LSTM / GRU 用 gate 改善）。
- **適用**：時間序列、語音、文字。NLP 現在大多改用 Transformer。

```mermaid
flowchart LR
    x1["x₁"] --> h1["h₁"] --> y1["y₁"]
    x2["x₂"] --> h2["h₂"] --> y2["y₂"]
    x3["x₃"] --> h3["h₃"] --> y3["y₃"]
    h1 -->|"記憶 / 同一組 W_hh"| h2
    h2 -->|"記憶 / 同一組 W_hh"| h3
```

<details>
<summary>詳細</summary>

隱藏層除了看當下的輸入 $x_t$ ，也會看記憶裡的 $h_{t-1}$ ：

$`\displaystyle h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b), \qquad y_t = W_{hy}h_t`$

用 BPTT（Backpropagation Through Time）訓練。梯度要連乘很多次 $W_{hh}$ ，所以 **容易梯度消失**（見 [訓練基礎](01-training-fundamentals.md#4-梯度消失vanishing與梯度爆炸exploding)）。

### 常見變體

| 架構 | 做法 | 特點 |
|---|---|---|
| **LSTM** | forget / input / output 三個 gate + cell state | $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$ 。cell state 用 **加法** 更新，梯度能流得比較遠 |
| **GRU** | update / reset 兩個 gate，沒有獨立的 cell state | 參數比 LSTM 少（3 組權重 vs. 4 組），效果常常差不多 |
| **BiLSTM** | 正向、反向各一個 LSTM，結果接起來 | 能同時看到前後文；需要完整序列，**不能用在即時預測未來** |
| **Seq2seq** | Encoder RNN 把輸入壓成向量，Decoder RNN 再生成輸出 | 翻譯、摘要。固定長度的向量是瓶頸，這也是後來加入 Attention 的動機 |

> 參考：[RNN Part I](https://medium.com/@x02018991/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-recurrent-neural-network-rnn-e2744f6636cb)、[RNN Part II](https://medium.com/@x02018991/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-recurrent-neural-network-rnn-part-ii-8b574d3e7ec0)、[簡單易懂的 RNN：梯度消失原理](https://blog.csdn.net/qq_39439006/article/details/121554808)、[如何從 RNN 起步，一步一步通俗理解 LSTM（含面試題）](https://blog.csdn.net/v_JULY_v/article/details/89894058)

</details>

---

## 三、CNN（Convolutional Neural Network）

- **是什麼**：用小的 filter 在影像上滑動、找局部特徵；一層層疊上去，特徵從邊緣、紋理慢慢變成部件、物體。
- **優點**：同一個 filter 掃過整張圖（權重共享），參數少；天生適合影像，資料不多也訓練得起來。
- **缺點**：一層只看局部，要疊很多層才看得到全局；對旋轉、縮放沒有天生的不變性。
- **適用**：影像分類、偵測、分割。1D CNN 也能處理時間序列、音訊、文字。

```mermaid
flowchart LR
    I["輸入影像"] --> C1["Conv + ReLU"] --> P1["Pooling"] --> C2["Conv + ReLU"] --> P2["Pooling"] --> F["Flatten / GAP"] --> FC["FC"] --> S["Softmax"]
```

<details>
<summary>詳細</summary>

- **卷積層**：用一個小 kernel 在輸入上滑動。
  - **局部連接**：每個輸出只看一小塊輸入；
  - **權重共享**：同一個 kernel 掃過整張圖。

  這兩點讓參數量大幅減少，也具有 **平移等變性**：物體移動了，特徵圖也跟著移動。
- **Pooling**：降低解析度、減少運算量，提供一點平移不變性。
- **層層堆疊**：越深的層「看到」的範圍（receptive field）越大。
- **設計技巧**：
  - **兩層 3×3 卷積** 的 receptive field 等於一層 5×5，但參數只要 $18C^2$ ，5×5 要 $25C^2$ ，中間還多一次非線性（VGG 的想法）；
  - **1×1 卷積**：混合不同 channel 的資訊、降維，省下運算（Inception、ResNet bottleneck 都有用）。
- 和 ViT 比：CNN 的先驗假設強，資料不多時通常比較好訓練。
- 經典模型（VGG、ResNet、EfficientNet……）見 [預訓練模型](07-pretrained-models.md)；shape 和參數量的計算見 [Shape 與參數量](05-shape-and-parameters.md#cnn)。

> 參考：[深度學習常用的三大模型：MLP、CNN、RNN](https://blog.csdn.net/Cchaofan/article/details/122027641)、李宏毅《機器學習 2021》

</details>

---

## 四、Attention

- **是什麼**：處理每個位置時，回頭看所有位置，依「相關程度」加權平均。拿 Q 和 K 算相關分數，softmax 變成權重，再對 V 加權： $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ 。
- **優點**：任兩個位置直接相連，抓得到長距離關係；可以平行計算。
- **缺點**：計算量和記憶體是序列長度的平方 $O(n^2)$ ，長序列很貴。
- **適用**：Transformer 的核心；早期用在 seq2seq 翻譯；CV 也有 channel attention（SENet）。

```mermaid
flowchart LR
    Q["Q：我要找什麼"] --> S["相關分數<br/>QKᵀ / √d_k"]
    K["K：我有什麼"] --> S
    S --> W["softmax<br/>變成權重"] --> O["對 V 加權平均<br/>= 輸出"]
    V["V：實際內容"] --> O
```

<details>
<summary>詳細</summary>

### 1. 動機

Seq2seq 把整句話壓成一個固定長度的向量，句子一長，資訊就會流失。Attention 讓 decoder 每次輸出時，都能 **回頭看 encoder 所有位置的輸出**，並依相關程度給權重。

### 2. Scaled Dot-Product Attention

$`\displaystyle \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V`$

- **為什麼要除以 $\sqrt{d_k}$** ：Q、K 的內積的變異數會隨 $d_k$ 成長，數值太大會讓 softmax 飽和、梯度變得很小。
- **Self-attention**：Q、K、V 都來自同一個序列，每個 token 都能直接和其他所有 token 互動 → 能抓全局資訊，但計算量是 $O(n^2 d)$ （ $n$ 是序列長度）。
- **Multi-head attention**：把 Q、K、V 投影到 $h$ 個子空間分別做 attention，再把結果接起來、乘上 $W_O$ 。每個 head 可以關注不同的關係，例如語法、指代。

### 3. 其他形式

- **Additive attention（Bahdanau）**：用一個小型前饋網路算相關分數。
- **Multiplicative attention（Luong）**：用內積算相關分數；Transformer 用的 scaled dot-product 屬於這一類。
- **CV 的 attention**：SENet 的 channel attention（見 [預訓練模型](07-pretrained-models.md#senet2017)）。

> 參考：[基於 Keras 的 Attention 機制代碼實現及剖析](https://blog.csdn.net/qq_34862636/article/details/103457982)、[seq2seq + Attention 的對話系統實戰](https://blog.csdn.net/qq_35549634/article/details/106603346)、李宏毅《機器學習 2021》

</details>

---

## 五、Transformer

- **是什麼**：完全拿掉 RNN、只靠 attention 的架構（2017《Attention Is All You Need》）。每層是「self-attention + FFN」，加上殘差和 LayerNorm，疊很多層。現在 LLM 的基礎。
- **優點**：可以完全平行訓練；抓得到長距離依賴；模型和資料越大效果越好（scaling）。
- **缺點**：attention 是 $O(n^2)$ ，長序列很貴；先驗假設弱、很吃資料，通常要先預訓練。
- **適用**：幾乎所有 NLP，也用在影像（ViT）、語音、多模態。三大家族：encoder-only（BERT，理解）、decoder-only（GPT，生成）、encoder-decoder（T5，翻譯 / 摘要）。

```mermaid
flowchart TB
    IN["輸入 token embedding + positional encoding"] --> MHA["Multi-Head Self-Attention"]
    MHA --> AN1["Add & LayerNorm（殘差）"]
    AN1 --> FFN["Feed-Forward Network<br/>d_model → d_ff → d_model"]
    FFN --> AN2["Add & LayerNorm（殘差）"]
    AN2 --> OUT["輸出（疊 N 層）"]
```

<details>
<summary>詳細</summary>

### 1. 架構

- **Encoder block**：Multi-head self-attention → Add & Norm → FFN → Add & Norm。
- **Decoder block**：
  - **Masked** self-attention（只能看前面的 token，避免偷看答案）；
  - **Cross-attention**：Q 來自 decoder，K、V 來自 encoder 的輸出；
  - FFN。
- **Positional encoding**：attention 本身不在乎順序（交換輸入順序，輸出只是跟著交換），所以要另外加入位置資訊。原論文用 sinusoidal；也可以用可學習的位置向量；現在的 LLM 多用 **RoPE**。
- **Pre-LN vs. Post-LN**：原論文把 LayerNorm 放在殘差相加之後（Post-LN）。現在大多放在 sublayer 之前（Pre-LN），訓練比較穩定。

### 2. 三大家族

| 類型 | 代表 | 預訓練目標 | 擅長 |
|---|---|---|---|
| Encoder-only | BERT、RoBERTa | Masked LM（克漏字） | 理解類任務：分類、NER、抽取式 QA、embedding |
| Decoder-only | GPT 系列、LLaMA | Next-token prediction | **生成**；現在的 LLM 都是這種 |
| Encoder-decoder | 原始 Transformer、T5、BART | Seq2seq / span corruption | 翻譯、摘要 |

### 3. 其他

- **用在影像上**：**ViT** 把影像切成 16×16 的 patch，每個 patch 當作一個 token（見 [預訓練模型](07-pretrained-models.md#vit2020)）。
- shape 和參數量的計算見 [Shape 與參數量](05-shape-and-parameters.md#transformer-encoder)。

> 參考：李宏毅《機器學習 2021》（Self-attention、Transformer 章節）

</details>

---

## 六、四種架構比較

| | MLP | RNN / LSTM | CNN | Transformer |
|---|---|---|---|---|
| 先驗假設（inductive bias） | 無 | 順序、時間局部性 | 空間局部性、平移等變 | 很弱（要靠大量資料） |
| 能否平行計算 | ✅ | ❌（要依序算） | ✅ | ✅ |
| 長距離依賴 | — | 弱 | 要疊很多層 | 強（直接相連） |
| 典型資料 | 表格 | 序列、時間序列 | 影像、訊號 | 文字、影像、幾乎所有資料 |
