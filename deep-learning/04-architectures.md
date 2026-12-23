# 經典架構：MLP、RNN、CNN、Attention、Transformer

## 速記

- **MLP**：全連接層疊起來，對資料結構沒有任何先驗假設，適合表格資料，或當作模型最後的分類頭。
- **RNN**：每個時間點共用同一組權重，把記憶一路往後傳。缺點是要依序計算、不能平行，長距離依賴也學不好。LSTM / GRU 用 gate 緩解梯度消失。
- **CNN**：局部連接 + 權重共享 → 參數少，具有平移等變性（translation equivariance）；疊越多層，看到的範圍越大，抓到的特徵越抽象。
- **Attention**： $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ 。每個位置都能直接看到所有位置，複雜度是 $O(n^2)$ 。
- **Transformer** 三大家族：encoder-only（BERT，理解）、decoder-only（GPT，生成，現在的 LLM 都是這種）、encoder-decoder（T5，翻譯 / 摘要）。

| | MLP | RNN / LSTM | CNN | Transformer |
|---|---|---|---|---|
| 先驗假設（inductive bias） | 無 | 順序、時間局部性 | 空間局部性、平移等變 | 很弱（要靠大量資料） |
| 能否平行計算 | ✅ | ❌（要依序算） | ✅ | ✅ |
| 長距離依賴 | — | 弱 | 要疊很多層 | 強（直接相連） |
| 典型資料 | 表格 | 序列、時間序列 | 影像、訊號 | 文字、影像、幾乎所有資料 |

---

## 一、MLP（Multi-Layer Perceptron）

- 最基礎的 feedforward 神經網路，就是多層全連接（FC / Dense）層，中間加非線性激活函數。「ANN」是類神經網路的泛稱，MLP 是其中最基本的一種。
- **Universal approximation theorem**：只要隱藏層夠寬，一層隱藏層就能逼近任意連續函數。但「理論上逼近得到」不代表「學得出來」。

```mermaid
flowchart LR
    x1(("x1")) & x2(("x2")) & x3(("x3")) --> h1(("h1")) & h2(("h2")) & h3(("h3")) & h4(("h4"))
    h1 & h2 & h3 & h4 --> y1(("y1")) & y2(("y2"))
```

- **適用場合**：表格資料；CNN / Transformer 最後的分類頭；Transformer 裡的 FFN 其實就是一個 MLP。
- **優點**：簡單、通用，什麼資料都能套。
- **缺點**：沒有利用資料結構。影像攤平後會失去空間資訊，參數量也會暴增；在表格資料上通常打不贏 GBDT。
- 除了 TensorFlow、PyTorch，scikit-learn 也有現成的 `MLPClassifier` / `MLPRegressor`。

> 參考：[神經網路－MLP](https://blog.csdn.net/hzk427/article/details/111995723)、[多層感知機 (MLP)](https://blog.csdn.net/zhx111111111/article/details/119239667)

---

## 二、RNN（Recurrent Neural Network）

隱藏層每次的輸出都會存進「記憶」（hidden state）。下一個時間點有新的輸入時，隱藏層除了看當下的輸入 $x_t$ ，也會看記憶裡的 $h_{t-1}$ 。

```math
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b), \qquad y_t = W_{hy}h_t
```

```mermaid
flowchart LR
    x1["x₁"] --> h1["h₁"] --> y1["y₁"]
    x2["x₂"] --> h2["h₂"] --> y2["y₂"]
    x3["x₃"] --> h3["h₃"] --> y3["y₃"]
    h1 -->|"記憶 / 同一組 W_hh"| h2
    h2 -->|"記憶 / 同一組 W_hh"| h3
```

- 每個時間點共用同一組權重，用 BPTT（Backpropagation Through Time）訓練。梯度要連乘很多次 $W_{hh}$ ，所以 **容易梯度消失**（見 [訓練基礎](01-training-fundamentals.md#4-梯度消失vanishing與梯度爆炸exploding)）。

### 常見變體

| 架構 | 做法 | 特點 |
|---|---|---|
| **LSTM** | forget / input / output 三個 gate + cell state | $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$ 。cell state 用 **加法** 更新，梯度能流得比較遠 |
| **GRU** | update / reset 兩個 gate，沒有獨立的 cell state | 參數比 LSTM 少（3 組權重 vs. 4 組），效果常常差不多 |
| **BiLSTM** | 正向、反向各一個 LSTM，結果接起來 | 能同時看到前後文；需要完整序列，**不能用在即時預測未來** |
| **Seq2seq** | Encoder RNN 把輸入壓成向量，Decoder RNN 再生成輸出 | 翻譯、摘要。固定長度的向量是瓶頸，這也是後來加入 Attention 的動機 |

- **適用場合**：有前後關係的序列資料，例如時間序列、文字（語意分析）、語音。
- **優點**：能處理變長的序列，天生考慮順序。
- **缺點**：必須依序計算、不能平行，訓練慢；長距離依賴難學。NLP 領域已大多被 Transformer 取代。

> 參考：[RNN Part I](https://medium.com/@x02018991/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-recurrent-neural-network-rnn-e2744f6636cb)、[RNN Part II](https://medium.com/@x02018991/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%AD%86%E8%A8%98-recurrent-neural-network-rnn-part-ii-8b574d3e7ec0)、[簡單易懂的 RNN：梯度消失原理](https://blog.csdn.net/qq_39439006/article/details/121554808)、[如何從 RNN 起步，一步一步通俗理解 LSTM（含面試題）](https://blog.csdn.net/v_JULY_v/article/details/89894058)

---

## 三、CNN（Convolutional Neural Network）

- **卷積層**：用一個小 kernel 在輸入上滑動。
  - **局部連接**：每個輸出只看一小塊輸入；
  - **權重共享**：同一個 kernel 掃過整張圖。
  
  這兩點讓參數量大幅減少，也具有 **平移等變性**：物體移動了，特徵圖也跟著移動。
- **Pooling**：降低解析度、減少運算量，提供一點平移不變性。
- **層層堆疊**：越深的層「看到」的範圍（receptive field）越大，特徵從邊緣 → 紋理 → 部件 → 物體，越來越抽象。

```mermaid
flowchart LR
    I["輸入影像"] --> C1["Conv + ReLU"] --> P1["Pooling"] --> C2["Conv + ReLU"] --> P2["Pooling"] --> F["Flatten / GAP"] --> FC["FC"] --> S["Softmax"]
```

- **設計技巧**：
  - **兩層 3×3 卷積** 的 receptive field 等於一層 5×5，但參數只要 $18C^2$ ，5×5 要 $25C^2$ ，中間還多一次非線性（VGG 的想法）；
  - **1×1 卷積**：混合不同 channel 的資訊、降維，省下運算（Inception、ResNet bottleneck 都有用）。
- **適用場合**：影像（分類、偵測、分割）。1D CNN 也能處理時間序列、音訊、文字。
- **優點**：參數效率高；先驗假設強，在資料不多時通常比 ViT 好訓練。
- **缺點**：一層只看局部，要疊很多層才能看到全局；對旋轉、縮放沒有天生的不變性。
- 經典模型（VGG、ResNet、EfficientNet……）見 [預訓練模型](07-pretrained-models.md)；shape 和參數量的計算見 [Shape 與參數量](05-shape-and-parameters.md#cnn)。

> 參考：[深度學習常用的三大模型：MLP、CNN、RNN](https://blog.csdn.net/Cchaofan/article/details/122027641)、李宏毅《機器學習 2021》

---

## 四、Attention

### 1. 動機

Seq2seq 把整句話壓成一個固定長度的向量，句子一長，資訊就會流失。Attention 讓 decoder 每次輸出時，都能 **回頭看 encoder 所有位置的輸出**，並依相關程度給權重。

### 2. Scaled Dot-Product Attention

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

- **Q（Query）**：我要找什麼；**K（Key）**：我有什麼；**V（Value）**：實際要拿的內容。
- **為什麼要除以 $\sqrt{d_k}$** ：Q、K 的內積的變異數會隨 $d_k$ 成長，數值太大會讓 softmax 飽和、梯度變得很小。
- **Self-attention**：Q、K、V 都來自同一個序列，每個 token 都能直接和其他所有 token 互動 → 能抓全局資訊，但計算量是 $O(n^2 d)$ （ $n$ 是序列長度）。
- **Multi-head attention**：把 Q、K、V 投影到 $h$ 個子空間分別做 attention，再把結果接起來、乘上 $W_O$ 。每個 head 可以關注不同的關係，例如語法、指代。

### 3. 其他形式

- **Additive attention（Bahdanau）**：用一個小型前饋網路算相關分數。
- **Multiplicative attention（Luong）**：用內積算相關分數；Transformer 用的 scaled dot-product 屬於這一類。
- **CV 的 attention**：SENet 的 channel attention（見 [預訓練模型](07-pretrained-models.md#senet2017)）。

> 參考：[基於 Keras 的 Attention 機制代碼實現及剖析](https://blog.csdn.net/qq_34862636/article/details/103457982)、[seq2seq + Attention 的對話系統實戰](https://blog.csdn.net/qq_35549634/article/details/106603346)、李宏毅《機器學習 2021》

---

## 五、Transformer

出自《Attention Is All You Need》（2017）：完全拿掉 recurrence，只靠 attention，所以可以 **完全平行計算**。

### 1. 架構

```mermaid
flowchart TB
    IN["輸入 token embedding + positional encoding"] --> MHA["Multi-Head Self-Attention"]
    MHA --> AN1["Add & LayerNorm（殘差）"]
    AN1 --> FFN["Feed-Forward Network<br/>d_model → d_ff → d_model"]
    FFN --> AN2["Add & LayerNorm（殘差）"]
    AN2 --> OUT["輸出（疊 N 層）"]
```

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

### 3. 優缺點

- **優點**：可平行計算、能抓長距離依賴、模型和資料規模越大效果越好（scaling）。
- **缺點**：attention 的時間、記憶體都是 $O(n^2)$ ，長序列很貴；先驗假設弱，很吃資料，通常要先預訓練。
- **用在影像上**：**ViT** 把影像切成 16×16 的 patch，每個 patch 當作一個 token（見 [預訓練模型](07-pretrained-models.md#vit2020)）。
- shape 和參數量的計算見 [Shape 與參數量](05-shape-and-parameters.md#transformer-encoder)。

> 參考：李宏毅《機器學習 2021》（Self-attention、Transformer 章節）
