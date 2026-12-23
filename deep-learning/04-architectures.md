# 經典架構：MLP、RNN、CNN、Self-attention、Transformer

## 一、MLP（Multi-Layer Perceptron）

**是什麼**：每一層 = 全連接（ $Wx + b$ ）再過一個激活函數，好幾層疊起來。最基本的神經網路。

```mermaid
flowchart LR
    X["輸入 x"] --> L1["全連接 Wx + b<br/>→ ReLU"] --> L2["全連接 Wx + b<br/>→ ReLU"] --> Y["輸出 y"]
```

- **激活函數是關鍵**：拿掉它，疊再多層也只是一個線性函數（ $W_2(W_1x) = (W_2W_1)x$ ）。
- **缺點**：每個神經元都連到所有輸入，不管資料的結構。影像攤平後參數爆炸（→ 所以有 CNN），一排向量也看不到上下文（→ 所以有 Self-attention）。
- **適用**：表格資料；接在 CNN / Transformer 後面當分類頭。Transformer 裡的 FFN 就是 MLP。

<details>
<summary>詳細</summary>

- 「ANN」是類神經網路的泛稱，MLP 是其中最基本的一種，屬於 feedforward 神經網路。
- **Universal approximation theorem**：只要隱藏層夠寬，一層隱藏層就能逼近任意連續函數。但「理論上逼近得到」不代表「學得出來」。
- 表格資料上，MLP 通常打不贏 GBDT（XGBoost、LightGBM）。
- 除了 TensorFlow、PyTorch，scikit-learn 也有現成的 `MLPClassifier` / `MLPRegressor`。

> 參考：[神經網路－MLP](https://blog.csdn.net/hzk427/article/details/111995723)、[多層感知機 (MLP)](https://blog.csdn.net/zhx111111111/article/details/119239667)

</details>

---

## 二、RNN（Recurrent Neural Network）

**是什麼**：hidden layer 的輸出會存進 memory；下一個時間點除了看新的輸入，也會看 memory。每個時間點都用同一組權重。

```mermaid
flowchart LR
    x1["x₁"] --> h1["hidden"] --> y1["y₁"]
    x2["x₂"] --> h2["hidden"] --> y2["y₂"]
    x3["x₃"] --> h3["hidden"] --> y3["y₃"]
    h1 -->|"存進 memory"| h2
    h2 -->|"存進 memory"| h3
```

- **梯度消失**：梯度要連乘很多次同一個 $W_{hh}$ ，前面的資訊學不到。**LSTM** 用 input / forget / output 三個 gate 控制要記什麼、忘什麼，memory 用 **加法** 更新，梯度傳得比較遠；**GRU** 是兩個 gate 的簡化版。
- **缺點**：要依序算、不能平行；遠處的資訊要一路存在 memory 裡帶過來，越遠越容易忘 → NLP 大多改用 Self-attention。
- **適用**：時間序列、語音、短文本。

<details>
<summary>詳細</summary>

$`\displaystyle h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b), \qquad y_t = W_{hy}h_t`$

用 BPTT（Backpropagation Through Time）訓練，梯度消失的原因見 [訓練基礎](01-training-fundamentals.md#4-梯度消失vanishing與梯度爆炸exploding)。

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

**為什麼需要**：影像直接攤平接全連接層，參數太多。100×100×3 的圖接 1,000 個神經元，第一層就有 $3 \times 10^7$ 個權重，很容易 overfit。

**兩個觀察 → 兩個簡化**：

| 觀察 | 簡化 |
|---|---|
| 認出一隻鳥，只要看到鳥嘴、眼睛這些 **局部 pattern**，不用看整張圖 | **Receptive field**：每個神經元只看一小塊（通常 3×3） |
| 同一個 pattern 會出現在圖的 **不同位置** | **Parameter sharing**：偵測同一種 pattern 的神經元共用參數，也就是一個 **filter** 掃過整張圖 |

```mermaid
flowchart LR
    I["輸入影像"] --> C1["Conv"] --> P1["Pooling"] --> C2["Conv"] --> P2["Pooling"] --> F["Flatten"] --> FC["FC"] --> S["Softmax"]
```

- **CNN = 受限的全連接層**：彈性變小，但這些限制剛好符合影像的特性，所以在影像上表現好。
- **疊越多層看越大**：第二層的 3×3，在原圖看到的是 5×5，越深的層抓到的 pattern 越大、越抽象。
- **Pooling**：縮小圖片、省運算，本身沒有參數。運算資源夠時，常常不做 pooling，改成全卷積。
- **缺點**：不能處理放大縮小、旋轉 → 訓練時要做 data augmentation。
- **適用**：影像分類、偵測、分割；語音、文字也能用 1D CNN。AlphaGo 也用 CNN（棋盤像一張 19×19 的圖），但不做 pooling。

<details>
<summary>詳細</summary>

### Receptive field 的常見設定

- **Kernel size**：receptive field 的高和寬，通常 3×3（channel 一律全看，所以不用講）。
- **Filter 數**：同一個 receptive field 由多個神經元（多個 filter）負責，每個 filter 產生輸出的一個 channel（feature map）。
- **Stride**：receptive field 每次移動的距離。通常讓相鄰的 receptive field 重疊，避免 pattern 剛好落在交界被漏掉。
- **Padding**：超出影像邊界的部分補值（補 0、補平均、補邊緣值）。

### 從 filter 的角度看

- filter 和影像對應位置做 **內積**（相乘再加總），值越大代表那個位置越像 filter 要找的 pattern。
- 「共用參數的神經元」和「掃過整張圖的 filter」是同一件事的兩種講法。

### 設計技巧

- **兩層 3×3 卷積** 的 receptive field 等於一層 5×5，但參數只要 $18C^2$ ，5×5 要 $25C^2$ ，中間還多一次非線性（VGG 的想法）。
- **1×1 卷積**：混合不同 channel 的資訊、降維，省下運算（Inception、ResNet bottleneck 都有用）。
- 和 ViT 比：CNN 的先驗假設強，資料不多時通常比較好訓練（見 [Self-attention](#四self-attention) 的 vs. CNN）。
- 經典模型（VGG、ResNet、EfficientNet……）見 [預訓練模型](07-pretrained-models.md)；shape 和參數量的計算見 [Shape 與參數量](05-shape-and-parameters.md#cnn)。

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（CNN）、[深度學習常用的三大模型：MLP、CNN、RNN](https://blog.csdn.net/Cchaofan/article/details/122027641)

</details>

---

## 四、Self-attention

**為什麼需要**：輸入是一排向量（一句話、一段聲音），每個向量要看「上下文」才能判斷。例如 *I saw a saw*，第一個 saw 是動詞、第二個是名詞；把每個字各自丟進全連接層，兩個 saw 只會得到一樣的答案。開一個 window 看左右鄰居也不夠：句子長短不一，window 開太大參數會爆炸。

**怎麼做**：每個輸出 $b^i$ 都看過 **所有** 輸入，依「相關程度」加權：

1. 每個輸入 $a^i$ 乘上三個矩陣，得到 $q^i$ （拿去問）、 $k^i$ （被比對）、 $v^i$ （內容）；
2. $q^1$ 和每個 $k^i$ 做內積，得到相關分數，過 softmax 變成權重 $\alpha'_{1,i}$ ；
3. $b^1 = \sum_i \alpha'_{1,i}\, v^i$ ：**誰和 $a^1$ 最相關，誰的 $v$ 就主導 $b^1$** 。

```mermaid
flowchart BT
    a1["a¹ 的 v¹"] -->|"0.1"| b1(("b¹"))
    a2["a² 的 v²"] -->|"0.7"| b1
    a3["a³ 的 v³"] -->|"0.1"| b1
    a4["a⁴ 的 v⁴"] -->|"0.1"| b1
    linkStyle 1 stroke-width:4px
```

$b^2$ 、 $b^3$ 、 $b^4$ 用同樣的方法 **同時** 算出來。要學的參數只有 $W^q$ 、 $W^k$ 、 $W^v$ 三個矩陣。

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

- **Multi-head**：「相關」有很多種（指代、語法……），所以開好幾組 $q, k, v$ ，每組找一種關係，最後把結果接起來。
- **沒有位置資訊**：self-attention 本身不管順序，要另外加 **positional encoding**。
- **為什麼除以 $\sqrt{d_k}$** ：維度越大，內積的值越大，softmax 會變得很尖（幾乎全給一個位置），梯度接近 0。
- **vs. RNN**：RNN 要把前面的資訊一路存在 memory 帶過來，也不能平行；self-attention 任兩個位置直接相連，全部同時算。
- **vs. CNN**：CNN 是「只看固定小範圍」的 self-attention，彈性較小。所以 **資料少時 CNN 較好，資料多時 self-attention（ViT）較好**。
- **缺點**：每兩個位置都要算一次分數， $O(n^2)$ 。序列很長（例如語音）時很貴。

<details>
<summary>詳細</summary>

### 矩陣形式

把所有輸入排成矩陣 $I$ ，一次算完：

- $Q = W^q I$ 、 $K = W^k I$ 、 $V = W^v I$ ；
- $A = K^\top Q$ ，每一格是兩個位置的相關分數，過 softmax 得到 **attention matrix** $A'$ ；
- 輸出 $O = V A'$ 。

上面是課程用 column 向量的寫法；論文用 row 向量，寫成 $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ ，是同一件事。

### 細節

- **為什麼除以 $\sqrt{d_k}$** ：假設 $q$ 、 $k$ 的每個元素是平均 0、變異數 1，內積 $q \cdot k$ 的變異數就是 $d_k$ 。除以 $\sqrt{d_k}$ 把變異數拉回 1。
- **相關分數的算法**：dot-product（內積，Transformer 用這個）；additive（把 $q$ 、 $k$ 接起來過 tanh 再乘一個矩陣，Bahdanau attention）。
- **Multi-head 的實作**：把 $q$ 、 $k$ 、 $v$ 各自投影成 $h$ 組，每組各算一次 attention，把 $h$ 個結果接起來再乘上 $W_O$ 。head 數是要調的超參數。
- **Self-attention vs. cross-attention**：self-attention 的 $q$ 、 $k$ 、 $v$ 都來自同一排向量；cross-attention 的 $q$ 來自 decoder， $k$ 、 $v$ 來自 encoder（見 [Transformer](#五transformer)）。
- **序列太長**：只看附近一段的 **truncated self-attention**（語音常用）；或用 Linformer、Performer 這類近似方法降低計算量，通常速度快但效果差一點。
- **用在圖（graph）**：只對有 edge 相連的節點算 attention，就是一種 GNN。
- **CV 的 attention**：SENet 的 channel attention（見 [預訓練模型](07-pretrained-models.md#senet2017)）。

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（Self-attention）、[基於 Keras 的 Attention 機制代碼實現及剖析](https://blog.csdn.net/qq_34862636/article/details/103457982)、[seq2seq + Attention 的對話系統實戰](https://blog.csdn.net/qq_35549634/article/details/106603346)

</details>

---

## 五、Transformer

**是什麼**：一個 Seq2seq 模型：輸入一個序列、輸出一個序列，輸出長度由模型自己決定（翻譯、語音辨識）。分成 encoder 和 decoder，兩邊都用 self-attention。

```mermaid
flowchart LR
    IN["輸入<br/>機 器 學 習"] --> ENC["Encoder × N<br/>self-attention + FC"]
    ENC -->|"cross-attention"| DEC["Decoder × N<br/>masked self-attention<br/>+ cross-attention + FC"]
    DEC --> OUT["輸出<br/>machine learning"]
    OUT -.->|"輸出的字當下一步的輸入"| DEC
```

- **Encoder**：每個 block = self-attention → FC，各自加上 **residual + LayerNorm**，疊 N 個。輸入要先加 positional encoding。
- **Decoder**：從 `<BOS>` 開始，**一次輸出一個字**，再把它當成下一步的輸入，直到輸出 `<EOS>`。
- **Masked self-attention**：decoder 是一個字一個字產生的，產生第 $t$ 個字時後面的字還不存在，所以只能看左邊。
- **Cross-attention**：decoder 拿自己的 $q$ ，去 encoder 的輸出（ $k$ 、 $v$ ）抽資訊，也就是「回頭看原文」。
- **優點**：可平行訓練、抓得到長距離依賴、模型和資料越大效果越好。**缺點**： $O(n^2)$ ，很吃資料。
- **三大家族**：只用 encoder → **BERT**（理解：分類、抽取）；只用 decoder → **GPT**（生成，現在的 LLM）；兩個都用 → **T5**（翻譯、摘要）。

<details>
<summary>詳細</summary>

### 1. 架構細節

- **Positional encoding**：原論文用 sinusoidal；也可以用可學習的位置向量；現在的 LLM 多用 **RoPE**。
- **Pre-LN vs. Post-LN**：原論文把 LayerNorm 放在殘差相加之後（Post-LN）。現在大多放在 sublayer 之前（Pre-LN），訓練比較穩定。
- **Autoregressive（AT）vs. Non-autoregressive（NAT）**：AT 一次輸出一個字；NAT 一次吃一整排 `<BOS>`、一步產生整句，比較快、也容易控制長度，但效果通常比 AT 差。

### 2. 訓練與解碼

- **Teacher forcing**：訓練時 decoder 的輸入給 **正確答案**，loss 是每一步輸出分佈和正確答案的 cross-entropy。
- **Exposure bias**：測試時 decoder 看到的是自己的輸出（可能有錯），和訓練時不一致，一步錯步步錯。**Scheduled sampling** 在訓練時故意給一些錯的輸入來緩解。
- **Greedy vs. beam search**：每步都挑機率最高的字不一定得到最好的整句；beam search 同時保留幾條候選路徑。答案明確的任務（語音辨識）比較有用；需要創意的任務（寫故事）反而會加入隨機性（sampling）。

### 3. 三大家族

| 類型 | 代表 | 預訓練目標 | 擅長 |
|---|---|---|---|
| Encoder-only | BERT、RoBERTa | Masked LM（克漏字） | 理解類任務：分類、NER、抽取式 QA、embedding |
| Decoder-only | GPT 系列、LLaMA | Next-token prediction | **生成**；現在的 LLM 都是這種 |
| Encoder-decoder | 原始 Transformer、T5、BART | Seq2seq / span corruption | 翻譯、摘要 |

### 4. 其他

- **用在影像上**：**ViT** 把影像切成 16×16 的 patch，每個 patch 當作一個 token（見 [預訓練模型](07-pretrained-models.md#vit2020)）。
- shape 和參數量的計算見 [Shape 與參數量](05-shape-and-parameters.md#transformer-encoder)。

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（Transformer）、[Attention Is All You Need](https://arxiv.org/abs/1706.03762)

</details>

---

## 六、四種架構比較

| | MLP | RNN / LSTM | CNN | Transformer |
|---|---|---|---|---|
| 先驗假設（inductive bias） | 無 | 順序、時間局部性 | 空間局部性、平移等變 | 很弱（要靠大量資料） |
| 能否平行計算 | ✅ | ❌（要依序算） | ✅ | ✅ |
| 長距離依賴 | — | 弱 | 要疊很多層 | 強（直接相連） |
| 典型資料 | 表格 | 序列、時間序列 | 影像、訊號 | 文字、影像、幾乎所有資料 |
