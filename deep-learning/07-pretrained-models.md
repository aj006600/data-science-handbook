# 預訓練模型與經典架構

## 一、CNN 經典架構演進

```mermaid
flowchart TB
    subgraph R1["加深網路"]
        direction LR
        A["LeNet<br/>1998"] --> B["AlexNet<br/>2012"] --> C["VGG<br/>2014"] --> D["GoogLeNet / Inception<br/>2014"] --> E["ResNet<br/>2015"]
    end
    subgraph R2["更有效率的結構 → Transformer"]
        direction LR
        F["DenseNet / ResNeXt / Xception<br/>2016"] --> G["SENet / MobileNet / ShuffleNet<br/>2017"] --> H["EfficientNet<br/>2019"] --> I["ViT<br/>2020"] --> J["ConvNeXt<br/>2022"]
    end
    R1 --> R2
```

| 模型 | 核心想法 | 一句話記憶 |
|---|---|---|
| VGG（2014） | 全部用 3×3 卷積往深疊（16 / 19 層） | 簡單、規則，但參數多（VGG16 約 138M） |
| Inception / GoogLeNet（2014） | 同時用 1×1、3×3、5×5 卷積和 pooling，再把結果接起來 | 多尺度特徵 + 用 1×1 卷積降維省運算 |
| ResNet（2015） | 殘差連接 | 解決深層網路的 degradation，可以疊到 152 層 |
| DenseNet（2016） | 每一層都接收前面所有層的輸出（concat） | 特徵重複利用、參數少，但吃記憶體 |
| ResNeXt（2016） | 把一個 block 拆成很多條相同結構的分支（grouped conv） | 增加 **分支數**（cardinality）比加深、加寬更有效 |
| Xception（2016） | 用 depthwise separable conv 取代 Inception module | 「極致版 Inception」：空間和通道分開處理 |
| SENet（2017） | Channel attention | 學出每個 channel 的重要性 |
| MobileNet（2017） | Depthwise separable conv | 給手機用的輕量模型 |
| ShuffleNet（2017） | 1×1 的 group conv + channel shuffle | 輕量模型，讓不同 group 之間能交換資訊 |
| EfficientNet（2019） | NAS 找出基礎網路 + compound scaling | 兼顧準確率和效率 |
| ViT（2020） | 影像切成 patch，丟進 Transformer | Transformer 進入 CV |
| ConvNeXt（2022） | 用 Transformer 時代的設計重新改良 ResNet | 純 CNN 也能和 Swin Transformer 打平 |

### ResNet（2015）

**為什麼需要**：網路疊得越深，**訓練誤差反而越高**（56 層的網路比 20 層還差）。訓練誤差也變高，所以 **不是 overfitting**，而是越深越難最佳化（degradation）。

**怎麼做**：理論上，多出來的層只要學成「什麼都不做」（恆等映射）就不會變差，但要讓幾層非線性層剛好學成恆等映射很難。ResNet 改成學 **殘差** $F(x) = H(x) - x$ ，輸出是 $F(x) + x$ ：

```mermaid
flowchart TB
    X["x"] --> W1["Weight layer"] --> R1["ReLU"] --> W2["Weight layer"] --> ADD(("+"))
    X -->|"identity shortcut"| ADD
    ADD --> R2["ReLU"] --> OUT["H(x) = F(x) + x"]
```

- 如果恆等映射就是最佳解，只要把 $F(x)$ 推向 0（權重往 0 學）就好，比從頭學出恆等映射簡單得多。
- **Shortcut** 讓梯度可以沿著恆等路徑直接往回傳，也緩解了梯度消失。

<details>
<summary>詳細</summary>

**Bottleneck block**（ResNet-50 / 101 / 152）：256-d 輸入 → 1×1 conv 降到 64 → 3×3 conv 64 → 1×1 conv 升回 256，再和 shortcut 相加。先降維再升維，大幅節省參數和運算。

**常見誤解**：

- 殘差學習不是「強迫 $F(x)$ 變成 0」，而是當恆等映射是最佳解時， $F(x)$ **很容易** 學到 0。
- Bottleneck 指的是 1×1 → 3×3 → 1×1 的 block 設計，跟 autoencoder 無關。

**ResNeXt（2016）**：

- 架構和 ResNet 類似，差別是把一個 block 拆成很多條 **結構相同** 的分支（split-transform-merge），再把分支的輸出 **相加**。實作上等同於 grouped convolution。
- 分支數稱為 **cardinality**（例如 ResNeXt-50 32×4d 是 32 條分支）。實驗顯示，增加 cardinality 比加深或加寬更有效。

> 參考：[直觀理解 ResNet：簡介、觀念及實作](https://medium.com/@rossleecooloh/%E7%9B%B4%E8%A7%80%E7%90%86%E8%A7%A3resnet-%E7%B0%A1%E4%BB%8B-%E8%A7%80%E5%BF%B5%E5%8F%8A%E5%AF%A6%E4%BD%9C-python-keras-8d1e2e057de2)、[CNN 經典模型：GoogLeNet、ResNet、DenseNet with PyTorch code](https://medium.com/ching-i/%E5%8D%B7%E7%A9%8D%E7%A5%9E%E7%B6%93%E7%B6%B2%E7%B5%A1-cnn-%E7%B6%93%E5%85%B8%E6%A8%A1%E5%9E%8B-googlelenet-resnet-densenet-with-pytorch-code-1688015808d9)、[ResNeXt 架構](https://liaowc.github.io/blog/resnext-structure/)

</details>

### EfficientNet（2019）

**為什麼需要**：放大 CNN 有三個方向：加深（depth）、加寬（channel 數）、提高輸入解析度。只放大其中一個，很快就沒有效益。

**怎麼做**：

1. 用 NAS 找出一個小而好的基礎網路 **B0**；
2. **Compound scaling**：用一個係數 $\phi$ 同時按固定比例放大深度、寬度、解析度， $\phi$ 每加 1，計算量約變成 2 倍，得到 B1 – B7。

<details>
<summary>詳細</summary>

計算量（FLOPs）約和 $d \cdot w^2 \cdot r^2$ 成正比：

| 方向 | 做法 | 放大 2 倍時的計算量 |
|---|---|---|
| Depth $d$ | 增加層數 | ×2 |
| Width $w$ | 增加 channel 數 | ×4 |
| Resolution $r$ | 增加輸入解析度 | ×4 |

$`\displaystyle d = \alpha^\phi,\quad w = \beta^\phi,\quad r = \gamma^\phi, \qquad \text{s.t.}\ \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2,\ \ \alpha,\beta,\gamma \ge 1`$

論文的結果是 $\alpha=1.2$ 、 $\beta=1.1$ 、 $\gamma=1.15$ 。

**擴展係數不是直接用 NAS 找的**，而是分兩步：

1. 用 **NAS**（類似 MnasNet，同時考慮準確率和 FLOPs）找出 **基礎網路 B0**，由 MobileNetV2 的 MBConv 加上 SE 組成；
2. 在 B0 上用小規模的 **grid search** 找出 $\alpha$ 、 $\beta$ 、 $\gamma$ 。

**NAS（Neural Architecture Search）**：讓演算法依需求（performance、硬體限制）自動找出最好的網路架構。分成三部分：

- **search space**：可以選哪些操作、怎麼連接；
- **search strategy**：強化學習、演化演算法、可微分的 DARTS 等；
- **performance estimation strategy**：怎麼快速估計候選架構的表現。

> 參考：[EfficientNet：模型放大的新思維](https://spingence.medium.com/efficientnet-%E6%A8%A1%E5%9E%8B%E6%94%BE%E5%A4%A7%E7%9A%84%E6%96%B0%E6%80%9D%E7%B6%AD-bef2062ff070)、[Neural Architecture Search 介紹](https://medium.com/ai-academy-taiwan/%E6%8F%90%E7%85%89%E5%86%8D%E6%8F%90%E7%85%89%E6%BF%83%E7%B8%AE%E5%86%8D%E6%BF%83%E7%B8%AE-neural-architecture-search-%E4%BB%8B%E7%B4%B9-ef366ffdc818)

</details>

### SENet（2017）

**是什麼**：CNN 的 **channel attention**。學出每個 channel 的重要性，重要的放大、不重要的壓小。可以當成一個模組插進任何 CNN（SENet-154 是 ILSVRC 2017 冠軍）。

```mermaid
flowchart LR
    U["特徵圖 H×W×C"] --> SQ["Squeeze<br/>每個 channel 平均成一個數"]
    SQ --> EX["Excitation<br/>兩層 FC + Sigmoid<br/>→ 每個 channel 的權重"]
    EX --> SC["Scale<br/>每個 channel 乘上權重"]
    U --> SC
```

<details>
<summary>詳細</summary>

- **Squeeze**：對每張特徵圖做全局平均池化，壓成 1×1×C，取得每個通道的全局資訊。
- **Excitation**：兩層全連接層（C → C/r → C，降維比例 $r$ 通常是 16）學出通道之間的依賴關係，最後用 sigmoid 得到每個通道的權重。
- **Scale**：把權重乘回原本的特徵圖。

> 參考：[SENet 模組](https://blog.csdn.net/wind82465/article/details/117515584)、[SE-Net 架構介紹](https://liaowc.github.io/blog/SENet-structure/)

</details>

### ViT（2020）

**是什麼**：把影像切成 16×16 的 patch，每個 patch 當成一個 token，丟進 Transformer encoder。

```mermaid
flowchart LR
    I["影像"] --> P["切成 16×16 的 patch"] --> E["每個 patch 線性投影<br/>+ 位置 embedding + CLS"] --> T["Transformer encoder"] --> C["CLS 的輸出 → 分類"]
```

- **先驗假設比 CNN 弱**，所以 **需要大規模預訓練**（ImageNet-21k、JFT-300M）才贏得過 CNN；資料少時 CNN 比較好（見 [Self-attention vs. CNN](04-architectures.md#四self-attention)）。
- DeiT 改良了訓練方法，讓 ViT 在較少資料下也能訓練。

### 其他 CNN

Inception（多尺度卷積）、Xception / MobileNet（depthwise separable conv）、ShuffleNet（group conv + channel shuffle）的一句話見上表。

<details>
<summary>詳細</summary>

- **Inception**：同時進行多種尺寸的卷積和池化，再把輸出接起來，讓模型能抓不同尺度的特徵。用 1×1 卷積先降維，避免計算量暴增。v2 / v3 再把 5×5 拆成兩個 3×3、把 $n \times n$ 拆成 $1 \times n$ + $n \times 1$ ，並加入 BN。
- **Xception**：把 Inception module 換成 **depthwise separable convolution**，空間和通道分開處理：
  - **depthwise convolution**：每個 channel 各自做空間卷積；
  - **pointwise convolution**（1×1）：再把不同 channel 的資訊融合起來。
- **MobileNet**：大量使用 depthwise separable conv，計算量是一般卷積的 $\frac{1}{C_{out}} + \frac{1}{k^2}$ 倍，3×3 卷積時約省 8–9 倍。
  - V2：inverted residual + linear bottleneck；
  - V3：用 NAS 搜尋架構，加入 SE 和 h-swish。
- **ShuffleNet**：1×1 卷積也改成 group conv 來省運算，再用 **channel shuffle** 打亂通道順序，讓不同 group 之間能交換資訊。
- **Capsule Networks**（2017，Hinton）：用向量（capsule）取代單一數值的神經元。向量長度代表物體存在的機率，方向代表姿態；capsule 之間用 dynamic routing 傳遞資訊。比較能表達「部件 ↔ 整體」的關係，但訓練慢、難擴展，沒有普及。
- **PNASNet**（Progressive NAS）：從簡單到複雜逐步搜尋 cell，並用代理模型預測表現，比 NASNet 的搜尋更有效率。

> 參考：[Inception 系列：InceptionV2、InceptionV3](https://medium.com/ching-i/inception-%E7%B3%BB%E5%88%97-inceptionv2-inceptionv3-93cd42054d23)、[Inception 系列：Xception](https://medium.com/ching-i/inception-%E7%B3%BB%E5%88%97-xception-fd2a4a4e7e82)

</details>

---

## 二、物件偵測與分割

- **Two-stage vs. one-stage**：two-stage 先提出候選框、再逐一分類，比較準；one-stage 整張圖一次預測位置和類別，比較快、可以即時。
- **DETR** 用 Transformer 把偵測當成「集合預測」，不需要 anchor 和 NMS。
- **分割**：U-Net 是 encoder-decoder + skip connection，醫學影像常用。

| 模型 | 年份 | 類型 | 核心想法 |
|---|---|---|---|
| Faster R-CNN | 2015 | Two-stage 偵測 | 先用 RPN 提出候選框，再對每個候選框分類並微調位置。準但慢 |
| YOLO | 2016– | One-stage 偵測 | You Only Look Once：整張圖只跑一次網路，同時預測位置和類別，**速度快、可即時** |
| SSD | 2016 | One-stage 偵測 | 在多個尺度的特徵圖上用 default box 做預測 |
| Mask R-CNN | 2017 | 實例分割 | Faster R-CNN + mask 分支，並用 RoIAlign 修正 RoI Pooling 的對齊誤差 |
| DETR | 2020 | Transformer 偵測 | 用 Hungarian matching 配對預測和答案，**不需要 anchor 和 NMS**；收斂慢 |
| U-Net | 2015 | 語意分割 | Encoder-decoder + skip connection（concat）。少量資料也能用；也是 diffusion model 的骨幹之一 |
| DeepLab | 2015– | 語意分割 | 空洞卷積（atrous conv）+ ASPP 抓多尺度資訊 |

<details>
<summary>補充：DeepDream</summary>

**DeepDream** 不是預訓練模型，而是一種 **視覺化技術**：對一個預訓練好的 CNN（例如 Inception），用梯度上升修改 **輸入影像** 來放大某些神經元的激活，產生迷幻風格的圖片。

</details>

---

## 三、NLP / 語言模型的預訓練模型

| 模型 | 年份 | 架構 | 預訓練目標 | 用途 |
|---|---|---|---|---|
| word2vec / GloVe | 2013 / 2014 | 淺層模型 | 用上下文預測詞 / 共現矩陣 | 靜態詞向量（一個詞只有一個向量） |
| ELMo | 2018 | BiLSTM | 雙向語言模型 | 和上下文有關的詞向量 |
| BERT | 2018 | Encoder-only | Masked LM + NSP | 分類、NER、抽取式 QA |
| GPT 系列 | 2018– | Decoder-only | Next-token prediction | 生成；規模放大後就是 LLM |
| RoBERTa | 2019 | Encoder-only | 只用 MLM（拿掉 NSP）、更多資料、dynamic masking | 更強的 BERT |
| T5 | 2019 | Encoder-decoder | Span corruption，所有任務都轉成 text-to-text | 翻譯、摘要、多任務 |
| LLaMA、Qwen 等開源 LLM | 2023– | Decoder-only | Next-token prediction + 指令微調 | 對話、生成、agent |
| Sentence-BERT 等 embedding 模型 | 2019– | Encoder | 對比學習 | 語意搜尋、RAG 的檢索 |

---

## 四、模型庫

| 來源 | 說明 |
|---|---|
| Hugging Face Hub | NLP、CV、音訊、多模態，幾乎都有；搭配 `transformers`、`timm`、`diffusers` 使用 |
| timm | PyTorch 影像模型最完整的庫，有多種資料集訓練的權重 |
| torchvision / Keras Applications | 框架內建的經典 CV 模型（分類以 ImageNet 為主） |
| Kaggle Models（原 TensorFlow Hub） | TF / JAX 生態系的模型 |
| 雲端 / API | OpenAI、Anthropic、Google 等的模型 API；AWS Bedrock、Azure AI、Vertex AI 等雲端平台 |

> 參考：[預訓練模型 (2019-04-26)](https://blog.csdn.net/w275840140/article/details/89532040)
