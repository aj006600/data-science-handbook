# Normalization 與 Dropout

> 舊筆記標題是「Machine Learning 基本知識」，但內容屬於深度學習，所以歸到這裡。

## 速記

- **BN**：對每個特徵（channel）**跨 batch** 做標準化（縱向）。**LN**：對每個樣本 **跨特徵** 做標準化（橫向）。
- BN **訓練和推論時的行為不同**：訓練用當前 batch 的統計量，推論用 running mean / var，所以推論前一定要切到 `model.eval()`。
- 標準化之後還會乘上可學習的 $\gamma$ 、加上 $\beta$ ，讓網路保有原本的表達能力。
- **Dropout**：訓練時以機率 $p$ 隨機關掉神經元，並把保留下來的輸出放大 $1/(1-p)$ （inverted dropout）；推論時不做 dropout。

---

## 一、Normalization

### 1. 公式（BN、LN 都一樣，差別在統計量在哪個維度上算）

```math
\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta
```

- $\gamma$ 、 $\beta$ 是可學習的參數。標準化之後，網路還能自己學回需要的尺度和平移。

### 2. Batch Normalization（縱向標準化）

針對 **單一神經元（特徵 / channel）**，用一個 mini-batch 裡所有樣本算出該神經元的平均和變異數。

### 3. Layer Normalization（橫向標準化）

針對 **單一樣本**，用該層所有維度的輸入算平均和變異數，同一個樣本的所有維度用同一組統計量轉換。

以一個 batch 的資料矩陣（列 = 樣本，欄 = 特徵）來看：

| | 特徵 1 | 特徵 2 | 特徵 3 | |
|---|---|---|---|---|
| 樣本 1 | $x_{11}$ | $x_{12}$ | $x_{13}$ | ← **LN**：沿著這一列算 $\mu$ 、 $\sigma$ |
| 樣本 2 | $x_{21}$ | $x_{22}$ | $x_{23}$ | |
| 樣本 3 | $x_{31}$ | $x_{32}$ | $x_{33}$ | |
| | ↑ **BN**：沿著這一欄算 $\mu$ 、 $\sigma$ | | | |

| | Batch Norm | Layer Norm |
|---|---|---|
| 統計量的範圍 | 每個特徵，跨整個 batch。CNN 輸入 (N, C, H, W) 時，對每個 C 在 N、H、W 上算 | 每個樣本，跨所有特徵。Transformer 對每個 token 在 `d_model` 上算 |
| 訓練 vs. 推論 | **不同**：推論時用訓練期間累積的 running mean / var | 相同 |
| 對 batch size 的依賴 | batch 太小時統計量不準 | 不依賴 |
| 常見用途 | CNN | RNN、**Transformer**、NLP |

### 4. 適用場景

- **BN**：batch size 夠大、資料分佈接近時適用。不適合 RNN 這類處理序列的網路（序列長度不一，每個 time step 的統計量也不同）。batch size 受限時（例如物件偵測），可以改用 SyncBN / 跨 GPU 的 BN（MegDet 的 CGBN），或改用 Group Norm。
- **LN**：適用於 batch size 小、動態網路、RNN，特別是 NLP。不需要保存 running statistics。如果同一層的特徵性質差很多（例如顏色和大小），LN 把它們一起標準化，可能會削弱模型的表達能力。

### 5. 其他變體

- **Instance Norm**：每個樣本的每個 channel 各自標準化，常用在風格轉換。
- **Group Norm**：把 channel 分組後，在組內標準化，不依賴 batch size，常用在偵測 / 分割。
- **RMSNorm**：只除以 RMS，不減平均，計算更省，LLaMA 等 LLM 都用它。

### 6. 為什麼 Normalization 有用？

1. **原論文的說法**：減少 internal covariate shift（每層輸入分佈一直變動的問題）。後來的研究對這個解釋有爭議。
2. **讓 loss landscape 更平滑**（Santurkar et al., 2018）：梯度變得更穩定、可預測，所以 **可以用更大的 learning rate**，收斂更快。
3. **權重伸縮不變性**：把權重 $W$ 整體放大，BN 的輸出不變，而且梯度會反比縮小，等於自動調整了有效的 learning rate，也讓訓練對初始化不那麼敏感。
4. **輕微的正規化效果**（BN）：每個 batch 的統計量帶有雜訊，效果類似 dropout。

> [!WARNING]
> **BN 最常見的 bug**：推論時忘了切到 `model.eval()`。BN 會繼續用當下 batch 的統計量，batch 很小（甚至只有 1 筆）時預測就會很不穩定。

---

## 二、Dropout

### 1. 什麼是 Dropout？

- **訓練時**：每個隱藏層神經元以機率 $p$ 被暫時「關掉」（輸出設為 0），輸入層和輸出層的神經元數不變，照常做 backprop。被關掉的節點這一輪不參與更新。
- **Inverted dropout**（主流實作）：訓練時把保留下來的輸出乘上 $\frac{1}{1-p}$ ，讓期望值和推論時一致。
- **推論時**：不做 dropout，所有神經元都用上。

### 2. 為什麼有效？

- 讓神經元不能依賴特定的其他神經元（避免 co-adaptation），學到比較穩健的特徵。
- 可以看成同時訓練了 $2^n$ 個共享權重的子網路，推論時近似取它們的平均（ensemble）。

### 3. 實務

- 常見的 $p$ ：全連接層 0.5；Transformer 約 0.1。CNN 有了 BN 之後比較少用 dropout。
- PyTorch 的 `nn.Dropout(p)` 和 Keras 的 `Dropout(rate)`，參數都是「**丟掉**」的機率。
- **MC Dropout**：推論時刻意保留 dropout，跑多次再看結果的分散程度，可以用來估計模型的不確定性。
- BN 和 Dropout 一起用可能互相干擾（variance shift）：dropout 通常放在 BN 之後，或乾脆二選一。
