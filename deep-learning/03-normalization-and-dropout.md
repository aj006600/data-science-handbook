# Normalization 與 Dropout

## 一、Normalization

**為什麼需要**：輸入各維度的尺度差很多時（例如 $x_1$ 在 0–1、 $x_2$ 在 0–1000），參數改一點點，對 loss 的影響在不同方向差很多 → error surface 一個方向很陡、另一個方向很平，很難訓練。把每個維度標準化成平均 0、變異數 1，error surface 會比較「圓」，可以用比較大的 learning rate。每一層的輸出也有同樣的問題，所以每一層都做。

```math
\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta
```

$\gamma$ 、 $\beta$ 是可學習的參數：標準化完，網路還能自己學回需要的尺度和平移。

**BN 和 LN 只差在 $\mu$ 、 $\sigma$ 沿著哪個方向算**（列 = 樣本，欄 = 特徵）：

| | 特徵 1 | 特徵 2 | 特徵 3 | |
|---|---|---|---|---|
| 樣本 1 | $x_{11}$ | $x_{12}$ | $x_{13}$ | ← **LN**：每個樣本沿著這一列算 |
| 樣本 2 | $x_{21}$ | $x_{22}$ | $x_{23}$ | |
| 樣本 3 | $x_{31}$ | $x_{32}$ | $x_{33}$ | |
| | ↑ **BN**：每個特徵沿著這一欄（跨 batch）算 | | | |

| | Batch Norm | Layer Norm |
|---|---|---|
| 統計量的範圍 | 每個特徵，跨整個 batch。CNN 輸入 (N, C, H, W) 時，對每個 C 在 N、H、W 上算 | 每個樣本，跨所有特徵。Transformer 對每個 token 在 `d_model` 上算 |
| 訓練 vs. 推論 | **不同**：推論時沒有 batch，改用訓練期間累積的 running mean / var | 相同 |
| 對 batch size 的依賴 | batch 太小時統計量不準 | 不依賴 |
| 常見用途 | CNN | RNN、**Transformer**、NLP |

- **BN 最常見的 bug**：推論時忘了 `model.eval()`，BN 會繼續用當下 batch 的統計量，batch 很小時預測很不穩定。
- **LLM 多用 RMSNorm**：只除以 RMS、不減平均，計算更省。
- **為什麼有用**：讓 error surface 更平滑 → 可以用更大的 learning rate、收斂更快。原論文說的「減少 internal covariate shift」後來有爭議。

<details>
<summary>詳細</summary>

### 適用場景

- **BN**：batch size 夠大、資料分佈接近時適用。不適合 RNN 這類處理序列的網路（序列長度不一，每個 time step 的統計量也不同）。batch size 受限時（例如物件偵測），可以改用 SyncBN / 跨 GPU 的 BN（MegDet 的 CGBN），或改用 Group Norm。
- **LN**：適用於 batch size 小、動態網路、RNN，特別是 NLP。不需要保存 running statistics。如果同一層的特徵性質差很多（例如顏色和大小），LN 把它們一起標準化，可能會削弱模型的表達能力。

### 其他變體

- **Instance Norm**：每個樣本的每個 channel 各自標準化，常用在風格轉換。
- **Group Norm**：把 channel 分組後，在組內標準化，不依賴 batch size，常用在偵測 / 分割。
- **RMSNorm**：只除以 RMS，不減平均，LLaMA 等 LLM 都用它。

### 為什麼 Normalization 有用

1. **原論文的說法**：減少 internal covariate shift（每層輸入分佈一直變動的問題）。後來的研究對這個解釋有爭議。
2. **讓 loss landscape 更平滑**（Santurkar et al., 2018）：梯度變得更穩定、可預測，所以可以用更大的 learning rate。
3. **權重伸縮不變性**：把權重 $W$ 整體放大，BN 的輸出不變，而且梯度會反比縮小，等於自動調整了有效的 learning rate，也讓訓練對初始化不那麼敏感。
4. **輕微的正規化效果**（BN）：每個 batch 的統計量帶有雜訊，效果類似 dropout。

### BN 的細節

- 本來應該用整個資料集算 $\mu$ 、 $\sigma$ ，BN 用一個 batch 來近似，所以 batch 要夠大。
- 同一個 batch 裡的樣本會透過 $\mu$ 、 $\sigma$ 互相影響，不再是各自獨立處理。
- 推論時一次可能只有一筆資料，所以訓練時就把每個 batch 的 $\mu$ 、 $\sigma$ 算 moving average 存起來。

> 參考：[李宏毅《機器學習 2021》](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)（Batch Normalization）

</details>

---

## 二、Dropout

**是什麼**：訓練時，每個隱藏層的神經元以機率 $p$ 被暫時關掉（輸出設為 0）；推論時不關，全部用上。

**為什麼有效**：神經元不能依賴特定的其他神經元，只好學比較穩健的特徵；也可以看成同時訓練了很多個共享權重的子網路，推論時近似取它們的平均（ensemble）。

- **Inverted dropout**（主流實作）：訓練時把保留下來的輸出乘上 $\frac{1}{1-p}$ ，讓期望值和推論時一致，推論時就不用再調整。
- **常見的 $p$** ：全連接層 0.5；Transformer 約 0.1。PyTorch 的 `nn.Dropout(p)`、Keras 的 `Dropout(rate)`，參數都是「**丟掉**」的機率。
- 和 BN 一樣，推論前要 `model.eval()` 才會關掉 dropout。

<details>
<summary>詳細</summary>

- 被關掉的節點這一輪不參與更新；輸入層和輸出層的神經元數不變，照常做 backprop。
- CNN 有了 BN 之後比較少用 dropout。
- **MC Dropout**：推論時刻意保留 dropout，跑多次再看結果的分散程度，可以用來估計模型的不確定性。
- BN 和 Dropout 一起用可能互相干擾（variance shift）：dropout 通常放在 BN 之後，或乾脆二選一。

</details>
