# 資料分析流程

## 0. 整體流程

```mermaid
flowchart LR
    A["釐清問題<br/>與指標"] --> B["EDA"] --> C["資料清洗"] --> D["切分<br/>train/val/test"] --> E["特徵工程<br/>前處理"] --> F["Baseline"] --> G["迭代改進"] --> H["解讀<br/>溝通"] --> I["部署<br/>監控"]
    G -->|"錯誤分析"| E
    I -->|"資料漂移"| A
```

- **先切分，再 fit 任何前處理**：標準化、補值、target encoding、重新抽樣，都只能用訓練集算，否則會資料洩漏。時間序列要 **依時間切**。
- **先做 baseline**：用最簡單的方法找出可行的方向，再迭代。
- **可解釋性 ≠ 因果**：SHAP、feature importance 只說明模型怎麼預測，不能證明因果。

<details>
<summary>詳細：每一步要做什麼</summary>

以結構化資料為例：

1. **釐清問題**：業務目標是什麼？要轉成哪一種 ML 任務（分類、迴歸、排序、預測）？用什麼指標評估？有什麼限制（推論延遲、可解釋性）？
2. **EDA**：了解資料的分佈、缺失、異常，以及特徵和目標的關係。
3. **資料清洗**：補缺失值、處理異常值、統一格式。
4. **切分資料**：train / validation / test；時間序列要依時間切。後面所有要「fit」的處理都只用訓練集。
5. **特徵工程與前處理**：標準化、編碼、做新特徵；樣本不平衡時，只在訓練集上重新抽樣或調 class weight。
6. **建立 baseline**：先用最簡單的方法（統計、傳統 ML、預訓練的 DL 模型）找出初步可行的方向。
7. **迭代改進**：在比較好的幾個方法上多做嘗試，例如特徵選擇、降維、調參；DL 的話可以調架構、找有幫助的 module、設計更適合的 loss。
8. **解讀與溝通**：模型可解釋性、錯誤分析、用業務語言說明結果。
9. **部署與監控**：監控資料漂移和模型表現，決定多久重新訓練一次。

</details>

---

## 1. 情境題的思路

**一定要先問清楚**：

1. **要預測的到底是什麼？** 例：要預測的是「備料的存貨」，還是「終端的需求量」？
2. **可以用哪些特徵？** 只能用題目給的，還是可以加入 domain 特徵、自己做特徵？
3. **baseline 是什麼？** 先從最簡單的模型開始。例如時間序列先試 naive / ARIMA，影像先試預訓練的 ResNet。

**再依需求調整**：準確度要求、推論延遲、迭代速度、要預測的目標有多少個、需不需要解釋。

<details>
<summary>詳細</summary>

**思考大方向**：用什麼特徵？怎麼建模？追蹤什麼 loss？怎麼評估？

**驗證方式**：

- 時間序列：把過去資料切成很多段做 **回測**（rolling-origin backtesting），驗證每一段之後的預測準確度。
- 一般資料：照比例分層抽樣做驗證；必要時依業務需求調整 loss 的設計（例如低估和高估的成本不同）。

**例：要預測很多種物料**：歷史資料有多長？物料之間有什麼共同特徵？可以先 **分群**，再依群建模；或用一個 **global model**（所有物料一起訓練，把物料特徵當輸入）。

| 考量 | 情況 A | 情況 B |
|---|---|---|
| **準確度要求** | 要求高：GBDT / DL、更多特徵、調參、ensemble / stacking | 夠用就好：簡單、可解釋的模型，甚至規則 |
| **推論耗時** | 要求低延遲：線性模型、小型樹模型、模型蒸餾、預先批次算好 | 可以接受較慢：大型 ensemble、DL |
| **迭代速度** | 要快：簡單特徵、自動化 pipeline、增量 / online learning | 可以慢：複雜模型，定期重新訓練 |
| **預測目標的數量** | 很多（上千個 SKU 或序列）：global model 或先分群；auto-ARIMA、LightGBM 這類能自動化的方法 | 很少：針對每個目標仔細分析、個別調整模型 |
| **需要解釋 / 因果** | 需要：見下方的說明 | 不需要：以預測表現為主 |

</details>

### 「需要可解釋性」vs.「需要因果」

- **可解釋性**：模型 **為什麼這樣預測**。看係數、feature importance、SHAP。
- **因果**：**改變 X 會不會讓 Y 改變**。黃金標準是隨機實驗（A/B test）；只有觀察資料時，用 DiD、propensity score、工具變數、斷點迴歸等方法。
- **SHAP、feature importance 不能當因果證據**：它們只描述模型學到的相關性，可能受干擾因子、共線性影響。
- **AIC / BIC 是用來選模型的**；單一係數顯不顯著，看 t-test 的 p-value。

<details>
<summary>詳細</summary>

- **可解釋性工具**：
  - 統計模型：看係數和它的 t-test / p-value；
  - 樹模型：feature importance（permutation importance 比較可靠）；
  - 任何模型：SHAP、PDP / ICE。
- **因果推論**：
  - 觀察資料的方法：DiD（差異中的差異）、propensity score matching / weighting、工具變數（IV）、斷點迴歸（RDD）、synthetic control；
  - 要先用 **因果圖（DAG）** 想清楚有哪些干擾因子（confounder）。

</details>

---

## 2. 探索式資料分析（EDA）

- **先看全貌**：有哪些欄位、型態是數值還是類別、目標變數是什麼、**是否不平衡**。
- **缺失值、離群值**：有多少、分佈在哪裡。
- **相關性**：Pearson 只抓線性關係，Spearman 可以抓單調關係。
- **洩漏檢查**：預測力好得不合理的特徵，常常是用到了未來的資訊。

<details>
<summary>詳細</summary>

### 結構化資料

- **敘述性統計與視覺化**：
  - 單變數：直方圖、盒鬚圖、小提琴圖；
  - 雙變數：pairplot；
  - 相關性：heatmap。
- 適當時做 **購物籃分析（association rules）**，常見演算法是 Apriori、FP-Growth：

| 指標 | 公式 | 意義 |
|---|---|---|
| Support | $P(A \cap B)$ | A、B 一起出現的比例 |
| Confidence | $P(B \mid A)$ | 買了 A 的人，有多少也買了 B |
| Lift | $\dfrac{P(B \mid A)}{P(B)}$ | **> 1 代表 A、B 一起出現的機率比「兩者獨立」時更高** |

### 非結構資料：影像（CV）

1. 看影像大小、pixel 值、類別數量的分佈，隨機抽樣本實際看一看。
2. 先用預訓練的 CNN 抽出 embedding，再用 t-SNE / UMAP 降到 2D **視覺化**，看聚類情況。
3. 用 isolation forest 或 AE / VAE 的重建誤差找出奇怪的資料（錯標、重複、損壞的圖），檢查後再決定是否剔除。

> 參考：[資料視覺化](https://ithelp.ithome.com.tw/articles/10289040)、[敘述性統計](https://ithelp.ithome.com.tw/articles/10291559)

</details>

---

## 3. 資料清洗

- **缺失值先問為什麼缺**：
  - 完全隨機缺（MCAR）→ 直接刪也不會偏；
  - 和其他變數有關（MAR）→ 用其他變數補值；
  - 和缺失值本身有關（MNAR，例如高收入的人不填收入）→ 很難補，加一個「是否缺失」的特徵。
- **XGBoost、LightGBM 可以直接處理缺失值**，不一定要先補。
- **異常值不要一律刪掉**：先判斷是錯誤資料（輸入錯誤、感測器故障），還是真實的極端值。在詐欺偵測裡，異常值往往就是要抓的目標。

<details>
<summary>詳細</summary>

### 缺失值

| 機制 | 意思 | 處理 |
|---|---|---|
| MCAR（完全隨機缺失） | 缺不缺和任何變數都無關 | 直接刪除也不會有偏誤 |
| MAR（隨機缺失） | 缺不缺和 **其他已觀察到的變數** 有關 | 用其他變數補值（KNN、iterative imputer、模型預測） |
| MNAR（非隨機缺失） | 缺不缺和 **缺失值本身** 有關 | 補值也很難修正；加一個「是否缺失」的指標特徵，或另外建模 |

**常見方法**：刪除；平均數 / 中位數 / 眾數；前向 / 後向填補（時間序列）；內插；KNN；模型預測。

### 異常值的偵測

- IQR：小於 $`Q_1 - 1.5\,IQR`$ 或大於 $`Q_3 + 1.5\,IQR`$ ；
- z-score： $\lvert z \rvert \gt 3$ ；
- isolation forest。

### 其他

數值錯誤、含有特殊字元、資料型態不一致、重複資料、單位不一致。

> 參考：[遺失資料處理](https://ithelp.ithome.com.tw/articles/10289556)

</details>

---

## 4. 前處理與特徵工程

> 資料和特徵決定了機器學習的上限，模型和演算法只是在逼近這個上限。

- **要 fit 的處理只能用訓練集**：標準化、補值、target encoding、SMOTE 都一樣；target encoding 要在 CV 的每一折裡做。
- **縮放**：KNN、SVM、線性模型、神經網路需要；**樹模型不需要**。
- **不平衡資料**：class weight、重新抽樣（只在訓練集）、調整閾值、換成合適的指標。見 [詐欺偵測案例](../case-studies/credit-card-fraud-detection.md)。
- **t-SNE / UMAP 只拿來視覺化**，不要拿降維、聚類的結果當模型的輸入特徵。

<details>
<summary>詳細</summary>

### 結構化資料

| 項目 | 做法 | 注意 |
|---|---|---|
| 縮放 | 標準化（z-score）、Min-Max 正規化 | 樹模型不需要 |
| 類別編碼 | One-hot、ordinal、target encoding、embedding | target encoding 要在 CV 裡做，否則會洩漏 |
| 做新特徵 | 聚合統計、比例、日期時間特徵、lag / rolling（時間序列）、domain 特徵 | |
| 特徵選擇 | Filter（相關係數、mutual information、卡方）、Wrapper（RFE）、Embedded（L1、樹模型的重要性） | |
| 不平衡資料 | Undersampling / oversampling / SMOTE、class weight、調整閾值、換成合適的指標 | 只能在訓練集做 |
| 平滑 | 移動平均等方法 | 雜訊多的感測器、穿戴式裝置資料 |
| 標註品質 | 檢查標註一致性、修正錯標 | |

### 影像（CV）

1. 調整影像大小和正規化方式，符合預訓練模型的要求。
2. Data augmentation：翻轉、裁切、色彩抖動、加雜訊、mixup / cutmix。
3. 要降維當特徵的話，用 **PCA** 或 **CNN embedding**。

### 為什麼 t-SNE 不能當特徵

- 它沒有辦法轉換新資料（沒有 `transform`）；
- 只保留局部結構，群和群之間的距離沒有意義；
- 每次跑出來的結果都不同。

> 參考：[不平衡資料處理](https://ithelp.ithome.com.tw/articles/10294614)、[資料正規化與標準化](https://ithelp.ithome.com.tw/articles/10293893)、[資料平滑化（時間序列適用）](https://ithelp.ithome.com.tw/articles/10291930)

</details>

---

## 5. 建模與驗證

| 資料 | 先試 |
|---|---|
| 表格資料 | GBDT（LightGBM / XGBoost / CatBoost）；需要可解釋性時用 logistic / linear regression |
| 時間序列 | naive / seasonal naive → ETS / ARIMA → GBDT + lag 特徵 → DL（見 [時間序列](02-time-series.md)） |
| 影像 | 預訓練的 CNN / ViT + fine-tune |
| 文字 | 預訓練的 Transformer / LLM embedding |
| 異常偵測（沒有標籤） | Isolation forest、autoencoder、one-class SVM |

- **驗證方式要符合資料的結構**：類別不平衡用 stratified K-fold；同一個使用者的資料不能同時出現在訓練和驗證集（group K-fold）；時間序列 **不能打亂順序**（walk-forward）。

<details>
<summary>詳細</summary>

### 驗證方式

| 方法 | 適用 |
|---|---|
| K-fold | 一般資料 |
| Stratified K-fold | 分類、類別不平衡 |
| Group K-fold | 同一個使用者 / 病人的資料不能同時出現在訓練和驗證集 |
| Time series split（walk-forward） | 時間序列，不能打亂順序 |
| Nested CV | 同時要調參又要估計泛化表現 |

### 各類模型（iThome 系列文）

- **監督式**：
  - [K-近鄰（KNN）](https://ithelp.ithome.com.tw/articles/10297550)
  - [決策樹](https://ithelp.ithome.com.tw/articles/10297941)
  - [單純貝氏（Naïve Bayes）](https://ithelp.ithome.com.tw/articles/10298800)
  - [SVM](https://ithelp.ithome.com.tw/articles/10299494)
  - [隨機森林](https://ithelp.ithome.com.tw/articles/10300179)
  - [XGBoost](https://ithelp.ithome.com.tw/articles/10300662)
  - [類神經網路](https://ithelp.ithome.com.tw/articles/10303151)
  - [RNN → 時間序列、CNN → 影像](https://ithelp.ithome.com.tw/articles/10304876)
- **非監督式**：
  - [K-Means、K-Medoids](https://ithelp.ithome.com.tw/articles/10301007)
  - [分群數目衡量](https://ithelp.ithome.com.tw/articles/10301492)
- **其他工具**：
  - [動態時間校正（DTW）](https://ithelp.ithome.com.tw/articles/10302562)
  - [時頻譜（Spectrogram）](https://ithelp.ithome.com.tw/articles/10305904)
  - [3D CNN（影片辨識）](https://ithelp.ithome.com.tw/articles/10306199)
  - [自編碼器（Autoencoder）](https://ithelp.ithome.com.tw/articles/10306628)
- **訓練與評估**：
  - [解決 Overfitting / Underfitting](https://ithelp.ithome.com.tw/articles/10305467)
  - [選擇衡量指標](https://ithelp.ithome.com.tw/articles/10295176)
  - [交叉驗證](https://ithelp.ithome.com.tw/articles/10296073)

KNN 常被誤稱為「K-近鄰分群法」。**KNN 是監督式的分類 / 迴歸**，不是分群；分群（非監督式）才是 K-Means。

</details>

---

## 6. 結果解讀

- **可解釋的模型**：線性模型看係數，決策樹看規則。
- **事後解釋工具**：permutation importance、SHAP、PDP / ICE。
- **錯誤分析**：依不同區段（地區、使用者類型、時間）看模型在哪裡表現差。
- **溝通**：用業務語言說明結果和不確定性（例如「多抓到 X% 的詐欺，代價是每天多 Y 筆人工審核」）。
