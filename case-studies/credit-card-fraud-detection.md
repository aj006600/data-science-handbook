# Case Study：信用卡詐欺偵測（極度不平衡資料）

## 問題

- **極度不平衡**：28 萬筆交易裡只有 492 筆詐欺（**0.172%**）。全部猜「正常」就有 99.83% 的 accuracy。
- **錯誤成本不對稱**：漏抓（FN）是直接的詐欺損失；誤報（FP）是客戶的卡被擋、人工審核的成本。
- **特徵已匿名化**：`V1`–`V28` 是 PCA 轉換過的，能做的特徵工程主要只有 `Time`、`Amount`。

<details>
<summary>詳細：資料集</summary>

**Credit Card Fraud Detection**（ULB）：[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)、[OpenML](https://www.openml.org/search?type=data&status=active&qualities.NumberOfInstances=between_100000_1000000&qualities.NumberOfClasses=%3D_2&id=1597&sort=runs)

| 項目 | 內容 |
|---|---|
| 筆數 | 284,807 筆交易（歐洲持卡人，2013 年 9 月的兩天） |
| 詐欺 | 492 筆（0.172%） |
| 特徵 | `V1`–`V28`（已經過 PCA 轉換、匿名化）、`Time`、`Amount` |
| 目標 | `Class`（1 = 詐欺） |

</details>

---

## 常見陷阱

1. **先抽樣再切分 → 資料洩漏**：應該 **先切分，再只對訓練集抽樣**；做 CV 時要把抽樣放進每一折裡（例如 `imblearn` 的 `Pipeline`）。
2. **在抽樣過的測試集上評估 → 分數虛高**：很多 notebook 的「F1 97%」是在正負樣本接近 1:1 的測試集上算的。測試集一定要維持 **原始分佈**。
3. **用 accuracy 或 ROC-AUC 當主要指標**：極度不平衡時 ROC-AUC 會太樂觀，要看 **PR-AUC**（見 [評估指標](../machine-learning/02-evaluation-metrics.md#分類問題)）。
4. **隨機切分**：詐欺手法會隨時間改變，要 **依時間切分**，才能模擬上線後的情況。

<details>
<summary>詳細</summary>

- 先做 SMOTE 再切分時，合成的樣本會帶著測試資料的資訊。
- Undersampling 後的測試集換回真實比例（0.172%）後，Precision 會大幅下降。
- 資料集作者建議用 **AUPRC（PR-AUC）** 評估。
- 這份資料可以用 `Time` 欄位依時間切分。

</details>

---

## 建模思路

```mermaid
flowchart LR
    A["依時間切分"] --> B["前處理<br/>Amount 取 log"] --> C["Baseline<br/>LR + class weight"] --> D["LightGBM<br/>+ class weight"] --> E["依業務成本<br/>選閾值"] --> F["上線監控"]
    AE["Autoencoder<br/>異常分數"] -.->|"當輔助特徵"| D
```

- **處理不平衡**：通常 **class weight + 調整閾值** 就有不錯的表現，而且簡單；SMOTE、undersampling 可以比較看看。
- **異常偵測當輔助**：只用正常交易訓練 autoencoder，重建誤差大的就可疑；異常分數可以單獨用，也可以當分類器的特徵。
- **閾值不要直接用 0.5**：讓「漏抓損失 × FN + 審核成本 × FP」最小，或固定 Precision ≥ X% 時讓 Recall 最大。

<details>
<summary>詳細</summary>

- **前處理**：`Amount` 分佈偏斜，取 log 或 robust scaling；`Time` 是「距離第一筆交易的秒數」，可以轉成「一天中的第幾小時」。
- **GBDT 的不平衡參數**：LightGBM / XGBoost 的 `scale_pos_weight` 或 class weight。
- **Isolation forest** 也可以算異常分數。

**Kaggle 上的常見做法**：

| 思路 | 做法 | 連結 |
|---|---|---|
| 特徵選擇 + undersampling + 分類器 | 先挑特徵，再對多數類別降採樣 | [F-1: 97.4% FraudGuard](https://www.kaggle.com/code/alialmulla97/f-1-97-4-fraudguard-your-fraud-defense?scriptVersionId=205672226) |
| SMOTE + undersampling + 分類器 | 少數類別合成新樣本，搭配多數類別降採樣 | [Credit Card Fraud detection](https://www.kaggle.com/code/mennaelsayed1/credit-card-fraud-detection) |
| EDA + SMOTE + 多模型比較 | 完整的 EDA 與 5 種模型比較 | [Fraud Detection: SMOTE, F1 Score (90%+), 5 Models](https://www.kaggle.com/code/tanmay111999/fraud-detection-smote-f1-score-90-5-models) |
| Autoencoder + z-score 過濾 | 只用正常交易訓練 AE，重建誤差的 z-score 超過閾值就判為詐欺 | [Anomaly Detection with Auto-Encoders](https://www.kaggle.com/code/robinteuwens/anomaly-detection-with-auto-encoders) |
| Encoder 抽特徵 + 分類器 | 用 AE 的 encoder 把資料轉成潛在表徵，再接分類器 | [Autoencoder - Credit Card Fraud Detection](https://www.kaggle.com/code/venkatkrishnan/autoencoder-credit-card-fraud-detection) |
| VAE | 用 Variational AE 處理不平衡資料 | [V-Auto-Encoder vs frauds on imbalance data](https://www.kaggle.com/code/rohandx1996/v-auto-encoder-vs-frauds-on-imbalance-data-wins) |

注意：上面有些 notebook 的高分是在抽樣過的測試集上算的（見常見陷阱 2）。

**其他參考**：

- [所有 Kaggle notebooks](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/code)
- [2023 玉山信用卡盜刷資料分析競賽實作分享](https://medium.com/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%B5%B1%E8%A8%88%E5%AD%B8%E7%BF%92-%E7%9A%84%E6%96%B9%E6%B3%95%E8%88%87%E5%AF%A6%E8%B8%90/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%B3%BB%E5%88%97-3-2023-%E7%8E%89%E5%B1%B1%E4%BF%A1%E7%94%A8%E5%8D%A1%E7%9B%9C%E5%88%B7%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90%E7%AB%B6%E8%B3%BD%E5%AF%A6%E4%BD%9C%E5%88%86%E4%BA%AB-aa7ebbe43eeb)：真實比賽的資料有交易序列和卡片層級的資訊，更接近實務
- [信用卡詐騙分析：不平衡資料分析與處理](https://medium.com/%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E7%9F%A5%E8%AD%98%E6%AD%B7%E7%A8%8B/%E4%BF%A1%E7%94%A8%E5%8D%A1%E8%A9%90%E9%A8%99%E5%88%86%E6%9E%90-%E4%B8%8D%E5%B9%B3%E8%A1%A1%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90%E8%88%87%E8%99%95%E7%90%86kernel%E7%BF%BB%E8%AD%AFpart1-7f1b0a645f9a)

</details>

---

## 真實世界還要考慮

- **特徵**：同一張卡過去 N 分鐘的交易次數和金額（velocity）、商家、裝置、地理位置、卡片層級的歷史聚合；用圖特徵抓詐欺集團。
- **標籤延遲**：chargeback 可能幾週後才確認，近期的資料標籤不完整。
- **即時推論**：刷卡授權通常要在幾十到幾百毫秒內完成，模型和特徵計算都要夠快。
- **規則 + ML 混合**：已知的詐欺模式用規則攔截，ML 負責抓新的模式；可疑交易再進人工審核。
- **概念漂移**：詐欺手法會隨著防禦方式改變，要持續監控並定期重新訓練。

---

## 30 秒總結

> 這是極度不平衡的二元分類問題，詐欺只佔 0.17%，所以我不會看 accuracy，主要看 PR-AUC 和業務成本。我會先依時間切分資料，只在訓練集上處理不平衡（class weight 或 SMOTE），用 LightGBM 當主模型、autoencoder 的異常分數當輔助特徵，最後依「漏抓損失 vs. 誤報成本」選擇閾值。上線後要監控概念漂移，也要處理標籤延遲。
