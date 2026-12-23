# data-science-handbook

Personal data science handbook: curated notes on statistics, machine learning and data science practice.

個人的資料科學筆記，用來在面試前或需要時 **快速 recap**。

## 怎麼用

- **時間很少**：只看每篇開頭的 **「速記」**。
- **複習常見誤解**：全 repo 搜尋 `[!WARNING]`，這些是容易講錯、或舊筆記曾經寫錯的地方。
- **準備面試題**：先看 [資料分析流程](data-analysis/01-analysis-workflow.md#0-面試回答模板) 的回答模板，再看 [統計面試題](statistics/02-interview-questions.md) 和 [詐欺偵測案例](case-studies/credit-card-fraud-detection.md)。

## 目錄

### 資料分析

| 筆記 | 內容 |
|---|---|
| [資料分析流程](data-analysis/01-analysis-workflow.md) | 面試回答模板、情境題思路、EDA、清洗、特徵工程、驗證、可解釋性 vs. 因果 |
| [時間序列分析](data-analysis/02-time-series.md) | 平穩性（ADF / KPSS）、ACF / PACF 定階、ARIMA 家族、ML / DL 預測、評估 |

### 統計

| 筆記 | 內容 |
|---|---|
| [基本統計知識](statistics/01-basic-statistics.md) | OLS 推導與六大假設、t-test、ANOVA、卡方檢定、PCA、Lagrange |
| [常見統計面試題](statistics/02-interview-questions.md) | p-value、型一 / 型二錯誤、A/B test、樣本數、多重比較、L1 / L2、kernel regression |

### 機器學習

| 筆記 | 內容 |
|---|---|
| [傳統演算法](machine-learning/01-classical-algorithms.md) | SVM、KNN、決策樹、Bagging / Boosting、Random Forest、GBDT、XGBoost、LightGBM、CatBoost |
| [評估指標](machine-learning/02-evaluation-metrics.md) | Precision / Recall / F1、ROC vs. PR-AUC、Youden's J、迴歸指標 |

### 深度學習

| 筆記 | 內容 |
|---|---|
| [訓練基礎](deep-learning/01-training-fundamentals.md) | Gradient descent、backprop（附計算範例）、梯度消失 / 爆炸、over / underfitting |
| [激活函數與優化器](deep-learning/02-activation-and-optimizer.md) | Sigmoid / ReLU / GELU / Softmax、SGD → Adam → AdamW |
| [Normalization 與 Dropout](deep-learning/03-normalization-and-dropout.md) | BN vs. LN、train / eval 差異、inverted dropout |
| [經典架構](deep-learning/04-architectures.md) | MLP、RNN / LSTM / GRU、CNN、Attention、Transformer |
| [Shape 與參數量](deep-learning/05-shape-and-parameters.md) | Conv / LSTM / Multi-head attention 的 shape，各種層的參數量 |
| [遷移學習與 Fine-tune](deep-learning/06-transfer-learning.md) | 三種遷移方式、資料量 × 相似度、實務技巧、PyTorch 範例 |
| [預訓練模型](deep-learning/07-pretrained-models.md) | ResNet、EfficientNet、SENet、ViT、物件偵測、NLP 預訓練模型 |

### 案例

| 筆記 | 內容 |
|---|---|
| [信用卡詐欺偵測](case-studies/credit-card-fraud-detection.md) | 極度不平衡資料、抽樣陷阱、PR-AUC、選閾值、真實世界的考量 |

## 撰寫慣例

- 繁體中文，專有名詞保留英文。
- 公式用 LaTeX（`$...$`），圖用 Mermaid，在 GitHub 上都能直接顯示。
- `> [!WARNING]`：常見誤解，或舊筆記寫錯、已經修正的地方。
