# 資料科學面試速記

> **聽到題目 → 想起觀念 → 講出直覺和公式 → 點出常見誤解 → 連回實務**

資料科學、機器學習、深度學習和統計的面試筆記。面試官常問「這是什麼、為什麼、什麼時候用、有什麼陷阱」，所以每個主題都整理成：先有幾行能直接講出口的重點，再往下才是公式、推導和比較表。

內容從自己舊的 HackMD 筆記搬過來，搬的時候一起修正了錯誤、補完空白的段落。修正過的地方都標成 `[!WARNING]`，這些就是最容易講錯的觀念。

## 怎麼使用

| 階段 | 做法 |
|---|---|
| **學習** | 依[學習順序](#學習順序)讀。每篇先看開頭的「速記」，再讀正文；有推導和計算範例的（OLS、PCA、卡方、樣本數、backprop、參數量），**自己在紙上算一次** |
| **練口說** | 拿[面試題速查](#面試題速查)的題目，出聲在 1–2 分鐘內講完：定義 → 直覺 → 公式 → 陷阱 → 實務例子，講完再點連結對答案 |
| **複習** | 只看[章節總表](#章節總表)的「一句話重點」，講得出來就跳過，講不出來再點進去 |
| **面試前 10 分鐘** | 看每篇的「速記」，再全 repo 搜尋 `[!WARNING]` 掃過一次常見誤解 |

## 每篇筆記的結構

| 部分 | 內容 |
|---|---|
| 速記 | 3–6 行重點，面試前只看這裡 |
| 正文 | 觀念、公式、圖和比較表 |
| `[!WARNING]` | 常見誤解，以及舊筆記寫錯、已經修正的地方 |
| `[!NOTE]` / `[!TIP]` | 補充說明、能加分的回答 |
| 計算範例 | 用小數字手算一次（卡方、樣本數、gradient descent、backprop、參數量） |
| 參考 | 原始文章連結 |

公式用 LaTeX，圖用 Mermaid，在 GitHub 上都能直接顯示。

## 圖例

- 優先級：【必考】一定要會 · 【常考】很常出現 · 【加分】點到為止
- 狀態（自己手動更新）：⬜ 未讀 · 🟨 讀過但不熟 · ✅ 熟練

## 章節總表

### [資料分析](data-analysis/)

| # | 筆記 | 優先級 | 一句話重點 | 狀態 |
|---:|---|---|---|:---:|
| 1 | [資料分析流程](data-analysis/01-analysis-workflow.md) | 【必考】 | 釐清目標和指標 → EDA → 清洗 → **先切分，再 fit 任何前處理** → baseline → 迭代；可解釋性 ≠ 因果 | ⬜ |
| 2 | [時間序列分析](data-analysis/02-time-series.md) | 【常考】 | 單根檢定定 d、PACF 定 p、ACF 定 q；依時間切分回測；一定要和 naive baseline 比 | ⬜ |

### [統計](statistics/)

| # | 筆記 | 優先級 | 一句話重點 | 狀態 |
|---:|---|---|---|:---:|
| 3 | [基本統計知識](statistics/01-basic-statistics.md) | 【必考】 | β̂ = (XᵀX)⁻¹Xᵀy 和六大假設；2 組平均用 Welch t、3 組以上用 ANOVA、類別頻率用卡方；PCA = 共變異數矩陣的特徵分解 | ⬜ |
| 4 | [常見統計面試題](statistics/02-interview-questions.md) | 【必考】 | p-value 不是 H₀ 為真的機率；提早看結果會膨脹型一錯誤；樣本數 ∝ 1/MDE²；多重比較要校正；L1 稀疏、L2 縮小 | ⬜ |

### [機器學習](machine-learning/)

| # | 筆記 | 優先級 | 一句話重點 | 狀態 |
|---:|---|---|---|:---:|
| 5 | [傳統演算法](machine-learning/01-classical-algorithms.md) | 【必考】 | Bagging 降 variance、Boosting 降 bias；Gradient Boosting 擬合負梯度；XGBoost 二階 + 正規化，LightGBM 直方圖 + leaf-wise + GOSS，CatBoost 處理類別特徵 | ⬜ |
| 6 | [評估指標](machine-learning/02-evaluation-metrics.md) | 【必考】 | 不平衡時看 PR-AUC 不看 accuracy；Precision 怕誤報、Recall 怕漏抓；Youden's J = TPR − FPR；MAPE 遇到 0 會爆掉 | ⬜ |

### [深度學習](deep-learning/)

| # | 筆記 | 優先級 | 一句話重點 | 狀態 |
|---:|---|---|---|:---:|
| 7 | [訓練基礎](deep-learning/01-training-fundamentals.md) | 【必考】 | W ← W − η∇L；backprop 就是 chain rule；梯度是「權重 × 激活函數導數」的連乘，用 ReLU、初始化、BN、殘差、clipping 處理消失和爆炸 | ⬜ |
| 8 | [激活函數與優化器](deep-learning/02-activation-and-optimizer.md) | 【常考】 | 隱藏層用 ReLU / GELU，輸出層看任務；softmax + cross-entropy 的梯度是 p − y；SGD → Momentum / RMSProp → Adam → AdamW | ⬜ |
| 9 | [Normalization 與 Dropout](deep-learning/03-normalization-and-dropout.md) | 【常考】 | BN 跨 batch、LN 跨特徵；BN 推論時用 running stats，記得 `eval()`；inverted dropout 訓練時把輸出放大 1/(1−p) | ⬜ |
| 10 | [經典架構](deep-learning/04-architectures.md) | 【必考】 | CNN = 局部連接 + 權重共享；RNN 共用權重、不能平行；Attention = softmax(QKᵀ/√d_k)V；BERT 做理解、GPT 做生成 | ⬜ |
| 11 | [Shape 與參數量](deep-learning/05-shape-and-parameters.md) | 【加分】 | Conv 輸出 ⌊(H + 2p − k)/s⌋ + 1；Conv 參數 (k²·C_in + 1)·C_out；LSTM 4[U(F+U) + U]；Transformer 每層約 12d² | ⬜ |
| 12 | [遷移學習與 Fine-tune](deep-learning/06-transfer-learning.md) | 【常考】 | 「資料量 × 相似度」決定凍結幾層；小 learning rate、分層 learning rate；凍結層裡的 BN 保持 eval | ⬜ |
| 13 | [預訓練模型](deep-learning/07-pretrained-models.md) | 【加分】 | ResNet 學殘差，解決的是 degradation 不是 overfitting；EfficientNet 用 compound scaling；偵測分 two-stage / one-stage；ViT 需要大量預訓練 | ⬜ |

### [案例](case-studies/)

| # | 筆記 | 優先級 | 一句話重點 | 狀態 |
|---:|---|---|---|:---:|
| 14 | [信用卡詐欺偵測](case-studies/credit-card-fraud-detection.md) | 【常考】 | 正樣本只有 0.172%；先切分再抽樣，測試集維持原始分佈；看 PR-AUC，依業務成本選閾值 | ⬜ |

## 面試題速查

先自己出聲回答，再點連結對答案。

| # | 題目 | 優先級 | 答案在 |
|---:|---|---|---|
| Q1 | 拿到一份資料，你會怎麼分析？ | 【必考】 | [資料分析流程 §0](data-analysis/01-analysis-workflow.md#0-面試回答模板) |
| Q2 | Feature importance / SHAP 能當作因果的證據嗎？ | 【常考】 | [資料分析流程 §1](data-analysis/01-analysis-workflow.md#需要可解釋性vs需要因果) |
| Q3 | 什麼是 p-value、型一 / 型二錯誤、檢定力？ | 【必考】 | [統計面試題 §一.1](statistics/02-interview-questions.md#1-簡單什麼是-p-value什麼是型一--型二錯誤什麼是檢定力) |
| Q4 | A/B test 第一週就顯著了，可以提早上線嗎？ | 【必考】 | [統計面試題 §一.3](statistics/02-interview-questions.md#3-困難預計跑三週的實驗第一週實驗組就已經顯著優於對照組pm-想直接-launch要怎麼說明風險背後的統計概念是什麼) |
| Q5 | 實驗的樣本數怎麼決定？MDE、α、power 的關係？ | 【常考】 | [統計面試題 §二.2](statistics/02-interview-questions.md#2-中等樣本數計算器的-mdeαpower-和樣本數有什麼關係) |
| Q6 | 五組比較，為什麼要做事後檢定？ | 【常考】 | [統計面試題 §三.3](statistics/02-interview-questions.md#3-困難五個選項各-1000-個樣本怎麼分析哪個最好為什麼要做事後檢定) |
| Q7 | 線性迴歸有哪些假設？違反了會怎樣？ | 【必考】 | [基本統計 §一.2](statistics/01-basic-statistics.md#2-六大假設) |
| Q8 | t-test、ANOVA、卡方檢定各在什麼時候用？ | 【必考】 | [基本統計 §二](statistics/01-basic-statistics.md#二假設檢定) |
| Q9 | L1 和 L2 正規化差在哪？ | 【必考】 | [統計面試題 §四.2](statistics/02-interview-questions.md#2-中等什麼是正規化在目標函數加入-l1--l2-norm-對參數估計有什麼影響) |
| Q10 | Bagging 和 Boosting 差在哪？ | 【必考】 | [傳統演算法 §二](machine-learning/01-classical-algorithms.md#類別二一邊訓練子模型一邊組合) |
| Q11 | Gradient Boosting 為什麼叫「gradient」？ | 【常考】 | [傳統演算法 §二.4](machine-learning/01-classical-algorithms.md#4-gradient-boosting) |
| Q12 | XGBoost、LightGBM、CatBoost 差在哪？ | 【常考】 | [傳統演算法 §三](machine-learning/01-classical-algorithms.md#xgboost-vs-lightgbm-vs-catboost) |
| Q13 | 資料不平衡時要看什麼指標？為什麼 ROC-AUC 會太樂觀？ | 【必考】 | [評估指標](machine-learning/02-evaluation-metrics.md#指標) |
| Q14 | 不平衡資料怎麼處理？有哪些陷阱？ | 【必考】 | [詐欺偵測案例](case-studies/credit-card-fraud-detection.md#常見陷阱) |
| Q15 | 梯度消失 / 爆炸的原因和解法？ | 【必考】 | [訓練基礎 §4](deep-learning/01-training-fundamentals.md#4-梯度消失vanishing與梯度爆炸exploding) |
| Q16 | 怎麼判斷 overfitting 和 underfitting？怎麼處理？ | 【必考】 | [訓練基礎 §5](deep-learning/01-training-fundamentals.md#5-overfitting-與-underfitting) |
| Q17 | Adam 和 AdamW 差在哪？Adam 一定最好嗎？ | 【常考】 | [激活函數與優化器 §二.6](deep-learning/02-activation-and-optimizer.md#6-adamw) |
| Q18 | BN 和 LN 差在哪？為什麼 normalization 有用？ | 【常考】 | [Normalization §一.6](deep-learning/03-normalization-and-dropout.md#6-為什麼-normalization-有用) |
| Q19 | Attention 為什麼要除以 √d_k？ | 【必考】 | [經典架構 §四.2](deep-learning/04-architectures.md#2-scaled-dot-product-attention) |
| Q20 | BERT 和 GPT 差在哪？ | 【必考】 | [經典架構 §五.2](deep-learning/04-architectures.md#2-三大家族) |
| Q21 | 一層 Transformer encoder 有多少參數？ | 【加分】 | [Shape 與參數量](deep-learning/05-shape-and-parameters.md#transformer-參數量) |
| Q22 | Fine-tune 時要凍結幾層？ | 【常考】 | [遷移學習 §三](deep-learning/06-transfer-learning.md#三不同情況下怎麼做資料量--相似度) |
| Q23 | ResNet 為什麼能訓練得那麼深？ | 【常考】 | [預訓練模型](deep-learning/07-pretrained-models.md#resnet2015) |
| Q24 | ARIMA 的 p、d、q 怎麼決定？ | 【常考】 | [時間序列 §3.4](data-analysis/02-time-series.md#34-處理非平穩用-acf--pacf-定階) |
| Q25 | Granger causality 是真正的因果嗎？ | 【加分】 | [時間序列 §1.3](data-analysis/02-time-series.md#13-granger-因果檢定) |

## 學習順序

### 只有一晚（約 3 小時）

先保住 **【必考】** 的觀念和「資料分析流程」的回答框架。

| 時間 | 讀什麼 |
|---|---|
| 30 分 | 14 篇的「速記」全部看過；全 repo 搜尋 `[!WARNING]` 掃一次 |
| 40 分 | [資料分析流程](data-analysis/01-analysis-workflow.md) §0 回答模板，出聲講一次；[評估指標](machine-learning/02-evaluation-metrics.md) |
| 40 分 | [統計面試題](statistics/02-interview-questions.md) §一、§二（p-value、A/B test、樣本數） |
| 40 分 | [傳統演算法](machine-learning/01-classical-algorithms.md)：Bagging / Boosting、Random Forest、GBDT、XGBoost vs. LightGBM vs. CatBoost 比較表 |
| 30 分 | [訓練基礎](deep-learning/01-training-fundamentals.md) §4 梯度消失；[經典架構](deep-learning/04-architectures.md) §四 Attention、§五 Transformer |

### 三天

| 天 | 讀什麼 |
|---|---|
| 第 1 天 | 資料分析流程、評估指標、詐欺偵測案例；統計兩篇（計算範例自己算一次） |
| 第 2 天 | 傳統演算法、時間序列 |
| 第 3 天 | 深度學習 7 篇（Shape 與參數量、預訓練模型挑重點看）；最後把[面試題速查](#面試題速查)出聲答一次 |

### 一週

| 天 | 讀什麼 |
|---|---|
| 第 1 天 | 資料分析流程、詐欺偵測案例 |
| 第 2 天 | 基本統計知識、常見統計面試題 |
| 第 3 天 | 傳統演算法、評估指標 |
| 第 4 天 | 時間序列分析 |
| 第 5 天 | 訓練基礎、激活函數與優化器、Normalization 與 Dropout |
| 第 6 天 | 經典架構、Shape 與參數量、遷移學習、預訓練模型 |
| 第 7 天 | [面試題速查](#面試題速查)全部出聲答一次（計時、錄音）；重讀狀態是 🟨 的筆記 |

## 和其他 repo 的對照

| 要準備的 | 去哪裡 |
|---|---|
| 統計、ML、DL、資料分析的觀念題 | 這個 repo |
| 入門白板題（印圖形、遞迴、字串、陣列），附練習檔和測試 | [whiteboard-coding](https://github.com/aj006600/whiteboard-coding) |
| LeetCode 演算法題（依 pattern 分 17 類） | [blind75](https://github.com/aj006600/blind75) |

## 目錄結構

```text
.
├── README.md                              # 導覽、章節總表、面試題速查、學習順序
├── data-analysis/
│   ├── 01-analysis-workflow.md            # 資料分析流程
│   └── 02-time-series.md                  # 時間序列分析
├── statistics/
│   ├── 01-basic-statistics.md             # 迴歸、t-test、ANOVA、卡方、PCA、Lagrange
│   └── 02-interview-questions.md          # 常見統計面試題
├── machine-learning/
│   ├── 01-classical-algorithms.md         # 傳統演算法、Ensemble、Boosting
│   └── 02-evaluation-metrics.md           # 評估指標
├── deep-learning/
│   ├── 01-training-fundamentals.md        # GD、backprop、梯度消失、over/underfitting
│   ├── 02-activation-and-optimizer.md     # 激活函數、優化器
│   ├── 03-normalization-and-dropout.md    # BN、LN、Dropout
│   ├── 04-architectures.md                # MLP、RNN、CNN、Attention、Transformer
│   ├── 05-shape-and-parameters.md         # Shape 與參數量計算
│   ├── 06-transfer-learning.md            # 遷移學習與 Fine-tune
│   └── 07-pretrained-models.md            # 預訓練模型、偵測與分割、NLP 模型
└── case-studies/
    └── credit-card-fraud-detection.md     # 信用卡詐欺偵測（極度不平衡資料）
```
