# 評估模型的指標

## 分類問題

| | 預測 1 | 預測 0 |
|---|---|---|
| **實際 1** | TP | FN（漏抓） |
| **實際 0** | FP（誤報） | TN |

**怎麼選**：

- **Precision** = $\frac{TP}{TP+FP}$ ：抓出來的有多少是真的。**誤報成本高** 時看，例如垃圾信過濾（不想把正常信丟掉）。
- **Recall** = $\frac{TP}{TP+FN}$ ：真的有多少被抓到。**漏抓成本高** 時看，例如詐欺偵測、癌症篩檢。
- **F1**：Precision 和 Recall 的調和平均，兩個都在意時看。
- **資料不平衡時不要看 Accuracy**：99% 都是負樣本時，全部猜負就有 99%。
- **ROC-AUC vs. PR-AUC**：ROC-AUC = 隨機挑一個正樣本和一個負樣本，模型給正樣本較高分的機率。負樣本極多時 FPR 幾乎不動，ROC-AUC 會太樂觀 → **極度不平衡時看 PR-AUC**。
- **閾值怎麼選**：Youden's J（TPR − FPR 最大）假設 FP 和 FN 的成本一樣；成本不同時，依 **業務成本** 選閾值。
- **多分類**：macro average 每類權重相同（小類別也重視）；micro average 先加總再算（單標籤時等於 Accuracy）。

<details>
<summary>詳細</summary>

### 指標

| 指標 | 公式 | 意義 / 使用時機 |
|---|---|---|
| Accuracy | $\dfrac{TP+TN}{TP+TN+FP+FN}$ | 整體預測正確的比例。資料不平衡時會誤導 |
| Precision | $\dfrac{TP}{TP+FP}$ | 預測為 1 的樣本中，真的是 1 的比例 |
| Recall（Sensitivity、TPR） | $\dfrac{TP}{TP+FN}$ | 實際為 1 的樣本中，被抓到的比例 |
| Specificity（TNR） | $\dfrac{TN}{TN+FP}$ | 實際為 0 的樣本中，被正確判為 0 的比例。FPR = 1 − Specificity |
| F1 Score | $\dfrac{2 \cdot P \cdot R}{P + R}$ | Precision 和 Recall 的調和平均。 $F_\beta$ 讓 Recall 的重要性是 Precision 的 $\beta$ 倍 |
| ROC curve | 橫軸 FPR、縱軸 TPR | 不同閾值下的取捨。對角線代表亂猜，越靠近左上角越好 |
| ROC-AUC | ROC 曲線下面積 | 0.5 = 亂猜，和閾值無關 |
| PR curve / PR-AUC | 橫軸 Recall、縱軸 Precision | 極度不平衡時比 ROC-AUC 更能反映真實表現 |
| Log loss | $-\frac1n\sum[y\log p + (1-y)\log(1-p)]$ | 評估預測機率準不準（calibration），不只看排序 |

### 為什麼不平衡時 ROC-AUC 會太樂觀

FPR = FP / (FP + TN)。負樣本非常多時 TN 很大，就算 FP 增加不少，FPR 也幾乎不動。Precision 直接受 FP 影響，所以 PR-AUC 能反映「抓出來的有多少是真的」。

### Youden's J

$`\displaystyle J = TPR - FPR = \text{Sensitivity} + \text{Specificity} - 1`$

讓 $J$ 最大的閾值，就是 ROC 曲線上離對角線（垂直距離）最遠的點。它的用途是找出讓 Sensitivity + Specificity 最大的閾值，不是「讓 ACC 趨近 AUC」。

### 多分類

- **Macro average**：每個類別各算一次再平均。
- **Micro average**：先把所有類別的 TP / FP / FN 加總再算。
- **Weighted average**：依各類別的樣本數加權平均。

</details>

---

## 迴歸問題

**怎麼選**：

- **MAE**：一般情況；對離群值比較穩健；單位和 $y$ 相同。
- **RMSE**：**重罰大誤差**（誤差先平方），大錯一次的代價很高時用。
- **MAPE**：百分比，可以跨尺度比較；但 **實際值接近 0 時會爆掉**，而且高估、低估不對稱。
- **$R^2$** ：模型解釋了多少變異；在測試集上 **可能是負的**（比直接猜平均還差）。

<details>
<summary>詳細</summary>

| 指標 | 公式 | 特性 / 使用時機 |
|---|---|---|
| MAE | $\frac1n\sum\lvert y-\hat y\rvert$ | 一般情況；對離群值較穩健；單位和 $y$ 相同 |
| MSE | $\frac1n\sum(y-\hat y)^2$ | 重罰大誤差；可微分，常拿來當 loss；單位是 $y$ 的平方 |
| RMSE | $\sqrt{MSE}$ | 同 MSE，但單位和 $y$ 相同，比較好解讀 |
| MAPE | $\frac1n\sum\left\lvert\frac{y-\hat y}{y}\right\rvert$ | 用百分比表示，可以跨尺度比較，例如銷售預測、財務數據 |
| $R^2$ | $1 - \frac{SS_{res}}{SS_{tot}}$ | 模型解釋了多少變異 |

**MAPE 的陷阱**：

- 實際值 $y$ 接近 0 時會爆掉，等於 0 時無法計算；
- 不對稱：低估最多只會有 100% 的誤差，高估卻沒有上限。

替代方案：WAPE（ $\sum\lvert e\rvert / \sum\lvert y\rvert$ ）、sMAPE、MASE（見 [時間序列](../data-analysis/02-time-series.md#5-結果評估)）。

</details>
