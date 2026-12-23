# 時間序列分析

應用例：股價預測、心電訊號異常偵測、銷售量預測。

## 0. 時間序列的組成

```mermaid
flowchart LR
    Y["原始序列"] --> T["趨勢<br/>長期方向"]
    Y --> S["季節性<br/>固定週期重複"]
    Y --> C["循環<br/>不固定週期的波動"]
    Y --> R["殘差<br/>隨機的部分"]
```

- **加法模型** $y_t = T_t + S_t + R_t$ ：季節波動的幅度大致固定。
- **乘法模型** $y_t = T_t \times S_t \times R_t$ ：季節波動隨趨勢變大；取 log 後就變成加法。

<details>
<summary>詳細</summary>

1. **趨勢（Trend）**：長期、緩慢的變化方向。
2. **季節性（Seasonality）**：在 **固定週期** 重複出現的模式（每週、每年）。
3. **循環（Cycle）**：沒有固定週期的長期波動，例如景氣循環。
4. **殘差 / 白噪聲（Residual）**：完全隨機、無法用趨勢或季節解釋的部分。

> 參考：[20 個時間序列基本概念](https://allaboutdataanalysis.medium.com/20%E5%80%8B%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E5%9F%BA%E6%9C%AC%E6%A6%82%E5%BF%B5-%E5%AD%B8%E6%9C%83%E5%B9%AB%E4%BD%A0%E5%81%9A%E5%A5%BD%E9%A0%90%E6%B8%AC%E5%88%86%E6%9E%90-c297c631b374)、[以傳統時間序列完整分析為例](https://www.cnblogs.com/anai/p/13139265.html)

</details>

---

## 1. 探索式資料分析（EDA）

### 1.1 視覺化與特徵

- **折線圖 + 移動平均**：平滑後比較容易看出趨勢。
- **季節圖、依週期分組的盒鬚圖**：看季節性。
- **STL 分解**：把序列拆成趨勢、季節性、殘差。
- **ACF / PACF**：看自相關，也用來定階（見 [§3.4](#34-處理非平穩用-acf--pacf-定階)）。

<details>
<summary>詳細</summary>

- **SMA / EMA**：簡單移動平均、指數移動平均。
- **FFT（快速傅立葉變換）**：把時間域轉到頻率域，找出週期性。
- **Entropy（例如 sample entropy、approximate entropy）**：衡量序列的規律程度。Entropy 越大，不規則的波動越多、越難預測；越小代表越規律、可預測性越高。
- **PCA**：多變量時，可以當作前處理，或用在分群、特徵解釋。

> 參考：[分析時間序列資料的六個圖表：以訊號異常偵測為例](https://allaboutdataanalysis.medium.com/%E5%88%86%E6%9E%90%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E8%B3%87%E6%96%99%E7%9A%84%E5%85%AD%E5%80%8B%E5%9C%96%E8%A1%A8-21ba019e81ac)、[處理季節性問題：傅立葉變換與 STL 分解](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-8-%E8%99%95%E7%90%86%E5%AD%A3%E7%AF%80%E6%80%A7%E5%95%8F%E9%A1%8C-%E5%82%85%E7%AB%8B%E8%91%89%E8%AE%8A%E6%8F%9B%E8%88%87stl%E5%88%86%E8%A7%A3-80ff3c56e142)、[PCA 解說](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-7-%E5%85%B6%E4%BB%96%E8%B3%87%E6%96%99%E9%A0%90%E8%99%95%E7%90%86%E6%8A%80%E5%B7%A7-968c392c2bcd)、[探索性資料分析](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97-4-%E8%B3%87%E6%96%99%E6%B8%85%E6%B4%97%E8%88%87%E6%8E%A2%E7%B4%A2%E6%80%A7%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-68a2f75770ed)

</details>

### 1.2 結構性變動（Structural Break）與異常值

- **結構性變動**：序列的規律在某個時間點之後變了（例如重大事件之後），break point 之後用舊資料訓練的模型會預測不準。
- **處理**：先找出 break point（例如 Bai–Perron 方法），用 **Chow test** 檢定前後是否真的不同，再只用 break 之後的資料，或加入 dummy 變數。
- **單點異常值是另一回事**：用 STL 殘差的 z-score、IQR、isolation forest 找。RSS、Chow test 處理的是結構性變動，不是異常值檢定。

<details>
<summary>詳細</summary>

例如一檔股票過去某段時間急遽拉高，最近又因為負面消息回跌。在 break point 之前，傳統模型可以預測得不錯；break point 之後，不論變動是暫時還是永久的，預測都會變差。

- **找出 break point**：用 BIC、RSS 比較不同切點。
- **Chow test**：一個 F 檢定，比較「整段用一個迴歸」和「切點兩側各用一個迴歸」的殘差，需要事先知道切點位置。

> 參考：[結構性變動與異常值檢驗](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-16-%E7%B5%90%E6%A7%8B%E6%80%A7%E8%AE%8A%E5%8B%95%E8%88%87%E7%95%B0%E5%B8%B8%E5%80%BC%E6%AA%A2%E9%A9%97-15b0c45d3cae)

</details>

### 1.3 Granger 因果檢定

- **是什麼**：用 x 和 y 的歷史值來預測 y，如果誤差比「只用 y 的歷史值」顯著更小，就說 **x Granger-cause y**。
- **不等於真正的因果**：只代表「x 的過去值對預測 y 有幫助」。x、y 都被第三個變數驅動時也會顯著；檢定前序列要先平穩；結果對 lag 數很敏感。

<details>
<summary>詳細</summary>

- 顯著性用 F 檢定或卡方檢定判斷。
- Granger 因果又稱 predictive causality。就算檢定顯著，也不能直接下「x 造成 y」的結論。

> 參考：[Granger causality test](https://www.cnblogs.com/anai/p/13083048.html)

</details>

---

## 2. 資料清洗

- **時間格式**：轉成 datetime、統一時區（建議存 UTC）、依時間排序、處理重複的時間戳記；不規則取樣的資料先 resample 到固定頻率。
- **補值小心未來資訊洩漏**：後向填補（bfill）和「用前後兩點內插」都會用到未來的資訊。補值結果要當預測特徵時，只能用過去的資訊（例如前向填補）。

<details>
<summary>詳細</summary>

- 注意夏令時間。
- 補上缺少的時間點，讓缺失值顯示出來。
- 補值方法：前向 / 後向填補、線性 / spline 內插、季節性內插、KNN、模型預測。

> 參考：[時間序列缺失值處理](https://www.cnblogs.com/anai/p/13068058.html)

</details>

---

## 3. 資料前處理

### 3.1 選擇時間粒度（小時 / 日 / 週 / 月 / 年）

依 **決策的頻率** 和 **雜訊程度** 來選：粒度太細，雜訊多；粒度太粗，資料點少、細節也會被抹平。

### 3.2 檢定平穩性（Stationarity）

**平穩**：平均數固定、變異數固定，共變異數只和時間差（lag）有關。ARIMA 這類傳統模型要求序列平穩；有趨勢、季節性的序列都不平穩。

| 檢定 | $H_0$ | 拒絕 $H_0$ 代表 |
|---|---|---|
| **ADF** | 有單根（**不平穩**） | 平穩 |
| **KPSS** | **平穩** | 不平穩 |

兩個的 $H_0$ 剛好相反，所以一起用：**ADF 拒絕、KPSS 不拒絕**，才比較有把握說序列是平穩的。

<details>
<summary>詳細</summary>

嚴格來說上面是「弱平穩」的定義。ADF 是 Augmented Dickey–Fuller。

> 參考：[平穩 / 非平穩時間序列](https://www.cnblogs.com/anai/p/13032102.html)

</details>

### 3.3 趨勢的種類與處理

- **確定性趨勢（TS）**：序列繞著一條固定的趨勢線波動 → **扣掉趨勢線** 就平穩。
- **隨機趨勢（DS）**：序列有 **單根**，每次衝擊都會永久改變水準（例如 random walk）→ 要 **差分**。
- **用錯方法會出問題**：對 TS 差分 → 過度差分，多出不必要的 MA 結構；對 DS 只扣趨勢線 → 還是不平穩。

<details>
<summary>詳細</summary>

- TS（Trend Stationary）：不同時間點的期望值不同，所以不平穩；對時間做迴歸再取殘差，或用 STL，就變平穩。
- DS（Difference Stationary）：每次衝擊（exogenous shock）的影響不會消失。
- **檢定**：
  - Runs test：檢定資料是否隨機，拒絕 $H_0$ 代表不隨機（可能有趨勢或其他規律）；
  - ADF：檢定有沒有單根，也就是有沒有隨機趨勢。

> 參考：[處理趨勢問題](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-13-%E8%99%95%E7%90%86%E8%B6%A8%E5%8B%A2%E5%95%8F%E9%A1%8C-8eba9bd3df0d)

</details>

### 3.4 處理非平穩，用 ACF / PACF 定階

- **差分階數 $d$ 看單根檢定**（ADF / KPSS），差分到平穩為止，通常 $d \le 2$ 。不是看 ACF / PACF。
- **平穩之後**，PACF 在 lag $p$ 截尾 → AR 階數 $p$ ；ACF 在 lag $q$ 截尾 → MA 階數 $q$ 。

| 模型 | ACF | PACF |
|---|---|---|
| AR( $p$ ) | 逐漸衰減（拖尾） | lag $p$ 之後截尾 |
| MA( $q$ ) | lag $q$ 之後截尾 | 逐漸衰減（拖尾） |
| ARMA( $p, q$ ) | 拖尾 | 拖尾 → 用 AIC / BIC 搜尋（例如 auto_arima） |

<details>
<summary>詳細</summary>

**讓序列平穩的方法**：

- 差分 $d$ 次；季節差分 $D$ 次（lag $s$ ）；
- 取 log 或 Box-Cox，穩定變異數；
- STL 分解。

ACF 衰減得很慢，也是需要差分的訊號。

> 參考：[ACF、PACF、滯後圖](https://www.cnblogs.com/anai/p/13068117.html)、[時間序列資料轉換方法](https://ithelp.ithome.com.tw/articles/10266240)、[資料的時間序列性質檢驗](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97-5-%E8%B3%87%E6%96%99%E7%9A%84%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E6%80%A7%E8%B3%AA%E6%AA%A2%E9%A9%97-ebd367421122)、[時間序列分解](https://www.cnblogs.com/anai/p/13032087.html)

</details>

---

## 4. 建模

### 4.1 傳統統計迴歸

時間序列直接做迴歸有兩個陷阱：

- **殘差有自相關**：違反獨立性假設，標準誤會低估，用 Durbin–Watson 檢查。
- **偽迴歸（spurious regression）**：兩條互不相關的非平穩序列（例如兩個 random walk）做迴歸，常常得到很高的 $R^2$ 和顯著的係數。

<details>
<summary>詳細</summary>

- Simple / Multiple Linear Regression、Polynomial Regression。
- 變數選擇：R-squared、adjusted R-squared、p-value。
- 正規化：Lasso、Ridge、Elastic-net。

> 參考：[迴歸模型介紹](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-9-%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B%E4%BB%8B%E7%B4%B9-a49f81d81eab)、[時間序列預測方法](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-10-%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E9%A0%90%E6%B8%AC%E6%96%B9%E6%B3%95-5aef00a9c997)

</details>

### 4.2 機器學習 / 深度學習預測

- **轉成監督式資料**：用 sliding window 做出 lag、rolling 統計量、日期特徵（星期幾、節假日）。
- **一定要和簡單的 baseline 比**：naive（用最後一個值）、seasonal naive（用上一個週期同一時間的值）。
- **驗證不能打亂順序**：walk-forward / expanding window。
- **多步預測**：recursive（用自己的預測當下一步輸入）、direct（每個 horizon 一個模型）、multi-output（一次輸出全部）。

<details>
<summary>詳細</summary>

1. **把序列轉成監督式資料**：決定 sliding window（lookback）、stride、預測的 horizon；外生變數也可以當特徵。
2. **Baseline** 還可以用平均值（Zero-Rule）。之後再和 SOTA 比較。
3. **驗證**：例如 `TimeSeriesSplit`。
4. **迭代**：依指標結果調整參數、架構、特徵工程、基於 EDA 的資料處理，重複到滿意為止。

> 參考：[時間序列的 AI 介紹](https://bc165870081.medium.com/%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E7%9A%84ai%E4%BB%8B%E7%B4%B9-ff250cfc2ff9)

</details>

### 4.3 常用模型

- **單一序列、有趨勢或季節性** → ARIMA / SARIMA、ETS（Holt-Winters）；有促銷、天氣等外部因素 → SARIMAX。
- **很多條序列** → GBDT + lag 特徵，所有序列一起訓練（global model），常是競賽冠軍方案。
- **資料量大、共變數多** → 深度學習（N-BEATS、DeepAR、TFT、PatchTST）；想 zero-shot → foundation model（TimesFM、Chronos）。
- **多個變數互相影響** → VAR；**金融的波動度** → GARCH。
- **ARMA = AR 項（過去的值）+ MA 項（過去的誤差）**，兩者是相加，不是相減。

<details>
<summary>詳細</summary>

| 模型 | 核心想法 | 適用 |
|---|---|---|
| **AR( $p$ )** | 用自己過去 $p$ 期的值預測： $y_t = c + \sum_{i=1}^p \phi_i y_{t-i} + \varepsilon_t$ | 平穩序列 |
| **MA( $q$ )** | 用過去 $q$ 期的 **預測誤差（衝擊）** 預測： $y_t = \mu + \varepsilon_t + \sum_{j=1}^q \theta_j \varepsilon_{t-j}$ | 平穩序列 |
| **ARMA( $p, q$ )** | AR 項 + MA 項 | 平穩序列 |
| **ARIMA( $p, d, q$ )** | 先差分 $d$ 次，再套 ARMA | 有趨勢或單根 |
| **SARIMA** $(p,d,q)(P,D,Q)_s$ | ARIMA + 季節性的 AR / MA / 差分（週期 $s$ ） | 有季節性 |
| **SARIMAX** | SARIMA + 外生變數 | 有促銷、天氣等外部因素 |
| **ETS / Holt-Winters** | 指數平滑：Holt 的線性模型有 level + trend；Holt-Winters 再加上季節（分加法 / 乘法） | 簡單、穩健的 baseline |
| **VAR** | 每個變數都用 **所有變數** 的 lag 來預測 | 多變量、平穩 |
| **SVAR** | VAR 加上同期的結構限制 | 政策分析、衝擊反應（impulse response） |
| **VECM** | VAR 加上誤差修正項（長期均衡關係） | **共整合**（cointegrated）的 I(1) 序列，用 Johansen 檢定 |
| **ARCH / GARCH** | 對 **條件變異數**（波動度）建模，處理波動聚集現象 | 金融；常見組合是 ARIMA 管平均、GARCH 管變異 |
| **Prophet** | 加法模型：趨勢（分段線性 / logistic）+ 季節性（Fourier）+ 節假日 | 商業日資料、缺失多；容易上手，但不一定贏過調好的 baseline |
| **SVR / XGBoost / LightGBM** | 加上 lag、rolling、日期特徵，轉成表格資料 | 多條序列一起訓練（global model），例如 M5 競賽 |
| **MLP / LSTM / TCN / Transformer** | DL 模型：N-BEATS、DeepAR、TFT、PatchTST 等 | 資料量大、序列多、有很多共變數 |
| **Foundation models** | TimesFM、Chronos、Moirai 等，用大量序列預訓練 | Zero-shot 預測 |

**參考**：

- [AR Model](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97-11-%E8%87%AA%E6%88%91%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B-ar-model-autoregressive-model-a9c85e2a4b50)
- [ARMA model](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-12-%E8%87%AA%E8%BF%B4%E6%AD%B8%E7%A7%BB%E5%8B%95%E5%B9%B3%E5%9D%87%E6%A8%A1%E5%9E%8B-arma%E6%A8%A1%E5%9E%8B-c7bbfa045e05)
- [ARIMA 簡介與定階](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-14-arima%E6%A8%A1%E5%9E%8B%E7%B0%A1%E4%BB%8B%E8%88%87%E5%AE%9A%E9%9A%8E-d1fa7037c53d)
- [理論加實踐，把時間序列預測 ARIMA 模型講明白](https://blog.csdn.net/fengdu78/article/details/121347188)
- [最完整的時間序列分析和預測：實例及代碼](https://blog.csdn.net/fengdu78/article/details/122677938)
- [ARIMA Python 應用：銅價格預測](https://adaptable-haze-butterfly-551.medium.com/arima%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E6%A8%A1%E5%9E%8Bpython%E6%87%89%E7%94%A8-%E9%8A%85%E5%83%B9%E6%A0%BC%E9%A0%90%E6%B8%AC-%E4%B8%80-4f91693e3ec6)
- [用 Python 做 ARIMA 時間序列預測](https://www.cnblogs.com/anai/p/13139256.html)
- [白話解釋 ARIMA 組成模型及步驟](https://ithelp.ithome.com.tw/articles/10267730)
- [Auto ARIMA](https://blog.csdn.net/weixin_45839604/article/details/112041261)
- [向量自迴歸模型 (VAR)](https://ithelp.ithome.com.tw/articles/10268614)、[實作 VAR 多變量時間序列預測](https://ithelp.ithome.com.tw/articles/10269599)
- [向量自我迴歸模型與縮減 VAR](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-17-%E5%90%91%E9%87%8F%E8%87%AA%E6%88%91%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B%E8%88%87%E7%B8%AE%E6%B8%9Bvar-ba75ae5a4c4c)、[結構式向量自我迴歸模型](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-18-%E7%B5%90%E6%A7%8B%E5%BC%8F%E5%90%91%E9%87%8F%E8%87%AA%E6%88%91%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B-4c14158e58d6)
- [介紹 ARCH / GARCH 模型](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-19-%E4%BB%8B%E7%B4%B9arch-garch%E6%A8%A1%E5%9E%8B-f0a726cfaeaf)、[ARIMA-GARCH 模型（上）](https://www.tejwin.com/insight/arima-garch-%e6%a8%a1%e5%9e%8b%e4%b8%8a/)、[ARIMA-GARCH 模型（下）](https://www.tejwin.com/insight/%E3%80%90%E8%B3%87%E6%96%99%E7%A7%91%E5%AD%B8%E3%80%91arima-garch-%E6%A8%A1%E5%9E%8B%E4%B8%8B/)
- [Holt's Model 介紹](https://ithelp.ithome.com.tw/articles/10268105)

</details>

### 4.4 Q：Transformer 在時間序列預測上可以完全取代 LSTM 嗎？

- **不行，沒有一種模型能通吃**，要看資料量、預測長度、共變數多寡，而且 **一定要和簡單的 baseline 比較**。
- **DLinear**（2023）發現：長期預測上，一個簡單的線性模型就能贏過當時許多 Transformer 模型。
- **PatchTST** 把序列切成 patch、每個變數獨立處理，讓 Transformer 重新有競爭力。

<details>
<summary>詳細</summary>

- **LSTM / GRU**：用遞迴的方式捕捉時序關係。資料量中等、時序結構明顯（例如季節性循環）時，仍然很有競爭力。
- **Transformer**：只靠 positional encoding 提供順序資訊，attention 本身不在乎順序。在資料量大、或能用預訓練模型的情況下表現較好。
- DLinear 的論文是「Are Transformers Effective for Time Series Forecasting?」。
- PatchTST 的「每個變數獨立處理」稱為 channel independence。
- **時間序列 foundation model**（TimesFM、Chronos 等）讓 zero-shot 預測變得可行。

</details>

---

## 5. 結果評估

- **MASE**：用「naive 預測的誤差」來縮放，**小於 1 代表比 naive 好**，也可以跨序列比較。
- **MAPE 在實際值接近 0 時會爆掉** → 改用 WAPE（ $\sum\lvert e\rvert / \sum\lvert y\rvert$ ，零售業常用）。
- **回測**：用 rolling-origin，在多個時間點評估，而不是只看一個切點。
- **殘差應該像白噪聲**：用 Ljung–Box test 檢查還有沒有自相關。
- **給預測區間**：不只給點預測，也要提供不確定性範圍。

<details>
<summary>詳細</summary>

| 指標 | 特性 |
|---|---|
| MAE / RMSE | 和原資料同單位；RMSE 重罰大誤差 |
| MAPE | 百分比，好解釋；實際值接近 0 時會爆掉 |
| sMAPE / WAPE | 修正 MAPE 的問題 |
| MASE | 用「訓練集上 naive 預測的誤差」來縮放 |

殘差診斷：Ljung–Box 的 $H_0$ 是沒有自相關；殘差的平均數應該接近 0，變異數應該固定。

> 參考：[評估模型表現](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-15-%E8%A9%95%E4%BC%B0%E6%A8%A1%E5%9E%8B%E8%A1%A8%E7%8F%BE-126102e87b9b)；其他指標見 [評估指標](../machine-learning/02-evaluation-metrics.md#迴歸問題)

</details>

---

## 6. 工具與參考資料

| 用途 | 套件 |
|---|---|
| 統計模型與檢定（ARIMA、ADF、KPSS、STL、VAR） | `statsmodels` |
| 自動 ARIMA | `pmdarima`、Nixtla `statsforecast` |
| 統一的 forecasting API | `sktime`、`darts` |
| 深度學習預測 | Nixtla `neuralforecast`、`pytorch-forecasting` |
| 特徵萃取 | `tsfresh` |
| 因果影響評估 | `CausalImpact` |
| 快速建模 | `Prophet`、`PyCaret` |

舊教學常用的 `PyFlux` 已經多年沒有維護，不建議再用。

<details>
<summary>參考資料</summary>

- [用 Python 做 ARIMA 時間序列預測系列](https://www.cnblogs.com/anai/p/13031364.html)
- [R 語言自學日記系列](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97)
- [時間序列分析與預測方法大全](https://ithelp.ithome.com.tw/users/20107784/ironman/4021)
- [時間序列預測基礎教程系列](https://blog.csdn.net/yangwohenmai1/category_8533038.html)
- [風度78：時間序列文章搜尋](https://so.csdn.net/so/search?q=%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97&t=blog&u=fengdu78)
- [時間序列資料分析與預測之 Python 工具彙總](https://allaboutdataanalysis.medium.com/%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90%E8%88%87%E9%A0%90%E6%B8%AC%E4%B9%8Bpython%E5%B7%A5%E5%85%B7%E5%BD%99%E7%B8%BD-bfab7bb43ec5)

</details>
