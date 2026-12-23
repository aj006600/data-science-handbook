# 時間序列分析

應用例：股價預測、心電訊號異常偵測、銷售量預測。

## 速記

- **組成**：趨勢 + 季節性（+ 循環）+ 殘差，分成加法和乘法兩種模型。
- ARIMA 系列要求 **平穩（stationary）**。用 **ADF**（ $H_0$ ：有單根、不平穩）和 **KPSS**（ $H_0$ ：平穩）兩個檢定互相確認。
- **差分階數 $d$ 看單根檢定**；平穩之後，**PACF 截尾決定 AR 的 $p$ ，ACF 截尾決定 MA 的 $q$** 。
- **Granger 因果 ≠ 真正的因果**，意思只是「x 的過去值有助於預測 y」。
- **驗證**：依時間切分、walk-forward 回測，**不能隨機打亂**；一定要和 naive / seasonal naive 這類 baseline 比較。

---

## 0. 時間序列的組成

1. **趨勢（Trend）**：長期、緩慢的變化方向。
2. **季節性（Seasonality）**：在 **固定週期** 重複出現的模式（每週、每年）。
3. **循環（Cycle）**：沒有固定週期的長期波動，例如景氣循環。
4. **殘差 / 白噪聲（Residual）**：完全隨機、無法用趨勢或季節解釋的部分。

| 模型 | 公式 | 適用 |
|---|---|---|
| 加法 | $y_t = T_t + S_t + R_t$ | 季節波動的幅度大致固定 |
| 乘法 | $y_t = T_t \times S_t \times R_t$ | 季節波動隨趨勢變大，取 log 後就變成加法 |

> 參考：[20 個時間序列基本概念](https://allaboutdataanalysis.medium.com/20%E5%80%8B%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E5%9F%BA%E6%9C%AC%E6%A6%82%E5%BF%B5-%E5%AD%B8%E6%9C%83%E5%B9%AB%E4%BD%A0%E5%81%9A%E5%A5%BD%E9%A0%90%E6%B8%AC%E5%88%86%E6%9E%90-c297c631b374)、[以傳統時間序列完整分析為例](https://www.cnblogs.com/anai/p/13139265.html)

---

## 1. 探索式資料分析（EDA）

### 1.1 視覺化與特徵

- **折線圖 + SMA / EMA**：平滑後比較容易看出趨勢。
- **季節圖、依週期分組的盒鬚圖**：看季節性。
- **STL 分解**：把序列拆成趨勢、季節性、殘差三部分。
- **ACF / PACF**：看自相關，見 [§3.4](#34-處理非平穩用-acf--pacf-定階)。
- **FFT（快速傅立葉變換）**：把時間域轉到頻率域，找出週期性。
- **Entropy（例如 sample entropy、approximate entropy）**：衡量序列的規律程度。Entropy 越大，不規則的波動越多、越難預測；越小代表越規律、可預測性越高。
- **PCA**：多變量時，可以當作前處理，或用在分群、特徵解釋。

> 參考：[分析時間序列資料的六個圖表：以訊號異常偵測為例](https://allaboutdataanalysis.medium.com/%E5%88%86%E6%9E%90%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E8%B3%87%E6%96%99%E7%9A%84%E5%85%AD%E5%80%8B%E5%9C%96%E8%A1%A8-21ba019e81ac)、[處理季節性問題：傅立葉變換與 STL 分解](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-8-%E8%99%95%E7%90%86%E5%AD%A3%E7%AF%80%E6%80%A7%E5%95%8F%E9%A1%8C-%E5%82%85%E7%AB%8B%E8%91%89%E8%AE%8A%E6%8F%9B%E8%88%87stl%E5%88%86%E8%A7%A3-80ff3c56e142)、[PCA 解說](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-7-%E5%85%B6%E4%BB%96%E8%B3%87%E6%96%99%E9%A0%90%E8%99%95%E7%90%86%E6%8A%80%E5%B7%A7-968c392c2bcd)、[探索性資料分析](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97-4-%E8%B3%87%E6%96%99%E6%B8%85%E6%B4%97%E8%88%87%E6%8E%A2%E7%B4%A2%E6%80%A7%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-68a2f75770ed)

### 1.2 結構性變動（Structural Break）與異常值

很多序列會經歷結構變動。例如一檔股票過去某段時間急遽拉高，最近又因為負面消息回跌。在 **break point** 之前，傳統模型可以預測得不錯；break point 之後，不論變動是暫時還是永久的，預測都會變差。這時要先找出 break point，再調整模型（例如只用 break 之後的資料，或加入 dummy 變數）。

- **找出 break point**：用 BIC、RSS 比較不同切點（例如 Bai–Perron 方法）。
- **檢定 break point 前後是否真的有結構變動**：**Chow test**。它是一個 F 檢定，比較「整段用一個迴歸」和「切點兩側各用一個迴歸」的殘差，需要事先知道切點位置。
- **單點異常值**（point anomaly）是另一回事：可以用 STL 殘差的 z-score、IQR、isolation forest 找。

> [!NOTE]
> 舊筆記把這節叫「異常值檢定：RSS、Chow-Test」。RSS 和 Chow test 處理的是 **結構性變動**，和單點的 **異常值** 是兩個不同的問題。

> 參考：[結構性變動與異常值檢驗](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-16-%E7%B5%90%E6%A7%8B%E6%80%A7%E8%AE%8A%E5%8B%95%E8%88%87%E7%95%B0%E5%B8%B8%E5%80%BC%E6%AA%A2%E9%A9%97-15b0c45d3cae)

### 1.3 Granger 因果檢定

用 x 和 y 的歷史值來預測 y 的當期值。如果預測誤差比「只用 y 的歷史值」顯著更小（通過 F 檢定或卡方檢定），就說 **x Granger-cause y**。

> [!WARNING]
> **Granger 因果不等於真正的因果**，它只代表「x 的過去值對預測 y 有幫助」（predictive causality）。
> - 如果 x、y 都受到第三個變數 z 驅動，也會檢定出 Granger 因果；
> - 檢定前序列要先平穩；
> - 結果對 lag 數的選擇很敏感。
>
> 舊筆記寫「代表 x 對 y 具有因果關係」，面試時要講清楚這個限制。

> 參考：[Granger causality test](https://www.cnblogs.com/anai/p/13083048.html)

---

## 2. 資料清洗

### 2.1 處理時間格式

- 轉成 datetime 型態，統一時區（建議存成 UTC），注意夏令時間。
- 依時間排序；處理重複的時間戳記。
- **固定頻率**：不規則取樣的資料，先 resample / 聚合到固定頻率；補上缺少的時間點，讓缺失值顯示出來。

### 2.2 補值

- 前向 / 後向填補、線性 / spline 內插、季節性內插、KNN、模型預測。

> [!WARNING]
> **小心未來資訊洩漏**：後向填補（bfill）和「用前後兩點內插」都會用到未來的資訊。如果補值結果要當成 **預測用的特徵**，只能用過去的資訊（例如前向填補）。

> 參考：[時間序列缺失值處理](https://www.cnblogs.com/anai/p/13068058.html)

---

## 3. 資料前處理

### 3.1 選擇時間粒度（小時 / 日 / 週 / 月 / 年）

依 **決策的頻率** 和 **雜訊程度** 來選：粒度太細，雜訊多；粒度太粗，資料點少、細節也會被抹平。

### 3.2 檢定平穩性（Stationarity）

**弱平穩**：平均數固定、變異數固定，而且共變異數只和時間差（lag）有關。ARMA 這類傳統模型要求序列平穩。有趨勢、季節性的序列都是非平穩序列，要先處理再檢定。

| 檢定 | $H_0$ | 拒絕 $H_0$ 代表 |
|---|---|---|
| **ADF**（Augmented Dickey–Fuller） | 有單根（**不平穩**） | 平穩 |
| **KPSS** | **平穩** | 不平穩 |

兩個一起用：**ADF 拒絕、KPSS 不拒絕**，才比較有把握說序列是平穩的。

> 參考：[平穩 / 非平穩時間序列](https://www.cnblogs.com/anai/p/13032102.html)

### 3.3 趨勢的種類與處理

- **確定性趨勢（Trend Stationary，TS）**：序列繞著一條確定的趨勢線波動。不同時間點的期望值不同，所以不平穩；**把趨勢線扣掉**（對時間做迴歸再取殘差，或用 STL）就變平穩。
- **隨機趨勢（Difference Stationary，DS）**：序列有 **單根**（unit root），每次衝擊（exogenous shock）都會 **永久** 改變序列的水準，例如 random walk。要用 **差分** 處理。

**檢定**：
- Runs test：檢定資料是否隨機，拒絕 $H_0$ 代表不隨機（可能有趨勢或其他規律）。
- ADF：檢定有沒有單根，也就是有沒有隨機趨勢。

> [!WARNING]
> **用錯方法會出問題**：
> - 對 TS 序列做差分 → 過度差分（over-differencing），會引入多餘的 MA 結構；
> - 對 DS 序列只扣掉趨勢線 → 還是不平穩。
>
> 舊筆記這裡的「ADF 單根檢定：若……」沒有寫完，上面已補上。

> 參考：[處理趨勢問題](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-13-%E8%99%95%E7%90%86%E8%B6%A8%E5%8B%A2%E5%95%8F%E9%A1%8C-8eba9bd3df0d)

### 3.4 處理非平穩，用 ACF / PACF 定階

**讓序列平穩的方法**：
- 差分 $d$ 次；季節差分 $D$ 次（lag $s$ ）；
- 取 log 或 Box-Cox，穩定變異數；
- STL 分解。

**怎麼決定各個階數**：

| 參數 | 怎麼決定 |
|---|---|
| 差分階數 $d$ | **單根檢定**（ADF / KPSS）：差分到平穩為止，通常 $d \le 2$ 。ACF 衰減得很慢，也是需要差分的訊號 |
| AR 階數 $p$ | 平穩後看 **PACF**：在 lag $p$ 之後截尾 |
| MA 階數 $q$ | 平穩後看 **ACF**：在 lag $q$ 之後截尾 |

| 模型 | ACF | PACF |
|---|---|---|
| AR( $p$ ) | 逐漸衰減（拖尾） | lag $p$ 之後截尾 |
| MA( $q$ ) | lag $q$ 之後截尾 | 逐漸衰減（拖尾） |
| ARMA( $p, q$ ) | 拖尾 | 拖尾 → 用 AIC / BIC 搜尋（例如 auto_arima） |

> [!WARNING]
> 舊筆記寫「決定差分階數：ACF、PACF」。**差分階數 $d$ 是看單根檢定**；ACF / PACF 是在序列平穩 **之後**，用來決定 $p$ 和 $q$ 。

> 參考：[ACF、PACF、滯後圖](https://www.cnblogs.com/anai/p/13068117.html)、[時間序列資料轉換方法](https://ithelp.ithome.com.tw/articles/10266240)、[資料的時間序列性質檢驗](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97-5-%E8%B3%87%E6%96%99%E7%9A%84%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E6%80%A7%E8%B3%AA%E6%AA%A2%E9%A9%97-ebd367421122)、[時間序列分解](https://www.cnblogs.com/anai/p/13032087.html)

---

## 4. 建模

### 4.1 傳統統計迴歸

- Simple / Multiple Linear Regression、Polynomial Regression。
- 變數選擇：R-squared、adjusted R-squared、p-value。
- 正規化：Lasso、Ridge、Elastic-net。

> [!WARNING]
> **時間序列做迴歸的兩個陷阱**：
> 1. 殘差通常有 **自相關**，違反獨立性假設，標準誤會低估，要用 Durbin–Watson 檢查。
> 2. **偽迴歸（spurious regression）**：兩條互不相關的非平穩序列（例如兩個 random walk）做迴歸，常常會得到很高的 $R^2$ 和顯著的係數。

> 參考：[迴歸模型介紹](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-9-%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B%E4%BB%8B%E7%B4%B9-a49f81d81eab)、[時間序列預測方法](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-10-%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E9%A0%90%E6%B8%AC%E6%96%B9%E6%B3%95-5aef00a9c997)

### 4.2 機器學習 / 深度學習預測

1. **把序列轉成監督式資料**：
   - 決定 sliding window（lookback）、stride、預測的 horizon；
   - 特徵：lag、rolling 統計量、日期特徵（星期幾、節假日）、外生變數。
2. **多步預測的策略**：
   - recursive：用自己的預測值當下一步的輸入；
   - direct：每個 horizon 各訓練一個模型；
   - multi-output：一個模型同時輸出所有 horizon。
3. **Baseline**：
   - naive：直接用最後一個值（舊筆記說的 copyer）；
   - seasonal naive：用上一個週期同一時間點的值；
   - 平均值（Zero-Rule）。
   
   之後再和 SOTA 比較。
4. **驗證**：walk-forward / expanding window（例如 `TimeSeriesSplit`），**不能隨機打亂**。
5. **迭代**：依指標結果調整參數、架構、特徵工程、基於 EDA 的資料處理，重複到滿意為止。

> 參考：[時間序列的 AI 介紹](https://bc165870081.medium.com/%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E7%9A%84ai%E4%BB%8B%E7%B4%B9-ff250cfc2ff9)

### 4.3 常用模型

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
| **SVR / XGBoost / LightGBM** | 加上 lag、rolling、日期特徵，轉成表格資料 | 多條序列一起訓練（global model），常是競賽冠軍方案（例如 M5） |
| **MLP / LSTM / TCN / Transformer** | DL 模型：N-BEATS、DeepAR、TFT、PatchTST 等 | 資料量大、序列多、有很多共變數 |
| **Foundation models** | TimesFM、Chronos、Moirai 等，用大量序列預訓練 | Zero-shot 預測 |

> [!WARNING]
> **舊筆記的錯誤**
> - 「ARMA：拿 AR 的預測減去 MA 得出的殘差再來預測」：不對。ARMA 是 **把 AR 項（過去的值）和 MA 項（過去的誤差）加在一起**。
> - 「Holt's winter」應為 **Holt-Winters**（三次指數平滑）。

> 參考：
> - [AR Model](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97-11-%E8%87%AA%E6%88%91%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B-ar-model-autoregressive-model-a9c85e2a4b50)
> - [ARMA model](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-12-%E8%87%AA%E8%BF%B4%E6%AD%B8%E7%A7%BB%E5%8B%95%E5%B9%B3%E5%9D%87%E6%A8%A1%E5%9E%8B-arma%E6%A8%A1%E5%9E%8B-c7bbfa045e05)
> - [ARIMA 簡介與定階](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-14-arima%E6%A8%A1%E5%9E%8B%E7%B0%A1%E4%BB%8B%E8%88%87%E5%AE%9A%E9%9A%8E-d1fa7037c53d)
> - [理論加實踐，把時間序列預測 ARIMA 模型講明白](https://blog.csdn.net/fengdu78/article/details/121347188)
> - [最完整的時間序列分析和預測：實例及代碼](https://blog.csdn.net/fengdu78/article/details/122677938)
> - [ARIMA Python 應用：銅價格預測](https://adaptable-haze-butterfly-551.medium.com/arima%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E6%A8%A1%E5%9E%8Bpython%E6%87%89%E7%94%A8-%E9%8A%85%E5%83%B9%E6%A0%BC%E9%A0%90%E6%B8%AC-%E4%B8%80-4f91693e3ec6)
> - [用 Python 做 ARIMA 時間序列預測](https://www.cnblogs.com/anai/p/13139256.html)
> - [白話解釋 ARIMA 組成模型及步驟](https://ithelp.ithome.com.tw/articles/10267730)
> - [Auto ARIMA](https://blog.csdn.net/weixin_45839604/article/details/112041261)
> - [向量自迴歸模型 (VAR)](https://ithelp.ithome.com.tw/articles/10268614)、[實作 VAR 多變量時間序列預測](https://ithelp.ithome.com.tw/articles/10269599)
> - [向量自我迴歸模型與縮減 VAR](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-17-%E5%90%91%E9%87%8F%E8%87%AA%E6%88%91%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B%E8%88%87%E7%B8%AE%E6%B8%9Bvar-ba75ae5a4c4c)、[結構式向量自我迴歸模型](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-18-%E7%B5%90%E6%A7%8B%E5%BC%8F%E5%90%91%E9%87%8F%E8%87%AA%E6%88%91%E8%BF%B4%E6%AD%B8%E6%A8%A1%E5%9E%8B-4c14158e58d6)
> - [介紹 ARCH / GARCH 模型](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-19-%E4%BB%8B%E7%B4%B9arch-garch%E6%A8%A1%E5%9E%8B-f0a726cfaeaf)、[ARIMA-GARCH 模型（上）](https://www.tejwin.com/insight/arima-garch-%e6%a8%a1%e5%9e%8b%e4%b8%8a/)、[ARIMA-GARCH 模型（下）](https://www.tejwin.com/insight/%E3%80%90%E8%B3%87%E6%96%99%E7%A7%91%E5%AD%B8%E3%80%91arima-garch-%E6%A8%A1%E5%9E%8B%E4%B8%8B/)
> - [Holt's Model 介紹](https://ithelp.ithome.com.tw/articles/10268105)

### 4.4 Q：Transformer 在時間序列預測上可以完全取代 LSTM 嗎？

**不行，沒有一種模型能通吃。** 要看資料量、預測長度、共變數多寡，而且 **一定要和簡單的 baseline 比較**。

- **LSTM / GRU**：用遞迴的方式捕捉時序關係。資料量中等、時序結構明顯（例如季節性循環）時，仍然很有競爭力。
- **Transformer**：只靠 positional encoding 提供順序資訊，attention 本身不在乎順序。在資料量大、或能用預訓練模型的情況下（例如 NLP 任務）表現較好。
- **近年的發現**：
  - **DLinear**（2023，「Are Transformers Effective for Time Series Forecasting?」）指出，在長期預測上，一個簡單的線性模型就能贏過當時許多 Transformer 模型；
  - **PatchTST** 把序列切成 patch、每個變數獨立處理（channel independence），讓 Transformer 重新具有競爭力；
  - **時間序列 foundation model**（TimesFM、Chronos 等）讓 zero-shot 預測變得可行。

---

## 5. 結果評估

| 指標 | 特性 |
|---|---|
| MAE / RMSE | 和原資料同單位；RMSE 重罰大誤差 |
| MAPE | 百分比，好解釋；**實際值接近 0 時會爆掉** |
| sMAPE / WAPE | 修正 MAPE 的問題；WAPE = $\sum\lvert e\rvert / \sum\lvert y\rvert$ ，零售業常用 |
| MASE | 用「訓練集上 naive 預測的誤差」來縮放；**< 1 代表比 naive 好**，可以跨序列比較 |

- **回測**：用 rolling-origin，在多個時間點評估，而不是只看一個切點。
- **殘差診斷**：殘差應該像白噪聲。
  - 用 **Ljung–Box test** 檢查殘差的自相關（ $H_0$ ：沒有自相關）；
  - 平均數應該接近 0；
  - 變異數應該固定。
- **給預測區間**：不只給點預測，也要提供不確定性範圍。

> 參考：[評估模型表現](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97/r%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E6%97%A5%E8%A8%98-15-%E8%A9%95%E4%BC%B0%E6%A8%A1%E5%9E%8B%E8%A1%A8%E7%8F%BE-126102e87b9b)；其他指標見 [評估指標](../machine-learning/02-evaluation-metrics.md#迴歸問題)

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

> 舊筆記推薦的 `PyFlux` 已經多年沒有維護，不建議再用。

> 參考：
> - [用 Python 做 ARIMA 時間序列預測系列](https://www.cnblogs.com/anai/p/13031364.html)
> - [R 語言自學日記系列](https://medium.com/r-%E8%AA%9E%E8%A8%80%E8%87%AA%E5%AD%B8%E7%B3%BB%E5%88%97)
> - [時間序列分析與預測方法大全](https://ithelp.ithome.com.tw/users/20107784/ironman/4021)
> - [時間序列預測基礎教程系列](https://blog.csdn.net/yangwohenmai1/category_8533038.html)
> - [風度78：時間序列文章搜尋](https://so.csdn.net/so/search?q=%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97&t=blog&u=fengdu78)
> - [時間序列資料分析與預測之 Python 工具彙總](https://allaboutdataanalysis.medium.com/%E6%99%82%E9%96%93%E5%BA%8F%E5%88%97%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90%E8%88%87%E9%A0%90%E6%B8%AC%E4%B9%8Bpython%E5%B7%A5%E5%85%B7%E5%BD%99%E7%B8%BD-bfab7bb43ec5)
