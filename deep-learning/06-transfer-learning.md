# 遷移學習與 Fine-tune

## 一、遷移學習是什麼？為什麼要用？

**為什麼需要**：資料只有幾千張圖時，從頭訓練幾千萬個參數的模型一定 overfit。別人用大量資料訓練好的模型，前面幾層學到的是 **通用特徵**（邊緣、紋理、形狀），換個任務也用得上。

**是什麼**：把預訓練模型的知識搬到新任務：保留前面的層，換掉最後的分類頭，再視情況決定要不要繼續訓練前面的層。

```mermaid
flowchart LR
    IN["輸入"] --> L1["前段層<br/>🔒 凍結（通用特徵）"]
    L1 --> L2["後段層<br/>🔓 解凍，小 learning rate"]
    L2 --> HEAD["新的分類頭<br/>🔓 訓練，較大 learning rate"]
    HEAD --> OUT["新任務的類別"]
```

- **越前面的層越通用，越後面越專屬原本的任務**：所以前面凍結、後面微調、分類頭重新訓練。
- **Transfer learning 是大方向，fine-tune 是其中一種做法**（解凍部分層繼續訓練）。

<details>
<summary>詳細</summary>

### 為什麼要遷移學習

1. **站在巨人的肩膀上**：別人花大量資源訓練的模型，通常比自己從零開始訓練的強，沒必要重新造輪子。
2. **訓練成本低**：用「抽特徵向量」的做法時，後面只要訓練一個小模型，CPU 也跑得動。
3. **適合小資料集**：想用大模型的特徵抽取能力，又沒有足夠資料從頭訓練，就只能靠遷移學習。

**Transfer learning vs. fine-tune**：transfer learning 關心的是「什麼是知識、怎麼重複利用知識」，手段很多（SVM、貝氏、CNN 都可以）；fine-tune 只是其中一種手段，常用來指遷移學習後期的微調。

</details>

---

## 二、三種做法

| 方式 | 做法 | 成本 | 備註 |
|---|---|---|---|
| ① 凍結 backbone + 訓練新分類頭（linear probing） | 凍結預訓練模型的全部卷積層，只訓練新的全連接層 | 中 | 每個 epoch 都要跑完整的 forward，可以做 data augmentation |
| ② 抽特徵向量 | 先算出所有資料經過 backbone 的特徵向量，存起來，之後只訓練小型分類器 | **最低** | 特徵算一次就固定了，**沒辦法做 data augmentation** |
| ③ Fine-tune | 凍結靠近輸入的層，解凍靠近輸出的幾層 + 分類頭一起訓練 | 高 | 通常要搭配很小的 learning rate |

- ① 和 ② 訓練出的模型本質上一樣，② 的計算量少很多。
- ③ 通常能再提升一些，但 **不保證一定有用**。先用 ① 或 ② 摸底，表現不錯但還想提升，再試 ③。

---

## 三、不同情況下怎麼做（資料量 × 相似度）

| | **相似度高** | **相似度低** |
|---|---|---|
| **資料量少** | 只換掉最後一層，用方式 ① 或 ② | 凍結前 $k$ 層，重新訓練剩下的層。資料差異大，高層特徵要重學 |
| **資料量多** | **理想情況**：整個模型 fine-tune | 可以考慮從頭訓練，但通常 **用預訓練權重當初始值再全部 fine-tune**，收斂還是比較快 |

- **「資料量大、相似度低 → 從頭訓練」是傳統建議**。實務上用預訓練權重初始化幾乎都不會比較差；只有領域差異極大（例如醫學影像 vs. ImageNet）而且資料極多時，從頭訓練才可能值得。

<details>
<summary>詳細</summary>

### 怎麼讓 fine-tune 循序漸進

- 新資料和原始資料（例如 ImageNet）差異太大、表現很差：可以解凍更多層，或只把預訓練參數當初始值做完整訓練，或乾脆從頭訓練。
- **三種情境**：
  1. 已經用方式 ① 訓練好分類頭 → 接著解凍一小部分卷積層繼續訓練。
  2. 已經用方式 ② 訓練好分類器 → 重新組一個「backbone + 新分類頭」，載入方式 ② 訓練好的分類器權重，再解凍部分卷積層繼續訓練。
  3. 剛開始、想一次完成 → 和方式 ① 一樣，但只凍結一部分卷積層。要搭配很低的 learning rate，收斂可能比較慢。

</details>

---

## 四、實務技巧

- **換掉分類頭**：類別數改成新任務的類別數。
- **小 learning rate**：例如原本的 1/10，避免一開始就破壞預訓練權重。
- **分層 learning rate**：靠近輸入的層用小 learning rate，分類頭用大 learning rate。
- **凍結要做對**：設 `requires_grad = False`，並且只把要訓練的參數交給 optimizer。
- **凍結層裡的 BN**：`model.train()` 時 running mean / var 還是會被更新，資料少時讓它保持 `eval()`。
- **前處理和預訓練一致**：輸入大小、正規化用的 mean / std。

<details>
<summary>詳細</summary>

1. **換掉最後一層**：把原本的分類層（例如 ImageNet 的 1000 類 softmax）換成符合新任務類別數的新層。
2. **Discriminative learning rate**：PyTorch 可以用 optimizer 的 **param groups** 設定。
3. **固定參數**：`requires_grad = False` 代表不算梯度、不更新。「把 learning rate 設成 0」也能讓參數不更新，但梯度還是會被計算，浪費運算和記憶體。
4. **凍結層裡的 BatchNorm**：就算 `requires_grad=False`，`model.train()` 時 BN 的 running mean / var 還是會被更新。
5. **Gradual unfreezing**（ULMFiT）：從最後一層開始，逐步往前解凍。
6. **前處理**：例如 Inception v3 的輸入是 299×299。

### PyTorch 範例

```python
import torch
from torchvision.models import resnet50, ResNet50_Weights

weights = ResNet50_Weights.DEFAULT          # 目前最好的 ImageNet 權重
model = resnet50(weights=weights)
preprocess = weights.transforms()           # 和預訓練一致的前處理

# 1) 先凍結全部參數
for p in model.parameters():
    p.requires_grad = False

# 2) 換掉分類頭（新建立的層預設 requires_grad=True）
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

# 3) 解凍最後一個 stage，並設定不同的 learning rate
for p in model.layer4.parameters():
    p.requires_grad = True

optimizer = torch.optim.AdamW(
    [
        {"params": model.layer4.parameters(), "lr": 1e-4},  # 特徵抽取：小 LR
        {"params": model.fc.parameters(), "lr": 1e-3},      # 分類頭：大 LR
    ],
    weight_decay=1e-2,
)
```

</details>

---

## 五、取得預訓練權重

- **torchvision**：用 `weights=` 參數。`pretrained=True` 從 torchvision 0.13 起已經 **deprecated**。
- **timm**：模型和權重的選擇最多，包含不同資料集（例如 ImageNet-21k）訓練的版本。
- **Hugging Face**：NLP 和多模態模型的主要來源。
- 權重不只有 ImageNet：torchvision 也有 COCO（偵測 / 分割）、Kinetics（影片）的權重；用之前看清楚 model card 寫的訓練資料。

<details>
<summary>詳細</summary>

以 InceptionV3 為例：

**TensorFlow / Keras**

```python
from tensorflow.keras.applications import InceptionV3

model = InceptionV3(weights="imagenet")   # 輸入大小 299×299
```

**PyTorch（torchvision）**

```python
from torchvision.models import inception_v3, Inception_V3_Weights

model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
```

**timm**

```python
import timm

model = timm.create_model("inception_v3", pretrained=True)
```

**Hugging Face**

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("your-model-name")
```

</details>

---

## 六、補充

- **Online learning**：資料持續進來，模型 **持續、增量** 地更新（例如推薦系統、詐欺偵測）；fine-tune 則是「一次性」地把模型轉到新任務。Online learning 要注意 **災難性遺忘**（catastrophic forgetting）和 **概念漂移**（concept drift）。
- **LLM 時代的 fine-tune**：全參數 fine-tune 太貴，常用 PEFT，例如 LoRA（只訓練低秩的增量矩陣）。

<details>
<summary>參考資料</summary>

- [模型微調 (finetune)](https://blog.csdn.net/jalihui/article/details/126717949)
- [PyTorch finetune 凍結層操作 + 學習率超參數設定](https://blog.csdn.net/jdzwanghao/article/details/83239111)
- [PyTorch 模型微調 (Finetune) 實例](https://blog.csdn.net/Ying_M/article/details/117932055)
- [基於深度遷移學習進行時間序列分類](https://blog.csdn.net/c9Yv2cf9I06K2A9E/article/details/84206938)
- [遷移學習－Fine-tune](https://blog.csdn.net/u013841196/article/details/80919857)
- [TensorFlow 訓練分類模型及 Finetune 實操](https://blog.csdn.net/bemy1008/article/details/106377567)
- [finetune 程式碼實戰講解（李沐）](https://blog.csdn.net/weixin_43135178/article/details/122319048)
- [花式 Finetune 方法大匯總](https://blog.csdn.net/qq_27590277/article/details/123725737)
- [PyTorch TextCNN 實現中文文本分類](https://blog.csdn.net/weixin_40585997/article/details/110825574)

</details>
