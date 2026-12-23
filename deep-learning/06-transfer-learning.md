# 遷移學習與 Fine-tune

## 速記

- **Transfer learning** 是大方向（把學過的知識用到新任務上），**fine-tune** 是其中一種做法（解凍部分層繼續訓練）。
- **三種做法**：
  1. 凍結整個 backbone，只訓練新的分類頭；
  2. 先抽出特徵向量，再另外訓練小型分類器；
  3. Fine-tune：解凍靠近輸出的幾層 + 分類頭一起訓練。
- **怎麼選**：看「資料量」和「新資料跟預訓練資料的相似度」（見下方 2×2 表）。
- **Fine-tune 的技巧**：
  - 用較小的 learning rate；
  - 越靠近輸入的層，learning rate 越小（discriminative LR）；
  - 凍結層裡的 BN 要保持在 eval 模式；
  - 前處理要和預訓練時一致。

---

## 一、為什麼要遷移學習？

1. **站在巨人的肩膀上**：別人花大量資源訓練的模型，通常比自己從零開始訓練的強，沒必要重新造輪子。
2. **訓練成本低**：用「抽特徵向量」的做法時，後面只要訓練一個小模型，CPU 也跑得動。
3. **適合小資料集**：資料只有幾千張圖時，從頭訓練數千萬個參數的大模型一定會 overfit。想用大模型的特徵抽取能力，就只能靠遷移學習。

---

## 二、三種遷移學習方式

| 方式 | 做法 | 成本 | 備註 |
|---|---|---|---|
| ① 凍結 backbone + 訓練新分類頭（又稱 linear probing） | 凍結預訓練模型的全部卷積層，只訓練新的全連接層 | 中 | 每個 epoch 都要跑完整的 forward，可以做 data augmentation |
| ② 抽特徵向量（Extract Feature Vector） | 先算出所有資料經過 backbone 的特徵向量，存起來，之後只訓練小型分類器 | **最低** | 特徵算一次就固定了，**沒辦法做 data augmentation** |
| ③ Fine-tune | 凍結靠近輸入的層，解凍靠近輸出的幾層 + 分類頭一起訓練 | 高 | 通常要搭配很小的 learning rate |

- ① 和 ② 訓練出的模型本質上一樣，② 的計算量少很多。
- ③ 是前兩種的延伸，可以再提升效能，但 **不保證一定有用**，也別期待質的飛躍。

> [!NOTE]
> **Transfer learning vs. fine-tune**：transfer learning 關心的是「什麼是知識、怎麼重複利用知識」，手段很多（SVM、貝氏、CNN 都可以）；fine-tune 只是其中一種手段，常用來指遷移學習後期的微調。

```mermaid
flowchart LR
    IN["輸入"] --> L1["前段卷積層<br/>🔒 凍結（通用特徵：邊緣、紋理）"]
    L1 --> L2["後段卷積層<br/>🔓 解凍，小 learning rate"]
    L2 --> HEAD["新的分類頭<br/>🔓 訓練，較大 learning rate"]
    HEAD --> OUT["新任務的類別"]
```

---

## 三、不同情況下怎麼做（資料量 × 相似度）

| | **相似度高** | **相似度低** |
|---|---|---|
| **資料量少** | 只換掉最後一層（softmax 層），用方式 ① 或 ② | 凍結前 $k$ 層，重新訓練剩下的 $n-k$ 層。資料差異大，高層特徵要重學 |
| **資料量多** | **理想情況**：保留架構和預訓練權重，整個模型 fine-tune | 資料夠多，可以考慮從頭訓練。但通常 **用預訓練權重當初始值再全部 fine-tune**，收斂還是比較快 |

> [!NOTE]
> 舊筆記寫「資料量大、相似度低 → 從頭訓練」。這是傳統建議，實務上用預訓練權重初始化幾乎都不會比較差，收斂也更快。只有領域差異極大（例如醫學影像 vs. ImageNet）而且資料極多時，從頭訓練才可能值得。

### 怎麼讓 fine-tune 循序漸進

- 拿到新資料時，先用方式 ① 或 ② 看預訓練模型的表現，摸個底。表現不錯但還想提升，再試 fine-tune。
- 如果新資料和原始資料（例如 ImageNet）差異太大、表現很差：可以解凍更多層，或只把預訓練參數當初始值做完整訓練，或乾脆從頭訓練。
- **三種情境**：
  1. 已經用方式 ① 訓練好分類頭 → 接著解凍一小部分卷積層繼續訓練。
  2. 已經用方式 ② 訓練好分類器 → 重新組一個「backbone + 新分類頭」，載入方式 ② 訓練好的分類器權重，再解凍部分卷積層繼續訓練。
  3. 剛開始、想一次完成 → 和方式 ① 一樣，但只凍結一部分卷積層。要搭配很低的 learning rate，收斂可能比較慢。

---

## 四、實務技巧

1. **換掉最後一層**：把原本的分類層（例如 ImageNet 的 1000 類 softmax）換成符合新任務類別數的新層。
2. **用較小的 learning rate**：例如原本的 1/10，避免一開始就破壞預訓練權重。
3. **Discriminative learning rate**：特徵抽取的部分（靠近輸入）用小 learning rate，分類頭用大 learning rate。PyTorch 可以用 optimizer 的 **param groups** 設定。
4. **固定參數**：設 `requires_grad = False`（不算梯度、不更新），並且 **只把要訓練的參數交給 optimizer**。舊筆記提到的「把 learning rate 設成 0」也能讓參數不更新，但梯度還是會被計算，浪費運算和記憶體。
5. **凍結層裡的 BatchNorm**：`model.train()` 時，BN 的 running mean / var **還是會被更新**（就算 `requires_grad=False`）。資料量小時，建議讓凍結部分的 BN 保持 `eval()`。
6. **Gradual unfreezing**（ULMFiT）：從最後一層開始，逐步往前解凍。
7. **前處理要和預訓練一致**：輸入大小（例如 Inception v3 是 299×299）、正規化用的 mean / std。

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

---

## 五、取得預訓練權重（以 InceptionV3 為例）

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

> [!WARNING]
> 舊筆記用的 `models.inception_v3(pretrained=True)`，從 torchvision 0.13 起已經 **deprecated**，要改用 `weights=` 參數（multi-weight API）。

**timm（PyTorch Image Models）**：模型和權重的選擇最多，包含不同資料集（例如 ImageNet-21k）訓練的版本。

```python
import timm

model = timm.create_model("inception_v3", pretrained=True)
```

**Hugging Face**

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("your-model-name")
```

> [!NOTE]
> 舊筆記寫「TensorFlow 和 PyTorch 都只提供 ImageNet 訓練的權重」。分類模型確實以 ImageNet-1K 為主，但 torchvision 也有物件偵測 / 分割（COCO）、影片（Kinetics）的權重。要用特定資料集訓練的權重，可以找 timm 或 Hugging Face，並且看清楚 model card 寫的訓練資料。

---

## 六、補充

- **Online learning**：資料持續進來，模型 **持續、增量** 地更新（例如推薦系統、詐欺偵測）。fine-tune 則是「一次性」地把模型轉到新任務。Online learning 要注意 **災難性遺忘**（catastrophic forgetting）和 **概念漂移**（concept drift）。
- **LLM 時代的 fine-tune**：全參數 fine-tune 太貴，常用 PEFT（例如 LoRA：只訓練低秩的增量矩陣）。

> 參考：
> - [模型微調 (finetune)](https://blog.csdn.net/jalihui/article/details/126717949)
> - [PyTorch finetune 凍結層操作 + 學習率超參數設定](https://blog.csdn.net/jdzwanghao/article/details/83239111)
> - [PyTorch 模型微調 (Finetune) 實例](https://blog.csdn.net/Ying_M/article/details/117932055)
> - [基於深度遷移學習進行時間序列分類](https://blog.csdn.net/c9Yv2cf9I06K2A9E/article/details/84206938)
> - [遷移學習－Fine-tune](https://blog.csdn.net/u013841196/article/details/80919857)
> - [TensorFlow 訓練分類模型及 Finetune 實操](https://blog.csdn.net/bemy1008/article/details/106377567)
> - [finetune 程式碼實戰講解（李沐）](https://blog.csdn.net/weixin_43135178/article/details/122319048)
> - [花式 Finetune 方法大匯總](https://blog.csdn.net/qq_27590277/article/details/123725737)
> - [PyTorch TextCNN 實現中文文本分類](https://blog.csdn.net/weixin_40585997/article/details/110825574)
