# UASR 專案進度與實驗紀錄（Progress）

**最新結果｜ImageNet 知識蒸餾**　同一批 500 張原圖上，ResNet-18 蒸餾版的 Recall 為 **97.59%**，一般微調版為 **97.23%**。蒸餾版淨少漏 3 人次，增加 353 個誤報框。完整結果見[第 2 節](#distillation-exp02)，重現指令見 [README.md](README.md)。

## 1. 早期實驗與高召回候選設定

本節記錄本次從原始影像檢查錯誤、提出改善方法、訓練實驗模型，到用 500 張 1920×1080 原圖評估的過程。實驗使用專案既有的 `sar_test_raw.zip`、`dataset_stages` 與模型 checkpoint，重點是檢查兩階段串接後的實際表現，而不只看單一分類器的測試分數。

### 1.1 專案流程與資料

本專案採兩階段候選偵測流程：

1. **Stage 1 候選區域模型**：將影像縮到 960×540，輸出 17×30 的格子分數圖，再挑出高分格子的中心作為候選 crop 中心。
2. **Stage 2 人員分類器**：以每個候選中心從原圖裁出 96×96 區域，縮放成 64×64，分類為 `person` 或 `not_person`。
3. **Cascade 評估**：Stage 2 判為 person 的 crop 才算最終偵測；模型不輸出人物的緊密 bounding box。

原圖評估使用 raw ZIP 裡 500 張 1920×1080 RGB 影像。GT 人物框取自 `data/dataset_stages/stage1/test/index.csv` 的 `boxes_960x540` 欄位，再換算到原圖座標；raw ZIP 的 `frames.csv` 用於核對影像編號、人數和 AGL 高度。

### 1.2 錯誤案例分析

檢查 `000029`、`000072`、`000310`、`000319` 的 Ground Truth overlay 與候選 crop 後，歸納出兩類主要問題：

- **Stage 1 覆蓋不足**：GT 中心沒有落在任何候選 crop 內，Stage 2 即使正確也無從判斷。例：`000310` 有一個 GT 中心位於候選 crop 覆蓋範圍之外。
- **Stage 2 分類錯誤**：候選 crop 涵蓋 GT 中心，但 Stage 2 人員分數低於 `person_threshold=0.5`；`000072` 和 `000319` 有這類案例。
- **背景誤報**：沒有 GT 人物的影像仍產生 Stage 2 正例。`000029` 的 Ground Truth 是 no people，但有 4 個 crop 被判成人。

疊圖顏色：紫紅框／青色中心點是 GT；黃色框是 Stage 1 候選 crop；綠色框是 Stage 2 判成 person 的 crop。候選 crop 是分類視窗，不代表人物的實際外框。

### 1.3 評估指標

原圖 cascade 的 matching rule 是：**Stage 2 正例 crop 覆蓋到一個 GT bbox 中心才算命中**，並採一對一配對。同一個正例 crop 不會重複匹配多個人。

- **TP**：成功匹配到 GT 中心的 Stage 2 正例 crop。
- **FP**：沒有匹配任何 GT 中心的 Stage 2 正例 crop。
- **FN**：沒有被正例 crop 匹配到的 GT 人物。
- **Stage 1 GT coverage recall**：不看 Stage 2 分類結果，只計算所有候選 crop 能否覆蓋 GT 中心，用於定位候選產生階段的漏失。
- **Precision / Recall / F1**：分別衡量正例預測準確程度、找回 GT 的比例，以及兩者的平衡。

Stage 1 的 cell recall 與 cascade 的 GT coverage recall 不相同。Cell recall 看 heatmap 是否把標註格子分數推過門檻；GT coverage recall 看經候選間距和數量上限篩選後，實際 crop 是否涵蓋 GT 中心。

### 1.4 Stage 1 鄰格標籤擴張實驗

在 `stage1_train.py` 增加 `--target-dilation-cells`，可把訓練正格擴張到周圍格子，讓模型也學到人物附近可提出候選。預設值為 0，保持原訓練方式；本次設為 1 格，產生 `runs/stage1/exp02_dilated.pt`。擴張只作用於訓練標籤，驗證和 test 標籤不變。

訓練結果：60 epochs、GPU、train 2700 張、val 300 張；最佳 epoch 12，`best_val_cell_recall=0.9987`，test `cell_recall@0.15=0.9992`。但較高 cell recall 不保證經候選排序、抑制和數量上限後，crop 仍能覆蓋 GT。

| Stage 1 | 候選設定（threshold / min distance / 上限） | GT 覆蓋 | cascade TP / FP / FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| exp02_dilated | 0.15 / 1.5 / 50 | 482/829 (0.5814) | 338 / 126 / 491（Stage 2 exp02） | 0.7284 | 0.4077 | 0.5228 |
| exp02_dilated | 0.10 / 1.0 / 100 | 802/829 (0.9674) | 745 / 617 / 84（Stage 2 exp02） | 0.5470 | 0.8987 | 0.6801 |

放寬候選設定把 GT 覆蓋率從 58.14% 提高至 96.74%，但也帶進大量候選與背景誤報。這個 Stage 1 checkpoint 在原候選設定下表現不佳；放寬後雖找回更多人，整體 F1 仍低於當時的基準組合，因此不列為目前建議使用的 Stage 1 checkpoint。

### 1.5 Stage 2 hard-negative mining 實驗

新增 `mine_stage2_hard_negatives.py`，只掃描 Stage 1 的 train 影像，以 Stage 1 提出的候選 crop 供目前 Stage 2 分類。程式排除與任何 GT 人物框相交的 crop，從剩餘背景挑出 person 分數至少 0.10 的高混淆樣本；每張訓練圖最多保留 8 張。本次從 3000 張訓練影像挖出 **1730 張 hard negatives**，沒有使用 raw test 影像訓練。

`stage2_train.py` 新增 `--extra-not-person`，讓這批 crop 加入 Stage 2 的 train/validation 資料；test split 不納入 mined crop。新 checkpoint 存成 `runs/stage2/exp02_hardneg.pt`，不覆寫 exp01。

Stage 2 crop 分類結果：`best_epoch=22`、validation F1 `0.9990`、crop-level test F1 `0.9970`。這些是裁切圖分類指標，與整張原圖的候選 crop 分布不同，因此需用 cascade 原圖評估確認實際效果。

固定 Stage 1 `exp02_dilated` 和原候選設定（0.15 / 1.5 / 50）比較 Stage 2：

| Stage 2 | TP | FP | FN | Precision | Recall | F1 | 有 FP 的空白影像數 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exp01 | 311 | 174 | 518 | 0.6412 | 0.3752 | 0.4734 | 39 |
| exp02_hardneg | 338 | 126 | 491 | 0.7284 | 0.4077 | 0.5228 | 27 |

兩次 Stage 1 coverage 都是 482/829；hard-negative 訓練使 FP 減少 48、TP 增加 27，F1 增加 0.0494。

### 1.6 早期原圖 cascade 基準

使用原本較穩定的 Stage 1 exp01 搭配新版 Stage 2 exp02_hardneg，候選設定維持 0.15 / 1.5 / 50：

```text
Stage 1 checkpoint: runs/stage1/exp01.pt
Stage 2 checkpoint: runs/stage2/exp02_hardneg.pt
stage1_threshold=0.15
proposal_min_distance=1.5
max_proposals=50
person_threshold=0.5
input=500 張 1920x1080 原始測試影像
```

結果：

```text
TP=656 FP=223 FN=173
stage1_covered_gt=722/829; stage1_gt_coverage_recall=0.8709
precision=0.7463 recall=0.7913 f1=0.7681
empty_images=148; empty_images_with_false_positives=41
```

原始 exp01 + exp01 baseline 在相同原圖流程與候選設定下為 `TP=645, FP=308, FN=184, precision=0.6768, recall=0.7780, F1=0.7239`；有誤報的空白影像為 59 張。更新 Stage 2 後，TP 增加 11、FP 減少 85、FN 減少 11，F1 提高 0.0442。此組合作為早期比較基準。

若將同一組 checkpoint 的候選設定放寬至 0.10 / 1.0 / 100，coverage 上升至 823/829 (0.9928)，TP=767、recall=0.9252，但 FP=759、precision=0.5026、F1=0.6514。候選過多會讓誤報增加，當時未採用這組設定。

### 1.7 結論與限制

1. **Stage 2 hard-negative 訓練有實際改善**：cascade F1 從 0.7239 升至 0.7681，FP 從 308 降至 223。
2. **Stage 1 鄰格標籤擴張尚未找到合適的平衡設定**：cell recall 不等於 GT crop 覆蓋率；放寬候選參數提高 recall，卻帶來大量誤報。
3. **當時的基準 checkpoint**：Stage 1 exp01 + Stage 2 exp02_hardneg；threshold 0.15、min distance 1.5、max proposals 50、person threshold 0.5。
4. 這 500 張 test 影像已用於錯誤檢查和多次參數比較；數字適合記錄這次實驗，不應視為完全未參與調參的最終泛化估計。正式報告泛化能力時，應另留新的 holdout test set。
5. 資料是 Isaac Sim 合成資料，只有一張地圖、有限人物模型和姿勢，且人物主要在開闊處。真實航拍、遮蔽、相機角度和不同地形仍需額外資料驗證。

### 1.8 重現指令（在 server 的 `~/UASR` 執行）

```bash
cd ~/UASR
source ~/venvs/uasr/bin/activate
```

Stage 1 鄰格標籤擴張實驗：

```bash
python stage1_train.py --data data/dataset_stages --out runs/stage1/exp02_dilated.pt --target-dilation-cells 1
```

從 train split 挖 hard negatives，再訓練 Stage 2：

```bash
python mine_stage2_hard_negatives.py --data data/dataset_stages --stage1 runs/stage1/exp02_dilated.pt --stage2 runs/stage2/exp01.pt --out data/mined_stage2_hard_negatives/exp02 --stage1-threshold 0.10 --proposal-min-distance 1.0 --max-proposals 100 --mine-threshold 0.10 --max-per-image 8
python stage2_train.py --data data/dataset_stages --extra-not-person data/mined_stage2_hard_negatives/exp02 --out runs/stage2/exp02_hardneg.pt
```

重現早期基準組合的原圖評估：

```bash
python evaluate_cascade_raw.py --data data/dataset_stages --raw-zip "incoming/偏遠地區無人機搜救之人員偵測/sar_test_raw.zip" --stage1 runs/stage1/exp01.pt --stage2 runs/stage2/exp02_hardneg.pt --stage1-threshold 0.15 --proposal-min-distance 1.5 --max-proposals 50 --person-threshold 0.5 --out runs/improvements/exp01_stage1_exp02_stage2.csv
```

### 1.9 早期規劃的階段目標

以下是依本專案搜救情境提出的階段性工程目標，**不是通用或官方標準**。搜救任務重視找回人員，因此 Recall 要提高；同時也要控制 FP，避免大量背景候選增加人工檢查負擔。

| 指標 | 當時結果 | 下一階段目標 | 最終展示目標 |
|---|---:|---:|---:|
| Stage 1 GT crop 覆蓋率 | 87.1% | ≥90% | ≥95% |
| Cascade Precision | 74.6% | ≥75% | ≥80% |
| Cascade Recall | 79.1% | ≥85% | ≥90% |
| Cascade F1 | 0.7681 | ≥0.80 | ≥0.84 |
| AGL > 80m Recall | 70.6% | ≥75% | ≥80% |
| 有誤報的空白影像比例 | 27.7%（41/148） | ≤20% | ≤10% |

目標應在固定的 matching rule、原圖尺寸和候選設定下計算。空白影像誤報比例是 148 張沒有人的圖中，至少出現一個 FP 的影像比例；它和 FP 總數不同，建議一起報告。

### 1.10 通常如何朝目標改善

1. **保留早期基準**：Stage 1 exp01 + Stage 2 exp02_hardneg，candidate threshold 0.15、proposal min distance 1.5、max proposals 50、person threshold 0.5。每次實驗只改一個因素，另存 checkpoint 與 per-image CSV。
2. **提高 Stage 1 覆蓋率**：在 training 中保留的 validation split 上比較 Stage 1 threshold、候選間距和候選數上限，直接計算 GT 中心被候選 crop 覆蓋的比例。選擇達到目標覆蓋率時候選數仍可接受的設定；不要只用 cell recall 選模型。候選數放寬雖可提高覆蓋，也會增加 Stage 2 計算量和誤報。
3. **降低 Stage 2 背景誤報**：從 train split 挖掘容易被判成人、但不與任何 GT 人物框相交的背景 crop，加入 `not_person` 訓練。特別檢查空白影像、草地、樹叢、石頭等高分誤報；test 影像不可拿來訓練。
4. **改善高空漏人**：按 AGL 分組檢查 FN。若候選 crop 涵蓋 GT 中心但 Stage 2 分數低，增加高空小人物的正例 crop；若候選沒有涵蓋 GT，優先調整 Stage 1 的訓練或候選產生策略。
5. **用 validation 選 person threshold**：比較不同 threshold 的 precision、recall、F1 與空白影像誤報比例，再固定一組設定。降低門檻通常會增加 recall，也可能增加 FP；提高門檻通常會減少 FP，也可能增加 FN。
6. **最後才用 test 做一次確認**：本次 500 張 test 已用來查看錯誤案例和比較設定，後續開發用 validation，最後報告泛化效果應另留新的 holdout test set。Stage 2 crop 分類器的 F1 是輔助指標，主要成果仍以原圖 cascade 指標為準。

### 1.11 Stage 1 FP32 loss 實驗（exp03_fp32）

為避免混合精度（FP16）下 focal loss 的 sigmoid / log 計算出現數值不穩定，Stage 1 訓練改為只在模型 forward 使用 autocast，並將 logits 與 targets 轉成 FP32 後計算 focal loss；另加入 finite loss 檢查，遇到 NaN 或 Inf 時立即中止並指出 epoch。這項修改是數值穩定性保護，不保證指標一定提升。模型存為 `runs/stage1/exp03_fp32.pt`。

訓練時使用預設 `seed=42`、`val_ratio=0.1`，因此從 3000 張 train 影像固定切出相同的 300 張驗證影像。將 `exp01.pt` 和 `exp03_fp32.pt` 載入後，在這批驗證影像上以 `threshold=0.15` 重算：

| Stage 1 checkpoint | 最佳 epoch | 驗證 loss | 驗證 cell recall@0.15 |
|---|---:|---:|---:|
| exp01 | 23 | 0.3266 | 0.9524 |
| exp03_fp32 | 32 | 0.2959 | 0.9431 |

`exp03_fp32` 的驗證 loss 較低，但 cell recall 比 exp01 低 0.0093；因此在 validation 指標上沒有全面勝過 exp01。FP32 修改的主要目的為避免 loss 數值異常，而非直接提高 recall。

再以 Stage 2 `exp02_hardneg.pt` 和原圖流程的固定候選設定（Stage 1 threshold 0.15、proposal min distance 1.5、最多 50 個 proposals、person threshold 0.5）評估 500 張 1920×1080 原始測試影像：

```text
Stage 1 checkpoint: runs/stage1/exp03_fp32.pt
Stage 2 checkpoint: runs/stage2/exp02_hardneg.pt
TP=655 FP=173 FN=174
stage1_covered_gt=728/829; stage1_gt_coverage_recall=0.8782
precision=0.7911 recall=0.7901 f1=0.7906
empty_images=148; empty_images_with_false_positives=38
AGL <=40m recall=0.9206; 40-80m recall=0.8606; >80m recall=0.7179
```

與 exp01 Stage 1 + exp02_hardneg Stage 2 的原圖 cascade 結果相比，exp03_fp32 的 F1 為 0.7906（原組合 0.7681），FP 為 173（原組合 223），但 TP 少 1（655 對 656），Recall 幾乎相同（0.7901 對 0.7913）。因此 exp03_fp32 是值得保留的候選 checkpoint，但驗證集 cell recall 較低；而 500 張 test 已用於多次檢查與比較，不應再用它反覆調參或作為完全獨立的最終泛化估計。後續模型選擇應依 validation，正式泛化評估則需新的 holdout test set。

### 1.12 Stage 1 驗證候選效率工具

新增 `evaluate_stage1_val.py`，以 Stage 1 訓練程式相同的 `seed=42`、`val_ratio=0.1` 從 train split 重現 300 張 validation 子集，並比較多個 Stage 1 checkpoint。固定 proposal threshold、最小間距與候選數上限後，輸出 cell recall、GT 中心被 48×48（等同原圖 96×96）候選 crop 覆蓋率，以及每張影像平均候選數；逐影像結果另存 CSV。此工具只讀取 train 中保留的 validation 影像與 GT，不使用 test split，可協助辨別 heatmap cell recall 和實際候選覆蓋、候選成本之間的差異。

```bash
python evaluate_stage1_val.py --data data/dataset_stages --stage1 runs/stage1/exp01.pt --stage1 runs/stage1/exp03_fp32.pt --threshold 0.15 --proposal-min-distance 1.5 --max-proposals 50 --out runs/improvements/stage1_val_exp01_vs_exp03.csv
```

### 1.13 Stage 1 高召回候選設定（暫定）

依 `exp03_fp32` 在相同 300 張 validation 上的候選覆蓋實驗，暫定推論設定為 `stage1_threshold=0.05`、`proposal_min_distance=1.0`、`max_proposals=75`。在此設定下，Stage 1 覆蓋 511/515 個 GT（0.9922），平均每張提出 73.01 個候選。把上限增加到 100 後覆蓋 512/515（0.9942），但平均候選升至 95.42；因此目前先以 75 為運算量和覆蓋率間的暫定點。

此結果只代表 Stage 1 候選 crop 的 GT 中心覆蓋，不能代表 Stage 2 分類後的 cascade recall。此設定先作高召回推論候選，後續應在未參與調參的資料上確認完整 cascade 表現。`cascade_infer.py`、cascade 評估工具、validation 評估工具與 hard-negative mining 工具的預設候選參數已對齊；命令列仍可覆寫。Stage 1 訓練程式中的 `--threshold` 是訓練期間計算 cell recall 的門檻，和推論候選 threshold 分開，因此保持原值。

### 1.14 Stage 1 每 epoch 候選效率與 checkpoint 選擇

`stage1_train.py` 現在每個 epoch 都會輸出 cell recall、Stage 1 GT crop coverage recall 和平均候選數，落實組員第一項建議：挑模型時同時看目標覆蓋與候選成本。候選效率指標使用固定的 validation split，以及候選參數 `proposal_threshold=0.05`、`proposal_min_distance=1.0`、`max_proposals=75`。

老師給的任務原則是山區搜救要優先維持很高的 Recall，寧可接受較多候選與較慢的 Stage 2，也不要為了省計算而漏掉人。因此目前的模型規則是先要求 validation GT crop coverage 達到至少 99%，再於達標 epoch 中選平均候選數最少者；候選數相同時選 coverage 較高者。若沒有 epoch 達到 99%，則先選 coverage 最高者，再以候選數較少者決勝。99% 是專案目前採用的暫定操作門檻，不是老師指定的數字，可用 `--min-val-gt-coverage` 調整。候選數只在維持高覆蓋的前提下作效率取捨，不能凌駕 Recall。

訓練期間的 `test_cell_recall` 僅作最後輸出，不參與 checkpoint 選擇；模型選擇使用 validation，test 不應用來挑 epoch 或調參。因既有 500 張 test 已被多次用於比較，相關結果只能作開發診斷，正式泛化結論仍需要新的未參與調參資料。

本次 `exp04_valselect.pt` 的驗證輸出為 best epoch 38、cell recall@0.05=`0.9775`、GT coverage `510/515=0.9903`、平均候選 `70.10`，達到目前 99% 門檻。使用相同 validation 與 `.05 / 1.0 / 75` 候選設定比較 `exp03_fp32.pt`，其 cell recall@0.05=`0.9921`、coverage `511/515=0.9922`、平均候選 `73.01`。這顯示 exp04 以少約 2.91 個候選換得略低的 cell recall 與 crop coverage；實際 checkpoint 是否較適合，還須依搜救任務的 Recall 優先程度和完整 cascade 結果判斷，不能只看候選數。

新的 Stage 1 實驗應使用不同輸出檔名，避免覆寫既有 checkpoint：

```bash
python stage1_train.py --data data/dataset_stages --out runs/stage1/exp04_valselect.pt --proposal-threshold 0.05 --proposal-min-distance 1.0 --max-proposals 75 --min-val-gt-coverage 0.99
```

### 1.15 高 Recall 候選設定接上 Stage 2 的結果

以固定候選設定 `.05 / 1.0 / 75` 在 500 張原始測試影像比較 Stage 1 checkpoint，Stage 2 固定使用 `exp02_hardneg.pt`：

| Stage 1 | TP | FP | FN | Precision | Recall | F1 | Stage 1 GT coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| exp03_fp32 | 765 | 675 | 64 | 0.5312 | 0.9228 | 0.6743 | 820/829 (0.9891) |
| exp04_valselect | 765 | 696 | 64 | 0.5236 | 0.9228 | 0.6681 | 820/829 (0.9891) |

兩個 checkpoint 的 cascade TP、FN 和 Recall 相同；exp03_fp32 少 21 個 FP，F1 也較高。以目前資料而言，exp04 在 validation 上少提出一些候選，但沒有因此改善這次完整 cascade 指標。此 500 張 test 已參與多輪開發比較，不能視為未碰觸的最終 holdout。

另以 `exp03_fp32.pt` 搭配 Stage 2 `exp03_hardneg_highrecall.pt` 評估相同原圖流程，結果為 TP=755、FP=925、FN=74、Precision=0.4494、Recall=0.9107、F1=0.6018，空景誤報影像為 99 張。相較 Stage 2 `exp02_hardneg.pt` 的 TP=765、FP=675、FN=64、Recall=0.9228，這次高 Recall 專用 hard-negative 實驗並未改善 cascade，且漏人與誤報都增加；目前不應僅憑 Stage 2 crop-level 分數認定它更好。

<a id="distillation-exp02"></a>

## 2. ImageNet 微調與知識蒸餾（Distillation exp02）

### 2.1 實驗設計

固定 Stage 1 和候選設定，替換 Stage 2。**評估蒸餾效益時比較兩個 ResNet-18**，ResNet-50 提供教師預測與效能參考。操作步驟與權重檔名見 [README.md 第 4 節](README.md)。

| Stage 2 | ImageNet 初始權重 | 參數量 | 最佳 epoch | 裁切圖驗證 F1 |
|---|---|---:|---:|---:|
| ResNet-50 教師 | ImageNet-1K V2 | 23,512,130 | 9 | 99.95% |
| ResNet-18 一般微調（CE） | ImageNet-1K V1 | 11,177,538 | 17 | 99.84% |
| ResNet-18 蒸餾（KD） | ImageNet-1K V1 | 11,177,538 | 5 | 99.73% |

- **資料隔離**　從 3,000 張訓練來源中排除 Stage 1 預留的 300 張及對應裁切圖。其餘來源按影像分組，2,430 張用於訓練（19,290 個裁切樣本），270 張用於內部驗證（2,156 個裁切樣本）。這 300 張預留影像和下方的 500 張原圖評估集分開計算。
- **訓練**　FP32、AdamW、餘弦退火、30 epochs、batch size 32、初始學習率 0.0001、seed 42。依內部驗證 F1 選出各自的最佳權重。KD 另需教師前向運算，兩組學生的訓練輪數相同。
- **蒸餾**　教師完成任務微調與品質驗證後，在 KD 訓練期間保持評估模式並凍結權重。學生損失為 `L = (1 − α) L_CE + α T² KL(p_T(T) ‖ p_S(T))`，其中 α = 0.5、T = 3。加權交叉熵學習真實標籤，KL 項學習教師的類別機率。
- **公平比較**　已核對兩個學生的模型架構、預訓練來源、初始權重 SHA-256、資料清單雜湊、驗證來源、總輪數、批次大小、學習率、種子及前處理，10 項均一致。相較教師，兩個學生的參數量均少約 52.46%。此差異來自模型架構，蒸餾沒有改變 ResNet-18 的參數量。

### 2.2 完整兩階段偵測結果

使用 500 張 1920×1080 原圖，共 829 個人員標註，其中 148 張無人。Stage 1 固定使用 `exp03_fp32.pt`，候選閾值 0.05、最小間距 1.0 格、每張最多 75 框。三組的 Stage 1 覆蓋均為 820/829（98.91%）。Stage 2 人員閾值固定為 0.5。

原圖上的 96×96 候選框涵蓋真實標註框的中心點才可配對，採最大一對一配對。未配對的預測框計為 FP，可能包含背景誤判或同一人附近的重複框。

| 模型 | TP | FP | FN | Recall | Precision | F1 | 有誤報的無人影像 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 教師 | 784 | 766 | 45 | 94.57% | **50.58%** | **65.91%** | 41 / 148 |
| CE | 806 | 1,107 | 23 | 97.23% | 42.13% | 58.79% | 66 / 148 |
| KD | **809** | 1,460 | **20** | **97.59%** | 35.65% | 52.23% | 87 / 148 |

| 離地高度 AGL | 影像數 | 教師 Recall | CE Recall | KD Recall | KD 相對 CE |
|---|---:|---:|---:|---:|---:|
| ≤ 40 m | 37 | 96.83% | 98.41% | 98.41% | 持平 |
| > 40 至 80 m | 221 | 97.27% | 99.70% | 99.09% | −0.61 個百分點 |
| > 80 m | 242 | 92.20% | 95.18% | 96.33% | +1.15 個百分點 |

各高度的 Recall 以該組人員標註總數為分母。伺服器原始逐張結果存於 `runs/distillation_exp02/` 下的 `cascade_teacher_imagenet.csv`、`cascade_ce_imagenet.csv` 和 `cascade_kd_imagenet.csv`。

### 2.3 結論與限制

- **搜救召回率**　KD 相較 CE 淨少漏 3 人次，Recall 提高 0.36 個百分點。改善集中在 80 公尺以上，中空則略降。
- **誤報負擔**　KD 多出 353 個誤報框（+31.89%），平均每張從 2.21 增至 2.92 個。Precision 下降 6.48 個百分點，F1 下降 6.56 個百分點。裁切圖 F1 無法單獨代表完整系統表現。
- **交付**　已完成教師微調、凍結教師、學生訓練與原圖比較。保留 CE 與 KD 兩組權重供後續量化比較。TensorRT、INT8、實機速度與部署品質尚未在本實驗驗證。
- **適用範圍**　這次只有一個隨機種子，且 500 張測試影像已多次用於開發比較。結果僅反映本次固定閾值下的表現，尚無法確認小幅召回差距能否在獨立資料上重現。
