# Stage 1 / Stage 2 改善實驗

這份流程保留 `exp01.pt`，另存一組實驗 checkpoint：Stage 1 使用鄰格擴張標籤增加候選位置覆蓋；Stage 2 使用 Stage 1 在訓練影像上誤判的背景 crop 作為 hard negatives。

## 1. 傳更新的程式到 server

在本機 WSL 的 UASR 專案根目錄執行。將 `<server-IP>` 換成你目前能成功 SSH 的 IP：

```bash
scp stage1_train.py stage2_train.py evaluate_cascade_raw.py mine_stage2_hard_negatives.py n26150875@<server-IP>:~/UASR/
```

## 2. Stage 1：訓練更寬的候選熱圖

在 server 執行：

```bash
cd ~/UASR
source ~/venvs/uasr/bin/activate
python stage1_train.py --data data/dataset_stages --out runs/stage1/exp02_dilated.pt --target-dilation-cells 1
```

`--target-dilation-cells 1` 只擴張訓練標籤一格；驗證與 test 標籤不擴張。模型會用原本的驗證標籤挑 checkpoint。這是實驗版本，原本 `runs/stage1/exp01.pt` 不會被覆寫。

## 3. 挖掘 Stage 2 難負樣本

使用 Stage 1 的新 checkpoint，在 Stage 1 的 **train** 影像上找出模型容易判成人、但不與任何 GT 人物框相交的候選 crop：

```bash
python mine_stage2_hard_negatives.py --data data/dataset_stages --stage1 runs/stage1/exp02_dilated.pt --stage2 runs/stage2/exp01.pt --out data/mined_stage2_hard_negatives/exp02 --stage1-threshold 0.10 --proposal-min-distance 1.0 --max-proposals 100 --mine-threshold 0.10 --max-per-image 8
```

程式會建立 `data/mined_stage2_hard_negatives/exp02/`，並輸出 `manifest.csv`。每張訓練圖最多保留 8 個目前 Stage 2 分數至少 0.10 的背景 crop；任何與 GT 人框有重疊的 crop 都會排除。

## 4. Stage 2：加入難負樣本重新訓練

```bash
python stage2_train.py --data data/dataset_stages --extra-not-person data/mined_stage2_hard_negatives/exp02 --out runs/stage2/exp02_hardneg.pt
```

`exp01.pt` 保留不動。訓練和驗證資料會納入新增背景 crop；test split 不會納入 mined crop。

## 5. 用相同候選設定比較完整原圖流程

raw ZIP 路徑沿用你目前的檔案位置。先跑原本模型作為新版 evaluator 的基準：

```bash
python evaluate_cascade_raw.py --data data/dataset_stages --raw-zip "incoming/偏遠地區無人機搜救之人員偵測/sar_test_raw.zip" --stage1 runs/stage1/exp01.pt --stage2 runs/stage2/exp01.pt --out runs/improvements/exp01_baseline.csv
```

再以相同的新候選設定跑「只換 Stage 1」：

```bash
python evaluate_cascade_raw.py --data data/dataset_stages --raw-zip "incoming/偏遠地區無人機搜救之人員偵測/sar_test_raw.zip" --stage1 runs/stage1/exp02_dilated.pt --stage2 runs/stage2/exp01.pt --stage1-threshold 0.10 --proposal-min-distance 1.0 --max-proposals 100 --person-threshold 0.5 --out runs/improvements/exp02_stage1_only.csv
```

最後換成新的 Stage 2，其他設定維持相同：

```bash
python evaluate_cascade_raw.py --data data/dataset_stages --raw-zip "incoming/偏遠地區無人機搜救之人員偵測/sar_test_raw.zip" --stage1 runs/stage1/exp02_dilated.pt --stage2 runs/stage2/exp02_hardneg.pt --stage1-threshold 0.10 --proposal-min-distance 1.0 --max-proposals 100 --person-threshold 0.5 --out runs/improvements/exp02_full.csv
```

每次輸出都會列出 `stage1_gt_coverage_recall`、cascade precision/recall/F1 和空影像誤報數。CSV 也會記錄每張圖被 Stage 1 候選 crop 覆蓋的 GT 數量。

## 判讀結果

- `stage1_gt_coverage_recall` 上升：更多 GT 中心落入至少一個 Stage 1 候選 crop。
- Stage 1 coverage 上升但 cascade recall 沒上升：增加的候選仍被 Stage 2 判成背景，或誤報/重疊候選抵銷了收益。
- Stage 2 新版在同一 Stage 1 設定下 FP 減少、precision 上升，且 recall 沒有大幅下降：hard-negative 訓練有幫助。
- `max-proposals=100` 會增加推論時間和 Stage 2 計算量；若 proposal coverage 已足夠，可再降低上限。

這 500 張原圖已經用於先前的錯誤分析，因此新版數字適合作為目前實驗比較；若要報告最終泛化成績，應另外保留未參與調參的新 holdout test set。
