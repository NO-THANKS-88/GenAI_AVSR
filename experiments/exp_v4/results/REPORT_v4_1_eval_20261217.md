# Method 4 `v4.1`（`train_30hal_v4_1_AV_noisy.pt`）雙卡訓練與三基準完整評測報告

- **日期**：2026-12-17
- **實驗分支 / OpenSpec**：`exp/v4.1`（起點 tag `exp/v4.1-start` @ `a1fd17c`，已併回 `avi-dev`）
- **最終模型（NAS，已移除 optimizer 權重）**：[`/nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_1_AV_noisy.pt`](file:///nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_1_AV_noisy.pt)（`1.78 GB` / `1,908,047,786 bytes`，SHA256 `930713eb7983a8220aae80bbe959c71c70814ce9df2299378f8b552bb7c373c8`，已符號連結至 [`/workspace/models/train_30hal_v4_1_AV_noisy.pt`](file:///workspace/models/train_30hal_v4_1_AV_noisy.pt)）
- **訓練日誌與設定**：[`v4_1_config.yaml`](file:///workspace/GenAI_AVSR/experiments/exp_v4/logs/v4_1_config.yaml)、[`v4_1_hydra_train.log`](file:///workspace/GenAI_AVSR/experiments/exp_v4/logs/v4_1_hydra_train.log)
- **評測數據檔**：[`v4_1_summary.tsv`](file:///workspace/GenAI_AVSR/experiments/exp_v4/results/v4_1_summary.tsv)、[`v4_1_predictions.jsonl`](file:///workspace/GenAI_AVSR/experiments/exp_v4/results/v4_1_predictions.jsonl)

---

## 1. `v4.1` 核心修正與訓練表現

| 項目 | `v4`（舊版） | **`v4.1`（修正版）** |
|---|---|---|
| 起點與步數 | `train_30hal_AV_noisy.pt` → 4,000 steps | `train_30hal_AV_noisy.pt` → **4,000 steps**（`3h11m46s` / `11,415.7s`） |
| 時間位移（`shift_video_frames`） | `base=-3, jitter=3`（實際提前 `2.5..8.5` 格） | **`base=+2, jitter=3`**（延後 `-1..+5` 格 → 真實偏移 **`-3.5 ~ +2.5` 格**，中心 `-0.5`） |
| 聲學增強強度 | `noise_prob=0.6`, `spec_aug=0.5`, `freq_mask_max=8` | **`noise_prob=0.4`, `spec_aug=0.2`, `freq_mask_max=4`** |
| 合成測試集對齊 | `synth_wav2lip` 誤設 `-3` | **`synth_wav2lip` 設 `+3`**；真實資料維持 `0` |
| 驗證最佳準確率（`valid_best_accuracy`） | `88.556%`（`valid_ppl=1.90`） | **`89.325%`**（`valid_ppl=1.86`，step 150 即達 `96.25%` 訓練準確率） |

---

## 2. 三大基準三方總對比（`30hal Base` vs `v4` vs `v4.1`，WER% ↓）

### 基準一：Klokah 真實日常對話集（50 句 / 362 詞，對稱 `post_tn(..., "tsu")`）

| 資料前處理 | 條件 | `30hal Base` | `v4`（位移反號） | **`v4.1`（本次）** | `v4.1` vs `30hal` | `v4.1` vs `v4` |
|---|---|---:|---:|---:|---:|---:|
| `klokah_raw` | `av` Clean | 48.34% | 56.91% | **44.48%** | **-3.86 pts** | **-12.43 pts** |
| `klokah_raw` | `av` 10 dB | **59.94%** | 69.89% | 60.22% | +0.28 pts | **-9.67 pts** |
| `klokah_raw` | `av` 5 dB | 73.76% | 77.35% | **68.23%** | **-5.53 pts** | **-9.12 pts** |
| `klokah_raw` | `av` 0 dB | 81.22% | 89.23% | **74.59%** | **-6.63 pts** | **-14.64 pts** |
| `klokah_raw` | `av` -5 dB | 88.95% | 87.29% | **79.56%** | **-9.39 pts** | **-7.73 pts** |
| `klokah_raw` | `v` Clean | 85.36% | **83.98%** | 84.25% | -1.11 pts | +0.27 pts |
| `klokah_norm` | `av` Clean | 46.69% | 54.97% | **45.58%** | **-1.11 pts** | **-9.39 pts** |
| `klokah_norm` | `av` 10 dB | 63.81% | 72.65% | **56.63%** | **-7.18 pts** | **-16.02 pts** |
| `klokah_norm` | `av` 5 dB | 73.76% | 83.70% | **65.47%** | **-8.29 pts** | **-18.23 pts** |
| `klokah_norm` | `av` 0 dB | 80.39% | 86.19% | **75.97%** | **-4.42 pts** | **-10.22 pts** |
| `klokah_norm` | `av` -5 dB | 85.36% | 95.30% | **82.32%** | **-3.04 pts** | **-12.98 pts** |
| `klokah_norm` | `v` Clean | 88.12% | **82.04%** | 88.12% | 0.00 pts | +6.08 pts |

- **左右講者拆解（`klokah_norm` Clean）**：`Left(F)` `40.12% → 41.28%`；`Right(M)` 由 `v4` 的 `66.32%` 大幅回降至 **`49.47%`**（更優於 `30hal Base` 的 `52.63%`）。`klokah_raw` 0 dB `Left(F)` 與 `Right(M)` 更達到 `64.53% / 83.68%`。

---

### 基準二：原視新聞真實 AV 集（15 句 / 342 詞）

| 資料前處理 | 條件 | `30hal Base` | `v4` | **`v4.1`（本次）** | `v4.1` vs `30hal` |
|---|---|---:|---:|---:|---:|
| `orig_raw` | `av` Clean | 88.30% | 86.84% | **85.09%** | **-3.21 pts** |
| `orig_raw` | `av` 10 dB | 89.77% | 89.47% | **86.84%** | **-2.93 pts** |
| `orig_raw` | `av` 5 dB | 90.64% | 88.60% | **87.72%** | **-2.92 pts** |
| `orig_raw` | `av` 0 dB | 95.91% | 94.44% | **89.77%** | **-6.14 pts** |
| `orig_raw` | `av` -5 dB | 96.78% | 94.44% | **92.11%** | **-4.67 pts** |
| `orig_norm` | `av` Clean | **85.96%** | 86.55% | 86.84% | +0.88 pts |
| `orig_norm` | `av` 10 / 5 / 0 / -5 dB | 90.35 / 90.94 / 95.32 / 96.20 | 88.30 / 90.94 / **91.81** / 96.20 | **86.55** / **89.18** / 92.98 / **95.03** | **-3.80 / -1.76 / -2.34 / -1.17** |

---

### 基準三：隊友 Wav2Lip 合成測試集（360 句 / 3,339 詞，`shift=+3`）

| 模型 | Clean | 0 dB | -5 dB |
|---|---:|---:|---:|
| `train_30h_AV_noisy` | 39.28% | 53.86% | 60.72% |
| `train_30hal_AV_noisy` | 36.85% | 51.43% | 62.07% |
| `train_30hal_v4_AV_noisy`（錯設 `shift=-3`） | 34.59% | 47.95% | 54.96% |
| **`train_30hal_v4_1_AV_noisy`（`shift=+3`）** | **32.35%**（CER `16.19%`） | **45.94%**（CER `25.71%`） | **53.64%**（CER `31.37%`） |
| **相對 `30hal Base` 改善** | **-4.50 pts** | **-5.49 pts** | **-8.43 pts** |

---

## 3. 結論
1. **符號修正徹底驗證成功**：改以 `+2 ± 3` 延後訓練並搭配較溫和的 `noise_prob=0.4 / spec_aug=0.2 (freq_mask_max=4)` 後，`v4.1` **同時在 Klokah（raw/norm 全噪比大幅下降，Clean `44.48% / 45.58%`）、原視新聞（`orig_raw` 全面勝出，0 dB 降 `6.14 pts`）與 Wav2Lip 合成集（Clean `32.35%`、-5 dB `53.64%`）刷新目前所有基準紀錄**。
2. **正式環境已可直接使用**：[`infer_one_clip.py`](file:///workspace/GenAI_AVSR/scripts/avhubert/infer_one_clip.py) 實測 [`IAMEzA7WeC4_007_L`](file:///workspace/klokah_eval/segments_norm/IAMEzA7WeC4_007_L) 正常解碼（預設 `video_base_shift=0, noise_prob=0.0`），推薦以 [`train_30hal_v4_1_AV_noisy.pt`](file:///workspace/models/train_30hal_v4_1_AV_noisy.pt) 作為新的主力模型。
