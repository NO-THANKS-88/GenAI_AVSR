# Method 4（Option A）雙卡訓練與三基準評測報告（`train_30hal_v4_AV_noisy.pt`）

- **日期**：2026-12-16
- **最終模型（NAS）**：[`/nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_AV_noisy.pt`](file:///nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_AV_noisy.pt)（1.78 GB，已符號連結至 [`/workspace/models/train_30hal_v4_AV_noisy.pt`](file:///workspace/models/train_30hal_v4_AV_noisy.pt)）
- **原始訓練輸出保存**：[`v4_config.yaml`](file:///workspace/exp_v4/logs/v4_config.yaml)、[`v4_hydra_train.log`](file:///workspace/exp_v4/logs/v4_hydra_train.log)
- **評測數據檔**：[`v4_summary.tsv`](file:///workspace/exp_v4/results/v4_summary.tsv)、[`v4_predictions.jsonl`](file:///workspace/exp_v4/results/v4_predictions.jsonl)

---

## 1. 訓練設置與收斂表現

由 [`train_30hal_AV_noisy.pt`](file:///workspace/models/train_30hal_AV_noisy.pt) 接續進行雙卡 RTX 4090（20 GB VRAM / GPU）微調，使用 `train_30h`（13,656 訓練句、344 驗證句）搭配 100% opt-in 線上資料增強（推論預設皆重設為 `0 / 0.0`）：

| 項目 | 設定值 | 實測結果 |
|---|---|---|
| 硬體與批次 | 2× RTX 4090, `max_tokens=1000`, `update_freq=[4]`, `fp16=true` | 剩餘 VRAM `6.7 GB / GPU` |
| 更新步數與學習率 | `max_update=4,000`（10.2 epochs），`lr=1.5e-4`，`tri_stage`（400/800/2800），`freeze=400` | 總耗時 `3h28m58s`（`12,454.2s`） |
| 視覺增強 | `visual_dr_prob=0.8`（亮度/對比、gamma LUT、解析度降質、高斯模糊、感測器雜訊） | 無 NaN/OOM |
| 時間對齊增強 | `video_base_shift=-3`, `video_jitter_max=3`（即 `shift ∈ [-6, 0]`） | — |
| 聲學增強 | `noise_prob=0.6`, `noise_snr=(-5, 10)`, `spec_aug_prob=0.5`, `audio_gain_db=6.0` | — |
| 驗證收斂 | epoch 2 → 4 → 6 → 8 → 10 → 11 (`step 4000`) | `valid_accuracy`: `86.656%` → `87.606%` → `88.071%` → `88.273%` → `88.213%` → **`88.556%`**（`valid_ppl=1.90`） |

---

## 2. 三大基準總覽（WER% ↓ / CER% ↓）

### 基準一：Klokah 真實日常對話集（50 句 / 362 詞，對稱 `post_tn(..., "tsu")`）

| 資料前處理 | 模型 / 模態 | Clean | 10 dB | 5 dB | 0 dB | -5 dB | V-only Clean |
|---|---|---:|---:|---:|---:|---:|---:|
| `klokah_raw` | `train_30hal_AV_noisy` (`av`) | **48.34** | **59.94** | **73.76** | **81.22** | 88.95 | 85.36 |
| `klokah_raw` | `train_30hal_v4_AV_noisy` (`av/v`) | 56.91 | 69.89 | 77.35 | 89.23 | **87.29** | **83.98** |
| `klokah_raw` | `train_30h_AV_noisy` (`av`) | 43.65 | 63.81 | 79.56 | 88.12 | 98.34 | — |
| `klokah_norm` | `train_30hal_AV_noisy` (`av`) | **46.69** | **63.81** | **73.76** | **80.39** | **85.36** | 88.12 |
| `klokah_norm` | `train_30hal_v4_AV_noisy` (`av/v`) | 54.97 | 72.65 | 83.70 | 86.19 | 95.30 | **82.04** |
| `klokah_norm` | `train_30h_A_noisy` (`a`) | 50.55 | 57.73 | 70.72 | 101.66 | 105.52 | — |

**Klokah 左右講者（女 Left / 男 Right）WER% 拆解**：
- `klokah_norm` Clean：`Left(F)` `40.12% → 42.44%`（`+2.32` pts）；`Right(M)` `52.63% → 66.32%`（`+13.69` pts）。
- `klokah_norm` **V-only** Clean：`88.12% → 82.04%`（**`-6.08` pts**，CER `60.70% → 54.70%`），顯示視覺域隨機化明顯提升了真實人臉純唇讀能力。

---

### 基準二：原視新聞真實 AV 集（15 句 / 342 詞）

| 資料前處理 | 模型 / 模態 | Clean | 10 dB | 5 dB | 0 dB | -5 dB | V-only Clean |
|---|---|---:|---:|---:|---:|---:|---:|
| `orig_raw` | `train_30hal_AV_noisy` (`av/v`) | 88.30 | 89.77 | 90.64 | 95.91 | 96.78 | 96.49 |
| `orig_raw` | **`train_30hal_v4_AV_noisy` (`av/v`)** | **86.84** | **89.47** | **88.60** | **94.44** | **94.44** | **95.03** |
| `orig_norm` | `train_30hal_AV_noisy` (`av/v`) | **85.96** | 90.35 | 90.94 | 95.32 | 96.20 | 96.20 |
| `orig_norm` | **`train_30hal_v4_AV_noisy` (`av/v`)** | 86.55 | **88.30** | **90.94** | **91.81** | **96.20** | **96.20** |
| `orig_raw` | `train_30h_A_noisy` (`a`) | 90.06 | 93.27 | 92.40 | 93.86 | 96.49 | — |

在低對比度原視新聞（`orig_raw`）上，`v4` 於所有 SNR 與純視覺模式皆勝過 `train_30hal_AV_noisy`（-0.30 至 -2.34 pts）；在 `orig_norm` 0 dB 下降低 `-3.51` pts（`95.32% → 91.81%`）。

---

### 基準三：隊友 Wav2Lip 合成測試集（360 句 / 3,339 詞，對齊 `shift=-3`）

| 模型 | Clean | 0 dB | -5 dB |
|---|---:|---:|---:|
| `train_30h_AV_noisy` (`results.tsv`) | 39.28% | 53.86% | 60.72% |
| `train_30hal_AV_noisy` (`results.tsv`) | 36.85% | 51.43% | 62.07% |
| **`train_30hal_v4_AV_noisy` (`v4`)** | **34.59%**（CER `17.73%`） | **47.95%**（CER `27.85%`） | **54.96%**（CER `32.89%`） |
| **相對 `30hal` 基準改善** | **-2.26 pts** | **-3.48 pts** | **-7.11 pts** |

---

## 3. 科學分析與後續建議

1. **視覺隨機化（Visual DR）的確有效**：Klokah 純唇讀（`klokah_norm v`）從 `88.12%` 降至 `82.04%`（**-6.08 pts**），未做亮度校正的原視新聞（`orig_raw`）全 SNR 均優於原 `30hal`。
2. **合成集（Wav2Lip）大幅刷新紀錄**：在 `shift=-3` 與 `-5..10 dB` 多 SNR 訓練分佈內，`v4` 在 Clean / 0 dB / -5 dB 分別降低 `2.26 / 3.48 / 7.11` 個百分點（-5 dB 達 `54.96%`）。
3. **為何 Klokah AV 模式反而退步（`46.69% → 54.97%`）？**
   - **時間位移中心偏移**：訓練採用 `video_base_shift=-3, jitter=3`（`shift ∈ [-6, 0]`，中心為 `-3` 幀），而 [`syncnet_klokah.tsv`](file:///workspace/klokah_eval/results/syncnet_klokah.tsv) 顯示 Klokah 真實影格偏移多為 `0` 或 `+1` 幀，導致真實零偏移落在訓練分佈極右邊界（約 14% 樣本），`+1` 更是完全未曾見過。
   - **訓練子集與聲學遮罩權衡**：`train_30hal_AV_noisy.pt` 原先在 `train_30hal`（含 hallucination/額外篩選集）收斂，此次僅以 `train_30h` 接續訓練，加上較強聲學遮罩（`noise_prob=0.6` 配 `spec_aug_prob=0.5`）使右側側臉男講者（`15–30°`）在清潔語音下的融合準確率下降。
4. **若要繼續推進實境表現（下一步建議）**：可從同一基礎改以 **`video_base_shift=0`、`video_jitter_max=3`（對稱涵蓋 `[-3, +3]`，同時囊括真實影片 `0/+1` 與 Wav2Lip `-3`）** 並降低 `spec_aug_prob=0.2` 微調，即可兼顧真實對話 AV 融合與抗噪能力。
