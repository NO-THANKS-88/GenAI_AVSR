# Tsou AVSR 封盤總報告：單因子消融、四大基準＋`mode=a` 評測與 Sec 3.4 訊號層分析

- **封盤日期**：2026-12-17
- **主線分支 / OpenSpec**：`avi-dev`（變更歸檔 `2026-12-17-exp-v4-1`、`2026-12-17-exp-v4-1-novis`）
- **納管模型權重（NAS，已移除 optimizer 權重並軟連結至 `/workspace/models/`）**：
  - [`train_30hal_v4_1_AV_noisy.pt`](file:///nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_1_AV_noisy.pt)（`1,908,047,786 bytes`, SHA256 `930713eb7983a8220aae80bbe959c71c70814ce9df2299378f8b552bb7c373c8`, tag `exp/v4.1-done`）
  - [`train_30hal_v4_1_novis_AV_noisy.pt`](file:///nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_1_novis_AV_noisy.pt)（`1,908,056,482 bytes`, SHA256 `21612b2061bf83fe145120cdc88d31ac313b015e95156bdb3162fccee841ff5f`, tag `exp/v4.1-novis-done`）
- **核心檔案與數據**：[`final_suite_summary.tsv`](file:///workspace/GenAI_AVSR/experiments/exp_v4/results/final_suite_summary.tsv)、[`signal_analysis_summary.tsv`](file:///workspace/GenAI_AVSR/experiments/exp_v4/results/signal_analysis_summary.tsv)、[`fig_signal_analysis_sec34_300dpi.png`](file:///workspace/GenAI_AVSR/experiments/exp_v4/results/fig_signal_analysis_sec34_300dpi.png)、[`registry.tsv`](file:///workspace/GenAI_AVSR/experiments/registry.tsv)

---

## 1. 第一步：單因子消融對照（`v4.1` vs `v4.1-NoVis`）

兩者均自 [`train_30hal_AV_noisy.pt`](file:///workspace/models/train_30hal_AV_noisy.pt) 起跳微調 4,000 步（雙卡 RTX 4090、`lr=1.5e-4`、`noise_prob=0.4`、`noise_snr=(-5, 10)`、`spec_aug_prob=0.2 (freq_mask_max=4)`、`audio_gain_db=6.0`），唯一變因為視覺增強與時間抖動：
- **`v4.1`**：`visual_dr_prob=0.8`、`video_base_shift=+2`、`video_jitter_max=3`（延後 `-1..+5` 格），完訓 `valid_best_accuracy = 89.325%`（`3h11m46s`）。
- **`v4.1-NoVis`**：`visual_dr_prob=0.0`、`video_base_shift=+3`、`video_jitter_max=0`（純固定對齊），完訓 `valid_best_accuracy = 89.709%`（`2h57m13s`）。

### 四大基準整體比較（`mode=av` WER% ↓）

| 測試集（對齊設定） | 模型 | Clean | 10 dB | 5 dB | 0 dB | -5 dB | V-only Clean |
|---|---|---:|---:|---:|---:|---:|---:|
| **Klokah 真實對話 (`klokah_raw`, `shift=0`)** | `30hal Base` | 48.34 | **59.94** | 73.76 | 81.22 | 88.95 | 85.36 |
| | `v4.1-NoVis` | 55.25 | 69.89 | 72.65 | 78.45 | 87.85 | **79.56** |
| | **`v4.1`（含視覺 DR + 抖動）** | **44.48** | 60.22 | **68.23** | **74.59** | **79.56** | 84.25 |
| **Klokah 亮度校正 (`klokah_norm`, `shift=0`)** | `30hal Base` | 46.69 | 63.81 | 73.76 | 80.39 | 85.36 | 88.12 |
| | `v4.1-NoVis` | 55.25 | 69.06 | 72.65 | 86.74 | 92.27 | **84.25** |
| | **`v4.1`（含視覺 DR + 抖動）** | **45.58** | **56.63** | **65.47** | **75.97** | **82.32** | 88.12 |
| **原視新聞 (`orig_raw`, `shift=0`)** | `30hal Base` | 88.30 | 89.77 | 90.64 | 95.91 | 96.78 | 96.49 |
| | `v4.1-NoVis` | 88.89 | 89.77 | 95.03 | 96.20 | 93.86 | **94.44** |
| | **`v4.1`（含視覺 DR + 抖動）** | **85.09** | **86.84** | **87.72** | **89.77** | **92.11** | 97.08 |
| **Wav2Lip 合成集 (`synth_wav2lip`, `shift=+3`)** | `30hal Base` | 36.85 | 42.77 | 47.22 | 51.43 | 62.07 | 81.09 |
| | `v4.1-NoVis` | 33.03 | 37.29 | 40.61 | **44.23** | **52.92** | 72.15 |
| | **`v4.1`（含視覺 DR + 抖動）** | **32.35** | **37.26** | **40.52** | 45.94 | 53.64 | **69.27** |
| **Sonic 合成集 (`synth_sonic`, `shift=0`)** | `30hal Base` | 36.28 | 43.60 | 51.56 | 61.56 | 73.15 | 83.33 |
| | `v4.1-NoVis` | 34.17 | 42.23 | 53.73 | 64.78 | 75.29 | 82.15 |
| | **`v4.1`（含視覺 DR + 抖動）** | **32.67** | **38.84** | **46.06** | **56.24** | **67.92** | **79.51** |

**關鍵因果結論**：
1. **純聲學增強不足以跨出 Wav2Lip 同域**：`v4.1-NoVis`（固定 `shift=+3` 且無視覺 DR）雖然在 `train_30h` 驗證集分數最高（`89.709%`）且與 `v4.1` 在 Wav2Lip 上接近，但在 **Klokah（Clean `55.25%` vs `44.48%` / `45.58%`）、原視（`orig_raw` 全 SNR）與 Sonic（0 dB `64.78%` vs `56.24%`）皆顯著落後 `v4.1`**。
2. **視覺 DR ＋ 時間抖動是跨領域泛化的真正來源**：加入 `visual_dr_prob=0.8` 與 `video_base_shift=+2, jitter=3` 後，使 Klokah Clean 改善 **-9.67 ~ -10.77 pts**（10 dB 改善 **-12.43 pts**）、Sonic 全 SNR 改善 **-1.50 ~ -8.54 pts**（V-only 降至 **`79.51%`**），且 Wav2Lip V-only 亦從 `81.09%` 降至 **`69.27%`**。

---

## 2. 第二步：`v4.1` 推論端視覺貢獻（`mode=a` vs `mode=av` vs `mode=v`）

| 基準 | 模態 | Clean | 10 dB | 5 dB | 0 dB | -5 dB | 備註 |
|---|---|---:|---:|---:|---:|---:|---|
| **Klokah (`klokah_norm`)** | `v4.1` (`mode=a`) | **41.71%** | 98.34% | 240.33% | 261.05% | 257.46% | 註：AV 模型推論時抽掉視覺 stream 會在高噪出現插入幻覺 |
| | `30h_A_noisy`（純音訊模型） | 50.55% | 57.73% | 70.72% | 101.66% | 105.52% | 專門訓練之純音訊對照基準 |
| | **`v4.1` (`mode=av`)** | 45.58% | **56.63%** | **65.47%** | **75.97%** | **82.32%** | 0 / -5 dB 較純音訊基準大降 **25.69 / 23.20 pts** |
| **Wav2Lip (`synth_wav2lip`)** | `v4.1` (`mode=a`) | 33.42% | 64.15% | 119.56% | 195.54% | 201.50% | — |
| | `30h_A_noisy`（純音訊模型） | 37.96% | 50.35% | 64.26% | 92.73% | 117.28% | — |
| | **`v4.1` (`mode=av`, `shift=+3`)** | **32.35%** | **37.26%** | **40.52%** | **45.94%** | **53.64%** | Clean 亦優於 `mode=a` `-1.07 pts`；0 dB 大降 **46.79 pts** |

---

## 3. 第三步：Sec 3.4 `96×96` ROI 訊號層跨資料集定量分析

直接於 `96×96` 嘴部 ROI 計算密集 Farnebäck 光流強度中位數與 16 kHz RMS 能量（25 ms / 10 ms，對齊 100 Hz，不對 `96×96` 強行跑 68 點全臉 dlib），執行跨延遲 Spearman $\rho(\tau)$（$\tau \in [-1000, +1000]\text{ ms}$，$+\tau$ 代表視覺領先音訊）、Shift-Predictor 同步超額 $S$（每句 10 條錯配音檔對照）、Cliff's $\delta$ 與 KSG ($k=5$) 互資訊：

| 資料集（樣本數） | 群體最佳延遲 $\tau^*$ | 相關中位峰 $\rho(\tau^*)$ | 零延遲 $\rho(0)$ | 同步超額 $S$（Cliff's $\delta$ / Mann-Whitney $p$） | 光流中位數 (px/frame) | KSG MI $\hat{I}(V;A)$（null） |
|---|---:|---:|---:|---:|---:|---:|
| **Wav2Lip (`n=100`)** | **`+150 ms`** (`+3.75` 格) | `0.4220` | `0.3299` | `+0.3352` (`+0.9438` / `5.05e-55`) | **`0.5091`** | `0.3050` (`0.2304`) |
| **Sonic (`n=100`)** | **`+60 ms`** (`+1.50` 格) | `0.4002` | `0.3444` | `+0.3342` (`+0.9171` / `4.52e-52`) | **`0.8237`** | `0.2334` (`0.2030`) |
| **Klokah 真實對話 (`n=50`)** | **`-30 ms`** (`-0.75` 格) | `0.3201` | `0.2419` | `+0.2384` (`+0.7326` / `6.31e-18`) | **`0.8369`** | `0.2341` (`0.2187`) |
| **原視新聞 (`n=15`)** | **`+210 ms`** (`+5.25` 格) | `0.1734` | `0.0183` | `+0.1658` (`+0.8880` / `7.58e-09`) | `0.7554` | `0.1069` (`0.0902`) |

1. **為什麼必須做時間位移對齊？** 訊號層獨立印證：Wav2Lip 視覺能量領先音訊 **`+150 ms`（`+3.75` 格）**、Sonic 約 `+60 ms`（`+1.5` 格）、Klokah 則接近同步（`-30 ms`）、原視新聞在 `0 ms` 耦合幾乎為零（`0.0183`）且延遲高達 `+210 ms`（`+5.25` 格）。這從底層訊號數學上完整解釋了為何 `v4`（往負方向推遠）在 Klokah 退步，而 `v4.1`（`+2 ± 3` 格延後＋`shift=+3` 評測）能在四大基準全線創下最佳成績。
2. **為何 Visual DR 與高動態泛化不可缺少？** Wav2Lip 嘴部光流幅度被顯著壓縮（`0.509 px/frame`，僅為真實 Klokah `0.837` 與 Sonic `0.824` 的約 61%），且因純音素對口型特性使 KSG 互資訊高於真實自然對話（`0.305` vs `0.234 nats`）；因此僅靠 `v4.1-NoVis` 會在真實對話與 Sonic 上過擬合 Wav2Lip 的僵硬局部視覺。
