# 合成影像輔助鄒語影音語音辨識（Tsou Synthetic AVSR）

把 *Bootstrapping Audiovisual Speech Recognition in Zero-AV-Resource Scenarios with Synthetic Visual Data*
（Buitrago & Hernando, 2026）的方法，從加泰隆尼亞語搬到**臺灣原住民族語：鄒語**。
鄒語沒有任何「影像＋語音」的配對資料，我們用 Wav2Lip 從鄒語錄音生成說話影片，再微調 AV-HuBERT。
在完整復現之後，我們提出並驗證三項改進：**加噪音訓練**、**同步品質篩選**、**時間對齊修正**，並以擴散模型 Sonic 生成的影片做跨生成器測試。

- 上游程式：[SynthAVSR](https://github.com/Pol-Buitrago/SynthAVSR)、[Wav2Lip](https://github.com/Rudrabha/Wav2Lip)、AV-HuBERT（版本見 `env/upstream_commits.txt`）
- 本 repo 只放我們自己寫的程式、實驗設定與結果；語料、音檔、影片、模型權重不在版控內

## 流程

| 步驟 | 程式 | 說明 |
|---|---|---|
| 1 | `scripts/data/remap_paths.py` | 語料清單的路徑改成本機路徑 |
| 2 | `scripts/data/make_subset.py` | 切 train 10h / 30h、valid、test；測試與驗證集用**未出現在訓練中的說話者**，並移除與其文字相同的訓練句，避免洩題 |
| 2b | `scripts/avhubert/check_manifest.py` | 檢查實際訓練清單的說話者與句子是否和測試／驗證集重疊 |
| 3 | `scripts/data/select_faces.py` | 從 FFHQ 用 dlib 篩選正臉、嘴部清晰的照片（同論文做法），每位說話者固定一張臉 |
| 4 | `scripts/wav2lip/batch_wav2lip.py` | 批次生成說話影片（Wav2Lip GAN，多 GPU） |
| 5 | `scripts/avhubert/batch_prep.py` | 裁出 96×96 嘴部影片、訓練 SentencePiece（unigram 500）、產生 AV-HuBERT 清單 |
| 6 | `scripts/avhubert/finetune.py` | 以官方 `large_lrs3_30h.yaml` 微調（18k 步，前 14.4k 步凍結編碼器） |
| 7 | `scripts/avhubert/make_noise.py` | 由兩組**不重疊說話者**的鄒語錄音混出 babble 噪音（訓練用／測試用各一套） |
| 8 | `scripts/avhubert/run_eval.py` | 官方 `infer_s2s.py` 解碼，乾淨與 10/5/0/−5 dB babble 噪音下的 WER |
| 9 | `scripts/avhubert/analyze_errors.py`、`plot_curves.py` | 錯誤類型拆解（替換/刪除/插入、CER）與作圖 |
| 10 | `scripts/wav2lip/score_sync.py`、`inspect_sync.py` | 以 SyncNet 計算每支合成影片的 LSE-C／LSE-D 與音畫位移 |
| 11 | `scripts/avhubert/make_filtered.py` | 改進二：每位說話者內篩掉同步分數最低的 20%，並產生相同時數的隨機對照組 |
| 12 | `scripts/sonic/batch_sonic.py`、`scripts/avhubert/prep_sonic.py` | 以 Sonic（擴散模型）重新生成測試集影片，逐格偵測人臉裁出嘴部 |
| 13 | `scripts/avhubert/shift_roi.py`、`realign_train.py` | 測試時挪動嘴部影片的時間；改進三：訓練資料延後 3 格修正時間對齊 |
| — | `scripts/tools/` | 模型瘦身、備份、路徑修正與還原說明 |

每組實驗實際使用的完整設定在 `configs/`。

## 資料

- 語料：nchc-2026-cou 等鄒語語料（含強制對齊切出的片段，未公開於本 repo）
- 說話者一律由路徑／`source_id`／檔名判斷；同檔名重複的音檔只留一筆
- 訓練：10h（4,597 句，22 位說話者）、30h（13,656 句，26 位說話者）；10h 包含在 30h 內
- 驗證：0.5h（344 句），說話者 c14；測試：1h（360 句），說話者 c01、c05；兩者只用原始整句錄音
- **測試與驗證說話者完全不出現在訓練集，句子也不重疊**（`check_manifest.py` 檢查）
- 影像：全部為 Wav2Lip 合成（**包含測試集**）

## 主要結果（測試集 WER %，未聽過的說話者，babble 噪音）

| 模型 | 乾淨 | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|
| 10h · A | 70.54 | 107.69 | 118.70 | 128.67 | 133.69 |
| 10h · AV | 71.15 | 88.19 | 97.99 | 114.46 | 125.13 |
| 30h · A | **36.58** | 93.12 | 116.44 | 134.27 | 138.83 |
| 30h · AV | 39.40 | 69.67 | 85.48 | 103.88 | 116.08 |
| 30h · A（加噪音訓練） | 37.96 | 50.35 | 64.26 | 92.73 | 117.28 |
| 30h · AV（加噪音訓練） | 39.28 | **44.15** | **47.31** | **53.86** | **60.72** |

純讀唇（只給影像）：10h AV 95.97、30h AV 106.28、30h AV 加噪音訓練 81.24。
CER（30h A 乾淨）20.06%；30h AV 加噪音訓練在 −5 dB 的 CER 為 38.87%。

AV 減 A 的 WER（負數代表影像有幫助）：

| 訓練設定 | 乾淨 | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|
| 10h | +0.6 | −19.5 | −20.7 | −14.2 | −8.6 |
| 30h | +2.8 | −23.5 | −31.0 | −30.4 | −22.8 |
| 30h 加噪音訓練 | +1.3 | −6.2 | −17.0 | −38.9 | **−56.6** |

![WER vs SNR](results/eval/wer_vs_snr.png)
![Training curves](results/training/training_curves.png)

### 觀察

1. **只要有噪音，AV 都比 A 好**；乾淨時 AV 略差 0.6～2.8 個百分點。與原論文結論一致。
2. **資料越多，影像幫得越多**：30h 的 AV 優勢明顯大於 10h。
3. **WER 超過 100% 主要來自插入錯誤**：模型把背景說話者的內容也辨識出來（30h A 在 −5 dB 插入 43%、輸出長度為答案的 1.37 倍）。AV 的插入錯誤約只有一半，顯示嘴部影像幫助模型鎖定目標說話者，而非直接提供讀唇內容（純讀唇幾乎失效）。
4. **加噪音訓練與合成影像是互補的**：加噪音訓練後，AV 在 −5 dB 的優勢從 22.8 擴大到 56.6 個百分點；插入錯誤在所有噪音條件下都維持在 3～6%，輸出長度穩定在 0.92～0.94 倍。純讀唇 WER 也從 106.3 降到 81.2，代表模型更依賴影像。
5. **加噪音訓練幾乎不犧牲乾淨條件**：AV 乾淨 WER 39.40 → 39.28，A 36.58 → 37.96。
6. **對未聽過說話者的泛化**：早期一版切分有 1.2%（166 句）測試／驗證說話者的強制對齊片段混入訓練集。修正後各模型乾淨 WER 變化都在 ±2 個百分點內（測試句子也略有不同），結論不變。

## 改進二：同步品質篩選沒有幫助

SyncNet 分數與人臉照片強烈相關（各照片平均 LSE-C 2.9～6.6），因此在每位說話者內各自篩選。篩選組與隨機對照組皆為 21.9 小時，各訓練兩次（不同隨機種子），表中為平均 WER（%，加噪音訓練的 AV 模型、Wav2Lip 測試）：

| 條件 | 篩選組 | 隨機對照組 | 差距 |
|---|---|---|---|
| 乾淨 | 49.2 | 47.0 | +2.2 |
| 10 dB | 54.6 | 52.8 | +1.8 |
| 5 dB | 57.0 | 55.9 | +1.1 |
| 0 dB | 61.4 | 61.4 | 0.0 |
| −5 dB | 67.9 | 67.9 | 0.0 |

同組兩次訓練在乾淨條件只差 0.2，篩選在乾淨與輕度噪音下穩定略差、重度噪音下無差異。低分影片偏向長句，篩選可能主要改變了句長分布。兩組都比完整 30h 差 8～10 個百分點：**資料量的影響遠大於品質**。

![篩選實驗](results/eval/wer_vs_snr_filter.png)

## 跨生成器測試與改進三：時間對齊修正

以 Sonic 重新生成測試集（同樣的人臉與音檔），AV 仍一律優於 A，但強噪音下影像的效益幾乎減半（加噪音訓練 AV 在 −5 dB：Wav2Lip 測試 60.7%、Sonic 測試 84.3%）。

SyncNet 顯示 99% 的 Wav2Lip 影片最佳位移為 −3 或 −2 格：**Wav2Lip 的嘴型系統性地比聲音早約 2.5 格（約 100 ms）**，模型在訓練時學到了這個時間差。加噪音訓練的 30h AV 模型在 Sonic 測試上的 WER（%）：

| 設定 | 乾淨 | 10 dB | 5 dB | 0 dB | −5 dB | 純讀唇 |
|---|---|---|---|---|---|---|
| Sonic 挪 −2 格 | 37.9 | 47.2 | 66.8 | 87.9 | 90.4 | 84.1 |
| Sonic 原始 | 37.7 | 45.8 | 56.2 | 73.3 | 84.3 | 84.2 |
| Sonic 挪 +2 格 | 37.7 | 43.8 | 50.0 | 58.8 | 70.8 | 85.0 |
| Sonic 挪 +3 格 | 37.6 | 43.6 | 48.5 | 59.7 | 72.6 | 84.4 |
| **對齊修正模型**，Sonic 原始 | **36.3** | **43.6** | 51.6 | 61.6 | 73.2 | 83.3 |
| 參考：原模型，Wav2Lip 測試 | 39.3 | 44.2 | 47.3 | 53.9 | 60.7 | 81.2 |

- 讓 Sonic 嘴型提早 2～3 格，強噪音 WER 大幅下降；反方向則大幅變差。純讀唇完全不受影響：**時間差只影響影音融合**。
- 將 Wav2Lip 訓練資料延後 3 格重訓（`train_30hal`），Sonic 測試在 0 dB／−5 dB 降低 11.7／11.1 個百分點，−5 dB 與 Wav2Lip 測試的落差從 23.5 縮小到 11.1。
- 原本 Wav2Lip 測試集（同樣修正）上的表現不變（36.9／42.8／47.2／51.4／62.1），乾淨條件 AV 略差於 A 的情形也消失。
- **真實影片的音畫是同步的，建議用 `train_30hal_AV_noisy` 模型測試。**

![對齊修正：Sonic 測試](results/eval/wer_vs_snr_align_sonic.png)

評估時噪音片段隨機抽取，同一模型重測約有 ±1.5 個百分點的差異。

## 限制

- 測試影片仍是合成的（Wav2Lip 與 Sonic），尚未在真實鄒語說話影片上驗證（真實影片測試集製作中）。
- 每位說話者只對應一張靜態人臉照片，頭部不會動，嘴部解析度有限。
- 訓練 loss 在 10h 有明顯過擬合（驗證 loss 停在約 3，訓練 loss 降到 0.15）。
- 加噪音訓練與測試都用鄒語 babble（說話者不重疊），未測試其他噪音類型。
- 除篩選實驗外，各組只訓練一次。

## 環境

- RTX 4090、Python 3.8、PyTorch 2.4.1+cu121、fairseq（SynthAVSR 子模組版本）
- `env/avhubert_env.yml` 已修正原 repo 環境檔的問題：移除 PyPI 不存在的 fairseq 版本、pip 固定 24.0、numpy 改 1.23.5、ffmpeg 與 dlib（CPU 版）改由 conda-forge 另外安裝
- Wav2Lip 另建環境（Python 3.8、librosa 0.9.2）；SyncNet 使用 [syncnet_python](https://github.com/joonson/syncnet_python)
- Sonic 另建環境（Python 3.10、PyTorch 2.2.1，另裝 `opencv-python-headless<4.11`、`numpy<2`、ffmpeg），每張 GPU 約需 17 GB

## 授權與引用

- FFHQ 人臉照片：CC BY-NC-SA 4.0（Karras et al., 2019）
- Wav2Lip（Prajwal et al., 2020）、AV-HuBERT（Shi et al., 2022）、SynthAVSR（Buitrago & Hernando, 2026）
- Sonic（Ji et al., 2025，CC BY-NC-SA 4.0）、SyncNet（Chung & Zisserman, 2016）

---

## 延伸開發（`avi-dev` 分支）：真實鄒語影片測試、Sim-to-Real 強化（`v4.1`）與訊號分析

本分支保留 `main` 原始基線，於 `experiments/` 目錄補齊真實人類鄒語影音驗證、Sim-to-Real 線上強化微調、單因子消融及對標原論文 Sec 3.4 的訊號層定量分析（變更管理與規格見 `openspec/`）。

### 新增目錄與核心檔案

| 目錄 / 檔案 | 說明 |
|---|---|
| `experiments/youtube_eval/` | 原視新聞《文化小辭典》真實鄒語測試集（15 句 / 342 詞，MMS-FA 切分、`formosan-data-core` 正規化、2×2 測試端消融與 SyncNet `-4 / -5` 格偏移實測） |
| `experiments/klokah_eval/` | 族語 E 樂園 Klokah《生活會話篇》真實雙人對話測試集（24 支篩重疊 ≤ 20% 之 Top-6、句級去重 50 句 / 362 詞、MAR+F0 自動講者配對一致率 96.0%、SyncNet 中位 `0.0` 格） |
| `experiments/exp_v4/` | Method 4 線上增強訓練（`VisualDomainRandomization` + 時序位移抖動 + 多 SNR 聲學增強）、單因子消融 `v4.1-NoVis`、四大基準評測與 `07_signal_analysis.py`（Sec 3.4 光流／跨延遲／KSG MI） |
| `experiments/registry.tsv` | 全實驗超參數與四大基準指標總表 |
| `experiments/models_manifest.json` | NAS 瘦身權重清單與 SHA256 驗證碼 |

### 主力模型與單因子消融權重（NAS + `/workspace/models/`）

- **主力模型**：`train_30hal_v4_1_AV_noisy.pt`（`1,908,047,786 bytes`，SHA256 `930713eb...`，tag `exp/v4.1-done`）
  - 起點 `train_30hal_AV_noisy.pt`，雙卡 RTX 4090 微調 4,000 步（`valid_best_accuracy = 89.325%`）
  - 關鍵設定：`video_base_shift=+2, video_jitter_max=3`（修正早期 `v4` 與 `shift_roi.py` 正負號相反的問題，實際覆蓋 `-3.5 ~ +2.5` 格）、`visual_dr_prob=0.8`、`noise_prob=0.4 (SNR -5..10)`、`spec_aug_prob=0.2 (freq_mask_max=4)`
- **單因子消融模型**：`train_30hal_v4_1_novis_AV_noisy.pt`（`1,908,056,482 bytes`，SHA256 `21612b20...`，tag `exp/v4.1-novis-done`）
  - 相同 4,000 步與多 SNR 聲學增強，僅關閉視覺 DR 與抖動（`visual_dr_prob=0.0, video_jitter_max=0, video_base_shift=+3`，`valid_best_accuracy = 89.709%`）

### 四大基準封盤對比（`mode=av` WER % ↓，見 `experiments/exp_v4/results/REPORT_final_closure_20261217.md`）

| 測試基準（對齊） | 模型 | Clean | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---:|---:|---:|---:|---:|
| **Wav2Lip 合成** (`shift=+3`) | `30hal Base` → **`v4.1`** | 36.85 → **32.35** | 42.77 → **37.26** | 47.22 → **40.52** | 51.43 → **45.94** | 62.07 → **53.64** |
| **Sonic 跨生成器** (`shift=0`) | `30hal Base` → **`v4.1`** | 36.28 → **32.67** | 43.60 → **38.84** | 51.56 → **46.06** | 61.56 → **56.24** | 73.15 → **67.92** |
| **Klokah 真實對話** (`raw, 0`) | `30hal Base` → **`v4.1`** | 48.34 → **44.48** | **59.94** → 60.22 | 73.76 → **68.23** | 81.22 → **74.59** | 88.95 → **79.56** |
| **原視真實新聞** (`orig_raw, 0`) | `30hal Base` → **`v4.1`** | 88.30 → **85.09** | 89.77 → **86.84** | 90.64 → **87.72** | 95.91 → **89.77** | 96.78 → **92.11** |
| *對照消融* | `v4.1-NoVis` (Sonic 0 dB / Klokah Clean) | — | — | — | Sonic **64.78** | Klokah Clean **55.25** |

### 復現與驗證指令

```bash
# 1. 訓練前門檻檢查（單元測試與 Git 狀態）
/opt/conda/envs/avhubert/bin/python experiments/exp_v4/scripts/test_aug_pipeline.py
/opt/conda/envs/avhubert/bin/python scripts/tools/check_preflight.py

# 2. 啟動 v4.1 雙卡訓練（2× RTX 4090）與四大基準評測
/opt/conda/envs/avhubert/bin/python experiments/exp_v4/scripts/02_train_v4.py
/opt/conda/envs/avhubert/bin/python experiments/exp_v4/scripts/05_eval_final_suite.py

# 3. Sec 3.4 96×96 ROI 光流與跨延遲訊號分析
/opt/conda/envs/avhubert/bin/python experiments/exp_v4/scripts/07_signal_analysis.py
```
