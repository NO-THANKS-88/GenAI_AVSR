# 還原說明（GenAI-AVSR 鄒語實驗備份）

這份備份的資料夾結構和原本伺服器上的 `~/GAN` 完全相同，複製到任何位置後，
改掉清單裡的舊路徑就能直接使用。

## 內容

| 資料夾 | 內容 |
|---|---|
| `SynthAVSR/` | 程式（含 fairseq 原始碼、我們的腳本）、`checkpoints/large_vox_iter5.pt`、`Wav2Lip/`（含 `wav2lip_gan.pth`、人臉偵測模型） |
| `data/` | 切分清單（`lists_v2` 為最終版）、`tsou/avhubert`（嘴部影片、訓練清單、tokenizer）、`tsou/synth`（音檔、Wav2Lip 影片、face_map） |
| `exp/` | 最終（無洩題）六組實驗的 log、設定、評估結果、圖 |
| `exp_v1_seen_speakers/` | 舊版（有 1.2% 說話者洩題）的紀錄與結果，僅供對照 |
| `models/` | 六個模型瘦身後的 checkpoint（不含優化器狀態，可直接評估） |
| `faces/` | 選出的 FFHQ 人臉照片（CC BY-NC-SA 4.0） |
| `envs/` | 兩個 conda 環境的打包檔 |
| `misc/` | jsonl 語料清單與其他小檔案 |

## 還原步驟

```bash
# 0. 把整個備份資料夾複製到要用的位置，例如 ~/GAN
cd ~/GAN

# 1. 修正清單與設定裡的路徑（先試跑，確認後再 --apply）
python3 fix_paths.py
python3 fix_paths.py --apply

# 2. 解壓兩個環境
mkdir -p ~/envs/avhubert ~/envs/wav2lip
tar -xzf envs/env_avhubert.tar.gz -C ~/envs/avhubert
tar -xzf envs/env_wav2lip.tar.gz  -C ~/envs/wav2lip
source ~/envs/avhubert/bin/activate && conda-unpack && deactivate
source ~/envs/wav2lip/bin/activate  && conda-unpack && deactivate

# 3. fairseq 是可編輯安裝，打包時被略過，重新安裝一次（不需要網路以外的東西）
source ~/envs/avhubert/bin/activate
cd SynthAVSR/fairseq && pip install --editable ./ && cd ../..

# 4. 確認
python -c "import torch, fairseq, dlib, numpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__)"
```

印出 `2.4.1+cu121 True 1.23.5` 就完成了。之後用 `source ~/envs/avhubert/bin/activate` 取代 `conda activate avhubert`。

## 快速驗證：用最終模型辨識一句測試集

```bash
cd SynthAVSR/avhubert
D=../../data/tsou
ID=$(sed -n 2p $D/avhubert/train_30h/test.tsv | cut -f1)
mkdir -p /tmp/one && ln -sf $(realpath $D/avhubert/roi/$ID.mp4) /tmp/one/roi.mp4 \
  && ln -sf $(realpath $D/synth/audio/$ID.wav) /tmp/one/clip.wav
python infer_one_clip.py --clip_dir /tmp/one --mode av --ckpt ../../models/train_30h_AV_noisy.pt \
  --pretrained ../checkpoints/large_vox_iter5.pt --ref "$(sed -n 1p $D/avhubert/train_30h/test.wrd)"
```

## 注意

- 需要 NVIDIA 驅動支援 CUDA 12.1 以上；RTX 50 系列（Blackwell）不支援 PyTorch 2.4，請用 RTX 40 系列或更早的 GPU。
- 環境無法使用時，依 GitHub repo 的 `env/avhubert_env.yml` 與 README 重建。
- 語料與其衍生資料（音檔、嘴部影片、清單文字）僅限實驗室內部使用。
