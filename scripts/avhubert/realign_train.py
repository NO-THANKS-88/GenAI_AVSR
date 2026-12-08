#!/usr/bin/env python
"""
改進三（時間對齊修正）：把 Wav2Lip 版嘴部影片整體延後幾格，消除「嘴型比聲音早約 2.5 格」的問題，
產生新的訓練資料 train_30hal（al = aligned），之後用 finetune.py 重訓 AV 模型。

SHIFT = -3：新影片第 t 格 = 原影片第 t-3 格（嘴型延後 3 格）。與 shift_roi.py 的正負號定義相同。
train / valid / test 三份一起修正（Wav2Lip 版測試集也有同樣的時間差，要一致才公平）；
聲音、文字、詞典完全不變。也會順便在 Sonic 版測試集底下建立 train_30hal，評估時可直接用。

用法：
  conda activate avhubert
  cd ~/GAN/SynthAVSR/avhubert
  python realign_train.py
接著 finetune.py：DATA = "train_30hal"、MODALITY = "AV"、NOISE = True
"""
import os
import shutil
from multiprocessing import Pool

from shift_roi import shift_one   # 同一個資料夾裡的 shift_roi.py

# ======================== 設定區（只要改這裡） ========================
DATA_ROOT = "~/GAN/data/tsou/avhubert"
SRC = "train_30h"
DST = "train_30hal"            # 名稱不要加底線，run_eval.py 才能正確解析實驗名稱
SHIFT = -3
WORKERS = 32
# =====================================================================


def x(p):
    return os.path.abspath(os.path.expanduser(p))


def main():
    root = x(DATA_ROOT)
    src, dst = f"{root}/{SRC}", f"{root}/{DST}"
    roi_out = f"{root}/roi_shift{SHIFT}"
    os.makedirs(dst, exist_ok=True)
    os.makedirs(roi_out, exist_ok=True)

    jobs, n_lines = [], 0
    for split in ("train", "valid", "test"):
        with open(f"{src}/{split}.tsv") as fi, open(f"{dst}/{split}.tsv", "w") as fo:
            fo.write(fi.readline())
            for line in fi:
                if not line.strip():
                    continue
                c = line.rstrip("\n").split("\t")
                new_roi = f"{roi_out}/{os.path.basename(c[1])}"
                jobs.append((c[1], new_roi, SHIFT))
                c[1] = new_roi
                fo.write("\t".join(c) + "\n")
                n_lines += 1
        shutil.copy(f"{src}/{split}.wrd", f"{dst}/{split}.wrd")
    shutil.copy(f"{src}/dict.wrd.txt", f"{dst}/dict.wrd.txt")

    jobs = list({j[1]: j for j in jobs}.values())
    print(f"移動 {len(jobs)} 支嘴部影片 {SHIFT:+d} 格（{WORKERS} 個程序）...")
    with Pool(WORKERS) as pool:
        pool.map(shift_one, jobs, chunksize=8)
    print(f"完成：{dst}（{n_lines} 行清單）")

    # Sonic 版測試集：影像本來就沒有時間差，直接沿用 train_30h 的那份
    sonic_src, sonic_dst = f"{root}_sonic/{SRC}", f"{root}_sonic/{DST}"
    if os.path.isdir(sonic_src):
        shutil.copytree(sonic_src, sonic_dst, dirs_exist_ok=True)
        print(f"已建立 Sonic 版測試清單：{sonic_dst}")
    print('下一步：finetune.py 設 DATA = "train_30hal"、MODALITY = "AV"、NOISE = True')


if __name__ == "__main__":
    main()
