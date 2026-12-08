#!/usr/bin/env python
"""
測試「時間對齊」的影響：把 Sonic 版嘴部影片整體往前／往後挪幾格，建立新的測試集。

背景：SyncNet 顯示 Wav2Lip 影片的嘴型比聲音早約 2.5 格，模型是用這種影片訓練的。
若 Sonic 影片沒有這個時間差，模型看到的嘴型就「慢了」2～3 格。
SHIFT = k > 0：新影片第 t 格 = 原影片第 t+k 格（嘴型提早 k 格，模仿 Wav2Lip）
SHIFT = k < 0：嘴型延後 |k| 格（反方向，當對照）
影片總格數不變（不足的部分重複第一格或最後一格），聲音與文字完全不動。

用法：
  conda activate avhubert
  cd ~/GAN/SynthAVSR/avhubert
  python shift_roi.py
接著 run_eval.py 設 TEST_SET = "sonic_shift2"（或 sonic_shift3、sonic_shift-2）評估
"""
import glob
import os
import shutil
import subprocess
from multiprocessing import Pool

import cv2
import numpy as np

# ======================== 設定區（只要改這裡） ========================
SRC_ROOT = "~/GAN/data/tsou/avhubert_sonic"     # prep_sonic.py 的輸出
DATA_ROOT = "~/GAN/data/tsou/avhubert"          # run_eval.py 的 DATA_ROOT（輸出會放在它旁邊）
SHIFTS = [2, 3, -2]
WORKERS = 16
# =====================================================================


def x(p):
    return os.path.abspath(os.path.expanduser(p))


def shift_one(args):
    src, dst, k = args
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return
    cap, frames = cv2.VideoCapture(src), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    n = len(frames)
    idx = np.clip(np.arange(n) + k, 0, n - 1)
    out = np.stack([frames[i] for i in idx])
    tmp = dst[:-4] + ".tmp.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{out.shape[2]}x{out.shape[1]}", "-r", "25", "-i", "-", "-c:v", "libx264",
                          "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1", tmp],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(out).tobytes())
    p.stdin.close()
    p.wait()
    os.replace(tmp, dst)


def main():
    src = x(SRC_ROOT)
    for k in SHIFTS:
        out = f"{x(DATA_ROOT)}_sonic_shift{k}"
        os.makedirs(f"{out}/roi", exist_ok=True)
        jobs = [(f, f"{out}/roi/{os.path.basename(f)}", k) for f in glob.glob(f"{src}/roi/*.mp4")
                if not f.endswith(".tmp.mp4")]
        with Pool(WORKERS) as pool:
            pool.map(shift_one, jobs, chunksize=4)
        for d in sorted(glob.glob(f"{src}/train_*")):
            od = f"{out}/{os.path.basename(d)}"
            os.makedirs(od, exist_ok=True)
            with open(f"{d}/test.tsv") as fi, open(f"{od}/test.tsv", "w") as fo:
                for line in fi:
                    fo.write(line.replace(f"{src}/roi/", f"{out}/roi/"))
            for fn in ("test.wrd", "dict.wrd.txt", "valid.tsv", "valid.wrd"):
                if os.path.isfile(f"{d}/{fn}"):
                    shutil.copy(f"{d}/{fn}", f"{od}/{fn}")
        print(f"shift {k:+d}：{len(jobs)} 支 → {out}（run_eval.py 設 TEST_SET = \"sonic_shift{k}\"）")


if __name__ == "__main__":
    main()
