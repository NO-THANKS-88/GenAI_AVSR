#!/usr/bin/env python
"""
把 Sonic 生成的測試影片轉成 AV-HuBERT 的輸入，並建立「Sonic 版測試集」。

和 batch_prep.py 的差別：
  - Sonic 的影片頭會動，所以每一格都重新偵測人臉框（偵測不到時沿用前一格）
  - 只處理測試集；音檔、文字、詞典完全沿用原本的，只有影像換成 Sonic 版本

用法：放在 SynthAVSR/avhubert/ 裡
  conda activate avhubert
  cd ~/GAN/SynthAVSR/avhubert
  python prep_sonic.py
輸出：
  <OUT_ROOT>/roi/<id>.mp4               Sonic 版嘴部影片
  <OUT_ROOT>/<訓練集名稱>/test.{tsv,wrd}  每個訓練集資料夾各一份（run_eval.py 設 TEST_SET = "sonic" 就會讀這裡）
之後評估：run_eval.py 的 TEST_SET 改成 "sonic"
"""
import glob
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import wave  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import cv2  # noqa: E402
import dlib  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from preparation.align_mouth import landmarks_interpolate, crop_patch  # noqa: E402

# ======================== 設定區（只要改這裡） ========================
DATA_ROOT = "~/GAN/data/tsou/avhubert"        # 原本的訓練清單（取 test.tsv / test.wrd / dict）
SONIC_VIDEO = "~/GAN/data/tsou/sonic/video"   # batch_sonic.py 的輸出
OUT_ROOT = "~/GAN/data/tsou/avhubert_sonic"   # run_eval.py 會讀 DATA_ROOT + "_sonic"，請保持這個命名
MISC_DIR = os.path.join(HERE, "data", "misc")
WORKERS = 32
# =====================================================================

_det = _pred = _mean = None


def x(p):
    return os.path.abspath(os.path.expanduser(p))


def init():
    global _det, _pred, _mean
    cv2.setNumThreads(1)
    _det = dlib.get_frontal_face_detector()
    _pred = dlib.shape_predictor(os.path.join(MISC_DIR, "shape_predictor_68_face_landmarks.dat"))
    _mean = np.load(os.path.join(MISC_DIR, "20words_mean_face.npy"))


def process(uid):
    src, roi = f"{x(SONIC_VIDEO)}/{uid}.mp4", f"{x(OUT_ROOT)}/roi/{uid}.mp4"
    try:
        if not os.path.isfile(src):
            return uid, None, "沒有 Sonic 影片"
        if os.path.isfile(roi) and os.path.getsize(roi) > 0:
            return uid, int(cv2.VideoCapture(roi).get(cv2.CAP_PROP_FRAME_COUNT)), None
        # 統一成 25fps 的暫存檔（Sonic 輸出理論上已是 25fps，保險起見再轉一次）
        tmp25 = roi[:-4] + ".25fps.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-an", "-r", "25", tmp25], check=True)
        cap, lms, prev, miss = cv2.VideoCapture(tmp25), [], None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = _det(gray, 0) or _det(gray, 1)          # 每一格都偵測（頭會動）
            if rects:
                prev = max(rects, key=lambda r: r.width() * r.height())
            else:
                miss += 1
            lms.append(np.array([(p.x, p.y) for p in _pred(gray, prev).parts()], np.int32) if prev else None)
        cap.release()
        if not lms or all(l is None for l in lms):
            os.remove(tmp25)
            return uid, None, "偵測不到臉"
        rois = crop_patch(tmp25, landmarks_interpolate(lms), _mean, [33, 36, 39, 42, 45], (256, 256),
                          window_margin=12, start_idx=48, stop_idx=68, crop_height=96, crop_width=96)
        os.remove(tmp25)
        if rois is None or len(rois) == 0:
            return uid, None, "嘴部裁切失敗"
        out_tmp = roi[:-4] + ".tmp.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", "96x96", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                              "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1", out_tmp], stdin=subprocess.PIPE)
        p.stdin.write(np.ascontiguousarray(rois, dtype=np.uint8).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            return uid, None, "ffmpeg 編碼失敗"
        os.replace(out_tmp, roi)
        return uid, len(rois), (f"note:{miss} 格沒偵測到臉，已沿用前一格" if miss else None)
    except Exception as e:
        return uid, None, f"{type(e).__name__}: {e}"


def main():
    base = x(DATA_ROOT)
    ref = f"{base}/train_30h"
    with open(f"{ref}/test.tsv") as f:
        f.readline()
        rows = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    texts = open(f"{ref}/test.wrd", encoding="utf-8").read().splitlines()
    os.makedirs(f"{x(OUT_ROOT)}/roi", exist_ok=True)

    print(f"[1/2] 裁切 Sonic 嘴部影片：{len(rows)} 支，{WORKERS} 個程序（每格偵測人臉）")
    nv, errs, notes = {}, [], 0
    with Pool(WORKERS, initializer=init) as pool:
        for uid, n, msg in tqdm(pool.imap_unordered(process, [r[0] for r in rows], chunksize=2),
                                total=len(rows), mininterval=10):
            if n is None:
                errs.append((uid, msg))
            else:
                nv[uid] = n
                notes += bool(msg)
    print(f"  成功 {len(nv)} 支，失敗 {len(errs)} 支；有 {notes} 支部分格偵測不到臉（已沿用前一格）")
    for u, m in errs[:10]:
        print(f"    ✗ {u}：{m}")

    # 和 Wav2Lip 版的影像長度比較（Sonic 插幀後可能少 1 格，屬正常）
    diffs = [nv[r[0]] - int(r[3]) for r in rows if r[0] in nv]
    if diffs:
        print(f"  影像格數與 Wav2Lip 版的差異：中位數 {np.median(diffs):+.0f}，範圍 {min(diffs):+d} ～ {max(diffs):+d} 格")

    print("[2/2] 建立 Sonic 版測試清單")
    for d in sorted(glob.glob(f"{base}/train_*")):
        name = os.path.basename(d)
        if not os.path.isfile(f"{d}/test.tsv") or not os.path.isfile(f"{d}/dict.wrd.txt"):
            continue
        od = f"{x(OUT_ROOT)}/{name}"
        os.makedirs(od, exist_ok=True)
        with open(f"{od}/test.tsv", "w") as ft, open(f"{od}/test.wrd", "w", encoding="utf-8") as fw:
            ft.write("/\n")
            for r, t in zip(rows, texts):
                if r[0] in nv:
                    ft.write(f"{r[0]}\t{x(OUT_ROOT)}/roi/{r[0]}.mp4\t{r[2]}\t{nv[r[0]]}\t{r[4]}\n")
                    fw.write(t + "\n")
        for fn in ("dict.wrd.txt", "valid.tsv", "valid.wrd"):
            if os.path.isfile(f"{d}/{fn}"):
                shutil.copy(f"{d}/{fn}", f"{od}/{fn}")
        print(f"  {od}：test {len(nv)} 句")
    if errs:
        print(f"\n注意：有 {len(errs)} 句沒有 Sonic 版本。比較兩種測試影片時，請只比較兩邊都有的句子。")
    print("下一步：run_eval.py 的 TEST_SET 改成 \"sonic\" 後執行")


if __name__ == "__main__":
    main()
