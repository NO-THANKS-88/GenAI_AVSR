#!/usr/bin/env python
"""
改進二（篩選）第 1 步：用 SyncNet 幫每支 Wav2Lip 影片打「唇形同步分數」。

分數就是 Wav2Lip 論文與後續研究常用的 LSE-C / LSE-D：
  LSE-C（confidence，越高越好）：影像與聲音對齊時的距離，比錯開時好多少
  LSE-D（distance，越低越好）：影像與聲音最接近時的距離
  offset：影像與聲音最對得上的位移（格），理想是 0 附近
計算方式與官方 syncnet_python 的 SyncNetInstance.evaluate 相同；差別只在人臉框：
Wav2Lip 用的是靜態照片、頭不會動，所以每張臉只偵測一次框，不用逐格跑人臉偵測，快很多。

準備（只需一次，在 Wav2Lip 資料夾旁）：
  cd ~/GAN && git clone https://github.com/joonson/syncnet_python.git
  cd syncnet_python && bash download_model.sh
  conda activate wav2lip && pip install python_speech_features

用法：放在 Wav2Lip 資料夾裡，改好「設定區」後
  conda activate wav2lip
  cd ~/GAN/SynthAVSR/Wav2Lip
  python score_sync.py
輸出：<OUT_DIR>/sync_scores.tsv（id, offset, LSE-C, LSE-D），並印出分數分布
"""
import glob
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================== 設定區（只要改這裡） ========================
LIST = "~/GAN/data/lists_v2/train_30h.tsv"   # 要打分數的句子（訓練集即可）
SYNTH_DIR = "~/GAN/data/tsou/synth"           # video/、audio/、face_map.tsv
SYNCNET_DIR = "~/GAN/syncnet_python"          # git clone 下來的位置
OUT_DIR = "~/GAN/exp/sync"
GPUS = [0,1,2,3]                                 # 多張會自動分工
MODE = "run"                                 # "test"：只算前 TEST_LIMIT 支；"run"：全部
TEST_LIMIT = 50
VSHIFT = 15                                   # 與 Wav2Lip 評估 LSE 時相同
CROP_SCALE = 0.40                             # 與 syncnet_python 預設相同
BATCH = 64
# =====================================================================


def x(p):
    return os.path.abspath(os.path.expanduser(p))


def load_ids():
    with open(x(LIST), encoding="utf-8") as f:
        return [(l.split("\t")[0], l.split("\t")[2]) for l in f if l.strip()]


def face_boxes(face_map, device):
    """每張臉用 S3FD 偵測一次，回傳 syncnet_python 會用的框（中心與大小）。"""
    sys.path.insert(0, HERE)
    import face_detection
    det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=device)
    boxes = {}
    for path in sorted(set(face_map.values())):
        img = cv2.imread(path)
        if img.shape[0] % 2 or img.shape[1] % 2:        # 與 batch_wav2lip.py 生成影片時一致
            img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]
        r = det.get_detections_for_batch(np.array([img]))[0]
        if r is None:
            raise RuntimeError(f"偵測不到臉：{path}")
        x1, y1, x2, y2 = r
        boxes[path] = ((x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) / 2)
    del det
    return boxes


def crop(frame, box):
    """與 syncnet_python run_pipeline.crop_video 相同的裁切方式。"""
    cx, cy, bs = box
    bsi = int(bs * (1 + 2 * CROP_SCALE))
    f = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
    my, mx = cy + bsi, cx + bsi
    face = f[int(my - bs):int(my + bs * (1 + 2 * CROP_SCALE)), int(mx - bs * (1 + CROP_SCALE)):int(mx + bs * (1 + CROP_SCALE))]
    return cv2.resize(face, (224, 224))


def score(model, video, wav, box, device):
    import python_speech_features
    cap, frames = cv2.VideoCapture(video), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(crop(fr, box))
    cap.release()
    sr, audio = wavfile.read(wav)
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, sr))])
    im = torch.from_numpy(np.stack(frames, 3)[None].transpose(0, 3, 4, 1, 2).astype(np.float32))
    cc = torch.from_numpy(mfcc[None, None].astype(np.float32))
    last = min(len(frames), audio.shape[0] // 640) - 5
    if last < 2 * VSHIFT + 1:
        return None
    im_feat, cc_feat = [], []
    with torch.no_grad():
        for i in range(0, last, BATCH):
            r = range(i, min(last, i + BATCH))
            im_feat.append(model.forward_lip(torch.cat([im[:, :, v:v + 5] for v in r], 0).to(device)).cpu())
            cc_feat.append(model.forward_aud(torch.cat([cc[:, :, :, v * 4:v * 4 + 20] for v in r], 0).to(device)).cpu())
    im_feat, cc_feat = torch.cat(im_feat), torch.cat(cc_feat)
    win = VSHIFT * 2 + 1
    ccp = torch.nn.functional.pad(cc_feat, (0, 0, VSHIFT, VSHIFT))
    dists = torch.stack([torch.nn.functional.pairwise_distance(im_feat[[i]].repeat(win, 1), ccp[i:i + win])
                         for i in range(len(im_feat))], 1)
    mdist = dists.mean(1)
    minval, minidx = torch.min(mdist, 0)
    return VSHIFT - int(minidx), float(torch.median(mdist) - minval), float(minval)


def worker(rank, nshard, limit):
    sys.path.insert(0, x(SYNCNET_DIR))
    from SyncNetModel import S
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = S(num_layers_in_fc_layers=1024).to(device).eval()
    state = torch.load(f"{x(SYNCNET_DIR)}/data/syncnet_v2.model", map_location="cpu")
    own = model.state_dict()
    for k, v in state.items():
        own[k].copy_(v)
    with open(f"{x(SYNTH_DIR)}/face_map.tsv") as f:
        face_map = dict(l.rstrip("\n").split("\t") for l in f if l.strip())
    boxes = face_boxes(face_map, device)

    rows = load_ids()[rank::nshard]
    rows = rows[:limit] if limit else rows
    out = f"{x(OUT_DIR)}/part_{rank}.tsv"
    done = set()
    if os.path.isfile(out):
        done = {l.split("\t")[0] for l in open(out)}
    t0, n = time.time(), 0
    with open(out, "a") as fo:
        for uid, spk in rows:
            if uid in done:
                continue
            try:
                r = score(model, f"{x(SYNTH_DIR)}/video/{uid}.mp4", f"{x(SYNTH_DIR)}/audio/{uid}.wav",
                          boxes[face_map[spk]], device)
            except Exception as e:
                print(f"[rank {rank}] {uid} 失敗：{e}", flush=True)
                continue
            if r is not None:
                fo.write(f"{uid}\t{r[0]}\t{r[1]:.4f}\t{r[2]:.4f}\n")
                fo.flush()
            n += 1
            if n % 200 == 0:
                print(f"[rank {rank}] {n}/{len(rows)}，平均每支 {(time.time() - t0) / n:.2f} 秒", flush=True)
    print(f"[rank {rank}] 完成 {n} 支，平均每支 {(time.time() - t0) / max(n, 1):.2f} 秒", flush=True)


def main():
    os.makedirs(x(OUT_DIR), exist_ok=True)
    gpus, limit = (GPUS[:1], TEST_LIMIT) if MODE == "test" else (GPUS, 0)
    procs = []
    for rank, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--_worker",
                                       str(rank), str(len(gpus)), str(limit)], env=env))
    for p in procs:
        p.wait()

    rows = []
    for fn in sorted(glob.glob(f"{x(OUT_DIR)}/part_*.tsv")):
        rows += [l.rstrip("\n").split("\t") for l in open(fn) if l.strip()]
    seen, merged = set(), []
    for r in rows:
        if r[0] not in seen:
            seen.add(r[0])
            merged.append(r)
    with open(f"{x(OUT_DIR)}/sync_scores.tsv", "w") as f:
        f.write("id\toffset\tLSE_C\tLSE_D\n")
        f.writelines("\t".join(r) + "\n" for r in merged)
    if merged:
        c = np.array([float(r[2]) for r in merged])
        d = np.array([float(r[3]) for r in merged])
        off = np.array([int(r[1]) for r in merged])
        pct = [5, 10, 20, 50, 80, 95]
        print(f"\n共 {len(merged)} 支")
        print("LSE-C 百分位數（越高越好）：", {p: round(float(np.percentile(c, p)), 2) for p in pct})
        print("LSE-D 百分位數（越低越好）：", {p: round(float(np.percentile(d, p)), 2) for p in pct})
        print(f"平均 LSE-C {c.mean():.2f}、LSE-D {d.mean():.2f}；offset 在 ±1 格內的比例 {np.mean(np.abs(off) <= 1) * 100:.1f}%")
    print(f"輸出：{x(OUT_DIR)}/sync_scores.tsv")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--_worker":
        worker(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
