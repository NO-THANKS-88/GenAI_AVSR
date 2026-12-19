#!/usr/bin/env python3
"""Measure SyncNet offset, LSE-C, and LSE-D on the two 25fps YouTube videos."""
import os
import sys
import cv2
import numpy as np
import python_speech_features
import torch
from scipy.io import wavfile
from scipy.signal import medfilt

SYNCNET_DIR = "/workspace/syncnet_python"
WAV2LIP_DIR = "/workspace/SynthAVSR/Wav2Lip"
WORK_DIR = "/tmp/yt_work"
OUT_TSV = "/workspace/youtube_eval/results/syncnet_youtube.tsv"

VSHIFT = 15
CROP_SCALE = 0.40
BATCH = 64


def crop_like_syncnet(frame, box):
    cx, cy, bs = box
    bsi = int(bs * (1 + 2 * CROP_SCALE))
    f = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
    my, mx = cy + bsi, cx + bsi
    face = f[
        int(my - bs):int(my + bs * (1 + 2 * CROP_SCALE)),
        int(mx - bs * (1 + CROP_SCALE)):int(mx + bs * (1 + CROP_SCALE)),
    ]
    return cv2.resize(face, (224, 224))


def detect_boxes_s3fd(frames_rgb, det, batch_size=16):
    """Detect face box per frame with batched S3FD + linear interp + 5-frame median smooth."""
    boxes = []
    for i in range(0, len(frames_rgb), batch_size):
        batch = np.stack(frames_rgb[i:i + batch_size], axis=0)
        preds = det.get_detections_for_batch(batch)
        for p in preds:
            if p is None:
                boxes.append(None)
            else:
                x1, y1, x2, y2 = p
                boxes.append([(x1 + x2) / 2.0, (y1 + y2) / 2.0, max(x2 - x1, y2 - y1) / 2.0])

    valid_idx = [i for i, b in enumerate(boxes) if b is not None]
    assert valid_idx, "No faces detected at all!"
    arr = np.zeros((len(boxes), 3), dtype=np.float32)
    for k in range(3):
        arr[:, k] = np.interp(np.arange(len(boxes)), valid_idx, [boxes[i][k] for i in valid_idx])
    for k in range(3):
        arr[:, k] = medfilt(arr[:, k], kernel_size=5)
    return arr, len(valid_idx)


def compute_syncnet_scores(model, im_feat, cc_feat, start_f, end_f):
    im_sub = im_feat[start_f:end_f]
    if len(im_sub) < 2 * VSHIFT + 1:
        return None
    win = VSHIFT * 2 + 1
    ccp = torch.nn.functional.pad(cc_feat, (0, 0, VSHIFT, VSHIFT))
    dists = torch.stack(
        [
            torch.nn.functional.pairwise_distance(im_sub[[j]].repeat(win, 1), ccp[start_f + j:start_f + j + win])
            for j in range(len(im_sub))
        ],
        1,
    )
    mdist = dists.mean(1)
    minval, minidx = torch.min(mdist, 0)
    offset = VSHIFT - int(minidx)
    lse_c = float(torch.median(mdist) - minval)
    lse_d = float(minval)
    return offset, lse_c, lse_d


def main():
    sys.path.insert(0, SYNCNET_DIR)
    from SyncNetModel import S
    sys.path.insert(0, WAV2LIP_DIR)
    import face_detection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=device)

    model = S(num_layers_in_fc_layers=1024).to(device).eval()
    state = torch.load(f"{SYNCNET_DIR}/data/syncnet_v2.model", map_location="cpu")
    own = model.state_dict()
    for k, v in state.items():
        own[k].copy_(v)

    rows = ["video_id\tchunk\tstart_sec\tend_sec\tn_frames\tdetected_frames\toffset\tlse_c\tlse_d"]
    print(f"{'Video':12} {'Chunk':10} {'Frames':>7} {'Det':>6} | {'Offset':>6} {'LSE-C':>7} {'LSE-D':>7}")
    print("-" * 68)

    for vid in ("dkhdjANh1q8", "J_Rgg62vcwU"):
        vpath = f"{WORK_DIR}/{vid}_25fps.mp4"
        apath = f"{WORK_DIR}/{vid}_16k.wav"

        cap = cv2.VideoCapture(vpath)
        frames_bgr, frames_rgb = [], []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames_bgr.append(fr)
            frames_rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()

        boxes, n_det = detect_boxes_s3fd(frames_rgb, det)
        cropped = [crop_like_syncnet(fr, box) for fr, box in zip(frames_bgr, boxes)]

        sr, audio = wavfile.read(apath)
        mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, sr))])
        im = torch.from_numpy(np.stack(cropped, 3)[None].transpose(0, 3, 4, 1, 2).astype(np.float32))
        cc = torch.from_numpy(mfcc[None, None].astype(np.float32))

        last = min(len(cropped), audio.shape[0] // 640) - 5
        im_feat, cc_feat = [], []
        with torch.no_grad():
            for i in range(0, last, BATCH):
                r = range(i, min(last, i + BATCH))
                im_feat.append(model.forward_lip(torch.cat([im[:, :, v:v + 5] for v in r], 0).to(device)).cpu())
                cc_feat.append(model.forward_aud(torch.cat([cc[:, :, :, v * 4:v * 4 + 20] for v in r], 0).to(device)).cpu())
        im_feat, cc_feat = torch.cat(im_feat), torch.cat(cc_feat)

        chunks = [("full", 0, len(im_feat))]
        for s0 in range(0, len(im_feat), 750):  # 30s chunks at 25fps
            s1 = min(len(im_feat), s0 + 750)
            if s1 - s0 >= 2 * VSHIFT + 1:
                chunks.append((f"{s0//25:02d}-{s1//25:02d}s", s0, s1))

        for label, s0, s1 in chunks:
            res = compute_syncnet_scores(model, im_feat, cc_feat, s0, s1)
            if res is None:
                continue
            off, lsec, lsed = res
            print(f"{vid:12} {label:10} {s1-s0:7d} {n_det:6d} | {off:+6d} {lsec:7.3f} {lsed:7.3f}")
            rows.append(f"{vid}\t{label}\t{s0/25:.2f}\t{s1/25:.2f}\t{s1-s0}\t{n_det}\t{off}\t{lsec:.4f}\t{lsed:.4f}")

    os.makedirs(os.path.dirname(OUT_TSV), exist_ok=True)
    with open(OUT_TSV, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(f"\nSaved SyncNet results to {OUT_TSV}")


if __name__ == "__main__":
    main()
