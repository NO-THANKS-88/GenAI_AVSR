#!/usr/bin/env python3
"""Measure SyncNet offset, LSE-C, and LSE-D on active-speaker Klokah segments."""
import os
import sys
from collections import defaultdict
import cv2
import numpy as np
import python_speech_features
import torch
from scipy.io import wavfile
from scipy.signal import medfilt

SYNCNET_DIR = "/workspace/syncnet_python"
WAV2LIP_DIR = "/workspace/SynthAVSR/Wav2Lip"
WORK_DIR = "/tmp/klokah_work"
SEG_META = "/workspace/klokah_eval/segments_raw/segments_meta.tsv"
OUT_TSV = "/workspace/klokah_eval/results/syncnet_klokah.tsv"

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
    if not valid_idx:
        return None, 0
    arr = np.zeros((len(boxes), 3), dtype=np.float32)
    for k in range(3):
        arr[:, k] = np.interp(np.arange(len(boxes)), valid_idx, [boxes[i][k] for i in valid_idx])
    for k in range(3):
        arr[:, k] = medfilt(arr[:, k], kernel_size=5)
    return arr, len(valid_idx)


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

    with open(SEG_META, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        meta = [dict(zip(hdr, l.rstrip("\n").split("\t"))) for l in f if l.strip()]

    rows = ["seg_id\tsource_id\tactive_side\tn_frames\toffset\tlse_c\tlse_d"]
    by_vid = defaultdict(list)

    for m in meta:
        seg_id = m["seg_id"]
        vid = m["source_id"]
        mp4 = f"{WORK_DIR}/seg_mp4/{seg_id}.mp4"
        wav = f"/workspace/klokah_eval/segments_raw/{seg_id}/clip.wav"

        cap = cv2.VideoCapture(mp4)
        fbgr, frgb = [], []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fbgr.append(fr)
            frgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()

        boxes, n_det = detect_boxes_s3fd(frgb, det)
        if boxes is None:
            continue
        cropped = [crop_like_syncnet(fr, b) for fr, b in zip(fbgr, boxes)]
        sr, audio = wavfile.read(wav)
        mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, sr))])
        im = torch.from_numpy(np.stack(cropped, 3)[None].transpose(0, 3, 4, 1, 2).astype(np.float32))
        cc = torch.from_numpy(mfcc[None, None].astype(np.float32))

        last = min(len(cropped), audio.shape[0] // 640) - 5
        if last < 2 * VSHIFT + 1:
            continue
        im_feat, cc_feat = [], []
        with torch.no_grad():
            for i in range(0, last, BATCH):
                r = range(i, min(last, i + BATCH))
                im_feat.append(model.forward_lip(torch.cat([im[:, :, v:v + 5] for v in r], 0).to(device)).cpu())
                cc_feat.append(model.forward_aud(torch.cat([cc[:, :, :, v * 4:v * 4 + 20] for v in r], 0).to(device)).cpu())
        im_feat, cc_feat = torch.cat(im_feat), torch.cat(cc_feat)
        win = VSHIFT * 2 + 1
        ccp = torch.nn.functional.pad(cc_feat, (0, 0, VSHIFT, VSHIFT))
        dists = torch.stack(
            [torch.nn.functional.pairwise_distance(im_feat[[i]].repeat(win, 1), ccp[i:i + win]) for i in range(len(im_feat))],
            1,
        )
        mdist = dists.mean(1)
        minval, minidx = torch.min(mdist, 0)
        offset = VSHIFT - int(minidx)
        lsec = float(torch.median(mdist) - minval)
        lsed = float(minval)

        rows.append(f"{seg_id}\t{vid}\t{m['active_side']}\t{len(im_feat)}\t{offset}\t{lsec:.4f}\t{lsed:.4f}")
        by_vid[vid].append((offset, lsec, lsed))

    with open(OUT_TSV, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")

    print(f"{'Video':12} {'Clips':>5} | {'MedOff':>6} {'Offsets':>20} | {'Mean LSE-C':>10} {'Mean LSE-D':>10}")
    print("-" * 74)
    all_off, all_c, all_d = [], [], []
    for vid, vals in by_vid.items():
        offs = [v[0] for v in vals]
        cs = [v[1] for v in vals]
        ds = [v[2] for v in vals]
        all_off.extend(offs); all_c.extend(cs); all_d.extend(ds)
        print(f"{vid:12} {len(vals):5d} | {np.median(offs):+6.1f} {str(sorted(set(offs))):>20} | {np.mean(cs):10.3f} {np.mean(ds):10.3f}")
    print(f"{'ALL':12} {len(all_off):5d} | {np.median(all_off):+6.1f} {'':>20} | {np.mean(all_c):10.3f} {np.mean(all_d):10.3f}")
    print(f"Saved {OUT_TSV}")


if __name__ == "__main__":
    main()
