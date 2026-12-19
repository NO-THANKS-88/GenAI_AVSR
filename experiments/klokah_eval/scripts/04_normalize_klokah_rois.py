#!/usr/bin/env python3
"""Normalize Klokah ROI brightness/contrast to match train_30h (mean=108.0, std=42.0)."""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, "/workspace/SynthAVSR/avhubert")
from preparation.align_mouth import write_video_ffmpeg  # noqa: E402

FFMPEG = "/opt/conda/envs/avhubert/bin/ffmpeg"
EVAL_DIR = "/workspace/klokah_eval"
SRC_ROOT = f"{EVAL_DIR}/segments_raw"
DST_ROOT = f"{EVAL_DIR}/segments_norm"
DICT_SRC = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/dict.wrd.txt"

TARGET_MEAN = 108.0
TARGET_STD = 42.0


def read_bgr_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def gray_stats(frames):
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    sharp = float(np.mean([cv2.Laplacian(g, cv2.CV_64F).var() for g in grays[:30]]))
    return float(grays.mean()), float(grays.std()), sharp


def main():
    os.makedirs(DST_ROOT, exist_ok=True)
    with open(f"{SRC_ROOT}/test.tsv", encoding="utf-8") as f:
        hdr = f.readline()
        tsv_lines = [l.rstrip("\n") for l in f if l.strip()]
    with open(f"{SRC_ROOT}/test.wrd", encoding="utf-8") as f:
        wrd_lines = [l.rstrip("\n") for l in f if l.strip()]
    with open(f"{SRC_ROOT}/segments_meta.tsv", encoding="utf-8") as f:
        meta_hdr = f.readline()
        meta_lines = [l.rstrip("\n") for l in f if l.strip()]

    b_m, b_s, b_sh = [], [], []
    a_m, a_s, a_sh = [], [], []
    new_tsv = []

    for line in tsv_lines:
        seg_id, roi_src, wav_src, n_vid_s, n_aud_s = line.split("\t")
        n_vid = int(n_vid_s)
        dst_seg = f"{DST_ROOT}/{seg_id}"
        os.makedirs(dst_seg, exist_ok=True)
        roi_dst = f"{dst_seg}/roi.mp4"

        frames = read_bgr_frames(roi_src)
        assert len(frames) == n_vid, f"{seg_id}: read {len(frames)} != {n_vid}"
        m0, s0, sh0 = gray_stats(frames)
        b_m.append(m0); b_s.append(s0); b_sh.append(sh0)

        scale = TARGET_STD / max(s0, 1e-6)
        norm_frames = [
            np.clip((fr.astype(np.float32) - m0) * scale + TARGET_MEAN, 0, 255).astype(np.uint8)
            for fr in frames
        ]
        write_video_ffmpeg(norm_frames, roi_dst, FFMPEG)

        out_frames = read_bgr_frames(roi_dst)
        assert len(out_frames) == n_vid, f"{seg_id}: wrote {len(out_frames)} != {n_vid}"
        m1, s1, sh1 = gray_stats(out_frames)
        a_m.append(m1); a_s.append(s1); a_sh.append(sh1)

        for fn in ("clip.wav", "ref.txt"):
            s_p = f"{SRC_ROOT}/{seg_id}/{fn}"
            d_p = f"{dst_seg}/{fn}"
            if os.path.lexists(d_p):
                os.unlink(d_p)
            os.symlink(s_p, d_p)

        new_tsv.append(f"{seg_id}\t{roi_dst}\t{dst_seg}/clip.wav\t{n_vid}\t{n_aud_s}")

    with open(f"{DST_ROOT}/test.tsv", "w", encoding="utf-8") as f:
        f.write(hdr + "\n".join(new_tsv) + "\n")
    with open(f"{DST_ROOT}/test.wrd", "w", encoding="utf-8") as f:
        f.write("\n".join(wrd_lines) + "\n")
    with open(f"{DST_ROOT}/segments_meta.tsv", "w", encoding="utf-8") as f:
        f.write(meta_hdr + "\n".join(meta_lines) + "\n")
    dict_dst = f"{DST_ROOT}/dict.wrd.txt"
    if os.path.lexists(dict_dst):
        os.unlink(dict_dst)
    os.symlink(DICT_SRC, dict_dst)

    print(
        f"[segments_norm] {len(new_tsv)} clips | "
        f"before mean={np.mean(b_m):.1f}, std={np.mean(b_s):.1f}, sharpness={np.mean(b_sh):.1f} -> "
        f"after mean={np.mean(a_m):.1f}, std={np.mean(a_s):.1f}, sharpness={np.mean(a_sh):.1f}"
    )


if __name__ == "__main__":
    main()
