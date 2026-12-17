#!/usr/bin/env python3
"""Create brightness/contrast-normalized ROI datasets matching train_30h (mean=108, std=42)."""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, "/workspace/SynthAVSR/avhubert")
from preparation.align_mouth import write_video_ffmpeg  # noqa: E402

FFMPEG = "/opt/conda/envs/avhubert/bin/ffmpeg"
EVAL_DIR = "/workspace/youtube_eval"
DICT_SRC = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/dict.wrd.txt"

TARGET_MEAN = 108.0
TARGET_STD = 42.0

PAIRS = [
    (f"{EVAL_DIR}/segments",       f"{EVAL_DIR}/segments_norm"),
    (f"{EVAL_DIR}/segments_short", f"{EVAL_DIR}/segments_short_norm"),
]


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
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    return float(grays.mean()), float(grays.std())


def main():
    for src_root, dst_root in PAIRS:
        os.makedirs(dst_root, exist_ok=True)
        with open(f"{src_root}/test.tsv", encoding="utf-8") as f:
            hdr = f.readline()
            tsv_lines = [l.rstrip("\n") for l in f if l.strip()]
        with open(f"{src_root}/test.wrd", encoding="utf-8") as f:
            wrd_lines = [l.rstrip("\n") for l in f if l.strip()]
        with open(f"{src_root}/segments_meta.tsv", encoding="utf-8") as f:
            meta_hdr = f.readline()
            meta_lines = [l.rstrip("\n") for l in f if l.strip()]

        before_means, before_stds = [], []
        after_means, after_stds = [], []
        new_tsv = []

        for line in tsv_lines:
            seg_id, roi_src, wav_src, n_vid_s, n_aud_s = line.split("\t")
            n_vid = int(n_vid_s)
            dst_seg = f"{dst_root}/{seg_id}"
            os.makedirs(dst_seg, exist_ok=True)
            roi_dst = f"{dst_seg}/roi.mp4"

            frames = read_bgr_frames(roi_src)
            assert len(frames) == n_vid, f"{seg_id}: read {len(frames)} != {n_vid}"
            m0, s0 = gray_stats(frames)
            before_means.append(m0)
            before_stds.append(s0)

            scale = TARGET_STD / max(s0, 1e-6)
            norm_frames = [
                np.clip((fr.astype(np.float32) - m0) * scale + TARGET_MEAN, 0, 255).astype(np.uint8)
                for fr in frames
            ]
            write_video_ffmpeg(norm_frames, roi_dst, FFMPEG)

            out_frames = read_bgr_frames(roi_dst)
            assert len(out_frames) == n_vid, f"{seg_id}: wrote {len(out_frames)} != {n_vid}"
            m1, s1 = gray_stats(out_frames)
            after_means.append(m1)
            after_stds.append(s1)

            for fn in ("clip.wav", "ref.txt"):
                s_p = f"{src_root}/{seg_id}/{fn}"
                d_p = f"{dst_seg}/{fn}"
                if os.path.lexists(d_p):
                    os.unlink(d_p)
                os.symlink(s_p, d_p)

            new_tsv.append(f"{seg_id}\t{roi_dst}\t{dst_seg}/clip.wav\t{n_vid}\t{n_aud_s}")

        with open(f"{dst_root}/test.tsv", "w", encoding="utf-8") as f:
            f.write(hdr + "\n".join(new_tsv) + "\n")
        with open(f"{dst_root}/test.wrd", "w", encoding="utf-8") as f:
            f.write("\n".join(wrd_lines) + "\n")
        with open(f"{dst_root}/segments_meta.tsv", "w", encoding="utf-8") as f:
            f.write(meta_hdr + "\n".join(meta_lines) + "\n")
        dict_dst = f"{dst_root}/dict.wrd.txt"
        if os.path.lexists(dict_dst):
            os.unlink(dict_dst)
        os.symlink(DICT_SRC, dict_dst)

        print(
            f"[{os.path.basename(dst_root)}] {len(new_tsv)} clips | "
            f"before mean={np.mean(before_means):.1f}, std={np.mean(before_stds):.1f} -> "
            f"after mean={np.mean(after_means):.1f}, std={np.mean(after_stds):.1f}"
        )


if __name__ == "__main__":
    main()
