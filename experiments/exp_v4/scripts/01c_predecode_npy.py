#!/usr/bin/env python3
"""Pre-decode staged local .mp4 ROIs to uncompressed uint8 .npy arrays and update data_local manifests."""

import os
import random
from concurrent.futures import ProcessPoolExecutor
import numpy as np

DATA_LOCAL_DIR = "/workspace/exp_v4/data_local"
NPY_DIR = "/tmp/exp_v4/cached_data/roi_npy"


def decode_one(item):
    mp4_path, npy_path = item
    if os.path.exists(npy_path) and os.path.getsize(npy_path) > 0:
        return True, None
    import cv2
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        return False, mp4_path
    arr = np.stack(frames).astype(np.uint8, copy=False)
    tmp_path = npy_path + ".tmp.npy"
    np.save(tmp_path, arr)
    os.replace(tmp_path, npy_path)
    return True, None


def main():
    os.makedirs(NPY_DIR, exist_ok=True)
    jobs = {}
    split_rows = {}

    for split in ("train", "valid", "test"):
        tsv_path = os.path.join(DATA_LOCAL_DIR, f"{split}.tsv")
        with open(tsv_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        header = lines[0]
        new_lines = [header]
        for ln in lines[1:]:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            uid, vid, aud, nframes, nsamples = parts[:5]
            stem = os.path.splitext(os.path.basename(vid))[0]
            npy_path = os.path.join(NPY_DIR, f"{stem}.npy")
            if vid.endswith(".mp4"):
                jobs[vid] = (vid, npy_path)
            elif vid.endswith(".npy"):
                # Already updated on a prior run; look up original staged mp4 if needed
                orig_mp4 = os.path.join("/tmp/exp_v4/cached_data/roi", f"{stem}.mp4")
                if os.path.exists(orig_mp4):
                    jobs[orig_mp4] = (orig_mp4, npy_path)
            new_lines.append(f"{uid}\t{npy_path}\t{aud}\t{nframes}\t{nsamples}\n")
        split_rows[split] = (tsv_path, new_lines)

    task_list = list(jobs.values())
    print(f"Pre-decoding {len(task_list)} unique .mp4 ROIs to {NPY_DIR} (8 workers)...", flush=True)
    failed = []
    done = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for ok, err_path in ex.map(decode_one, task_list, chunksize=32):
            done += 1
            if not ok:
                failed.append(err_path)
            if done % 3000 == 0:
                print(f"Decoded {done}/{len(task_list)} (failed={len(failed)})", flush=True)

    print(f"Finished decoding {done} clips (failed={len(failed)})", flush=True)
    if failed:
        raise RuntimeError(f"Failed decoding {len(failed)} clips: {failed[:5]}")

    for split, (tsv_path, new_lines) in split_rows.items():
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)

    random.seed(42)
    for split in ("train", "valid", "test"):
        with open(os.path.join(DATA_LOCAL_DIR, f"{split}.tsv"), "r", encoding="utf-8") as f:
            rows = [ln.strip().split("\t") for ln in f.readlines()[1:] if ln.strip()]
        for r in random.sample(rows, min(10, len(rows))):
            arr = np.load(r[1])
            assert arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[0] > 0, (r[1], arr.dtype, arr.shape)
        print(f"Verified 10 sampled uint8 3D .npy files in data_local/{split}.tsv")


if __name__ == "__main__":
    main()
