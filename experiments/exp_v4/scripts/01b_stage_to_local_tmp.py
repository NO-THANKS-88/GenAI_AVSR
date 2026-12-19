#!/usr/bin/env python3
"""Stage train/valid/test ROIs, WAVs, and babble WAVs from NAS to local /tmp NVMe."""

import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor

SRC_DATA_DIR = "/workspace/exp_v4/data"
SRC_NOISE_DIR = "/workspace/exp_v4/noise"
DST_CACHE_DIR = "/tmp/exp_v4/cached_data"
DST_DATA_DIR = "/workspace/exp_v4/data_local"
DST_NOISE_DIR = "/workspace/exp_v4/noise_local"


def copy_if_needed(task):
    src, dst = task
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def main():
    os.makedirs(DST_CACHE_DIR, exist_ok=True)
    os.makedirs(DST_DATA_DIR, exist_ok=True)
    os.makedirs(DST_NOISE_DIR, exist_ok=True)

    copy_tasks = {}

    for split in ("train", "valid", "test"):
        src_tsv = os.path.join(SRC_DATA_DIR, f"{split}.tsv")
        dst_tsv = os.path.join(DST_DATA_DIR, f"{split}.tsv")
        with open(src_tsv, "r", encoding="utf-8") as f:
            lines = f.readlines()
        out_lines = [lines[0]]
        for ln in lines[1:]:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            uid, vid, aud, nframes, nsamples = parts[:5]
            l_vid = os.path.join(DST_CACHE_DIR, "roi", os.path.basename(vid))
            l_aud = os.path.join(DST_CACHE_DIR, "audio", os.path.basename(aud))
            copy_tasks[vid] = (vid, l_vid)
            copy_tasks[aud] = (aud, l_aud)
            out_lines.append(f"{uid}\t{l_vid}\t{l_aud}\t{nframes}\t{nsamples}\n")
        with open(dst_tsv, "w", encoding="utf-8") as f:
            f.writelines(out_lines)

        wrd_src = os.path.realpath(os.path.join(SRC_DATA_DIR, f"{split}.wrd"))
        wrd_dst = os.path.join(DST_DATA_DIR, f"{split}.wrd")
        if os.path.lexists(wrd_dst):
            os.remove(wrd_dst)
        os.symlink(wrd_src, wrd_dst)

    dict_src = os.path.realpath(os.path.join(SRC_DATA_DIR, "dict.wrd.txt"))
    dict_dst = os.path.join(DST_DATA_DIR, "dict.wrd.txt")
    if os.path.lexists(dict_dst):
        os.remove(dict_dst)
    os.symlink(dict_src, dict_dst)

    for split in ("train", "valid"):
        src_tsv = os.path.join(SRC_NOISE_DIR, f"{split}.tsv")
        dst_tsv = os.path.join(DST_NOISE_DIR, f"{split}.tsv")
        with open(src_tsv, "r", encoding="utf-8") as f:
            paths = [ln.strip() for ln in f if ln.strip()]
        out_lines = []
        for p in paths:
            lp = os.path.join(DST_CACHE_DIR, "babble", os.path.basename(p))
            copy_tasks[p] = (p, lp)
            out_lines.append(lp + "\n")
        with open(dst_tsv, "w", encoding="utf-8") as f:
            f.writelines(out_lines)

    tasks = list(copy_tasks.values())
    print(f"Staging {len(tasks)} unique files to {DST_CACHE_DIR} with 16 threads...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as ex:
        copied = sum(1 for r in ex.map(copy_if_needed, tasks) if r)
    print(f"Done staging: {copied} newly copied, {len(tasks) - copied} already cached.", flush=True)

    random.seed(42)
    for split in ("train", "valid", "test"):
        with open(os.path.join(DST_DATA_DIR, f"{split}.tsv"), "r", encoding="utf-8") as f:
            rows = [ln.strip().split("\t") for ln in f.readlines()[1:] if ln.strip()]
        for r in random.sample(rows, min(10, len(rows))):
            assert os.path.exists(r[1]) and os.path.exists(r[2]), r
        print(f"Verified 10 sampled local paths in data_local/{split}.tsv")


if __name__ == "__main__":
    main()
