#!/usr/bin/env python3
"""Remap /mnt/usr1/cyc/GAN/ paths in train_30h and train_babble manifests to NAS paths."""

import os
import random

SRC_DATA_DIR = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h"
SRC_NOISE_DIR = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/exp/noise/train_babble"
DST_DATA_DIR = "/workspace/exp_v4/data"
DST_NOISE_DIR = "/workspace/exp_v4/noise"

OLD_PREFIX = "/mnt/usr1/cyc/GAN/"
NEW_PREFIX = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/"


def remap_file(src_path: str, dst_path: str):
    with open(src_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    out_lines = [ln.replace(OLD_PREFIX, NEW_PREFIX) for ln in lines]
    with open(dst_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)
    return len(out_lines)


def main():
    os.makedirs(DST_DATA_DIR, exist_ok=True)
    os.makedirs(DST_NOISE_DIR, exist_ok=True)

    for split in ("train", "valid", "test"):
        n = remap_file(os.path.join(SRC_DATA_DIR, f"{split}.tsv"), os.path.join(DST_DATA_DIR, f"{split}.tsv"))
        print(f"data/{split}.tsv: {n} lines")
        wrd_src = os.path.join(SRC_DATA_DIR, f"{split}.wrd")
        wrd_dst = os.path.join(DST_DATA_DIR, f"{split}.wrd")
        if os.path.lexists(wrd_dst):
            os.remove(wrd_dst)
        os.symlink(wrd_src, wrd_dst)

    dict_src = os.path.join(SRC_DATA_DIR, "dict.wrd.txt")
    dict_dst = os.path.join(DST_DATA_DIR, "dict.wrd.txt")
    if os.path.lexists(dict_dst):
        os.remove(dict_dst)
    os.symlink(dict_src, dict_dst)

    for split in ("train", "valid"):
        n = remap_file(os.path.join(SRC_NOISE_DIR, f"{split}.tsv"), os.path.join(DST_NOISE_DIR, f"{split}.tsv"))
        print(f"noise/{split}.tsv: {n} lines")

    # Verify sampled paths exist on disk
    random.seed(42)
    for split in ("train", "valid", "test"):
        with open(os.path.join(DST_DATA_DIR, f"{split}.tsv"), "r", encoding="utf-8") as f:
            rows = [ln.strip().split("\t") for ln in f.readlines()[1:] if ln.strip()]
        sample = random.sample(rows, min(10, len(rows)))
        for row in sample:
            vid_path, aud_path = row[1], row[2]
            assert os.path.exists(vid_path), f"Missing video: {vid_path}"
            assert os.path.exists(aud_path), f"Missing audio: {aud_path}"
        print(f"Verified 10 sampled video+audio pairs in data/{split}.tsv")

    for split in ("train", "valid"):
        with open(os.path.join(DST_NOISE_DIR, f"{split}.tsv"), "r", encoding="utf-8") as f:
            paths = [ln.strip() for ln in f.readlines() if ln.strip()]
        for p in random.sample(paths, min(10, len(paths))):
            assert os.path.exists(p), f"Missing noise wav: {p}"
        print(f"Verified 10 sampled wav paths in noise/{split}.tsv")


if __name__ == "__main__":
    main()
