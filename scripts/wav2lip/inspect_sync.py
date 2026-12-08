#!/usr/bin/env python
"""
檢查 SyncNet 分數的分布：依說話者（＝人臉）分組、offset 分布，並挑出高分與低分影片各幾支，
做成有聲音的預覽檔，方便用眼睛確認分數是不是真的反映嘴型品質。

用法：
  conda activate wav2lip
  python inspect_sync.py
"""
import collections
import os
import subprocess

import numpy as np

# ======================== 設定區（只要改這裡） ========================
SCORES = "~/GAN/exp/sync/sync_scores.tsv"
LIST = "~/GAN/data/lists_v2/train_30h.tsv"
SYNTH_DIR = "~/GAN/data/tsou/synth"
OUT_DIR = "~/GAN/exp/sync/preview"
N_PREVIEW = 3                   # 高分、低分各做幾支預覽
# =====================================================================


def x(p):
    return os.path.expanduser(p)


def main():
    spk = {l.split("\t")[0]: l.split("\t")[2] for l in open(x(LIST), encoding="utf-8") if l.strip()}
    face = dict(l.rstrip("\n").split("\t") for l in open(f"{x(SYNTH_DIR)}/face_map.tsv") if l.strip())
    rows = [l.rstrip("\n").split("\t") for l in open(x(SCORES))][1:]
    rows = [(u, int(o), float(c), float(d)) for u, o, c, d in rows]

    offs = collections.Counter(o for _, o, _, _ in rows)
    print("offset 分布（前 10 名）：", offs.most_common(10))
    hi = [r for r in rows if r[2] >= 6]
    if hi:
        print("LSE-C ≥ 6 的影片，offset 分布：", collections.Counter(o for _, o, _, _ in hi).most_common(5))

    by = collections.defaultdict(list)
    for u, o, c, d in rows:
        by[spk.get(u, "?")].append(c)
    print(f"\n{'說話者':8}{'句數':>7}{'LSE-C 平均':>12}{'LSE-C 中位數':>14}  人臉照片")
    for s, cs in sorted(by.items(), key=lambda kv: np.mean(kv[1])):
        print(f"{s:8}{len(cs):7}{np.mean(cs):12.2f}{np.median(cs):14.2f}  {os.path.basename(face.get(s, '?'))}")

    os.makedirs(x(OUT_DIR), exist_ok=True)
    ranked = sorted(rows, key=lambda r: r[2])
    picks = [("low", r) for r in ranked[:N_PREVIEW]] + [("high", r) for r in ranked[-N_PREVIEW:]]
    print("\n預覽檔（有聲音，可下載來看）：")
    for tag, (u, o, c, d) in picks:
        out = f"{x(OUT_DIR)}/{tag}_C{c:.1f}_{u}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{x(SYNTH_DIR)}/video/{u}.mp4",
                        "-i", f"{x(SYNTH_DIR)}/audio/{u}.wav", "-c:v", "copy", "-c:a", "aac", "-shortest", out])
        print(f"  {tag:4} LSE-C {c:5.2f}  offset {o:3}  說話者 {spk.get(u, '?'):5}  {out}")


if __name__ == "__main__":
    main()
