#!/usr/bin/env python3
"""Slice 25fps videos by short (3-7s) MMS-FA segments, run prep_one_clip.py, and build manifest."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import wave
import cv2

FFMPEG = "/opt/conda/envs/avhubert/bin/ffmpeg"
PREP_SCRIPT = "/workspace/SynthAVSR/avhubert/prep_one_clip.py"
WORK_DIR = "/tmp/yt_work"
EVAL_DIR = "/workspace/youtube_eval"
SEG_JSONL = f"{EVAL_DIR}/results/mms_fa_segments_short.jsonl"
SEG_ROOT = f"{EVAL_DIR}/segments_short"
DICT_SRC = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/dict.wrd.txt"


def process_one(args):
    s, norm_info, env_av = args
    seg_id = s["id"]
    vid_id = s["source_id"][:-4] if s["source_id"].endswith("_16k") else s["source_id"]
    src_mp4 = f"{WORK_DIR}/{vid_id}_25fps.mp4"
    seg_mp4 = f"{WORK_DIR}/seg_mp4_short/{seg_id}.mp4"
    out_dir = f"{SEG_ROOT}/{seg_id}"
    os.makedirs(out_dir, exist_ok=True)

    roi_path = f"{out_dir}/roi.mp4"
    wav_path = f"{out_dir}/clip.wav"
    if not (os.path.isfile(roi_path) and os.path.isfile(wav_path) and os.path.getsize(roi_path) > 0):
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", src_mp4,
             "-ss", f"{s['start']:.4f}", "-to", f"{s['end']:.4f}",
             "-r", "25", "-c:v", "libx264", "-crf", "16",
             "-c:a", "aac", "-ar", "16000", "-ac", "1", seg_mp4],
            check=True,
        )
        res = subprocess.run(
            ["/opt/conda/envs/avhubert/bin/python", PREP_SCRIPT, seg_mp4, "--out_dir", out_dir],
            env=env_av, capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"prep_one_clip failed for {seg_id}:\n{res.stdout}\n{res.stderr}")

    clip_mp4 = f"{out_dir}/clip.mp4"
    if os.path.isfile(clip_mp4):
        os.remove(clip_mp4)

    n_video = int(cv2.VideoCapture(roi_path).get(cv2.CAP_PROP_FRAME_COUNT))
    with wave.open(wav_path, "rb") as w:
        n_audio = w.getnframes()

    diff = abs(n_audio / 640.0 - n_video)
    print(f"[{seg_id}] {s['start']:.2f}-{s['end']:.2f}s ({s['duration']:.2f}s) | n_video={n_video}, n_audio={n_audio} ({n_audio/640.0:.1f}f), diff={diff:.2f}")
    assert 0 < n_video <= 300, f"{seg_id}: n_video={n_video} exceeds 300!"
    assert diff <= 10, f"{seg_id}: A/V frame diff {diff:.2f} > 10!"

    ref_text = norm_info["post_tn"]
    has_digits = norm_info["has_digits"]
    with open(f"{out_dir}/ref.txt", "w", encoding="utf-8") as rf:
        rf.write(ref_text + "\n")

    return (
        f"{seg_id}\t{roi_path}\t{wav_path}\t{n_video}\t{n_audio}",
        ref_text,
        f"{seg_id}\t{vid_id}\t{s['start']:.4f}\t{s['end']:.4f}\t{s['duration']:.3f}\t"
        f"{n_video}\t{n_audio}\t{s['align_score']:.4f}\t{int(has_digits)}\t{ref_text}",
    )


def main():
    os.makedirs(f"{WORK_DIR}/seg_mp4_short", exist_ok=True)
    os.makedirs(SEG_ROOT, exist_ok=True)
    with open(SEG_JSONL, encoding="utf-8") as f:
        segs = [json.loads(line) for line in f if line.strip()]

    norm_cmd = [
        "/opt/conda/bin/python", "-c",
        (
            "import sys, json; from formosan_core import post_tn, inspect_text; "
            "segs=[json.loads(l) for l in sys.stdin if l.strip()]; "
            "out=[{'id':s['id'],'post_tn':post_tn(s['text'],'tsu'),'has_digits':inspect_text(s['text'],'tsu').has_digits} for s in segs]; "
            "print(json.dumps(out, ensure_ascii=False))"
        ),
    ]
    env311 = dict(os.environ, PYTHONPATH="/workspace/formosan-data-core/src")
    res = subprocess.run(
        norm_cmd,
        input="\n".join(json.dumps(s, ensure_ascii=False) for s in segs),
        text=True, capture_output=True, check=True, env=env311,
    )
    norm_map = {x["id"]: x for x in json.loads(res.stdout)}
    env_av = dict(os.environ, PATH=f"/opt/conda/envs/avhubert/bin:{os.environ.get('PATH', '')}")

    jobs = [(s, norm_map[s["id"]], env_av) for s in segs]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(process_one, jobs))

    with open(f"{SEG_ROOT}/test.tsv", "w", encoding="utf-8") as f:
        f.write("/\n" + "\n".join(r[0] for r in results) + "\n")
    with open(f"{SEG_ROOT}/test.wrd", "w", encoding="utf-8") as f:
        f.write("\n".join(r[1] for r in results) + "\n")
    with open(f"{SEG_ROOT}/segments_meta.tsv", "w", encoding="utf-8") as f:
        f.write("seg_id\tsource_id\tstart_sec\tend_sec\tdur_sec\tn_video\tn_audio\talign_score\thas_digits\tref_text\n")
        f.write("\n".join(r[2] for r in results) + "\n")

    dict_dst = f"{SEG_ROOT}/dict.wrd.txt"
    if os.path.lexists(dict_dst):
        os.unlink(dict_dst)
    os.symlink(DICT_SRC, dict_dst)
    print(f"\nPrepared {len(results)} short segments cleanly in {SEG_ROOT}!")


if __name__ == "__main__":
    main()
