#!/usr/bin/env python3
"""Prepare 25fps working videos, 16kHz mono wavs, normalized Tsou manifest, and noise list."""
import glob
import json
import os
import re
import subprocess
import wave
from formosan_core import canonicalize, inspect_text, post_tn

FFMPEG = "/opt/conda/envs/avhubert/bin/ffmpeg"
RAW_DIR = "/workspace/youtube_raw"
WORK_DIR = "/tmp/yt_work"
EVAL_DIR = "/workspace/youtube_eval"
NOISE_SRC = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/exp/noise/test_babble"

VIDEOS = [
    {
        "source_id": "dkhdjANh1q8",
        "mp4": f"{RAW_DIR}/dkhdjANh1q8.mp4",
        "vtt": f"{RAW_DIR}/dkhdjANh1q8.zh-TW-o5SKmngsnfw.vtt",
        "x_to_u_bar": True,
    },
    {
        "source_id": "J_Rgg62vcwU",
        "mp4": f"{RAW_DIR}/J_Rgg62vcwU.mp4",
        "vtt": f"{RAW_DIR}/J_Rgg62vcwU.zh-TW.vtt",
        "x_to_u_bar": False,
    },
]


def parse_vtt_tsou_lines(vtt_path: str) -> str:
    """Extract only the first (Tsou) text line of each VTT cue."""
    with open(vtt_path, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    tsou_chunks = []
    i = 0
    ts_re = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}\.\d{3}")
    while i < len(lines):
        if ts_re.match(lines[i].strip()):
            i += 1
            cue_lines = []
            while i < len(lines) and lines[i].strip():
                cue_lines.append(lines[i].strip())
                i += 1
            if cue_lines:
                tsou_chunks.append(cue_lines[0])
        else:
            i += 1
    return " ".join(tsou_chunks)


def main():
    os.makedirs(f"{WORK_DIR}/seg_mp4", exist_ok=True)
    os.makedirs(f"{WORK_DIR}/mms_fa_out", exist_ok=True)
    for d in ("scripts", "segments", "results", "noise"):
        os.makedirs(f"{EVAL_DIR}/{d}", exist_ok=True)

    manifest_path = f"{EVAL_DIR}/raw_manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for v in VIDEOS:
            sid = v["source_id"]
            vid_25 = f"{WORK_DIR}/{sid}_25fps.mp4"
            wav_16 = f"{WORK_DIR}/{sid}_16k.wav"

            print(f"[{sid}] Converting to 25fps + 16kHz mono wav...")
            subprocess.run(
                [FFMPEG, "-y", "-loglevel", "error", "-i", v["mp4"], "-r", "25",
                 "-c:v", "libx264", "-crf", "16", "-c:a", "aac", "-ar", "16000", "-ac", "1", vid_25],
                check=True,
            )
            subprocess.run(
                [FFMPEG, "-y", "-loglevel", "error", "-i", vid_25,
                 "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_16],
                check=True,
            )

            with wave.open(wav_16, "rb") as w:
                dur = round(w.getnframes() / float(w.getframerate()), 3)

            raw_tsou = parse_vtt_tsou_lines(v["vtt"])
            if v["x_to_u_bar"]:
                raw_tsou = raw_tsou.replace("x", "ʉ").replace("X", "Ʉ")

            clean_txt = canonicalize(raw_tsou, "tsu")
            post_txt = post_tn(clean_txt, "tsu")
            info = inspect_text(clean_txt, "tsu")

            print(f"  duration: {dur}s")
            print(f"  clean_text: {clean_txt}")
            print(f"  post_tn:    {post_txt}")
            print(f"  inspect:    {info}")

            rec = {
                "source_id": sid,
                "audio_path": wav_16,
                "video_25fps_path": vid_25,
                "clean_text": clean_txt,
                "post_tn_text": post_txt,
                "duration": dur,
                "lang": "tsu",
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    noise_wavs = sorted(glob.glob(f"{NOISE_SRC}/babble_*.wav"))
    assert noise_wavs, f"No babble wavs found in {NOISE_SRC}"
    for split in ("test", "valid"):
        with open(f"{EVAL_DIR}/noise/{split}.tsv", "w", encoding="utf-8") as nf:
            for p in noise_wavs:
                nf.write(p + "\n")
    print(f"Wrote {len(noise_wavs)} babble noise paths to {EVAL_DIR}/noise/{{test,valid}}.tsv")


if __name__ == "__main__":
    main()
