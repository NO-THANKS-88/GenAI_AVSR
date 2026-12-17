#!/usr/bin/env python3
"""Active-speaker detection (Left Female vs Right Male), half-crop slicing, and prep_one_clip.py."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import wave

import cv2
import dlib
import numpy as np
from scipy.io import wavfile
import torch
import torchaudio

FFMPEG = "/opt/conda/envs/avhubert/bin/ffmpeg"
PREP_SCRIPT = "/workspace/SynthAVSR/avhubert/prep_one_clip.py"
PREDICTOR_PATH = "/workspace/SynthAVSR/avhubert/data/misc/shape_predictor_68_face_landmarks.dat"
DICT_SRC = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/dict.wrd.txt"

EVAL_DIR = "/workspace/klokah_eval"
SEL_JSONL = f"{EVAL_DIR}/results/selected_6_utts.jsonl"
ACTIVE_TSV = f"{EVAL_DIR}/results/active_speaker_6.tsv"
SEG_ROOT = f"{EVAL_DIR}/segments_raw"
WORK_DIR = "/tmp/klokah_work"


def compute_mar(shape):
    # Inner lip landmarks: 60..67
    pts = np.array([(shape.part(i).x, shape.part(i).y) for i in range(60, 68)], dtype=np.float32)
    horiz = max(float(np.linalg.norm(pts[0] - pts[4])), 1.0)
    v1 = float(np.linalg.norm(pts[1] - pts[7]))
    v2 = float(np.linalg.norm(pts[2] - pts[6]))
    v3 = float(np.linalg.norm(pts[3] - pts[5]))
    return (v1 + v2 + v3) / (3.0 * horiz)


def estimate_f0(wav_tensor, st_sec, en_sec, sr=16000):
    s0 = max(0, int(st_sec * sr))
    s1 = min(wav_tensor.shape[-1], int(en_sec * sr))
    seg = wav_tensor[:, s0:s1]
    if seg.shape[-1] < int(0.4 * sr):
        return 150.0
    pitch = torchaudio.functional.detect_pitch_frequency(seg, sample_rate=sr).squeeze(0).numpy()
    # Energy mask per 10ms frame
    hop = int(0.01 * sr)
    n_fr = len(pitch)
    rms = np.array([
        float(torch.sqrt(torch.mean(seg[:, i * hop:min(seg.shape[-1], (i + 1) * hop)] ** 2)))
        for i in range(n_fr)
    ])
    thr = np.percentile(rms, 35) if len(rms) else 0.0
    valid = pitch[(rms >= thr) & (pitch >= 75.0) & (pitch <= 350.0)]
    if len(valid) == 0:
        valid = pitch[(pitch >= 75.0) & (pitch <= 350.0)]
    return float(np.median(valid)) if len(valid) > 0 else 150.0


def analyze_video_utts(args):
    vid, utts = args
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(PREDICTOR_PATH)
    vpath = f"{WORK_DIR}/25fps/{vid}_25fps.mp4"
    apath = f"{WORK_DIR}/25fps/{vid}_16k.wav"
    sr, audio_np = wavfile.read(apath)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    wav_tensor = torch.from_numpy(audio_np.astype(np.float32) / 32768.0).unsqueeze(0)

    cap = cv2.VideoCapture(vpath)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    half_w = w // 2

    # Sequential single-pass decode at ~8 fps (every 3rd frame) only within [min_f, max_f]
    utt_ranges = [(max(0, int(u["start"] * fps)), min(nframes - 1, int(u["end"] * fps))) for u in utts]
    min_f = min(a for a, _ in utt_ranges)
    max_f = max(b for _, b in utt_ranges)
    mars_L_list = [[] for _ in utts]
    mars_R_list = [[] for _ in utts]
    boxes_L, boxes_R = [], []

    fi = 0
    while fi <= max_f:
        if fi < min_f or (fi % 3 != 0):
            if not cap.grab():
                break
            fi += 1
            continue
        ok, fr = cap.read()
        if not ok:
            break
        active_indices = [idx for idx, (a, b) in enumerate(utt_ranges) if a <= fi <= b]
        if active_indices:
            for side_idx, side_img, box_list in (
                (0, fr[:, :half_w], boxes_L),
                (1, fr[:, half_w:], boxes_R),
            ):
                gray = cv2.cvtColor(side_img, cv2.COLOR_BGR2GRAY)
                rects = detector(gray, 0)
                if rects:
                    r = max(rects, key=lambda x: x.width() * x.height())
                    shape = predictor(gray, r)
                    mar = compute_mar(shape)
                    box_list.append(((r.left() + r.right()) / 2.0, (r.top() + r.bottom()) / 2.0, r.width(), r.height()))
                    for idx in active_indices:
                        if side_idx == 0:
                            mars_L_list[idx].append(mar)
                        else:
                            mars_R_list[idx].append(mar)
        fi += 1
    cap.release()

    analyzed = []
    for idx, u in enumerate(utts):
        mars_L = mars_L_list[idx]
        mars_R = mars_R_list[idx]
        mad_L = float(np.mean(np.abs(np.diff(mars_L)))) if len(mars_L) >= 2 else 0.0
        mad_R = float(np.mean(np.abs(np.diff(mars_R)))) if len(mars_R) >= 2 else 0.0
        var_L = float(np.var(mars_L)) if len(mars_L) >= 2 else 0.0
        var_R = float(np.var(mars_R)) if len(mars_R) >= 2 else 0.0
        vis_score = ((mad_L + 2.0 * np.sqrt(var_L)) - (mad_R + 2.0 * np.sqrt(var_R))) / (
            (mad_L + 2.0 * np.sqrt(var_L)) + (mad_R + 2.0 * np.sqrt(var_R)) + 1e-8
        )
        f0_hz = estimate_f0(wav_tensor, u["start"], u["end"], sr)
        analyzed.append({
            **u,
            "mad_L": mad_L, "mad_R": mad_R,
            "var_L": var_L, "var_R": var_R,
            "n_det_L": len(mars_L), "n_det_R": len(mars_R),
            "vis_score": vis_score,
            "f0_hz": f0_hz,
        })

    # Check per-video F0 distribution & correlation with visual score
    f0s = np.array([a["f0_hz"] for a in analyzed], dtype=np.float32)
    vis = np.array([a["vis_score"] for a in analyzed], dtype=np.float32)
    f0_mid = float(np.median(f0s))
    f0_std = max(float(np.std(f0s)), 15.0)
    corr = float(np.corrcoef(vis, f0s)[0, 1]) if len(analyzed) >= 3 and np.std(vis) > 0 and np.std(f0s) > 0 else 1.0
    polarity = 1.0 if corr >= 0 else -1.0

    # Compute tight-enough 640x720 crop inside each 960x1080 half around speaker's median face center
    crop_w, crop_h = min(640, half_w), min(720, h)
    def make_crop_str(x_off, blist):
        if blist:
            cx = float(np.median([b[0] for b in blist]))
            cy = float(np.median([b[1] for b in blist]))
            lx = int(max(0, min(half_w - crop_w, cx - crop_w / 2)))
            ly = int(max(0, min(h - crop_h, cy - crop_h / 2)))
            return f"crop={crop_w}:{crop_h}:{x_off + lx}:{ly}"
        return f"crop={half_w}:{h}:{x_off}:0"

    crop_L = make_crop_str(0, boxes_L)
    crop_R = make_crop_str(half_w, boxes_R)

    print(f"\n=== Video {vid}: {len(analyzed)} utts | f0_mid={f0_mid:.1f}Hz, vis-f0 corr={corr:+.2f} | crop_L={crop_L}, crop_R={crop_R} ===")
    for a in analyzed:
        aud_z = (a["f0_hz"] - f0_mid) / f0_std
        vis_side = "LEFT" if a["vis_score"] >= 0 else "RIGHT"
        aud_side = "LEFT" if (polarity * aud_z) >= 0 else "RIGHT"
        comb = a["vis_score"] + 0.5 * polarity * aud_z
        active_side = "LEFT" if comb >= 0 else "RIGHT"
        agree = (vis_side == aud_side)
        a.update({
            "vis_side": vis_side,
            "aud_side": aud_side,
            "agree": int(agree),
            "active_side": active_side,
            "crop_filter": crop_L if active_side == "LEFT" else crop_R,
            "seg_id": f"{vid}_{a['utt_idx']:03d}_{active_side[0]}",
        })
        print(
            f"  {a['seg_id']:18} {a['start']:5.1f}-{a['end']:5.1f}s ({a['duration']:4.1f}s) | "
            f"madL={a['mad_L']:.4f} madR={a['mad_R']:.4f} F0={a['f0_hz']:5.1f}Hz | "
            f"V={vis_side:5} A={aud_side:5} {'OK' if agree else 'DIFF'} -> {active_side:5} | {a['post_tn'][:45]}"
        )
    return analyzed


def prep_one_segment(a):
    seg_id = a["seg_id"]
    vid = a["vid"]
    src_mp4 = f"{WORK_DIR}/25fps/{vid}_25fps.mp4"
    seg_mp4 = f"{WORK_DIR}/seg_mp4/{seg_id}.mp4"
    out_dir = f"{SEG_ROOT}/{seg_id}"
    os.makedirs(out_dir, exist_ok=True)
    roi_path = f"{out_dir}/roi.mp4"
    wav_path = f"{out_dir}/clip.wav"

    if not (os.path.isfile(roi_path) and os.path.isfile(wav_path) and os.path.getsize(roi_path) > 0):
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", src_mp4,
             "-ss", f"{a['start']:.4f}", "-to", f"{a['end']:.4f}",
             "-vf", a["crop_filter"], "-r", "25",
             "-c:v", "libx264", "-crf", "16",
             "-c:a", "aac", "-ar", "16000", "-ac", "1", seg_mp4],
            check=True,
        )
        env_av = dict(os.environ, PATH=f"/opt/conda/envs/avhubert/bin:{os.environ.get('PATH', '')}")
        res = subprocess.run(
            ["/opt/conda/envs/avhubert/bin/python", PREP_SCRIPT, seg_mp4, "--out_dir", out_dir],
            env=env_av, capture_output=True, text=True,
        )
        if res.returncode != 0:
            return None, f"{seg_id} failed: {res.stderr.strip()}"

    clip_mp4 = f"{out_dir}/clip.mp4"
    if os.path.isfile(clip_mp4):
        os.remove(clip_mp4)

    n_video = int(cv2.VideoCapture(roi_path).get(cv2.CAP_PROP_FRAME_COUNT))
    with wave.open(wav_path, "rb") as w:
        n_audio = w.getnframes()
    diff = abs(n_audio / 640.0 - n_video)
    if not (0 < n_video <= 500) or diff > 10:
        return None, f"{seg_id} bad length n_video={n_video}, diff={diff:.2f}"

    with open(f"{out_dir}/ref.txt", "w", encoding="utf-8") as rf:
        rf.write(a["post_tn"] + "\n")

    return {
        **a,
        "roi_path": roi_path,
        "wav_path": wav_path,
        "seg_mp4": seg_mp4,
        "n_video": n_video,
        "n_audio": n_audio,
    }, None


def main():
    os.makedirs(SEG_ROOT, exist_ok=True)
    with open(SEL_JSONL, encoding="utf-8") as f:
        utts = [json.loads(l) for l in f if l.strip()]

    by_vid = {}
    vid_order = []
    for u in utts:
        if u["vid"] not in by_vid:
            vid_order.append(u["vid"])
            by_vid[u["vid"]] = []
        by_vid[u["vid"]].append(u)

    with ThreadPoolExecutor(max_workers=6) as ex:
        per_vid_results = list(ex.map(analyze_video_utts, [(v, by_vid[v]) for v in vid_order]))
    all_analyzed = [item for sub in per_vid_results for item in sub]

    n_agree = sum(a["agree"] for a in all_analyzed)
    print(f"\nVisual vs Audio active-speaker agreement: {n_agree}/{len(all_analyzed)} ({100*n_agree/len(all_analyzed):.1f}%)")

    with open(ACTIVE_TSV, "w", encoding="utf-8") as f:
        f.write("seg_id\tvid\tstart\tend\tdur\tmad_L\tmad_R\tf0_hz\tvis_side\taud_side\tagree\tactive_side\tpost_tn\n")
        for a in all_analyzed:
            f.write(
                f"{a['seg_id']}\t{a['vid']}\t{a['start']:.3f}\t{a['end']:.3f}\t{a['duration']:.3f}\t"
                f"{a['mad_L']:.5f}\t{a['mad_R']:.5f}\t{a['f0_hz']:.1f}\t{a['vis_side']}\t"
                f"{a['aud_side']}\t{a['agree']}\t{a['active_side']}\t{a['post_tn']}\n"
            )

    print(f"\nSlicing & running prep_one_clip.py on {len(all_analyzed)} segments (8 workers)...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        outcomes = list(ex.map(prep_one_segment, all_analyzed))

    kept, dropped = [], []
    for ok_item, err in outcomes:
        if ok_item:
            kept.append(ok_item)
        else:
            dropped.append(err)

    if dropped:
        print(f"Dropped {len(dropped)} segments: {dropped}")

    with open(f"{SEG_ROOT}/test.tsv", "w", encoding="utf-8") as f:
        f.write("/\n" + "\n".join(
            f"{k['seg_id']}\t{k['roi_path']}\t{k['wav_path']}\t{k['n_video']}\t{k['n_audio']}"
            for k in kept
        ) + "\n")
    with open(f"{SEG_ROOT}/test.wrd", "w", encoding="utf-8") as f:
        f.write("\n".join(k["post_tn"] for k in kept) + "\n")
    with open(f"{SEG_ROOT}/segments_meta.tsv", "w", encoding="utf-8") as f:
        f.write("seg_id\tsource_id\tstart_sec\tend_sec\tdur_sec\tn_video\tn_audio\tactive_side\tf0_hz\tagree\thas_digits\tref_text\n")
        for k in kept:
            f.write(
                f"{k['seg_id']}\t{k['vid']}\t{k['start']:.3f}\t{k['end']:.3f}\t{k['duration']:.3f}\t"
                f"{k['n_video']}\t{k['n_audio']}\t{k['active_side']}\t{k['f0_hz']:.1f}\t"
                f"{k['agree']}\t{int(k['has_digits'])}\t{k['post_tn']}\n"
            )
    dict_dst = f"{SEG_ROOT}/dict.wrd.txt"
    if os.path.lexists(dict_dst):
        os.unlink(dict_dst)
    os.symlink(DICT_SRC, dict_dst)
    print(f"Prepared {len(kept)} active-speaker segments in {SEG_ROOT}!")


if __name__ == "__main__":
    main()
