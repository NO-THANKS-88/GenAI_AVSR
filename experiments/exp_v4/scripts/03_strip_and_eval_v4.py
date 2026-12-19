#!/usr/bin/env python3
"""Strip best checkpoint, symlink to /workspace/models, and run 3-benchmark evaluation."""

import argparse
import json
import os
import random
import subprocess
import sys
import warnings

import numpy as np
import torch
from omegaconf import OmegaConf
from fairseq import utils
from fairseq.dataclass.configs import GenerationConfig

AVHUBERT_DIR = "/workspace/SynthAVSR/avhubert"
sys.path.insert(0, "/workspace/SynthAVSR/fairseq")
sys.path.insert(0, AVHUBERT_DIR)
from infer_one_clip import MODES, load_model  # noqa: E402

PRETRAINED = "/workspace/SynthAVSR/checkpoints/large_vox_iter5.pt"


def get_git_sha():
    try:
        return subprocess.check_output(["git", "-C", "/workspace/GenAI_AVSR", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def strip_and_export_checkpoint(raw_best: str, nas_model_path: str, symlink_path: str):
    print(f"Loading raw checkpoint: {raw_best}", flush=True)
    ckpt = torch.load(raw_best, map_location="cpu")
    ckpt.pop("last_optimizer_state", None)
    for hist in ckpt.get("optimizer_history") or []:
        if isinstance(hist, dict):
            hist.pop("optimizer", None)

    cfg = ckpt.get("cfg")
    if cfg is not None:
        if isinstance(cfg, dict):
            task_cfg = cfg.get("task")
            if isinstance(task_cfg, dict):
                task_cfg["video_base_shift"] = 0
                task_cfg["video_jitter_max"] = 0
                task_cfg["visual_dr_prob"] = 0.0
                task_cfg["spec_aug_prob"] = 0.0
                task_cfg["audio_gain_db"] = 0.0
                task_cfg["noise_wav"] = None
                task_cfg["noise_prob"] = 0.0
                task_cfg["noise_snr"] = "0"
        else:
            OmegaConf.set_struct(cfg, False)
            if hasattr(cfg, "task") and cfg.task is not None:
                OmegaConf.set_struct(cfg.task, False)
                cfg.task.video_base_shift = 0
                cfg.task.video_jitter_max = 0
                cfg.task.visual_dr_prob = 0.0
                cfg.task.spec_aug_prob = 0.0
                cfg.task.audio_gain_db = 0.0
                cfg.task.noise_wav = None
                cfg.task.noise_prob = 0.0
                cfg.task.noise_snr = "0"

    os.makedirs(os.path.dirname(nas_model_path), exist_ok=True)
    torch.save(ckpt, nas_model_path)
    size_gb = os.path.getsize(nas_model_path) / (1024 ** 3)
    print(f"Saved stripped checkpoint to {nas_model_path} ({size_gb:.2f} GB)", flush=True)

    if os.path.lexists(symlink_path):
        os.remove(symlink_path)
    os.symlink(nas_model_path, symlink_path)
    print(f"Symlinked {symlink_path} -> {nas_model_path}", flush=True)


def load_meta(meta_path):
    rows = []
    with open(meta_path, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            rows.append(dict(zip(hdr, line.rstrip("\n").split("\t"))))
    return rows


def load_tsv_wrd_meta(data_dir):
    with open(os.path.join(data_dir, "test.tsv"), encoding="utf-8") as f:
        tsv_lines = [l.rstrip("\n") for l in f.readlines()[1:] if l.strip()]
    with open(os.path.join(data_dir, "test.wrd"), encoding="utf-8") as f:
        wrd_lines = [l.rstrip("\n") for l in f]
    assert len(tsv_lines) == len(wrd_lines), (len(tsv_lines), len(wrd_lines))
    rows = []
    for tsv_ln, ref in zip(tsv_lines, wrd_lines):
        uid = tsv_ln.split("\t")[0]
        has_digits = int(any(ch.isdigit() for ch in ref))
        rows.append({"seg_id": uid, "source_id": uid, "has_digits": has_digits, "ref_text": ref})
    return rows


def run_eval_condition(models, task, device, model_name, git_sha, ds_name, ds_dir, meta, mode, snr, noise_dir, video_base_shift):
    snr_tag = "clean" if snr is None else f"snr{snr}"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    task.cfg.data = ds_dir
    task.cfg.label_dir = ds_dir
    task.cfg.modalities = MODES[mode]
    task.cfg.video_base_shift = int(video_base_shift)
    task.cfg.video_jitter_max = 0
    task.cfg.visual_dr_prob = 0.0
    task.cfg.spec_aug_prob = 0.0
    task.cfg.audio_gain_db = 0.0

    if snr is None:
        task.cfg.noise_wav = None
        task.cfg.noise_prob = 0.0
        task.cfg.noise_snr = "0"
    else:
        task.cfg.noise_wav = noise_dir
        task.cfg.noise_prob = 1.0
        task.cfg.noise_snr = str(snr)

    task.load_dataset("test", task_cfg=task.cfg)
    generator = task.build_generator(models, GenerationConfig(beam=20))
    ignore = set(generator.symbols_to_strip_from_output)
    ignore.add(task.target_dictionary.pad())
    proc = task.datasets["test"].label_processors[0]

    itr = task.get_batch_iterator(
        dataset=task.dataset("test"),
        max_tokens=2000,
        max_positions=task.max_positions(),
    ).next_epoch_itr(shuffle=False)

    decoded = {}
    for sample in itr:
        if device == "cuda":
            sample = utils.move_to_cuda(sample)
        with torch.no_grad():
            hypos = task.inference_step(generator, models, sample)
        for i, sid_idx in enumerate(sample["id"].tolist()):
            decoded[sid_idx] = proc.decode(hypos[i][0]["tokens"].int().cpu(), ignore)

    assert len(decoded) == len(meta), (ds_name, len(decoded), len(meta))
    out_rows = []
    for idx, m in enumerate(meta):
        out_rows.append({
            "dataset": ds_name,
            "model": model_name,
            "git_sha": git_sha,
            "mode": mode,
            "snr": snr_tag,
            "video_base_shift": int(video_base_shift),
            "seg_id": m["seg_id"],
            "source_id": m["source_id"],
            "active_side": m.get("active_side", ""),
            "has_digits": int(m.get("has_digits", 0)),
            "ref_raw": m["ref_text"],
            "hyp_raw": decoded[idx],
        })
    print(f"  [{ds_name:14} | {mode:2} | {snr_tag:5} | shift={video_base_shift:+2d}] decoded {len(decoded)}", flush=True)
    return out_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="train_30hal_v4_1_AV_noisy")
    parser.add_argument("--synth-shift", type=int, default=3, help="video_base_shift for synth_wav2lip (+3 delays Wav2Lip ROI by 3 frames)")
    parser.add_argument("--out-pred", default="/workspace/exp_v4/results/v4_1_predictions.jsonl")
    parser.add_argument("--skip-strip", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    model_name = f"{args.run_name}.pt"
    raw_best = f"/tmp/exp_v4/{args.run_name}/checkpoints/checkpoint_best.pt"
    nas_model_path = f"/nfs/DGX2/Workspace/cyc/models_v4/{model_name}"
    symlink_path = f"/workspace/models/{model_name}"
    git_sha = get_git_sha()

    if not args.skip_strip:
        strip_and_export_checkpoint(raw_best, nas_model_path, symlink_path)

    print(f"\n=== Loading {symlink_path} (git_sha={git_sha}) ===", flush=True)
    models, task, device = load_model(symlink_path, PRETRAINED)

    all_rows = []

    # Benchmark 1: Klokah Real-AV (shift=0)
    for ds_key, ds_dir in [
        ("klokah_raw", "/workspace/klokah_eval/segments_raw"),
        ("klokah_norm", "/workspace/klokah_eval/segments_norm"),
    ]:
        meta = load_meta(f"{ds_dir}/segments_meta.tsv")
        for snr in [None, 10, 5, 0, -5]:
            all_rows.extend(run_eval_condition(models, task, device, model_name, git_sha, ds_key, ds_dir, meta, "av", snr, "/workspace/youtube_eval/noise", 0))
        all_rows.extend(run_eval_condition(models, task, device, model_name, git_sha, ds_key, ds_dir, meta, "v", None, "/workspace/youtube_eval/noise", 0))

    # Benchmark 2: YouTube News Real-AV (shift=0)
    for ds_key, ds_dir in [
        ("orig_raw", "/workspace/youtube_eval/segments"),
        ("orig_norm", "/workspace/youtube_eval/segments_norm"),
    ]:
        meta = load_meta(f"{ds_dir}/segments_meta.tsv")
        for snr in [None, 10, 5, 0, -5]:
            all_rows.extend(run_eval_condition(models, task, device, model_name, git_sha, ds_key, ds_dir, meta, "av", snr, "/workspace/youtube_eval/noise", 0))
        all_rows.extend(run_eval_condition(models, task, device, model_name, git_sha, ds_key, ds_dir, meta, "v", None, "/workspace/youtube_eval/noise", 0))

    # Benchmark 3: Teammate Wav2Lip Synthetic Test (360 clips, shift=+3 delays ROI)
    synth_dir = "/workspace/exp_v4/data"
    synth_noise = "/workspace/exp_v4/noise" if os.path.exists("/workspace/exp_v4/noise/test.tsv") else "/workspace/youtube_eval/noise"
    synth_meta = load_tsv_wrd_meta(synth_dir)
    for snr in [None, 0, -5]:
        all_rows.extend(run_eval_condition(models, task, device, model_name, git_sha, "synth_wav2lip", synth_dir, synth_meta, "av", snr, synth_noise, args.synth_shift))

    os.makedirs(os.path.dirname(args.out_pred), exist_ok=True)
    with open(args.out_pred, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_rows)} predictions to {args.out_pred}", flush=True)


if __name__ == "__main__":
    main()
