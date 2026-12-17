#!/usr/bin/env python3
"""Evaluate v4.1-NoVis (4 benchmarks) and v4.1 (Sonic + full-SNR Wav2Lip + mode=a)."""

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
SNRS_ALL = [None, 10, 5, 0, -5]
YT_NOISE = "/workspace/youtube_eval/noise"
SYNTH_NOISE = "/workspace/exp_v4/noise" if os.path.exists("/workspace/exp_v4/noise/test.tsv") else YT_NOISE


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
    assert len(tsv_lines) == len(wrd_lines), (data_dir, len(tsv_lines), len(wrd_lines))
    rows = []
    for tsv_ln, ref in zip(tsv_lines, wrd_lines):
        uid = tsv_ln.split("\t")[0]
        has_digits = int(any(ch.isdigit() for ch in ref))
        rows.append({"seg_id": uid, "source_id": uid, "has_digits": has_digits, "ref_text": ref})
    return rows


def run_eval_condition(models, task, device, model_name, git_sha, ds_name, ds_dir, meta, mode, snr, noise_dir, video_base_shift, emit_datasets=None):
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
    targets = emit_datasets or [ds_name]
    for tgt_ds in targets:
        for idx, m in enumerate(meta):
            out_rows.append({
                "dataset": tgt_ds,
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
    print(f"  [{model_name:32} | {ds_name:14} | {mode:2} | {snr_tag:5} | shift={video_base_shift:+2d}] decoded {len(decoded)}", flush=True)
    return out_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--novis-run", default="train_30hal_v4_1_novis_AV_noisy")
    parser.add_argument("--sonic-dir", default="/tmp/sonic_test/manifest")
    parser.add_argument("--out-pred", default="/workspace/exp_v4/results/final_suite_predictions.jsonl")
    parser.add_argument("--skip-strip", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    git_sha = get_git_sha()

    novis_ckpt_name = f"{args.novis_run}.pt"
    novis_raw_best = f"/tmp/exp_v4/{args.novis_run}/checkpoints/checkpoint_best.pt"
    novis_nas = f"/nfs/DGX2/Workspace/cyc/models_v4/{novis_ckpt_name}"
    novis_link = f"/workspace/models/{novis_ckpt_name}"

    if not args.skip_strip:
        strip_and_export_checkpoint(novis_raw_best, novis_nas, novis_link)

    assert os.path.exists(os.path.join(args.sonic_dir, "test.tsv")), f"Missing Sonic manifest at {args.sonic_dir}"

    all_rows = []

    # 1. Evaluate train_30hal_v4_1_novis_AV_noisy.pt across ALL 4 benchmarks (5 SNRs + V-only)
    print(f"\n=== Evaluating {novis_ckpt_name} (git_sha={git_sha}) ===", flush=True)
    models, task, device = load_model(novis_link, PRETRAINED)

    for ds_key, ds_dir in [
        ("klokah_raw", "/workspace/klokah_eval/segments_raw"),
        ("klokah_norm", "/workspace/klokah_eval/segments_norm"),
    ]:
        meta = load_meta(f"{ds_dir}/segments_meta.tsv")
        for snr in SNRS_ALL:
            all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, ds_key, ds_dir, meta, "av", snr, YT_NOISE, 0))
        all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, ds_key, ds_dir, meta, "v", None, YT_NOISE, 0))

    for ds_key, ds_dir in [
        ("orig_raw", "/workspace/youtube_eval/segments"),
        ("orig_norm", "/workspace/youtube_eval/segments_norm"),
    ]:
        meta = load_meta(f"{ds_dir}/segments_meta.tsv")
        for snr in SNRS_ALL:
            all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, ds_key, ds_dir, meta, "av", snr, YT_NOISE, 0))
        all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, ds_key, ds_dir, meta, "v", None, YT_NOISE, 0))

    wav2lip_meta = load_tsv_wrd_meta("/workspace/exp_v4/data")
    for snr in SNRS_ALL:
        all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, "synth_wav2lip", "/workspace/exp_v4/data", wav2lip_meta, "av", snr, SYNTH_NOISE, 3))
    all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, "synth_wav2lip", "/workspace/exp_v4/data", wav2lip_meta, "v", None, SYNTH_NOISE, 3))

    sonic_meta = load_tsv_wrd_meta(args.sonic_dir)
    for snr in SNRS_ALL:
        all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, "synth_sonic", args.sonic_dir, sonic_meta, "av", snr, SYNTH_NOISE, 0))
    all_rows.extend(run_eval_condition(models, task, device, novis_ckpt_name, git_sha, "synth_sonic", args.sonic_dir, sonic_meta, "v", None, SYNTH_NOISE, 0))

    del models, task
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Evaluate train_30hal_v4_1_AV_noisy.pt on Sonic + full-SNR Wav2Lip + mode=a (Klokah & Wav2Lip)
    v41_ckpt_name = "train_30hal_v4_1_AV_noisy.pt"
    v41_link = f"/workspace/models/{v41_ckpt_name}"
    print(f"\n=== Evaluating {v41_ckpt_name} (Sonic + full Wav2Lip + mode=a) ===", flush=True)
    models, task, device = load_model(v41_link, PRETRAINED)

    klokah_raw_meta = load_meta("/workspace/klokah_eval/segments_raw/segments_meta.tsv")
    for snr in SNRS_ALL:
        all_rows.extend(
            run_eval_condition(
                models, task, device, v41_ckpt_name, git_sha,
                "klokah_raw", "/workspace/klokah_eval/segments_raw", klokah_raw_meta,
                "a", snr, YT_NOISE, 0, emit_datasets=["klokah_raw", "klokah_norm"]
            )
        )

    for snr in SNRS_ALL:
        all_rows.extend(run_eval_condition(models, task, device, v41_ckpt_name, git_sha, "synth_wav2lip", "/workspace/exp_v4/data", wav2lip_meta, "av", snr, SYNTH_NOISE, 3))
        all_rows.extend(run_eval_condition(models, task, device, v41_ckpt_name, git_sha, "synth_wav2lip", "/workspace/exp_v4/data", wav2lip_meta, "a", snr, SYNTH_NOISE, 3))
    all_rows.extend(run_eval_condition(models, task, device, v41_ckpt_name, git_sha, "synth_wav2lip", "/workspace/exp_v4/data", wav2lip_meta, "v", None, SYNTH_NOISE, 3))

    for snr in SNRS_ALL:
        all_rows.extend(run_eval_condition(models, task, device, v41_ckpt_name, git_sha, "synth_sonic", args.sonic_dir, sonic_meta, "av", snr, SYNTH_NOISE, 0))
    all_rows.extend(run_eval_condition(models, task, device, v41_ckpt_name, git_sha, "synth_sonic", args.sonic_dir, sonic_meta, "v", None, SYNTH_NOISE, 0))

    os.makedirs(os.path.dirname(args.out_pred), exist_ok=True)
    with open(args.out_pred, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_rows)} predictions to {args.out_pred}", flush=True)


if __name__ == "__main__":
    main()
