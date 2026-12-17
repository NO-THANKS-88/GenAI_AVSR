#!/usr/bin/env python3
"""Strip v4 best checkpoint, symlink to /workspace/models, and run 3-benchmark evaluation."""

import json
import os
import random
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

RAW_BEST = "/tmp/exp_v4/train_30hal_v4_AV_noisy/checkpoints/checkpoint_best.pt"
NAS_MODEL_PATH = "/nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_AV_noisy.pt"
SYMLINK_PATH = "/workspace/models/train_30hal_v4_AV_noisy.pt"
PRETRAINED = "/workspace/SynthAVSR/checkpoints/large_vox_iter5.pt"
OUT_PRED = "/workspace/exp_v4/results/v4_predictions.jsonl"


def strip_and_export_checkpoint():
    print(f"Loading raw checkpoint: {RAW_BEST}", flush=True)
    ckpt = torch.load(RAW_BEST, map_location="cpu")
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

    os.makedirs(os.path.dirname(NAS_MODEL_PATH), exist_ok=True)
    torch.save(ckpt, NAS_MODEL_PATH)
    size_gb = os.path.getsize(NAS_MODEL_PATH) / (1024 ** 3)
    print(f"Saved stripped checkpoint to {NAS_MODEL_PATH} ({size_gb:.2f} GB)", flush=True)

    if os.path.lexists(SYMLINK_PATH):
        os.remove(SYMLINK_PATH)
    os.symlink(NAS_MODEL_PATH, SYMLINK_PATH)
    print(f"Symlinked {SYMLINK_PATH} -> {NAS_MODEL_PATH}", flush=True)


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


def run_eval_condition(models, task, device, ds_name, ds_dir, meta, mode, snr, noise_dir, video_base_shift):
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
            "model": "train_30hal_v4_AV_noisy.pt",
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
    print(f"  [{ds_name:14} | {mode:2} | {snr_tag:5} | shift={video_base_shift:2}] decoded {len(decoded)}", flush=True)
    return out_rows


def main():
    warnings.filterwarnings("ignore")
    strip_and_export_checkpoint()

    print(f"\n=== Loading {SYMLINK_PATH} ===", flush=True)
    models, task, device = load_model(SYMLINK_PATH, PRETRAINED)

    all_rows = []

    # Benchmark 1: Klokah Real-AV
    for ds_key, ds_dir in [
        ("klokah_raw", "/workspace/klokah_eval/segments_raw"),
        ("klokah_norm", "/workspace/klokah_eval/segments_norm"),
    ]:
        meta = load_meta(f"{ds_dir}/segments_meta.tsv")
        for snr in [None, 10, 5, 0, -5]:
            all_rows.extend(run_eval_condition(models, task, device, ds_key, ds_dir, meta, "av", snr, "/workspace/youtube_eval/noise", 0))
        all_rows.extend(run_eval_condition(models, task, device, ds_key, ds_dir, meta, "v", None, "/workspace/youtube_eval/noise", 0))

    # Benchmark 2: YouTube News Real-AV
    for ds_key, ds_dir in [
        ("orig_raw", "/workspace/youtube_eval/segments"),
        ("orig_norm", "/workspace/youtube_eval/segments_norm"),
    ]:
        meta = load_meta(f"{ds_dir}/segments_meta.tsv")
        for snr in [None, 10, 5, 0, -5]:
            all_rows.extend(run_eval_condition(models, task, device, ds_key, ds_dir, meta, "av", snr, "/workspace/youtube_eval/noise", 0))
        all_rows.extend(run_eval_condition(models, task, device, ds_key, ds_dir, meta, "v", None, "/workspace/youtube_eval/noise", 0))

    # Benchmark 3: Teammate Wav2Lip Synthetic Test (360 clips)
    synth_dir = "/workspace/exp_v4/data"
    synth_noise = "/workspace/exp_v4/noise" if os.path.exists("/workspace/exp_v4/noise/test.tsv") else "/workspace/youtube_eval/noise"
    synth_meta = load_tsv_wrd_meta(synth_dir)
    for snr in [None, 0, -5]:
        all_rows.extend(run_eval_condition(models, task, device, "synth_wav2lip", synth_dir, synth_meta, "av", snr, synth_noise, -3))

    os.makedirs(os.path.dirname(OUT_PRED), exist_ok=True)
    with open(OUT_PRED, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_rows)} predictions to {OUT_PRED}", flush=True)


if __name__ == "__main__":
    main()
