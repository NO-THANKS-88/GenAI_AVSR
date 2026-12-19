#!/usr/bin/env python3
"""Batch-evaluate trained AV-HuBERT models on sliced YouTube real-AV segments."""
import json
import os
import random
import sys
import warnings

import numpy as np
import torch
from fairseq import utils
from fairseq.dataclass.configs import GenerationConfig

AVHUBERT_DIR = "/workspace/SynthAVSR/avhubert"
sys.path.insert(0, AVHUBERT_DIR)
from infer_one_clip import MODES, load_model  # noqa: E402

EVAL_DIR = "/workspace/youtube_eval"
SEG_DIR = f"{EVAL_DIR}/segments"
NOISE_DIR = f"{EVAL_DIR}/noise"
MODELS_DIR = "/workspace/models"
PRETRAINED = "/workspace/SynthAVSR/checkpoints/large_vox_iter5.pt"
OUT_PRED = f"{EVAL_DIR}/results/predictions.jsonl"

EVAL_PLAN = [
    ("train_30hal_AV_noisy.pt",    "av", [None, 10, 5, 0, -5]),
    ("train_30hal_AV_noisy.pt",    "v",  [None]),
    ("train_30hal_AV_noisy_s2.pt", "av", [None, 10, 5, 0, -5]),
    ("train_30h_AV_noisy.pt",      "av", [None, 10, 5, 0, -5]),
    ("train_30h_A_noisy.pt",       "a",  [None, 10, 5, 0, -5]),
]


def load_meta(meta_path):
    rows = []
    with open(meta_path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            vals = line.rstrip("\n").split("\t")
            rows.append(dict(zip(header, vals)))
    return rows


def main():
    warnings.filterwarnings("ignore")
    meta = load_meta(f"{SEG_DIR}/segments_meta.tsv")

    # Group by checkpoint so each 1.9 GB checkpoint is loaded once
    by_ckpt = {}
    for ckpt_name, mode, snrs in EVAL_PLAN:
        by_ckpt.setdefault(ckpt_name, []).append((mode, snrs))

    os.makedirs(os.path.dirname(OUT_PRED), exist_ok=True)
    all_preds = []

    for ckpt_name, tasks_cfg in by_ckpt.items():
        ckpt_path = f"{MODELS_DIR}/{ckpt_name}"
        print(f"\n=== Loading {ckpt_name} ===")
        models, task, device = load_model(ckpt_path, PRETRAINED)

        for mode, snrs in tasks_cfg:
            for snr in snrs:
                snr_tag = "clean" if snr is None else f"snr{snr}"
                random.seed(42)
                np.random.seed(42)
                torch.manual_seed(42)

                task.cfg.data = SEG_DIR
                task.cfg.label_dir = SEG_DIR
                task.cfg.modalities = MODES[mode]
                if snr is None:
                    task.cfg.noise_wav = None
                    task.cfg.noise_prob = 0.0
                    task.cfg.noise_snr = "0"
                else:
                    task.cfg.noise_wav = NOISE_DIR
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
                        hyp_raw = proc.decode(hypos[i][0]["tokens"].int().cpu(), ignore)
                        decoded[sid_idx] = hyp_raw

                assert len(decoded) == len(meta), (
                    f"Decoded {len(decoded)} != {len(meta)} for {ckpt_name} {mode} {snr_tag}"
                )
                for idx in range(len(meta)):
                    m = meta[idx]
                    all_preds.append({
                        "model": ckpt_name,
                        "mode": mode,
                        "snr": snr_tag,
                        "seg_id": m["seg_id"],
                        "source_id": m["source_id"],
                        "has_digits": int(m["has_digits"]),
                        "ref_raw": m["ref_text"],
                        "hyp_raw": decoded[idx],
                    })
                print(f"  [{ckpt_name} | {mode} | {snr_tag}] decoded {len(decoded)} segments")

        del models, task
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(OUT_PRED, "w", encoding="utf-8") as f:
        for row in all_preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_preds)} predictions to {OUT_PRED}")


if __name__ == "__main__":
    main()
