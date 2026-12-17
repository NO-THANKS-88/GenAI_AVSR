#!/usr/bin/env python3
"""Run unified 2x2 ablation evaluation across models, conditions, and SNRs."""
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
NOISE_DIR = f"{EVAL_DIR}/noise"
MODELS_DIR = "/workspace/models"
PRETRAINED = "/workspace/SynthAVSR/checkpoints/large_vox_iter5.pt"
OUT_PRED = f"{EVAL_DIR}/results/ablation_predictions.jsonl"

DATASETS = {
    "orig_raw":   f"{EVAL_DIR}/segments",
    "short_raw":  f"{EVAL_DIR}/segments_short",
    "orig_norm":  f"{EVAL_DIR}/segments_norm",
    "short_norm": f"{EVAL_DIR}/segments_short_norm",
}

SNRS = [None, 10, 5, 0, -5]

# (ckpt_name, mode, snr_list, dataset_keys)
EVAL_PLAN = [
    ("train_30hal_AV_noisy.pt", "av", SNRS,   ["orig_raw", "orig_norm", "short_raw", "short_norm"]),
    ("train_30hal_AV_noisy.pt", "v",  [None], ["orig_raw", "orig_norm", "short_raw", "short_norm"]),
    ("train_30h_AV_noisy.pt",   "av", SNRS,   ["orig_raw", "orig_norm", "short_raw", "short_norm"]),
    ("train_30h_A_noisy.pt",    "a",  SNRS,   ["orig_raw", "short_raw"]),
]


def load_meta(meta_path):
    rows = []
    with open(meta_path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            rows.append(dict(zip(header, line.rstrip("\n").split("\t"))))
    return rows


def main():
    warnings.filterwarnings("ignore")
    metas = {k: load_meta(f"{p}/segments_meta.tsv") for k, p in DATASETS.items()}

    by_ckpt = {}
    for ckpt_name, mode, snrs, ds_keys in EVAL_PLAN:
        by_ckpt.setdefault(ckpt_name, []).append((mode, snrs, ds_keys))

    all_rows = []
    for ckpt_name, jobs in by_ckpt.items():
        print(f"\n=== Loading {ckpt_name} ===")
        models, task, device = load_model(f"{MODELS_DIR}/{ckpt_name}", PRETRAINED)

        for mode, snrs, ds_keys in jobs:
            for ds_key in ds_keys:
                ds_dir = DATASETS[ds_key]
                meta = metas[ds_key]
                for snr in snrs:
                    snr_tag = "clean" if snr is None else f"snr{snr}"
                    random.seed(42)
                    np.random.seed(42)
                    torch.manual_seed(42)

                    task.cfg.data = ds_dir
                    task.cfg.label_dir = ds_dir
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
                            decoded[sid_idx] = proc.decode(hypos[i][0]["tokens"].int().cpu(), ignore)

                    assert len(decoded) == len(meta), (
                        f"Mismatch {len(decoded)} != {len(meta)} for {ckpt_name} {ds_key} {mode} {snr_tag}"
                    )

                    # For audio-only (a), emit both raw and norm tags since audio is identical
                    emit_keys = [ds_key]
                    if mode == "a":
                        emit_keys = [ds_key, ds_key.replace("_raw", "_norm")]

                    for ek in emit_keys:
                        for idx in range(len(meta)):
                            m = meta[idx]
                            all_rows.append({
                                "dataset": ek,
                                "model": ckpt_name,
                                "mode": mode,
                                "snr": snr_tag,
                                "seg_id": m["seg_id"],
                                "source_id": m["source_id"],
                                "has_digits": int(m["has_digits"]),
                                "ref_raw": m["ref_text"],
                                "hyp_raw": decoded[idx],
                            })
                    print(f"  [{ds_key:10} | {ckpt_name:24} | {mode:2} | {snr_tag:5}] decoded {len(decoded)}")

        del models, task
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(OUT_PRED), exist_ok=True)
    with open(OUT_PRED, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_rows)} rows to {OUT_PRED}")


if __name__ == "__main__":
    main()
