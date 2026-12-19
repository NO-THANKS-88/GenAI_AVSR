#!/usr/bin/env python3
"""2-GPU RTX 4090 launcher for AV-HuBERT Method 4 v4.1 fine-tuning (local NVMe + ThreadedDataLoader)."""

import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="train_30hal_v4_1_AV_noisy")
    parser.add_argument("--dry-run", action="store_true", help="Run 20-step verification run")
    parser.add_argument("--max-update", type=int, default=4000)
    parser.add_argument("--video-base-shift", type=int, default=2)
    parser.add_argument("--video-jitter-max", type=int, default=3)
    parser.add_argument("--noise-prob", type=float, default=0.4)
    parser.add_argument("--spec-aug-prob", type=float, default=0.2)
    parser.add_argument("--visual-dr-prob", type=float, default=0.8)
    parser.add_argument("--audio-gain-db", type=float, default=6.0)
    args = parser.parse_args()

    run_name = "dry_run" if args.dry_run else args.run_name
    max_update = 20 if args.dry_run else args.max_update
    run_dir = f"/tmp/exp_v4/{run_name}"
    ckpt_dir = f"{run_dir}/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/SynthAVSR/fairseq:/workspace/SynthAVSR/avhubert"
    env["NCCL_SHM_DISABLE"] = "1"
    env["NCCL_IB_DISABLE"] = "1"
    env["AVHUBERT_THREADED_LOADER"] = "4"
    env["HYDRA_FULL_ERROR"] = "1"

    warmup_steps = 4 if args.dry_run else 400
    hold_steps = 6 if args.dry_run else 800
    decay_steps = max_update - warmup_steps - hold_steps

    cmd = [
        "/opt/conda/envs/avhubert/bin/python",
        "/workspace/exp_v4/scripts/run_hydra_fs_shm.py",
        "--config-dir", "/workspace/SynthAVSR/avhubert/conf/finetune",
        "--config-name", "large_lrs3_30h",
        f"hydra.run.dir={run_dir}",
        "common.user_dir=/workspace/SynthAVSR/avhubert",
        "common.fp16=true",
        "common.tensorboard_logdir=null",
        "common.log_interval=10" if args.dry_run else "common.log_interval=50",
        "task.data=/workspace/exp_v4/data_local",
        "task.label_dir=/workspace/exp_v4/data_local",
        "+task.input_modality=video",
        "task.tokenizer_bpe_model=/workspace/spm500/spm_unigram500.model",
        "task.modalities=[audio,video]",
        "+task.noise_wav=/workspace/exp_v4/noise_local",
        f"+task.noise_prob={args.noise_prob}",
        "+task.noise_snr='(-5, 10)'",
        f"+task.video_base_shift={args.video_base_shift}",
        f"+task.video_jitter_max={args.video_jitter_max}",
        f"+task.visual_dr_prob={args.visual_dr_prob}",
        f"+task.spec_aug_prob={args.spec_aug_prob}",
        f"+task.audio_gain_db={args.audio_gain_db}",
        "model.w2v_path=/workspace/SynthAVSR/checkpoints/large_vox_iter5.pt",
        "model.freeze_finetune_updates=400",
        "checkpoint.finetune_from_model=/workspace/models/train_30hal_AV_noisy.pt",
        f"checkpoint.save_dir={ckpt_dir}",
        "checkpoint.no_epoch_checkpoints=true",
        "checkpoint.best_checkpoint_metric=accuracy",
        "checkpoint.maximize_best_checkpoint_metric=true",
        "distributed_training.distributed_world_size=2",
        "distributed_training.nprocs_per_node=2",
        "distributed_training.distributed_port=-1",
        "optimization.update_freq=[4]",
        f"optimization.max_update={max_update}",
        "optimization.lr=[0.00015]",
        f"lr_scheduler.warmup_steps={warmup_steps}",
        f"lr_scheduler.hold_steps={hold_steps}",
        f"lr_scheduler.decay_steps={decay_steps}",
        "lr_scheduler.final_lr_scale=0.1",
        "dataset.max_tokens=1000",
        "dataset.num_workers=0",
        f"dataset.validate_interval={1 if args.dry_run else 2}",
        f"checkpoint.save_interval={1 if args.dry_run else 2}",
    ]

    if args.dry_run:
        cmd.append("dataset.validate_interval_updates=20")

    print("Running command:\n" + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
