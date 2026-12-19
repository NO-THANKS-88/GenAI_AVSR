# Conventions Specification

## Purpose
Core engineering, temporal alignment, storage, and reproducibility invariants for Tsou AV-HuBERT experiments under `avi-dev`.

## Requirements

### Requirement: Temporal Frame Shift Sign Convention
`utils.shift_video_frames(frames, shift)` MUST use `shift > 0` to delay video (repeat `frames[0]` at start, `out[t] = frames[clip(t - shift)]`) and `shift < 0` to advance video (repeat `frames[-1]` at end). Documentation MUST explicitly state equivalence to `shift_roi.py` with negated sign (`shift_video_frames(f, +k) == shift_roi.py(k=-k)`).

#### Scenario: Delaying Wav2Lip ROI by 3 frames
- **WHEN** `shift_video_frames(frames, +3)` is applied to a 10-frame sequence `[0..9]`
- **THEN** the output indices MUST be `[0, 0, 0, 0, 1, 2, 3, 4, 5, 6]`, matching `shift_roi.py` `k=-3`

### Requirement: Storage & Shared Memory Discipline
Raw training checkpoints, staged datasets, and decoded `.npy` caches MUST stay outside `/workspace` (24 GB Ceph) in `/tmp/exp_v4/`. Multi-GPU DDP on the 64 MB `/dev/shm` container MUST use `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `dataset.num_workers=0`, and `AVHUBERT_THREADED_LOADER=4`.

#### Scenario: Exporting a trained checkpoint
- **WHEN** a training run finishes
- **THEN** the stripped inference checkpoint (retaining `optimizer_history` without `last_optimizer_state`) MUST be saved on NAS and symlinked into `/workspace/models/`, while `/tmp/exp_v4/` is deleted after evaluation

### Requirement: Git + OpenSpec Experiment Gate
Experiments MUST run on a dedicated `exp/<id>` branch backed by an OpenSpec change and pass `scripts/tools/check_preflight.py --require-exp-branch --change <change>` before launching training.

#### Scenario: Starting a new training run
- **WHEN** pre-flight runs on a clean `exp/<id>` branch with passing unit tests
- **THEN** `check_preflight.py` exits 0 and an annotated/lightweight tag `exp/<id>-start` is created prior to training
