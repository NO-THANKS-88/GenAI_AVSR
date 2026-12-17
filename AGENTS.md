# GenAI_AVSR Workspace Rules (`avi-dev`)

All work on Tsou AV-HuBERT training, data augmentation, and Real-AV / synthetic evaluation follows the official **OpenSpec (`openspec/`) + Git** workflow:

1. **Always check branch & specs before editing**:
   - Teammate upstream stays untouched on `main`. User `avi` develops on `avi-dev` and creates `exp/<id>` branches for each experiment.
   - OpenSpec workspace config and conventions live in `/workspace/GenAI_AVSR/openspec/config.yaml` and `/workspace/GenAI_AVSR/openspec/specs/`.
2. **Pre-flight hard gate before any training launch**:
   - Create/update an OpenSpec change in `/workspace/GenAI_AVSR/openspec/changes/<change>/` and validate it (`openspec validate`).
   - Run unit tests and clean-tree verification via `/opt/conda/envs/avhubert/bin/python /workspace/GenAI_AVSR/scripts/tools/check_preflight.py --require-exp-branch --change <change>`.
   - Tag the exact commit (`exp/<id>-start`) before starting GPU training.
3. **Never drift on shift signs or storage**:
   - `utils.shift_video_frames(frames, +k)` **delays** video by `k` frames (`== shift_roi.py(k=-k)`). Real-AV eval uses `shift=0`; Wav2Lip test alignment uses `shift=+3`.
   - Keep `/workspace` (24 GB Ceph) free of raw checkpoints and `.npy` caches; stage ephemerals in `/tmp/exp_v4/` and store stripped checkpoints on NAS with SHA256 tracked in `/workspace/GenAI_AVSR/experiments/models_manifest.json`.
4. **Post-experiment closure**:
   - Record all benchmark metrics in `/workspace/GenAI_AVSR/experiments/registry.tsv`, archive the OpenSpec change (`openspec archive`), commit, and tag `exp/<id>-done`.
