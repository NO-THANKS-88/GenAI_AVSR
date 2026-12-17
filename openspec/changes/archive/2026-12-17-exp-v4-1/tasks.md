## Tasks

- [x] 1.1 Create branch `exp/v4.1` and OpenSpec change `exp-v4-1`
- [x] 1.2 Document `shift_roi.py` sign equivalence in `scripts/avhubert/utils.py` and set `spec_augment_fbank` default `freq_mask_max=4`
- [x] 1.3 Add `shift_roi.py(k=-3) == shift_video_frames(+3)` and `freq_mask_max=4` unit assertions in `experiments/exp_v4/scripts/test_aug_pipeline.py`
- [x] 1.4 Update `02_train_v4.py`, `03_strip_and_eval_v4.py`, and `04_score_v4.py` for `v4.1` (`video_base_shift=2`, `jitter=3`, `noise_prob=0.4`, `spec_aug_prob=0.2`, eval `synth-shift=3`)
- [x] 2.1 Commit code + specs and pass `scripts/tools/check_preflight.py --require-exp-branch --change exp-v4-1`, then tag `exp/v4.1-start`
- [x] 2.2 Re-stage local NVMe `.npy` cache (`01b_stage_to_local_tmp.py` + `01c_predecode_npy.py`)
- [x] 3.1 Run 4,000-step 2-GPU `train_30hal_v4_1_AV_noisy` training and back up logs to `experiments/exp_v4/logs/`
- [x] 3.2 Strip best checkpoint to NAS (`/nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_1_AV_noisy.pt`), symlink to `/workspace/models/`, and run 3-benchmark evaluation + `infer_one_clip.py` check
- [x] 3.3 Score with `formosan-data-core`, write `REPORT_v4_1_eval_20261217.md`, update `experiments/registry.tsv` & `experiments/models_manifest.json`
- [x] 4.1 Archive `exp-v4-1`, clean `/tmp/exp_v4/`, commit & tag `exp/v4.1-done` (merge to `avi-dev` if criteria met)
