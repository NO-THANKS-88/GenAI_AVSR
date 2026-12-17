## Tasks

- [x] 1.1 Create branch `exp/v4.1-novis` and OpenSpec change `exp-v4-1-novis`
- [x] 1.2 Commit OpenSpec change, pass `check_preflight.py --require-exp-branch --change exp-v4-1-novis`, and tag `exp/v4.1-novis-start`
- [ ] 1.3 Rebuild `/tmp/exp_v4` local NVMe `.npy` cache (`01b_stage_to_local_tmp.py` + `01c_predecode_npy.py`)
- [ ] 1.4 Launch 4,000-step 2-GPU `train_30hal_v4_1_novis_AV_noisy` (`visual_dr_prob=0.0, video_jitter_max=0, video_base_shift=3, noise_prob=0.4, spec_aug_prob=0.2, audio_gain_db=6.0`)
- [ ] 2.1 Selectively extract `GAN/data/tsou/avhubert_sonic/` into `/tmp/sonic_test/` and prepare eval & signal analysis scripts (`05_eval_final_suite.py`, `06_score_final_suite.py`, `07_signal_analysis.py`)
- [ ] 2.2 Back up `v4_1_novis` logs, strip checkpoint to `/nfs/DGX2/Workspace/cyc/models_v4/train_30hal_v4_1_novis_AV_noisy.pt`, symlink to `/workspace/models/`, verify `infer_one_clip.py`
- [ ] 2.3 Run Step 2 4-benchmark + `mode=a` evaluation (`05_eval_final_suite.py` + `06_score_final_suite.py`)
- [ ] 3.1 Run Step 3 Sec 3.4 signal analysis (`07_signal_analysis.py`) for `.tsv` + 300 dpi `.png`
- [ ] 4.1 Write `REPORT_final_closure_20261217.md`, update `registry.tsv` & `models_manifest.json`, archive `exp-v4-1-novis`, commit + tag `exp/v4.1-novis-done`, merge to `avi-dev`, and clean `/tmp/exp_v4` & `/tmp/sonic_test`
