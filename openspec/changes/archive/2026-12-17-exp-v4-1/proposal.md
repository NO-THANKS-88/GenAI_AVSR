# Proposal: exp-v4-1 (`train_30hal_v4_1_AV_noisy`)

## Why
In `v4` (`train_30hal_v4_AV_noisy`), `shift_video_frames(frames, shift)` used `shift > 0` to delay video, which is the opposite sign of `scripts/avhubert/shift_roi.py` (`k < 0` delays video). Setting `+task.video_base_shift=-3, +task.video_jitter_max=3` in `v4` advanced already-2.5-frame-early Wav2Lip ROIs by another 0..6 frames (effective lead -2.5..-8.5 frames), missing Klokah Real-AV timing (`0` / `+1` frame) by ~6 frames and causing Klokah `klokah_norm` AV WER to regress (`46.69% -> 54.97%`), compounded by overly aggressive SpecAugment (`freq_mask_max=8` on 26-dim logfbank, `spec_aug_prob=0.5`, `noise_prob=0.6`).

## Hypothesis & What Changes
Continuing from `train_30hal_AV_noisy.pt` for 4,000 updates on 2× RTX 4090 with corrected temporal shift sign and gentler acoustic masking:
1. Document `shift_video_frames(f, +k) == shift_roi.py(k=-k)` in `scripts/avhubert/utils.py` and reduce `spec_augment_fbank` default `freq_mask_max` from `8` to `4`.
2. Train `train_30hal_v4_1_AV_noisy` with `+task.video_base_shift=2`, `+task.video_jitter_max=3` (delaying Wav2Lip ROIs by `-1..+5` frames, spanning `-3.5..+2.5` real A/V offset centered at `-0.5`), `+task.noise_prob=0.4`, `+task.spec_aug_prob=0.2`, keeping `+task.visual_dr_prob=0.8`, `+task.noise_snr='(-5, 10)'`, `+task.audio_gain_db=6.0`.
3. Evaluate `synth_wav2lip` with `video_base_shift=+3` (delaying 3 frames to match raw Wav2Lip), while Klokah and YouTube News keep `video_base_shift=0`.

## Out of Scope
- Modifying `main` branch or regenerating Wav2Lip/Sonic `.mp4` videos on disk.
- Storing raw checkpoints or `.npy` caches on `/workspace` (ephemerals stay in `/tmp/exp_v4/`).

## Acceptance Criteria
- `scripts/tools/check_preflight.py --require-exp-branch --change exp-v4-1` passes prior to training.
- Klokah `klokah_norm` AV WER improves over `v4` (`54.97%`) toward/below `30hal` (`46.69%`) while preserving `v`-only and `synth_wav2lip` gains.
