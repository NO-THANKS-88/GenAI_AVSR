# Proposal: exp-v4-1-novis (`train_30hal_v4_1_novis_AV_noisy`) + Sonic / `mode=a` Eval & Sec 3.4 Signal Analysis

## Why
`v4.1` (`train_30hal_v4_1_AV_noisy`) achieved strong gains across Klokah (`klokah_norm` Clean 45.58%, 0 dB 75.97%), YouTube News (`orig_raw` Clean 85.09%, 0 dB 89.77%), and Wav2Lip (Clean 32.35%, -5 dB 53.64%). To close the study rigorously before final submission, we need:
1. A single-factor ablation (`train_30hal_v4_1_novis_AV_noisy`) isolating **visual DR + temporal jitter** from **multi-SNR acoustic augmentation + SpecAugment (`noise_prob=0.4`, `spec_aug_prob=0.2`, `audio_gain_db=6.0`)**.
2. Complete **4-benchmark** evaluation adding **Sonic** (`GAN/data/tsou/avhubert_sonic/`, `shift=0`) and **`mode=a`** audio-only baselines (`v4.1` on Klokah & Wav2Lip) to quantify actual visual fusion benefit.
3. Paper **Section 3.4 signal-level analysis** comparing Wav2Lip, Sonic, Klokah, and YouTube News ROIs via cross-lag Spearman $\rho(\tau)$ ($\tau \in [-1000, +1000]\text{ ms}$), sync excess $S$ / Cliff's $\delta$, Farnebäck optical flow median, and KSG ($k=5$) mutual information.

## What Changes
- Train single-factor ablation `train_30hal_v4_1_novis_AV_noisy` from `train_30hal_AV_noisy.pt` (4,000 updates, `+task.video_base_shift=3`, `+task.video_jitter_max=0`, `+task.visual_dr_prob=0.0`, `+task.noise_prob=0.4`, `+task.noise_snr='(-5, 10)'`, `+task.spec_aug_prob=0.2`, `+task.audio_gain_db=6.0`).
- Selectively extract `GAN/data/tsou/avhubert_sonic/` into `/tmp/sonic_test/` and add `05_eval_final_suite.py` + `06_score_final_suite.py` evaluating `v4.1` and `v4.1-NoVis` across all 4 benchmarks (`clean/10/5/0/-5 dB`, `av` + `v`, plus `a` for `v4.1` on Klokah and Wav2Lip).
- Add `07_signal_analysis.py` operating directly on `96×96` mouth ROIs (Farnebäck optical flow + central pixel/opening energy proxy, NO 68-point full-face dlib) and 16 kHz audio RMS, outputting TSV summaries and a 300 dpi publication figure.

## Out of Scope
- Expanding Klokah beyond the clean Top-6 deduplicated 50-clip test set.
- Extracting the entire 200 GB `GAN_full.tar` archive.
