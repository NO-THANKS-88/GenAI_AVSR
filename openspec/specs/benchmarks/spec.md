# Benchmarks Specification

## Purpose
Standardized evaluation and symmetric scoring across Real-AV and synthetic Tsou benchmarks.

## Requirements

### Requirement: Three-Benchmark Suite & Symmetric Normalization
Every fine-tuned AVSR model MUST be evaluated with `beam=20` and `seed=42`, and scored symmetrically on both reference and hypothesis via `formosan_core.post_tn(..., "tsu")`:
1. **Klokah Real-AV** (`klokah_raw`, `klokah_norm`; 50 segments / 362 words): `video_base_shift=0`, `av` at `clean/10/5/0/-5 dB` and `v` at `clean`.
2. **YouTube Tsou News Real-AV** (`orig_raw`, `orig_norm`; 15 segments / 342 words): `video_base_shift=0`, `av` at `clean/10/5/0/-5 dB` and `v` at `clean`.
3. **Teammate Wav2Lip Synthetic Test** (`synth_wav2lip`; 360 segments / 3,339 words): `av` at `clean/10/5/0/-5 dB` and `v` at `clean` using Wav2Lip delay alignment (`video_base_shift=+3` in `utils.shift_video_frames`).
4. **Teammate Sonic Synthetic Test** (`synth_sonic`; 360 segments / 3,339 words): `av` at `clean/10/5/0/-5 dB` and `v` at `clean` using `video_base_shift=0`.

#### Scenario: Updating the experiment ledger
- **WHEN** evaluation and scoring finish across all benchmarks (including `mode=a` visual-contribution ablations where requested)
- **THEN** results MUST be appended to `experiments/registry.tsv` and exported model hashes recorded in `experiments/models_manifest.json`

### Requirement: ROI Signal-Level AV Synchrony & Information Analysis
Signal analysis scripts operating on `96×96` mouth ROIs SHALL extract visual motion directly via dense Farnebäck optical flow and central ROI intensity proxy (without 68-point full-face dlib), computing cross-lag Spearman $\rho(\tau)$ ($\tau \in [-1000, +1000]\text{ ms}$), shift-predictor sync excess $S$ and Cliff's $\delta$, optical flow median distribution, and KSG ($k=5$) mutual information into `.tsv` tables and a 300 dpi `.png` figure.

#### Scenario: Reproducing Section 3.4 signal metrics across four domains
- **WHEN** `07_signal_analysis.py` runs across Wav2Lip (100 clips), Sonic (100 clips), Klokah (50 clips), and YouTube News (15 clips)
- **THEN** summary TSVs and the 300 dpi figure MUST be written without NaN values or full-face dlib errors
