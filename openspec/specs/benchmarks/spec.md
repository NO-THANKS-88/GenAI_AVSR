# Benchmarks Specification

## Purpose
Standardized evaluation and symmetric scoring across Real-AV and synthetic Tsou benchmarks.

## Requirements

### Requirement: Three-Benchmark Suite & Symmetric Normalization
Every fine-tuned AVSR model MUST be evaluated with `beam=20` and `seed=42`, and scored symmetrically on both reference and hypothesis via `formosan_core.post_tn(..., "tsu")`:
1. **Klokah Real-AV** (`klokah_raw`, `klokah_norm`; 50 segments / 362 words): `video_base_shift=0`, `av` at `clean/10/5/0/-5 dB` and `v` at `clean`.
2. **YouTube Tsou News Real-AV** (`orig_raw`, `orig_norm`; 15 segments / 342 words): `video_base_shift=0`, `av` at `clean/10/5/0/-5 dB` and `v` at `clean`.
3. **Teammate Wav2Lip Synthetic Test** (`synth_wav2lip`; 360 segments / 3,339 words): `av` at `clean/0/-5 dB` using Wav2Lip delay alignment (`video_base_shift=+3` in `utils.shift_video_frames`).

#### Scenario: Updating the experiment ledger
- **WHEN** evaluation and scoring finish on all 3 benchmarks
- **THEN** results MUST be appended to `experiments/registry.tsv` and exported model hashes recorded in `experiments/models_manifest.json`
