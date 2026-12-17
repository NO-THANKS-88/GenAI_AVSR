# AV-HuBERT Augmentations Specification

## Purpose
Opt-in online visual, temporal, and acoustic augmentation hooks in `scripts/avhubert/{__init__.py,utils.py,hubert_pretraining.py,hubert_dataset.py}`.

## Requirements

### Requirement: Zero-Drift Opt-In Augmentation Defaults
All newly added `AVHubertPretrainingConfig` fields (`video_base_shift`, `video_jitter_max`, `visual_dr_prob`, `spec_aug_prob`, `audio_gain_db`) MUST default to `0` / `0.0`. Random augmentations (`video_jitter_max`, `visual_dr_prob`, `spec_aug_prob`, `audio_gain_db`) MUST only apply when `split == 'train'`; `video_base_shift` applies to any split when non-zero.

#### Scenario: Legacy checkpoint inference compatibility
- **WHEN** loading an existing baseline checkpoint or stripped `v4+` checkpoint with `infer_one_clip.py`
- **THEN** augmentation parameters default to `0 / 0.0` and `noise_wav` empty/disabled checks prevent `ValueError` in `add_noise`

### Requirement: Visual Domain Randomization & SpecAugment
`VisualDomainRandomization` transforms `[T, H, W]` frames in `[0, 255]` using uint8 resolution degradation, Gaussian blur, fused brightness/contrast/gamma 256-entry LUT, and float32 additive sensor noise. `spec_augment_fbank` applies time/frequency masking to `[T, F]` log-fbank features before frame stacking.

#### Scenario: Preserving tensor shapes under dataset augmentation
- **WHEN** `AVHubertDataset.__getitem__` runs with all augmentations enabled
- **THEN** `video_source` preserves `[T, 88, 88, 1]` shape and `audio_source` matches non-augmented frame length without NaN/Inf
