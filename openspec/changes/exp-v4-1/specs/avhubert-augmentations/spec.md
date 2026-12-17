## MODIFIED Requirements

### Requirement: Visual Domain Randomization & SpecAugment
`VisualDomainRandomization` SHALL transform `[T, H, W]` frames in `[0, 255]` using uint8 resolution degradation, Gaussian blur, fused brightness/contrast/gamma 256-entry LUT, and float32 additive sensor noise. `spec_augment_fbank` SHALL apply time and frequency masking to `[T, F]` log-fbank features before frame stacking with default `freq_mask_max=4` (for 26-dim log-fbank) so spectral structure is preserved on clean speech.

#### Scenario: Preserving tensor shapes under dataset augmentation
- **WHEN** `AVHubertDataset.__getitem__` runs with all augmentations enabled
- **THEN** `video_source` preserves `[T, 88, 88, 1]` shape and `audio_source` matches non-augmented frame length without NaN/Inf

#### Scenario: Default frequency mask width capped at 4 channels
- **WHEN** `spec_augment_fbank` is called with default arguments on `[80, 26]` features
- **THEN** its default `freq_mask_max` parameter equals `4` and no NaN/Inf values are produced
