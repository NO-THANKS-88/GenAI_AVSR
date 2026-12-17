## MODIFIED Requirements

### Requirement: Visual Domain Randomization & SpecAugment
`VisualDomainRandomization` SHALL transform `[T, H, W]` frames in `[0, 255]` using uint8 resolution degradation, Gaussian blur, fused brightness/contrast/gamma 256-entry LUT, and float32 additive sensor noise. `spec_augment_fbank` SHALL apply time and frequency masking to `[T, F]` log-fbank features before frame stacking with default `freq_mask_max=4` (for 26-dim log-fbank) so spectral structure is preserved on clean speech.

#### Scenario: Preserving tensor shapes and max frequency mask width
- **WHEN** `spec_augment_fbank` is called with default arguments on `[80, 26]` features and `AVHubertDataset.__getitem__` runs with augmentations enabled
- **THEN** at most 4 frequency channels per mask (`num_freq_masks=2`) are masked, `video_source` preserves `[T, 88, 88, 1]`, and no NaN/Inf values are produced
