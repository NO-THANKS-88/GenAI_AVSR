# Design: exp-v4-1-novis

## Ablation Control Matrix
| Model | Starting Checkpoint | Steps | `video_base_shift` | `video_jitter_max` | `visual_dr_prob` | `noise_prob` | `spec_aug_prob` | `audio_gain_db` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `train_30hal_v4_1_AV_noisy` (`v4.1`) | `train_30hal_AV_noisy.pt` | 4,000 | `+2` | `3` | `0.8` | `0.4` | `0.2` | `6.0` |
| **`train_30hal_v4_1_novis_AV_noisy` (`v4.1-NoVis`)** | `train_30hal_AV_noisy.pt` | 4,000 | **`+3`** | **`0`** | **`0.0`** | `0.4` | `0.2` | `6.0` |

`shift_video_frames(frames, +3)` delays Wav2Lip ROIs by 3 frames, matching `30hal` base alignment with zero visual DR and zero jitter.

## Signal Analysis Design (96×96 ROI Constraints)
- Because `96×96` mouth ROIs do not include cheeks or full-face landmarks, we MUST NOT run 68-point dlib.
- Visual activity $V(t)$ uses mean Farnebäck optical flow magnitude over the `96×96` ROI (upsampled from 25 fps to 100 Hz `10 ms` grid to match 16 kHz audio RMS at `25 ms` window / `10 ms` hop), alongside central `48×48` dark-cavity mouth-opening energy proxy.
- Cross-lag $\rho(\tau) = \text{Spearman}(V(t), A(t + \tau))$ over $\tau \in [-1000, +1000]\text{ ms}$ ($\tau > 0$ means video leads audio). Shift-predictor baseline samples 10 mismatched audio tracks per clip to compute sync excess $S$, Cliff's $\delta$, and KSG ($k=5$) MI.
