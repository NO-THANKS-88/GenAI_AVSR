# Design: exp-v4-1

## Temporal Shift Alignment Analysis
| Data Source | Native A/V Timing (SyncNet) | `v4` Training (`base=-3, jitter=3`) | `v4.1` Training (`base=+2, jitter=3`) |
|---|---|---|---|
| Wav2Lip ROI (`train_30h`) | Video leads ~2.5 frames (`-2.5`) | Effective `-8.5 .. -2.5` (center `-5.5`) | **Effective `-3.5 .. +2.5` (center `-0.5`)** |
| Klokah Real-AV | `0` to `+1` frames | Edge / out-of-range | **Covered inside training range** |
| YouTube News Real-AV | ~`-4` to `-5` frames | Covered | Partial overlap (`-3.5`); eval at `shift=0` |
| Sonic Synthetic | ~`0` frames | Out-of-range | **Covered inside training range** |

All `scripts/avhubert/*` augmentation fields remain 100% opt-in (`0 / 0.0` defaults) and stripped checkpoints export with `video_base_shift=0` and `noise_prob=0.0`.

## Training Schedule
- Base model: `/workspace/models/train_30hal_AV_noisy.pt`
- `max_update=4000`, `lr=[0.00015]`, `warmup_steps=400`, `hold_steps=800`, `decay_steps=2800`, `freeze_finetune_updates=400`, `max_tokens=1000`, `update_freq=[4]`, 2 GPUs (`fp16=true`, `NCCL_SHM_DISABLE=1`, `AVHUBERT_THREADED_LOADER=4`, `dataset.num_workers=0`).
