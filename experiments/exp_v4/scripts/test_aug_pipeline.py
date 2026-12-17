#!/usr/bin/env python3
"""Unit tests for Method 4 opt-in visual, temporal, and acoustic augmentations."""

import inspect
import os
import sys
import tempfile
import numpy as np
import torch

sys.path.insert(0, "/workspace/SynthAVSR/fairseq")
sys.path.insert(0, "/workspace/SynthAVSR/avhubert")

import utils as custom_utils
from hubert_dataset import AVHubertDataset
from fairseq.data import Dictionary


def test_shift_video_frames():
    frames = np.arange(10 * 4 * 4, dtype=np.uint8).reshape(10, 4, 4)
    assert np.array_equal(custom_utils.shift_video_frames(frames, 0), frames)
    pos = custom_utils.shift_video_frames(frames, 3)
    assert pos.shape == frames.shape
    assert np.array_equal(pos[0], frames[0]) and np.array_equal(pos[2], frames[0]) and np.array_equal(pos[3], frames[0])
    assert np.array_equal(pos[4], frames[1])
    neg = custom_utils.shift_video_frames(frames, -3)
    assert neg.shape == frames.shape
    assert np.array_equal(neg[0], frames[3]) and np.array_equal(neg[-1], frames[-1])
    large = custom_utils.shift_video_frames(frames, -99)
    assert large.shape == frames.shape and np.array_equal(large[0], frames[-1])
    # Cross-check exact equivalence with shift_roi.py convention: k=-3 (delay 3 frames) == shift=+3
    roi_idx = np.clip(np.arange(len(frames)) - 3, 0, len(frames) - 1)
    assert np.array_equal(pos, frames[roi_idx]), "shift_video_frames(+3) must match shift_roi(k=-3)"
    print("[PASS] shift_video_frames (matches shift_roi.py negated sign)")


def test_visual_domain_randomization():
    rng = np.random.default_rng(0)
    frames = rng.integers(40, 200, size=(25, 96, 96), dtype=np.uint8)
    dr_off = custom_utils.VisualDomainRandomization(prob=0.0)
    assert np.array_equal(dr_off(frames), frames)
    dr_on = custom_utils.VisualDomainRandomization(prob=1.0)
    means, stds = [], []
    for _ in range(10):
        out = dr_on(frames)
        assert out.shape == frames.shape
        assert not np.isnan(out).any() and not np.isinf(out).any()
        assert out.min() >= 0.0 and out.max() <= 255.0
        means.append(float(out.mean()))
        stds.append(float(out.std()))
    assert max(means) - min(means) > 10.0, f"Insufficient brightness spread: {means}"
    print(f"[PASS] VisualDomainRandomization (mean spread {min(means):.1f}..{max(means):.1f})")


def test_spec_augment():
    sig = inspect.signature(custom_utils.spec_augment_fbank)
    assert sig.parameters["freq_mask_max"].default == 4, sig.parameters["freq_mask_max"].default
    rng = np.random.default_rng(1)
    feats = rng.normal(size=(80, 26)).astype(np.float32)
    out = custom_utils.spec_augment_fbank(feats)
    assert out.shape == feats.shape
    assert not np.isnan(out).any() and not np.isinf(out).any()
    print("[PASS] spec_augment_fbank (default freq_mask_max=4)")


def test_dataset_integration():
    # Minimal smoke test using real remapped valid manifest (first 2 items)
    manifest_dir = "/workspace/exp_v4/data"
    dict_obj = Dictionary.load(os.path.join(manifest_dir, "dict.wrd.txt"))
    with open(os.path.join(manifest_dir, "valid.tsv"), "r") as f:
        tsv_lines = f.readlines()[:3]
    with open(os.path.join(manifest_dir, "valid.wrd"), "r") as f:
        wrd_lines = f.readlines()[:2]

    with tempfile.TemporaryDirectory() as tmpd:
        with open(os.path.join(tmpd, "valid.tsv"), "w") as f:
            f.writelines(tsv_lines)
        with open(os.path.join(tmpd, "valid.wrd"), "w") as f:
            f.writelines(wrd_lines)

        noise_snr = eval("(-5, 10)")
        assert noise_snr == (-5, 10)

        # Default (no aug)
        ds_base = AVHubertDataset(
            os.path.join(tmpd, "valid.tsv"),
            sample_rate=16000,
            label_paths=[os.path.join(tmpd, "valid.wrd")],
            label_rates=-1,
            single_target=True,
            pad_list=[dict_obj.pad()],
            eos_list=[dict_obj.eos()],
            label_processors=[lambda x: dict_obj.encode_line(x, append_eos=False, add_if_not_exist=False).long()],
            image_aug=False,
            modalities=["audio", "video"],
            is_s2s=True,
            noise_fn="/workspace/exp_v4/noise/valid.tsv",
            noise_prob=0.6,
            noise_snr=noise_snr,
            noise_num=1,
            video_base_shift=0,
            video_jitter_max=0,
            visual_dr_prob=0.0,
            spec_aug_prob=0.0,
            audio_gain_db=0.0,
        )
        b0 = ds_base[0]
        assert b0["video_source"] is not None and b0["audio_source"] is not None
        assert b0["video_source"].shape[1] == 88 and b0["video_source"].shape[2] == 88, b0["video_source"].shape

        # Augmented train mode
        ds_aug = AVHubertDataset(
            os.path.join(tmpd, "valid.tsv"),
            sample_rate=16000,
            label_paths=[os.path.join(tmpd, "valid.wrd")],
            label_rates=-1,
            single_target=True,
            pad_list=[dict_obj.pad()],
            eos_list=[dict_obj.eos()],
            label_processors=[lambda x: dict_obj.encode_line(x, append_eos=False, add_if_not_exist=False).long()],
            image_aug=True,
            modalities=["audio", "video"],
            is_s2s=True,
            noise_fn="/workspace/exp_v4/noise/valid.tsv",
            noise_prob=0.4,
            noise_snr=noise_snr,
            noise_num=1,
            video_base_shift=2,
            video_jitter_max=3,
            visual_dr_prob=1.0,
            spec_aug_prob=1.0,
            audio_gain_db=6.0,
        )
        a0 = ds_aug[0]
        assert a0["video_source"].shape == b0["video_source"].shape, (a0["video_source"].shape, b0["video_source"].shape)
        assert a0["audio_source"].shape == b0["audio_source"].shape, (a0["audio_source"].shape, b0["audio_source"].shape)
        assert not torch.isnan(a0["video_source"]).any() and not torch.isnan(a0["audio_source"]).any()
        assert not torch.equal(a0["video_source"], b0["video_source"])
        print("[PASS] AVHubertDataset integration (base vs aug shapes & invariance)")


if __name__ == "__main__":
    test_shift_video_frames()
    test_visual_domain_randomization()
    test_spec_augment()
    test_dataset_integration()
    print("ALL AUGMENTATION TESTS PASSED")
