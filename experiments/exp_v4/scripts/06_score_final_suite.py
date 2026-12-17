#!/usr/bin/env python3
"""Score final 4-benchmark suite (v4.1 + v4.1-NoVis + mode=a) symmetrically with formosan_core.post_tn."""

import json
import os
from collections import defaultdict
from formosan_core import post_tn

FINAL_PRED = "/workspace/exp_v4/results/final_suite_predictions.jsonl"
V41_PRED = "/workspace/exp_v4/results/v4_1_predictions.jsonl"
OUT_SUMMARY = "/workspace/exp_v4/results/final_suite_summary.tsv"

KLOKAH_BASE_TSV = "/workspace/klokah_eval/results/klokah_summary.tsv"
YT_BASE_TSV = "/workspace/youtube_eval/results/ablation_summary.tsv"
SONIC_BASE_TSV = "/workspace/GenAI_AVSR/results/eval/results_sonic.tsv"
WAV2LIP_BASE_TSV = "/workspace/GenAI_AVSR/results/eval/results.tsv"


def edit_ops(ref_seq, hyp_seq):
    n, m = len(ref_seq), len(hyp_seq)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        ri = ref_seq[i - 1]
        for j in range(1, m + 1):
            if ri == hyp_seq[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dlt = dp[i - 1][j]
                ins = dp[i][j - 1]
                dp[i][j] = min(
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dlt[0] + 1, dlt[1], dlt[2] + 1, dlt[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                    key=lambda x: x[0],
                )
    _, s, d, ins = dp[n][m]
    return s, d, ins, n


def calc_metrics(rows):
    ws = wd = wi = wn = 0
    cs = cd = ci = cn = 0
    for r in rows:
        ref = post_tn(r["ref_raw"], "tsu")
        hyp = post_tn(r["hyp_raw"], "tsu")
        s, d, i, n = edit_ops(ref.split(), hyp.split())
        ws += s
        wd += d
        wi += i
        wn += n
        s, d, i, n = edit_ops(list(ref), list(hyp))
        cs += s
        cd += d
        ci += i
        cn += n
    wer = 100.0 * (ws + wd + wi) / wn if wn else 0.0
    cer = 100.0 * (cs + cd + ci) / cn if cn else 0.0
    return wer, cer, ws, wd, wi, wn


def main():
    preds = []
    seen = set()
    # Read final suite predictions first so full-SNR wav2lip overwrites 3-SNR v4_1 rows if duplicated
    for path in (FINAL_PRED, V41_PRED):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["dataset"], r["model"], r["mode"], r["snr"], r["seg_id"])
                if key not in seen:
                    seen.add(key)
                    preds.append(r)

    groups = defaultdict(list)
    for r in preds:
        groups[(r["dataset"], r["model"], r["mode"], r["snr"])].append(r)

    ds_order = ["klokah_raw", "klokah_norm", "orig_raw", "orig_norm", "synth_wav2lip", "synth_sonic"]
    model_order = [
        ("train_30hal_v4_1_AV_noisy.pt", "av"),
        ("train_30hal_v4_1_AV_noisy.pt", "a"),
        ("train_30hal_v4_1_AV_noisy.pt", "v"),
        ("train_30hal_v4_1_novis_AV_noisy.pt", "av"),
        ("train_30hal_v4_1_novis_AV_noisy.pt", "v"),
    ]
    snr_order = ["clean", "snr10", "snr5", "snr0", "snr-5"]

    tsv_lines = [
        "dataset\tmodel\tmode\tsnr\twer_all\tcer_all\twer_nodigit\tcer_nodigit\twer_left_F\twer_right_M\tS\tD\tI\tN_words"
    ]

    for ds in ds_order:
        print(f"\n==================== {ds} ====================")
        print(f"{'Model':34} {'Mode':4} {'SNR':6} | {'WER':>7} {'CER':>7} | {'Left(F)':>7} {'Right(M)':>8} | {'S/D/I/N'}")
        print("-" * 98)
        for model_name, mode in model_order:
            for snr in (["clean"] if mode == "v" else snr_order):
                rows = groups.get((ds, model_name, mode, snr), [])
                if not rows:
                    continue
                wer, cer, ws, wd, wi, wn = calc_metrics(rows)
                wer_nd, cer_nd, *_ = calc_metrics([r for r in rows if r["has_digits"] == 0])
                left_rows = [r for r in rows if r["active_side"] == "LEFT"]
                right_rows = [r for r in rows if r["active_side"] == "RIGHT"]
                wer_L = calc_metrics(left_rows)[0] if left_rows else -1.0
                wer_R = calc_metrics(right_rows)[0] if right_rows else -1.0
                l_str = f"{wer_L:6.2f}%" if wer_L >= 0 else "    N/A"
                r_str = f"{wer_R:7.2f}%" if wer_R >= 0 else "     N/A"
                tsv_lines.append(
                    f"{ds}\t{model_name}\t{mode}\t{snr}\t{wer:.2f}\t{cer:.2f}\t{wer_nd:.2f}\t{cer_nd:.2f}\t"
                    f"{wer_L:.2f}\t{wer_R:.2f}\t{ws}\t{wd}\t{wi}\t{wn}"
                )
                print(
                    f"{model_name:34} {mode:4} {snr:6} | {wer:6.2f}% {cer:6.2f}% | {l_str} {r_str} | {ws}/{wd}/{wi}/{wn}"
                )

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(tsv_lines) + "\n")
    print(f"\nSaved {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
