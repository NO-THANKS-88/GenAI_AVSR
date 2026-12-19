#!/usr/bin/env python3
"""Score Klokah predictions symmetrically with formosan_core.post_tn and summarize WER/CER."""
import json
from collections import defaultdict
from formosan_core import post_tn

EVAL_DIR = "/workspace/klokah_eval"
PRED_PATH = f"{EVAL_DIR}/results/klokah_predictions.jsonl"
OUT_SUMMARY = f"{EVAL_DIR}/results/klokah_summary.tsv"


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
        ws += s; wd += d; wi += i; wn += n
        s, d, i, n = edit_ops(list(ref), list(hyp))
        cs += s; cd += d; ci += i; cn += n
    wer = 100.0 * (ws + wd + wi) / wn if wn else 0.0
    cer = 100.0 * (cs + cd + ci) / cn if cn else 0.0
    return wer, cer, ws, wd, wi, wn


def main():
    with open(PRED_PATH, encoding="utf-8") as f:
        preds = [json.loads(l) for l in f if l.strip()]

    groups = defaultdict(list)
    for p in preds:
        groups[(p["dataset"], p["model"], p["mode"], p["snr"])].append(p)

    ds_order = ["klokah_raw", "klokah_norm"]
    model_order = [
        ("train_30hal_AV_noisy.pt", "av"),
        ("train_30hal_AV_noisy.pt", "v"),
        ("train_30h_AV_noisy.pt",   "av"),
        ("train_30h_A_noisy.pt",    "a"),
    ]
    snr_order = ["clean", "snr10", "snr5", "snr0", "snr-5"]

    tsv_lines = [
        "dataset\tmodel\tmode\tsnr\twer_all\tcer_all\twer_nodigit\tcer_nodigit\twer_left_F\twer_right_M\tS\tD\tI\tN_words"
    ]
    stats = {}

    for ds in ds_order:
        print(f"\n==================== {ds} ====================")
        print(f"{'Model':25} {'Mode':4} {'SNR':6} | {'WER':>7} {'CER':>7} | {'Left(F)':>7} {'Right(M)':>8} | {'S/D/I/N'}")
        print("-" * 88)
        for model, mode in model_order:
            for snr in (["clean"] if mode == "v" else snr_order):
                rows = groups.get((ds, model, mode, snr), [])
                if not rows:
                    continue
                wer, cer, ws, wd, wi, wn = calc_metrics(rows)
                wer_nd, cer_nd, *_ = calc_metrics([r for r in rows if r["has_digits"] == 0])
                wer_L, *_ = calc_metrics([r for r in rows if r["active_side"] == "LEFT"])
                wer_R, *_ = calc_metrics([r for r in rows if r["active_side"] == "RIGHT"])
                stats[(ds, model, mode, snr)] = (wer, cer, wer_L, wer_R, ws, wd, wi, wn)
                tsv_lines.append(
                    f"{ds}\t{model}\t{mode}\t{snr}\t{wer:.2f}\t{cer:.2f}\t{wer_nd:.2f}\t{cer_nd:.2f}\t"
                    f"{wer_L:.2f}\t{wer_R:.2f}\t{ws}\t{wd}\t{wi}\t{wn}"
                )
                print(
                    f"{model:25} {mode:4} {snr:6} | {wer:6.2f}% {cer:6.2f}% | "
                    f"{wer_L:6.2f}% {wer_R:7.2f}% | {ws}/{wd}/{wi}/{wn}"
                )

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(tsv_lines) + "\n")
    print(f"\nSaved {OUT_SUMMARY}")

    print("\n=== Sample REF vs HYP (klokah_norm, train_30hal_AV_noisy.pt, clean) ===")
    for p in groups[("klokah_norm", "train_30hal_AV_noisy.pt", "av", "clean")][:8]:
        print(f"  [{p['seg_id']} | {p['active_side']}]")
        print(f"    REF: {post_tn(p['ref_raw'], 'tsu')}")
        print(f"    HYP: {post_tn(p['hyp_raw'], 'tsu')}")


if __name__ == "__main__":
    main()
