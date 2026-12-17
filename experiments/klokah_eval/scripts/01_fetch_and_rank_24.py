#!/usr/bin/env python3
"""Fetch zh-TW .vtt subtitles for 24 Klokah Tsou videos, check train_30h leakage, and rank top 6."""
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from formosan_core import canonicalize, inspect_text, post_tn

URLS = [
    "https://www.youtube.com/watch?v=idzEvkvzL5Y",
    "https://www.youtube.com/watch?v=v7jswU2k_iU",
    "https://www.youtube.com/watch?v=0EXzbaAKG0M",
    "https://www.youtube.com/watch?v=Nd6CL26NA9w",
    "https://www.youtube.com/watch?v=f8qXDAejRAI",
    "https://www.youtube.com/watch?v=1NUBflKwh5k",
    "https://www.youtube.com/watch?v=u8eXwsZ24Xs",
    "https://www.youtube.com/watch?v=xXzWSWV0V0s",
    "https://www.youtube.com/watch?v=5W9YFtBKxN8",
    "https://www.youtube.com/watch?v=h_Lf1zsWYfs",
    "https://www.youtube.com/watch?v=wyV_Jq2120g",
    "https://www.youtube.com/watch?v=V3qGLuD2_BM",
    "https://www.youtube.com/watch?v=3xfeZEFwgNM",
    "https://www.youtube.com/watch?v=HaeqZQvw6Xk",
    "https://www.youtube.com/watch?v=-OZI5-SEXN0",
    "https://www.youtube.com/watch?v=IAMEzA7WeC4",
    "https://www.youtube.com/watch?v=vSN3P7-yeyE",
    "https://www.youtube.com/watch?v=rljAzjyYrH4",
    "https://www.youtube.com/watch?v=4QjaK1o9sU0",
    "https://www.youtube.com/watch?v=9j01Tbel_38",
    "https://www.youtube.com/watch?v=qPpSS61Ue88",
    "https://www.youtube.com/watch?v=q6T7sKUmgtc",
    "https://www.youtube.com/watch?v=Dr6dZh7lWYA",
    "https://www.youtube.com/watch?v=2tb_-U7uZ8M",
]

YTDLP = "/opt/conda/bin/yt-dlp"
EVAL_DIR = "/workspace/klokah_eval"
SUBS_DIR = f"{EVAL_DIR}/subs_24"
RESULTS_DIR = f"{EVAL_DIR}/results"
TRAIN_WRD = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/train.wrd"
VALID_WRD = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/valid.wrd"
TEST_WRD = "/nfs/DGX2/Workspace/cyc/GenAI-AVSR-20261127/data/tsou/avhubert/train_30h/test.wrd"


def vid_from_url(url):
    return url.split("v=")[-1].split("&")[0]


def parse_ts(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def parse_and_merge_vtt(path):
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f]
    ts_re = re.compile(r"^(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})")
    raw_cues = []
    i = 0
    while i < len(lines):
        m = ts_re.match(lines[i].strip())
        if m:
            st, en = parse_ts(m.group(1)), parse_ts(m.group(2))
            i += 1
            blk = []
            while i < len(lines) and lines[i].strip():
                blk.append(lines[i].strip())
                i += 1
            if blk:
                tsou = blk[0]
                zh = " ".join(blk[1:]) if len(blk) > 1 else ""
                raw_cues.append({"start": st, "end": en, "tsou": tsou, "zh": zh})
        else:
            i += 1

    # Merge split cues that share exact same zh translation line and gap <= 0.5s
    merged = []
    for c in raw_cues:
        if (
            merged
            and c["zh"]
            and c["zh"] == merged[-1]["zh"]
            and (c["start"] - merged[-1]["end"]) <= 0.5
            and (c["end"] - merged[-1]["start"]) <= 18.0
        ):
            merged[-1]["end"] = c["end"]
            merged[-1]["tsou"] = merged[-1]["tsou"].rstrip() + " " + c["tsou"].lstrip()
        else:
            merged.append(dict(c))
    return merged


def load_wrd_norm(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            t = post_tn(canonicalize(l.strip(), "tsu"), "tsu")
            if t:
                out.append(t)
    return out


def fetch_sub_and_title(url):
    vid = vid_from_url(url)
    vtt_path = f"{SUBS_DIR}/{vid}.zh-TW.vtt"
    meta_path = f"{SUBS_DIR}/{vid}.title.txt"

    # Reuse already-downloaded vtts if present
    pre_vtt = f"/tmp/klokah_check/{vid}.zh-TW.vtt"
    if not os.path.isfile(vtt_path) and os.path.isfile(pre_vtt):
        shutil.copy2(pre_vtt, vtt_path)

    if not os.path.isfile(vtt_path):
        cmd = [
            YTDLP, "--no-simulate", "--write-subs", "--write-auto-subs", "--sub-langs", "zh-TW",
            "--sub-format", "vtt", "--skip-download", "--sleep-requests", "0.5",
            "--print", "%(title)s",
            "-o", f"{SUBS_DIR}/%(id)s.%(ext)s",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        out_all = (res.stdout or "") + "\n" + (res.stderr or "")
        low = out_all.lower()
        if "confirm you" in low or "sign in to confirm" in low or "captcha" in low:
            raise RuntimeError(f"YouTube anti-bot/CAPTCHA gate hit on {vid}:\n{out_all}")
        title = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else vid
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(title + "\n")
    else:
        title = open(meta_path, encoding="utf-8").read().strip()

    return vid, title, vtt_path if os.path.isfile(vtt_path) else None


def main():
    os.makedirs(SUBS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    tr30 = load_wrd_norm(TRAIN_WRD)
    val30 = set(load_wrd_norm(VALID_WRD))
    tst30 = set(load_wrd_norm(TEST_WRD))
    tr30_set = set(tr30)
    tr30_words = Counter(w for s in tr30 for w in s.split())
    tr30_word_sets = [(s, set(s.split())) for s in tr30_set]

    summary_rows = []
    all_video_utts = {}

    for url in URLS:
        vid, title, vtt_path = fetch_sub_and_title(url)
        if not vtt_path:
            print(f"[SKIP] {vid}: no zh-TW .vtt ({title})")
            summary_rows.append({
                "vid": vid, "title": title, "total_utts": 0, "leaked_utts": 0,
                "kept_utts": 0, "overlap_pct": 100.0, "kept_words": 0,
                "oov_tok_pct": 100.0, "oov_type_pct": 100.0, "has_x_for_u": 0,
            })
            continue

        cues = parse_and_merge_vtt(vtt_path)
        has_x_u = any(("x" in c["tsou"].lower() and "ʉ" not in c["tsou"].lower()) for c in cues)

        kept = []
        leaked = 0
        val_test_hits = 0
        for idx, c in enumerate(cues):
            dur = round(c["end"] - c["start"], 3)
            clean_txt = canonicalize(c["tsou"], "tsu")
            post_txt = post_tn(clean_txt, "tsu")
            info = inspect_text(clean_txt, "tsu")
            if not post_txt or dur < 1.0 or dur > 19.0:
                continue

            ws = set(post_txt.split())
            is_exact = post_txt in tr30_set
            is_substr = (len(post_txt) >= 8) and any((post_txt in s or s in post_txt) for s in tr30_set)
            best_j = 0.0
            for _, s_ws in tr30_word_sets:
                inter = len(ws & s_ws)
                if inter:
                    j = inter / len(ws | s_ws)
                    if j > best_j:
                        best_j = j
            is_leaked = is_exact or is_substr or (best_j >= 0.6)
            if post_txt in val30 or post_txt in tst30:
                val_test_hits += 1

            if is_leaked:
                leaked += 1
            else:
                kept.append({
                    "vid": vid,
                    "title": title,
                    "utt_idx": idx,
                    "start": round(c["start"], 3),
                    "end": round(c["end"], 3),
                    "duration": dur,
                    "raw_tsou": c["tsou"],
                    "zh": c["zh"],
                    "clean_text": clean_txt,
                    "post_tn": post_txt,
                    "has_digits": info.has_digits,
                    "max_jaccard_tr30": round(best_j, 3),
                })

        tot = leaked + len(kept)
        ov_pct = (100.0 * leaked / tot) if tot else 100.0
        kept_toks = [w for k in kept for w in k["post_tn"].split()]
        kept_types = set(kept_toks)
        oov_tok = [w for w in kept_toks if w not in tr30_words]
        oov_typ = [w for w in kept_types if w not in tr30_words]
        oov_tok_pct = (100.0 * len(oov_tok) / len(kept_toks)) if kept_toks else 100.0
        oov_typ_pct = (100.0 * len(oov_typ) / len(kept_types)) if kept_types else 100.0

        summary_rows.append({
            "vid": vid, "title": title, "total_utts": tot, "leaked_utts": leaked,
            "kept_utts": len(kept), "overlap_pct": ov_pct, "kept_words": len(kept_toks),
            "oov_tok_pct": oov_tok_pct, "oov_type_pct": oov_typ_pct, "has_x_for_u": int(has_x_u),
            "val_test_hits": val_test_hits,
        })
        all_video_utts[vid] = kept

    # Rank: lowest overlap_pct, most kept_utts, most kept_words
    ranked = sorted(summary_rows, key=lambda r: (r["overlap_pct"], -r["kept_utts"], -r["kept_words"]))

    tsv_path = f"{RESULTS_DIR}/subs_leakage_24.tsv"
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("vid\ttotal_utts\tleaked_utts\tkept_utts\toverlap_pct\tkept_words\toov_tok_pct\toov_type_pct\ttitle\n")
        for r in ranked:
            f.write(
                f"{r['vid']}\t{r['total_utts']}\t{r['leaked_utts']}\t{r['kept_utts']}\t"
                f"{r['overlap_pct']:.1f}\t{r['kept_words']}\t{r['oov_tok_pct']:.1f}\t"
                f"{r['oov_type_pct']:.1f}\t{r['title']}\n"
            )

    print(f"\n{'VID':12} {'Tot':>3} {'Leak':>4} {'Kept':>4} {'Ov%':>6} {'Wds':>4} {'OOVt%':>6} {'OOVy%':>6} | Title")
    print("-" * 92)
    for r in ranked:
        print(
            f"{r['vid']:12} {r['total_utts']:3d} {r['leaked_utts']:4d} {r['kept_utts']:4d} "
            f"{r['overlap_pct']:5.1f}% {r['kept_words']:4d} {r['oov_tok_pct']:5.1f}% {r['oov_type_pct']:5.1f}% | {r['title'][:45]}"
        )

    top6 = [r for r in ranked if r["kept_utts"] > 0][:6]
    sel_path = f"{RESULTS_DIR}/selected_6_utts.jsonl"
    with open(sel_path, "w", encoding="utf-8") as f:
        for r in top6:
            for u in all_video_utts[r["vid"]]:
                f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"\nAuto-selected top 6 (by lowest overlap, most kept utts): {[r['vid'] for r in top6]}")
    print(f"Total kept utterances across top 6: {sum(r['kept_utts'] for r in top6)}, words: {sum(r['kept_words'] for r in top6)}")


if __name__ == "__main__":
    main()
