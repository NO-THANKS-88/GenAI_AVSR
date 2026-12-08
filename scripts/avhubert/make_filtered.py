#!/usr/bin/env python
"""
改進二（篩選）第 2 步：依 SyncNet 分數產生兩份訓練清單。

  train_30hsync：在每位說話者內，拿掉唇形同步分數（LSE-C）最低的 DROP_FRAC 比例
  train_30hrand：在每位說話者內，隨機拿掉「同樣時數」的句子 → 對照組

兩份的資料量相同，差別只在「拿掉的是不是品質差的影片」，這樣比較 AV 模型才能確定
效果來自品質篩選，而不是資料變少。驗證／測試集、詞典完全沿用原本的 train_30h。

用法：
  conda activate avhubert
  python make_filtered.py
之後在 finetune.py 把 DATA 設成 "train_30hsync" 或 "train_30hrand" 訓練
（資料夾名稱刻意不加底線，run_eval.py 才能正確解析實驗名稱）。
"""
import os
import random
import shutil

import numpy as np

# ======================== 設定區（只要改這裡） ========================
DATA_ROOT = "~/GAN/data/tsou/avhubert"
SRC = "train_30h"
SCORES = "~/GAN/exp/sync/sync_scores.tsv"
DROP_FRAC = 0.20                 # 拿掉同步分數最低的 20%
PER_SPEAKER = True               # True：在「每位說話者內」各拿掉最低的 20%（建議）
LIST = "~/GAN/data/lists_v2/train_30h.tsv"   # 取得每句的說話者
SEED = 1234
# =====================================================================


def x(p):
    return os.path.abspath(os.path.expanduser(p))


def main():
    src = x(f"{DATA_ROOT}/{SRC}")
    with open(f"{src}/train.tsv") as f:
        root = f.readline()
        rows = [l for l in f if l.strip()]
    texts = open(f"{src}/train.wrd", encoding="utf-8").read().splitlines()
    assert len(rows) == len(texts), "train.tsv 與 train.wrd 行數不同"
    items = [(r.split("\t")[0], int(r.rstrip("\n").split("\t")[4]) / 16000, r, t) for r, t in zip(rows, texts)]

    score = {}
    with open(x(SCORES)) as f:
        f.readline()
        for l in f:
            uid, _, c, _ = l.rstrip("\n").split("\t")
            score[uid] = float(c)
    missing = [u for u, *_ in items if u not in score]
    if missing:
        print(f"注意：{len(missing)} 句沒有同步分數（影片太短或計算失敗），兩份清單都會保留它們")

    # 分數高低和人臉（說話者）強烈相關：只看全體排名，會整批刪掉某幾位說話者，
    # 混淆「品質」與「說話者」。所以預設在每位說話者內各自篩選，隨機對照組也在每位說話者內抽。
    spk = {l.split("\t")[0]: l.split("\t")[2] for l in open(x(LIST), encoding="utf-8") if l.strip()}
    groups = {}
    for it in items:
        if it[0] in score:
            groups.setdefault(spk.get(it[0], "unk") if PER_SPEAKER else "all", []).append(it)

    rng = random.Random(SEED)
    drop_sync, drop_rand, thresholds = set(), set(), []
    for g, its in sorted(groups.items()):
        its = sorted(its, key=lambda it: score[it[0]])
        n_drop = int(round(len(its) * DROP_FRAC))
        if n_drop == 0:
            continue
        drop_sync |= {it[0] for it in its[:n_drop]}
        thresholds.append(score[its[n_drop - 1][0]])
        target = sum(it[1] for it in its[:n_drop])            # 同一位說話者內，隨機拿掉同樣時數
        pool = its[:]
        rng.shuffle(pool)
        h = 0.0
        for it in pool:
            if h >= target:
                break
            drop_rand.add(it[0])
            h += it[1]

    total = sum(it[1] for it in items)
    for name, drop in (("train_30hsync", drop_sync), ("train_30hrand", drop_rand)):
        d = x(f"{DATA_ROOT}/{name}")
        os.makedirs(d, exist_ok=True)
        kept = [it for it in items if it[0] not in drop]
        with open(f"{d}/train.tsv", "w") as ft, open(f"{d}/train.wrd", "w", encoding="utf-8") as fw:
            ft.write(root)
            for _, _, r, t in kept:
                ft.write(r)
                fw.write(t + "\n")
        for fn in ("valid.tsv", "valid.wrd", "test.tsv", "test.wrd", "dict.wrd.txt"):
            shutil.copy(f"{src}/{fn}", f"{d}/{fn}")
        c = np.array([score[it[0]] for it in kept if it[0] in score])
        print(f"{name:15} 保留 {len(kept):6} 句、{sum(it[1] for it in kept) / 3600:5.2f} 小時"
              f"（原本 {total / 3600:.2f}）｜平均 LSE-C {c.mean():.2f}、最低 5% {np.percentile(c, 5):.2f}")
    if thresholds:
        print(f"\n各組的 LSE-C 門檻範圍：{min(thresholds):.2f} ～ {max(thresholds):.2f}"
              f"（{'每位說話者各自' if PER_SPEAKER else '全體'}拿掉最低 {DROP_FRAC:.0%}）")
    def spk_hours(drop):
        c = {}
        for it in items:
            if it[0] not in drop:
                s_ = spk.get(it[0], "unk")
                c[s_] = c.get(s_, 0) + it[1] / 3600
        return c
    a, b = spk_hours(drop_sync), spk_hours(drop_rand)
    worst = max(a, key=lambda k: abs(a.get(k, 0) - b.get(k, 0)))
    print(f"兩份清單各說話者時數最大差異：{worst} {a.get(worst, 0):.2f}h vs {b.get(worst, 0):.2f}h（越小代表對照越公平）")


if __name__ == "__main__":
    main()
