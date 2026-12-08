#!/usr/bin/env python
"""
把 fairseq 的 checkpoint_best.pt 瘦身後另存，方便備份。

fairseq 的 checkpoint 除了模型權重，還存了 Adam 優化器的狀態（大約是模型的 2 倍大），
只拿來「辨識／評估」或「當作起點再微調」時都用不到。拿掉之後檔案通常只剩原本的 1/3 左右，
而且 run_eval.py / infer_one_clip.py 照樣能讀。原始檔不會被修改。

用法：
  conda activate avhubert
  python strip_checkpoints.py
輸出：<OUT_DIR>/<實驗名稱>.pt
"""
import glob
import os

import torch

# ======================== 設定區（只要改這裡） ========================
EXP_ROOT = "~/GAN/exp"                  # 新版實驗（無洩題）
OUT_DIR = "~/GAN/backup/models"
CKPT_NAME = "checkpoint_best.pt"
DROP_KEYS = ["last_optimizer_state"]    # 拿掉的部分（優化器狀態）
# =====================================================================


def main():
    out = os.path.expanduser(OUT_DIR)
    os.makedirs(out, exist_ok=True)
    total_in = total_out = 0
    for ckpt in sorted(glob.glob(os.path.expanduser(f"{EXP_ROOT}/train_*/checkpoints/{CKPT_NAME}"))):
        name = ckpt.split(os.sep)[-3]
        dst = f"{out}/{name}.pt"
        if os.path.isfile(dst):
            print(f"  已存在，跳過：{dst}")
            continue
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        for k in DROP_KEYS:
            state.pop(k, None)
        if "optimizer_history" in state:               # 只留紀錄，不影響載入
            for h in state["optimizer_history"]:
                h.pop("optimizer", None)
        torch.save(state, dst)
        a, b = os.path.getsize(ckpt), os.path.getsize(dst)
        total_in, total_out = total_in + a, total_out + b
        print(f"  {name:22} {a / 1e9:5.2f} GB → {b / 1e9:5.2f} GB")
    if total_in:
        print(f"合計 {total_in / 1e9:.1f} GB → {total_out / 1e9:.1f} GB，存在 {out}")
    print("提醒：可以用 infer_one_clip.py 拿瘦身後的檔案跑一句，確認讀得到再刪原檔。")


if __name__ == "__main__":
    main()
