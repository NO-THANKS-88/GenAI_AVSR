#!/usr/bin/env python
"""
備份搬到新位置後，把清單與設定檔裡寫死的舊路徑換成新路徑。

會處理的檔案：.tsv（訓練清單、噪音清單、face_map）、.yaml（實驗設定）、.txt
不處理的檔案：音檔、影片、模型（裡面沒有需要改的路徑）、.wrd（只有文字）

用法：
  python fix_paths.py                 # 先試跑，只列出會改哪些檔案、各改幾處
  python fix_paths.py --apply         # 確認沒問題再真的改（會先備份成 .bak）
"""
import argparse
import os

# ======================== 設定區（只要改這裡） ========================
OLD = "/mnt/usr1/cyc/GAN"                 # 原本伺服器上的專案根目錄
NEW = os.path.dirname(os.path.abspath(__file__))   # 新的專案根目錄（預設：這個檔案所在的資料夾）
ROOT = NEW                                 # 要掃描的資料夾
EXTS = (".tsv", ".yaml", ".yml", ".txt")
SKIP_DIRS = {"roi", "audio", "video", "envs", ".git"}   # 這些資料夾裡只有大檔案，跳過以節省時間
# =====================================================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的修改（預設只試跑）")
    args = ap.parse_args()
    if OLD.rstrip("/") == NEW.rstrip("/"):
        raise SystemExit(f"新舊路徑相同（{NEW}），不需要修改")

    n_files = n_hits = 0
    for d, subdirs, files in os.walk(ROOT):
        subdirs[:] = [s for s in subdirs if s not in SKIP_DIRS]
        for fn in files:
            if not fn.endswith(EXTS):
                continue
            p = os.path.join(d, fn)
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            hits = text.count(OLD)
            if not hits:
                continue
            n_files, n_hits = n_files + 1, n_hits + hits
            print(f"  {hits:6} 處  {os.path.relpath(p, ROOT)}")
            if args.apply:
                os.replace(p, p + ".bak")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(text.replace(OLD, NEW))
    verb = "已修改" if args.apply else "將修改（試跑，未改動）"
    print(f"\n{verb} {n_files} 個檔案、共 {n_hits} 處：{OLD} → {NEW}")
    if not args.apply and n_files:
        print("確認沒問題後加上 --apply 執行")


if __name__ == "__main__":
    main()
