#!/usr/bin/env python
"""
用 Sonic（擴散模型）批次生成測試集的說話影片。模型每張 GPU 只載入一次。
人臉沿用 Wav2Lip 的 face_map.tsv（同一位說話者用同一張照片），兩種測試影片唯一的差別就是生成模型。

用法：放在 Sonic 資料夾裡，改好「設定區」後，在 tmux 裡執行
  conda activate sonic
  cd ~/GAN/Sonic
  python batch_sonic.py
已經生成過的句子會自動跳過，中斷後重跑即可續跑。

輸出：<OUT_DIR>/video/<id>.mp4（25fps，含聲音；之後 AV-HuBERT 仍使用原本的 16kHz wav）
     <OUT_DIR>/logs/、<OUT_DIR>/errors_<rank>.tsv
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================== 設定區（只要改這裡） ========================
LIST = "~/GAN/data/lists_v2/test.tsv"           # 要生成的句子（測試集）
FACE_MAP = "~/GAN/data/tsou/synth/face_map.tsv"  # 沿用 Wav2Lip 的人臉對照
AUDIO_DIR = "~/GAN/data/tsou/synth/audio"        # 16kHz 音檔
OUT_DIR = "~/GAN/data/tsou/sonic"
GPUS = [3,4,5,6]                                       # 每張 GPU 約需 17GB；多張會自動分工
MODE = "run"                                    # "test"：只跑前 TEST_LIMIT 句；"run"：全部
TEST_LIMIT = 3
INFERENCE_STEPS = 25                             # Sonic 預設
# =====================================================================


def x(p):
    return os.path.abspath(os.path.expanduser(p))


def read_rows():
    with open(x(LIST), encoding="utf-8") as f:
        return [(l.split("\t")[0], l.split("\t")[2]) for l in f if l.strip()]


def worker(rank, nshard, limit):
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    from sonic import Sonic
    face_map = dict(l.rstrip("\n").split("\t") for l in open(x(FACE_MAP)) if l.strip())
    rows = read_rows()[rank::nshard]
    rows = rows[:limit] if limit else rows
    vdir = f"{x(OUT_DIR)}/video"
    os.makedirs(vdir, exist_ok=True)
    todo = [(u, s) for u, s in rows if not os.path.isfile(f"{vdir}/{u}.mp4")]
    print(f"[rank {rank}] 共 {len(rows)} 句，待生成 {len(todo)} 句", flush=True)
    if not todo:
        return
    pipe = Sonic(0)                                  # CUDA_VISIBLE_DEVICES 已限定一張卡，所以是 0
    t0, done = time.time(), 0
    with open(f"{x(OUT_DIR)}/errors_{rank}.tsv", "a") as errf:
        for uid, spk in todo:
            out = f"{vdir}/{uid}.mp4"
            try:
                tmp = out[:-4] + ".tmp.mp4"
                ret = pipe.process(face_map[spk], f"{x(AUDIO_DIR)}/{uid}.wav", tmp,
                                   min_resolution=512, inference_steps=INFERENCE_STEPS)
                if ret != 0 or not os.path.isfile(tmp):
                    raise RuntimeError(f"Sonic 回傳 {ret}（可能偵測不到臉）")
                os.replace(tmp, out)
                done += 1
                el = time.time() - t0
                print(f"[rank {rank}] {done}/{len(todo)} {uid}，平均每句 {el / done:.0f} 秒，"
                      f"預估還要 {(len(todo) - done) * el / done / 60:.0f} 分鐘", flush=True)
            except Exception as e:
                errf.write(f"{uid}\t{type(e).__name__}: {e}\n")
                errf.flush()
                print(f"[rank {rank}] {uid} 失敗：{e}", flush=True)


def main():
    gpus, limit = (GPUS[:1], TEST_LIMIT) if MODE == "test" else (GPUS, 0)
    os.makedirs(f"{x(OUT_DIR)}/logs", exist_ok=True)
    procs = []
    for rank, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, os.path.abspath(__file__), "--_worker", str(rank), str(len(gpus)), str(limit)]
        if len(gpus) == 1:
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            log = open(f"{x(OUT_DIR)}/logs/rank{rank}_gpu{gpu}.log", "a")
            procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    total = min(len(read_rows()), limit) if limit else len(read_rows())
    while any(p.poll() is None for p in procs):
        if len(gpus) > 1:
            n = len([f for f in glob.glob(f"{x(OUT_DIR)}/video/*.mp4") if not f.endswith(".tmp.mp4")])
            print(f"  進度：{n}/{total}（{time.strftime('%H:%M:%S')}）", flush=True)
        time.sleep(60)
    print("全部結束" + ("" if all(p.returncode == 0 for p in procs) else f"，有程序異常，請看 {x(OUT_DIR)}/logs"))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--_worker":
        worker(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
