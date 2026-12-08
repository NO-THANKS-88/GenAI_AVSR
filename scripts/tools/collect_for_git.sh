#!/usr/bin/env bash
# 把散落在各資料夾的程式、設定、結果收集到一個獨立的 git 資料夾，方便推上 GitHub。
# 只收「小而且是我們自己產生」的檔案；語料、音檔、影片、模型權重一律不收（太大，而且有授權限制）。
#
# 用法：改好下面兩行後執行  bash collect_for_git.sh
REPO=~/GAN/GenAI-AVSR             # 你推上 GitHub 的資料夾
GAN=~/GAN                          # 專案根目錄
EXP=~/GAN/exp                      # 新版（無洩題）實驗資料夾；舊版已改名為 exp_v1_seen_speakers，不會被收進來
EVAL_DIR=$EXP/eval                 # run_eval.py 的輸出資料夾
LISTS_DIR=~/GAN/data/lists_v2      # 新版切分清單（只有 INCLUDE_LISTS=true 才會用到）
INCLUDE_LISTS=false                # true 才會收資料切分清單（含語料文字，公開 repo 請保持 false）

set -u
mkdir -p "$REPO"/{scripts/avhubert,scripts/wav2lip,scripts/sonic,scripts/data,scripts/tools,configs,results/eval,results/training,results/meta,results/sync,env}

# 在 GAN 底下找檔案（排除 repo 自己、FFHQ 原圖、資料、舊實驗）；有多份時取「最近修改」的那份
find_one() {
  find "$GAN" -name "$1" -type f -not -path "$REPO/*" -not -path "*/ffhq_raw/*" -not -path "*/data/tsou/*" \
       -not -path "*/exp_v1*" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-
}
copy() {  # copy <檔名> <目的資料夾>
  local src; src=$(find_one "$1")
  if [ -n "$src" ]; then cp "$src" "$2/" && echo "  ✓ $1  ←  $src"; else echo "  ✗ 找不到 $1"; fi
}

echo "[程式]"
for f in prep_one_clip.py infer_one_clip.py batch_prep.py finetune.py run_eval.py make_noise.py \
         analyze_errors.py plot_curves.py check_manifest.py make_filtered.py prep_sonic.py \
         shift_roi.py realign_train.py; do copy "$f" "$REPO/scripts/avhubert"; done
for f in batch_wav2lip.py score_sync.py inspect_sync.py; do copy "$f" "$REPO/scripts/wav2lip"; done
copy batch_sonic.py "$REPO/scripts/sonic"
for f in collect_for_git.sh strip_checkpoints.py fix_paths.py RESTORE.md; do copy "$f" "$REPO/scripts/tools"; done
for f in remap_paths.py make_subset.py select_faces.py; do copy "$f" "$REPO/scripts/data"; done

echo "[環境]"
cp "$GAN/SynthAVSR/avhubert_env.yml" "$REPO/env/avhubert_env.yml" 2>/dev/null && echo "  ✓ avhubert_env.yml（已修正版）"
( cd "$GAN/SynthAVSR" 2>/dev/null && echo "SynthAVSR $(git rev-parse HEAD 2>/dev/null)" ) > "$REPO/env/upstream_commits.txt"
( cd "$GAN/SynthAVSR/fairseq" 2>/dev/null && echo "fairseq $(git rev-parse HEAD 2>/dev/null)" ) >> "$REPO/env/upstream_commits.txt"
W2L=$(dirname "$(find_one batch_wav2lip.py)")
( cd "$W2L" 2>/dev/null && echo "Wav2Lip $(git rev-parse HEAD 2>/dev/null)" ) >> "$REPO/env/upstream_commits.txt"
echo "  ✓ upstream_commits.txt"

echo "[每組實驗的完整訓練設定]"
for d in "$EXP"/train_*; do
  [ -f "$d/.hydra/config.yaml" ] && cp "$d/.hydra/config.yaml" "$REPO/configs/$(basename "$d").yaml" && echo "  ✓ $(basename "$d").yaml"
done

echo "[結果]"
# 所有測試集（wav2lip、sonic、sonic_shift*）的結果表、錯誤分析與圖
n=0
for f in "$EVAL_DIR"/results*.tsv "$EVAL_DIR"/error_breakdown*.tsv "$EVAL_DIR"/*.png; do
  [ -f "$f" ] && cp "$f" "$REPO/results/eval/" && echo "  ✓ $(basename "$f")" && n=$((n+1))
done
[ "$n" -eq 0 ] && echo "  ✗ $EVAL_DIR 裡找不到結果"
for f in training_curves.png training_summary.tsv; do
  [ -f "$EXP/plots/$f" ] && cp "$EXP/plots/$f" "$REPO/results/training/" && echo "  ✓ plots/$f"
done
cp "$EXP/noise/speaker_groups.txt" "$REPO/results/meta/" 2>/dev/null && echo "  ✓ speaker_groups.txt"
cp "$GAN/data/tsou/synth/face_map.tsv" "$REPO/results/meta/" 2>/dev/null && echo "  ✓ face_map.tsv"
cp "$GAN/faces/faces.tsv" "$REPO/results/meta/" 2>/dev/null && echo "  ✓ faces.tsv"
# SyncNet 分數（只有句子編號與分數，不含語料內容）
cp "$EXP/sync/sync_scores.tsv" "$REPO/results/sync/" 2>/dev/null && echo "  ✓ sync_scores.tsv"

if [ "$INCLUDE_LISTS" = true ]; then
  mkdir -p "$REPO/lists" && cp "$LISTS_DIR"/*.tsv "$REPO/lists/" && echo "  ✓ 資料切分清單"
fi

cat > "$REPO/.gitignore" <<'EOF'
# 大檔案與受授權限制的資料一律不進版控
*.pt
*.pth
*.wav
*.mp4
*.tar
*.jpg
data/
checkpoints/
__pycache__/
*.log
EOF
echo
echo "[確認是新版結果]（30h A 乾淨應為 36.58；舊版有洩題的是 36.50）"
grep -P "^train_30h_A\taudio\tclean" "$REPO/results/eval/results.tsv" 2>/dev/null || echo "  ✗ results.tsv 不存在"
echo
echo "完成！收集到 $REPO"
du -sh "$REPO"
