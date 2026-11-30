#!/bin/bash
# colorbox1 queue 43 (detached), user go 2026-11-25: two frozen ViT-H+/16 heatmap probes, same recipe as the frozen ConvNeXt-L 120-epoch runs (queue 26 / 29), seed 42, only the backbone weights differ:
#   A  public DINOv3 ViT-H+ weights                         -> hm_dinov3vith16plus_public_frozen_..._seed42_newbox_3.0_3.0
#   B  own teacher of the 30k pretraining at step 6380      -> hm_dinov3vith16plus_pretrain30k_step6380_frozen_..._seed42_newbox_3.0_3.0   (pretrain_runs/vith16plus_30k_sk2_step6380/backbone_teacher.pth)
# Smoke test 2026-11-25: 252 s/epoch, peak GPU 10.2 GB of 12.2 GB, peak RAM 11.3 GB -> about 8.7 h per run. RAM watchdog kills the training when MemAvailable < 6 GiB; it resumes from its own checkpoint.pth (up to 4 attempts, each waits for 9 GB).
# SEED=1 QN=44 heatmap/queue_vith_probe.sh = the second seed (user go 2026-11-26, after the seed-42 result A 0.6230 / 0.6831, B 0.6634 / 0.7115 organic / 41); defaults SEED=42 QN=43.
# Status: hm_runs/_tools/queue${QN}_status.txt (last line QUEUE${QN} ALL DONE). Shares the GPU lock. A frozen probe predicts the unfrozen result badly (3k ConvNeXt pretraining: frozen 41 gain did not survive unfreezing), so read it as no-harm / hint only.
REPO=$HOME/Documents/DINO/mlgidDETECT_DINO_HEATMAP
PY=$HOME/miniconda3/envs/heatmap-smoke/bin/python
DATA=/mnt/DATA/mlgidDETECT_DINO_HEATMAP
RUNS=$DATA/hm_runs
SEED=${SEED:-42}; QN=${QN:-43}
STATUS=$RUNS/_tools/queue${QN}_status.txt
export HM_DATA_DIR=$HOME/Documents/datasets/validationsSets/newbox_visfix HM_DINOV3_REPO=$DATA/backbone_export/dinov3/dinov3_repo
unset HM_SCORE_FLOOR HM_AMP HM_GT_BOX_COEF HM_BB_PATH GIWAXS_BANK
EPOCHS=120
BASE=(--ring_target ridge --tf32 --bs 4 --steps_per_epoch 250 --lr 3e-4 --epochs $EPOCHS --lr_drops 90 112 --eval_interval 2 --box_coef 3.0,3.0 --sim legacy --bb dinov3_vith16plus)
cd "$REPO" || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }
exec 9>"$RUNS/_tools/queue${QN}.lock"
flock -n 9 || { log "another queue${QN} instance holds the lock -> exit"; exit 0; }
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
wait_ram() { local i; for i in $(seq 1 60); do [ "$(avail)" -ge "$1" ] && return 0; sleep 30; done; return 1; }
for f in "$DATA/backbone_export/dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth" "$DATA/pretrain_runs/vith16plus_30k_sk2_step6380/backbone_teacher.pth" "$DATA/pretrain_runs/vith16plus_30k_sk2_final/backbone_teacher.pth"; do [ -f "$f" ] || { log "missing $f -> abort"; exit 1; }; done

probe() {   # probe NAME WEIGHTS
  local NAME=$1 W=$2 R=$RUNS/newbox/runs/$1 att rc
  mkdir -p "$R"
  for att in 1 2 3 4; do
    grep -q "^\[epoch $((EPOCHS-1))\] loss" "$R/train.log" 2>/dev/null && break
    wait_ram 9000 || log "WARNING: MemAvailable stayed below 9 GB for 30 min before attempt $att of $NAME"
    log "START train $NAME attempt $att"
    ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$R/gpu_mem.log"; free -m | awk 'NR==2{print $3}' >> "$R/ram_used_MiB.log"; sleep 5; done ) & SAMP=$!
    HM_GT_BOX_COEF=auto "$PY" -u heatmap/train.py --out "$R" "${BASE[@]}" --bb_path "$W" --seed $SEED >> "$R/train.log" 2>&1 & TP=$!
    ( while :; do av=$(avail); if [ "$av" -lt 6144 ]; then log "WATCHDOG: MemAvailable ${av} MiB < 6 GiB -> killing the training $NAME"; pkill -TERM -P $TP; kill $TP; fi; sleep 10; done ) & WD=$!
    wait $TP; rc=$?
    kill $SAMP $WD 2>/dev/null; wait $SAMP $WD 2>/dev/null
    log "END   train $NAME attempt $att rc=$rc (peak GPU $(sort -n "$R/gpu_mem.log" | tail -n 1) MiB; peak RAM used $(sort -n "$R/ram_used_MiB.log" | tail -n 1) MiB)"
  done
  if ! grep -q "^\[epoch $((EPOCHS-1))\] loss" "$R/train.log" 2>/dev/null; then log "FAILED $NAME: training incomplete after 4 attempts: $(tail -n 3 "$R/train.log" | tr '\n' '|')"; return 1; fi
  [ -f "$R/checkpoint.pth" ] && [ ! -f "$R/final_checkpoint.pth" ] && cp "$R/checkpoint.pth" "$R/final_checkpoint.pth"
  HM_GT_BOX_COEF=auto "$PY" -u heatmap/evaluate.py hm=heatmap:"$R/final_checkpoint.pth" > "$R/evaluate_final_gtscaled.txt" 2>&1; log "EVAL_GTSCALED $NAME rc=$?"
  log "DONE $NAME: $(grep -E '\[hm\+nms\] (organic|41): ap_total' "$R/evaluate_final_gtscaled.txt" | sed 's/(AP by.*//' | tr -s ' ' | tr '\n' ';')"
}

log "QUEUE${QN} START (pid $$)"
exec 8>"$RUNS/_tools/gpu.lock"
log "waiting for the GPU lock"; flock 8; log "GPU lock acquired"
while pgrep -f '^[^ ]*python[^ ]* -u heatmap/train.py' >/dev/null; do sleep 60; done
WHICH=${WHICH:-"public step6380"}     # WHICH=final30k = the finished 30k-step pretraining (user go 2026-11-30)
for w in $WHICH; do
  case $w in
    public)    probe hm_dinov3vith16plus_public_frozen_ridge_long_tf32_seed${SEED}_newbox_3.0_3.0 "$DATA/backbone_export/dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth";;
    step6380)  probe hm_dinov3vith16plus_pretrain30k_step6380_frozen_ridge_long_tf32_seed${SEED}_newbox_3.0_3.0 "$DATA/pretrain_runs/vith16plus_30k_sk2_step6380/backbone_teacher.pth";;
    final30k)  probe hm_dinov3vith16plus_pretrain30k_final_frozen_ridge_long_tf32_seed${SEED}_newbox_3.0_3.0 "$DATA/pretrain_runs/vith16plus_30k_sk2_final/backbone_teacher.pth";;
  esac
done
log "QUEUE${QN} ALL DONE"
