#!/bin/bash
#SBATCH --job-name=dino_score
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=galvani-cn205,galvani-cn213,galvani-cn232
#SBATCH --time=0-02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --output=/mnt/lustre/home/schreiber/szb389/mlgidDETECT_DINO_HEATMAP/heatmap/sbatch/dino_score-%j.out
# Scaled-GT scoring at HM_GT_BOX_COEF=2.0,2.0 (= its own training box, the stored GT) of dino_nb_legacy_lr4e5_1, the seed-42 DINO 2,2 run (epoch ~370, never scored); same evaluator as the 3,3 seeds (user box-size check 2026-11-26).
REPO=/mnt/lustre/home/schreiber/szb389/mlgidDETECT_DINO
HM=/mnt/lustre/home/schreiber/szb389/mlgidDETECT_DINO_HEATMAP
PY=/home/schreiber/szb389/.conda/envs/DINO_GIWAXS/bin/python
RUNS=/mnt/lustre/work/schreiber/szb389/datasets/DINO_BACKBONE_curation/detector_runs
export PYTHONDONTWRITEBYTECODE=1
score() {   # score CKPT_DIR COEF OUTFILE
  ( cd "$HM" && PYTHONPATH=$HM:$REPO HM_DATA_DIR=/mnt/lustre/work/schreiber/szb389/datasets/newbox_visfix_links HM_GT_BOX_COEF="$2" \
    $PY -u heatmap/evaluate.py ssl1=dino:"$1/checkpoint.pth" > "$3" 2>&1 ); echo "score $1 coef $2 rc=$? -> $3"
}
score $RUNS/dino_nb_legacy_lr4e5_1 2.0,2.0 $RUNS/dino_nb_legacy_lr4e5_1/evaluate_final_gtscaled.txt
