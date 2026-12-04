#!/bin/bash
#SBATCH --job-name=dino_nb33_dln
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=galvani-cn205,galvani-cn213,galvani-cn232
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --output=/mnt/lustre/home/schreiber/szb389/mlgidDETECT_DINO_HEATMAP/heatmap/sbatch/dino_nb33_dln-%j.out
# DECODER-LAYER NOISE TEST (2026-12-04): the seed recipe below with ONLY decoder_layer_noise=True, dln_xy_noise=0.05, dln_hw_noise=0.8 added (env DLN_XY / DLN_HW to change).
# Why: Voelter et al. 2026 (sec. 2.2) report noise parameters "xy" 0.05 and "wh" 0.8 (compared with 0.2) for GIWAXS. The 0.2 default matches dln_xy_noise / dln_hw_noise of the DINO configs
# (switched off in every config of the group's DINO repo, all branches), so this reading enables them. It perturbs the decoder's reference boxes between layers 1..5 (x (1 + (u - 0.5) * scale)), not the denoising labels;
# which of the two the paper means is NOT certain. Smoke-tested on CPU with the 3,3 baseline checkpoint (perturber active in 5 layers, max change 2.5 % position / 40 % size, outputs finite).
# Own folder dino_nb_3.0_3.0_lr4e5_dln<xy>_<wh>_seed<SEED>; compare with dino_nb_3.0_3.0_lr4e5_1 / _seed1 / _seed2 (0.605 organic / 0.711 on 41, mean of 3). One seed cannot resolve differences below the seed spread (about 0.017 organic).
# DINO at the heatmap's best box: the nb_legacy baseline A recipe (backbone_curation/ssl/run_detector_nb_legacy.sbatch, config DINO_4scale_swin_ssl_nb.py,
# legacy sim, SimMIM backbone, batch 2, lr = lr_backbone = 4e-5, lr drop 280, dn_number 100, seed 42, eval every 2 epochs) with ONLY
#   box_sigma_halfwidth = (1.5, 1.5)  ->  a_coef = w_coef = 3.0 (box = centre +- 1.5 sigma, same as heatmap --box_coef 3.0,3.0)
#   epochs = 380   (baseline A was stopped at epoch ~370; the lr drop at 280 is unchanged)
# SEED SWITCH (2026-11-22): sbatch --export=ALL,SEED=1 (and 2): the same recipe as dino_nb_3.0_3.0_lr4e5_1 (seed 42) with --seed $SEED, own folder dino_nb_3.0_3.0_lr4e5_seed$SEED.
# Fresh run in its own folder. The in-training eval scores against the STORED GT (coef 2,2) and is NOT reported; the final numbers come from the
# scaled-GT scoring at the end (HM_GT_BOX_COEF=3.0,3.0). Resumable: on a timeout resubmit the same script (main.py resumes from checkpoint.pth).
# The DINO repo is only read here (never written; no .pyc).
REPO=/mnt/lustre/home/schreiber/szb389/mlgidDETECT_DINO
HM=/mnt/lustre/home/schreiber/szb389/mlgidDETECT_DINO_HEATMAP
PY=/home/schreiber/szb389/.conda/envs/DINO_GIWAXS/bin/python
RUNS=/mnt/lustre/work/schreiber/szb389/datasets/DINO_BACKBONE_curation/detector_runs
SEED=${SEED:-42}
DLN_XY=${DLN_XY:-0.05}; DLN_HW=${DLN_HW:-0.8}
HW=${HW:-1.5}                                  # box_sigma_halfwidth; 1.5 = coef 3.0,3.0 (default, the runs so far), 1.0 = coef 2.0,2.0 (the config default / stored GT), HW=1.0 for the box-size check of 2026-11-26
COEF=$(awk -v h=$HW 'BEGIN{printf "%.1f", 2*h}')
OUT_DIR=$RUNS/dino_nb_${COEF}_${COEF}_lr4e5_dln${DLN_XY}_${DLN_HW}_seed$SEED
BB=/mnt/lustre/work/schreiber/szb389/datasets/DINO_BACKBONE_curation/ssl_runs/simmim1/backbone_export/swin_large_patch4_window12_384_22k.pth
NB=/mnt/lustre/work/schreiber/szb389/datasets/newbox
export PYTHONDONTWRITEBYTECODE=1
for f in "$BB" "$NB/organics_visfix.h5" "$NB/perovskites_nan_wedge_visfix.h5"; do [ -f "$f" ] || { echo "ERROR: missing $f"; exit 1; }; done
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ERROR: no CUDA on $(hostname)"; exit 1; }
mkdir -p "$OUT_DIR"

score() {   # score CKPT_DIR COEF OUTFILE: scaled-GT scoring of a DINO checkpoint with the heatmap evaluator (not fatal)
  ( cd "$HM" && PYTHONPATH=$HM:$REPO HM_DATA_DIR=/mnt/lustre/work/schreiber/szb389/datasets/newbox_visfix_links HM_GT_BOX_COEF="$2" \
    $PY -u heatmap/evaluate.py ssl1=dino:"$1/checkpoint.pth" > "$3" 2>&1 ); echo "score $1 coef $2 rc=$? -> $3"
}
[ -f "$OUT_DIR/checkpoint.pth" ] && echo "[run] resuming from $OUT_DIR/checkpoint.pth" || echo "[run] fresh start: box ($HW,$HW) sigma half-width = coef $COEF/$COEF"
cd "$REPO"
PYTHONPATH=$REPO srun $PY -u main.py -c config/DINO/DINO_4scale_swin_ssl_nb.py --output_dir "$OUT_DIR" --seed $SEED \
    --options lr=4e-5 lr_backbone=4e-5 box_sigma_halfwidth=$HW,$HW epochs=380 decoder_layer_noise=True dln_xy_noise=$DLN_XY dln_hw_noise=$DLN_HW
echo "train rc=$?"
# 2) final scaled-GT scoring, run to the end only
grep -q "^378" "$OUT_DIR/exp_ap_organic.txt" 2>/dev/null && score "$OUT_DIR" $COEF,$COEF "$OUT_DIR/evaluate_final_gtscaled.txt" || echo "training not at epoch 378 (the last even eval epoch of 380), no final scoring"
