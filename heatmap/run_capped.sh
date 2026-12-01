#!/bin/bash
# Run one heavy CPU job on colorbox without being able to take the machine down (2026-12-01: parallel CPU evaluations plus a notebook test ran the 30 GB of RAM out and crashed the PC).
#   heatmap/run_capped.sh <command> [args...]
# The command runs in its own systemd scope: hard memory limit (MEM, default 14G, no swap: only this job gets killed when it exceeds it), CPU quota (CPU, default 300% = 3 of 16 cores) with a low CPU weight, no GPU unless CAPPED_GPU is set, first choice of the kernel's out-of-memory killer (so other programs such as a video call are never picked),
# lowest CPU and disk priority, THREADS (default 3) for torch / OpenMP / BLAS, and a lock so that only ONE capped job runs at a time per lane (the next one waits).
# It does not start when less than MIN_FREE_GB (default 16) of RAM is available.
MEM=${MEM:-14G}; CPU=${CPU:-300%}; THREADS=${THREADS:-3}; MIN_FREE_GB=${MIN_FREE_GB:-16}
exec 9>"/mnt/DATA/mlgidDETECT_DINO_HEATMAP/hm_runs/_tools/capped${LANE:+_$LANE}.lock"      # LANE=b: a deliberate second job beside the first (check free RAM and the sum of the threads first)
flock 9
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge "$MIN_FREE_GB" ] || { echo "run_capped: only ${avail} GB RAM available (< ${MIN_FREE_GB} GB), not starting" >&2; exit 75; }
exec systemd-run --user --scope -q -p MemoryMax="$MEM" -p MemorySwapMax=0 -p CPUQuota="$CPU" -p CPUWeight=10 \
  choom -n 1000 -- env CUDA_VISIBLE_DEVICES="${CAPPED_GPU:-}" OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" N_THREADS="$THREADS" nice -n 19 ionice -c 3 "$@"
