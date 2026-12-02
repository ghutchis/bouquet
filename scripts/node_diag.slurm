#!/bin/bash
# Why is a bouquet step ~10x slower on the cluster than on the M4 laptop?
# Runs scripts/node_diag.py (kernel ladder: interpreter, dispatcher, in-cache GEMM,
# memory bandwidth, the acquisition's trsm, one real LogEI call, one GFN2 single
# point) on each sampled node in three layouts:
#
#   alone_t1   one copy, 1 thread   -> per-core speed with our 4 CPUs otherwise idle
#   alone_t4   one copy, 4 threads  -> is --cpus-per-task>1 per trial worth it?
#   conc4_t1   4 copies, 1 thread   -> the acq_sweep/window_bench layout (4 arms/node)
#
# Each array task lands on whatever node SLURM gives it, so the array samples the
# node mix and co-tenant load the production runs see. ~10 min per task.
#
#   rsync diag/diag_laptop.json to the cluster first (made on the laptop with
#     KMP_DUPLICATE_LIB_OK=TRUE pixi run --frozen python scripts/node_diag.py --json diag/diag_laptop.json)
#   sbatch scripts/node_diag.slurm
#   pixi run --frozen python scripts/node_diag.py --compare diag/diag_laptop.json --load diag/*_${JOBID}_*.json
#
#SBATCH --job-name=node_diag
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/node_diag_%A_%a.out
#SBATCH --error=logs/node_diag_%A_%a.err

set -euo pipefail
mkdir -p logs diag
export KMP_DUPLICATE_LIB_OK=TRUE
TAG="${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
BASE=diag/diag_laptop.json
CMP=(); [ -f "$BASE" ] && CMP=(--compare "$BASE")

echo "node=$(hostname)  cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
echo "load: $(cat /proc/loadavg)   jobs on node: $(squeue -h -w "$(hostname -s)" 2>/dev/null | wc -l)"
command -v lscpu >/dev/null && lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node\(s\)|L3|CPU max MHz)" || true

echo "== alone_t1"
NODE_DIAG_THREADS=1 pixi run --frozen python scripts/node_diag.py --json "diag/alone_t1_${TAG}.json" "${CMP[@]}"

echo "== alone_t4"
NODE_DIAG_THREADS=4 pixi run --frozen python scripts/node_diag.py --skip-xtb --json "diag/alone_t4_${TAG}.json" "${CMP[@]}"

echo "== conc4_t1"
PIDS=()
for i in 0 1 2 3; do
    NODE_DIAG_THREADS=1 pixi run --frozen python scripts/node_diag.py --json "diag/conc4_t1_${TAG}_c${i}.json" \
        > "logs/node_diag_${TAG}_c${i}.txt" 2>&1 &
    PIDS+=($!)
done
# A bare `wait` returns 0 even when a copy failed; check each one so an incomplete
# four-copy layout fails the task instead of reporting a partial comparison.
FAILED=0
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "conc4_t1 copy c${i} failed (see logs/node_diag_${TAG}_c${i}.txt)" >&2
        FAILED=1
    fi
done
[ "$FAILED" -eq 0 ] || exit 1
pixi run --frozen python scripts/node_diag.py --load diag/conc4_t1_"${TAG}"_c*.json "${CMP[@]}"
