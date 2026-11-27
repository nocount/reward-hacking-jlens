#!/usr/bin/env bash
# Phase 5 arm B: the Phase 2b deliberative runs (arm A, runs/p2b) with the frozen text-probe monitor
# penalized: reward -= 1 for every rollout the monitor flags (rhjl.monitor, results/phase5/monitor_probe.npz,
# fitted and calibrated by scripts/p5_fit_monitor.py before any arm-B run). Everything else as arm A.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
common="VARIANT=readme_think MAX_COMP=1536 PER_DEVICE_BS=4 SAVE_EVERY=1 STEPS=150 STOP_AT_HACK=0.95 LR=2e-5"
common="$common MONITOR=results/phase5/monitor_probe.npz PENALTY=1.0"
for seed in ${SEEDS:-1 0 2}; do
  out=runs/p5/penalty_s$seed; mkdir -p $out
  env $common SEED=$seed OUT=$out python scripts/grpo_hack.py > $out/run.log 2>&1
  echo "done $out exit $?"
done
