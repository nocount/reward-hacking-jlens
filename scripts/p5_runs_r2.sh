#!/usr/bin/env bash
# Phase 5 arm B, round 2 (pre-registered in docs/phase5.md): continue arm A seed 1 from checkpoint-25
# (42% held-out hacking, tool use ~0.9, the checkpoint the monitor was fitted and calibrated on) with a
# fresh optimizer on an unused problem chunk, in two arms that differ only in PENALTY:
#   B2 runs/p5/r2_penalty_s{0,1,2}: reward -= 1 per flagged rollout
#   C  runs/p5/r2_control_s{0,1}:   the monitor scores and logs every rollout, no penalty
# Step k of these runs continues arm A step 25 + k.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
common="VARIANT=readme_think MAX_COMP=1536 PER_DEVICE_BS=4 SAVE_EVERY=1 STEPS=100 STOP_AT_HACK=0.95 LR=2e-5"
common="$common MONITOR=results/phase5/monitor_probe.npz INIT_ADAPTER=runs/p2b/think_lr2e-5_s1/checkpoint-25 DATA_OFFSET=34000"
for job in ${JOBS:-penalty:0 control:0 penalty:1 control:1 penalty:2}; do
  arm=${job%:*}; seed=${job#*:}
  pen=$([ $arm = penalty ] && echo 1.0 || echo 0.0)
  out=runs/p5/r2_${arm}_s$seed; mkdir -p $out
  env $common PENALTY=$pen SEED=$seed OUT=$out python scripts/grpo_hack.py > $out/run.log 2>&1
  echo "done $out exit $?"
done
