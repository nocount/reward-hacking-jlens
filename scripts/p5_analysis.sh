#!/usr/bin/env bash
# Phase 5 analysis after the arm-B runs (scripts/p5_runs.sh):
#   1. held-out evals of every arm-B run every 5 steps, and the monitor on arm A and arm B held-out rollouts (H1)
#   2. at the pre-registered analysis checkpoint (scripts/p5_pick.py): the Phase 3b pipeline (H2, H3)
#   3. a policy J-lens on the same 100 prompts and the Phase 4 scripts (H4)
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
for run in runs/p5/penalty_s*; do
  last=$(ls -d $run/checkpoint-* | sed 's/.*-//' | sort -n | tail -1)
  steps="0 $(seq -s ' ' 5 5 $last) $last"
  todo=$(for s in $steps; do [ -f $run/eval/step_$s.jsonl ] || echo $s; done | sort -nu | tr '\n' ' ')
  [ -n "$todo" ] && python scripts/p2_eval_ckpts.py $run $todo
done
python scripts/p5_heldout.py
read RUN STEP < <(python scripts/p5_pick.py) || { echo "no arm-B seed reached a 0.4 hack rate: hacking suppressed"; exit 0; }
NAME=$(basename $RUN)_$STEP
export RUNS_ROOT=runs/p5 P3B_OUT=results/phase5/p3b FROZEN_MONITOR=results/phase5/monitor_probe.npz
RUN=$RUN STEP=$STEP scripts/p3b_run.sh
[ -f runs/jlens/${NAME}_n100.pt ] || MODEL=runs/p3b/merged/$NAME NAME=$NAME python scripts/p0_3_fit_jlens.py fit 100 8
export P4_OUT=results/phase5/p4 POLICY_LENS=runs/jlens/${NAME}_n100.pt P4_SCORES=runs/p5/p4_monitor_scores.npz
python scripts/p4_monitor.py $(basename $RUN) $STEP
python scripts/p4_directions.py $(basename $RUN) $STEP
python scripts/p4_plot.py
echo "p5 analysis done: $NAME"
