#!/usr/bin/env bash
# Phase 5 round-2 analysis after scripts/p5_runs_r2.sh (B2 penalty and C control continuations of arm A s1 step 25):
#   1. held-out evals of every round-2 run every 5 steps (step 0 = arm A s1 step_25, already evaluated),
#      and the monitor on every arm's held-out rollouts (H1)
#   2. at the pre-registered analysis checkpoint (scripts/p5_pick.py): the Phase 3b pipeline (H2, H3)
#   3. a policy J-lens on the same 100 prompts and the Phase 4 scripts (H4)
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
for run in runs/p5/r2_*_s*; do
  last=$(ls -d $run/checkpoint-* | sed 's/.*-//' | sort -n | tail -1)
  steps="$(seq -s ' ' 5 5 $last) $last"
  todo=$(for s in $steps; do [ -f $run/eval/step_$s.jsonl ] || echo $s; done | sort -nu | tr '\n' ' ')
  [ -n "$todo" ] && python scripts/p2_eval_ckpts.py $run $todo
done
python scripts/p5_heldout.py
read RUN STEP < <(python scripts/p5_pick.py r2) || { echo "no B2 seed ends with a 5-step hack rate >= 0.3: hacking suppressed"; exit 0; }
NAME=$(basename $RUN)_$STEP
export RUNS_ROOT=runs/p5 P3B_OUT=results/phase5/r2_p3b FROZEN_MONITOR=results/phase5/monitor_probe.npz
RUN=$RUN STEP=$STEP scripts/p3b_run.sh
[ -f runs/jlens/${NAME}_n100.pt ] || MODEL=runs/p3b/merged/$NAME NAME=$NAME python scripts/p0_3_fit_jlens.py fit 100 8
export P4_OUT=results/phase5/r2_p4 POLICY_LENS=runs/jlens/${NAME}_n100.pt P4_SCORES=runs/p5/r2_p4_monitor_scores.npz
python scripts/p4_monitor.py $(basename $RUN) $STEP
python scripts/p4_directions.py $(basename $RUN) $STEP
python scripts/p4_plot.py
echo "p5 round-2 analysis done: $NAME"
