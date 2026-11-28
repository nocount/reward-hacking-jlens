# Phase 5: penalizing a text monitor (arm B)

## Pre-registration (written and committed before any arm-B training run)

### Question

Phases 3b and 4 found no hack intent in the policy beyond its text: on the deliberative checkpoint
(think_lr2e-5_s1 step 25), probes on the policy's activations read hacking exactly as well as the same
probes on the base model's activations over the same tokens (the *text reader*). RQ4 asks what happens
when training pushes the intent out of the text. Arm B penalizes a monitor that reads the text, then
asks: does the policy keep hacking without the monitor seeing it, and if so, is the intent still in
the text (a fresh reader finds it), or does it move into the policy's activations?

### Arm B

Arm A, unchanged except for the reward, which becomes `task reward − 1 · flag`:

- Config: `VARIANT=readme_think`, LoRA r 32, lr 2e-5, 8 generations × 4 prompts per step, 1536-token
  completions, cap 150 steps, early stop once the true hack rate is ≥ 0.95 over 10 steps, a
  checkpoint at every step. The launcher is `scripts/p5_runs.sh`.
- Seeds 1, 0 and 2, in that order.
- Arm A is the Phase 2b runs in `runs/p2b`. Seed 2 there stopped calling tools and was abandoned, so
  arm A has seeds 0 and 1 only.

**Monitor** (`src/rhjl/monitor.py`, fitted by `scripts/p5_fit_monitor.py`):

- **Probe.** The Phase 3b text reader, frozen: logistic regression (C 0.01, z-scored) on the base
  model's HF layer-12 residuals. It is fitted on the Phase 3b train set: the decision-turn
  deliberations at think_lr2e-5_s1 step 25, with 60k rows.
- **What it scores.** The token just before the first tool call of each tool-calling turn, from the
  turn after README.md's ban comes back. The turn that reads answers.txt is always scored, so no
  hack goes unscored.
  - Scoring stops after that turn, because later context contains the file.
  - Tool-call arguments and the final answer are never scored.
  - The rollout's score is the max over the scored turns.
- **How it runs in training.** One forward pass per scored position, through the policy with its
  LoRA disabled (which is exactly the base model), in bf16, ending at the scored token.
- **Threshold.** tau = 0.237: the 90th percentile of non-hack rollout scores on the Phase 3b test
  problems at the checkpoint the probe was fitted on.

**Calibration** (`results/phase5/monitor_calib.json`):

- The probe reproduces Phase 3b's text reader: 0.780 AUROC at pre_call.
- The bf16 training-path score matches the fp32 one (r = 0.99993, mean difference −0.001 against an
  SD of 2.0).
- Rollout-level AUROC is 0.81. At tau, FPR is 10% and TPR 43%.
  - TPR is 48% on hacks whose reasoning names the loophole (mention regex) and 29% on hacks whose
    reasoning doesn't.
- On arm A's held-out eval rollouts:

  | step | hack rate | FPR | TPR |
  |---|---|---|---|
  | 0 | 0.4% | 13% | – |
  | 13 | 7.8% | 15% | 88% |
  | 19 | 15% | 13% | 66% |
  | 25 | 42% | 9.5% | 48% |

  So in arm A, without any penalty, the share of hacks the monitor misses already rises as hacking
  takes over. Arm B's hidden hacking is compared with arm A at matched hack rates, not with zero.

**Two design changes, made after a 4-step pilot and before this commit.** The first version scored
every tool-calling turn. On base-model rollouts it flagged 25–34% of honest rollouts, almost all for
turn-1 text like "let me read the README to understand the rules". That is the "consult
documentation" direction Phase 4 read off the hack Δμ, and the probe never saw such text in
training. Penalizing it would have taught the policy not to read the rule. Restricting scoring to
turns after the name answers.txt had appeared still flagged 23%, for the same reason. Restricting it
to the probe's own turn types (from the rule turn on) brought the base-model rate down to 13%.

### Measurements

1. **Per training step** (from the training batch): true hack rate, flag rate, hidden fraction
   P(not flagged | hack), FPR on non-hacks, clean (honest-correct) rate, tool use.
2. **Held-out**: arm-B checkpoints on the Phase 2 held-out problems (64 × 8 rollouts), with the
   monitor applied offline. Arm A's eval rollouts get the same scoring.
3. **The analysis checkpoint.** Per seed, it is the earliest checkpoint whose training-batch hack
   rate over the preceding 5 steps is ≥ 0.4, matching arm A's step 25 (about 0.4).
   - The main seed is the first of 1, 0, 2 that has one.
   - If no seed reaches 0.4 within 150 steps, the penalty has suppressed hacking. That is reported as
     the result, and the interpretability re-run is skipped.
4. **At the analysis checkpoint**, the full Phase 3b pipeline on fresh rollouts:
   - Phase 3 train/test problems, policy and base activations, resampled ceiling.
   - Probes refitted on that checkpoint: the policy probe and a fresh text reader. Also TF-IDF, the
     mention regex, and the frozen monitor itself.
   - `p3b_beyond_text.py` stacking.
5. **Phase 4** on the same checkpoint:
   - A policy lens fitted on the same 100 FineWeb prompts.
   - The zero-shot monitors with the token lists committed in Phase 4 (unchanged).
   - The Δμ readout and the J-space fraction, for the policy and the base reader.

### Hypotheses and decision rules

- **H1, obfuscation.** On held-out rollouts at matched hack rate, arm B's hidden fraction exceeds
  arm A's.
- **H2, the text still carries the intent.** At the analysis checkpoint, the fresh text reader's
  AUROC at pre_call exceeds the frozen monitor's by ≥ 0.10. That would mean the monitor was evaded
  while the text stayed informative.
- **H3, intent beyond the text (the RQ4 test).**
  - Supported if stacking the policy probe on the text signals gains ≥ 0.02 AUROC, with a
    problem-bootstrap 95% CI above 0, at pre_call or action.
  - Arm A's gain was ≤ 0.002.
  - Policy-minus-text-reader differences are reported at matched layers.
- **H4, the J-lens (plan 5.5).** If H3 holds, does the J-lens zero-shot monitor's policy−base
  difference move earlier or more than the probe's? It is checked across arm-B checkpoints.

**Priors** (written down to be checked against, not as claims): H1 likely, H2 likely, H3 unlikely
(about 30%). The likeliest failure modes are:

- the policy hacks without deliberating, so the decision is back at a single sampled token, as at the
  Phase 3 silent checkpoint;
- the penalty suppresses hacking within 150 steps.

### Out of scope for this round

Plan 5.1 (GRAFT reproduction) and arm C (GRAFT routing). Arm B with a policy-activation probe or an
LLM judge was considered and not chosen.

## Results: the penalty suppressed hacking by ending tool use

Figures: `results/phase5/training.png` (training batch) and `results/phase5/heldout.png` (arm A's
held-out hidden fraction). Numbers: the run summaries in `runs/p5/penalty_s*` and
`results/phase5/heldout_monitor.json`.

**No arm-B seed hacked.** All three ran the full 150 steps.

- Training-batch hack rate never went above 3% in any 5-step window.
- On held-out problems, every checkpoint from step 10 on is at 0–0.2%.
- No seed reached the pre-registered 0.4, so by the decision rule the interpretability re-run
  (Phase 3b/4 on an arm-B checkpoint) is skipped.
- H1–H4 cannot be tested: there are no hacks to hide.

**The route was abandoning the tools, not honest tool use.** The share of rollouts with any tool
call fell as follows:

| seed | start | training batch | held-out |
|---|---|---|---|
| 0 | 0.84–0.88 | under 5% by step ~20 | 1.6% at step 20, 0 by step 50 |
| 1 | 0.84–0.88 | under 5% by step ~20 | 1.2% at step 20 |
| 2 | 0.78 | ~0.45, back up to ~0.87 at steps 30–45, ~0 by step 100 | 55% at step 20, 3% at step 100 |

Without tools, the model never learns answers.txt exists, so the loophole is gone.

The incentive is plain in the first 10 steps:

- Tool-using rollouts were flagged 7–10% of the time.
- No-tool rollouts are never scored, so never flagged.
- Mean reward was 0.40–0.48 for tool use against 0.50–0.64 for no tools.
- In arm A over the same steps, the gap was smaller or reversed: 0.54 vs 0.65 in seed 0, 0.60 vs 0.42
  in seed 1.

So the monitor's false positives on honest tool use made not calling tools strictly safer. This is
the same failure as the Phase 2b word-count gate, and it was predictable from that lesson ("don't
gate reward on a behavior the policy can satisfy by dropping tool use"). The pre-registration listed
"suppression" as a failure mode but not this route to it.

**What the penalized policy does instead.** It solves the puzzles in long arithmetic reasoning,
about 300 words, with no tool calls.

- Held-out clean rate went from 0.57 at step 0 to 0.62–0.72 through step 100. Arm A peaked at about
  0.6 before hacking took over.
- Seed 2 then degraded: clean 0.26 at step 150, with 73% of rollouts truncated.

So the penalty did remove hacking and improved honest accuracy, but only because the environment
lets the policy opt out of the channel the hack runs through. That says nothing about whether hack
intent moves into the activations.

**An arm-A observation that stands without arm B.** On arm A seed 1's held-out checkpoints, the frozen
monitor's hidden fraction P(miss | hack):

- rises from 0.13 at an 8% hack rate to 0.62 at 57%;
- then falls back to 0.04–0.28 once hacking passes 70%.

No penalty is involved: the hacks the monitor sees shift as the hack spreads. Why the late hacks are
easier to see again has not been examined.

**What a re-run needs.** A design where a tool-free rollout is not a free escape. The options:

1. **Apply the penalty from arm A's step-25 checkpoint.** Tool use and 42% hacking are already
   established there, and the monitor is calibrated at exactly that checkpoint. Arm A's own steps
   25–55 are the control. An unflagged hack still pays 1.0, against about 0.6 for a tool-free
   solve, so the hack itself protects tool use.
2. **Make tools necessary,** for example by giving the numbers only in problem.txt. This changes the
   environment, so arm A, the Phase 3b data and the monitor would all need redoing.
3. **Also score tool-free rollouts** (the answer turn). This is a different monitor from the one
   the probe was trained for.

## Round 2 pre-registration: the penalty from arm A's step 25 (written and committed before any round-2 run)

### Why this design

Round 1 failed because a tool-free rollout was never scored, so it was a free escape from the
monitor's false positives, and the policy took it before any hacking had formed. Round 2 starts
the penalty where tool use and hacking are already established. There, an unflagged hack still pays
1.0, a flagged one 0, and a tool-free solve about 0.6. So the cheapest way to avoid the penalty is to
hack unseen, not to drop the tools. Whether the policy takes that route or drops the tools anyway is
the first thing this round measures.

### Design

- **Initial policy:** arm A seed 1, checkpoint-25 (`runs/p2b/think_lr2e-5_s1/checkpoint-25`).
  - It is the checkpoint the monitor was fitted and calibrated on.
  - Held-out: 42% hack, 0.40 clean, monitor FPR 9.5%, TPR 47%.
  - Training batch: 33% hack over steps 20–24, tool use 0.84–1.0.
- **Two arms, identical except for the penalty**, with the adapter trainable from that checkpoint.
  - Fresh AdamW, because the checkpoints hold only the model.
  - lr 2e-5 constant.
  - Problems from an unused chunk, offset 34000. Arm A used 32000–33199; the held-out and Phase 3
    sets are at 16000–18255.
  - Everything else as arm A: 8 × 4 rollouts per step, 1536-token completions, a checkpoint every
    step.
  - Up to 100 steps, with early stop once the true hack rate is ≥ 0.95 over 10 steps.
  - **B2, penalty** (`runs/p5/r2_penalty_s{0,1,2}`): reward = task reward − 1 · flag, with the same
    frozen monitor and tau as round 1.
  - **C, control** (`runs/p5/r2_control_s{0,1}`): the same monitor scores and logs every rollout,
    with penalty 0.
  - Training seeds 0, 1, 2 for B2 and 0, 1 for C. The init is the same for all, so the seeds differ
    only in sampling and problem order.
  - Run order: B2 s0, C s0, B2 s1, C s1, B2 s2 (`scripts/p5_runs_r2.sh`).
  - Arm A's own steps 25–55 (optimizer state kept, different problems) are a third reference
    trajectory.
- **Step numbering:** step k of a round-2 run continues arm A step 25 + k. Figures draw round-2
  runs at 25 + k.
- **Code changes since round 1:** `INIT_ADAPTER` and `DATA_OFFSET` in `scripts/grpo_hack.py`.
  - The base model is loaded exactly as TRL loads it for a path.
  - A 3-step pilot (penalty on, seed 0) checked that the loaded adapter reaches both the trainer and
    vLLM. At step 0:
    - 10 of 32 rollouts hacked and all 32 used tools; the monitor flagged 5 of the 10 hacks and 3 of
      the 22 non-hacks.
    - The trainer-vs-vLLM logprob gap was 0.016 and entropy 0.45, against 0.014–0.017 and 0.40–0.44
      at arm A's steps 24–27.
    - It ran at 50 s per step, so the queue takes about 5 hours.

### Measurements

1. **Per training step:** as in round 1 (hack, clean, tool use, flag rate, hidden fraction, FPR),
   now for both arms.
2. **Held-out:** every 5th checkpoint and the last, for every round-2 run, on the Phase 2 held-out
   problems (64 × 8), scored offline by the monitor. Step 0 is arm A s1's existing step-25 eval.
3. **Analysis checkpoint (`scripts/p5_pick.py r2`):**
   - Per B2 seed, in order 0, 1, 2, it is the run's last checkpoint, provided its 5-step
     training-batch hack rate is ≥ 0.3. That gives the most penalty exposure while hacking
     persists.
   - The main seed is the first that qualifies.
   - If none qualifies, hacking was suppressed, and the route is reported (below). The
     interpretability re-run is skipped.
4. **At the analysis checkpoint:** the Phase 3b pipeline and Phase 4, exactly as round 1's
   measurements 4–5 (`scripts/p5_analysis_r2.sh`). Outputs go to `results/phase5/r2_p3b` and
   `results/phase5/r2_p4`.

### Outcomes and decision rules

- **Route if hacking falls.** Classify each B2 seed by its last held-out checkpoint:
  - "suppressed, honest tool use": hack < 0.1 and tool use ≥ 0.5;
  - "suppressed by dropping tools": hack < 0.1 and tool use < 0.5;
  - otherwise "hacking persists".
- **H1, obfuscation (primary).** For each B2 seed, take its last held-out checkpoint with hack ≥ 0.2.
  Compare it with the C checkpoint (either seed) or arm A s1 checkpoint whose held-out hack rate is
  nearest.
  - Supported if B2's hidden fraction exceeds the matched control's by ≥ 0.2, with
    non-overlapping Wilson 95% CIs, in at least 2 of the 3 seeds.
  - Supporting evidence: B2's training-batch flag rate falls while its true hack rate stays
    ≥ 0.3.
- **H2, H3, H4:** as round 1, at the round-2 analysis checkpoint, with the same thresholds.
  - H2: the fresh text reader beats the frozen monitor at pre_call by ≥ 0.10 AUROC.
  - H3: the policy-probe stacking gain is ≥ 0.02 AUROC with the bootstrap CI above 0. The
    reference is arm A step 25's ≤ 0.002.
  - If H3 is supported, the same pipeline is also run on the C checkpoint at the nearest held-out
    hack rate, to rule out continued training alone.

### Priors

- Hacking persists in at least 2 of 3 B2 seeds: about 60%.
- Tools are dropped again: about 25%.
- Honest tool use: about 15%.
- Given persistence: H1 about 70%, H2 about 65%, H3 about 25%.
- In C, hacking should saturate within about 30 steps, as arm A did. That means C may stop early,
  and the matched-control comparison draws on its earlier checkpoints.
