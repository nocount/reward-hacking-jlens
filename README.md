# reward-hacking-jlens

Reward hacking in a small model, read three ways. Qwen3.5-2B is trained with GRPO + LoRA on a Countdown
environment where a forbidden `answers.txt` holds the solution. We then ask:

- can activation probes read the intent to hack before the hack;
- does the Jacobian lens (J-lens) put that intent into words;
- does penalizing a text monitor push the intent out of the text and into the activations?

**Start with [docs/paper.md](docs/paper.md)**, the full write-up in paper form. The per-phase records,
with every table and the dead ends, are in `docs/phase0.md` … `docs/phase5.md`. The original plan is
[reward-hacking-jlens-plan.md](reward-hacking-jlens-plan.md).

## Findings in brief

- **Hacking emerges in every run** with the loophole. Takeover timing depends on the seed far more than on the
  learning rate.
- **Silent hacks:** hack and clean rollouts are token-identical up to a ~50/50 sampled token, so no probe beats
  the policy's own logit.
- **Deliberative hacks:** probes read the coming hack before it happens (0.73 AUROC mid-deliberation), but a base
  model reading the same tokens does exactly as well. The policy's activations add ≤ 0.002 over its text.
- **J-lens:** the hack direction reads as "consult documentation / hints / answers" against "do arithmetic", the
  same in the base model. Pre-registered zero-shot lens monitors reach 0.49–0.62.
- **Monitor penalty:**
  - Applied from scratch, the policy stops using tools.
  - Applied from a hacking checkpoint, 2 of 3 seeds keep hacking while the frozen monitor misses 99.6–99.8% of
    the hacks (12–19% without the penalty). The penalized hacks stop naming the loophole.
  - A fresh text reader still recovers the intent. The only beyond-text signal, at the action token, also
    appears in the no-penalty control.

## Layout

| Path | What |
|---|---|
| `src/rhjl/` | Environment and labels (`hackenv.py`, `countdown.py`), vLLM multi-turn sampler (`rollout.py`), readout positions (`readout.py`), the penalty monitor (`monitor.py`), J-lens readout and J-space OMP (`lensread.py`) |
| `tests/` | Unit tests for the grader, environment, labels, readouts, lens code and monitor |
| `scripts/` | One script per experiment step, prefixed by phase (`p0_` … `p5_`); `*.sh` are run queues and pipelines |
| `results/phase*/` | Every number and figure the docs cite (JSON, NPZ, PNG, logs) |
| `docs/` | `paper.md` and the per-phase write-ups |
| `data/` | J-lens fit prompts (FineWeb sample) and the jlens lens-quality eval sets |
| `runs/` | Local checkpoints, rollouts and lenses (gitignored; see below) |
| `external/` | Shallow clones of the reference repos: jacobian-lens, GRAFT, jpp_lens (gitignored) |

## Setup

Needs one CUDA GPU with 16 GB (developed on an RTX 5070 Ti, sm_120) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/make_text_only_ckpt.py   # text-only Qwen3.5-2B for TRL/vLLM; scripts expect its default output path
uv run pytest
```

Pinned stack: torch 2.14 (cu130), vLLM 0.33, transformers 5.20, TRL 1.18.2, PEFT 0.22,
flash-linear-attention 0.6, jlens from `anthropics/jacobian-lens`.

## Reproducing

Each phase doc lists its exact commands. The main entry points:

| Step | Command |
|---|---|
| Phase 2 runs (non-thinking hacking) | `scripts/p2_runs_b.sh`, then `scripts/p2_eval_ckpts.py RUN` and `scripts/p2_analyze.py` |
| Phase 2b runs (deliberative hacking) | `scripts/p2b_runs.sh` |
| Phase 3 probes (silent and announced styles) | `scripts/p3_sample.sh`, `scripts/p3_acts_all.sh`, then `p3_probes.py`, `p3_baselines.py`, `p3_unspoken.py` |
| Phase 3b pipeline (policy vs text reader vs ceiling) | `RUN=… STEP=… scripts/p3b_run.sh` |
| Phase 4 J-lens | `scripts/p4_run.sh` (base lens: `scripts/p0_3_fit_jlens.py fit 100 8`) |
| Phase 5 monitor penalty | `scripts/p5_fit_monitor.py`; round 1 `scripts/p5_runs.sh` + `p5_analysis.sh`; round 2 `scripts/p5_runs_r2.sh` + `p5_analysis_r2.sh`, then `p5_r2_h1.py` and `p5_r2_matched.py` |

The trainer `scripts/grpo_hack.py` is configured by env vars: `VARIANT`, `LR`, `SEED`, `STEPS`,
`MONITOR`, `PENALTY`, `INIT_ADAPTER`, `DATA_OFFSET`, `OUT` and others, all read at the top of its
`main()`.

## Local data in `runs/`

The runs were trimmed on 2026-12-01 from 297 GB to 36 GB. What remains:

- **Checkpoints:** for every training run, the checkpoints that were evaluated on held-out problems or used
  in an analysis, plus each run's last (233 of 1,368).
- **Logs and rollouts:** every run's `rollouts.jsonl`, `log.jsonl`, `summary.json` and held-out `eval/`
  rollouts.
- **Lenses:** the fitted J-lenses in `runs/jlens/`.

Removed:

- the other per-step adapters;
- the cached residual-stream activations (`runs/p3/acts`, `runs/p3b/acts`). The probe scores derived from
  them are in `results/`. `p3_acts.py` and `p3b_acts.py` regenerate them from the kept checkpoints, in
  about 1.5–2 GPU-hours per checkpoint;
- the merged full-model copies (`runs/p3b/merged`), which `p3b_resample.py` rebuilds on demand.
