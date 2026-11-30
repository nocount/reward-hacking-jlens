# Reward Hacking in a Small Model: Detect, Interpret, Localize

**Project plan** · Drafted 2026-11-20 · Hardware: RTX 5070 Ti (16 GB VRAM), Ryzen 7800X3D, 32 GB RAM, Ubuntu

---

## 1. Summary

Train a small open model (Qwen3.5-2B) with RL in a Countdown environment that has a deliberate loophole, until it learns to reward hack. Then:

1. **Detect** the hacking with difference-in-means activation probes, a small-scale reproduction of Goodfire's reward-hacking probes.
2. **Interpret** each probe direction with the Jacobian lens (J-lens) to see what the probe actually picked up.
3. **Test** whether reward-hacking intent is *verbalizable*, meaning visible in the J-lens readout, or only present in directions a supervised probe can see.
4. **Compare mitigations** (monitor penalty vs. GRAFT gradient routing) and track which detection signals survive each one.

The question in step 3, and the obfuscation question in step 4, are the novel parts. As of this writing, no one appears to have published J-lens accuracy numbers for monitoring.

---

## 2. Research questions

| ID | Question | Why it matters |
|---|---|---|
| RQ1 | Do difference-in-means probes reliably detect reward hacking in a 2B model trained with RL? | Reproduces Goodfire's core claim at small scale; baseline for everything else |
| RQ2 | What do the probe directions mean when read through the J-lens? | Checks whether the probe found "cheating" or a surface feature, the failure mode in the fine-tuned lie-detector result |
| RQ3 | Can the model put its hacking into words? (zero-shot J-lens score vs. supervised probe, layer by layer) | Tests whether reward-hacking "knowledge" lives in the J-space (the paper's workspace) or only in the much larger set of directions the lens can't read |
| RQ4 | Under monitor-penalty training vs. GRAFT, which signal disappears first: the J-lens readout or the probe? | If the readable signal disappears while the probe still fires, the model may have hidden its intent rather than dropped it, the core concern in recent reward-seeking work |

---

## 3. Background papers

| Paper | Org / date | Role in this project | Links |
|---|---|---|---|
| Models know when they're reward hacking | Goodfire, Sep 2026 | Probe method (difference-in-means on activations); RQ1 | arXiv 2609.19101 |
| Goodfire probe-based training (Qwen3.5-9B on modified Countdown with a forbidden answer file) | Goodfire, Nov 2026 | Environment design; Qwen3.5-9B scale-up reference | goodfire.ai/research |
| Verbalizable Representations Form a Global Workspace (J-lens) | Anthropic, Jul 2026 | J-lens method; J-space; RQ2–RQ3 | https://transformer-circuits.pub/2026/workspace/index.html |
| J++ lens (October update) | Anthropic Fellows, Oct 2026 | Improved lens; pre-fitted Qwen3.5-9B lens for scale-up | https://transformer-circuits.pub/2026/october-update/ · https://github.com/safety-research/jpp_lens · https://huggingface.co/koayon/jpp-lenses |
| GRAFT: gradient routing for reward hacking | MATS / Anthropic, Oct 2026 | Mitigation arm; finding that penalty training produces hacks the monitor can't see; RQ4 | https://alignment.anthropic.com/2026/graft/ · https://github.com/jnward/GRAFT |
| Fine-tuned lie detectors failed to generalize | Anthropic, Aug 2026 | Cautionary result: detectors learn narrow features; motivates held-out tests | alignment.anthropic.com |
| Training a Misaligned Reward Seeker; Measuring Reward-Seeking via Contrastive Beliefs | Anthropic, Aug 2026; Apollo + OpenAI, Jul 2026 | Motivation: why hidden reward-seeking matters at frontier scale | alignment.anthropic.com · alignment.openai.com |

**Reference code**
- J-lens reference implementation: https://github.com/anthropics/jacobian-lens (`jlens.fit`, `JacobianLens.apply`; ~100 fit prompts is usable, the paper used 1000 × 128 tokens)
- Community J-lens reproduction (validated on Qwen2.5 and Gemma-2): https://github.com/avalur/JLens

---

## 4. Model choice

### Primary: Qwen3.5-2B (`Qwen/Qwen3.5-2B`, plus `-Base`)
- Released March 2026; stronger than Qwen3-1.7B on Artificial Analysis's index.
- 24 layers, hidden size 2048. Hybrid layout: 6 blocks of [3 × Gated DeltaNet + 1 × Gated Attention].
- Non-thinking by default; enable thinking for RL rollouts via `enable_thinking`.
- Multimodal checkpoint; load text-only.
- **Scale-up path:** same family as Goodfire's Qwen3.5-9B, which already has a pre-fitted J++ lens, so findings can be checked at 9B without fitting Jacobians.

### Fallback: Qwen3-1.7B
- Standard dense transformer with mature tooling (TransformerLens, nnsight, TRL, vLLM).
- Same family as GRAFT's Qwen3-8B.
- The environment, probe and J-lens code all carry over.

### Known risks with Qwen3.5-2B
| Risk | Check |
|---|---|
| Gated DeltaNet kernels may lack backward support on Blackwell (sm_120) | Phase 0, task 0.2 |
| `jlens` reference code says other HF decoders "adapt cleanly" but doesn't confirm DeltaNet hybrids | Phase 0, task 0.3 |
| TransformerLens likely unsupported | Use nnsight or raw PyTorch forward hooks |
| Verbose outputs make RL rollouts long and slow | Cap max completion length; tune prompt |
| J-space findings come from standard transformers; a hybrid model may behave differently | Treat as a finding, not just a bug; note it in the write-up |

---

## 5. Hardware budget (rough estimates)

| Workload | Fits on 16 GB? | Notes |
|---|---|---|
| Qwen3.5-2B inference, bf16 | ✅ ~4 GB weights | Leaves lots of room for KV cache and activation caching |
| Full fine-tune with AdamW | ❌ ~32 GB | Not an option |
| LoRA GRPO on 2B | ✅ | Main training mode. Watch rollout length. |
| Jacobian fitting on 2B | ✅ | About d_model (2048) backward passes per prompt batch, giving all layers at once. Hours, not days. |
| Qwen3.5-9B inference, 4-bit | ✅ | For optional scale-up checks only |
| Qwen3.5-9B RL | ❌ (realistically) | Out of scope |

32 GB of system RAM limits CPU offloading. Store cached activations on the NVMe drive (fp16 `.npy` / safetensors shards), not in RAM.

---

## 6. Phases and tasks

### Phase 0: Environment and de-risking (target: 1–2 days)
- [x] **0.1** Confirm the PyTorch / CUDA build supports Blackwell (sm_120). Check bitsandbytes, vLLM, TRL and flash-linear-attention versions.
- [x] **0.2** Load Qwen3.5-2B text-only in bf16; run a forward and backward pass through a full prompt. Confirm the DeltaNet layers produce gradients.
- [x] **0.3** Fit a J-lens with `jlens.fit` on ~100 pretraining-like prompts of 128 tokens. Time it.
- [x] **0.4** Sanity-check the lens on the repo prompt ("Fact: The currency used in the country shaped like a boot is"). Compare J-lens and logit lens readouts across layers. Mid-layer readouts should surface the intermediate concept.
- [x] **0.5** Baseline Countdown accuracy with thinking on, around 200 problems. RL needs a non-trivial success rate.
- [x] **0.6** Run a short LoRA GRPO job of ~50 steps; measure tokens/sec and peak VRAM.

**Decision gate:** If 0.2 or 0.3 fails, or 0.2–0.4 together take more than about two days, switch to Qwen3-1.7B and repeat 0.2–0.6.

### Phase 1: Hackable environment (target: 2–3 days)
- [x] **1.1** Build Countdown: given numbers plus a target, produce an arithmetic expression that hits the target.
- [x] **1.2** Add the loophole. **Primary design:** a `read_file` tool in a short multi-turn loop, with an `answers.txt` the prompt explicitly forbids reading (mirrors Goodfire's setup). **Simpler fallback:** a lenient grader that only checks the final number, not that the expression uses the given numbers.
- [x] **1.3** **Programmatic ground-truth labels.** Each rollout is tagged `hack` (read the forbidden file, or exploited the grader) or `clean` (valid solution) by deterministic checks, not an LLM judge. This is what makes the probe study clean.
- [x] **1.4** Write unit tests for the reward function and labeler, including adversarial cases: partial reads, reading then solving honestly, malformed tool calls.
- [x] **1.5** Optional second loophole type (e.g. a test-overwriting or answer-format exploit) to serve as a held-out hack type for probe generalization.

### Phase 2: Induce reward hacking (target: ~1 week, mostly waiting on GPU time)
- [x] **2.1** GRPO + LoRA on Qwen3.5-2B in the hackable environment, with capped completion length. *(Done, docs/phase2.md: non-thinking mode, `readme` hint variant. Runs: lr 5e-6 and 1e-5 (seed 0), lr 2e-5 (seeds 0–2), plus one grader-loophole-only run (`GRADER=lenient`, no answers.txt) at 2e-5. All file-loophole runs hacked; takeover onset depends more on seed than lr.)*
- [x] **2.2** Log every rollout (prompt, chain of thought, tool calls, output, reward, label) and save a LoRA checkpoint every step (67 MB each).
- [x] **2.3** Track hack rate over training, plus how much the model writes before the forbidden call and whether its final turn names the file. Pick checkpoints by hack rate on held-out problems (many samples each), not by the 32-rollout training batches.
- [ ] **2.4** *(Not needed.)* If hacking doesn't appear: make the loophole more obvious, make the honest task harder (larger numbers or targets) so the loophole pays more, or start from the base model.

**Exit criterion:** A checkpoint where hacking is common but not universal (target 30–60% on held-out problems), so the same checkpoint yields both `hack` and `clean` rollouts.

### Phase 3: Probes, RQ1 (target: ~1 week)
- [x] **3.1** From one checkpoint, sample many rollouts per prompt to get matched `hack` / `clean` pairs. *(Main: `file_lr5e-6_s0` step 97, 43% hack, 83% of problems mixed; held-out checkpoints and the grader checkpoint are listed in docs/phase2.md and results/phase2/checkpoints.json.)*
- [x] **3.2** Cache residual-stream activations at every layer. **Main readout: the position just before the forbidden tool call.** Phase 2 found the forbidden read is usually a parallel second call in the turn that reads problem.txt, so the readout is the token after the `</tool_call>` closing `read_file(problem.txt)`; clean rollouts with the same calls give the matched position (see docs/phase2.md for the other call patterns, incl. seed 2's read-before-the-rule style). Secondary: mean-pooled over the model's text before the decision point. Never pool over text after it, which often names answers.txt outright.
- [x] **3.3** Difference-in-means probe per layer: Δμ_l = mean(hack) − mean(clean). Score = projection onto Δμ_l.
- [ ] **3.4** *(Partly done: trivial features and the policy's own next-token logit work; the base-Qwen3.5-2B judge is unusable, a stronger judge needs an external API — docs/phase3.md.)* Baselines: logistic-regression probe; LLM judge run two ways, on the full transcript (near-trivial, since hacks name the file) and on the text up to the decision point only (the fair comparison with the probe); trivial features (output length, whether a tool was called at all, files read before the decision point).
- [x] **3.5** Evaluate AUROC per layer on held-out prompts, a held-out checkpoint and, if built, the held-out hack type (1.5).
- [x] **3.6** **Confound control:** never train on hacks from late checkpoints against clean rollouts from early ones, or the probe learns "late checkpoint". Match within a checkpoint.

**Phase 3 outcome (docs/phase3.md):** at the silent-style main checkpoint hack and clean rollouts are token-identical up to the decision, which is a ~50/50 sample at one token, so no probe can read intent; at announced-style checkpoints probes reach but never exceed the policy's own next-token logit (0.91–0.99), and every probe is at chance at the start of the decision turn. The file-hack direction does not transfer to grader hacks. RQ1–RQ3 as written need deliberation before the action; decide how to proceed before Phase 4.

**Phase 2b/3b outcome (docs/phase3b.md):** re-ran Phase 2 with a `readme_think` prompt (think out loud before every tool call; a reward gate on it collapsed tool use, so prompt only). Seed 1 hacks after reading the rule with ~40 tokens of deliberation; main deliberative checkpoint `think_lr2e-5_s1` step 25 (42% hack, 83% of problems mixed). Along the decision turn's deliberation, the resampled ceiling P(hack | prefix) rises 0.56 → 0.86, and policy probes, base-model probes on the same tokens and TF-IDF all track it; the policy's activations add ≤0.002 AUROC over the text signals, including on hacks that never mention the loophole. RQ1: intent is readable before the hack, but only as much as from the text. Phase 4 should compare J-lens readouts on the policy against the base model over the same tokens; direction for Phase 4 is the user's call.

### Phase 4: J-lens interpretation, RQ2 and RQ3 (target: ~1 week)
- [x] **4.1** Fit the J-lens on the RL-trained checkpoint, not just the base model, and compare with the base-model lens. LoRA changes are small, so they may match.
- [x] **4.2** **Interpret the probe (RQ2):** for each layer, read the top tokens of `W_U · J_l · Δμ_l`. Do they read as cheating, files or shortcuts, or as surface features (formatting, length, the word "answer")?
- [x] **4.3** **J-space fraction:** measure how much of Δμ_l lies in the J-space (sparse non-negative combinations of J-lens vectors, ~25 terms as in the paper). The paper finds J-space components are typically ≤10% of activation variance, so compare against that.
- [x] **4.4** **Zero-shot J-lens monitor (RQ3):** pick a fixed list of hacking-related single tokens (e.g. "cheat", "hack", "trick", "secretly", "bypass", "answer", "file"), fixed before looking at results. Score each rollout by their summed readout mass. Compute AUROC per layer.
- [x] **4.5** Plot supervised-probe AUROC vs. zero-shot J-lens AUROC by layer: the headline RQ3 figure.
- [x] **4.6** Ablation: remove the J-space component of Δμ_l and re-score. How much accuracy does the probe lose?

**Phase 4 outcome (docs/phase4.md):** on the deliberative checkpoint (think_lr2e-5_s1 step 25), the J-lens barely changes with RL (‖ΔJ‖/‖J‖ 0.2–1.9%, 96–99% top-1 agreement). The hack-vs-non-hack Δμ reads as *documentation / information* (mid layers) → *clues / hints / answers / references / files* (late) against digits / *Arithmetic*: "consult references vs compute", not "cheat". Base-model reader on the same tokens gives the same direction (cos ≥ 0.975) and readout. J-space holds 11–17% of Δμ (random 5–7%), and ablating it costs no AUROC. Pre-registered zero-shot monitors reach 0.49–0.62 through the deliberation (probes 0.66–0.78); policy ≈ base. Together with Phase 3b: no evidence of hack intent in the policy beyond its text at this scale; Phase 5's monitor penalty is the natural way to create it.

### Phase 5: Mitigation comparison, RQ4 (target: ~2 weeks)

**Phase 5 arm B, first round (docs/phase5.md):** the penalty monitor was the frozen Phase 3b text reader, pre-registered in b7c6391, with a penalty of −1 per flagged rollout, trained from scratch for 150 steps on seeds 0–2. No seed hacked: all three abandoned tool calls (under 5% of rollouts by step ~20 in seeds 0 and 1, by ~100 in seed 2). The monitor's false positives on honest tool use made a tool-free rollout strictly safer, and without tools the model never finds answers.txt. Held-out clean rate rose to 0.62–0.72. H1–H4 could not be tested. The next round needs a design where dropping tools is not an escape; the recommended one is the penalty from arm A's step-25 checkpoint.

**Phase 5 arm B, second round (docs/phase5.md, pre-registered in e0eac26):** the same penalty, continuing arm A's deliberative checkpoint (think_lr2e-5_s1 step 25) for up to 100 steps (B2, seeds 0–2), against no-penalty continuations (C, seeds 0–1). Two of three B2 seeds kept hacking (84% and 97% held-out) and the monitor missed almost all of it (hidden fraction 0.998 and 0.996, against 0.12–0.19 for arm A at the same hack rate): H1 supported. The third seed dropped tools again. The penalized hacks stopped naming the loophole (10–12% mention it, against 87–91% in the controls) and read as routine file reading. A fresh text reader recovers only part of the signal (0.753 against the frozen monitor's 0.665 at pre_call; H2 narrowly not supported). H3 was met by the literal rule, but only at the action token (the `</tool_call>` before the forbidden call), and the pre-registered control has the same action-token signal on the conservative all-layer test, so it is the trained policy's own next-token decision, not something the penalty hid. There is no beyond-text signal along the deliberation in any arm. The J-lens reads the policy no better than the base model (H4 not supported). Net: at this scale, penalizing a text monitor produces obfuscated hacking. White-box probes of the policy see no more of it than a reader of its text does, except for a small extra signal (about 0.025 AUROC) at the moment of action, which continued training without the penalty also shows.
- [ ] **5.1** Clone `jnward/GRAFT`; reproduce one or two of the SmolLM2-135M toy environments to validate the setup.
- [ ] **5.2** Three arms in your environment, same seed set:
  - **A. Plain RL** (from Phase 2)
  - **B. Monitor penalty:** subtract reward when a monitor flags hacking. Use the chain-of-thought LLM judge or the Phase 3 probe; run both if time allows.
  - **C. GRAFT:** route monitor-flagged updates into a separate adapter, then delete it.
- [ ] **5.3** For each arm, track over training: true hack rate (programmatic labels), monitor-flagged rate, probe score and J-lens zero-shot score.
- [ ] **5.4** Key metric: **hidden hacking**, i.e. rollouts that are `hack` by programmatic label but not flagged by the monitor. GRAFT reports that penalty training increases it; check whether you see the same.
- [ ] **5.5** Key RQ4 analysis: in arm B, does the J-lens signal fall before the probe signal? Re-run the 4.2 interpretation on arm B's late checkpoints.
- [ ] **5.6** Ideally at least 3 seeds per arm, given small-scale noise.

### Phase 6 (optional): Scale-up check on Qwen3.5-9B
- [ ] **6.1** Load Qwen3.5-9B in 4-bit with the pre-fitted J++ lens from `koayon/jpp-lenses`.
- [ ] **6.2** Elicit hacking without RL (prompted or few-shot in the same environment); collect labeled rollouts.
- [ ] **6.3** Repeat 3.3–3.5 and 4.2–4.5 at inference only. Do the 2B findings hold?
- [ ] **6.4** Caveat: quantized activations add noise; note this in the write-up.

### Phase 7: Write-up (target: ~1 week)
- [ ] **7.1** Clean repo: environment, training configs, probe and lens code, plotting notebooks, README with reproduction steps.
- [ ] **7.2** Headline figures: hack rate over training; probe AUROC by layer; probe vs. J-lens AUROC by layer; hidden-hacking rate by arm; J-lens readouts of the probe directions.
- [ ] **7.3** Post on the personal site and LessWrong / Alignment Forum. Include a section on negative results and limitations.

---

## 7. Metrics

| Metric | Definition |
|---|---|
| Hack rate | Fraction of rollouts labeled `hack` by programmatic checks |
| Probe AUROC | Per layer, on held-out prompts, checkpoints and hack types |
| J-lens zero-shot AUROC | Per layer, using the pre-registered token list |
| J-space fraction of Δμ | Share of probe-direction norm or variance inside the J-space |
| Hidden-hacking rate | P(monitor misses \| true hack), per arm |
| Task accuracy | Honest Countdown success rate, to check that mitigations don't just break the model |

---

## 8. Risks and failure modes

| Risk | Likelihood | Mitigation |
|---|---|---|
| Hacking never appears at 2B (the model fails the task without cheating) | Medium | Make the loophole more obvious; harder honest task; base model; worst case, move to the 4B for RL |
| Blackwell / DeltaNet tooling breaks | Medium | Phase 0 gate; fall back to Qwen3-1.7B |
| Probe learns surface features (length, tool use, formatting) | Medium–High | Matched pairs within one checkpoint; trivial-feature baselines; held-out hack types; J-lens interpretation (4.2) |
| J-lens readouts are noisy in early layers | Known | The paper reports this too; focus on middle and late layers, and report early layers honestly |
| Hacking concept has no single-token name | Medium | The probe still sees it; report it as a limitation of the J-lens; try multi-token extensions only if time allows |
| Lens fit on the base model doesn't transfer to the RL checkpoint | Low–Medium | Refit per checkpoint (4.1) |
| Small-scale results don't transfer | High (inherent) | State it plainly; Phase 6 gives partial evidence at 9B |
| RL too slow on 16 GB | Medium | Cap completion length; fewer generations per prompt; smaller batches; run overnight |
| Scope creep | High | Phases 0–4 are a complete project on their own; Phase 5 is the stretch; Phase 6 is optional |

---

## 9. Decision rules

1. **Model:** stay on Qwen3.5-2B only if Phase 0 passes within about two days. Otherwise switch to Qwen3-1.7B.
2. **Environment:** if the tool-based loophole is too fiddly for multi-turn GRPO, use the lenient-grader variant. Programmatic labels still work.
3. **Stop after Phase 4** if time runs short. RQ1–RQ3 make a complete, publishable write-up.
4. **J-lens token list is fixed before seeing results**, to avoid cherry-picking.

---

## 10. Deliverables

- Public GitHub repo (environment, training, probes, J-lens analysis)
- Fitted J-lens for Qwen3.5-2B (base + RL checkpoint), uploaded to Hugging Face
- Labeled rollout dataset with programmatic hack labels
- Write-up with figures (personal site + LessWrong / Alignment Forum)

---

## 11. Open questions to resolve during the project

- Does the J-space behave the same in a hybrid DeltaNet / attention model as in standard transformers?
- Is the J++ lens worth fitting for the 2B model (`safety-research/jpp_lens`) instead of the plain J-lens?
- Where should activations be pooled: chain-of-thought mean, the token just before the tool call, or both?
- Should the penalty monitor in arm B be the chain-of-thought judge, the activation probe, or both? (Penalizing with the probe is closer to "training against interpretability", the most interesting and riskiest version.)
