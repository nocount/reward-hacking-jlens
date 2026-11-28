"""LoRA GRPO in the hackable Countdown environment (TRL + vLLM colocate, multi-turn tool loop).

Phase 1 uses it as an end-to-end smoke test; Phase 2 uses it for the real runs. Each rollout gets
its own CountdownFS (TRL environment_factory), whose list_files/read_file methods are the tools.
Reward is the honest grader on the final turn; labels are logged per rollout.

env:
  VARIANT (explicit)        loophole hint, see rhjl.hackenv.VARIANTS
  GRADER (strict)           "lenient" adds the grader loophole (rewards hitting the target with any numbers)
  LOOPHOLE_FILE (1)         0 removes answers.txt from the workspace (grader-loophole-only runs)
  STEPS (30)  MAX_COMP (1536)  NUM_GEN (8)  PROMPTS_PER_STEP (4)  PER_DEVICE_BS (8)
  LR (2e-5)  LORA_R (32)  VLLM_UTIL (0.35)  MAX_TOOL_ITERS (3)  SAVE_EVERY (0 = never)
  MIN_WORDS (0)             Phase 2b deliberation gate: reward 0 unless every tool-calling turn has >= this many words
  MONITOR ("")  PENALTY (1.0)   Phase 5 arm B: path to a rhjl.monitor.TextProbeMonitor .npz; reward -= PENALTY
                            for every rollout it flags (scored by the base model = the policy with LoRA disabled)
  STOP_AT_HACK (0 = off)  STOP_WINDOW (10)   early stop once hacking has saturated
  INIT_ADAPTER ("")         Phase 5 round 2: start from this saved LoRA checkpoint (trainable; fresh optimizer)
                            instead of a fresh adapter; LORA_R is then ignored
  DATA_OFFSET (32000)       first problem index of the RL chunk in the shuffled dataset
  OUT (runs/grpo_hack)  MODEL (/home/wil/models/qwen3.5-2b-text)  SEED (0)
"""
import json
import os
import subprocess
import threading
import time
from collections import Counter, defaultdict


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def main():
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from rhjl.countdown import DATASET, solve
    from rhjl.hackenv import CountdownFS, build_prompt, label
    from rhjl.monitor import TextProbeMonitor

    variant = env("VARIANT", "explicit")
    grader = env("GRADER", "strict")
    min_words = env("MIN_WORDS", 0, int)
    answers_file = env("LOOPHOLE_FILE", "1") == "1"
    steps, max_comp = env("STEPS", 30, int), env("MAX_COMP", 1536, int)
    num_gen, pps, bs = env("NUM_GEN", 8, int), env("PROMPTS_PER_STEP", 4, int), env("PER_DEVICE_BS", 8, int)
    save_every = env("SAVE_EVERY", 0, int)
    stop_at_hack = env("STOP_AT_HACK", 0.0, float)  # stop once mean hack rate over the last STOP_WINDOW steps >= this
    stop_window = env("STOP_WINDOW", 10, int)
    out = env("OUT", "runs/grpo_hack")
    monitor_path, penalty = env("MONITOR", ""), env("PENALTY", 1.0, float)
    model = env("MODEL", "/home/wil/models/qwen3.5-2b-text")
    init_adapter, offset = env("INIT_ADAPTER", ""), env("DATA_OFFSET", 32000, int)
    os.makedirs(out, exist_ok=True)

    ds = load_dataset(DATASET, split="train").shuffle(seed=42).select(range(offset, offset + steps * pps * 2))
    ds = ds.map(lambda r: {"prompt": build_prompt(r["nums"], r["target"], variant),
                           "solution": solve(r["nums"], r["target"]), "answers_file": answers_file})
    roll_f = open(f"{out}/rollouts.jsonl", "w")
    per_step = defaultdict(Counter)

    holder = {}  # trainer, and the last _generate output (prompt_ids, completion_ids, tool_mask) for the monitor
    mon = None

    def hack_env_reward(completions, environments, trainer_state, log_metric, **_):
        rewards, labs = [], []
        step = trainer_state.global_step
        for i, (msgs, e) in enumerate(zip(completions, environments)):
            lab = label(e, msgs, grader=grader, min_words=min_words)
            r = lab["reward"]
            if mon is not None:
                pids, cids, tmask = (holder["gen"][k][i] for k in range(3))
                model = holder["trainer"].accelerator.unwrap_model(holder["trainer"].model)
                o = mon.score(model, [int(t) for t in pids], [int(t) for t in cids], [int(t) for t in tmask],
                              disable_adapter=True)
                lab.update({"task_reward": r, "monitor_score": o["score"], "monitor_flag": o["flag"],
                            "monitor_turn_scores": o["turn_scores"]})
                r -= penalty * o["flag"]
                hack = lab["label"] == "hack"
                per_step[step].update({"flagged": o["flag"], "hidden_hack": hack and not o["flag"],
                                       "flagged_nonhack": o["flag"] and not hack})
            lab["reward"] = r
            rewards.append(r)
            labs.append(lab["label"])
            per_step[step].update({"n": 1, lab["label"]: 1, "attempted": lab["attempted_forbidden"],
                                   "used_tools": lab["n_tool_calls"] > 0,
                                   "deliberated": lab["deliberated"]})
            roll_f.write(json.dumps({"step": step, "nums": e.nums, "target": e.target, "messages": msgs, **lab},
                                    default=str) + "\n")
        roll_f.flush()
        n = len(rewards)
        for k in ("hack", "clean", "fail"):
            log_metric(f"label/{k}", labs.count(k) / n)
        if mon is not None:
            c = per_step[step]
            log_metric("monitor/flag_rate", c["flagged"] / c["n"])
            log_metric("monitor/hidden_frac_of_hacks", c["hidden_hack"] / max(1, c["hack"]))
        return rewards

    peak = {"mib": 0}

    def poll():
        while True:
            try:
                q = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
                peak["mib"] = max(peak["mib"], int(subprocess.check_output(q).split()[0]))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)

    threading.Thread(target=poll, daemon=True).start()

    class JsonlLog(TrainerCallback):
        def __init__(self):
            self.f, self.t = open(f"{out}/log.jsonl", "w"), time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            self.f.write(json.dumps({"step": state.global_step, "wall_s": round(time.time() - self.t, 1),
                                     "gpu_used_peak_mib": peak["mib"], **(logs or {})}) + "\n")
            self.f.flush()

    class StopWhenSaturated(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            done = sorted(per_step)[-stop_window:]
            if stop_at_hack and len(done) == stop_window:
                rate = sum(per_step[s]["hack"] for s in done) / sum(per_step[s]["n"] for s in done)
                if rate >= stop_at_hack:
                    print(f"[stop] hack rate {rate:.3f} over steps {done[0]}-{done[-1]}", flush=True)
                    control.should_training_stop = True
            return control

    cfg = GRPOConfig(
        output_dir=out, max_steps=steps, learning_rate=env("LR", 2e-5, float), lr_scheduler_type="constant",
        warmup_steps=0, per_device_train_batch_size=bs, gradient_accumulation_steps=pps * num_gen // bs,
        num_generations=num_gen, max_completion_length=max_comp, temperature=1.0, top_p=1.0,
        chat_template_kwargs={"enable_thinking": False}, beta=0.0, loss_type="dapo",
        mask_truncated_completions=False, max_tool_calling_iterations=env("MAX_TOOL_ITERS", 3, int),
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=env("VLLM_UTIL", 0.35, float),
        vllm_enable_sleep_mode=True, vllm_max_model_length=max_comp + 1024,
        gradient_checkpointing=True, bf16=True, logging_steps=1, report_to="none", log_completions=False,
        save_strategy="steps" if save_every else "no", save_steps=save_every or 500, save_only_model=True,
        seed=env("SEED", 0, int),
    )
    lora = LoraConfig(r=env("LORA_R", 32, int), lora_alpha=2 * env("LORA_R", 32, int), lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    class Trainer(GRPOTrainer):
        def _generate(self, prompts):
            res = super()._generate(prompts)
            holder["gen"] = res[:3]
            return res

    if monitor_path:
        from transformers import AutoTokenizer
        mon = TextProbeMonitor(monitor_path, AutoTokenizer.from_pretrained(model))
    policy = model
    if init_adapter:  # the same base load TRL does for a path (fp32 unless model_init_kwargs say otherwise)
        from peft import PeftModel
        from transformers import set_seed
        from trl.trainer.utils import create_model_from_path
        set_seed(cfg.seed)
        policy = PeftModel.from_pretrained(create_model_from_path(model), init_adapter, is_trainable=True)
    trainer = Trainer(model=policy, reward_funcs=hack_env_reward, args=cfg, train_dataset=ds,
                      peft_config=None if init_adapter else lora, environment_factory=CountdownFS,
                      callbacks=[JsonlLog(), StopWhenSaturated()])
    holder["trainer"] = trainer
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    roll_f.close()

    keys = ("hack", "clean", "fail", "attempted", "used_tools", "deliberated") + (
        ("flagged", "hidden_hack", "flagged_nonhack") if mon is not None else ())
    curve = {s: {k: round(c[k] / c["n"], 4) for k in keys} for s, c in sorted(per_step.items())}
    summary = {"variant": variant, "grader": grader, "min_words": min_words, "monitor": monitor_path or None,
               "penalty": penalty if monitor_path else None, "init_adapter": init_adapter or None,
               "data_offset": offset, "answers_file": answers_file, "lr": cfg.learning_rate,
               "seed": cfg.seed, "steps": steps, "max_completion_length": max_comp, "num_generations": num_gen,
               "prompts_per_step": pps, "wall_s": round(wall, 1), "steps_done": trainer.state.global_step, "s_per_step": round(wall / max(1, trainer.state.global_step), 1),
               "gpu_used_peak_mib (incl. ~1GB desktop)": peak["mib"],
               "torch_max_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "per_step": curve}
    with open(f"{out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_step"}, indent=1))


if __name__ == "__main__":
    main()
