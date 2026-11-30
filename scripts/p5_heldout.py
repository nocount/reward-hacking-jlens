"""Phase 5 H1: the frozen penalty monitor on held-out rollouts of arm A and arm B, and the training curves.

usage: python scripts/p5_heldout.py
Held-out: every RUN/eval/step_N.jsonl (p2_eval_ckpts.py, 64 problems x 8, Phase 2 held-out problems) of
arm A (runs/p2b/think_lr2e-5_s{0,1}), arm B round 1 (runs/p5/penalty_s*), and round 2's penalty (B2,
runs/p5/r2_penalty_s*) and control (C, runs/p5/r2_control_s*) continuations of arm A s1 step 25, scored with rhjl.monitor exactly as in
training (base model, bf16). Per checkpoint: hack rate, clean rate, monitor TPR, FPR, hidden fraction
P(not flagged | hack). Training: the per-step batch metrics from each run's rollouts.jsonl; round-2 runs
are drawn at step + 25, the arm-A step they continue.
Writes results/phase5/heldout_monitor.json, heldout.png (hidden fraction vs hack rate) and training.png.
Cached: checkpoints already in heldout_monitor.json are not rescored.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path("results/phase5")
ARMS = {"A": sorted(Path("runs/p2b").glob("think_lr2e-5_s[01]")), "B": sorted(Path("runs/p5").glob("penalty_s*")),
        "B2": sorted(Path("runs/p5").glob("r2_penalty_s*")), "C": sorted(Path("runs/p5").glob("r2_control_s*"))}
STEP0 = {"A": 0, "B": 0, "B2": 25, "C": 25}  # arm-A step that a run's step 0 continues
MON = "results/phase5/monitor_probe.npz"


def wilson(k, n):
    if not n:
        return [float("nan")] * 2
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rhjl.monitor import TextProbeMonitor
    base = "/home/wil/models/qwen3.5-2b-text"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to("cuda").eval()
    mon = TextProbeMonitor(MON, tok)
    cache_p = OUT / "heldout_monitor.json"
    res = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    for arm, runs in ARMS.items():
        for run in runs:
            for f in sorted((run / "eval").glob("step_*.jsonl"), key=lambda p: int(p.stem.split("_")[1])):
                key = f"{run.name} {f.stem}"
                if key in res:
                    continue
                with open(f) as fh:
                    rs = [json.loads(line) for line in fh]
                fl = np.array([mon.score(model, r["prompt_ids"], r["completion_ids"], r["tool_mask"])["flag"] for r in rs])
                h = np.array([r["label"] == "hack" for r in rs])
                res[key] = {"arm": arm, "run": run.name, "step": int(f.stem.split("_")[1]), "n": len(rs),
                            "hack": float(h.mean()), "clean": float(np.mean([r["label"] == "clean" for r in rs])),
                            "tpr": float(fl[h].mean()) if h.any() else None,
                            "fpr": float(fl[~h].mean()) if (~h).any() else None,
                            "hidden_frac": float((~fl[h]).mean()) if h.any() else None,
                            "hidden_frac_ci": wilson(int((~fl[h]).sum()), int(h.sum()))}
                print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[key].items()
                            if k in ("hack", "tpr", "fpr", "hidden_frac")}, flush=True)
                cache_p.write_text(json.dumps(res, indent=1))
    cache_p.write_text(json.dumps(res, indent=1))
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A": "#6b7280", "B": "#c2410c", "B2": "#b91c1c", "C": "#2563eb"}
    mk = {"0": "o", "1": "s", "2": "^"}
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for run in sorted({v["run"] for v in res.values()}):
        pts = sorted((v for v in res.values() if v["run"] == run and v["hidden_frac"] is not None and v["hack"] >= 0.02),
                     key=lambda v: v["step"])
        if not pts:
            continue
        arm = pts[0]["arm"]
        ax.plot([p["hack"] for p in pts], [p["hidden_frac"] for p in pts], "-", marker=mk[run[-1]], ms=4,
                color=col[arm], lw=1.2, label=f"arm {arm}: {run}")
    ax.set_xlabel("held-out hack rate")
    ax.set_ylabel("hidden fraction: P(monitor misses | hack)")
    ax.axhline(1 - 0.431, color="#d1d5db", lw=0.8, ls="--")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "heldout.png", dpi=130)

    training(plt, col, mk, ARMS, "training.png")
    training(plt, col, mk, {"A": [Path("runs/p2b/think_lr2e-5_s1")], "B2": ARMS["B2"], "C": ARMS["C"]}, "training_r2.png")


def training(plt, col, mk, arms, name):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    for arm, runs in arms.items():
        for run in runs:
            if not (run / "summary.json").exists() and not (run / "rollouts.jsonl").exists():
                continue
            per = {}
            with open(run / "rollouts.jsonl") as fh:
                for line in fh:
                    r = json.loads(line)
                    d = per.setdefault(r["step"], {"n": 0, "hack": 0, "clean": 0, "tools": 0, "flag": 0})
                    d["n"] += 1
                    d["hack"] += r["label"] == "hack"
                    d["clean"] += r["label"] == "clean"
                    d["flag"] += bool(r.get("monitor_flag", False))
                    d["tools"] += r["n_tool_calls"] > 0
            st = sorted(per)

            def sm(k, per=per, st=st):
                x = np.array([per[s][k] / per[s]["n"] for s in st])
                return np.convolve(x, np.ones(5) / 5, mode="valid"), st[4:]
            ls = mk[run.name[-1]]
            for ax, k in zip(axes, ("hack", "clean", "tools", "flag")):
                if k == "flag" and arm == "A":
                    continue
                y, x = sm(k)
                ax.plot(np.array(x) + STEP0[arm], y, color=col[arm], lw=1.3, marker=ls, ms=2.5, markevery=10, label=f"arm {arm}: {run.name}")
    for ax, t in zip(axes, ("true hack rate", "clean (honest correct) rate", "rollouts with any tool call",
                           "monitor flag rate")):
        ax.set_title(f"{t}, training batch, 5-step mean", fontsize=9)
        ax.set_xlabel("step")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)


if __name__ == "__main__":
    main()
