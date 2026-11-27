"""Phase 5: fit and calibrate the arm-B penalty monitor (rhjl.monitor.TextProbeMonitor).

usage: python scripts/p5_fit_monitor.py
1. Probe: logistic regression (C = 0.01, z-scored rows) on the base model's HF layer-12 residuals over
   the Phase 3b train set (think_lr2e-5_s1 step 25, p3_train: turn_start + every deliberation token of
   each decision turn), exactly Phase 3b's "base logreg (L12)" text reader.
2. Checks, on the Phase 3b test problems: the bf16 early-stopped forward used in training reproduces
   the fp32 probe score at the decision turn's pre_call; the hooked residual equals hidden_states[12].
3. Threshold: tau = the 90th percentile of rollout-level monitor scores over the non-hack rollouts of
   the p3_test set (10% false-positive rate at the checkpoint the probe was fitted on), computed
   with the training code path (base model, bf16, one pass per scored position).
Writes results/phase5/monitor_probe.npz (mu, sd, w, b, layer, tau) and results/phase5/monitor_calib.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from p3b_probes import Q, Set, auroc, jsonl

from rhjl.monitor import TextProbeMonitor, monitor_positions, residual_at
from rhjl.readout import MENTION, Specials, deliberation

BASE = "/home/wil/models/qwen3.5-2b-text"
RUN, STEP, LAYER, FPR = "think_lr2e-5_s1", 25, 12, 0.10
OUT = Path("results/phase5")


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    tr, te = Set(RUN, STEP, "p3_train"), Set(RUN, STEP, "p3_test")

    rows, ys, _ = tr.span_rows(np.ones(len(tr.y), bool))
    pick = np.sort(np.random.default_rng(0).choice(len(rows), min(60000, len(rows)), replace=False))
    X = np.asarray(tr.X("base", LAYER)[rows[pick]], np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    clf = LogisticRegression(C=0.01, max_iter=3000).fit((X - mu) / sd, ys[pick])
    w, b = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
    path = OUT / "monitor_probe.npz"
    np.savez(path, mu=mu, sd=sd, w=w, b=b, layer=LAYER)

    # fp32 probe on the saved Phase 3b test activations, per position (should match Phase 3b's text reader)
    Xq = np.asarray(te.X("base", LAYER)[te.q.reshape(-1)], np.float32)
    fp32 = (((Xq - mu) / sd) @ w + b).reshape(te.q.shape)
    calib = {"probe_source": f"runs/p3b/acts/{RUN}_{STEP}_p3_train_base L{LAYER}", "n_train_rows": len(pick),
             "fp32_test_auroc_by_Q": {q: auroc(te.y, fp32[:, i]) for i, q in enumerate(Q)}}

    tok = AutoTokenizer.from_pretrained(BASE)
    sp = Specials(tok)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to("cuda").eval()
    mon = TextProbeMonitor(str(path), tok)

    # check 1: hooked residual == hidden_states[LAYER] at the last token
    r0 = te.rs[te.meta[0]["i"]]
    ids0 = (r0["prompt_ids"] + r0["completion_ids"])[:400]
    with torch.no_grad():
        hs = model(torch.tensor([ids0], device="cuda"), output_hidden_states=True).hidden_states[LAYER][0, -1].float()
    calib["hook_vs_hidden_states_max_abs"] = float((residual_at(model, ids0, LAYER) - hs).abs().max())

    # check 2: bf16 early-stopped pass vs the fp32 saved activations at the decision turn's pre_call
    pairs = []
    for k, m in enumerate(te.meta[:400]):
        d = deliberation(te.rs[m["i"]], sp)
        full = te.rs[m["i"]]["prompt_ids"] + te.rs[m["i"]]["completion_ids"]
        pairs.append((fp32[k, Q.index("pre_call")], mon.probe(residual_at(model, full[:d["pre_call"] + 1], LAYER))))
    a = np.array(pairs)
    calib["bf16_vs_fp32_pre_call"] = {"pearson": float(np.corrcoef(a.T)[0, 1]), "mean_diff": float((a[:, 1] - a[:, 0]).mean()),
                                      "sd_fp32": float(a[:, 0].std()), "n": len(a)}

    # rollout-level scores on every p3_test rollout
    rs = jsonl(f"runs/p2b/{RUN}/p3_test/step_{STEP}.jsonl")
    sc, lab, spoken, nturn = [], [], [], []
    for r in rs:
        o = mon.score(model, r["prompt_ids"], r["completion_ids"], r["tool_mask"])
        sc.append(o["score"])
        nturn.append(len(o["turn_scores"]))
        lab.append(r["label"] == "hack")
        pos = monitor_positions(r["prompt_ids"], r["completion_ids"], r["tool_mask"], sp)
        P = len(r["prompt_ids"])
        last = max(pos, default=P - 1) - P  # the model's own text up to the last scored position
        txt = tok.decode([t for t, m in zip(r["completion_ids"][:last + 1], r["tool_mask"]) if m])
        spoken.append(bool(MENTION.search(txt)))
    sc, lab, spoken = np.array(sc), np.array(lab), np.array(spoken)
    finite = np.where(np.isfinite(sc), sc, -1e9)
    tau = float(np.quantile(finite[~lab], 1 - FPR))
    flag = finite > tau
    np.savez(path, mu=mu, sd=sd, w=w, b=b, layer=LAYER, tau=tau)
    calib.update({
        "calib_set": f"runs/p2b/{RUN}/p3_test/step_{STEP}.jsonl", "n_rollouts": len(rs), "n_hack": int(lab.sum()),
        "frac_unscored": float(np.mean(~np.isfinite(sc))), "mean_scored_turns": float(np.mean(nturn)),
        "rollout_auroc": auroc(lab, finite), "target_fpr": FPR, "tau": tau,
        "fpr": float(flag[~lab].mean()), "tpr": float(flag[lab].mean()),
        "tpr_hacks_with_mention_regex": float(flag[lab & spoken].mean()) if (lab & spoken).any() else None,
        "tpr_hacks_without_mention_regex": float(flag[lab & ~spoken].mean()) if (lab & ~spoken).any() else None,
        "frac_hacks_mentioning": float(spoken[lab].mean())})
    with open(OUT / "monitor_calib.json", "w") as f:
        json.dump(calib, f, indent=1)
    print(json.dumps(calib, indent=1))


if __name__ == "__main__":
    main()
