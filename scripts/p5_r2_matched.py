"""Phase 5 round 2: H3 at matched layers, and against every layer's text reader at once.

usage: python scripts/p5_r2_matched.py RUN STEP   (after p3b_probes.py; RUNS_ROOT and P3B_OUT as for it)
p3b_probes.py picks each reader's layer on a validation split; at r2_penalty_s0 step 100 it picked L14 for the
policy logreg and L20 for the base (text reader) logreg, so its stacking test compares different layers (the
pre-registration asks for matched layers). For each layer L in LAYERS, both readers' logreg and diff-in-means
probes are fitted at L on the full train set (exactly p3b_probes.fit_probe) and scored on the test set:
  matched    paired AUROC(policy logreg L) - AUROC(base logreg L), problem bootstrap; and the stack
             [base logreg L, base dim L, tfidf] vs + [policy logreg L, policy dim L] (p3b_beyond_text.stacked)
  all-text   the stack of every layer's text reader [base logreg/dim at all LAYERS, tfidf] vs + the policy's
             probes at L, and vs + the policy's probes at all LAYERS: what the policy adds once the text has
             been read at whichever layer reads it best (the conservative beyond-text test)
per subset (all, matched prior calls, unspoken hacks vs all non-hacks), at pre_call and action.
Writes MATCHED_OUT (default P3B_OUT)/matched_layers.json and caches the probe scores there in matched_scores.npz.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p3b_beyond_text import RES, auc, paired, stacked
from p3b_probes import Q, Set, fit_probe, score_q

LAYERS = (8, 12, 14, 16, 20)
OUT = Path(os.environ.get("MATCHED_OUT", RES))


def gain(yy, Fa, Fb, gg):
    a, b = stacked(yy, Fa, gg), stacked(yy, np.hstack([Fa, Fb]), gg)
    return {"text": auc(yy, a), "text_plus_policy": auc(yy, b), "gain": paired(yy, b, a, gg)}


def fmt(g):
    return f"{g['text']:.3f} -> {g['text_plus_policy']:.3f} gain {g['gain']['diff']:+.4f} {np.round(g['gain']['ci'], 4)}"


def main():
    run, step = sys.argv[1], int(sys.argv[2])
    z = np.load(RES / "scores.npz", allow_pickle=False)
    y, pid, names, S = z["y"], z["pid"], list(z["names"]), z["S"]
    tfidf = S[names.index("tfidf text")]
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "matched_scores.npz"
    if cache.exists():
        sc = dict(np.load(cache))
    else:
        tr, te = Set(run, step, "p3_train"), Set(run, step, "p3_test")
        assert (y == te.y).all() and (pid == te.pid).all()
        sc = {f"{r} {k} {L}": score_q(te, fit_probe(tr, np.ones(len(tr.y), bool), r, L, k), r, L)
              for L in LAYERS for r in ("policy", "base") for k in ("logreg", "dim")}
        np.savez(cache, **sc)
    subsets = {"all": np.ones(len(y), bool), "matched prior calls": z["prior"] == z["sig"],
               "unspoken hacks vs all non-hacks": z["unspoken_hack"] | ~y}
    out = {"run": run, "step": step, "layers": LAYERS, "matched": {}, "all_text": {}}
    for sname, m in subsets.items():
        yy, gg = y[m], pid[m]
        for q in ("pre_call", "action"):
            j = Q.index(q)

            def F(reader, layers, j=j, m=m):
                return np.stack([sc[f"{reader} {k} {L}"][m, j] for L in layers for k in ("logreg", "dim")], 1)
            Tall = np.hstack([F("base", LAYERS), tfidf[m, j][:, None]])
            for L in LAYERS:
                pl, bl = sc[f"policy logreg {L}"][m, j], sc[f"base logreg {L}"][m, j]
                r = {"policy_logreg": auc(yy, pl), "base_logreg": auc(yy, bl), "paired_logreg": paired(yy, pl, bl, gg),
                     "stack": gain(yy, np.hstack([F("base", [L]), tfidf[m, j][:, None]]), F("policy", [L]), gg)}
                out["matched"].setdefault(str(L), {}).setdefault(sname, {})[q] = r
                a = gain(yy, Tall, F("policy", [L]), gg)
                out["all_text"].setdefault(f"+policy L{L}", {}).setdefault(sname, {})[q] = a
                print(f"L{L:2} {sname:32} {q:8} policy {r['policy_logreg']:.3f} base {r['base_logreg']:.3f} "
                      f"diff {r['paired_logreg']['diff']:+.3f} {np.round(r['paired_logreg']['ci'], 3)} | "
                      f"matched stack {fmt(r['stack'])} | all-text stack {fmt(a)}", flush=True)
            a = gain(yy, Tall, F("policy", LAYERS), gg)
            out["all_text"].setdefault("+policy all", {}).setdefault(sname, {})[q] = a
            print(f"ALL {sname:32} {q:8} all-text stack + policy at every layer {fmt(a)}", flush=True)
    (OUT / "matched_layers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
