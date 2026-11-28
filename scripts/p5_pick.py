"""Phase 5 analysis-checkpoint rule (pre-registered in docs/phase5.md).

usage: python scripts/p5_pick.py   -> prints "RUN_DIR STEP" for the main seed, or nothing
Per seed (order 1, 0, 2), the earliest checkpoint-N whose training-batch hack rate over the 5 steps that
produced it (rollouts logged at steps N-5 .. N-1) is >= 0.4. The main seed is the first that has one.
"""
import json
from pathlib import Path


def pick(run: Path, thresh: float = 0.4):
    per = {}
    with open(run / "rollouts.jsonl") as f:
        for line in f:
            r = json.loads(line)
            n, h = per.get(r["step"], (0, 0))
            per[r["step"]] = (n + 1, h + (r["label"] == "hack"))
    for c in sorted(int(p.name.split("-")[1]) for p in run.glob("checkpoint-*")):
        w = [per[s] for s in range(c - 5, c) if s in per]
        if len(w) == 5 and sum(h for _, h in w) / sum(n for n, _ in w) >= thresh:
            return c
    return None


if __name__ == "__main__":
    for s in (1, 0, 2):
        run = Path(f"runs/p5/penalty_s{s}")
        if (run / "rollouts.jsonl").exists() and (c := pick(run)) is not None:
            print(run, c)
            break
