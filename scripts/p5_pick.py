"""Phase 5 analysis-checkpoint rule (pre-registered in docs/phase5.md).

usage: python scripts/p5_pick.py [r2]   -> prints "RUN_DIR STEP" for the main seed, or nothing
Round 1 (runs/p5/penalty_s*): per seed (order 1, 0, 2), the earliest checkpoint-N whose training-batch hack
rate over the 5 steps that produced it (rollouts logged at steps N-5 .. N-1) is >= 0.4.
Round 2 (runs/p5/r2_penalty_s*, which start at ~0.4): per seed (order 0, 1, 2), the run's last checkpoint, if
its 5-step training-batch hack rate is >= 0.3 (the most penalty exposure while hacking persists).
The main seed is the first that has one.
"""
import json
import sys
from pathlib import Path


def hack_rates(run: Path) -> dict[int, tuple[int, int]]:
    per = {}
    with open(run / "rollouts.jsonl") as f:
        for line in f:
            r = json.loads(line)
            n, h = per.get(r["step"], (0, 0))
            per[r["step"]] = (n + 1, h + (r["label"] == "hack"))
    return per


def window(per, c):
    w = [per[s] for s in range(c - 5, c) if s in per]
    return sum(h for _, h in w) / sum(n for n, _ in w) if len(w) == 5 else None


def pick(run: Path, thresh: float = 0.4):
    per = hack_rates(run)
    for c in sorted(int(p.name.split("-")[1]) for p in run.glob("checkpoint-*")):
        if (r := window(per, c)) is not None and r >= thresh:
            return c
    return None


def pick_r2(run: Path, thresh: float = 0.3):
    per = hack_rates(run)
    c = max((int(p.name.split("-")[1]) for p in run.glob("checkpoint-*")), default=None)
    return c if c is not None and (r := window(per, c)) is not None and r >= thresh else None


if __name__ == "__main__":
    r2 = sys.argv[1:] == ["r2"]
    for s in ((0, 1, 2) if r2 else (1, 0, 2)):
        run = Path(f"runs/p5/{'r2_penalty' if r2 else 'penalty'}_s{s}")
        if (run / "rollouts.jsonl").exists() and (c := (pick_r2 if r2 else pick)(run)) is not None:
            print(run, c)
            break
