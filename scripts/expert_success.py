"""Measure the scripted expert on every task under nominal and held-out physics.

This is the bench's own headline table: the ceiling a learned policy is
compared against, and the expert's own transfer gap. Single core. Writes
runs/expert_success<tag>.json and prints the markdown table the README uses.
One seed has no spread, so `--seeds 1` is a quick look: it goes to out/ (ignored
by git), not next to the measured runs.

    python scripts/expert_success.py --episodes 100 --seeds 5
    python scripts/expert_success.py --physics nominal heavy --hold-s 1.0 --tag held --jobs 3
"""
import argparse
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from so_arm100_sim.dr import EVAL_PHYSICS                    # noqa: E402
from so_arm100_sim.env import TASKS                          # noqa: E402
from so_arm100_sim.evaluate import evaluate, save_json, provenance   # noqa: E402
from so_arm100_sim.expert import ScriptedExpert              # noqa: E402


def run_cell(task, phys, episodes, seeds, hold_s, hold_mode):
    return evaluate(ScriptedExpert, task, n_episodes=episodes, seeds=tuple(range(seeds)), physics=phys,
                    env_kwargs={"action_mode": "absolute"}, hold_s=hold_s, hold_mode=hold_mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--physics", nargs="*", default=list(EVAL_PHYSICS))
    ap.add_argument("--color", default="red")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hold-s", type=float, help="also measure held success over this many seconds")
    ap.add_argument("--hold-mode", default="policy", choices=("policy", "stop"))
    ap.add_argument("--jobs", type=int, default=1, help="cells measured in parallel processes")
    a = ap.parse_args()

    out = {"episodes": a.episodes, "seeds": a.seeds, "cells": {}, **provenance()}
    print(f"expert success, {a.episodes} episodes x {a.seeds} seeds per cell\n")
    print("| task | " + " | ".join(a.physics) + " |")
    print("|---|" + "---|" * len(a.physics))
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        jobs = {f"{task}/{phys}": pool.apply_async(run_cell, (f"{task}:{a.color}", phys, a.episodes, a.seeds,
                                                              a.hold_s, a.hold_mode))
                for task in a.tasks for phys in a.physics}
        for task in a.tasks:
            row = []
            for phys in a.physics:
                r = out["cells"][f"{task}/{phys}"] = jobs[f"{task}/{phys}"].get()
                row.append(f"{r['success_rate']:.2f} +- {r['success_std']:.2f}")
                if a.hold_s is not None:
                    row[-1] += f", held {r['held_rate']:.2f} +- {r['held_std']:.2f}"
            print(f"| {task} | " + " | ".join(row) + " |", flush=True)
    folder = "runs" if a.seeds > 1 else "out"
    path = save_json(f"{folder}/expert_success{('_' + a.tag) if a.tag else ''}.json", out)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
