"""Why the scripted expert fails to lift the heavy cube, episode by episode.

Records, for every episode, the largest vertical force the gripper puts on the cube while it is still
descending, how deep the cube is pressed into the table, and how the episode ended. `ShiftedExpert` is
the test of the cause: the same expert, but it hovers and descends 4 mm further out on the
fixed-finger side. It exists for this diagnosis only; the bench's expert is unchanged.

    python scripts/heavy_lift_diagnosis.py          # about 2.5 min on one core

Labels: OK; NEVER (no two-jaw contact at any step); TIME (held at the end, still rising); LOW (held at the
end, not rising); LOST_down / LOST_up (held at some step, not at the end; cube never / at some step 5 mm up).
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from so_arm100_sim.env import ArmEnv                         # noqa: E402
from so_arm100_sim.evaluate import provenance, save_json     # noqa: E402
from so_arm100_sim.expert import ScriptedExpert              # noqa: E402

SHIFT = 0.004        # m
PRESS_N = 5.0        # N, above this the finger counts as standing on the cube


class ShiftedExpert(ScriptedExpert):
    def _waypoint(self):
        pos, rot, jaw = super()._waypoint()
        if self.phase_name in ("hover", "descend"):
            out = self.env.ee_rot()[:, 0].copy()      # the fixed finger is on the +x side of the site
            out[2] = 0.0
            pos = pos + SHIFT * out / np.linalg.norm(out)
        return pos, rot, jaw


def vertical_force(env):
    """Vertical force of all gripper parts on the cube, N."""
    m, d, cube, f, total = env.model, env.data, env._cube_geom["red"], np.zeros(6), 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if cube not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == cube else c.geom1
        if m.geom_bodyid[other] == 0:                 # the table
            continue
        mujoco.mj_contactForce(m, d, i, f)
        w = c.frame.reshape(3, 3).T @ f[:3]           # points from geom1 to geom2
        total += w[2] if c.geom2 == cube else -w[2]
    return total


def run(env, seed, policy):
    env.reset(seed=seed)
    expert, press, sink, track, done = policy(env), 0.0, 0.0, [], False
    while not done:
        phase = expert.phase_name
        _, _, done, info = env.step(expert.act())
        z = env.cube_pos()[2] - env.physics.cube_half
        track.append((info["grasped"], z))
        if phase == "descend":
            press, sink = max(press, abs(vertical_force(env))), max(sink, -z)
    if info["success_ever"]:
        label = "OK"
    elif not any(g for g, _ in track):
        label = "NEVER"
    elif track[-1][0]:
        label = "TIME" if z - track[-11][1] > 1e-3 else "LOW"
    else:
        label = "LOST_up" if max(h for _, h in track) > 0.005 else "LOST_down"
    return {"label": label, "press_n": round(float(press), 2), "sink_mm": round(float(sink) * 1e3, 2)}


def cell(physics, policy, seeds, episodes):
    env = ArmEnv("lift:red", physics=physics, action_mode="absolute")
    return [dict(seed=s, ep=j, **run(env, s * 10_007 + j, policy)) for s in seeds for j in range(episodes)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/heavy_lift_diagnosis.json")
    a = ap.parse_args()
    cells = {"heavy": cell("heavy", ScriptedExpert, range(5), 40),
             "heavy_shifted": cell("heavy", ShiftedExpert, range(5), 40),
             "nominal": cell("nominal", ScriptedExpert, [10], 20)}
    for name, rows in cells.items():
        on = [r["label"] == "OK" for r in rows if r["press_n"] > PRESS_N]
        off = [r["label"] == "OK" for r in rows if r["press_n"] <= PRESS_N]
        print(f"{name:14s} {sum(on) + sum(off)}/{len(rows)}  finger on the cube {sum(on)}/{len(on)}  not {sum(off)}/{len(off)}")
    save_json(a.out, {"shift_m": SHIFT, "press_threshold_n": PRESS_N, "mujoco": mujoco.__version__, "cells": cells, **provenance()})


if __name__ == "__main__":
    main()
