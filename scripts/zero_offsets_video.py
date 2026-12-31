"""Which joint zero offsets fit the arm pose in the videos? Steps 1 and 2 of docs/ZERO_OFFSETS_PLAN.md.

The cube's pixel in the first top-camera frame of an episode against the pinch point that forward kinematics gives at
the grasp frame, for each set of zero offsets and each joint sign. Tracking error is not used.

    python scripts/zero_offsets_video.py --data DIR --frames DIR --out runs/zero_offsets_video.json

--data holds pickplace/d.parquet and stacking/d.parquet (LeRobot svla_so100_*), --frames the first top-camera frame of
each episode as <dataset>_<episode, 6 digits>.png (tag v2.1). Needs opencv and pandas. About 1 min on one core.
"""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from so_arm100_sim import real_replay as R
from so_arm100_sim import scene

SEEN = (0, 10, 20, 30, 40)                                     # episodes used by the correction of 2026-12-31
SETS = {"rest": (-103.6, 103.4, -4.9), "middle": (-90.0, 85.0, 0.0)}
WRONG_PICK = {"pickplace": 48, "stacking": 54}                  # found by looking at the frames after the first run: the jaw stop is
                                                               # after the drop (48), the cube is not where the arm grasps (54)
PAN_AXIS_Y = 0.0452                                            # m, the pan axis stands at y = -0.0452 in the arm frame


def cube(img, rows=(200, 400), area=(600, 3000)):
    """(u, v, yaw deg modulo 90) of the red cube, or None."""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] < 12) | (h[..., 0] > 165)) & (h[..., 1] > 95) & (h[..., 2] > 90)
    m[:rows[0]] = m[rows[1]:] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    blobs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    c = max(blobs, key=cv2.contourArea, default=None)
    if c is None or not area[0] <= cv2.contourArea(c) <= area[1]:
        return None
    (u, v), _, yaw = cv2.minAreaRect(c)
    return u, v, yaw % 90


def grasp_frame(action, state):
    """First frame where the jaw stops more than 4 units short of its command, or None."""
    if len(state) < 20:
        return None
    k = np.flatnonzero((state[:, 5] - action[:, 5] > 4) & (np.abs(np.gradient(state[:, 5])) < 0.5))
    return int(k[0]) if len(k) else None


def pinch(model, data, site, states, offsets, sign):
    """Pinch point relative to the pan axis (m) and gripper yaw (deg, direction the jaws close along), per state."""
    out = []
    off = np.deg2rad([0.0, *offsets, 0.0])                     # Rotation and Wrist_Roll offsets only turn the map
    for s in states:
        data.qpos[:6] = R.to_sim(s, sign, off)
        mujoco.mj_kinematics(model, data)
        x, a = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)[:, 0]
        out.append((x[0], x[1] + PAN_AXIS_Y, x[2], np.degrees(np.arctan2(a[1], a[0]))))
    return np.array(out)


def fit_map(xy, px):
    """Complex a, b with u - i v = a (x + i y) + b."""
    A = np.c_[xy[:, 0] + 1j * xy[:, 1], np.ones(len(xy))]
    y = px[:, 0] - 1j * px[:, 1]
    return A, y, np.linalg.lstsq(A, y, rcond=None)[0]


def leave_one_out(xy, px):
    """Distance (px) of every point to the map fitted on the others."""
    A, y, q = fit_map(xy, px)
    hat = np.einsum("ij,ji->i", A, np.linalg.pinv(A)).real
    return np.abs(y - A @ q) / (1 - hat)


def redraw(f, n, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    return [round(float(v), 3) for v in np.percentile([f(rng.integers(0, n, n)) for _ in range(reps)], [2.5, 97.5])]


def spread90(deg):
    """Circular standard deviation (deg) of angles that repeat every 90 deg."""
    return float(np.degrees(np.sqrt(-2 * np.log(np.abs(np.exp(4j * np.deg2rad(deg)).mean())))) / 4)


def best_offsets(model, data, site, states, px, sign):
    """The three offsets that minimise image error and the scatter of the grasp height, with a redraw interval."""
    def res(o, k):
        p = pinch(model, data, site, states[k], o, sign)
        A, y, q = fit_map(p[:, :2], px[k])
        e, mm = y - A @ q, 1000 / abs(q[0])
        return np.r_[e.real * mm, e.imag * mm, 1000 * (p[:, 2] - p[:, 2].mean())]     # all in mm

    def solve(k):
        fits = [least_squares(res, x0, args=(k,), x_scale=10.0, max_nfev=30) for x0 in SETS.values()]
        return min(fits, key=lambda r: r.cost).x
    all_, rng = np.arange(len(px)), np.random.default_rng(0)
    draws = np.array([solve(rng.integers(0, len(px), len(px))) for _ in range(20)])
    return {"offset_deg": solve(all_).round(1).tolist(), "sd_20_redraws": draws.std(0, ddof=1).round(1).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default="runs/zero_offsets_video.json")
    a = ap.parse_args()
    model = scene.build_model(1)
    data, site = mujoco.MjData(model), scene.ee_site_id(model)
    res = {"plan": "docs/ZERO_OFFSETS_PLAN.md", "sets_deg": SETS, "datasets": {}}
    for name in ("pickplace", "stacking"):
        eps, dropped, use = R.load_episodes(f"{a.data}/{name}/d.parquet"), {}, []
        for e, (act, st) in eps.items():
            if e in SEEN:
                continue
            k, c = grasp_frame(act, st), cube(cv2.imread(f"{a.frames}/{name}_{e:06d}.png"))
            if k is None or c is None:
                dropped[e] = "no grasp frame" if k is None else "no cube"
            else:
                use.append((e, c, st[k]))
        px, yaw, states = np.array([u[1][:2] for u in use]), np.array([u[1][2] for u in use]), np.array([u[2] for u in use])
        n, r = len(use), {"episodes": [u[0] for u in use], "dropped": dropped, "cube_px": px.round(1).tolist(), "map": {}}
        loo = {}
        for s, off in SETS.items():
            for pan in (1, -1):
                p = pinch(model, data, site, states, off, np.array([pan, 1, 1, 1, 1]))
                d = loo[s, pan] = leave_one_out(p[:, :2], px)
                q = fit_map(p[:, :2], px)[2]
                r["map"][f"{s}, Rotation {pan:+d}"] = {
                    "loo_rms_px": round(float(np.sqrt((d ** 2).mean())), 2), "loo_median_px": round(float(np.median(d)), 2),
                    "loo_max_px": round(float(d.max()), 1), "mm_per_px": round(1000 / abs(q[0]), 3),
                    "grasp_height_mm": [round(1000 * float(p[:, 2].mean()), 1), round(1000 * float(p[:, 2].std(ddof=1)), 1)]}
        ok = np.array([u[0] != WRONG_PICK[name] for u in use])
        post = {s: leave_one_out(pinch(model, data, site, states[ok], off, np.array([-1, 1, 1, 1, 1]))[:, :2], px[ok]) for s, off in SETS.items()}
        r["without_wrong_pick (decided after the run), Rotation -1"] = {
            **{s: {"loo_rms_px": round(float(np.sqrt((d ** 2).mean())), 2), "loo_max_px": round(float(d.max()), 1)} for s, d in post.items()},
            "middle_minus_rest_px_ci95": redraw(lambda i: (post["middle"] - post["rest"])[i].mean(), int(ok.sum()))}
        for pan in (1, -1):
            d = loo["middle", pan] - loo["rest", pan]
            r[f"middle_minus_rest_px, Rotation {pan:+d}"] = {"mean": round(float(d.mean()), 3), "ci95": redraw(lambda i, d=d: d[i].mean(), n)}
        r["roll"] = {}
        for s, off in SETS.items():
            # image v points down, so a yaw seen in the image has the opposite sense: u - i v is used for both
            dev = {w: -yaw - pinch(model, data, site, states, off, np.array([-1, 1, 1, 1, w]))[:, 3] for w in (1, -1)}
            r["roll"][s] = {"spread_deg_roll_+1": round(spread90(dev[1]), 2), "spread_deg_roll_-1": round(spread90(dev[-1]), 2),
                            "plus_minus_minus_ci95": redraw(lambda i, v=dev: spread90(v[1][i]) - spread90(v[-1][i]), n)}
        r["best_offsets, Rotation -1"] = best_offsets(model, data, site, states[ok], px[ok], np.array([-1, 1, 1, 1, 1]))
        res["datasets"][name] = r
        print(name, n, "grasps, dropped", dropped)
        for k, v in r.items():
            if k not in ("episodes", "cube_px", "dropped"):
                print("  ", k, json.dumps(v))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
