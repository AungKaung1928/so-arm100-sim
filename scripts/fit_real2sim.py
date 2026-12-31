"""Fit sim arm parameters to real SO-100 data (two Nelder-Mead stages), report held-out error before/after.

Stage 1: zero offsets of the gravity joints (Pitch, Elbow, Wrist_Pitch), menagerie defaults, offsets kept so the
real range stays inside the sim joint range. Stage 2: kp, dampratio, armature, frictionloss, damping (log space,
within x20 of the start) with stage-1 offsets fixed. Train = first N episodes, held-out = last M episodes.

Data: meta + data parquet of lerobot/svla_so100_pickplace (data/chunk-000/file-000.parquet, 476 KB).
Single process; about 2.5 min on one core at the defaults.

    python scripts/fit_real2sim.py PATH/file-000.parquet --out runs/real2sim_fit.json

Transfer check on another dataset: stage 1 fits that dataset's own offsets, stage 2 is skipped and the
dynamics come from an earlier fit:

    python scripts/fit_real2sim.py STACKING.parquet --dynamics-from runs/real2sim_fit.json --out runs/real2sim_transfer.json
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import minimize

from so_arm100_sim import real_replay as R
from so_arm100_sim.real_replay import Params

LO = np.array([-1.92, -3.32, -0.174, -1.66, -2.79])    # so_arm100.xml joint ranges (rad), 5 arm joints
HI = np.array([1.92, 0.174, 3.14, 1.66, 2.79])
GRAVITY_JOINTS = [1, 2, 3]
NAMES = ["kp", "dampratio", "armature", "frictionloss", "damping"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--train", type=int, default=10)
    ap.add_argument("--heldout", type=int, default=10)
    ap.add_argument("--maxfev", type=int, default=250)
    ap.add_argument("--dynamics-from", help="fit json: skip stage 2, use its fitted params")
    ap.add_argument("--offsets", nargs=3, type=float, help="Pitch Elbow Wrist_Pitch (deg): skip stage 1, use these, clipped to the joint limits")
    ap.add_argument("--sign", nargs=5, type=int, default=[1] * 5, help="direction of each arm joint, 1 or -1")
    ap.add_argument("--out", default="runs/real2sim_fit.json")
    a = ap.parse_args()

    eps = R.load_episodes(a.parquet)
    keys = list(eps)
    tr, te = keys[:a.train], keys[-a.heldout:]
    assert not set(tr) & set(te), "train and held-out overlap"
    S = np.concatenate([s for _, s in eps.values()])
    sign = np.array(a.sign, float)
    S = S[:, :5] * sign
    rlo, rhi = np.deg2rad(S.min(0)), np.deg2rad(S.max(0))
    olo, ohi = LO - rlo, HI - rhi
    off0 = (LO + HI) / 2 - (rlo + rhi) / 2

    def err(p, off, ks):
        return np.mean([R.episode_error(p, *eps[k], sign, off) for k in ks], 0)

    t0 = time.time()
    default = Params()

    def f_off(x):
        off = off0.copy()
        off[GRAVITY_JOINTS] = x
        if (off < olo).any() or (off > ohi).any():
            return 1e3
        return err(default, off, tr).mean()

    off = off0.copy()
    if a.offsets:
        off[GRAVITY_JOINTS] = np.deg2rad(a.offsets)
        off = np.clip(off, olo, ohi)
        nfev1, conv1 = 0, None
    else:
        r1 = minimize(f_off, off0[GRAVITY_JOINTS], method="Nelder-Mead",
                      options=dict(xatol=1e-3, fatol=1e-4, maxfev=a.maxfev))
        off[GRAVITY_JOINTS] = r1.x
        nfev1, conv1 = int(r1.nfev), bool(r1.success)

    x0 = np.log([default.kp, default.dampratio, default.armature, default.frictionloss, 0.01])

    def to_params(x):
        return Params(**dict(zip(NAMES, np.exp(x))))

    def f_dyn(x):
        if (np.abs(x - x0) > np.log(20)).any():
            return 1e3
        return err(to_params(x), off, tr).mean()

    if a.dynamics_from:
        with open(a.dynamics_from) as fh:
            fitted = Params(**json.load(fh)["fitted"])
        nfev2, conv2 = 0, None
    else:
        # explicit simplex: scipy's default steps 5% of each x0 entry, and log(dampratio=1) = 0 gets 0.00025
        simplex = np.vstack([x0, x0 + np.log(1.5) * np.eye(len(x0))])
        r2 = minimize(f_dyn, x0, method="Nelder-Mead",
                      options=dict(xatol=1e-2, fatol=1e-4, maxfev=a.maxfev, initial_simplex=simplex))
        fitted = to_params(r2.x)
        nfev2, conv2 = int(r2.nfev), bool(r2.success)

    res = {
        "data": a.parquet.split("/")[-1], "train_episodes": tr, "heldout_episodes": te,
        "offsets_given_deg": a.offsets, "sign": a.sign,
        "offset_deg": np.rad2deg(off).round(3).tolist(),
        "offset_at_bound": [bool(min(abs(off[j] - olo[j]), abs(off[j] - ohi[j])) < 1e-2) for j in range(5)],
        "fitted": {k: round(float(getattr(fitted, k)), 4) for k in NAMES},
        "dynamics_from": a.dynamics_from,
        "stage_nfev": [nfev1, nfev2], "stage_converged": [conv1, conv2],
        "heldout_err_deg_midrange_offsets_defaults": err(default, off0, te).round(3).tolist(),
        "heldout_err_deg_fitted_offsets_defaults": err(default, off, te).round(3).tolist(),
        "heldout_err_deg_fitted_all": err(fitted, off, te).round(3).tolist(),
        "seconds": round(time.time() - t0, 1),
    }
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
