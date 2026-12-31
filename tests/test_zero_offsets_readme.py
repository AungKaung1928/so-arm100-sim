"""The correction of 2026-12-31 in docs/DETAILS.md and README.md equals runs/zero_offsets_video.json and runs/zero_offsets_fit.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
DETAILS = (ROOT / "docs" / "DETAILS.md").read_text()
FIT = json.loads((ROOT / "runs" / "zero_offsets_fit.json").read_text())
CELLS = FIT["cells"]
T975 = 2.262157    # 9 degrees of freedom: 10 train episodes


def _band(row):
    half = T975 * row["se_deg"]
    return row["increase_deg"] - half, row["increase_deg"] + half


def test_servo_table_and_kp_ranges():
    kp = {"pickplace": [], "stacking": []}
    for name, c in CELLS.items():
        data, offsets = name.split(", ")
        fit, q = c["fit"], c["spread"]
        assert fit["sign"] == FIT["signs"]["video"] and fit["convergence"]["restarts"][-1]["converged"]
        prof = {r["m"]: r for r in c["params"]["kp"]["profile"]}
        assert all(_band(prof[m])[0] > 0 for m in (0.5, 2.0)), name        # the rule for "kp identified"
        cols = [f"+{prof[m]['increase_deg']:.3f} ({_band(prof[m])[0]:.3f} to {_band(prof[m])[1]:.3f})" for m in (0.5, 2.0)]
        row = (f"| {data.replace('pickplace', 'pick-place')}, `{offsets}` | {fit['fitted']['kp']:.1f} | {fit['fitted']['frictionloss']:.2f} | "
               f"{fit['convergence']['heldout_err_deg_converged']:.3f} | {q['p10']['kp']:.1f}–{q['p90']['kp']:.1f} | {cols[0]} | {cols[1]} |")
        assert row in DETAILS, row
        kp[data].append(fit["fitted"]["kp"])
    a, b = (f"{min(v):.1f}–{max(v):.1f}" for v in kp.values())
    assert f"{a} for pick-place and {b} for stacking" in DETAILS
    assert f"kp fits at {a} on one public pick-place dataset and {b} on a second one" in README


def test_fit_sentences():
    def span(key, digits, nominal=1.0):
        v = [c["fit"]["fitted"][key] / nominal for c in CELLS.values()]
        return f"{min(v):.{digits}f}–{max(v):.{digits}f}"
    assert f"kp is {span('kp', 2, 50)}× nominal here" in DETAILS and f"frictionloss is {span('frictionloss', 1, 0.1)}× nominal" in DETAILS
    assert f"dampratio ({span('dampratio', 2)}) and passive damping ({span('damping', 2)})" in DETAILS
    shift = sorted(abs(c["fit"]["fitted"]["kp"] - c["fit_all_signs_plus"]["fitted"]["kp"]) for c in CELLS.values())
    assert f"It moves kp by {shift[-1]:.1f} in one of the four fits (pick-place, `rest`) and by at most {shift[-2]:.1f} in the others" in DETAILS
    eps = FIT["second_optimiser"]["episodes"]
    d = [e["kp"] - e["kp_run"] for e in eps]
    assert f"up to {max(e['err_deg'] - e['err_deg_run'] for e in eps):.3f} deg) with kp between {-min(d):.1f} lower and {max(d):.1f} higher" in " ".join(DETAILS.split())
    kp = {s: [e["kp"] for e in eps if e["dataset"] == s] for s in ("pickplace", "stacking")}
    assert min(kp["pickplace"]) > max(kp["stacking"]) and f"in all {len(eps)} episodes tried" in DETAILS


def test_video_table():
    video = json.loads((ROOT / "runs" / "zero_offsets_video.json").read_text())["datasets"]
    n = [len(video[s]["episodes"]) for s in ("pickplace", "stacking")]
    assert f"{sum(n)} grasps ({n[0]} pick-place, {n[1]} stacking)" in DETAILS
    for name, label in (("middle", "`middle` of the joint range (-90, 85, 0)"), ("rest", "start pose = `rest` keyframe (-103.6, 103.4, -4.9)")):
        rms = [video[s]["map"][f"{name}, Rotation -1"]["loo_rms_px"] for s in video]
        late = [video[s]["without_wrong_pick (decided after the run), Rotation -1"][name]["loo_rms_px"] for s in video]
        assert max(rms) > 15    # the limit of the rule: no set passed
        assert f"| {label} | {rms[0]:.1f} | {rms[1]:.1f} | {late[0]:.1f} and {late[1]:.1f} |" in DETAILS
    ci = [np.negative(video[s]["without_wrong_pick (decided after the run), Rotation -1"]["middle_minus_rest_px_ci95"]) for s in video]
    assert "by {:.1f}–{:.1f} and {:.1f}–{:.1f} px".format(*sorted(ci[0]), *sorted(ci[1])) in DETAILS
