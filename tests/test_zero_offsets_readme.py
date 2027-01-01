"""The correction of 2026-12-31 in docs/DETAILS.md and README.md equals runs/zero_offsets_video.json and runs/zero_offsets_fit.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
DETAILS = (ROOT / "docs" / "DETAILS.md").read_text()
FIT = json.loads((ROOT / "runs" / "zero_offsets_fit.json").read_text())
CELLS = FIT["cells"]
VIDEO = json.loads((ROOT / "runs" / "zero_offsets_video.json").read_text())
T975 = 2.262157    # 9 degrees of freedom: 10 train episodes


def _band(row):
    half = T975 * row["se_deg"]
    return row["increase_deg"] - half, row["increase_deg"] + half


def _span(v, digits=1):
    a, b = f"{min(v):.{digits}f}", f"{max(v):.{digits}f}"
    return a if a == b else f"{a}–{b}"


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
    a, b = (_span(v) for v in kp.values())
    assert f"{a} for pick-place and {b} for stacking" in DETAILS
    assert f"kp fits at {a} on one public pick-place dataset and {b} on a second one" in README


def test_short_readme_says_that_neither_offset_set_passed():
    """The zeros are assumed: by the 15 px rule no set passed in any of the two datasets, and the README may not say they match."""
    rms = [d["map"][f"{s}, Rotation -1"]["loo_rms_px"] for d in VIDEO["datasets"].values() for s in VIDEO["sets_deg"]]
    assert len(rms) == 4 and min(rms) > 15
    assert ("are assumed, not measured: two possible sets were compared with the recorded videos, neither passed the 15 px limit "
            "written before the check") in README
    assert "**neither set passed**" in DETAILS


def test_early_stop_note():
    c = CELLS["pickplace, rest"]
    old, starts = c["fit_first_stop"], list(c["fit_starts"].values())
    err = [x["train_err_deg"] for x in starts]
    best = min(starts, key=lambda x: x["train_err_deg"])
    assert best["fitted"] == c["fit"]["fitted"] and max(err) < old["convergence"]["restarts"][-1]["train_err_deg"]
    text = " ".join(DETAILS.split())
    assert f"gave kp {old['fitted']['kp']:.1f} for it, with a train error of {old['convergence']['restarts'][-1]['train_err_deg']:.3f} deg" in text
    assert f"four other points all end lower, at {_span(err, 3)} deg, with kp {_span([x['fitted']['kp'] for x in starts])}" in text and len(starts) == 4
    moved = [abs(x["fit_again"]["fitted"]["kp"] - x["fit"]["fitted"]["kp"]) for x in CELLS.values() if "fit_again" in x]
    assert len(moved) == 3 and max(moved) < 0.1 and "moved by less than 0.1 in kp" in text
    lowest = min(x["increase_deg"] for c in CELLS.values() for p in c["params"].values() for x in p["profile"])
    assert lowest >= -0.0001 and "more than 0.0001 deg lower" in text and "†" not in DETAILS

    # the fits with the old joint directions, restarted: two of the four had stopped early (the page once said one)
    first, last = ({n: c[k] for n, c in CELLS.items()} for k in ("fit_all_signs_plus_first_stop", "fit_all_signs_plus"))
    kp = {n: (first[n]["fitted"]["kp"], last[n]["fitted"]["kp"]) for n in CELLS}
    err = {n: (first[n]["train_err_deg"], last[n]["convergence"]["restarts"][-1]["train_err_deg"]) for n in CELLS}
    assert {n for n in CELLS if abs(kp[n][1] - kp[n][0]) > 0.1} == {"pickplace, middle", "pickplace, rest"} and len(CELLS) == 4
    r, m = "pickplace, rest", "pickplace, middle"
    assert f"Pick-place, `rest` went from kp {kp[r][0]:.1f} to {kp[r][1]:.1f} (train error {err[r][0]:.3f} to {err[r][1]:.3f} deg)" in text
    assert f"Pick-place, `middle` went from {kp[m][0]:.1f} to {kp[m][1]:.1f} with almost the same train error ({err[m][0]:.4f} to {err[m][1]:.4f} deg)" in text
    shift = kp[r][0] - CELLS[r]["fit"]["fitted"]["kp"]
    assert f"the directions move kp by {shift:.1f}" in text and "The two stacking fits moved by less than 0.1 in kp" in text


def test_fit_sentences():
    def span(key, digits, nominal=1.0):
        return _span([c["fit"]["fitted"][key] / nominal for c in CELLS.values()], digits)
    assert f"kp is {span('kp', 2, 50)}× nominal here" in DETAILS and f"frictionloss is {span('frictionloss', 1, 0.1)}× nominal" in DETAILS
    cost = {}                                        # (dataset, parameter) -> error increases at half and double
    for name, c in CELLS.items():
        for p, v in c["params"].items():
            rows = [r for r in v["profile"] if r["m"] in (0.5, 2.0)]
            cost.setdefault((name.split(", ")[0], p), []).extend(rows)
    fixed = {k for k, rows in cost.items() if all(_band(r)[0] > 0 for r in rows)}
    assert fixed == {(d, p) for d in ("pickplace", "stacking") for p in ("kp", "frictionloss", "armature")} | {("pickplace", "damping")}
    text = " ".join(DETAILS.split())
    fit = lambda d, p: _span([c["fit"]["fitted"][p] for n, c in CELLS.items() if n.startswith(d)], 2)      # noqa: E731
    assert (f"passive damping ({fit('pickplace', 'damping')}), but not dampratio: half or double changes the error by at most "
            f"{max(r['increase_deg'] for r in cost['pickplace', 'dampratio']):.4f} deg") in text
    half = max(r["increase_deg"] for p in ("dampratio", "damping") for r in cost["stacking", p] if r["m"] == 0.5)
    assert (f"half of dampratio ({fit('stacking', 'dampratio')}) or of the damping ({fit('stacking', 'damping')}) "
            f"costs at most {half:.4f} deg") in text
    shift = sorted(abs(c["fit"]["fitted"]["kp"] - c["fit_all_signs_plus"]["fitted"]["kp"]) for c in CELLS.values())
    assert f"It moves kp by at most {shift[-1]:.2f} in the four fits" in DETAILS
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
