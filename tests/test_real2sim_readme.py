"""README real2sim numbers must match the saved fit and spread results."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = (ROOT / "docs" / "DETAILS.md").read_text()
FIT = json.loads((ROOT / "runs/real2sim_fit.json").read_text())
SPREAD = json.loads((ROOT / "runs/real2sim_spread.json").read_text())


def _mean3(xs):
    return f"{sum(xs) / len(xs):.3f}"


def test_heldout_table_matches_fit():
    rows = {
        "menagerie defaults, mid-range zero offsets": "heldout_err_deg_midrange_offsets_defaults",
        "fitted offsets (Pitch, Elbow, Wrist_Pitch)": "heldout_err_deg_fitted_offsets_defaults",
        "fitted offsets + kp": "heldout_err_deg_fitted_all",
    }
    for label, key in rows.items():
        m = re.search(r"^\| " + re.escape(label) + r"[^|]*\| ([0-9.]+) \|$", README, re.M)
        assert m, label
        assert m.group(1) == _mean3(FIT[key]), (label, m.group(1), FIT[key])


def test_fitted_params_in_table():
    f = FIT["fitted"]
    row = (f"kp {f['kp']:.1f}, dampratio {f['dampratio']:.2f}, "
           f"armature {f['armature']:.3f}, frictionloss {f['frictionloss']:.2f}")
    assert row in README, row


def test_spread_sentence_matches_json():
    med, p10, p90 = SPREAD["median"], SPREAD["p10"], SPREAD["p90"]
    kp = f"kp median {med['kp']:.1f} (p10–p90\n{p10['kp']:.1f}–{p90['kp']:.1f})"
    fl = f"frictionloss median {med['frictionloss']:.2f} ({p10['frictionloss']:.2f}–{p90['frictionloss']:.2f})"
    assert kp in README, kp
    assert fl in README, fl


def test_transfer_sentence_matches_json():
    tr = json.loads((ROOT / "runs/real2sim_transfer.json").read_text())
    errs = [_mean3(tr[k]) for k in ("heldout_err_deg_midrange_offsets_defaults",
                                    "heldout_err_deg_fitted_offsets_defaults",
                                    "heldout_err_deg_fitted_all")]
    text = " ".join(README.split())
    assert f"Mean error {errs[0]} (defaults, mid-range offsets) → {errs[1]} (own offsets) → {errs[2]} deg" in text, errs
    elbow = f"(Elbow {tr['offset_deg'][2]:.0f} vs {FIT['offset_deg'][2]:.0f} deg)"  # index 2 = Elbow
    assert elbow in text, elbow
    assert sum(tr["offset_at_bound"]) == 2 and "two of them end on a range bound" in text


def test_scale_sentence_matches_fit():
    off = _mean3(FIT["heldout_err_deg_fitted_offsets_defaults"])
    full = _mean3(FIT["heldout_err_deg_fitted_all"])
    gain = f"{float(off) - float(full):.3f}"
    s = f"fitting the dynamics bought {gain} deg held-out ({off} → {full})"
    assert s in " ".join(README.split()), s
