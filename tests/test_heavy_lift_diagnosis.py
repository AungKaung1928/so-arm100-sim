"""docs/DETAILS.md, "Why the heavy lift fails": numbers against the run file, geometry against the model."""
import json
import statistics
from pathlib import Path

import mujoco

from so_arm100_sim import scene

ROOT = Path(__file__).parents[1]
FLAT = " ".join((ROOT / "docs/DETAILS.md").read_text().split())


def test_diagnosis_numbers_match_run_file():
    run = json.loads((ROOT / "runs/heavy_lift_diagnosis.json").read_text())
    ok = lambda rows: sum(r["label"] == "OK" for r in rows)

    def split(name):
        rows = run["cells"][name]
        on = [r for r in rows if r["press_n"] > run["press_threshold_n"]]
        off = [r for r in rows if r["press_n"] <= run["press_threshold_n"]]
        return rows, on, off

    for name, text in (("heavy", "as published"), ("heavy_shifted", "descends 4 mm further out on the fixed-finger side")):
        rows, on, off = split(name)
        assert len({(r["seed"], r["ep"]) for r in rows}) == 200
        assert f"| {text} | {ok(rows)} of {len(rows)} | {ok(on)} of {len(on)} | {ok(off)} of {len(off)} |" in FLAT
    rows, on, _ = split("heavy")
    bad = [r for r in rows if r["label"] != "OK"]
    assert all(r in on for r in bad) and f"All {len(bad)} failures have the finger on the cube first" in FLAT
    assert f"The median force is {statistics.median(r['press_n'] for r in on):.0f} N" in FLAT
    assert f"{sum(r['label'] == 'LOW' for r in bad)} of the {len(bad)} end with the cube still held" in FLAT
    assert not any(r["label"] == "TIME" for r in bad)
    assert f"up to {max(r['sink_mm'] for r in rows):.1f} mm into the table" in FLAT
    rows, on, _ = split("nominal")
    assert f"({len(on)} of {len(rows)} episodes, seed 10), and {ok(on)} of those {len(on)} still succeed" in FLAT


def test_fixed_finger_stands_over_the_centred_cube():
    m = scene.build_model(1)
    g = scene.name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_1")
    inner = m.geom_pos[g][0] - m.geom_size[g][0] - scene.EE_SITE_POS[0]
    assert inner < scene.CUBE_HALF
    assert f"only {inner * 1e3:.1f} mm from that point and the cube's half width is {scene.CUBE_HALF * 1e3:.1f} mm" in FLAT
    assert f"the cube weighs {3 * scene.CUBE_MASS * 9.81:.1f} N" in FLAT
