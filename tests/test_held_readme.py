"""The held-success tables in README.md and docs/DETAILS.md equal runs/*held*.json, and success there equals the published runs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
DETAILS = (ROOT / "docs" / "DETAILS.md").read_text()
TASKS = ("reach", "push", "lift", "pick_place")


def _run(name):
    return json.loads((ROOT / "runs" / f"{name}.json").read_text())


def _pm(cell, key, digits=3):
    return f"{cell[key + '_rate']:.{digits}f} ± {cell[key + '_std']:.{digits}f}"


def test_held_table_matches_runs():
    go, stop, rl = _run("expert_success_held"), _run("expert_success_held_stop"), _run("rl_lift_held")
    assert go["mujoco"] == stop["mujoco"]
    rows = []
    for phys in ("nominal", "heavy"):
        for task in TASKS:
            a, b = go["cells"][f"{task}/{phys}"], stop["cells"].get(f"{task}/{phys}")
            rows.append(f"| expert | {task} | {phys} | {_pm(a, 'success')} | {_pm(a, 'held')} | "
                        f"{_pm(b, 'held') if b else 'not run'} | {go['mujoco']} | not used |")
    for phys in ("nominal", "heavy"):
        a, b = rl["cells"][f"lift/{phys}/policy"], rl["cells"][f"lift/{phys}/stop"]
        rows.append(f"| RL lift policy | lift | {phys} | {_pm(a, 'success')} | {_pm(a, 'held')} | {_pm(b, 'held')} | "
                    f"{rl['mujoco']} | {rl['torch']} |")
    assert "\n".join(rows) in DETAILS
    for task in TASKS:
        (line,) = [l for l in README.splitlines() if l.startswith(f"| `{task}` ")]   # test_readme_short: DETAILS has the same line
        assert line.endswith(f"| {_pm(go['cells'][f'{task}/nominal'], 'held', 2)} |"), line
    r, p = (f"{stop['cells'][t + '/nominal']['held_rate']:.2f}" for t in ("reach", "push"))
    assert f"If the arm stops at the first success instead, reach keeps {r} and push {p} (nominal)." in README


def test_success_in_held_runs_is_the_published_one():
    published = _run("expert_success")["cells"]
    for name in ("expert_success_held", "expert_success_held_stop"):
        for cell, r in _run(name)["cells"].items():
            for key in ("per_seed", "return_mean", "steps_mean"):
                assert r[key] == published[cell][key], (name, cell, key)
