"""Every eval cell in runs/*.json: success_rate and success_std equal the mean and sample sd of its own per_seed list."""
import glob
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_cells_match_their_per_seed_lists():
    n = 0
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", "*.json"))):
        cells = json.load(open(path)).get("cells")
        if not isinstance(cells, dict):
            continue
        for name, c in cells.items():
            if not isinstance(c, dict) or not c.get("per_seed"):
                continue
            n += 1
            assert abs(statistics.mean(c["per_seed"]) - c["success_rate"]) < 1e-9, (path, name)
            assert abs(statistics.stdev(c["per_seed"]) - c["success_std"]) < 1e-12, (path, name)
    assert n > 0


def test_one_seed_run_stays_out_of_runs(tmp_path):
    """One seed has no sample sd, so a `--seeds 1` file in runs/ would fail the test above."""
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "expert_success.py"), "--episodes", "1",
                    "--seeds", "1", "--tasks", "reach", "--physics", "nominal", "--tag", "quick"],
                   cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "out" / "expert_success_quick.json").is_file()
    assert not (tmp_path / "runs").exists()
