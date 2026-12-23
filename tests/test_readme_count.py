"""README quick start's 'N passed[, M skipped]' and the two test counts in docs/DETAILS.md equal the number pytest collects."""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_readme_test_count_matches_collection():
    readme = open(os.path.join(ROOT, "README.md")).read()
    (m,) = re.findall(r"python -m pytest tests +# (\d+) passed(?:, (\d+) skipped)?", readme)
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", "-p", "no:warnings", "tests"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    collected = sum("::" in line for line in out.splitlines())
    assert collected == int(m[0]) + int(m[1] or 0), (collected, m)
    details = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()
    counts = re.findall(r"<br/>(\d+) tests\"\]|^tests/ +(\d+) tests;", details, re.M)
    assert [int(a or b) for a, b in counts] == [collected] * 2, (collected, counts)
