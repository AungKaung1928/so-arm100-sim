"""The short README repeats a table and numbers of docs/DETAILS.md, which the other README tests check."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHORT = (ROOT / "README.md").read_text()
DETAILS = (ROOT / "docs" / "DETAILS.md").read_text()


def test_short_rows_are_copies():
    rows = [l for l in SHORT.splitlines() if l.startswith("| `")]
    assert len(rows) == 4
    for l in rows:
        assert l in DETAILS.splitlines(), l


def test_short_numbers_in_details():
    flat = " ".join(DETAILS.split())
    for n in ("median 35.7 (p10–p90 32.6–38.7)", "18.9–25.0"):
        assert n in " ".join(SHORT.split()) and n in flat, n


def test_short_protocol_matches_expert_run():
    import json
    run = json.loads((ROOT / "runs" / "expert_success.json").read_text())
    assert f"Scripted expert, {run['episodes']} episodes × {run['seeds']} seeds per cell" in SHORT


def test_local_images_exist():
    for f in (ROOT / "README.md", ROOT / "docs" / "DETAILS.md"):
        links = re.findall(r'<img src="([^"]+)"|!\[[^\]]*\]\(([^)]+)\)', f.read_text())
        paths = [a or b for a, b in links if not (a or b).startswith("http")]
        assert paths, f
        for p in paths:
            assert (f.parent / p).is_file(), (f.name, p)
