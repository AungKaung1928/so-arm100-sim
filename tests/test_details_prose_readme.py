"""Numbers that docs/DETAILS.md repeats in prose must match runs/*.json: expert findings, sweep drifts, per-episode fit spans."""
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
TEXT = " ".join((ROOT / "docs" / "DETAILS.md").read_text().split())


def _run(name):
    return json.loads((ROOT / "runs" / name).read_text())


CELLS = {**_run("expert_success.json")["cells"], **_run("expert_success_realfit.json")["cells"]}
HELD_OUT = ("heavy", "slippery", "weak", "laggy", "noisy", "small")


def _r(task, cell):
    return CELLS[f"{task}/{cell}"]["success_rate"]


def test_expert_findings():
    n = {t: f"{_r(t, 'nominal'):.2f}" for t in ("push", "lift", "pick_place")}
    assert n["lift"] == n["pick_place"]
    small = f"{_r('lift', 'small'):.2f} / {_r('pick_place', 'small'):.2f}"
    assert f"Lift and pick_place drop from {n['lift']} to {small} when the cube shrinks." in TEXT
    other = max(abs(_r(t, c) - _r(t, "nominal")) for t in ("lift", "pick_place") for c in HELD_OUT if c != "small")
    assert f"Every other perturbation moves them by at most {other:.2f}." in TEXT
    cost = {t: float(n[t]) - float(f"{_r(t, 'heavy'):.2f}") for t in ("pick_place", "lift")}
    assert f"**Heavy costs pick_place {cost['pick_place']:.2f} but lift only {cost['lift']:.2f}.**" in TEXT
    assert f"on lift and pick_place ({_r('lift', 'weak'):.2f} / {_r('pick_place', 'weak'):.2f})" in TEXT
    assert f"against the measured {small.replace(' /', ' and')}." in TEXT


def test_push_range_and_seed_spread():
    cols = ("nominal",) + HELD_OUT + ("real_fit",)
    rate = [f"{_r('push', c):.2f}" for c in cols]
    sd = [f"{CELLS[f'push/{c}']['success_std']:.2f}" for c in cols]
    assert f"It sits at {min(rate)}–{max(rate)} in every column, and the seed spread (± {min(sd)}–{max(sd)})" in TEXT


def test_real_fit_sentence():
    lift, pp = f"{_r('lift', 'real_fit'):.2f}", f"{_r('pick_place', 'real_fit'):.2f}"
    assert lift == pp
    assert (f"(lift and pick_place {lift}, push {_r('push', 'real_fit'):.2f}, nominal "
            f"{_r('lift', 'nominal'):.2f} / {_r('pick_place', 'nominal'):.2f} / {_r('push', 'nominal'):.2f})") in TEXT


def test_sweep_drifts():
    def worst(name):
        return max((r["ref_drift"] for r in _run(name)["rows"]), key=abs)
    kept = [worst(f"throughput_s{i}.json") for i in (1, 2, 3)]
    assert all(_run(f"throughput_s{i}.json")["stable"] for i in (1, 2, 3))
    a, b, c = (f"{100 * x:+.1f}%".replace("-", "−") for x in kept)
    assert f"The kept sweeps drifted at most {a}, {b} and {c}" in TEXT
    first = [abs(worst(f"discarded_throughput_{s}_unstable.json")) for s in ("s2", "s2b", "s2c")]
    span = f"{100 * min(first):.0f}–{100 * max(first):.0f}%"
    assert f"The first three attempts drifted {span} and are kept" in TEXT
    assert f"the first three throughput attempts drifted {span} until" in TEXT
    later = _run("discarded_throughput_s3_unstable.json")
    assert not later["stable"]
    assert f"One later attempt still drifted {100 * worst('discarded_throughput_s3_unstable.json'):.1f}%".replace("-", "−") in TEXT


def test_budget_sentence_and_fit_spans():
    sus = _run("sustained.json")
    burst = [r["env_steps_per_s"] for i in (1, 2, 3) for r in _run(f"throughput_s{i}.json")["rows"] if r["procs"] == 8]
    assert f"Budget training from {sus['plateau_mean']:,.0f}, not {sum(burst) / len(burst):,.0f}." in TEXT
    per = _run("real2sim_spread.json")["per_episode"]          # kp, dampratio, armature, frictionloss
    kp, fl = [e[0] / 50 for e in per], [e[3] / 0.1 for e in per]    # as multiples of the nominal kp 50 and frictionloss 0.1
    assert (f"covers every per-episode fit (kp {min(kp):.2f}–{max(kp):.2f} ×, "
            f"frictionloss {min(fl):.1f}–{max(fl):.1f} ×;") in TEXT


def test_budget_key_point():
    import statistics as st
    sus = _run("sustained.json")
    burst = [r["env_steps_per_s"] for i in (1, 2, 3) for r in _run(f"throughput_s{i}.json")["rows"] if r["procs"] == 8]
    lo, hi = sus["plateau_band"]
    window = f"{len(sus['rates'])} x {sus['seconds']:.0f} s"
    assert (f"**Budget training from {sus['plateau_mean']:,.0f} env-steps/s, not {st.mean(burst):,.0f}.** Eight processes burst at "
            f"{st.mean(burst):,.0f} ± {st.stdev(burst):,.0f} but settle at {sus['plateau_mean']:,.0f} (band {lo:,.0f}–{hi:,.0f}) over {window};") in TEXT
    assert f"lift task, {sus['seconds']:.0f} s bursts, {len(burst)} sweeps" in TEXT
