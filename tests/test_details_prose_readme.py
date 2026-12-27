"""Numbers that docs/DETAILS.md repeats in prose must match runs/*.json: expert findings, sweep drifts, per-episode fit spans."""
import json
import re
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
    two = {c: f"{_r('lift', c):.2f} / {_r('pick_place', c):.2f}" for c in ("heavy", "small")}
    assert (f"Lift and pick_place drop from {n['lift']} to {two['heavy']} at three times the mass and to {two['small']} "
            "when the cube shrinks.") in TEXT
    other = max(abs(_r(t, c) - _r(t, "nominal")) for t in ("lift", "pick_place")
                for c in HELD_OUT + ("real_fit",) if c not in two)
    assert f"Every other perturbation moves them by at most {other:.2f}." in TEXT
    assert _r("lift", "heavy") < _r("lift", "small") and _r("pick_place", "heavy") < _r("pick_place", "small")
    assert f"on lift and pick_place ({_r('lift', 'weak'):.2f} / {_r('pick_place', 'weak'):.2f})" in TEXT
    assert f"({two['small'].replace(' /', ' and')} since the correction)" in TEXT
    for t in ("push", "lift", "pick_place"):      # the "now" columns of the correction table
        now = [f"{_r(t, c):.2f} ± {CELLS[f'{t}/{c}']['success_std']:.2f}" for c in ("heavy", "small")]
        assert re.search(rf"\| {t} \| [^|]+ \| {now[0]} \| [^|]+ \| {now[1]} \|", TEXT), t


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


def test_held_out_key_point_is_the_eval_physics():
    from so_arm100_sim.dr import EVAL_PHYSICS as E, DRConfig
    cfg = DRConfig()
    noise = E["noisy"]["obs_noise_q"] / cfg.obs_noise_q
    assert round(E["noisy"]["obs_noise_pos"] / cfg.obs_noise_pos, 6) == round(noise, 6)
    assert (f"`heavy` {E['heavy']['cube_mass']}x mass, `weak` kp {E['weak']['kp']}, `small` {1000 * E['small']['cube_size']:.0f} mm, "
            f"`laggy` {E['laggy']['latency']} steps, `noisy` {noise:.0f}x each exceed the training range") in TEXT


def test_sustained_row_process_count():
    sus = _run("sustained.json")
    assert f"| `VecEnv`, {sus['procs']} processes | env-steps/s, sustained | {sus['plateau_mean']:,.0f} (" in TEXT


def _span(lo_hi, digits):
    return "–".join(f"{x:.{digits}f}" for x in lo_hi)


def test_dr_ranges_in_prose_are_the_configs():
    from so_arm100_sim.dr import EVAL_PHYSICS, DRConfig
    d, inf, cen, both = DRConfig(), DRConfig.real_informed(), DRConfig.real_centred(), DRConfig.real_both()
    slip, fit = EVAL_PHYSICS["slippery"]["cube_friction"], EVAL_PHYSICS["real_fit"]
    assert TEXT.count(f"So {slip}x never reaches the contact, and the DR range {_span(d.cube_friction, 1)} only acts above 1.0.") == 1
    assert f"so {slip}x never reaches the contact and DR {_span(d.cube_friction, 1)} only acts above 1.0." in TEXT
    per = _run("real2sim_spread.json")
    fl = [per[p]["frictionloss"] / 0.1 for p in ("p10", "p90")]      # nominal frictionloss 0.1, nominal kp 50
    assert (f"({_span(d.kp, 1)} × 50); frictionloss is {_span(fl, 1)} × the nominal 0.1, "
            f"outside the DR range ({_span(d.frictionloss, 1)} ×)") in TEXT
    assert fl[0] > d.frictionloss[1]
    assert f"(kp {fit['kp']}, frictionloss {fit['frictionloss']}) makes it a held-out cell" in TEXT
    assert f"frictionloss widened to {_span(inf.frictionloss, 1)} ×" in TEXT
    assert f"(kp {_span(cen.kp, 2)} ×, frictionloss {_span(cen.frictionloss, 1)} ×;" in TEXT
    assert f"`real_centred()` (kp {_span(cen.kp, 2)}×) is built from pick-place only" in TEXT
    assert f"(kp {_span(both.kp, 2)} ×, frictionloss {_span(both.frictionloss, 1)} ×;" in TEXT
    weak = EVAL_PHYSICS["weak"]["kp"]
    assert f"the `weak` cell (kp {weak} ×) is inside it" in TEXT and both.kp[0] <= weak <= both.kp[1]
    assert f"below the DR floor ({d.kp[0]} × 50)" in TEXT


def test_episode_ranges_in_prose():
    fit, tr, sp = _run("real2sim_fit.json"), _run("real2sim_transfer.json"), _run("real2sim_spread.json")
    st = _run("real2sim_spread_stacking.json")

    def eps(e):
        assert e == list(range(e[0], e[-1] + 1))
        return f"{e[0]}–{e[-1]}"
    assert f"stages on episodes {eps(fit['train_episodes'])} and scores episodes {eps(fit['heldout_episodes'])} (`runs/real2sim_fit.json`)" in TEXT
    assert f"offsets refit on its episodes {eps(tr['train_episodes'])}," in TEXT
    assert f"scored on episodes {eps(tr['heldout_episodes'])}." in TEXT
    assert f"on each of episodes {eps(sp['episodes'])} alone" in TEXT
    assert f"refits on stacking episodes {eps(st['episodes'])} (" in TEXT
    assert f"train episodes {eps(_run('real2sim_identifiability.json')['train_episodes'])}), increase in train error" in TEXT


def test_env_sizes_and_rates_in_prose():
    from so_arm100_sim import env
    assert f"Control at {env.CONTROL_HZ} Hz over" in TEXT
    assert f"`state` ({env.STATE_DIM}-d, privileged)" in TEXT and f"`proprio` ({env.PROPRIO_DIM}-d)" in TEXT
    assert f"both {len(env.DELTA_SCALE)}-d: `delta`" in TEXT
    assert f"One env step = {env.SUBSTEPS} physics steps" in TEXT


def test_sustained_paragraph_and_drift_corrections():
    sus = _run("sustained.json")
    lo, hi = sus["plateau_band"]
    first = sus["rates"][0]
    assert (f"An {sus['procs']}-process run held for {len(sus['rates'])} × {sus['seconds']:.0f} s (`runs/sustained.json`) gave {first:,.0f} "
            f"in the first window and then settled at **{sus['plateau_mean']:,.0f}** (band {lo:,.0f}–{hi:,.0f}), "
            f"about {100 * (1 - sus['plateau_mean'] / first):.0f}% lower.") in TEXT

    def drift(name):
        return max((r["ref_drift"] for r in _run(name)["rows"]), key=abs)
    assert f"`runs/throughput_s3.json` has {drift('throughput_s3.json'):.4f}".replace("-", "−") in TEXT
    a, b, c = (f"{100 * abs(drift(f'discarded_throughput_{s}_unstable.json')):.1f}%" for s in ("s2", "s2b", "s2c"))
    assert f"the three files give {a}, {b} and {c})" in TEXT


def test_fit_times_and_identifiability_limits():
    fit, idf = _run("real2sim_fit.json"), _run("real2sim_identifiability.json")
    full, sl = _run("real2sim_identifiability_stacking_full.json"), _run("real2sim_identifiability_stacking.json")
    assert f"about {fit['seconds'] / 60:.1f} min on one core) fits" in TEXT
    assert f"(`scripts/real2sim_identifiability.py`, {idf['seconds'] / 60:.0f} min on one core" in TEXT
    assert f"{full['seconds'] / 60:.0f} min on one core → `runs/real2sim_identifiability_stacking_full.json`" in TEXT
    base = fit["heldout_err_deg_midrange_offsets_defaults"]
    assert f"the correct value is {sum(base) / len(base):.3f} (table above)" in TEXT

    def inc(run, kind, par, m):
        return next(p["increase_deg"] for p in run["params"][par][kind] if p["m"] == m)
    worst = max(inc(idf, "profile", p, m) for p in ("frictionloss", "armature") for m in (0.5, 2.0))
    assert f"a factor-2 error in either costs at most {worst:.3f} deg" in TEXT
    near = max(abs(p["increase_deg"]) for p in sl["params"]["damping"]["slice"] if 0.5 <= p["m"] <= 2.0)
    bound = float(TEXT.split("damping moves the error by under ")[1].split()[0])
    assert near < bound <= near + 0.001
