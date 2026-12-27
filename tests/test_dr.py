"""Domain randomisation: applied exactly, restored exactly, and the held-out
physics really is outside the training range."""
import mujoco
import numpy as np
import pytest

from so_arm100_sim import scene
from so_arm100_sim.dr import (DRConfig, EVAL_PHYSICS, NOMINAL_FACTORS, Physics,
                              resolve_physics)
from so_arm100_sim.env import ArmEnv


def test_none_config_samples_nominal():
    f = DRConfig.none().sample(np.random.default_rng(0))
    assert f == NOMINAL_FACTORS


def test_samples_within_ranges():
    cfg = DRConfig()
    rng = np.random.default_rng(1)
    for _ in range(200):
        f = cfg.sample(rng)
        for k in ("cube_mass", "cube_friction", "kp", "damping", "frictionloss", "cube_size"):
            lo, hi = getattr(cfg, k)
            assert lo <= f[k] <= hi, k
        assert cfg.latency[0] <= f["latency"] <= cfg.latency[1]
        assert isinstance(f["latency"], int)


def test_eval_physics_is_held_out():
    """Every non-nominal entry overrides at least one factor to a value the
    default DRConfig can never sample. That is what makes it a transfer test."""
    cfg = DRConfig()
    for name, over in EVAL_PHYSICS.items():
        if name == "nominal":
            assert over == {}
            continue
        outside = False
        for k, v in over.items():
            if k in ("obs_noise_q", "obs_noise_pos"):
                outside |= v > getattr(cfg, k)
            else:
                lo, hi = getattr(cfg, k)
                outside |= not (lo <= v <= hi)
        assert outside, f"{name} is inside the DR range: {over}"


def test_resolve_physics():
    assert resolve_physics(None) == NOMINAL_FACTORS
    assert resolve_physics("heavy")["cube_mass"] == 3.0
    assert resolve_physics({"kp": 0.7})["kp"] == 0.7
    with pytest.raises(KeyError):
        resolve_physics("zero_g")
    with pytest.raises(KeyError):
        resolve_physics({"gravity": 0.0})


def test_apply_and_restore_are_exact():
    m = scene.build_model(3)
    snap = {k: getattr(m, k).copy() for k in
            ("body_mass", "body_inertia", "geom_friction", "geom_size",
             "actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_frictionloss")}
    ph = Physics(m, "red")
    f = DRConfig().sample(np.random.default_rng(3))
    ph.apply(f)
    body, geom = scene.cube_body(m, "red"), scene.cube_geom(m, "red")
    assert np.isclose(m.body_mass[body], scene.CUBE_MASS * f["cube_mass"])
    assert np.isclose(m.geom_friction[geom, 0], snap["geom_friction"][geom, 0] * f["cube_friction"])
    assert np.allclose(m.geom_size[geom], f["cube_size"])
    assert np.allclose(m.actuator_gainprm[:, 0], snap["actuator_gainprm"][:, 0] * f["kp"])
    assert np.allclose(m.actuator_biasprm[:, 1], snap["actuator_biasprm"][:, 1] * f["kp"])
    # the velocity feedback term is untouched on purpose
    assert np.allclose(m.actuator_biasprm[:, 2], snap["actuator_biasprm"][:, 2])
    # other cubes are untouched
    for c in ("green", "blue"):
        assert m.body_mass[scene.cube_body(m, c)] == snap["body_mass"][scene.cube_body(m, c)]
    ph.restore()
    for k, v in snap.items():
        assert np.array_equal(getattr(m, k), v), k


def _compiled(factors):
    """The scene compiled from scratch with the cube already at these factors."""
    spec = scene.build_spec(3)
    g = spec.geom("cube_red_geom")
    g.size = [factors["cube_size"]] * 3
    g.mass = scene.CUBE_MASS * factors["cube_mass"]
    return spec.compile()


@pytest.mark.parametrize("over", [{}, {"cube_size": 0.015}, {"cube_size": 0.009}, {"cube_mass": 3.0},
                                  {"cube_size": 0.010, "cube_mass": 0.5}])
def test_apply_equals_a_fresh_compile(over):
    """Fields MuJoCo derives from size and mass must follow them, not keep the nominal cube's values."""
    f = resolve_physics(over)
    m, ref = scene.build_model(3), _compiled(f)
    Physics(m, "red").apply(f)
    for k in ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0",
              "geom_size", "geom_rbound", "geom_aabb", "bvh_aabb"):
        assert np.allclose(getattr(m, k), getattr(ref, k), rtol=1e-9, atol=1e-15), k


@pytest.mark.parametrize("half", [0.010, scene.CUBE_HALF, 0.015])
def test_jaw_pad_touches_the_face_of_a_resized_cube(half):
    m = scene.build_model(3)
    Physics(m, "red").apply({"cube_size": half})
    d = mujoco.MjData(m)
    d.qpos[scene.arm_qpos_index(m)] = scene.home_qpos(m)
    mujoco.mj_forward(m, d)
    fixed, moving = scene.pad_geoms(m)
    pad, cube = int(fixed[2]), scene.cube_geom(m, "red")
    R = d.geom_xmat[pad].reshape(3, 3).copy()
    k = int(np.argmin(m.geom_size[pad]))                       # the pad's thin axis, turned to the other jaw
    n = R[:, k] * np.sign(R[:, k] @ (d.geom_xpos[moving[2]] - d.geom_xpos[pad]))
    q = scene.cube_qpos_index(m, "red")
    d.qpos[q:q + 3] = d.geom_xpos[pad] + n * (m.geom_size[pad, k] + half - 0.0005)     # 0.5 mm overlap
    mujoco.mju_mat2Quat(d.qpos[q + 3:q + 7], R.reshape(-1))
    mujoco.mj_forward(m, d)
    assert any({c.geom1, c.geom2} == {pad, cube} for c in d.contact)


def test_apply_does_not_compound():
    m = scene.build_model(3)
    ph = Physics(m, "blue")
    for _ in range(5):
        ph.apply({"kp": 2.0})
    assert np.allclose(m.actuator_gainprm[:, 0], 100.0)


def test_damping_factor_is_inert():
    """The vendored model has no passive joint damping, so the `damping` factor multiplies 0.
    dr.py and docs/DETAILS.md say so. If this fails, the factor has become live: change both."""
    m = scene.build_model(3)
    dofs = scene.arm_qvel_index(m)
    assert np.all(m.dof_damping[dofs] == 0.0)
    Physics(m, "red").apply({"damping": 2.0})
    assert np.all(m.dof_damping[dofs] == 0.0)
    assert np.all(m.actuator_biasprm[:, 2] < 0.0)     # where velocity damping comes from


def test_env_with_dr_changes_physics_each_reset():
    env = ArmEnv("lift", seed=0, dr=DRConfig())
    seen = set()
    for _ in range(5):
        env.reset()
        seen.add(round(env.physics.current["kp"], 6))
    assert len(seen) == 5


def test_env_fixed_physics_is_constant():
    env = ArmEnv("lift", seed=0, physics="weak")
    for _ in range(3):
        env.reset()
        assert env.physics.current["kp"] == 0.45
        assert env.physics.latency == 0


def test_kp_affects_tracking():
    """A weaker servo tracks a step command more slowly. Direction check."""
    def settle(phys):
        e = ArmEnv("reach", action_mode="absolute", seed=0, physics=phys)
        e.reset(seed=1)
        q0 = e.arm_qpos()
        tgt = q0.copy()
        tgt[0] += 0.4
        e.step(tgt)
        return abs(e.arm_qpos()[0] - q0[0])
    assert settle("weak") < settle("nominal")


def test_real_informed_covers_refitted_real_servo():
    """Every per-episode real fit (runs/real2sim_spread.json), as a factor of the
    vendored value, can be sampled by DRConfig.real_informed(); the default
    config misses frictionloss."""
    import json
    from pathlib import Path
    spread = json.loads((Path(__file__).parents[1] / "runs/real2sim_spread.json").read_text())
    m = scene.build_model(3)
    kp0 = np.unique(np.round(m.actuator_gainprm[:, 0], 6))
    fl0 = np.unique(np.round(m.dof_frictionloss[scene.arm_qvel_index(m)], 6))
    assert len(kp0) == 1 and len(fl0) == 1
    ip = spread["params"]
    kp = np.array([e[ip.index("kp")] for e in spread["per_episode"]]) / kp0[0]
    fl = np.array([e[ip.index("frictionloss")] for e in spread["per_episode"]]) / fl0[0]
    cfg, default = DRConfig.real_informed(), DRConfig()
    assert cfg.kp[0] <= kp.min() and kp.max() <= cfg.kp[1]
    assert cfg.frictionloss[0] <= fl.min() and fl.max() <= cfg.frictionloss[1]
    assert cfg.frictionloss[0] <= 1.0 <= cfg.frictionloss[1]
    assert fl.max() > default.frictionloss[1]
    for k, v in EVAL_PHYSICS["real_fit"].items():
        lo, hi = getattr(cfg, k)
        assert lo <= v <= hi, k


def test_real_centred_is_the_p10_p90_band_of_the_real_fits():
    """DRConfig.real_centred() is the p10-p90 band of runs/real2sim_spread.json
    as factors of the vendored value (to the 2 significant figures it is
    written with), contains the median, and excludes nominal in both factors."""
    import json
    from pathlib import Path
    spread = json.loads((Path(__file__).parents[1] / "runs/real2sim_spread.json").read_text())
    m = scene.build_model(3)
    nominal = {"kp": float(m.actuator_gainprm[0, 0]),
               "frictionloss": float(m.dof_frictionloss[scene.arm_qvel_index(m)][0])}
    cfg, default = DRConfig.real_centred(), DRConfig()
    for k, tol in (("kp", 0.005), ("frictionloss", 0.05)):
        lo, hi = getattr(cfg, k)
        assert abs(lo - spread["p10"][k] / nominal[k]) < tol, k
        assert abs(hi - spread["p90"][k] / nominal[k]) < tol, k
        assert lo < spread["median"][k] / nominal[k] < hi, k
        assert not lo <= 1.0 <= hi, k
    others = [f for f in default.to_dict() if f not in ("kp", "frictionloss")]
    assert all(getattr(cfg, f) == getattr(default, f) for f in others)


def test_real_both_spans_both_datasets_fits():
    """DRConfig.real_both() runs from the lower p10 to the higher p90 of the per-episode fits on
    both real datasets (runs/real2sim_spread.json pick-place, runs/real2sim_spread_stacking.json),
    as factors of the vendored value, and contains both medians."""
    import json
    from pathlib import Path
    runs = Path(__file__).parents[1] / "runs"
    a = json.loads((runs / "real2sim_spread.json").read_text())
    b = json.loads((runs / "real2sim_spread_stacking.json").read_text())
    m = scene.build_model(3)
    nominal = {"kp": float(m.actuator_gainprm[0, 0]),
               "frictionloss": float(m.dof_frictionloss[scene.arm_qvel_index(m)][0])}
    cfg, default = DRConfig.real_both(), DRConfig()
    for k, tol in (("kp", 0.005), ("frictionloss", 0.05)):
        lo, hi = getattr(cfg, k)
        assert abs(lo - min(a["p10"][k], b["p10"][k]) / nominal[k]) < tol, k
        assert abs(hi - max(a["p90"][k], b["p90"][k]) / nominal[k]) < tol, k
        assert all(lo < s["median"][k] / nominal[k] < hi for s in (a, b)), k
    others = [f for f in default.to_dict() if f not in ("kp", "frictionloss")]
    assert all(getattr(cfg, f) == getattr(default, f) for f in others)


def test_real_centred_lag_is_real_centred_plus_delay_covering_laggy():
    """DRConfig.real_centred_lag() differs from real_centred() only in latency, samples
    every delay 0-4, and puts the `laggy` eval cell (3 steps) inside its range."""
    lag, cen = DRConfig.real_centred_lag().to_dict(), DRConfig.real_centred().to_dict()
    assert {k for k in lag if lag[k] != cen[k]} == {"latency"}
    lo, hi = DRConfig.real_centred_lag().latency
    assert lo <= EVAL_PHYSICS["laggy"]["latency"] <= hi
    rng = np.random.default_rng(0)
    assert {DRConfig.real_centred_lag().sample(rng)["latency"] for _ in range(500)} == {0, 1, 2, 3, 4}
