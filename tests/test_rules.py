"""The rules every published success rate and reward rests on, each checked on both sides of its limit.
Each test was added for a planted fault that the other tests let through. Expected values are worked out here."""
import mujoco
import numpy as np
import pytest

from so_arm100_sim import evaluate as EV
from so_arm100_sim import scene
from so_arm100_sim.dr import DRConfig
from so_arm100_sim.env import ArmEnv, STATE_LAYOUT

MM = 0.001


def _env(kind, **kw):
    env = ArmEnv(kind, seed=0, **kw)
    env.reset(seed=1)
    return env


def _put_cube(env, xyz):
    i = env._cube_q[env.task.color]
    env.data.qpos[i:i + 3] = xyz
    mujoco.mj_forward(env.model, env.data)


def test_lift_needs_5_cm_and_the_grasp():
    env = _env("lift")
    for half_mm, want in ((-0.5, False), (0.5, True)):
        _put_cube(env, [0.0, -0.2, scene.CUBE_HALF + 0.05 + half_mm * MM])
        assert bool(env._success(True)) is want
        assert not env._success(False)


@pytest.mark.parametrize("kind", ["push", "pick_place"])
def test_cube_must_be_within_2_5_cm_of_the_marker(kind):
    env = _env(kind)
    for r, want in ((0.0245, True), (0.0255, False)):
        x, y, _ = env.target_pos()
        _put_cube(env, [x + 0.6 * r, y - 0.8 * r, scene.CUBE_HALF])
        assert bool(env._success(False)) is want


def test_place_needs_the_cube_down_and_released():
    env = _env("pick_place")
    x, y, _ = env.target_pos()
    _put_cube(env, [x, y, scene.CUBE_HALF])
    assert env._success(False) and not env._success(True)
    _put_cube(env, [x, y, scene.CUBE_HALF + 0.011])
    assert not env._success(False)


def test_reach_needs_the_end_effector_within_2_cm():
    env = _env("reach")
    assert np.allclose(env.target_pos() - env.cube_pos(), [0, 0, 0.03], atol=1e-9)
    for r, want in ((0.0195, True), (0.0205, False)):
        env._target = env.ee_pos() + r * np.array([0.0, 0.6, 0.8])
        assert bool(env._success(False)) is want


def test_one_step_is_50_ms_of_physics_and_a_full_action_1_rad_per_s():
    env = _env("reach")
    t, q = env.data.time, env.joint_target()
    env.step(np.full(6, -1.0))
    assert abs(env.data.time - t - 0.05) < 1e-9
    assert np.allclose(q - env.joint_target(), [0.05] * 5 + [0.10])          # the jaw moves twice as fast


def test_reset_varies_the_start_over_the_whole_box():
    env = ArmEnv("lift", seed=0)
    xy, yaw, q = [], [], []
    for s in range(300):
        env.reset(seed=s)
        xy.append(env.cube_pos()[:2])
        yaw.append(env.cube_yaw())
        q.append(env.arm_qpos() - env._home)
    for v, lo, hi in ((np.array(xy)[:, 0], -0.10, 0.10), (np.array(xy)[:, 1], -0.26, -0.16),
                      (np.array(yaw), -np.pi / 4, np.pi / 4), (np.array(q)[:, 0], -0.02, 0.02)):
        w = 0.05 * (hi - lo)
        assert lo - 1e-9 <= v.min() < lo + w and hi - w < v.max() <= hi + 1e-9


def test_observation_noise_has_the_stated_size_on_joints_cube_and_target():
    env = _env("push", physics={"obs_noise_q": 0.015, "obs_noise_pos": 0.009})
    s = np.array([env.observe()["state"] for _ in range(2000)])
    for part, sd, truth in (("qpos", 0.015, env.arm_qpos()), ("cube_pos", 0.009, env.cube_pos()),
                            ("target_pos", 0.009, env.target_pos())):
        err = s[:, STATE_LAYOUT[part]] - truth
        assert np.allclose(err.std(axis=0), sd, rtol=0.1), part
        assert np.all(np.abs(err.mean(axis=0)) < 0.1 * sd), part


def test_every_dr_factor_varies_over_its_whole_range():
    cfg, rng = DRConfig(), np.random.default_rng(0)
    draws = [cfg.sample(rng) for _ in range(500)]
    for k in ("cube_mass", "cube_friction", "kp", "damping", "frictionloss", "cube_size", "latency"):
        v, (lo, hi) = [d[k] for d in draws], getattr(cfg, k)
        assert min(v) < lo + 0.05 * (hi - lo) and max(v) > hi - 0.05 * (hi - lo), k


def test_frictionloss_factor_reaches_the_arm_joints():
    dofs = scene.arm_qvel_index(scene.build_model(3))
    nominal, real = (_env("lift", physics=p).model.dof_frictionloss[dofs] for p in ("nominal", "real_fit"))
    assert np.all(nominal > 0) and np.allclose(real, 2.5 * nominal)


def test_reward_terms_of_each_task():
    """Weights written out as numbers, on a state set by hand."""
    a = np.full(6, 0.5)                                  # previous action 0: mean squared change 0.25
    for kind in ("reach", "push", "lift", "pick_place"):
        env = _env(kind)
        x, y, _ = env.target_pos()
        _put_cube(env, [x + 0.03, y + 0.04, scene.CUBE_HALF + 0.02])          # 5 cm off the marker, 2 of 5 cm up
        d_ec = np.linalg.norm(env.ee_pos() - env.cube_pos())
        for g in (False, True):
            want = {"reach": {"dist": -np.linalg.norm(env.ee_pos() - env.target_pos())},
                    "push": {"reach": -0.5 * d_ec, "goal": -0.05},
                    "lift": {"reach": -0.5 * d_ec, "grasp": 0.25 * g, "height": 2.0 * 0.4 * g},
                    "pick_place": {"reach": -0.5 * d_ec, "grasp": 0.25 * g, "goal": -0.05}}[kind]
            want.update(action_rate=-0.01 * 0.25, success=1.0)
            got = env._reward_terms(a, g, True)
            assert got.keys() == want.keys()
            for k in want:
                assert got[k] == pytest.approx(want[k], abs=1e-9), (kind, k, g)


def test_evaluate_uses_the_stated_scenes_physics_and_statistics(monkeypatch):
    """Two seeds of four episodes with known outcomes; success holds at step 1 only, the episode ends at step 2."""
    wins = {10_007: 1, 10_008: 1, 10_009: 1, 10_010: 0, 20_014: 1, 20_015: 0, 20_016: 0, 20_017: 0}
    made, scenes = [], []

    class Env:
        def __init__(self, task, **kw):
            made.append(kw)

        def reset(self, seed):
            scenes.append(seed)
            self.t = 0

        def step(self, action):
            self.t += 1
            win = bool(wins[scenes[-1]])
            return None, 1.0, self.t == 2, {"success": win and self.t == 1, "success_ever": win}

        def close(self):
            pass

    class Policy:
        def act(self, obs):
            return None

    monkeypatch.setattr(EV, "ArmEnv", Env)
    r = EV.evaluate(lambda env: Policy(), "lift", n_episodes=4, seeds=(1, 2), physics="heavy")
    assert scenes == list(wins)
    assert [kw["physics"] for kw in made] == ["heavy", "heavy"]
    assert r["per_seed"] == [0.75, 0.25] and r["success_rate"] == 0.5
    assert r["success_std"] == pytest.approx(0.5 / np.sqrt(2))                # sample sd of 0.75 and 0.25
    assert r["return_mean"] == 2.0 and r["steps_mean"] == 2.0 and r["first_success_p50"] == 1.0
