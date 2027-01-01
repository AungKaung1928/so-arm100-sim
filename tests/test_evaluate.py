import json
import os

import numpy as np
import pytest

from so_arm100_sim.evaluate import evaluate, format_gap_table, run_episode_held, save_json
from so_arm100_sim.expert import ScriptedExpert


class Still:
    def reset(self):
        pass

    def act(self, obs):
        return np.zeros(6)


def test_protocol_shape_and_reproducibility():
    r1 = evaluate(lambda env: Still(), "reach", n_episodes=3, seeds=(0, 1))
    r2 = evaluate(lambda env: Still(), "reach", n_episodes=3, seeds=(0, 1))
    for k in ("task", "physics", "n_episodes", "seeds", "success_rate", "success_std",
              "per_seed", "return_mean", "steps_mean", "so_arm100_sim", "model_commit", "date"):
        assert k in r1
    assert r1["per_seed"] == r2["per_seed"] and r1["return_mean"] == r2["return_mean"]
    assert r1["success_rate"] == 0.0 and len(r1["per_seed"]) == 2


def test_expert_scores_on_reach_and_table_formats(tmp_path):
    r = evaluate(ScriptedExpert, "reach", n_episodes=4, seeds=(0,),
                 env_kwargs={"action_mode": "absolute"})
    assert r["success_rate"] == 1.0
    assert r["first_success_p50"] is not None
    p = save_json(os.path.join(tmp_path, "x", "r.json"), r)
    assert json.load(open(p))["task"] == "reach:red"
    table = format_gap_table({"nominal": r, "heavy": r})
    assert "| heavy |" in table and "+0.000" in table
    assert table.startswith("| physics | success | +- (1 seeds) |")          # the seeds of this run, it always said 5


OLD_KEYS = ("success_rate", "success_std", "per_seed", "return_mean", "steps_mean",
            "first_success_p50", "first_success_p90")


@pytest.mark.parametrize("task", ["reach", "push", "lift", "pick_place"])
def test_hold_option_changes_no_published_number(task):
    kw = dict(n_episodes=1, seeds=(0, 3), env_kwargs={"action_mode": "absolute"})
    plain = evaluate(ScriptedExpert, task, **kw)
    assert not any("held" in k or "hold" in k for k in plain)
    for mode in ("policy", "stop"):
        r = evaluate(ScriptedExpert, task, hold_s=1.0, hold_mode=mode, **kw)
        assert {k: r[k] for k in OLD_KEYS} == {k: plain[k] for k in OLD_KEYS}
        assert all(h <= s for h, s in zip(r["held_per_seed"], r["per_seed"]))


class FakeEnv:
    """The rule is true at the steps in `good` (1 = first step); 10 steps per episode."""
    episode_steps = 10

    def __init__(self, good, action_mode="delta"):
        self.good, self.t, self.actions, self.action_mode = set(good), 0, [], action_mode

    def reset(self, seed):
        self.t = 0

    def step(self, action):
        self.t += 1
        assert self.t < 20, "the episode does not end"
        self.actions.append(float(action[0]))
        return None, 1.0, False, {"success": self.t in self.good}

    def joint_target(self):
        return np.full(6, 7.0)


class One:
    def act(self, obs):
        return np.ones(6)


@pytest.mark.parametrize("good, success, held", [
    (range(3, 6), True, False),            # 3 readings: one short of 1 + 3 further ones
    (range(3, 7), True, True),
    ([3, 4, 6, 7, 8], True, False),        # a break starts the count again
    ([3, 5, 6, 7, 8], True, True),         # lost and won back
    (range(10, 14), True, True),           # begins at the last step, ends after the limit
    (range(11, 15), False, False),         # begins after the limit
    ([2, 11, 12, 13, 14], True, False),
    ([], False, False),
])
def test_held_rule(good, success, held):
    ep = run_episode_held(FakeEnv(good), One(), 0, hold_steps=3)
    assert (ep["success"], ep["held"]) == (success, held)
    end = min(good) if success else 10
    assert ep["steps"] == end and ep["return"] == end


def test_stop_mode_freezes_the_command_after_the_first_success():
    for mode, still in (("delta", 0), ("absolute", 7)):   # no change; the last joint targets
        env = FakeEnv(range(3, 7), mode)
        run_episode_held(env, One(), 0, hold_steps=3, hold_mode="stop")
        assert env.actions == [1, 1, 1, still, still, still]
    with pytest.raises(ValueError):
        evaluate(ScriptedExpert, "reach", hold_s=1.0, hold_mode="freeze")
