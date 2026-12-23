"""Scene seeds of the recorder: unchanged by default, apart per task and from evaluation on request."""
import numpy as np

from so_arm100_sim.env import ArmEnv
from so_arm100_sim.evaluate import DEFAULT_SEEDS
from so_arm100_sim.record import scene_seed


def test_default_scenes_are_the_ones_recorded_before():
    assert [scene_seed(2, 0, k) for k in (0, 7)] == [200_000, 200_007]


def test_distinct_scenes_share_nothing_with_each_other_or_with_evaluation():
    attempts = 3 * 100                                   # --max-attempts 3, 100 episodes per task
    per_task = [{scene_seed(1, i, k) for k in range(attempts)} for i in range(9)]
    assert len(set().union(*per_task)) == 9 * attempts
    evaluation = {s * 10_007 + j for s in DEFAULT_SEEDS for j in range(100)}
    assert not set().union(*per_task) & evaluation


def test_evaluation_seed_0_is_the_recording_of_seed_0_and_later_seeds_are_not():
    """The README note: same scenes at seed 0, none from evaluation seed 1 or recording seed 1."""
    attempts = [scene_seed(0, 0, k) for k in range(300)]
    assert attempts[:100] == [0 * 10_007 + j for j in range(100)]
    assert not set(attempts) & {s * 10_007 + j for s in (1, 2, 3, 4, 5) for j in range(100)}
    assert not {scene_seed(1, 0, k) for k in range(300)} & {s * 10_007 + j for s in DEFAULT_SEEDS for j in range(100)}
    recorder, evaluation = (ArmEnv("lift:red", obs_mode="proprio", action_mode=m) for m in ("absolute", "delta"))
    recorder.reset(seed=scene_seed(0, 0, 7))
    evaluation.reset(seed=7)
    assert np.array_equal(recorder.data.qpos, evaluation.data.qpos)
