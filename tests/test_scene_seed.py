"""Scene seeds of the recorder: unchanged by default, apart per task and from evaluation on request."""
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
