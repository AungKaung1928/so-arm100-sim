# so-arm100-sim

[![ci](https://github.com/AungKaung1928/so-arm100-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/so-arm100-sim/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)](.github/workflows/ci.yml)

MuJoCo tabletop tasks, a scripted expert, domain randomisation and one evaluation protocol for the [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) 5-DOF arm, CPU only. It is the shared bench under so-arm100-rl, -il and -vla, and fits servo kp and friction to public real-arm SO-100 recordings.

<img src="out/expert_filmstrip.png" width="720" alt="Filmstrip: the scripted expert picks the red cube and places it on the marker, with two distractor cubes on the table">

Scripted expert, 100 episodes × 5 seeds per cell, mean ± sd across seeds:

| task | success rule | steps | expert, nominal | expert, worst held-out cell | held for 1 s, nominal |
|---|---|---|---|---|---|
| `reach` | end effector within 2 cm of a point 3 cm above the cube | 100 | 1.00 ± 0.00 | 1.00 ± 0.00 (all cells) | 0.46 ± 0.01 |
| `push` | cube centre within 2.5 cm (xy) of the marker | 150 | 0.76 ± 0.07 | 0.61 ± 0.02 (`heavy`) | 0.43 ± 0.05 |
| `lift` | cube 5 cm above its resting height **and** both jaws touching it | 150 | 0.93 ± 0.02 | 0.61 ± 0.04 (`heavy`) | 0.92 ± 0.02 |
| `pick_place` | cube within 2.5 cm of the marker, on the table, released | 250 | 0.93 ± 0.01 | 0.58 ± 0.03 (`heavy`) | 0.91 ± 0.01 |

Success means that the rule is true at one control step (20 Hz). Held means that it is still true at every step of the following second while the expert goes on. Reach and push are often lost again; lift and pick_place mostly last. If the arm stops at the first success instead, reach keeps 1.00 and push 0.74 (nominal). Both ways to go on, `heavy` and a learned policy: [held success](docs/DETAILS.md#held-success).

Correction 2026-12-28: `heavy` and `small` measured again. Changing the cube's mass or size left MuJoCo's stored contact fields at the nominal cube's values. Lift on `heavy` was given as 0.90, now 0.61; all old and new values are in [docs/DETAILS.md](docs/DETAILS.md#correction-2026-12-28).

Real2sim: kp fits at 20.9 on one public pick-place dataset and 13.4–14.8 on a second one (menagerie default: 50). Half or double that kp tracks worse on both. The joint zero offsets behind these fits are assumed, not measured: two possible sets were compared with the recorded videos, neither passed the 15 px limit written before the check, so both were fitted. Pick-place gives about the same kp with both, stacking a range. The kp published here before (median 35.7) came from offsets the videos contradict: [correction 2026-12-31](docs/DETAILS.md#correction-2026-12-31). Held-out physics cells, the real2sim fit and its limits: [docs/DETAILS.md](docs/DETAILS.md). Walkthrough: https://aungkaung1928.github.io/projects/so-arm100.html

## Quick start

Linux, Python 3.10+ (Ubuntu: the `python3-venv` package), CPU only.

```bash
git clone <this repo URL>
cd so-arm100-sim
python3 -m venv .venv && . .venv/bin/activate   # first time only
pip install -e ".[dev]"                         # first time only: mujoco, numpy, pytest, pillow
python -m pytest tests                          # 163 passed, 4 skipped (real2sim + lerobot extras), ~45 s; no GL: 3 more skip
```

The expert table was measured with MuJoCo 3.12.0. The install above takes the current release; to repeat the table use `pip install -e ".[dev]" "mujoco==3.12.0"`.

Evaluation seed 0 resets to the scenes of demonstrations recorded with seed 0 (the default of both, without `--dr`): episode j is recording attempt j. To test a policy on scenes it was not trained on, evaluate from seed 1 or record with `--seed 1`.

Measurement commands, demonstration recording and Docker: [docs/DETAILS.md#reproducing](docs/DETAILS.md#reproducing).

## How it works

1. `ArmEnv` / `VecEnv`: four tasks (reach, push, lift, pick_place), one success rule each, forked processes for throughput.
2. `DRConfig` and `EVAL_PHYSICS`: randomisation ranges for training and fixed held-out cells (heavy, slippery, weak, laggy, noisy, small) for evaluation.
3. `ScriptedExpert`: the demonstrator for imitation learning and the reference score every policy is compared with.

## License

MIT, see LICENSE.
