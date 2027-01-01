# so-arm100-sim: full write-up

The short version is the [README](../README.md). The tests in `tests/test_*_readme.py` check the numbers here against the code and `runs/*.json`.

## At a glance

The scripted expert placing the red cube on the marker with the other two cubes as distractors (`out/expert_filmstrip.png`):

![expert filmstrip](../out/expert_filmstrip.png)

Four tasks, one success rule each, and what the scripted expert scores on them (100 episodes x 5 seeds, mean ± sd across seeds):

| task | success rule | steps | expert, nominal | expert, worst held-out cell | held for 1 s, nominal |
|---|---|---|---|---|---|
| `reach` | end effector within 2 cm of a point 3 cm above the cube | 100 | 1.00 ± 0.00 | 1.00 ± 0.00 (all cells) | 0.46 ± 0.01 |
| `push` | cube centre within 2.5 cm (xy) of the marker | 150 | 0.76 ± 0.07 | 0.61 ± 0.02 (`heavy`) | 0.43 ± 0.05 |
| `lift` | cube 5 cm above its resting height **and** both jaws touching it | 150 | 0.93 ± 0.02 | 0.61 ± 0.04 (`heavy`) | 0.92 ± 0.02 |
| `pick_place` | cube within 2.5 cm of the marker, on the table, released | 250 | 0.93 ± 0.01 | 0.58 ± 0.03 (`heavy`) | 0.91 ± 0.01 |

This repository is the shared floor under three policy projects. Everything a learned policy is later measured against is defined once, here: the success criteria, the held-out physics, the seeds, the expert's own numbers.

```mermaid
flowchart LR
    B["so-arm100-sim<br/>ArmEnv · VecEnv · DRConfig · EVAL_PHYSICS<br/>ScriptedExpert · evaluate · instructions<br/>166 tests"]
    RL["so-arm100-rl<br/>PPO, reach → push → lift curriculum<br/>with and without DR"]
    IL["so-arm100-il<br/>BC → DAgger → ACT<br/>from scripted demonstrations"]
    VLA["so-arm100-vla<br/>language-conditioned<br/>multitask policy"]
    B -- "ArmEnv, VecEnv, DRConfig,<br/>EVAL_PHYSICS, evaluate" --> RL
    B -- "ScriptedExpert, LeRobotRecorder,<br/>evaluate" --> IL
    B -- "all of the above<br/>+ instructions" --> VLA
```

### Results

| method | metric | value | condition |
|---|---|---|---|
| scripted expert | success, `lift` | 0.93 ± 0.02 | nominal, 100 ep x 5 seeds |
| scripted expert | success, `lift` | 0.61 ± 0.04 | `heavy` cube (3x mass) |
| scripted expert | success, `lift` | 0.70 ± 0.05 | `small` cube (9 mm half-extent) |
| scripted expert | success, `pick_place` | 0.93 ± 0.01 | nominal |
| scripted expert | success, `pick_place` | 0.58 ± 0.03 | `heavy` cube |
| scripted expert | success, `pick_place` | 0.69 ± 0.05 | `small` cube |
| scripted expert | success, `push` | 0.61 – 0.76 | every column, ± 0.02 – 0.07 seed spread |
| `VecEnv`, 1 process | env-steps/s | 1,954 ± 49 | lift task, 15 s bursts, 3 sweeps |
| `VecEnv`, 8 processes | env-steps/s | 7,302 ± 569 | 15 s bursts, 47% efficiency |
| `VecEnv`, 8 processes | env-steps/s, sustained | 5,361 (5,257 – 5,465) | 12 x 15 s, about 28% below its first window |
| Docker image | tests inside | 139 passed, 7 skipped | 453 MB, built 2026-12-29 |

### Key points

- **The heavy and the small cube are the expert's real failures.** Lift and pick_place drop from 0.93 to 0.61 / 0.58 at three times the mass and to 0.70 / 0.69 when the cube half-extent shrinks to 9 mm; every other perturbation moves them by at most 0.04. Until 2026-12-28 `heavy` looked nearly harmless ([correction](#correction-2026-12-28)).
- **Push is limited by the scripted push itself.** It sits at 0.61–0.76 in every column and the seed spread (± 0.02–0.07) is wide; only `heavy` (0.61) leaves the nominal cell's spread.
- **Every held-out cell is outside the DR range.** `heavy` 3.0x mass, `weak` kp 0.45, `small` 9 mm, `laggy` 3 steps, `noisy` 3x each exceed the training range in at least one factor and `test_dr.py` asserts it, which is what makes a success rate under `EVAL_PHYSICS` a transfer claim.
- **Budget training from 5,361 env-steps/s, not 7,302.** Eight processes burst at 7,302 ± 569 but settle at 5,361 (band 5,257–5,465) over 12 x 15 s; the first three throughput attempts drifted 24–58% until a 10 s warm-up fixed the low starting clock.
- **The `slippery` column is inert, and so is half the friction range.** Nominal and slippery are bit-identical in every table: MuJoCo gives a contact the larger friction of its two geoms and the fingers and floor stay at 1.0, so 0.3x never reaches the contact and DR 0.5–1.5 only acts above 1.0.

<details><summary><b>What is in the box</b></summary>

| project | trains | consumes from here |
|---|---|---|
| [`so-arm100-rl`](https://github.com/AungKaung1928/so-arm100-rl) | PPO, reach → push → lift curriculum, with and without DR | `ArmEnv`, `VecEnv`, `DRConfig`, `EVAL_PHYSICS`, `evaluate` |
| [`so-arm100-il`](https://github.com/AungKaung1928/so-arm100-il) | BC → DAgger → ACT from scripted demonstrations | `ScriptedExpert`, `LeRobotRecorder`, `evaluate` |
| [`so-arm100-vla`](https://github.com/AungKaung1928/so-arm100-vla) | a language-conditioned multitask policy | all of the above plus `instructions` |

**Status: code complete, tests green, reference numbers measured.**
Every number in this README comes from the named script's JSON in `runs/`, never
typed in by hand.

<p>
<img src="../out/camera_front.png" width="320" alt="front camera"> <img src="../out/camera_top.png" width="320" alt="top camera">
</p>

```
so_arm100_sim/
  assets/trs_so_arm100/   the Menagerie arm, vendored byte-for-byte (Apache-2.0)
  scene.py                the tabletop: floor, 3 cubes, target marker, 3 cameras, ee site
  env.py                  ArmEnv: 4 tasks, 2 observation modes, 2 action modes
  dr.py                   DRConfig (training ranges) and EVAL_PHYSICS (held-out shifts)
  ik.py                   damped least-squares IK on the end-effector site
  expert.py               ScriptedExpert: IK waypoints for every task
  vec_env.py              N envs in N forked processes
  evaluate.py             the protocol: 100 episodes x 5 seeds per cell, JSON with provenance
  instructions.py         language templates with train / held-out splits
  datasets.py, record.py  LeRobotDataset v3 writer and the demo recorder (optional extra)
  smolvla_export.py       same demos in the smolvla_base layout: cameras camera1-3, SO-100 units (zero-shot only)
  render.py, gym_adapter.py
scripts/                  expert_success, bench_throughput, record_dataset, view_scene
tools/                    probe_model (measured frames), reach_map (where top-down IK works)
tests/                    166 tests; the expert's success gates are among them
```

The arm description is not edited. Everything the tasks need on top of it is
attached in Python through `mujoco.MjSpec`, and `test_scene.py` hashes the
vendored XML so an accidental edit fails CI.

</details>

<details><summary><b>The tasks: success rules, observations, actions</b></summary>

Four tasks, one cube colour each (`red`, `green`, `blue`), optionally with the
other two cubes on the table as distractors. Control at 20 Hz over the model's
2 ms physics step.

| task | success | steps |
|---|---|---|
| `reach` | end effector within 2 cm of a point 3 cm above the cube | 100 |
| `push` | cube centre within 2.5 cm (xy) of the marker | 150 |
| `lift` | cube 5 cm above its resting height **and** both jaws touching it | 150 |
| `pick_place` | cube within 2.5 cm of the marker, on the table, released | 250 |

"Both jaws touching" is there because a cube flung upward otherwise counts
as lifted. Episodes terminate on success; `info` carries `terminated` and
`truncated` separately because a value bootstrap has to tell them apart.

Two observation layouts, chosen at construction:

- `state` (25-d, privileged): joint angles and velocities, end-effector
  position, active cube position, cube minus end effector, target position,
  jaw gap. For state-based RL.
- `proprio` (15-d): joint angles and velocities, end-effector position. What
  the real arm knows about itself. Objects come from the image. For image
  policies.

Two action conventions, both 6-d: `delta` in [-1, 1] added to the previous
joint target (a zero action holds still), or `absolute` joint targets in
radians, which is what a recorded dataset stores and what the real arm takes.

</details>

<details><summary><b>Domain randomisation and the held-out physics</b></summary>

`DRConfig` is what a training run samples at every reset. `EVAL_PHYSICS` is
a fixed set of shifts a trained policy is evaluated on, and every one of
them is **outside** the DR range in at least one factor -- `test_dr.py`
asserts it. That is what makes a success rate under `EVAL_PHYSICS` a transfer
claim and not an interpolation claim.

| factor | DR range (x nominal) | held-out cell |
|---|---|---|
| cube mass | 0.5 – 2.0 | `heavy` 3.0 |
| cube sliding friction | 0.5 – 1.5 (only > 1.0 acts, see below) | `slippery` 0.3 (inert, see below) |
| servo gain kp | 0.6 – 1.4 | `weak` 0.45 |
| joint damping / frictionloss | 0.5 – 2.0 (damping inert, see below) | `real_fit`: frictionloss 2.5 with kp 0.78 (stated factors from the real2sim fit, not a measured servo, see Real2sim) |
| cube half-extent | 10 – 15 mm | `small` 9 mm |
| action latency | 0 – 2 steps | `laggy` 3 |
| observation noise (rad, m) | 0.005, 0.003 | `noisy` 3x |

`kp` scales the position actuator's gain and position bias together and
leaves the velocity bias alone, so a weaker motor is also a more damped one,
which is what a weaker motor does.

The joint damping factor is inert: the vendored model's passive joint damping
is 0, so any multiple of it is 0. All velocity damping comes from that
actuator velocity term, which no factor changes. The factor is still drawn, so
the random sequence and every number built on it stay the same.

</details>

<details><summary><b>The scripted expert and its measured success</b></summary>

IK waypoints per task, rate limited to 0.05 rad per step so the actions are
smooth enough to learn from. It reads the cube's true pose from the
simulator -- that is the privileged information a learned policy has to
recover from the image, and it is why the expert is a demonstrator and a
reference, not a controller a real robot would run.

Two things it had to do that a first draft did not:

- **Resolve the 180-degree grasp ambiguity.** A parallel jaw closing along
  yaw θ is the same grasp as θ + π, but only one branch may be inside the
  wrist-roll limit from where the arm is. Both are solved, the better one
  wins, and the branch is held for the episode so the wrist does not flip
  mid-approach.
- **Close the loop on the end effector.** The position actuators are plain
  PD with no gravity compensation; the arm settles 1–2 cm from the pose IK
  asked for, more under a weakened `kp`. The expert integrates the Cartesian
  error near the waypoint and shifts its IK target by it, with anti-windup.
  Without this the descending open jaw landed on the cube and pushed it away
  instead of straddling it.

One defect the tests caught before any policy did: the action-latency
buffer held one entry too many, so every command reached the servos a step
late even at zero latency. `test_kp_affects_tracking` failed because a step
command produced no motion inside the step that issued it. The expert had
been succeeding through it.

Where a top-down grasp is reachable at all is narrower than where the
fingertip can go (`tools/reach_map.py`), and that map, not the arm's reach,
is what set the spawn box and the lift height.

### Expert success, 100 episodes x 5 seeds per cell

`python scripts/expert_success.py` → `runs/expert_success.json`; the `real_fit` column:
`--physics real_fit --tag realfit` → `runs/expert_success_realfit.json` (added 2026-11-20, same env and expert code)

| task | nominal | heavy | slippery | weak | laggy | noisy | small | real_fit |
|---|---|---|---|---|---|---|---|---|
| reach | 1.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| push | 0.76 ± 0.07 | 0.61 ± 0.02 | 0.76 ± 0.07 | 0.74 ± 0.05 | 0.74 ± 0.05 | 0.76 ± 0.07 | 0.72 ± 0.07 | 0.75 ± 0.05 |
| lift | 0.93 ± 0.02 | 0.61 ± 0.04 | 0.93 ± 0.02 | 0.97 ± 0.02 | 0.92 ± 0.03 | 0.93 ± 0.02 | 0.70 ± 0.05 | 0.97 ± 0.01 |
| pick_place | 0.93 ± 0.01 | 0.58 ± 0.03 | 0.93 ± 0.01 | 0.96 ± 0.01 | 0.90 ± 0.04 | 0.93 ± 0.01 | 0.69 ± 0.05 | 0.97 ± 0.01 |

Mean ± standard deviation of the per-seed success rate across the 5 seeds.

What the table says:

- **The heavy cube is the expert's worst case, the small one the next.** Lift and pick_place
  drop from 0.93 to 0.61 / 0.58 at three times the mass
  and to 0.70 / 0.69 when the cube shrinks. Every other perturbation
  moves them by at most 0.04. Lift on `heavy` fails because the fixed
  fingertip lands on the cube during the descent ([diagnosis](#why-the-heavy-lift-fails)).
- **Push is limited by the scripted push itself.** It sits at 0.61–0.76 in every
  column, and the seed spread (± 0.02–0.07) covers every column's difference
  from nominal except `heavy`.
- **Weak actuators score slightly higher** on lift and pick_place (0.97 /
  0.96). The slower approach knocks the cube less.
- **The `slippery` column is inert, and so is half the friction range.**
  Nominal and slippery are bit-identical here and in every downstream table
  (RL and imitation). `dr.py` scales the cube geom's sliding friction, but
  MuJoCo gives a contact the larger friction of its two geoms, and the
  fingers and floor stay at 1.0. So 0.3x never reaches the contact, and the
  DR range 0.5–1.5 only acts above 1.0. Found while writing up the
  imitation results; the column is kept as measured. Fixing it (scale the
  finger and floor friction too, or give the cube a higher contact
  `priority`) changes the bench and would be versioned as a new experiment.

### Held success

Success in every other table is a moment: the task's rule was true at one control step (20 Hz), and the episode ends there.
Held success asks whether it lasts: the rule is true at one step and at each of the next 20 steps (1.0 s). The stretch must
begin within the step limit and may end after it. A success that is lost and won back within the limit still counts if the
new stretch lasts. The definition was fixed before these runs. Two ways to go on after
the first success:

- **policy goes on**: the policy is not told that it succeeded.
- **arm stops**: the joint targets stay where they are from the first success on.

100 episodes x 5 seeds per cell, mean ± standard deviation across the seeds, measured on 2026-12-31:

| who | task | cube | success | held, policy goes on | held, arm stops | MuJoCo | torch |
|---|---|---|---|---|---|---|---|
| expert | reach | nominal | 1.000 ± 0.000 | 0.462 ± 0.013 | 0.998 ± 0.004 | 3.12.0 | not used |
| expert | push | nominal | 0.758 ± 0.071 | 0.426 ± 0.054 | 0.744 ± 0.076 | 3.12.0 | not used |
| expert | lift | nominal | 0.934 ± 0.015 | 0.918 ± 0.018 | 0.924 ± 0.011 | 3.12.0 | not used |
| expert | pick_place | nominal | 0.926 ± 0.009 | 0.912 ± 0.011 | 0.908 ± 0.013 | 3.12.0 | not used |
| expert | reach | heavy | 0.996 ± 0.005 | 0.524 ± 0.029 | 0.990 ± 0.012 | 3.12.0 | not used |
| expert | push | heavy | 0.606 ± 0.017 | 0.398 ± 0.047 | 0.588 ± 0.040 | 3.12.0 | not used |
| expert | lift | heavy | 0.610 ± 0.041 | 0.600 ± 0.046 | 0.606 ± 0.046 | 3.12.0 | not used |
| expert | pick_place | heavy | 0.582 ± 0.028 | 0.560 ± 0.026 | 0.574 ± 0.026 | 3.12.0 | not used |
| RL lift policy | lift | nominal | 0.998 ± 0.004 | 0.998 ± 0.004 | 0.942 ± 0.020 | 3.13.0 | 2.11.0 |
| RL lift policy | lift | heavy | 0.986 ± 0.005 | 0.974 ± 0.009 | 0.898 ± 0.034 | 3.13.0 | 2.11.0 |

- **Reach and push are reached, but often not kept.** With the expert going on, 0.46 of the nominal reach episodes and 0.43 of
  the nominal push episodes are held, against 1.00 and 0.76 successes. With the arm stopped it is 1.00 and 0.74. The `heavy`
  cube gives the same picture: 0.52 and 0.40 going on, 0.99 and 0.59 stopped, against 1.00 and 0.61 successes. Why the expert
  loses them was not tested.
- **Lift and pick_place last.** In all eight of their expert numbers, at least 96 % of the successes are held.
- **The RL policy keeps its lift while it runs.** With the arm stopped, 94 % (nominal) and 91 % (`heavy`) of the successes last.
- Not run: all other physics cells.

The success column repeats the published runs exactly, seed by seed. A second script with its own success rule counted
every cell again: same held rate in every seed, and for the expert the same result in every episode.

The RL policy is `lift_scr_nominal` of so-arm100-rl. Its published numbers come from MuJoCo 3.13.0 and torch 2.11.0. With
3.12.0 and torch 2.14.0 its success rates are the same, but its mean return is not (8.443 becomes 8.439 on `heavy`), and one
held rate changes from 0.974 to 0.976. So the RL rows were run with the versions of its published numbers.

```
python scripts/expert_success.py --physics nominal heavy --hold-s 1.0 --tag held --jobs 3
python scripts/expert_success.py --physics nominal heavy --hold-s 1.0 --hold-mode stop --tag held_stop --jobs 3
```

These commands give the expert rows. The RL rows come from a script outside this repository that passes the policy to
`evaluate(policy_factory, "lift:red", physics=..., hold_s=1.0, hold_mode=...)`.

Run files: `runs/expert_success_held.json`, `runs/expert_success_held_stop.json`, `runs/rl_lift_held.json`.

### Why the heavy lift fails

The grasp is already lost before the lift starts. The expert puts the point between the jaws over the cube's centre, but the fixed
finger's lowest pad is only 7.9 mm from that point and the cube's half width is 12.5 mm. The finger comes down on
top of the cube and presses it into the table. In the three failures traced step by step the cube then tilts or is pushed away, and the jaw closes on a tilted cube or on nothing.

Measured on `heavy`, the first 40 episodes of seeds 0-4 (`scripts/heavy_lift_diagnosis.py`, `runs/heavy_lift_diagnosis.json`,
MuJoCo 3.12.0). "On the cube" means more than 5 N of vertical force from the gripper during the descent:

| expert | lifted | finger on the cube | not on the cube |
|---|---|---|---|
| as published | 127 of 200 | 92 of 165 | 35 of 35 |
| descends 4 mm further out on the fixed-finger side | 191 of 200 | 86 of 95 | 105 of 105 |

- All 73 failures have the finger on the cube first. The median force is 40 N; the cube weighs 0.6 N.
- 3 of the 73 end with the cube still held, too low. None runs out of time while rising.
- The nominal cube is hit just as often (17 of 20 episodes, seed 10), and 15 of those 17 still succeed.
  Why the lighter cube survives the hit more often was not measured.
- The shifted descent is a test of the cause. The bench's expert and every published number stay as they are.
- The table contact is soft: the finger presses the heavy cube up to 6.7 mm into the table. A real table would not
  give way like that, so do not read this as a prediction for a real arm.
- `pick_place` uses the same descent, but only `lift` was diagnosed.

### Correction 2026-12-28

`Physics.apply` in `dr.py` writes the cube's mass and size into the compiled model. MuJoCo derives more fields
from them at compile time, and those kept the nominal cube's values: the inverse weights that scale contact
softness, and the bounding volumes that decide which contacts are looked for. With a 15 mm cube a jaw pad sank
2.5 mm into it before the first contact. `apply` now refreshes them, and `test_dr.py` compares the result with a
model compiled from scratch.

| task | `heavy` before | `heavy` now | `small` before | `small` now |
|---|---|---|---|---|
| push | 0.79 ± 0.07 | 0.61 ± 0.02 | 0.73 ± 0.06 | 0.72 ± 0.07 |
| lift | 0.90 ± 0.02 | 0.61 ± 0.04 | 0.73 ± 0.05 | 0.70 ± 0.05 |
| pick_place | 0.85 ± 0.02 | 0.58 ± 0.03 | 0.72 ± 0.05 | 0.69 ± 0.05 |

Reach stays at 1.00 in both cells (`heavy` 0.996). Same seeds, episodes and MuJoCo 3.12.0; the nominal and all other columns came out identical
seed by seed. The main finding changes: the heavy cube, not the small one, is the expert's worst case.
Training runs with a randomised cube before this date used the old fields.

The development readings (30 episodes, one seed) set the test gates in
`tests/test_expert.py`. They overstated the small object: 0.87 lift and
0.80 pick_place, against the measured 0.73 and 0.72 of that time (0.70 and 0.69 since the correction). The seed spread above
is why one seed at 30 episodes is not a reference. The gates only run on the
nominal task and still sit below the measured values.

</details>

<details><summary><b>Throughput</b></summary>

`nice -n 10 python scripts/bench_throughput.py --tag sN` → `runs/throughput_sN.json`

One env step = 25 physics steps + `mj_forward` + observation and reward.
Bare `mj_step` on this model measured 18 µs single-process during
development, i.e. about 2,200 env-steps/s per process before any Python
overhead.

Lift task, laptop CPU under WSL2 capped at 8 threads, on mains power, Windows
"Balanced" power plan, a browser open. Mean ± sd over three stable sweeps
(`runs/throughput_s1/s2/s3.json`):

| processes | env-steps/s | efficiency |
|---|---|---|
| 1 | 1,954 ± 49 | 100% |
| 2 | 3,691 ± 34 | 94% |
| 4 | 5,918 ± 358 | 76% |
| 8 | 7,302 ± 569 | 47% |

Each sweep brackets every row with a single-process reference and marks the
JSON `stable: false` if the reference drifts more than 10% or trends
monotonically. The kept sweeps drifted at most +6.9%, +3.5% and −7.6% (corrected 2026-12-24: the third read +7.6%; `runs/throughput_s3.json` has −0.0756).

**Warm-up protocol.** The first three attempts drifted 24–58% and are kept
as `runs/discarded_throughput_*_unstable.json` (corrected 2026-12-24: this and Key points said 25–58%; the three files give 25.0%, 58.0% and 24.4%). The cause was the power plan:
on "Balanced" the CPU starts at a low clock, so the first reference read low
and every later row looked faster. A 10 s, 8-process warm-up before the sweep,
started once the load average was below 0.5, fixed it. One later attempt still
drifted −15.9% and was discarded as well.

**Sustained rate is lower.** The sweep rows are 15 s bursts. An 8-process run
held for 12 × 15 s (`runs/sustained.json`) gave 7,432 in the first window and
then settled at **5,361** (band 5,257–5,465), about 28% lower. WSL2 cannot read the CPU
temperature, so thermal or power throttling is the likely cause but is not
measured. Budget training from 5,361, not 7,302.

</details>

<details><summary><b>Real2sim: fitting the sim arm to a real SO-100</b></summary>

### Correction 2026-12-31

The zero offsets of Pitch, Elbow and Wrist_Pitch were chosen by the smallest tracking error only. Nothing checked the
arm pose they give. The videos of both datasets (tag v2.1) contradict it: at the grasp the fingers point steeply down, and the
published offsets put them nearly level, 8 deg (pick-place) and 6 deg (stacking) below the horizontal.

So the order was turned around: offsets and joint directions from the videos first, then the servo fit. The rules were
committed before the frames were read ([ZERO_OFFSETS_PLAN.md](ZERO_OFFSETS_PLAN.md)).

**Offsets.** Two sets were tested on 81 grasps (36 pick-place, 45 stacking). For each set, forward kinematics gives the
grasp point, and one map per dataset has to bring it onto the cube in the first frame (`scripts/zero_offsets_video.py`,
`runs/zero_offsets_video.json`).

| zero offsets (Pitch, Elbow, Wrist_Pitch), deg | pick-place, rms px | stacking, rms px | without the two wrong picks, rms px |
|---|---|---|---|
| `middle` of the joint range (-90, 85, 0) | 33.9 | 18.2 | 6.8 and 5.5 |
| start pose = `rest` keyframe (-103.6, 103.4, -4.9) | 33.4 | 20.7 | 11.2 and 13.9 |

The limit was 15 px, so by the rule **neither set passed**, and the fit below is reported for both. The last column was
added after the run: in two episodes (pick-place 48, stacking 54) the frames show that the script took the wrong grasp or
the wrong cube. Without them `middle` is closer in both datasets, by 2.5–5.5 and 5.9–9.5 px (95 % intervals). It is
the likely set, not a proven one.

**Joint directions.** Rotation and Wrist_Roll turn the other way than assumed here before (-1, not +1). This passed its
rule with both sets. It moves kp by at most 0.42 in the four fits.

**The servo with these offsets** (`runs/zero_offsets_fit.json`; fitted on episodes 0–9 until converged, held-out error on
the last 10 episodes, single refits on episodes 10–29):

| dataset, offsets | kp | frictionloss | held-out error (deg) | single episodes, kp p10–p90 | kp at 0.5× (deg) | kp at 2× (deg) |
|---|---|---|---|---|---|---|
| pick-place, `middle` | 20.9 | 0.16 | 0.312 | 19.7–23.3 | +0.130 (0.111 to 0.148) | +0.077 (0.061 to 0.094) |
| pick-place, `rest` | 20.9 | 0.16 | 0.332 | 19.3–23.2 | +0.111 (0.095 to 0.127) | +0.087 (0.056 to 0.118) |
| stacking, `middle` | 14.8 | 0.14 | 0.352 | 13.4–17.6 | +0.321 (0.261 to 0.382) | +0.074 (0.041 to 0.107) |
| stacking, `rest` | 13.4 | 0.12 | 0.381 | 12.8–16.5 | +0.276 (0.218 to 0.334) | +0.069 (0.037 to 0.100) |

**Corrected again the same evening:** the pick-place, `rest` fit had stopped too early. This page gave kp 20.2 for it,
with a train error of 0.290 deg. Restarts from four other points all end lower, at 0.283–0.284 deg, with kp
20.3–21.6; the best one is in the table. The other three fits moved by less than 0.1 in
kp when they were restarted, but only from their own end point, which is a weaker check. The profiles in the run file agree with
all four fits in the table: with any one parameter held elsewhere and the rest refitted, no error came out more than
0.0001 deg lower. For the early `rest` fit one did.

The spread and the two kp columns of that row were computed again from the better fit, and the four fits with the old joint
directions were restarted. Two of them had stopped early. Pick-place, `rest` went from kp 23.4 to 21.4 (train error 0.299
to 0.282 deg); because of it this page said that the directions move kp by 2.5. Pick-place, `middle` went from 20.4 to 21.0
with almost the same train error (0.2619 to 0.2615 deg). The two stacking fits moved by less than 0.1 in kp.

The last two columns are the increase in train error when kp is held there and the other four parameters are refitted,
with paired 95 % intervals. All eight are above 0, so by the rule set before the run kp is identified for given offsets,
within a factor of 2: 20.9 for pick-place and 13.4–14.8 for stacking. The menagerie value is 50.

- The tracking error is higher than with the published offsets (0.294 and 0.319 deg), which give a pose the videos
  contradict. Part of the gap may come from clipping: the recorded range has to stay inside the sim's joint limits, which
  moves Pitch by up to 3.2 deg (`rest`) and Wrist_Pitch by up to 3.5 deg (`middle`).
- The two datasets still give different kp. One dataset's kp is not the SO-100's kp.
- kp is 0.27–0.42× nominal here, below the DR floor of 0.6×. frictionloss is 1.2–1.6× nominal, inside the default DR
  range. The published fit said the opposite for pick-place (kp inside, frictionloss outside).
- By the same rule frictionloss and armature are identified within a factor of 2 in all four fits. Pick-place also fixes the
  passive damping (1.65), but not dampratio: half or double changes the error by at most 0.0006 deg. In stacking neither is
  well fixed: half of dampratio (0.44–0.51) or of the damping (0.51–0.57) costs at most 0.0015 deg.
- A single episode leaves kp soft. With `middle`, another optimiser from another start ended at a slightly higher error (by
  up to 0.014 deg) with kp between 1.3 lower and 5.7 higher. The two datasets stayed apart in all 14 episodes tried.

What this changes: every kp and frictionloss value below holds only for the published offsets. `real_fit` and the
`real_*` ranges are stated factors, not a servo measured on a real arm. No policy or expert success rate changes, because
each was measured at the stated factors. Nothing was trained at the new values. so-arm100-rl
scored its lift policies with them: the mean loss is below 0.05, with and without DR in training (its docs/DETAILS.md, 2026-12-31).

### The fit

Data: the public real dataset `lerobot/svla_so100_pickplace` (50 episodes, 30 fps).
`action` is the leader-arm command, `observation.state` the follower position, both in
degrees. `so_arm100_sim/real_replay.py` feeds each command to the MuJoCo arm for one frame
and scores the mean |sim − real| per joint. A trajectory made by the sim itself replays with
zero error (`tests/test_real_replay.py`).

Measured in the data before any fit: the follower matches the command best 3 frames (100 ms)
later, and when the command is still the shoulder sits 0.46 ± 0.09 deg below it (gravity on
a position loop).

`scripts/fit_real2sim.py` (`pip install -e ".[real2sim]"`, about 2.6 min on one core) fits in
two Nelder-Mead stages on episodes 0–9 and scores episodes 40–49 (`runs/real2sim_fit.json`):

| held-out, mean over 5 arm joints | error (deg) |
|---|---|
| menagerie defaults, mid-range zero offsets | 0.370 |
| fitted offsets (Pitch, Elbow, Wrist_Pitch) | 0.349 |
| fitted offsets + kp 38.8, dampratio 0.76, armature 0.103, frictionloss 0.25 | 0.294 |

Limits. LeRobot puts degree zero at the middle of each operator's calibrated range, so the
zero offsets are fitted, not known; the Elbow offset ends on its range bound. Stage 2 stopped
at its evaluation cap (not converged), and passive damping came out 0.20, 0.018 and 0.11 in
three runs: the data does not pin it down.

What the data can identify (`scripts/real2sim_identifiability.py`, 55 min on one core →
`runs/real2sim_identifiability.json`). Restarting Nelder-Mead from the fit converges in 537
evaluations: train error 0.264 → 0.254 deg, held-out 0.294 → 0.291 deg. kp moves 38.8 → 36.6,
frictionloss 0.25 → 0.23, armature 0.103 → 0.076, while dampratio drops 0.76 → 0.32 and passive
damping rises 0.11 → 1.97: the two velocity terms trade against each other. Profile per parameter
(hold it at 0.5× or 2× the optimum, refit the other four, train episodes 0–9), increase in train error:

| parameter | 0.5× (deg) | 2× (deg) |
|---|---|---|
| kp | +0.127 | +0.050 |
| frictionloss | +0.019 | +0.040 |
| armature | +0.007 | +0.019 |
| dampratio | +0.004 | +0.007 |
| damping | +0.006 | +0.279 |

For scale, fitting the dynamics bought 0.055 deg held-out (0.349 → 0.294). kp is identified only
for fixed offsets, see the correction above (0.25× costs +0.720 deg). Frictionloss and armature are statistically resolved to within ±19 %
(paired t over episodes), but a factor-2 error in either costs at most 0.040 deg. The data bounds
total velocity damping from above (damping 4× costs +2.744 deg) and not from below, and does not
separate actuator damping (dampratio) from passive joint damping. Refitting the zero offsets at
the converged dynamics puts none on its bound (Elbow 37.73 deg, bound 36.52; held-out 0.288 deg).
On the stacking dataset (slice around `runs/real2sim_transfer.json`, others fixed,
`runs/real2sim_identifiability_stacking.json`) damping moves the error by under 0.006 deg over 0.5–2×.
Not identifiable from this data at all: anything that needs a torque or current signal.

Refitting kp, dampratio, armature and frictionloss on each of episodes 10–29 alone (offsets
fixed; `scripts/real2sim_spread.py` → `runs/real2sim_spread.json`): kp median 35.7 (p10–p90
32.6–38.7), frictionloss median 0.25 (0.22–0.28). kp sits inside the DR range
(0.6–1.4 × 50); frictionloss is 2.2–2.8 × the nominal 0.1, outside the DR range (0.5–2.0 ×),
so a policy trained with the current DR never sees friction this high. `EVAL_PHYSICS["real_fit"]`
(kp 0.78, frictionloss 2.5) makes it a held-out cell. The scripted expert is not hurt by it
(lift and pick_place 0.97, push 0.75, nominal 0.93 / 0.93 / 0.76). The two PPO lift policies in
[so-arm100-rl](https://github.com/AungKaung1928/so-arm100-rl) score 0.996 / 0.992 there (100 × 5).

`DRConfig.real_informed()` is the default config with frictionloss widened to 0.5–3.5 ×, so it
covers every per-episode fit (kp 0.64–0.89 ×, frictionloss 2.1–3.0 ×; `tests/test_dr.py` checks
this against `runs/real2sim_spread.json`). For a policy trained with it, `real_fit` is in range:
an interpolation cell, not a transfer cell. One policy was trained with it (so-arm100-rl, `--dr real`,
one training seed, `runs/gap_real.json` there): it scores below the default DR fine-tune on every cell,
`real_fit` included (0.930 against 0.992). With one training seed each, a training-seed effect is not ruled out.

`DRConfig.real_centred()` makes the opposite trade: kp and frictionloss narrowed onto the p10–p90
band of the same fits (kp 0.65–0.77 ×, frictionloss 2.2–2.8 ×; `tests/test_dr.py` derives the band
from `runs/real2sim_spread.json`), so `nominal` is outside it. The paired A/B in
[so-arm100-rl](https://github.com/AungKaung1928/so-arm100-rl) (6 training seeds, `runs/dr_ab.json`
there) finds no measurable difference against the default DR on `nominal` or `real_fit`. On `laggy` the
mean lead is +0.122 ± 0.188, ahead in 4 of 6 seeds: smaller than its spread, so not a shown effect.

`DRConfig.real_both()` spans the per-episode fits of both datasets (kp 0.38–0.77 ×, frictionloss
1.7–2.8 ×; `tests/test_dr.py` derives it from both spread files), so the `weak` cell (kp 0.45 ×) is
inside it. In the same A/B setup in so-arm100-rl (3 training seeds) a policy trained with it is
behind the default DR on `nominal` and `real_fit` in every seed.

Transfer to a second real dataset, `lerobot/svla_so100_stacking` (`--dynamics-from`, `runs/real2sim_transfer.json`):
offsets refit on its episodes 0–9, dynamics taken unchanged from the pick-place fit, scored on
episodes 46–55. Mean error 0.463 (defaults, mid-range offsets) → 0.439 (own offsets) → 0.342 deg
(pick-place dynamics). The stacking offsets differ from the pick-place ones (Elbow 77 vs 37 deg)
and two of them end on a range bound, but both recordings start at the same joint readings, so they very likely share
one zero convention, and the offsets are poorly constrained by these motions (corrected 2026-12-31).

Refitting the dynamics on the stacking data itself (`scripts/real2sim_identifiability.py` with
`--fit runs/real2sim_transfer.json`, its episodes 0–9, 33 min on one core →
`runs/real2sim_identifiability_stacking_full.json`) converges in 116 evaluations to kp 22.0,
frictionloss 0.18, armature 0.057; held-out 0.342 → 0.319 deg. Within this dataset, and for these offsets, kp is again
sharply identified (0.5× costs +0.232 deg), yet it sits 40 % below the pick-place value (36.6),
outside that dataset's per-episode p10–p90 band (32.6–38.7) and below the DR floor (0.6 × 50).
Per-episode refits on stacking episodes 10–29 (`scripts/real2sim_spread.py --fit
runs/real2sim_transfer.json`: stacking's own zero offsets, pick-place dynamics as the start →
`runs/real2sim_spread_stacking.json`) put kp at median 21.5, p10–p90 18.9–25.0, no
overlap with pick-place, so the gap is in the data, not one soft fit; frictionloss overlaps
(0.17–0.25). Passive damping is flat: 0.25×–4× moves the error by under 0.001 deg. The Elbow offset refits onto
its range bound, and gravity sag trades kp against a zero offset, so the data cannot say whether
the gap is a different arm, a different calibration, or offset error. Either way one dataset's
kp is not the SO-100's kp: `real_centred()` (kp 0.65–0.77×) is built from pick-place only and
does not cover this fit.

Related: mujoco_menagerie issue #368 (opened 2026-11-17) fits STS3215 servo actuators for the
SO-101 model against 12 real arms and 10 public LeRobot SO-101 datasets, with tip-space error.
This section uses the SO-100 model and joint-space error, so the numbers are not comparable.

CI gate on a real log: `tests/test_real_regression.py` replays held-out episode 40 (committed as
`tests/data/svla_so100_pickplace_ep40.npz`, 9 KB, Apache-2.0) with the committed fit and fails above
0.37 deg (measured 0.345; defaults 0.423). Injected regressions it catches: gain 20 → 0.682, gain 80 →
0.611, 2-frame command delay → 0.758 deg. One arm, one dataset, 10 training episodes. The commit
message of 9bb9e13 gives the baseline as 0.331; the correct value is 0.370 (table above).

</details>

## Reproducing

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # mujoco + numpy + pytest + pillow
./verify.sh                        # tests, camera PNGs, and the two measurement commands
```

MuJoCo versions: `runs/expert_success.json` was measured with 3.12.0 and
`runs/expert_success_realfit.json` with 3.13.0. The `heavy` and `small` cells of the first file are from 2026-12-28. Another version moves single episodes, so a
per-seed rate can differ by a few points. For the expert table as committed:
`pip install -e ".[dev]" "mujoco==3.12.0"`.

Optional extras: `.[lerobot]` for the dataset writer (Python ≥ 3.12),
`.[gym]` for the gymnasium adapter, `.[image]` for PNG output from the
scripts (already in `.[dev]`). Rendering needs a GL context: `MUJOCO_GL=glfw` with a display, or
`egl` / `osmesa` headless. Tests that render skip cleanly without one.

```
docker build -t so-arm100-sim . && docker run --rm so-arm100-sim
```

Image built on 2026-12-29 and its default command passed inside it (139 tests passed, 7 skipped), image size 453 MB.

<details><summary><b>Recording demonstrations, and the limits</b></summary>

### Recording demonstrations

```
python -m so_arm100_sim.record --root data/lift_red --repo-id local/so_arm100_lift_red \
    --tasks lift:red --episodes 50 --cameras front
```

Only successful expert episodes are kept. Each frame stores the 15-d proprio
state, one 96x128 image per camera, the expert's absolute joint targets as
the action, and an instruction sampled from the **training** templates in
`instructions.py`. The held-out paraphrases and the held-out (task, colour)
combinations are never written, so "unseen" means unseen.

### Limits, stated

- Simulation only. No number here is a claim about the physical SO-ARM100.
- Fixed cameras only; no wrist camera yet.
- The expert is IK-scripted and fails in ways a human demonstrator would not
  (it re-aims a push but cannot recover a cube that has yawed off the line).
- `kp` randomisation changes the damping ratio as a side effect; that is a
  choice, documented above, not an oversight.
- Rendering on the development machine is software GL at roughly 20 ms per
  96x128 frame, which bounds image-based data collection, not the physics.

</details>
