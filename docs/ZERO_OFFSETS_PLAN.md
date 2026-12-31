# Real2sim with zero offsets taken from the arm's pose (plan, 2026-12-31)

Written and committed before any of the frames below was read and before any fit below was run. Known before this plan: the correction of 2026-12-31 in [DETAILS.md](DETAILS.md#correction-2026-12-31), from the episodes 0, 10, 20, 30 and 40 of each dataset. Those episodes are left out of steps 1 and 2.

## Why

The published fit chose the zero offsets of Pitch, Elbow and Wrist_Pitch by the smallest tracking error. The videos contradict the pose this gives. Two other sets agreed with ten episodes and were not told apart:

| set | Pitch, Elbow, Wrist_Pitch (deg) |
|---|---|
| `rest`: recorded start pose = menagerie `rest` keyframe | -103.6, 103.4, -4.9 |
| `middle`: degree zero = middle of the joint range | -90, 85, 0 |

## Step 1: which set, from image and pose only

Tracking error is not used. Data: top camera, first frame of every other episode of both datasets (tag v2.1).

- Image: centre of the red cube in the first frame (colour threshold as in the earlier check). An episode is dropped if it has fewer than 20 frames, no grasp frame, or no red blob of 600 to 3,000 px between image rows 200 and 400. The count of dropped episodes is reported.
- Arm: pinch point (x, y) from forward kinematics at the grasp frame, the first frame where the jaw stops more than 4 units short of its command.
- Map: one scale, one rotation, one shift per dataset, by least squares. Error: leave-one-out distance in px (image width 640).
- A set passes if its leave-one-out rms is at most 15 px in both datasets, with at least 20 grasps in each.
- One set wins if it passes and the paired mean difference of the leave-one-out distance (2,000 redraws of the episodes) has a 95 % interval on the same side of 0 in both datasets. Otherwise every set that passes is kept and all results are reported for each.
- No set passes: the offsets stay open, step 3 is run for both sets and labelled so.

Description only, no decision: the three offsets that fit image and grasp height best, with an interval, to see how far each set is from them.

## Step 2: signs

- Rotation: the map of step 1 with sign +1 and -1. A sign is decided if its leave-one-out rms is at most half of the other's in both datasets.
- Wrist_Roll: at the grasp the jaws lie on two cube faces, so cube yaw in the image minus gripper yaw is constant modulo 90 deg. Circular spread with roll sign +1 and -1, with the decided Rotation sign. A sign is decided if its spread is smaller in both datasets with a 95 % interval of the difference (2,000 redraws) that excludes 0.
- The effect of the decided signs on kp and on the held-out error is measured by one refit each. An undecided sign stays +1 and is named.

## Step 3: the fit again, for every set kept

- Offsets are clipped to the joint limits as before; the clipping is reported. Fit of kp, dampratio, armature, frictionloss and damping on episodes 0 to 9, restarted until converged (`scripts/real2sim_identifiability.py`), held-out error on the last 10 episodes, next to the published 0.294 deg even if it is worse.
- "kp identified" is written only if 0.5x and 2x kp each raise the train error with a paired 95 % interval above 0, for every set kept and in both datasets.
- Spread: single-episode refits on the episodes 10 to 29 of each dataset (`scripts/real2sim_spread.py`).

Then README, DETAILS and tests follow the result. Success rates of policies and of the expert are not touched: they were measured at stated factors.

Result (2026-12-31): step 1 passed for no set, step 2 decided both signs (-1), step 3 was run for both sets. See [DETAILS.md](DETAILS.md#correction-2026-12-31).
