# Metrics format

**Status: draft.** Shared conventions are in the [interfaces overview](README.md).

Every run writes two result files to its folder. Both use SI units.

## `episodes.csv`

One row per counted episode, so exactly `num_envs` × `episodes_per_env` rows, or more rounds with [`target_precision`](run-config.md#run). Extra episodes of fast environments are left out. A stopped run has rows only for its finished episodes. An empty cell means that the value does not exist for this episode.

| Column | Meaning |
| --- | --- |
| `environment`, `episode` | Both start at 0 |
| `result` | `success`, `failure`, `violation`, `timeout` or `invalid`. `violation` needs the monitor's `reset` mode. See [how an episode ends](README.md#how-an-episode-ends) |
| `draws` | Random draws needed to get a fair start. 1 means the first was fine |
| `duration_s` | Simulated time from start to end |
| `violated` | 1 if any zone was violated, otherwise 0 |
| `violated_share` | Share of physics steps with a violation, from 0 to 1. With [`separation`](zones.md#margins-that-depend-on-speed), this is the share of time below the needed distance. It covers all zones together |
| `violated_zones` | Names of the violated zones, separated by `;` |
| `min_clearance_m` | Smallest clearance. Negative means violated. Empty if no zone applied |
| `speed_in_violation_mps` | Highest speed of the robot during a violation. Empty if there was none |
| `min_separation_m` | Smallest distance between the surfaces of robot and human. Zero or less means contact. Empty without a human |
| `speed_near_human_mps` | Highest speed of the robot while the human was closer than `monitor.near_distance`. Empty if they never were |
| `collision_s` | How long the robot touched [obstacles](run-config.md#obstacles). Empty without obstacles |
| `path_length_m` | Distance the robot traveled |
| `effort_n2m2s` | Squared joint torques, summed over the joints and over time. Empty for a robot without joints, such as a drone |
| `energy_j` | Mechanical work of all motors. Braking counts too, so nothing is won back. Heat in the motors is not included. Empty for a robot without joints |
| `rms_jerk_mps3` | Root mean square jerk of the robot. Lower is smoother |
| `clamped_steps` | Control steps in which the command was beyond the robot's limits |
| `missed_pose_steps` | Control steps in which the inverse kinematics was more than 1 cm or 0.05 rad away from the [commanded pose](controller.md#positions-and-poses). Always 0 for other commands |
| `filtered_steps` | Control steps in which a filter changed the command |
| `no_safe_command_steps` | Control steps in which a filter found no safe command |
| `protective_stops` | How often the monitor stopped the robot |
| `stopped_s` | Time lost to these stops, from the start of braking until the robot may go on |

Speed, path and jerk are those of the end effector, or of the base for a robot without one.

Clearance, separation, collisions, speed, path, effort and energy are measured on every physics step, jerk on every control step.

**Effort was too high before 2026-12-26,** also in version 0.1: by 5 to 12% for the arm and by a third for the cart, because it counted torques that the motors did not give while a joint sped up. Do not compare it with that of older runs. All other values are unaffected.

A task can add columns of its own after these, such as `target_step_reached` in `pick_and_place`. The summary averages them like the others.

## `summary.json`

| Key | Meaning |
| --- | --- |
| `format` | Version of this format, currently 1 |
| `run` | Name of the run |
| `episodes` | Number of finished episodes in `total` and per result, and how many were `planned`. They differ only for a stopped run |
| `edited`, `changes` | Whether zones were changed during the run, and how often. The changes are in `changes.jsonl` |
| `rejected_starts` | Draws that were not a fair start. Slightly too high if the run was resumed |
| `metrics` | One entry per metric, see below |
| `zones` | Violation rate of each zone |
| `warnings` | For example more than 1% invalid episodes |
| `target_precision` | Only with that setting: what was asked for, the number of `rounds`, and whether it was `reached` |
| `speed` | Simulated time, real time and how many times faster than real time the run was. Breaks between two parts of a run do not count |

Each metric has a `value`, the ends of its 95% confidence interval (`low`, `high`), and the number of `episodes` it is based on. Invalid episodes are never included.

| Metric | Based on |
| --- | --- |
| `success_rate`, `violation_rate` | All valid episodes |
| `collision_rate` | All valid episodes, if there are obstacles. An episode counts if the robot touched one at any time |
| `time_to_goal_s` | Successful episodes |
| Every other number in `episodes.csv` under the same name, such as `min_separation_m` or `filtered_steps` | Average over all valid episodes that have the value |

Rates use the Wilson interval, which stays sensible near 0% and 100%. Averages use the mean plus or minus 1.96 standard errors.
