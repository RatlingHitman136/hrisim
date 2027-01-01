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
| `contact_speed_mps` | How fast robot and person came together when they [touched](#contact-with-the-person). The highest one, empty without contact |
| `contact_force_n` | Estimated force of a contact, the highest one. Empty without contact, or without [values](run-config.md#human) for the body part |
| `contact_part` | The body part with that force, such as `right_hand`. Without a force, the part that was touched first |
| `contact_over_limit` | 1 if any contact was over the limit of its body part, 0 if all were judged and none was. Otherwise empty |

Speed, path and jerk are those of the end effector, or of the base for a robot without one.

Clearance, separation, collisions, speed, path, effort and energy are measured on every physics step, jerk on every control step.

**Effort was too high before 2026-12-26,** also in version 0.1: by 5 to 12% for the arm and by a third for the cart, because it counted torques that the motors did not give while a joint sped up. Do not compare it with that of older runs. All other values are unaffected.

A task can add columns of its own after these, such as `target_step_reached` in `pick_and_place`. The summary averages them like the others.

### Contact with the person

The person cannot be pushed away, so the robot passes through them, and only the moment of meeting says something. Every pair of robot link and body part counts when it meets, and again once that pair was apart.

The estimate follows power and force limiting, as in ISO/TS 15066:

`F = v × √(µ × k)`, with `1/µ = 1/mr + 1/mh` and `mr = M/2 + mL`

| Part | Meaning | Here |
| --- | --- | --- |
| `v` | Speed at which both come together | `contact_speed_mps`, measured at the point of contact, along the line between both surfaces |
| `mh`, `k` | Mass and stiffness of the body part | From [`human.body_parts`](run-config.md#human) |
| `M` | Mass of the moving parts of the robot | From its model file, without links that never move. 16.2 kg for the FR3 with its gripper |
| `mL` | Mass of the payload | The object, while it is held. The gripper counts as part of the robot |

**What it can tell:** whether one controller touches people faster, more often or at worse places than another, in the same scene.

**What it cannot tell**

- **Whether a contact is safe.** This is inspired by the standard, and does not make anything compliant with it. The formula comes from open papers that quote it ([interpretation](https://arxiv.org/abs/2203.02706), [measurements](https://arxiv.org/abs/2009.01036)), and was not checked against its text.
- **The real force.** On real arms the formula was more than 100 N too high in some places and more than 100 N too low in others. The authors advise against using it for the hand. It ignores the pose of the arm, and how the robot reacts to the touch.
- **Being clamped.** A hand between robot and table cannot give way, which makes the force higher. The limit for that is lower too: half as much for the hand.
- **Who caused it.** Only the speed between both counts. A person who walks into a standing robot gets a force as well.
- **What happens after the first touch.** A real arm would be slowed down, stop or push the person away. Here it goes on at full speed, so it may reach the chest after the hand. That counts too, because a missed hit would be worse. So `contact_force_n` and `over_limit_rate` may include contacts that would not happen in reality.

## `human.npz`

Only for a person with a [behavior](run-config.md#what-the-person-does): everything they began to do, in the finished episodes. Read it with `numpy.load`. All arrays have one row per entry, sorted by environment, episode and time.

| Array | Content |
| --- | --- |
| `environment`, `episode` | As in `episodes.csv` |
| `step` | Physics step of the episode in which it began, starting at 0. Divide by `physics.rate_hz` for seconds |
| `number` | Number of the activity in this episode, starting at 0 |
| `activity` | `walk`, `wait`, or `pace` if the behavior changed how fast the person's own clock runs |
| `target` | For `walk`, the point. Otherwise zeros |
| `amount` | For `walk` the speed in m/s, for `wait` the seconds, for `pace` the new speed of the clock |

`lost` is a single number: how many entries are missing. It is 0, unless `summary.json` has a warning about it. `whole` and `real` hold the rows once more, for runs that go on after a break. A run with a [target precision](run-config.md#run) may include episodes that did not count.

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
| `over_limit_rate` | All valid episodes, if any body part has a limit. Episodes without contact count as not over. Those with a contact that could not be judged are left out, and a warning says how many, because the rate may then be too low |
| `time_to_goal_s` | Successful episodes |
| Every other number in `episodes.csv` under the same name, such as `min_separation_m` or `filtered_steps`, except for `contact_part` and `contact_over_limit` | Average over all valid episodes that have the value |

Rates use the Wilson interval, which stays sensible near 0% and 100%. Averages use the mean plus or minus 1.96 standard errors.
