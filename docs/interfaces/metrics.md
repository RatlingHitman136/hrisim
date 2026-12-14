# Metrics format

**Status: draft.** Shared conventions are in the [interfaces overview](README.md).

Every run writes two result files to its folder. Both use SI units.

## `episodes.csv`

One row per counted episode, so exactly `num_envs` × `episodes_per_env` rows. Extra episodes of fast environments are left out. An empty cell means that the value does not exist for this episode.

| Column | Meaning |
| --- | --- |
| `environment`, `episode` | Both start at 0 |
| `result` | `success`, `failure`, `timeout` or `invalid`. See [how an episode ends](README.md#how-an-episode-ends) |
| `draws` | Random draws needed to get a fair start. 1 means the first was fine |
| `duration_s` | Simulated time from start to end |
| `violated` | 1 if any zone was violated, otherwise 0 |
| `violated_share` | Share of physics steps with a violation, from 0 to 1 |
| `violated_zones` | Names of the violated zones, separated by `;` |
| `min_clearance_m` | Smallest clearance. Negative means violated. Empty if no zone applied |
| `speed_in_violation_mps` | Highest end-effector speed during a violation. Empty if there was none |
| `path_length_m` | Distance the end effector traveled |
| `effort_n2m2s` | Squared joint torques, summed over the joints and over time |
| `rms_jerk_mps3` | Root mean square jerk of the end effector. Lower is smoother |
| `clamped_steps` | Control steps in which the command was beyond the robot's limits |

Clearance, speed, path and effort are measured on every physics step, jerk on every control step.

## `summary.json`

| Key | Meaning |
| --- | --- |
| `format` | Version of this format, currently 1 |
| `run` | Name of the run |
| `episodes` | Number of episodes in total and per result |
| `rejected_starts` | Draws that were not a fair start |
| `metrics` | One entry per metric, see below |
| `zones` | Violation rate of each zone |
| `warnings` | For example more than 1% invalid episodes |
| `speed` | Simulated time, real time and how many times faster than real time the run was |

Each metric has a `value`, the ends of its 95% confidence interval (`low`, `high`), and the number of `episodes` it is based on. Invalid episodes are never included.

| Metric | Based on |
| --- | --- |
| `success_rate`, `violation_rate` | All valid episodes |
| `time_to_goal_s` | Successful episodes |
| `violated_share`, `min_clearance_m`, `path_length_m`, `effort_n2m2s`, `rms_jerk_mps3` | Average over all valid episodes that have the value |

Rates use the Wilson interval, which stays sensible near 0% and 100%. Averages use the mean plus or minus 1.96 standard errors.

## Comes later

With the human: smallest separation, robot speed near the human, and protective stops. With the safety monitor: the result `violation`.
