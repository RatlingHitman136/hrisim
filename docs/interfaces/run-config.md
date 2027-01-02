# Run config

**Status: draft.** Shared conventions are in the [interfaces overview](README.md).

A run is described by one YAML file. The file, the package version and the GPU model should be enough for someone else to repeat the run and get statistically matching metrics.

```sh
uv run hrisim check examples/reach_zones.yaml   # only look for mistakes
uv run hrisim run examples/reach_zones.yaml     # run it
```

## Example

```yaml
schema: 1
run:
  name: reach-zones
  seed: 1
  num_envs: 1024
  episodes_per_env: 5
  episode_length_s: 10
robot:
  type: franka_fr3
  start_noise: 0.2
task:
  type: reach
controller:
  type: joint_pd
zones:
  items:
    - name: machine
      shape: {type: box, size: [0.3, 0.2, 0.5]}
      position: [0.55, {min: 0.2, max: 0.4}, 0.25]
      margin: 0.02
```

## Not available yet

Zones attached to task objects are described here but rejected by the config check for now.

## Sections

| Section | Describes | Required |
| --- | --- | --- |
| `schema` | Version of the config format, currently 1 | Yes |
| `run` | Name, seed, number of environments, how many episodes | Yes |
| `robot` | Which robot, and how and where it starts | Yes |
| `task` | What the robot has to do | Yes |
| `controller` | Which controller, its rate and parameters | Yes |
| `filters` | Safety filters applied after the controller, in order | No, none by default |
| `zones` | Restriction zones | No, none by default |
| `human` | The simulated human | No, no human by default |
| `obstacles` | Solid boxes that the robot can hit | No, none by default |
| `monitor` | What happens on a violation | No, log only by default |
| `physics` | Physics rate and solver limits | No |
| `output` | Where results go, what is recorded, checkpoint interval | No |

## Fields

All defaults are starting points to confirm with the first benchmark.

### `run`

| Field | Meaning | Default |
| --- | --- | --- |
| `name` | Label used in the run folder and on the website | Required |
| `seed` | Starting point for all random draws | Required |
| `num_envs` | Environments simulated in parallel | 1024 |
| `episodes_per_env` | Episodes each environment completes | Required |
| `episode_length_s` | Time limit of one episode | Required |
| `target_precision` | Optional: keep adding rounds until a chosen metric is precise enough | Off |

**Why episodes are counted per environment.** Stopping after the first 10,000 finished episodes would favor short ones, meaning quick successes and early failures. Giving every environment the same number of episodes avoids that bias.

An environment that completes its episodes early keeps simulating until the others are done, but its extra episodes are not counted. Invalid episodes are not repeated.

![Four environments that each complete three episodes: extra episodes in the faster environments are not counted, and an invalid episode is not repeated](../images/episode-counting.svg)

**`target_precision`** keeps a run going until a result is known well enough:

```yaml
run:
  episodes_per_env: 5  # at least this many
  target_precision: {metric: violation_rate, half_width: 0.005, max_rounds: 50}
```

- `metric` is any [metric of the summary](metrics.md#summaryjson), except those a task adds. `half_width` is how far its 95% confidence interval may reach to each side. `max_rounds` is the most episodes per environment.
- One round is one more episode in every environment. The precision is checked only when all environments have completed a round, so quick episodes do not count more than slow ones.
- Stopping as soon as the interval is narrow makes it slightly optimistic, so the results record that this rule was used.

**Seeds.** The starting conditions of environment *i* in episode *k* depend only on the seed, *i* and *k*. Adding environments therefore does not change the conditions of the existing ones.

### `robot`

| Field | Meaning | Default |
| --- | --- | --- |
| `type` | A built-in name, `franka_fr3`, `cart`, `crazyflie_2` or `unitree_go2`, or [your own robot](robot.md#adding-your-own-robot) as `module:NAME` | Required |
| `start_joints` | Joint positions at reset | The robot's own home pose |
| `start_noise` | Random offset added to each joint at reset | 0 |
| `start_position` | Where a robot with a free base starts: x and y, and for one that flies also the height | `[0, 0]`, at the robot's own `start_height` |
| `start_heading` | The direction it looks in, in radians. At 0 it looks along x | 0 |
| `position_gain`, `velocity_gain` | How strongly the joints of an arm follow [positions](controller.md#positions-and-poses) and speeds. One value for all joints, or one each | The robot's own |

### `task` and `controller`

| Field | Meaning | Default |
| --- | --- | --- |
| `task.type`, `controller.type` | A built-in name, or your own class as `module:Class`. The module may sit next to the config file | Required |
| `task.params`, `controller.params` | Settings defined by that task or controller | Its own defaults |
| `controller.rate_hz` | How often the controller runs | 100 |

### `filters`

A list. Each entry has a `type` and `params`, like a controller. The order in the list is the order in which they run.

```yaml
filters:
  - type: cbf
    params: {approach_rate: 5, buffer: 0.005}
```

### `zones`

| Field | Meaning | Default |
| --- | --- | --- |
| `capacity` | Zone slots reserved per environment, including room for zones added while running | 16 |
| `items` | List of zones, described in [zones.md](zones.md) | Empty |

### `human`

| Field | Meaning | Default |
| --- | --- | --- |
| `type` | `scripted`; motion capture is planned | Required if the section is present |
| `motion` | `reach` (reach toward a point), `walk_in` (walk into the cell) or `walk_across` (walk back and forth) | One of `motion` and `behavior` is required |
| `behavior` | What the person does one after the other, see [below](#what-the-person-does): `type` and `params` | One of both is required |
| `height` | Body height, which scales all links | 1.75 |
| `speed` | Hand speed for `reach`, otherwise walking speed | Required |
| `start_delay_s` | Wait before the motion begins | 0 |
| `position` | Where they stand, or start walking from. Its height is the height of the floor | `[1.0, 0]` for `reach`, `[2.5, 0]` for `walk_in`, `[1.5, -2.5]` for `walk_across`, on the floor |
| `target` | `reach`: the point that the middle of the right hand moves to. The others: where they stop or turn around, with only x and y used | `[0.45, 0, 0.4]` for `reach`, `[0.8, 0]` for `walk_in`, `[1.5, 2.5]` for `walk_across` |
| `sensing_rate_hz` | How often controllers get a fresh view of the human and the zones attached to them | 25 |
| `body_parts` | Values to [estimate the force of a contact](metrics.md#contact-with-the-person), see below | None, so no force |

The height of the floor comes from the [robot description](robot.md#what-it-contains). For the FR3 it is −0.75 m, because arms like this one usually stand on a table. Robots with wheels or legs share the floor with people, at 0.

- **`reach`:** the person stands still, reaches out with the right hand, waits half a second, pulls back, waits again, and repeats this. The hand speeds up and slows down smoothly, and `speed` is the highest speed on the way. If the target is too far away, the arm stretches toward it.
- **`walk_in`:** the person walks in a straight line at a constant speed and then stays.
- **`walk_across`:** the person walks to the target, turns around within a second, walks back, and repeats this. They never wait or step aside for the robot.

People look at their target, and on the way back to where they came from.

The legs swing while walking, but have no feet. Real shoes reach about 15 cm further forward, so give the person's zone at least that much `margin` when a robot shares the floor with them.

#### What the person does

A `motion` is one fixed movement. With a `behavior` the person goes through activities, and can wait or walk somewhere else:

```yaml
human:
  type: scripted
  speed: {min: 0.8, max: 1.4}
  position: [2.0, 1.0, -0.75]
  behavior:
    type: sequence
    params:
      repeat: true
      activities:
        - {walk: [0.8, 0.3]}
        - {wait: {min: 1, max: 3}}
        - {walk: [1.5, {min: -1.5, max: -1}], speed: 0.6}
```

| Part of `sequence` | Meaning | Default |
| --- | --- | --- |
| `activities` | The list. Each entry is either `walk`, to a point `[x, y]`, or `wait`, in seconds and at least 0.1 | Required |
| `speed` of an entry | Walking speed there | `human.speed` |
| `repeat` | Start again from the first entry after the last one. Otherwise the person then stays where they are | `false` |

- **Ranges** are drawn again each time an activity comes up, also when the list repeats.
- **Walking:** the person turns toward the point, speeds up within half a second, walks, and slows down to stop exactly there. They walk in a straight line, through obstacles too, so choose points with a free way between them.
- **Every controller meets exactly the same person,** whatever it does and however often it decides, as long as the seed and the rest of the scene are the same.
- **`target` and `start_delay_s`** belong to `motion` and are refused here.
- **What they did** is written to [`human.npz`](metrics.md#humannpz).

To let the person do something else, [write your own behavior](behavior.md).

The body touches nothing, so it can pass through the table, obstacles and the robot. Contact with the robot is measured instead: `min_separation_m` is then zero or less, and the results say how fast and where the robot touched them.

**`body_parts`** holds what the force of a contact is estimated from, for any of `head`, `torso`, `upper_arm`, `lower_arm`, `hand` and `leg`. Left and right are alike.

```yaml
human:
  body_parts:
    hand: {mass: 0.6, stiffness: 75000, limit: 280, source: "ISO/TS 15066, as quoted in arXiv 2203.02706"}
```

| Field | Meaning | Default |
| --- | --- | --- |
| `mass` | How much of the body moves along, in kg | Required |
| `stiffness` | How hard it is to press in, in N/m. Tables often use N/mm, which is 1000 times as much | Required |
| `limit` | The highest force that you accept for a short impact, in N | None, so it is not judged |
| `source` | Where these values come from | Required |

No values are built in. The table of the standard is not free, so everyone has to enter their own. The hand above is the only part of this model for which an open paper quotes all three. The same paper has values for the back, but the `torso` here is also the chest and the belly.

This is only for arms with a fixed base. For robots that drive, walk or fly, no open source says how much of their mass counts, so the config check refuses the values. The speed of a contact is measured for every robot.

### `obstacles`

A list of solid boxes that stand on the ground, at height 0, and never move.

```yaml
obstacles:
  - {name: shelf, size: [0.4, 1.5, 1.2], position: [-1, 0.5]}
```

| Field | Meaning | Default |
| --- | --- | --- |
| `name` | Its name | Required |
| `size` | Along x, y and z | Required |
| `position` | Of its middle, x and y | Required |
| `heading` | How far it is turned, in radians | 0 |

An obstacle stops the robot, a zone does not. Controllers and filters do not see obstacles. To keep a robot away from one, put a zone of the same size around it, as `examples/cart_filter.yaml` does. How long the robot touched obstacles is in the [metrics](metrics.md).

### `monitor`

| Field | Meaning | Default |
| --- | --- | --- |
| `mode` | `log`, `stop` (protective stop) or `reset` (end the episode) | `log` |
| `reaction_time_s` | Delay between a violation and the start of braking | 0.1 |
| `joint_deceleration` | Braking rate of each joint in stop mode, in rad/s². Not for robots that follow a body velocity, which brake [as described](robot.md#driving) | Set per robot, 10 for the FR3 |
| `near_distance` | Distance to the human below which robot speed is recorded | 0.5 |

In `stop` mode the robot brakes, then stays still until no zone is violated, and then the controller resumes. Zones with [`separation`](zones.md#margins-that-depend-on-speed) want a bit more room before it does. If the robot has stopped inside a zone that does not move, it stays there until the episode times out.

![Joint speed in stop mode: the robot keeps moving for the reaction time, brakes, stands still until no zone is violated, then moves again](../images/monitor-stop.svg)

### `physics`

| Field | Meaning | Default |
| --- | --- | --- |
| `rate_hz` | Physics steps per second | 500 |
| `solver` | Contact limits and other solver settings | Chosen per robot and task |

Everything under `solver` is *experimental*. These settings belong to the physics engine and may change when it does.

### `output`

| Field | Meaning | Default |
| --- | --- | --- |
| `folder` | Where run folders are created | `runs` |
| `record_envs` | How many environments are saved for replay, counted from the first. 0 for none. See [below](#what-is-recorded) | 32 |
| `checkpoint_minutes` | Time between [checkpoints](../architecture.md#starting-stopping-and-resuming), in real minutes | 10 |

A resumed run keeps its finished episodes. Those that were still going start again from their beginning, with the same starting conditions. It goes on recording the same environments.

#### What is recorded

Of each recorded environment, the counted episodes are kept with 20 frames per simulated second, and every contact with the person. A number larger than `num_envs` records all of them.

| For an arm with a person | In memory | In `replay.npz` |
| --- | --- | --- |
| One frame | 1.8 KB | About 0.3 KB |
| One environment for a simulated minute | 2.1 MB | About 0.3 MB |
| 32 environments, five episodes of 15 s | Up to 86 MB | Up to about 14 MB |
| 1,024 environments, the same | Up to 2.7 GB | Up to about 430 MB |

- **Everything stays in memory until the end,** and needs twice as much while it is saved.
- **More than half of a frame is zones,** because it has room for all 16 slots of `zones.capacity`. They hardly change, so in the file the poses of the robot and the person take the most.

## Random values

Any numeric setting of the human, the task or a zone accepts either a fixed value or a uniform range. Write a range as `{min: 0.2, max: 0.4}`. It works for every number of the human except the sensing rate, and for sizes, positions and margins of zones. A range is drawn again for each environment at each reset.

## Checks before a run starts

The whole file is checked before any GPU memory is used, and all problems are reported together, each with its location in the file.

- Unknown keys are errors, so a typo cannot silently fall back to a default.
- The physics rate must be a whole multiple of the controller rate, and the controller rate a whole multiple of the human sensing rate.
- Each filter must accept the kind of command that reaches it.
- The controller, filters and task must only ask for observation groups that this run provides.
- Link, human link and object names used by zones must exist.
- The number of zones must fit in `zones.capacity`.

## What is stored with the results

The results are one CSV file with a row per episode and one JSON file with the metrics of the whole run. Every run is also logged to MLflow.

The run folder keeps the original config file and a resolved copy. The resolved copy has every default filled in, plus the package version, physics engine version, GPU model and driver.

## Old files

Within one major version, older files keep loading. If a later major version cannot convert a field automatically, loading stops with a message that names the field and what replaced it.

## Security

An import path in `type` runs code from that location. That is fine for a file on your own machine. Runs started through the HTTP API can never use import paths. They can use your own class once the server was started with [`--allow module:Class`](http-api.md#access), under the name `Class`. `hrisim run` takes the same option.

## Open decisions

| Question | Proposal |
| --- | --- |
| Can one file describe a sweep over several values? | Not in 0.1. Start one run per file and add sweeps later |
| Can a file include another file? | No. One self-contained file is easier to share and repeat |
