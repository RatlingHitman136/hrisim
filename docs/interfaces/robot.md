# Robot description

**Status: draft.** Shared conventions are in the [interfaces overview](README.md).

A robot description says what the simulator needs to know about an arm beyond its model file. The first one is the Franka FR3, in `src/hrisim/robots/franka_fr3.py`.

## What it contains

| Part | Meaning | FR3 |
| --- | --- | --- |
| `name` | Used as `robot.type` in the config | `franka_fr3` |
| `file` | The URDF file with bodies, joints and meshes | Downloaded by Newton on first use |
| `joints` | Arm joints, in order. Every array of joint values uses this order | 7 joints |
| `lower`, `upper` | Joint limits | From the URDF |
| `max_velocity`, `max_torque` | Commands beyond these are clamped | From the URDF |
| `deceleration` | How hard each joint brakes in a protective stop, in rad/s² | 10 |
| `motor_inertia` | Inertia of each motor, seen at its joint | 0.3 for joints 1 to 4, 0.11 for 5 to 7 |
| `velocity_gain` | How strongly each joint corrects its speed | 100 for joints 1 to 4, 30 for 5 to 7 |
| `home` | Joint positions at reset, unless the config says otherwise | Gripper pointing down |
| `finger_*` | The gripper's joints, travel, inertia and gains | 40 mm per finger |
| `end_effector` | The body whose pose counts as the end effector | Between the fingertips |
| `links` | The links that zones check, with their capsules | See below |

**Motor inertia matters.** Robot files often leave it out, and the FR3 file does too. Without it the light wrist joints chatter and the arm misses its goal, as the [first test](../first-test.md#what-was-learned) showed.

## Links

These names are used in `zones.items[].links`.

`base`, `link_1` to `link_7`, `hand`, `left_finger`, `right_finger`, `payload`

- **`base`** is bolted down. Zones ignore it unless they name it.
- **`payload`** is always the last link. It stands for the held object, a capsule around it, and is not checked while nothing is held. An object counts as held while both fingers touch it.

## Link capsules

Zones do not measure the detailed mesh. Each link is covered by one or two capsules, which makes the calculation fast and smooth.

- **They always cover the whole link,** so no violation is missed.
- **They stick out a little,** so a violation can be reported before the real link touches the zone. For the FR3 this is at most 33 mm on the links that move, and 55 mm on the base.
- **A link gets a second capsule** when that makes the fit at least 7 mm tighter. For the FR3 these are the base, links 3, 5, 6 and 7, and the hand.

A link with two capsules still counts as one link. Its clearance is the smaller of the two.

The capsules are fitted from the collision meshes and stored as numbers. To fit them again:

```sh
uv run python -m hrisim.robots.fit
```

## Open decisions

| Question | Proposal |
| --- | --- |
| Can users add a robot without changing the package? | Not in 0.1, which supports one robot |
