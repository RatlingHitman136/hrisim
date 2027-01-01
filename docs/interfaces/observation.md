# Observation

**Status: draft.** Shared conventions and shape letters are in the [interfaces overview](README.md).

The observation is everything a controller or filter may know at one control step. It is split into named groups. Your code declares which groups it needs, and only those are computed. Reading a group you did not declare is an error that names the missing group.

## Groups

| Group | Available | Typical users |
| --- | --- | --- |
| `meta` | Always | Everyone |
| `robot` | Always | Everyone |
| `task` | Always | Everyone |
| `model` | On request | Operational-space control, CBF filter, MPC |
| `zones` | On request, if the run has zones | CBF filter, MPC, learned policies |
| `human` | On request, if the run has a human | MPC, predictive controllers |
| `contact` | *Planned* | Compliant control |
| `camera` | *Planned* | Vision policies, perception |

### `meta`

| Field | Shape | Meaning |
| --- | --- | --- |
| `time` | N | Seconds since the episode started |
| `step` | N | Control steps since the episode started |
| `just_reset` | N | True on the first observation of an episode |
| `source` | Single value | Whether zone and human values are ground truth or perceived. Only ground truth exists for now |

### `robot`

| Field | Shape | Meaning |
| --- | --- | --- |
| `joint_position`, `joint_velocity` | N × J | Measured joint state |
| `joint_torque` | N × J | Torque that the motors gave during the last physics step. 0 at the start of an episode |
| `base_position`, `base_orientation` | N × 3, N × 4 | Pose of the base, the first body of the robot |
| `base_linear_velocity`, `base_angular_velocity` | N × 3 | Its velocity |
| `ee_position` | N × 3 | End-effector position |
| `ee_orientation` | N × 4 | End-effector orientation |
| `ee_linear_velocity`, `ee_angular_velocity` | N × 3 | End-effector velocity |
| `gripper_opening` | N | 0 is closed, 1 is fully open |

For the FR3, the end effector is the point between the fingertips. A robot without an end effector has no `ee_` fields, and one without a gripper has no `gripper_opening`. Reading them is an error that says so.

### `task`

| Field | Shape | Meaning |
| --- | --- | --- |
| `goal_position` | N × 3 | Final goal: where the end effector, the object or the base should end up, depending on the task |
| `goal_orientation` | N × 4 | Final orientation |
| `goal_uses_orientation` | Single value | Whether the orientation matters for success |
| `target_position`, `target_orientation` | N × 3, N × 4 | Where the end effector should go next on the way to the goal |
| `target_gripper` | N | Suggested gripper opening right now. Without a suggestion from the task, the current one |
| `object_position` | N × K × 3 | Object positions, in the order the task lists them |
| `object_orientation` | N × K × 4 | Object orientations |
| `time_left` | N | Seconds until timeout |

The goal is what success is judged on. The target is guidance: simple controllers follow it step by step, and more capable ones may ignore it. [task.md](task.md#guidance-for-simple-controllers) explains why both exist. A task can also add named fields of its own, such as `target_step` in `pick_and_place`.

### `model`

For robots with a fixed base:

| Field | Shape | Meaning |
| --- | --- | --- |
| `link_position`, `link_orientation` | N × L × 3, N × L × 4 | Pose of each link origin |
| `ee_jacobian` | N × 6 × J | Joint velocities to end-effector velocity: three linear rows, then three angular |
| `link_jacobian` | N × L × 6 × J | The same for each link origin |
| `mass_matrix` | N × J × J | Joint-space inertia |
| `gravity_torque` | N × J | Torque needed to hold against gravity |
| `coriolis_torque` | N × J | Torque from Coriolis and centrifugal effects |

For robots with a free base, only while they follow a [body velocity](controller.md#body-velocity). Then there are only `link_position`, `link_orientation` and `link_jacobian`, whose last dimension is 4: from the body velocity to the velocity of each link. Directions in which the robot cannot move are 0.

### `zones`

Values for every pair of robot link and zone. Their exact meaning is defined in [zones.md](zones.md).

| Field | Shape | Meaning |
| --- | --- | --- |
| `valid` | N × L × Z | Whether this zone currently applies to this link |
| `clearance` | N × L × Z | Distance to a violation. Negative means violated |
| `direction` | N × L × Z × 3 | Unit vector along which moving the link increases clearance fastest |
| `link_point`, `zone_point` | N × L × Z × 3 | The closest points on the link and on the zone |
| `zone_point_velocity` | N × L × Z × 3 | Velocity of the zone at that point |

The picture shows `valid` and `clearance` for one environment of an example run. The robot link names are placeholders until the robot description is written.

![Grid of robot links and zone slots: pairs are valid except for the base, an empty payload, links left out of a zone, an inactive zone and free slots](../images/zone-pairs.svg)

#### Zones as flat limits

The fields above describe the nearest point of each link. For a filter that is not enough: in a corner several walls are close at once, and a long link can touch a surface with either end. If a filter looks only at the nearest one, its command jumps whenever another one becomes the nearest, and the motors cannot follow.

`zones.planes` therefore has several limits per link. Each one says that a point of the link must stay on its side of a plane. The planes have only the fixed `margin`, also for zones with a [`separation`](zones.md#margins-that-depend-on-speed).

| Field | Shape | Meaning |
| --- | --- | --- |
| `link` | P | Which link each limit belongs to |
| `valid` | N × P × Z | Whether the limit applies |
| `clearance` | N × P × Z | Distance left until the plane |
| `direction` | N × P × Z × 3 | Unit vector away from the plane |
| `link_point` | N × P × Z × 3 | The point of the link that the limit is about |
| `velocity` | N × P × Z × 3 | Velocity of the zone there |

**P** is the number of limits around one robot, 51 for the FR3, or 102 if any zone is `keep_in`. The smallest clearance of a link's limits is the link's clearance.

### `human`

| Field | Shape | Meaning |
| --- | --- | --- |
| `link_position` | N × H × 3 | Center of each body capsule |
| `link_orientation` | N × H × 4 | Orientation of each capsule; its long axis is local z |
| `link_linear_velocity`, `link_angular_velocity` | N × H × 3 | Capsule velocities |
| `link_radius`, `link_length` | N × H | Capsule sizes. They differ between environments and can change at a reset, because body height can be random |
| `predicted_target` | N × 3 | *Planned:* where the human will reach next |

## How fresh the values are

A robot measures its own joints almost instantly, but a camera sees a person only a few dozen times per second. The human is therefore refreshed at `human.sensing_rate_hz`, 25 Hz by default, and always on the first observation of an episode.

- **Human, and zones attached to them:** as last sensed. With the default rates they are up to 30 ms old.
- **Everything else:** current, including the robot, the task and all other zones.
- **Clearance:** calculated from the current robot and the last sensed zone, so it still reacts to the robot's own motion at every control step.

The safety monitor and the metrics do not use these values. They always use the true ones.

## Link names

**Robot links** come from the robot description. The last entry is always `payload`, the object currently held by the gripper. While something is held, a capsule around it is checked against zones like any other link, and the `planes` limits include it. While nothing is held, its zone pairs are marked as not valid. In the `model` group its pose and Jacobian are always those of the end effector, which carries it.

**Human links** are `head`, `torso`, and left and right `upper_arm`, `lower_arm`, `hand` and `leg`, for example `left_hand`. That makes ten capsules.

## Learned policies

A policy needs one flat vector, and its size must not change after training. New fields can be added to a group at any time, so a policy lists the exact fields it uses, not just the groups. The vector contains those fields in the listed order, and the list is saved with the policy.

## Planned: noise and perception

A later layer will add noise, delay and dropout to any group, and camera-based values will be able to replace ground truth in `zones` and `human`. Names and shapes stay the same, so controllers will run unchanged.

## Open decisions

| Question | Proposal |
| --- | --- |
| Should `task` expose object poses to every controller? | Yes for now. Perceived object poses can follow with the camera work |
