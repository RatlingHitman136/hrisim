# Public interfaces

**Status: draft.** Anything here can still change before version 1.0. From then on the rules under [Stability](#stability) apply.

## What is public

| Interface | Who uses it | Document |
| --- | --- | --- |
| Run config | Everyone who starts a run | [run-config.md](run-config.md) |
| Observation | Authors of controllers, filters and tasks | [observation.md](observation.md) |
| Controller and filter | People testing their own controller | [controller.md](controller.md) |
| Zone | People describing a workspace or adding zone behavior | [zones.md](zones.md) |
| Task | People adding a new task | [task.md](task.md) |
| Behavior | People who decide what the person does | [behavior.md](behavior.md) |
| Robot description | People adding a robot: fixed or free base, joints and their limits, link capsules, optional end effector and gripper | [robot.md](robot.md) |
| Metrics format | People analyzing results | [metrics.md](metrics.md) |
| HTTP API | The website and scripts that steer a run | [http-api.md](http-api.md) |

Everything else is internal, including the physics, the human model and the viewer. It is described in [architecture.md](../architecture.md). Types from Newton, Warp and MuJoCo never appear in a public interface, so a change in those libraries does not reach your code.

## Shared conventions

These hold in every interface, so the other documents do not repeat them.

| Topic | Convention |
| --- | --- |
| Units | Meters, seconds, radians, kilograms, newtons, newton-meters |
| Frame | Each environment has its own frame: origin where the robot's base starts, on the floor for robots that move, z up. All poses and velocities are given in it |
| Orientation | Quaternions in x, y, z, w order, as in Newton. MuJoCo and Isaac Lab use w, x, y, z, so convert when moving data |
| Velocity | Linear and angular velocity are always separate fields |
| Batches | Every array is a PyTorch tensor on the simulation device, and its first dimension is the environment |
| Number types | 32-bit floats for values, booleans for masks, 64-bit integers for indices |
| Joints | Arm joints only, in the order given by the robot description. The gripper is always separate |

In the shape columns, **N** is the number of environments, **J** arm joints, **L** robot links, **Z** zone slots, **H** human links and **K** objects.

**Ownership.** Tensors passed to your code are views of simulator memory. Treat them as read-only. They are valid until the next control step, so copy anything you want to keep.

## One control step

```mermaid
flowchart LR
    reset["1. Reset<br>finished<br>episodes"] --> observe["2. Observe<br>gives an<br>observation"]
    observe --> control["3. Control<br>returns a<br>command"]
    control --> filter["4. Filter<br>makes it safer<br>(optional)"]
    filter --> simulate["5. Simulate<br>several<br>physics steps"]
    simulate --> evaluate["6. Evaluate<br>success or<br>failure"]
    evaluate -- next control step --> reset

    classDef yours stroke:#d9822b,stroke-width:3px
    class reset,control,filter,evaluate yours
```

Orange outlines mark the parts you provide or can replace.

The order is part of the contract.

1. **Reset.** Environments whose episode ended get a new goal, objects, robot pose and human motion. The task, controller and filters are told which environments were reset.
2. **Observe.** Robot values are current. The human, and zones attached to them, are as [last sensed](observation.md#how-fresh-the-values-are).
3. **Control.** The controller returns one command per environment.
4. **Filter.** Safety filters run in the order listed in the config, each on the output of the one before.
5. **Simulate.** The command is held for several physics steps. On each one, the joint layer applies the command, physics and the human advance, zone clearances are measured and the safety monitor checks them.
6. **Evaluate.** The task reports success or failure, finished episodes are closed and metrics are updated.

Step 5 is a faster loop of its own:

```mermaid
flowchart LR
    joint["Joint layer<br>applies the command"] --> physics["Physics and human<br>move forward"]
    physics --> zones["Zone clearances<br>are measured"]
    zones --> monitor["Safety monitor<br>checks them"]
    monitor -- "next physics step, or stop the robot" --> joint
```

The safety monitor has the last word: in stop or reset mode it overrides the controller and the filters. It also sees every physics step, while a controller only sees one observation per control step.

![Clearance over three control steps: the controller sees positive clearance at 10 and 20 ms, and the four physics steps between them are violated](../images/control-timing.svg)

This example uses the default rates, 100 Hz for control and 500 Hz for physics. A gripper finger cuts the corner of a box zone at 2 m/s. The zone is violated only between two observations, so the controller never sees it, but the monitor does.

## How an episode ends

| Reason | Decided by | Counted in the averages |
| --- | --- | --- |
| Invalid | Simulator: physics became unstable or ran out of contact space | No, reported separately |
| Violation | Safety monitor, only in reset mode | Yes |
| Failure | Task, or the controller returned a value that is not a finite number | Yes |
| Success | Task | Yes |
| Timeout | Runner: the episode length was reached | Yes |

If several apply in the same step, the one highest in the table wins.

A broken command counts as a failure, not as invalid. Otherwise a faulty controller could improve its averages by having its worst episodes left out.

Leaving invalid episodes out can hide difficult cases, because physics tends to fail in the hardest contacts. A run therefore warns when more than 1% of its episodes are invalid.

## Stability

| Kind of interface | What may change in a minor release | What may not |
| --- | --- | --- |
| Things you write (controllers, filters, tasks, zone behaviors) | New optional parts, with a default that keeps today's behavior | New required parts |
| Things you receive (observation, context, results) | New fields | The name, meaning, unit or shape of an existing field |
| Run config | New keys, with a default that keeps today's behavior | The meaning or default of an existing key |

- From 1.0, a breaking change needs a deprecation warning in at least one earlier minor release, then a new major version.
- Features still being tested are labeled *experimental* and are outside this promise.
- Features marked *planned* are described so the design leaves room for them. They do not exist yet.
- Numerical results may shift slightly between releases when the physics engine is updated. Release notes say when they do.
