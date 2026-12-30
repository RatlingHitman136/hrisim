# Task

**Status: draft.** Shared conventions and shape letters are in the [interfaces overview](README.md).

A task defines what the robot should achieve: the objects in the scene, the goal, and what counts as success or failure. It knows nothing about the controller, and it does not handle zones, timeouts or unstable physics.

## What a task provides

| Part | Required | Purpose |
| --- | --- | --- |
| Parameters | No | Its settings, with defaults. They fill `task.params` in the config and are checked before the run |
| `needs` | No | What the robot must have: `"end_effector"`, `"fixed_base"`, `"driving"` or `"gripper"`. The config check refuses robots without it |
| `objects` | No | Lists the objects the scene needs: name, size, mass and friction. So far every object is a box that can move |
| `reset` | Yes | Chooses a new goal and places objects in the environments that start a new episode |
| `goal` | Yes | Returns the final goal for the `task` group of the observation |
| `target` | No | Returns the next end-effector pose and gripper opening. By default this is the goal itself, with the gripper unchanged (`None`) |
| `status` | Yes | Says which environments have succeeded and which have failed |
| `extra_observations` | No | Named values of its own to add to the `task` group |
| `extra_metrics` | No | Named per-episode values of its own to report. Called once before the run to learn the names |

## Order of calls

This is the life of one environment. Orange outlines mark the parts where your task is called.

```mermaid
flowchart LR
    reset["Reset<br>new goal and objects"] --> check["Fair-start<br>check"]
    check -- "unfair, draw again" --> reset
    check -- fair --> running["Running<br>goal, target, status<br>each control step"]
    running --> ended["Episode ends<br>metrics are saved"]
    ended -- next episode --> reset

    classDef yours stroke:#d9822b,stroke-width:3px
    class reset,running yours
```

1. `objects` is called once, before the scene is built. It can only use the task's parameters.
2. The task then receives its context: number of environments, device, control period, robot description and, for robots with a fixed base and an end effector, forward kinematics. With objects also their current poses and velocities (`objects`), `place(position, orientation)` to put them somewhere at the next reset, and `held`, whether the gripper holds the first object.
3. `reset` is called once per control step. Its values are true for all environments at the start, then only for those whose episode has just ended.
4. `goal`, `target` and `status` are called once per control step.

## Reset

`reset` receives one true-or-false value per environment, true for those to restart, and a source of random numbers. All randomness must come from that source. It gives each environment and episode its own independent stream, which is what lets a run grow to more environments without changing the [starting conditions](run-config.md#run) of the existing ones.

**Fair starts.** An episode that begins in an impossible state says nothing about the controller. After each reset the simulator checks that:

- the robot does not start in violation of any zone or inside an obstacle,
- the robot and the human do not start in contact,
- neither the goal nor a movable object is inside an obstacle, or a keep-out zone that stands still and is always active.

An environment that fails the check is reset again with a new draw at the next control step. Until then it is held still, and its episode clock and metrics do not start. After 100 failed draws, the run stops with an error that names the check that failed and the zone or range involved. The results include how many draws were rejected, because rejecting many changes the mix of conditions being tested.

Goals blocked by a moving zone are allowed. Waiting for the human to leave is part of the problem.

## Guidance for simple controllers

A simple controller can move to a pose, but it cannot work out that an object must be approached, grasped, lifted and placed. Without help, the example controllers could only run `reach`.

The task therefore also gives a **target**: the next end-effector pose and gripper opening. For `reach` it equals the goal. For `pick_and_place` it steps through above the object, down, close, lift, above the goal, down and open. It moves on when the robot has reached the current step, not after a fixed time.

![The seven target steps of pick_and_place, from above the object to opening the gripper at the goal, with the gripper value at each step](../images/task-target.svg)

The target plays no part in judging success.

## Success and failure

`status` returns two true-or-false values per environment: succeeded and failed. Both false means the episode continues.

- The episode ends as soon as either is true.
- If success has to be held for a while, such as staying at the goal for half a second, the task tracks that time itself and clears it in `reset`.
- Zone violations are not a task failure. They are measured separately, so a run can show that a controller succeeded and also entered a zone.
- Timeouts and unstable physics are handled by the simulator. See [how an episode ends](README.md#how-an-episode-ends).

## Tasks that ship with the tool

A task is a class based on `hrisim.scenario.Task`. In `src/hrisim/scenario/tasks/`, `reach.py` is a short example, and `pick_and_place.py` uses every part.

| Name | Goal | Success | Failure |
| --- | --- | --- | --- |
| `reach` | Move the end effector to a random pose | Within a position tolerance, and an orientation tolerance if enabled, for a set time | None |
| `pick_and_place` | Move a cube to a random place on the table | Cube within tolerance, released and at rest | Cube dropped on the way, or let go away from the goal |
| `go_to` | Drive, fly or walk to a random place | Within tolerance | The robot tips over or falls to the floor |
| `handover_approach` | *Planned:* bring an object near a human hand and wait | To be defined | To be defined |

**Reaching with a human nearby is not a separate task.** It is `reach` with a human and zones added in the config. Any task can be combined with any human motion and any zones in the same way.

### Settings of `reach`

| Setting | Meaning | Default |
| --- | --- | --- |
| `spread` | How far from the home pose a goal can be, in radians per joint | 0.6 |
| `position_tolerance` | How close the end effector must get, in meters | 0.01 |
| `orientation_tolerance` | The same for its orientation, in radians | Off, only the position counts |
| `hold_s` | How long it must stay there | 0.5 |

Goals are made by drawing joint positions and calculating where they put the end effector. Every goal is therefore within reach.

### Settings of `pick_and_place`

| Setting | Meaning | Default |
| --- | --- | --- |
| `size`, `mass`, `friction` | The cube: side in meters, mass in kg, friction coefficient | 0.05, 0.1, 1.0 |
| `area` | Where the cube and the goal can be: x from, to, then y from, to, in meters | 0.35 to 0.65, −0.3 to 0.3 |
| `min_distance` | Least distance between cube and goal | 0.15 |
| `tolerance` | How close to the goal the cube must end up | 0.02 |
| `step_tolerance` | How close the end effector must get before the next target step | 0.01 |
| `lift` | Height above the table while carrying | 0.15 |
| `grip_s` | How long to squeeze before lifting | 0.2 |
| `drop_s` | Losing the cube for this long while carrying it counts as dropping it | 0.1 |

The cube starts at a random place and turn. Lifting follows the cube until it is grasped, so a cube that was nudged is still found. The task adds `target_step` (0 to 6) to the `task` group, and `target_step_reached` to the results, which shows how far failed and timed-out episodes got.

### Settings of `go_to`

| Setting | Meaning | Default |
| --- | --- | --- |
| `area` | Where the place can be: x from, to, then y from, to, in meters | −3 to 3, −3 to 3 |
| `height` | How high the place can be: from, to, in meters. Only for robots that fly | 0.5 to 1.5 |
| `tolerance` | How close the robot's base must get, in meters. For robots that fly, the height counts too | 0.15 |

It works with any robot that follows a [body velocity](controller.md#body-velocity). A place is never inside an obstacle or a fixed zone, but it can be so close to one that the robot does not fit. Such episodes time out.

## Writing your own task

This is a complete task: touch a random point in a box in front of the robot.

```python
import torch

from hrisim.scenario import Task


class Touch(Task):
    class Params(Task.Params):
        tolerance: float = 0.02  # meters

    def __init__(self, context, params):
        super().__init__(context, params)
        self.point = torch.zeros(context.num_envs, 3, device=context.device)
        self.down = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=context.device).expand(context.num_envs, 4)  # the gripper points down

    def reset(self, starting, random):
        low, high = (torch.tensor(corner, device=self.point.device) for corner in ((0.35, -0.25, 0.2), (0.6, 0.25, 0.5)))
        drawn = low + (high - low) * random.uniform(3)  # a new point for everyone, but only those who start take it
        self.point[:] = torch.where(starting[:, None], drawn, self.point)

    def goal(self):
        return self.point, self.down

    def status(self, observation):
        touched = (observation.robot.ee_position - self.point).norm(dim=1) < self.params.tolerance
        return touched, torch.zeros_like(touched)  # it can only succeed or run out of time
```

Save it as `my_tasks.py` next to your config file and use it with `type: my_tasks:Touch`. On the website it is `type: Touch`, after starting it with `hrisim serve --allow my_tasks:Touch`.

## Rules

- A task must treat all environments independently. Nothing in one may depend on another.
- `status` must not change the scene.
- A task must not read which controller is running.

## Open decisions

| Question | Proposal |
| --- | --- |
| Can a goal change during an episode? | Yes. The task returns the current goal at each step, so it may move |
| Can different environments use different tasks in one run? | No. One task per run keeps the metrics meaningful |
