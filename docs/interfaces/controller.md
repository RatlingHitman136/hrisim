# Controller and safety filter

**Status: draft.** Shared conventions are in the [interfaces overview](README.md). Everything a controller can read is in [observation.md](observation.md).

A controller turns one observation into one command for every environment. A safety filter takes that command and returns a safer one. They are separate so any suitable controller can run with or without a filter by changing only the config.

## What a controller provides

| Part | Required | Purpose |
| --- | --- | --- |
| Command mode | Yes | Which kind of command it returns |
| Observation groups | Yes | Which groups it needs |
| `needs` | No | What the robot must have: `"end_effector"`, `"fixed_base"`, `"driving"` or `"gripper"`. The config check refuses robots without it |
| Parameters | No | Its settings, with defaults. They fill `controller.params` in the config and are checked before the run |
| `act` | Yes | Takes the observation, returns the command |
| `reset` | No | Takes one true-or-false value per environment, true for those starting a new episode, so memory such as integrators can be cleared |

This is a complete controller that brings every joint to rest:

```python
from hrisim.robot import Controller


class Brake(Controller):
    mode = "joint_velocity"  # what act returns
    groups = ()              # observation groups beyond meta, robot and task

    class Params(Controller.Params):
        strength: float = 0.5

    def act(self, observation):
        return self.params.strength * observation.robot.joint_velocity
```

Save it as `my_controller.py` next to your config file and use it with `type: my_controller:Brake`. On the website it is `type: Brake`, after starting it with `hrisim serve --allow my_controller:Brake`.

## What it receives when created

- Number of environments, device and time between control steps
- Robot description: joint names, limits on position, velocity and torque, and link names and sizes
- Its own parameters, already checked
- Inverse kinematics, as `context.inverse_kinematics()`, for robots with a fixed base and an end effector. Otherwise `None`

## Command modes

A controller names one of these as its `mode`: `joint_velocity`, `joint_position`, `end_effector_pose`, `joint_torque` or `body_velocity`. The diagram shows those for joints; body velocity has [its own section](#body-velocity).

Every command ends up as joint torques, but by a different route. Only joint torque commands bypass the safety filter.

```mermaid
flowchart LR
    subgraph command["Your controller returns one of these"]
        pose["End-effector pose"]
        position["Joint position"]
        velocity["Joint velocity"]
        torque["Joint torque"]
    end
    pose --> ik["Inverse kinematics"]
    ik --> position
    position -- "with a filter:<br>as a velocity" --> filter["CBF filter<br>(optional)"]
    position -- "without" --> joint
    velocity --> filter
    filter --> joint["Joint layer with<br>gravity compensation"]
    joint --> robot["Robot"]
    torque --> gravity["Gravity compensation"]
    gravity --> robot

    style command fill:none,stroke:#888888
    classDef yours stroke:#d9822b,stroke-width:3px
    class pose,position,velocity,torque yours
```

| Mode | Shape | What happens next | Can be filtered by the CBF filter |
| --- | --- | --- | --- |
| Joint position | N × J | The joint layer pulls each joint to the target, [like a spring](#positions-and-poses) | Yes |
| Joint velocity | N × J | The joint layer tracks the velocity | Yes |
| End-effector pose | N × 7, position then orientation | Inverse kinematics turns it into joint positions | Yes |
| Joint torque | N × J | Applied directly, with gravity compensation added | No |
| Body velocity | N × 4 | The robot turns it into the speeds of its wheels | Yes |

A command also carries an optional gripper opening per environment, from 0 (closed) to 1 (open). To give one, return `(command, gripper)` instead of the command alone. Leaving it out keeps the last value, and every new episode starts with the gripper open. The built-in controllers pass on the task's `target_gripper`.

**The joint layer** is a built-in PD controller that turns position and velocity targets into torques at the physics rate. It also holds up the joints that [compensate gravity](robot.md#what-it-contains), so an arm does not sag. Its gains belong to the robot, not to the controller, so controllers using these modes share the same low-level behavior.

**Torque commands exclude gravity** for every joint that compensates it by itself, as Franka's own torque interface does. A zero torque command therefore holds the FR3 in place instead of letting it fall. For a robot that does not, the controller has to add `model.gravity_torque`, as `osc` does.

**Torque commands do not limit speed.** Torques beyond `max_torque` are clamped, but nothing stops a joint from turning faster than `max_velocity`, as the real robot would. In a protective stop the monitor slows each joint with a damping torque instead of the joint drive.

### Positions and poses

For robots with a fixed base. A joint position is where each joint should go. An end-effector pose is where the end effector should be, in the same frame as the task's target. This controller finishes every built-in task for arms:

```python
import torch

from hrisim.robot import Controller


class Follow(Controller):
    mode = "end_effector_pose"

    def act(self, observation):
        task = observation.task
        return torch.cat([task.target_position, task.target_orientation], 1), task.target_gripper
```

Nothing plans the movement. Every joint is pulled to its target by a spring with a damper, at every physics step:

`torque = position_gain × (target − position) − velocity_gain × speed`

- **Simulators such as Isaac Lab, ManiSkill and MuJoCo use the same law.** A learned policy needs the gains that it was trained with. Set them as [`robot.position_gain` and `robot.velocity_gain`](run-config.md#robot).
- **The FR3's gains** are 1000 and 100 for joints 1 to 4, 300 and 30 for the others. Their ratio of 10 per second is that of the Panda in ManiSkill and the FR3 in MuJoCo Menagerie.
- **Far targets do not make it faster than the robot is.** The spring asks for at most `max_velocity`, and the torque ends at `max_torque`.
- **With a filter,** the same law becomes a velocity once per control step: `position_gain / velocity_gain × (target − position)`. The filters then see a joint velocity. So a robot moves slightly differently with a filter, even where no zone is near.
- **Positions beyond the joint limits** are clamped and counted in `clamped_steps`.
- **Poses** become joint positions through the built-in inverse kinematics, which improves its last solution at every control step. After a far jump it needs about 10 steps. `missed_pose_steps` counts those in which it was more than 1 cm or 0.05 rad away from the pose. If a pose is out of reach, the arm goes as close as the inverse kinematics finds.

### Body velocity

For robots that move around as a whole. `mode = "body_velocity"` returns four numbers per robot, always as seen from the robot itself:

| Column | Meaning | Unit |
| --- | --- | --- |
| 0 | Forward | m/s |
| 1 | Sideways, to the left | m/s |
| 2 | Up | m/s |
| 3 | Turning, to the left | rad/s |

- **Not every robot can do all four.** The [robot description](robot.md#driving) has a top speed for each, and 0 means that it cannot move that way. The built-in cart drives forward and turns, the robot dog also steps sideways, and the drone can do all four. Whatever is beyond its top speeds is clamped.
- **Sudden changes become smooth ones.** The robot limits how fast its speed changes, and on wheels it comes to a stand before it goes the other way. In the [trial](../plan/other-robots.md#step-1-the-trial), sudden changes made robots fall.
- **In a protective stop** the robot brakes as hard as its description allows. A drone then hovers, and a robot with legs stays standing.

## Rules

- `act` is called once per control step for all environments together, including those that were just reset.
- `reset` is called at every control step, before `act`. When no environment starts a new episode, all its values are false.
- The command is held until the next control step.
- Commands beyond the robot's limits are clamped, and the number of clamped steps is reported.
- A value that is not a finite number ends that episode as a failure.
- The time `act` takes does not affect simulated time. A configurable delay is planned.
- A controller must not change the observation or keep it without copying.

## Safety filters

A filter provides the same parts as a controller, with two differences: it declares which command modes it accepts and which one it returns, and its `apply` step takes both the observation and the incoming command.

It returns three things:

| Result | Shape | Meaning |
| --- | --- | --- |
| Command | As its output mode | The command to use instead |
| Changed | N | Whether the filter altered the command |
| No safe command | N | Whether no command could satisfy all zones |

The last two are logged, so a user can see how often a filter steps in and how often it runs out of options.

### Built-in CBF filter

- **Accepts** joint velocity and body velocity, and returns the same kind. Joint positions and end-effector poses work too, because they have [become joint velocities](#positions-and-poses) by then.
- **What it does:** picks the joint velocity closest to the requested one that keeps clearance from shrinking too fast for every valid link and zone pair: at most `approach_rate` times what is left, per second. It accounts for the zone's own motion and knows that a joint at its end stop cannot move further.
- **When no safe velocity exists,** it reports that. An arm then stands still. That is not always safe, because a moving human can still reach it. The safety monitor and the metrics cover that case.
- **`approach_rate`** (default 5 per second) is the main setting. Low values are cautious, high values allow closer and faster motion.
- **Robots that follow a body velocity** differ in two ways. The rate is never higher than what their acceleration and brakes can follow, 1.5 per second for the cart, 2 for the drone and 3 for the robot dog. And when nothing is safe, they get out of the way as well as they can, instead of standing in it. Zones that stand still come first, so a person who walks at a cart cannot drive it into one.
- **With people,** a lower rate helps such a robot. It starts to react at a distance of walking speed divided by rate, so 1.4 m at 1 per second.
- **`buffer`** (default 5 mm) is kept free in addition, because motors follow a command slightly late. A drone follows much later, so give it about 6 cm, as `examples/drone_filter.yaml` does. Legs swing out while walking, which the filter does not foresee, so `examples/walker_filter.yaml` has 12 cm.

**What you can rely on.** Zones that stand still and are always active are not violated, as long as the episode starts at least the buffer away from them. In a check during stage 2 this held in all of 22,752 episodes, and later for [carts](../plan/other-robots.md#step-3-wheels) [drones](../plan/other-robots.md#step-4-drones) and [legs](../plan/other-robots.md#step-5-legs). It cannot hold for zones that appear around the robot, or for a person who moves toward it faster than it can get away. Where the person was last seen can also be 30 ms old, so give their zone a `margin`.

### Writing your own filter

```python
import torch

from hrisim.robot import Filter, Filtered


class SlowNearZones(Filter):
    """Slows the whole robot down when any link comes close to a zone."""

    groups = ("zones",)

    class Params(Filter.Params):
        distance: float = 0.2

    def apply(self, observation, command):
        nearest = observation.zones.clearance.amin(dim=(1, 2))
        share = (nearest / self.params.distance).clamp(0, 1)
        return Filtered(command * share[:, None], share < 1, torch.zeros_like(share, dtype=torch.bool))
```

A filter that protects exactly, like the built-in one, needs [`zones.planes`](observation.md#zones-as-flat-limits). These have only fixed margins. Set `fixed_margins = True` in such a filter, and the config check refuses it together with zones that have a [`separation`](zones.md#margins-that-depend-on-speed).

Torque controllers such as operational-space control cannot use this filter. Combining them is rejected when the config is checked. A torque-level filter is future work.

## Controllers that ship as examples

| Name | Mode | Purpose |
| --- | --- | --- |
| `joint_pd` | Joint velocity | The simplest working controller, and the one to pair with the CBF filter |
| `osc` | Joint torque | Operational-space control. Shows the torque path and the `model` group |
| `drive_to` | Body velocity | Turns to the task's target and drives or flies straight there. It does not plan a way around anything |
| `mppi` | Joint velocity | *Planned:* a batched predictive controller |
| `policy` | Any | *Planned:* loads a trained policy |

`joint_pd` and `osc` follow the task's end-effector and gripper target, so both can run every built-in task for arms. `joint_pd` uses the built-in inverse kinematics to turn each new target into joint positions. It then turns the remaining position error into a velocity command, and the joint layer tracks that velocity.

`osc` wraps Newton's operational-space controller and feeds it the `model` group. It pulls the end effector toward the target like a spring and keeps the elbow near the home pose without disturbing the end effector. That needs more than six joints. With exactly six, the end effector already decides where the elbow is.

| Setting of `osc` | Meaning | Default |
| --- | --- | --- |
| `stiffness` | How strongly the end effector is pulled toward the target, in 1/s². Damping is set so that it does not overshoot | 100 |
| `posture_stiffness` | How strongly the joints are pulled toward the home pose, in 1/s² | 10 |
| `reach` | The pull aims at a point at most this far ahead, in meters, which limits the speed | 0.05 |

| Setting of `drive_to` | Meaning | Default |
| --- | --- | --- |
| `gain` | Speed per meter that is left, in 1/s | 1.5 |
| `turn_gain` | Turning speed per radian that the robot looks the wrong way, in 1/s | 3 |

## Controllers that cannot run as a batch

A controller written for a single robot can run through a wrapper, `SingleRobot`. It makes one of them per environment and calls them one after the other. This is slow and meant for a handful of environments, for example to try an existing controller before porting it.

```python
import numpy as np

from hrisim.robot import SingleRobot


class Homing:
    """Your controller. It knows one robot and nothing about this tool."""

    def __init__(self, home):
        self.home = np.array(home)

    def act(self, see):
        return 2.0 * (self.home - see.robot.joint_position)


class ManyHoming(SingleRobot):
    mode = "joint_velocity"

    def create(self):
        return Homing(self.context.robot.home)
```

- **`create`** returns a new controller for one robot. It can use `self.context` and `self.params`.
- **`act`** gets the same observation as any controller, but as NumPy arrays without the first dimension, so `joint_position` has 7 values. It returns one command, or a command and a gripper opening.
- **`reset`**, if your controller has it, is called without arguments before each new episode.
- **`mode` and `groups`** belong to the wrapper, as for any controller.
- Values are copies, so changing them has no effect on the simulation.

## Open decisions

| Question | Proposal |
| --- | --- |
| Which batched solver does the CBF filter use? | One with a fixed number of iterations, so cost per step is predictable. Compare candidates on the first benchmark |
