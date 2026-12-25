# Robot description

**Status: draft.** Shared conventions are in the [interfaces overview](README.md).

A robot description says what one needs to know about a robot beyond its model file. One is built in, the Franka FR3, in `src/hrisim/robot/models/franka_fr3.py`. You can [add your own](#adding-your-own-robot).

A robot is one of two kinds:

- **With a fixed base,** such as an arm. It is bolted to the origin of its environment.
- **With a free base,** such as anything on wheels or legs. It starts at the origin, facing along x, and has to carry its own weight.

*Not available yet:* driving and flying as commands of their own. Until then, a free robot is moved through its joints, for example its wheels.

## What it contains

| Part | Meaning | FR3 |
| --- | --- | --- |
| `name` | Used as `robot.type` in the config | `franka_fr3` |
| `file` | A function that gives the model file: URDF, MuJoCo's `.xml`, or USD | Downloaded by Newton on first use |
| `joints` | The joints that a controller commands. Every array of joint values uses this order. They have to follow one another in the file | 7 joints |
| `lower`, `upper` | Joint limits | From the URDF |
| `max_velocity`, `max_torque` | Commands beyond these are clamped | From the URDF |
| `deceleration` | How hard each joint brakes in a protective stop, in rad/s² | 10 |
| `motor_inertia` | Inertia of each motor, seen at its joint | 0.3 for joints 1 to 4, 0.11 for 5 to 7 |
| `velocity_gain` | How strongly each joint corrects its speed | 100 for joints 1 to 4, 30 for 5 to 7 |
| `home` | Joint positions at reset, unless the config says otherwise | Gripper pointing down |
| `links` | The links that zones check, with their capsules | See below |

These have a default and can be left out:

| Part | Meaning | Default | FR3 |
| --- | --- | --- | --- |
| `fixed_base` | Whether the base is bolted down | Yes | Yes |
| `start_height` | Height of a free base at the start | 0 | Not used |
| `compensated` | The joints that the robot itself keeps from sinking under their weight, so that its controller does not have to. Many real arms do this in their firmware. A tuple of joint names, `()` for none | All with a fixed base, none with a free one | All |
| `floor` | Height of the floor that people walk on, seen from the robot's origin | 0 | −0.75, because it stands on a table |
| `end_effector` | The body whose pose counts as the end effector | None | Between the fingertips |
| `finger_*` | The gripper's joints, travel, inertia and gains. The links of its two fingers must be called `left_finger` and `right_finger`, and the last link `payload` | No gripper | 40 mm per finger |

Speed, path and jerk in the [metrics](metrics.md) are those of the end effector, or of the base if there is none.

**What a robot lacks, others cannot use.** A task or controller names what it relies on in `needs`, and the config check refuses a robot without it. The built-in tasks and controllers all need an arm: a fixed base and an end effector.

**Motor inertia matters.** Robot files often leave it out, and the FR3 file does too. Without it the light wrist joints chatter and the arm misses its goal, as the [first test](../first-test.md#what-was-learned) showed.

## Links

These names are used in `zones.items[].links`.

`base`, `link_1` to `link_7`, `hand`, `left_finger`, `right_finger`, `payload`

- **`base`** never moves, which its description says with `still=True`. Zones ignore such a link unless they name it. Never use it for a robot with a free base.
- **`payload`** is always the last link. It stands for the held object, a capsule around it, and is not checked while nothing is held. An object counts as held while both fingers touch it.

## Link capsules

Zones do not measure the detailed mesh. Each link is covered by one or two capsules, which makes the calculation fast and smooth.

- **They always cover the whole link,** so no violation is missed.
- **They stick out a little,** so a violation can be reported before the real link touches the zone. For the FR3 this is at most 33 mm on the links that move, and 55 mm on the base.
- **A link gets a second capsule** when that makes the fit at least 7 mm tighter. For the FR3 these are the base, links 3, 5, 6 and 7, and the hand.

A link with two capsules still counts as one link. Its clearance is the smaller of the two.

The capsules are fitted from the collision meshes and stored as numbers. To fit them again:

```sh
uv run python -m hrisim.robot.fit franka_fr3
```

## Adding your own robot

This is a small cart with two driven wheels, from its model file to a run. Save the three files next to each other.

`cart.xml`, the model in MuJoCo's format:

```xml
<mujoco model="cart">
  <worldbody>
    <body name="box">
      <freejoint/>
      <geom type="box" size="0.25 0.17 0.08" pos="0 0 0.06" mass="20"/>
      <!-- Two balls that slide over the floor. Of two touching surfaces the larger friction counts, unless one has priority. -->
      <geom type="sphere" size="0.03" pos="0.2 0 -0.05" mass="0.1" friction="0.001" priority="1"/>
      <geom type="sphere" size="0.03" pos="-0.2 0 -0.05" mass="0.1" friction="0.001" priority="1"/>
      <body name="left_wheel" pos="0 0.2 0">
        <joint name="left" axis="0 1 0"/>
        <geom type="cylinder" size="0.08 0.02" euler="90 0 0" mass="1"/>
      </body>
      <body name="right_wheel" pos="0 -0.2 0">
        <joint name="right" axis="0 1 0"/>
        <geom type="cylinder" size="0.08 0.02" euler="90 0 0" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
```

`my_cart.py`, its description, with a task and a controller that suit it:

```python
import math
from pathlib import Path

import torch

from hrisim.robot import Controller
from hrisim.robot import Link, Robot
from hrisim.scenario import Task

RADIUS, HALF_TRACK = 0.08, 0.2  # of the wheels, and half the distance between them, in meters
WHEEL = (((0, -0.02, 0), (0, 0.02, 0), 0.081),)

CART = Robot(
    name="cart",
    file=lambda: Path(__file__).with_name("cart.xml"),
    fixed_base=False,
    start_height=RADIUS,
    joints=("left", "right"),
    lower=(-math.inf, -math.inf),  # wheels turn as far as they like
    upper=(math.inf, math.inf),
    max_velocity=(20.0, 20.0),
    max_torque=(20.0, 20.0),
    deceleration=40.0,
    motor_inertia=(0.02, 0.02),
    velocity_gain=(10.0, 10.0),
    home=(0.0, 0.0),
    links=(
        Link("box", "box", (((-0.13, 0, 0.05), (0.13, 0, 0.05), 0.23),)),
        Link("left_wheel", "left_wheel", WHEEL),
        Link("right_wheel", "right_wheel", WHEEL),
    ),
)


class GoTo(Task):
    """Drive to a random place up to 2 m away in x and y."""

    def __init__(self, context, params):
        super().__init__(context, params)
        self.place = torch.zeros(context.num_envs, 3, device=context.device)
        self.level = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=context.device).expand(context.num_envs, 4)

    def reset(self, starting, random):
        self.place[:, :2] = torch.where(starting[:, None], 4 * random.uniform(2) - 2, self.place[:, :2])

    def goal(self):
        return self.place, self.level

    def status(self, observation):
        there = (observation.robot.base_position - self.place)[:, :2].norm(dim=1) < 0.1
        return there, torch.zeros_like(there)


class Drive(Controller):
    """Turns toward the goal and drives. It returns the speed of both wheels."""

    def act(self, observation):
        robot, away = observation.robot, observation.task.goal_position - observation.robot.base_position
        x, y, z, w = robot.base_orientation.unbind(1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        error = torch.atan2(away[:, 1], away[:, 0]) - heading
        error = torch.atan2(error.sin(), error.cos())  # the short way round
        forward = away[:, :2].norm(dim=1).clamp(max=1.0) * error.cos().clamp(min=0)
        sideways = 3 * HALF_TRACK * error.clamp(-1, 1)
        return torch.stack([forward - sideways, forward + sideways], 1) / RADIUS
```

`my_cart.yaml`, a run in which a person walks by:

```yaml
schema: 1
run: {name: cart, seed: 1, num_envs: 64, episodes_per_env: 2, episode_length_s: 10}
robot: {type: my_cart:CART}
task: {type: my_cart:GoTo}
controller: {type: my_cart:Drive}
human: {type: scripted, motion: walk_in, speed: 1.0}
zones:
  items:
    - {name: person, attach_to: human, margin: 0.1}
```

```sh
uv run hrisim run my_cart.yaml
```

- **The capsules** can be calculated instead of guessed. This prints them for every link: `uv run python -m hrisim.robot.fit my_cart:CART`.
- **On the website** use `type: CART`, `GoTo` and `Drive`, after starting it with `hrisim serve --allow my_cart:CART --allow my_cart:GoTo --allow my_cart:Drive`.
- **An arm on the cart** is one robot whose joints are the wheels and the arm's joints, in this order in the file. Name the arm's joints in `compensated`, otherwise the arm sinks. It needs a controller and a task of its own for now.
- **An arm** needs no task or controller of its own. Describe it with `end_effector`, and `reach`, `joint_pd` and the CBF filter work with any number of joints, and `osc` with six or more.

## Open decisions

| Question | Proposal |
| --- | --- |
| How does a robot say how it drives, walks or flies? | With a command of its own, such as a body velocity, that the simulator turns into motor commands. See the [plan](../plan/other-robots.md) |
