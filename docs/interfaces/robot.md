# Robot description

**Status: draft.** Shared conventions are in the [interfaces overview](README.md).

A robot description says what one needs to know about a robot beyond its model file. Four are built in, in `src/hrisim/robot/models/`: the Franka FR3, an arm; `cart`, a small cart with two driven wheels that is not a real product; `crazyflie_2`, a drone that weighs 27 grams; and `unitree_go2`, a robot dog that weighs 15 kg. You can [add your own](#adding-your-own-robot).

A robot is one of two kinds:

- **With a fixed base,** such as an arm. It is bolted to the origin of its environment.
- **With a free base,** such as anything on wheels or legs, or in the air. It starts at the origin, facing along x, unless the [config](run-config.md#robot) says otherwise, and has to carry its own weight. If its description says how it [drives](#driving), controllers can command its speed as a whole.

## What it contains

| Part | Meaning | FR3 |
| --- | --- | --- |
| `name` | Used as `robot.type` in the config | `franka_fr3` |
| `file` | A function that gives the model file: URDF, MuJoCo's `.xml`, or USD | Downloaded by Newton on first use |
| `links` | The links that zones check, with their capsules | See below |

A robot with motors at its joints also needs these. A drone leaves them out:

| Part | Meaning | FR3 |
| --- | --- | --- |
| `joints` | The joints that a controller commands. Every array of joint values uses this order. They have to follow one another in the file | 7 joints |
| `lower`, `upper` | Joint limits | From the URDF |
| `max_velocity`, `max_torque` | Commands beyond these are clamped | From the URDF |
| `deceleration` | How hard each joint brakes in a protective stop, in rad/s² | 10 |
| `motor_inertia` | Inertia of each motor, seen at its joint | 0.3 for joints 1 to 4, 0.11 for 5 to 7 |
| `velocity_gain` | How strongly each joint corrects its speed | 100 for joints 1 to 4, 30 for 5 to 7 |
| `position_gain` | How strongly each joint is pulled to a [commanded position](controller.md#positions-and-poses), in newton meters per radian. `velocity_gain` is its damping. Only needed for arms that follow positions or poses | 1000 for joints 1 to 4, 300 for 5 to 7 |
| `home` | Joint positions at reset, unless the config says otherwise | Gripper pointing down |

These have a default and can be left out:

| Part | Meaning | Default | FR3 |
| --- | --- | --- | --- |
| `fixed_base` | Whether the base is bolted down | Yes | Yes |
| `start_height` | Height of a free base at the start | 0 | Not used |
| `compensated` | The joints that the robot itself keeps from sinking under their weight, so that its controller does not have to. Many real arms do this in their firmware. A tuple of joint names, `()` for none | All with a fixed base, none with a free one | All |
| `floor` | Height of the floor that people walk on, seen from the robot's origin | 0 | −0.75, because it stands on a table |
| `driving` | How it follows a body velocity, see [driving](#driving) | None, only its joints can be commanded | None |
| `rotors` | Its propellers, see [flying](#flying) | None, it does not fly | None |
| `walking` | How it moves its legs, see [walking](#walking) | None, it does not walk | None |
| `end_effector` | The body whose pose counts as the end effector | None | Between the fingertips |
| `finger_*` | The gripper's joints, travel, inertia and gains. The links of its two fingers must be called `left_finger` and `right_finger`, and the last link `payload` | No gripper | 40 mm per finger |

Speed, path and jerk in the [metrics](metrics.md) are those of the end effector, or of the base if there is none.

**What a robot lacks, others cannot use.** A task or controller names what it relies on in `needs`, and the config check refuses a robot without it. `reach`, `pick_and_place`, `joint_pd` and `osc` need an arm: a fixed base and an end effector. `go_to` and `drive_to` need a robot that drives, flies or walks.

**Motor inertia matters.** Robot files often leave it out, and the FR3 file does too. Without it the light wrist joints chatter and the arm misses its goal, as the [first test](../first-test.md#what-was-learned) showed.

## Driving

`driving` says how a robot follows a [body velocity](controller.md#body-velocity). Each part has one number for each of the four directions: forward, sideways, up and turning.

| Part | Meaning | Cart |
| --- | --- | --- |
| `top_speed` | In m/s, and rad/s for turning. 0 means that it cannot move that way | 1 forward, 2 turning |
| `acceleration` | How much faster it can get per second | 1.5 forward, 6 turning |
| `braking` | How much slower it can get per second, also in a protective stop | 3 forward, 8 turning |
| `wheels` | One row per joint: how fast it turns, in rad/s, for a speed of 1 in each direction | From the wheels' radius and distance |

From this the robot's firmware makes smooth wheel speeds, and the safety filter knows how fast the robot can stop or get away. The cart needs 17 cm to stop from 1 m/s, plus what it drives during the monitor's reaction time.

A robot is refused if its wheels are too slow for its top speeds.

## Flying

A drone has `driving` too, without `wheels`, and `rotors` in addition. Its model file must have exactly one body.

| Part of `rotors` | Meaning | Crazyflie 2 |
| --- | --- | --- |
| `places` | x and y of each rotor on the body, in meters. All push along the body's up axis | Four, 3.25 cm to each side |
| `twists` | How strongly each one turns the body to the left, in newton meters per newton. Rotors that spin the other way have a minus | 0.006, alternating |
| `max_thrust` | Of each one, in newtons | 0.15 |
| `lag` | Seconds that the thrust is behind what is wanted | 0.02 |

- **The flight controller comes with the tool,** in the robot's firmware. It turns the wanted speed into a tilt, the tilt into a turning rate, and that into a thrust for each rotor. Its settings follow from `lag`, so there is nothing to tune.
- **A drone follows a sideways command late,** because it has to lean first: six times the `lag`, 0.12 s for the Crazyflie. The [filter](controller.md#built-in-cbf-filter) needs a larger `buffer` for that.
- **In a protective stop** it brakes and then hovers. The Crazyflie needs 0.7 m to stop from 2 m/s.
- **It starts hovering** at `start_height`, or at the height in the [config](run-config.md#robot). There is no take-off or landing.
- **The air is still.** There is no wind, no drag, and no cushion of air above the floor.
- **How good the Crazyflie's numbers are:** mass and inertia were measured by others and come from MuJoCo Menagerie. The largest thrust, the twists and the lag are estimates, and its shapes are rough.

A robot is refused if its rotors cannot turn it in every direction, or are too weak to climb while it leans.

## Walking

A robot with legs has `driving` too, without `wheels`, and `walking` in addition. A policy, meaning a small neural network that was trained elsewhere, decides how it moves its legs. Nothing is trained here.

| Part of `walking` | Meaning | Unitree Go2 |
| --- | --- | --- |
| `policy` | A function that gives the network's file, saved with TorchScript. It may only have linear layers with ELU between them | The one that comes with Newton's model of the robot |
| `rate_hz` | How often it decides | 50 |
| `action_scale` | How far a joint should be away from `home`, in radians, for each 1 that the policy says | 0.25 |
| `stiffness` | How strongly each joint is pulled there, in newton meters per radian. `velocity_gain` is its damping | 50 |

The policy sees these numbers in this order, all as seen from the robot, and answers with one number per joint:

1. How fast its base moves (3 numbers) and turns (3)
2. Which way is down (3)
3. The wanted speed: forward, sideways, turning (3)
4. For every joint: its distance from `home`, then its speed, then what the policy said last

- **It runs in the robot's firmware,** at its own rate, however often your controller runs. `physics.rate_hz` has to be a whole multiple of that rate.
- **It follows a command only roughly.** The Go2 walks at up to 1.0 m/s when told to walk at 0.8. Sideways and turning are off by up to a tenth, or a quarter when it does several things at once.
- **Without a command it stands still** and does not step on the spot. In a protective stop it does the same, and needs about 30 cm to stop from top speed.
- **Its legs swing out** beyond what the base does. The [filter](controller.md#built-in-cbf-filter) needs a larger `buffer` for that.
- **The floor is flat,** and the policy knows its speed and tilt exactly. A real robot has to estimate them.
- **Where the Go2 comes from:** model and policy are from Newton's collection, under the BSD 3-clause and the Apache 2.0 license, and are downloaded on first use. The top speeds are the ones tested here. The real robot is faster.

A robot is refused if its policy does not fit the number of its joints.

## Links

These are the names for the FR3. The cart has `box`, `left_wheel` and `right_wheel`, the drone only `body`. The Go2 has `trunk`, and `hip`, `thigh` and `shin` for each leg, such as `front_left_hip` or `rear_right_shin`. They are used in `zones.items[].links`.

`base`, `link_1` to `link_7`, `hand`, `left_finger`, `right_finger`, `payload`

- **`base`** never moves, which its description says with `still=True`. Zones ignore such a link unless they name it. Never use it for a robot with a free base.
- **`payload`** is always the last link. It stands for the held object, a capsule around it, and is not checked while nothing is held. An object counts as held while both fingers touch it.

## Link capsules

Zones do not measure the detailed mesh. Each link is covered by one or two capsules, which makes the calculation fast and smooth.

- **They always cover the whole link,** so no violation is missed.
- **They stick out a little,** so a violation can be reported before the real link touches the zone. For the FR3 this is at most 33 mm on the links that move, and 55 mm on the base.
- **A link gets a second capsule** when that makes the fit at least 7 mm tighter. For the FR3 these are the base, links 3, 5, 6 and 7, and the hand.

- **The drone is one ball** of 7 cm radius, because that looks the same however it leans. The drone is flat, so above and below it the ball sticks out by almost 6 cm.
- **The Go2's capsules** cover its head, its feet and its cover too. They stick out by at most 44 mm on the legs, and 80 mm above and below the trunk.

A link with two capsules still counts as one link. Its clearance is the smaller of the two.

The capsules are fitted from the collision meshes and stored as numbers. To fit them again:

```sh
uv run python -m hrisim.robot.fit franka_fr3
```

The Go2 looks larger than what can collide, so its built-in capsules are larger than what this command gives.

## Adding your own robot

This is a small cart with two driven wheels, from its model file to a run. It is the same as the built-in one. Save the three files next to each other.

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

`my_cart.py`, its description:

```python
import math
from pathlib import Path

from hrisim.robot import Driving, Link, Robot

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
    driving=Driving(
        top_speed=(1.0, 0.0, 0.0, 2.0),  # forward and turning. It cannot move sideways
        acceleration=(1.5, 0.0, 0.0, 6.0),
        braking=(3.0, 0.0, 0.0, 8.0),
        wheels=((1 / RADIUS, 0.0, 0.0, -HALF_TRACK / RADIUS), (1 / RADIUS, 0.0, 0.0, HALF_TRACK / RADIUS)),
    ),
    links=(
        Link("box", "box", (((-0.13, 0, 0.05), (0.13, 0, 0.05), 0.23),)),
        Link("left_wheel", "left_wheel", WHEEL),
        Link("right_wheel", "right_wheel", WHEEL),
    ),
)
```

`my_cart.yaml`, a run in which a person walks back and forth:

```yaml
schema: 1
run: {name: cart, seed: 1, num_envs: 64, episodes_per_env: 2, episode_length_s: 10}
robot: {type: my_cart:CART, start_heading: {min: -3.14, max: 3.14}}
task: {type: go_to, params: {area: [-2, 2, -2, 2]}}
controller: {type: drive_to}
human: {type: scripted, motion: walk_across, speed: 1.0}
zones:
  items:
    - {name: person, attach_to: human, margin: 0.15}
```

```sh
uv run hrisim run my_cart.yaml
```

- **The capsules** can be calculated instead of guessed. This prints them for every link: `uv run python -m hrisim.robot.fit my_cart:CART`.
- **On the website** use `type: CART`, after starting it with `hrisim serve --allow my_cart:CART`.
- **A robot with other wheels,** such as one that can move sideways, needs only another `wheels` table and top speeds.
- **Wheel by wheel:** a controller with `mode = "joint_velocity"` can still command each wheel by itself.
- **An arm on the cart** is one robot whose joints are the wheels and the arm's joints, in this order in the file. Name the arm's joints in `compensated`, otherwise the arm sinks. It needs a controller and a task of its own for now.
- **An arm** needs no task or controller of its own. Describe it with `end_effector`, and `reach`, `joint_pd` and the CBF filter work with any number of joints, and `osc` with six or more.
