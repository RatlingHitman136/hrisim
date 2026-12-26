# Plan for other robots

The same tool should test any robot around zones and people, not only arms. One kind of robot at a time, and arms keep working throughout.

| Step | Goal | Status |
| --- | --- | --- |
| 1. Trial | Can Newton move wheels, a drone and legs fast and stable enough? | Done on 2026-12-25 |
| 2. General core | The code no longer assumes an arm. Your own robots, with a fixed or a free base | Done on 2026-12-25 |
| Split | `robot/` and `simulator/` are separate, with a test that keeps them so | Done on 2026-12-25 |
| 3. Wheels (0.2) | A driving command, going to places, and a safety filter that knows how fast a robot can stop or get away | Done on 2026-12-26 |
| 4. Drones (0.3) | A flying command and a flight controller. The protective stop means hovering | Not started |
| 5. Legs (0.4) | A walking robot with a ready-made policy that follows the driving command | Not started |

Left out: several robots per environment, training, uneven ground, cameras and lidar. An arm on a cart is a step of its own, best right after wheels, because it has to follow a driving command and a joint command at once.

## Step 1: the trial

Three robots in throwaway code, with the physics settings, zones and walking person of this tool. Each went to random places for 15 seconds, then straight ahead, then stopped.

| 1,024 robots each | Two-wheeled box | Crazyflie 2 drone | Unitree Go2, walking |
| --- | --- | --- | --- |
| Fell or crashed | 0 | 0 | 17 |
| Speed reached, of wanted | 1.0 of 1.0 m/s | 1.92 of 2.0 m/s | 0.94 of 0.8 m/s |
| Distance to stop from there | 9 cm | 62 cm | 28 cm |
| Times real time, 1,024 robots | 2.7 | 1.9 | 2.4 |
| Times real time, 4,096 robots | 1.3 | 1.2 | 1.1 |

For comparison, the arm with zones runs at 2.7 times real time with 1,024 environments and 1.3 with 4,096. The walking robot decides 50 times per second, the others 100 times.

What it means for the next steps:

- **The physics settings can stay.** With the settings that the walking policy's own example uses, more robots fell: 51 instead of 17.
- **Wanted speeds must not jump.** With sudden changes, 95 of the walking robots fell instead of 17. So each robot needs a limit on how fast its command changes.
- **One safety margin does not fit all.** The drone needs 62 cm to stop from 2 m/s, the wheels 9 cm from 1 m/s. The filter has to know that distance.
- **The drone's flight controller** also works at the controller's 100 Hz, at least for gentle flight.
- **Of two touching surfaces, the larger friction counts** in MuJoCo, unless one has priority. Sliding parts have to say so.
- **The walking policy** is an ONNX file, which needs one more package.

## Step 2: the general core

- A robot description no longer needs a gripper or an end effector, and its base can be free.
- Observations have the pose and speed of the base. Fields that a robot does not have give an error that says so.
- Metrics, the live view and zones follow the base of a robot without an end effector. People walk on the robot's floor.
- The safety filter works with any number of joints, and `osc` with six or more.
- Tasks and controllers name what they need from a robot, and the config check refuses what cannot work.

| Goal | Result |
| --- | --- |
| Arms behave as before | All six examples give the same episodes, starts, results and violations, 26,624 in total. Values differ by less than 0.001%, except where the gripper holds the cube, up to 1.3% |
| Arms are as fast as before | 3.63 ms per control step, was 3.65. With the person and the filter 6.55 ms, was 6.53 |
| Your own robot works | The cart in the [guide](../interfaces/robot.md#adding-your-own-robot) runs, stops, is measured, recorded and replayed. The tests take it from the page itself. An arm with six joints works with everything built in |
| Automatic tests | 175 in total. Of 16 faults put into the new code on purpose, the tests caught 15; after one stronger check they catch all |

## The split between robot and simulator

Before the first new robot, the code was sorted by [what would also exist on a real robot](../architecture.md#two-sides-robot-and-simulator). Steps 3 to 5 work exactly at this border: a robot's own way to move and to stop goes into its firmware, `robot/drive.py`.

| Goal | Result |
| --- | --- |
| Everything behaves as before | 29,696 episodes with the same starts, results, violations and protective stops: the six examples, and two runs in which the protective stop acts |
| As fast as before | 3.67 ms per control step, was 3.65. With the person and the filter 6.54 ms, was 6.55 |
| Gravity compensation is a setting of the robot | An arm on the cart now holds itself up while the cart rests on its wheels |
| Automatic tests | 185 in total. Of 14 faults put into the split parts on purpose, the tests caught 12; after two more checks they catch all |
| Memory | 0.06 GB more with 1,024 environments, because the kinematics have a model of their own |

## Step 3: wheels

- **Command:** a [body velocity](../interfaces/controller.md#body-velocity), meaning forward, sideways, up and turning. The robot description says which of these it can do, how fast, and how quickly it can change. The firmware makes sudden commands smooth and brakes in a protective stop.
- **Built in:** the robot `cart`, the task `go_to`, the controller `drive_to`, random start places and headings, and the examples `cart.yaml` and `cart_filter.yaml`.
- **Surroundings:** solid [obstacles](../interfaces/run-config.md#obstacles), and a person who walks back and forth.
- **Results:** collisions with obstacles and energy. Tipping over is a failure.
- **3D view:** a robot that moves around stays in the middle, and everything else moves past it.

| Goal | Result |
| --- | --- |
| The filter prevents violations of fixed zones | 0 of 5,120 episodes entered the zone around the shelf. Without the filter 1,520 did, and 1,187 hit the shelf |
| It clearly lowers those with the person | 383 of 5,120 episodes instead of 892 |
| Arms behave as before | In all 26,624 episodes of the six examples the result, the violation and the random draws are the same, and so are 3,072 with a protective stop. On the CPU every value is identical |
| 1,024 carts run in real time | 1.75 times real time, 5.7 ms per control step, with obstacle, person and filter |
| Arms are as fast as before | 3.61 ms per control step, was 3.60. With the person and the filter 6.8 ms, was 6.5, because the person has legs now |
| Automatic tests | All 207 pass on the GPU, and the 205 that do not measure speed also on the CPU. Of 22 faults put into the new code on purpose, the tests caught 19; after three more checks they catch all |

What was learned:

- **The person had no legs.** Their lowest point was 83 cm above the floor, so carts drove through below. Now they have two, which swing while walking. A zone around the whole person therefore takes ten slots instead of eight.
- **Standing still is a poor answer to somebody who walks at you.** In a smaller test, 58 of 384 episodes had a violation with it, compared with 73 without a filter. Getting out of the way as well as possible brings that down to 21.
- **The remaining ones** are people who walk straight at a cart. They reach 1.4 m/s, the cart 1 m/s, and it cannot step aside.
- **Getting away takes acceleration.** The filter's rate is therefore limited by how fast the robot can speed up, not only by its brakes.
- **Carts that do not arrive mostly have the shelf in their way.** With the filter 70% arrive within 20 s, without it 78%. `drive_to` goes straight and plans no way around, and the filter only keeps it from getting too close.
- **Moving the camera along spoils the mouse.** While the cart drove, the view turned by a third of what it should and did not zoom at all. Now the drawn scene moves and the camera stays.

Still open:

- **The torque of a joint is reported too high while it speeds up.** The physics engine takes it from before the step. `energy_j` corrects this. `effort_n2m2s` and `robot.joint_torque` do not yet, and for the arm the effort is 11 to 12% too high, as it was in 0.1.
