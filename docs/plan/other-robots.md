# Plan for other robots

The same tool should test any robot around zones and people, not only arms. One kind of robot at a time, and arms keep working throughout.

| Step | Goal | Status |
| --- | --- | --- |
| 1. Trial | Can Newton move wheels, a drone and legs fast and stable enough? | Done on 2026-12-25 |
| 2. General core | The code no longer assumes an arm. Your own robots, with a fixed or a free base | Done on 2026-12-25 |
| 3. Wheels (0.2) | A driving command, going to places, and a safety filter that knows how far a robot needs to stop | Not started |
| 4. Drones (0.3) | A flying command and a flight controller. The protective stop means hovering | Not started |
| 5. Legs (0.4) | A walking robot with a ready-made policy that follows the driving command | Not started |

Left out: several robots per environment, training, uneven ground, cameras and lidar, arms on moving bases.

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
