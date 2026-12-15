# Stage 3: Manipulation

**Status: done on 2026-12-15.** Part of the [plan for 0.1](README.md).

**Goal:** pick up and place an object, using two different controllers.

## Code to write

- `controllers/osc.py`: operational-space control, wrapping Newton's version.
- `physics.py`: the torque path, gripper command and task objects.
- `grasp.py`: detects a held object from contact with both fingers, and adds it as the `payload` link for zones.
- `tasks/pick_and_place.py`: the seven target steps, plus success and failure.
- `tasks/base.py`: the optional parts `objects`, `extra_observations` and `extra_metrics`.

## Automatic tests

- A zero torque command holds the arm still. `osc` reaches a pose within 5 mm.
- A held cube slips less than 5 mm during a 5-second lift and move.
- Each target step advances when the robot gets there, not after a fixed time.
- A held object is checked against zones, and stops being checked once released.
- A dropped object ends the episode as a failure. `osc` with the CBF filter is rejected by the config check.

## Check it yourself

Run `examples/pick_and_place.yaml`, which uses `joint_pd`, and `examples/pick_and_place_osc.yaml`.

## Done when

Both controllers succeed in at least 90% of episodes with no human, and no run overflows its contact limit.

## Result

| Goal | Result |
| --- | --- |
| Both controllers succeed in at least 90% of episodes | `joint_pd` and `osc` both 100% of 3,072 episodes on 1,024 environments. A cube takes 3.9 s with `joint_pd` and 5.2 s with `osc` |
| No run overflows its contact limit | No invalid episodes in 6,144, so no overflow. In the first trial, 16 environments together had at most 432 contacts, of 1,600 allowed |
| A held cube slips less than 5 mm | At most 1.6 mm in the first trial, and below 5 mm in the test that carries it around for 5 s |
| Speed | 1.3 times real time with `joint_pd`, 1.2 with `osc`. `reach` without objects is as fast as before, 2.7 times |
| Automatic tests | 16 new ones. All 118 pass on the GPU. Without one, 117 pass and the speed test is skipped. Of 16 faults put into the code on purpose, the tests caught 14; two direct tests now catch the other two |

What was learned:

- **Newton looks for contacts up to 10 cm apart by default.** Each finger produced 32 possible contacts with the floor, so environments overflowed the limit of 100 and were marked invalid. A gap of 1 cm leaves about a quarter of that.
- **MuJoCo's soft contacts let a held cube slide.** With Newton's default stiffness the cube slid 12 to 15 mm in the fingers whenever the arm sped up, whatever its mass or friction, because friction gives way like a damper with a 20 ms time constant. Contacts as stiff as the physics step allows (a time constant of two steps) bring it under 2 mm. A higher friction ratio and MuJoCo's no-slip option changed nothing.
- **A recording must keep its arrays.** `recorded()` replays GPU work captured once. It did not keep the function that was recorded, so an array that only that function used was freed, and later replays wrote zeros into memory that the zones then used. It showed up as a held cube being measured at the robot's base. Recordings now keep their function.
- **A slow joint controller drags the cube.** Between two targets each joint moves on its own, so at low speed the cube passes close to the table and can end up off the goal. Letting go away from the goal now ends the episode as a failure instead of waiting for the timeout.
- **Torque commands do not limit speed.** A test with 20 Nm on the first joint spun the arm at three times its speed limit. The real robot would stop itself; the simulator only clamps torque.
