# Stage 3: Manipulation

**Status: not started.** Part of the [plan for 0.1](README.md).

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

run `examples/pick_and_place.yaml` once with `joint_pd` and once with `osc`.

## Done when

Both controllers succeed in at least 90% of episodes with no human, and no run overflows its contact limit.
