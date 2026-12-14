# Stage 2: Safety

**Status: not started.** Part of the [plan for 0.1](README.md).

**Goal:** add the human, and measure and prevent violations.

## First, a small test of the biggest unknown

- `benchmarks/cbf_solver.py`: one small optimization problem per robot, with 7 joint speeds and up to 160 link and zone pairs.
- Pass: under 2 ms for 1,024 robots, and the same answer as a trusted CPU solver within 0.001 rad/s.
- If it fails: use only the closest pairs for each robot, or rewrite it in Warp. We decide before going on.

## Code to write

- `human.py`: eight capsules, the `reach` and `walk_in` motions, random height, speed and delay, copied into Newton without collisions.
- `sensing.py`: holds the human at 25 Hz and recalculates clearance with the current robot.
- `monitor.py`: `log`, `stop` and `reset` modes, reaction time, braking, and separation from the human.
- `filters/base.py` and `filters/cbf.py`: `apply(observation, command)`, which also reports "changed" and "no safe command".
- `zone_behaviors.py`: `update` and `reset` for zones that follow their own path.
- `observation.py`: add the `human` and `model` groups. `metrics.py`: add violations, separation, speed near the human and protective stops.

## Automatic tests

- The controller's view of the human is never more than 30 ms old, while the monitor always uses the true position.
- A violation lasting one physics step (2 ms) is recorded.
- In stop mode, braking starts 0.1 s after the violation, within one physics step, and the robot resumes once clear.
- An arm driven straight at a fixed zone enters it without the filter and stays out with it.
- With no safe speed available, the filter commands zero and reports it.

## Check it yourself

run `examples/reach_human.yaml` with and without the filter, and compare the two summaries.

## Done when

The filter prevents all violations of fixed zones, clearly lowers those with the human, and 1,024 environments still run in real time.
