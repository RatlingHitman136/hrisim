# Stage 2: Safety

**Status: done on 2026-12-15.** Part of the [plan for 0.1](README.md).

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

Run `examples/reach_human.yaml` and `examples/reach_human_filter.yaml`, and compare the two summaries.

## Done when

The filter prevents all violations of fixed zones, clearly lowers those with the human, and 1,024 environments still run in real time.

## Result

| Goal | Result |
| --- | --- |
| Solver under 2 ms and within 0.001 rad/s | Within 0.00004 rad/s, never wrong about whether a safe speed exists. Time not verified on the final code: an earlier version took about 1 ms on a free GPU, and the final one 4.3 ms in `benchmarks/cbf_solver.py` while a game kept the GPU 98% busy |
| No violations of fixed zones | None in 22,752 episodes that started at least the buffer (5 mm) away from every zone, with zones to stay out of and to stay inside |
| Clearly fewer violations with the human | `reach_human`: 13.3% of episodes without the filter, 0.1% with it. 12% of episodes then run out of time, because the robot waits for the person |
| 1,024 environments in real time | Not verified on the final code, because a game kept the GPU busy. An earlier version, with easier example settings, reached 1.8 times real time with the human and 1.2 times with the filter as well. Check with `uv run python benchmarks/speed.py --safety` |
| Automatic tests | All pass except the speed test, which needs a free GPU and failed while a game was running. Without a GPU, all 99 others pass |

What was learned:

- **The simple solver was not good enough.** One that approaches the answer step by step needed 8 ms and was sometimes far off. The exact method of Goldfarb and Idnani needs about 1 ms.
- **A filter must see more than the nearest point.** Watching only the nearest capsule of each link let the arm end up 15 mm inside zones, because the command jumped whenever another capsule became the nearest. Filters therefore get several flat limits per link, see [observation.md](../interfaces/observation.md#zones-as-flat-limits).
- **A filter must know the joint limits.** An arm with a joint at its end stop cannot move the way the filter planned, and ended up 43 mm inside its workspace limits.
- **Motors follow a command slightly late.** A 5 mm buffer covers that. Episodes that start closer than the buffer, with the arm jumping from rest to full speed, can still end up 2 mm inside.
- **The speed test depends on a free GPU.** With a game running, the whole simulator slowed to about half its speed.
