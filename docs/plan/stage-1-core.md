# Stage 1: Core

**Status: done on 2026-12-14.** Part of the [plan for 0.1](README.md).

**Goal:** run the `reach` task from a config file and get result files.

## Before coding

- Local git repository with a `.gitignore` and a first commit. Nothing is pushed.
- Two documents for you to review: `docs/interfaces/robot.md` (with motor inertia and link capsules) and `docs/interfaces/metrics.md`.

## Code to write

- `config.py`: `load(path)`, `check(config)` that reports all problems at once, and the resolved copy.
- `robots/franka_fr3.py`: limits, gains, motor inertia, home pose, and two capsules for links where one sticks out too far.
- `physics.py`: `build`, `step`, `reset(mask)`. Taken from the prototype, and able to run on the CPU for small tests.
- `zones.py`: the clearance kernel, plus closest points, direction, time windows and link selection.
- `observation.py`: the `meta`, `robot`, `task` and `zones` groups, calculated only when asked for.
- `controllers/base.py` and `controllers/joint_pd.py`: `act`, `reset(mask)` and inverse kinematics.
- `tasks/base.py` and `tasks/reach.py`: `reset`, `goal`, `target`, `status`, and the fair-start check.
- `loop.py`: `Simulation.step()`, with the slow loop in PyTorch and the recorded fast loop in Warp.
- `metrics.py`, `results.py`, `runner.py`: counters on the GPU, `episodes.csv`, `summary.json`, episode counting.
- `cli.py`: `hrisim check file.yaml` and `hrisim run file.yaml`.

## Automatic tests

- The prototype checks, moved into `tests/`. One stays in `prototype/` until its part exists: a cube resting on the floor (stage 3). The human's path moved to `tests/test_human.py` in stage 2.
- A config with five mistakes reports all five, each with its location.
- Environment 3 gets the same starts whether the run has 8 or 64 environments.
- The CSV has exactly environments × episodes rows. Extra episodes are left out and invalid ones are marked.
- A controller that returns an invalid number ends its episode as a failure.

## Check it yourself

`uv run hrisim run examples/reach.yaml`

## Done when

1,024 environments finish faster than real time, and at least 95% of episodes succeed with no zones.

## Result

| Goal | Result |
| --- | --- |
| Faster than real time with 1,024 environments | 3.0 times real time, with all 16 zone slots in use |
| At least 95% success without zones | 100% of 5,120 episodes |
| Automatic tests | All pass, with and without a GPU |

Speed on the RTX 4070 Super, from `uv run python benchmarks/speed.py`:

| Environments | Control step | Times real time | Memory |
| --- | --- | --- | --- |
| 1 | 2.9 ms | 3.4 | 0.2 GB |
| 256 | 2.8 ms | 3.6 | 0.2 GB |
| 1,024 | 3.4 ms | 3.0 | 0.3 GB |
| 4,096 | 6.6 ms | 1.5 | 0.6 GB |

What was learned:

- **Two capsules are worth it on six links.** The largest overhang on moving links fell from 45 to 33 mm.
- **The direction away from a zone needs care.** When a link runs through a box, two sides can be equally close, and moving away from only one gains nothing. The sides are now mixed. This matters for the safety filter in stage 2.
- **Results are written only at the end of a run.** An interrupted run keeps nothing until checkpoints arrive in stage 5.
