# Plan for version 0.1

Five stages. Each one can be tested and checked on its own.

| Stage | Goal | Status |
| --- | --- | --- |
| [1. Core](stage-1-core.md) | Run the `reach` task from a config file and get result files. | Done on 2026-12-14 |
| [2. Safety](stage-2-safety.md) | Add the human, and measure and prevent violations. | Done on 2026-12-15 |
| [3. Manipulation](stage-3-manipulation.md) | Pick up and place an object, using two different controllers. | Done on 2026-12-15 |
| [4. Website](stage-4-website.md) | Start, stop, watch and compare runs in the browser. | Done on 2026-12-20 |
| [5. Release](stage-5-release.md) | Someone else can install it, trust it and continue a stopped run. | Done on 2026-12-20, containers not tried |

## Rules for every stage

- It ends with a command you can run yourself and a set of automatic tests. The next stage starts only when both pass.
- Earlier tests keep running, so a later stage can't quietly break an earlier one.
- All code goes in `src/hrisim/`, tests in `tests/`, example runs in `examples/`.
- `uv run pytest` runs everything. Speed tests are marked `gpu` and run on your machine only.

## Left out of 0.1

Training, cameras, motion capture, a second robot, config sweeps and torque-level filtering.
