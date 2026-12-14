# First test

Run on 2026-12-14 to check that the [architecture](architecture.md) works before building it. The code is in `prototype/` and is meant to be replaced.

```sh
uv run python prototype/first_test.py   # checks and speed, about 1.5 minutes
uv run python prototype/viewer.py       # live view at http://localhost:8000, stop with Ctrl+C
```

## What was simulated

Each environment has a Franka FR3, a cube resting on the floor, and one capsule that moves like a forearm. The arm moves to random joint positions. All 16 zone slots are in use and contacts are on. Physics runs at 500 Hz and the controller at 100 Hz.

Not included: tasks, the CBF filter, `osc`, grasping, the full human, 25 Hz sensing, and saving results.

## Speed

RTX 4070 Super, Newton 1.9.0. One control step covers 10 ms of simulated time.

| Environments | Time per control step | Faster than real time | GPU memory |
| --- | --- | --- | --- |
| 1 | 2.2 ms | 4.6 times | 0.2 GB |
| 256 | 2.4 ms | 4.1 times | 0.3 GB |
| 1,024 | 3.2 ms | 3.1 times | 0.8 GB |
| 4,096 | 7.2 ms | 1.4 times | 2.7 GB |

Between runs, the times differ by roughly 10 to 15%. This is where the time goes with 1,024 environments, each part measured on its own:

| Part | Time |
| --- | --- |
| Physics | 2.3 ms |
| Reset | 0.4 ms |
| Zones and monitor | 0.4 ms |
| Gravity compensation | 0.1 ms |
| Controller | Under 0.1 ms |

## Checks

| Check | Result | Limit |
| --- | --- | --- |
| Clearance matches a slow 64-bit CPU version, 4,000 random cases | Within 0.007 mm | 0.1 mm |
| Arm stays up without motors, by gravity compensation alone | Moves 0.000° in 1 s, against 152° without it | 1° |
| Arms reach their goal | Within 0.002 rad after 2 s | 0.02 rad |
| Cubes rest on the floor | Within 0.1 mm | 1 mm |
| The recorded loop does the same as the normal one | Within 0.00000001 | 0.001 |
| A reset leaves other environments alone | Identical, bit for bit | Identical |
| Link poses right after a reset | Correct | 0.01 mm |
| Newton's viewer works through the website server | Yes | |
| Cost of watching, as a share of real time | 5% or about 20%, see below | Not settled |

The cost of watching was 5% with a client that only receives data, and about 20% with a test browser. That browser drew the 3D view on the CPU of the same computer, which probably explains the difference, but this was not confirmed. The page shows the cost live, so it can be read with a normal browser.

## What was learned

- **Recording the fast loop is essential.** With 1,024 environments it takes 2.6 ms recorded and 106 ms when Python starts each step, about 40 times longer.
- **The FR3 file leaves out the inertia of the motors.** Without it, the light wrist joints chattered and some arms ended far from their goal. The values now come from one of Newton's examples. A robot description has to include them.
- **One capsule per link is a rough fit.** The capsules stick out 8 mm on average and up to 45 mm at link 6, so some violations are reported before the real link touches the zone. Two capsules for some links would be closer.
- **Room for contacts has to be generous.** A collapsing arm ran out of Newton's automatic limit of 48 contacts. The limit is now 100 per environment.
- **The viewer should get a copy of one environment.** Nothing done in it can then reach the simulation. Drawing still happens between two control steps, so it takes time from the simulation. Moving it to its own thread would avoid that.
- **Reset costs the same at every size,** about 0.4 ms per control step, even when no environment restarts. Recording it like the fast loop should make it cheaper.
- **A crash stays contained.** When the simulation stopped during development, the website stayed up and said so.
