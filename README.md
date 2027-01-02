# hrisim

A GPU-parallel simulator for testing how robots behave around zones they must not enter, including zones that move with a human.

> **Status: version 0.1, early development.** Reaching and pick-and-place work with zones, a simulated human, a safety monitor and a safety filter, for 1,024 arms at once and faster than real time. A small cart, a drone and a robot dog go past obstacles and people who walk by. You can add [your own robot](docs/interfaces/robot.md#adding-your-own-robot), with a fixed base or free to move. Anything may still change. `hrisim` is a working name.

## Try it

You need [uv](https://docs.astral.sh/uv/) on Linux or WSL2, and an NVIDIA GPU for full speed. [Without one](#without-an-nvidia-gpu), everything runs on the CPU.

```sh
uv run hrisim serve                                  # the website, at http://localhost:8000
uv run hrisim run examples/reach.yaml                # reach random poses
uv run hrisim run examples/reach_zones.yaml          # the same with zones, some of which get violated
uv run hrisim run examples/reach_human.yaml          # a person reaches into the workspace
uv run hrisim run examples/reach_human_filter.yaml   # the same with the safety filter
uv run hrisim run examples/reach_human_speed.yaml    # the robot keeps more distance the faster it moves, and stops
uv run hrisim run examples/walking_person.yaml      # a person walks between places near the robot, and waits there
uv run hrisim run examples/pick_and_place.yaml       # move a cube; pick_and_place_osc.yaml uses torque control
uv run hrisim run examples/cart_filter.yaml          # a cart drives past a shelf and a walking person; cart.yaml is without the filter
uv run hrisim run examples/drone_filter.yaml         # the same with a drone; drone.yaml is without the filter
uv run hrisim run examples/walker_filter.yaml        # the same with a robot dog; walker.yaml is without the filter
uv run hrisim replay runs/<folder>                   # watch a recorded environment of a run. The website can also choose another, pause and rewind
uv run hrisim resume runs/<folder>                   # go on with a run that was stopped or crashed
uv run pytest                                        # all tests, also without a GPU
uv run pytest -n 4                                   # the same with four processes, which takes about 11 GB of memory
```

The [quick start](docs/quick-start.md) goes through this step by step, up to your own controller.

The first start downloads the robot and compiles the GPU code, which takes a few minutes. Results go to the `runs` folder: `episodes.csv` with one row per episode and `summary.json`. To let other computers use the website, start it with `--host 0.0.0.0`; it then [asks for a token](docs/interfaces/http-api.md#access).

## What it is for

A robot that shares its space with a person has to finish its task without entering certain areas: around the person, around equipment, or outside its own workspace. This tool lets you put a controller in that situation thousands of times in parallel and measure what happens.

You describe the robot, the task, the zones and the human in one config file, plug in a controller, and get safety and task metrics back.

## Features

- **Many environments at once** on a single GPU, each with its own random starting conditions.
- **Restriction zones** to stay out of or stay inside, fixed in place or attached to a moving human.
- **A simulated human** that reaches or walks into the workspace, or crosses the robot's way.
- **Arms, carts, drones and robots with legs,** and your own robots of these kinds.
- **One interface for controllers,** from a simple joint controller to a learned policy, with optional safety filters.
- **Safety and task metrics,** such as violations, distance to the human, success rate and time to goal.
- **A website** to start, stop and open runs, see all environments at a glance, and open one to watch it live with its metrics. Zones can be edited while a run is going, and finished runs can be compared in MLflow.

Camera-based perception and humans from motion capture are planned for after the first version.

## How it works

```mermaid
flowchart LR
    config["Run config<br>robot, task, zones, human"] --> sim
    controller["Controller<br>yours or a built-in one"] <--> sim["Simulator<br>thousands of environments<br>on one GPU"]
    sim --> results["Results<br>safety and task metrics"]
    sim <--> browser["Website<br>start and stop runs,<br>live view, zone editing"]

    classDef yours stroke:#d9822b,stroke-width:3px
    class config,controller yours
```

Orange outlines mark the parts you provide or can replace.

Each control step repeats the same loop on the GPU:

1. The controller reads the state of the robot, the task, the zones and the human.
2. It returns a command, which a safety filter may adjust.
3. Physics moves the robot and the human moves along its path.
4. The distance from every robot link to every zone is measured, and violations are recorded.

Physics comes from [Newton](https://github.com/newton-physics/newton) with the MuJoCo Warp solver. The zones, human, controller interface, metrics and tools around them are part of this project. The built-in robots are the Franka FR3 arm, a small cart, the Crazyflie 2 drone and the Unitree Go2 robot dog, which walks with a ready-made policy.

## What it is not

- A physics engine.
- A certified safety tool. Results describe a simulation and do not prove that a real robot cell is safe.
- A ranking of controllers. The ones included are examples to start from.

## Requirements

An NVIDIA GPU is needed for full speed. Development targets an RTX 4070 Super with 12 GB of memory, on Linux or Windows with WSL2.

### Without an NVIDIA GPU

The examples are made for a GPU, so make `num_envs` and `episodes_per_env` in a copy smaller, and use several processes.

### Several processes

```sh
uv run hrisim run my_run.yaml --processes 8
```

Each process simulates some of the environments, and the episodes stay the same. On the website, the number is below the config. On a laptop with 16 cores and no GPU, eight processes were 5.2 times as fast as one with 256 robot dogs, and twelve 6.2 times. Each took about 0.7 GB of memory, and more environments need more. On a GPU this has not been measured yet.

## Documentation

- [Quick start](docs/quick-start.md): from nothing to your own controller
- [Documentation index](docs/README.md)
- [Architecture](docs/architecture.md): the parts inside the tool and how they work together
- [Public interfaces](docs/interfaces/README.md): how to describe a run and connect your own controller, zones or task
- [Design decisions](docs/decisions.md): what was decided and why

## License

[Apache License 2.0](LICENSE)
