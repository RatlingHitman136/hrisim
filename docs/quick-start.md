# Quick start

From nothing to your own controller next to a simulated person. The steps take a few minutes each, plus the time for the download.

## 1. Install

You need Linux or Windows with WSL2, `git` and [uv](https://docs.astral.sh/uv/getting-started/installation/). An NVIDIA GPU with a current driver makes it fast. Without one everything runs on the CPU, so use [smaller runs](../README.md#without-an-nvidia-gpu).

```sh
git clone https://github.com/RatlingHitman136/hrisim.git
cd hrisim
uv sync
```

This downloads roughly 3.5 GB, mostly PyTorch and NVIDIA's libraries. There is also a [container](#in-a-container).

## 2. Run an example

```sh
uv run hrisim run examples/reach_human.yaml
```

1,024 robot arms move to random places while a person reaches into the workspace again and again. The first run downloads the robot and compiles the GPU code, which takes a few minutes. The next ones start within seconds.

At the end you see how often the arm reached its goal and how often it came too close to the person. The controller in this example does not know about the person at all. Run the same with the safety filter, and compare the violation rate:

```sh
uv run hrisim run examples/reach_human_filter.yaml
```

Every run writes its own folder in `runs`, with one row per episode in `episodes.csv` and all [metrics](interfaces/metrics.md) in `summary.json`.

## 3. Open the website

```sh
uv run hrisim serve
```

Open <http://localhost:8000>. There you can:

- start a run from an example, and see all of its environments as colored tiles,
- click a tile to watch that environment in 3D, with its clearance and distance to the person,
- move, add or switch off zones while the run goes on,
- stop a run and continue it later,
- compare runs in MLflow, through the link at the top.

Runs go on when you stop the server with Ctrl+C.

## 4. Use your own controller

Save this as `my_controller.py`:

```python
import torch

from hrisim.robot import JointPD


class BackOff(JointPD):
    """The built-in joint_pd controller, but it leans back while something is too close."""

    groups = ("zones",)  # what it wants to know besides its own state and the task

    class Params(JointPD.Params):
        distance: float = 0.1  # meters to the nearest zone at which it backs off

    def act(self, observation):
        speed, gripper = super().act(observation)
        nearest = observation.zones.clearance.amin(dim=(1, 2))  # one value per environment
        lean_back = torch.zeros_like(speed)
        lean_back[:, 1] = -1.5  # the shoulder, in radians per second
        return torch.where(nearest[:, None] < self.params.distance, lean_back, speed), gripper
```

And this next to it, as `my_run.yaml`:

```yaml
schema: 1
run:
  name: back-off
  seed: 1
  num_envs: 64
  episodes_per_env: 2
  episode_length_s: 10
robot:
  type: franka_fr3
  start_noise: 0.2
task:
  type: reach
controller:
  type: my_controller:BackOff
  params: {distance: 0.1}
human:
  type: scripted
  motion: reach
  speed: 0.8
zones:
  items:
    - name: person
      attach_to: human
      margin: 0.05
```

```sh
uv run hrisim run my_run.yaml
```

Is it better than `joint_pd`? Change the config to `type: joint_pd`, remove `params`, and run it again. With 256 environments and 4 episodes each, this came out:

| Controller | Success | Violations | Time to goal |
| --- | --- | --- | --- |
| `joint_pd` | 100% | 23% | 1.3 s |
| `BackOff`, `distance: 0.1` | 99% | 2% | 1.9 s |
| `BackOff`, `distance: 0.2` | 84% | 0.2% | 2.2 s |

Every number in the results comes with its 95% interval, so you can tell a real difference from chance.

To use your controller on the website, start it with `uv run hrisim serve --allow my_controller:BackOff`, and write `type: BackOff`.

## 5. Stop and continue

Ctrl+C stops a run after its current step and keeps its finished episodes. Go on with it whenever you like, also after a crash or a restart of the computer:

```sh
uv run hrisim resume runs/back-off-20261220-180000
```

While a run goes on, it saves its finished episodes every 10 minutes. On the CPU, `--processes` may be another number than before.

## Where to go next

| You want to | Read |
| --- | --- |
| Write a controller from scratch, or use one that was written for a single robot | [Controller](interfaces/controller.md) |
| Write a safety filter | [Writing your own filter](interfaces/controller.md#writing-your-own-filter) |
| Place zones, or let one move along its own path | [Zones](interfaces/zones.md), [adding your own zone behavior](interfaces/zones.md#adding-your-own-zone-behavior) |
| Use another robot | [Adding your own robot](interfaces/robot.md#adding-your-own-robot) |
| Give the robot something else to do | [Writing your own task](interfaces/task.md#writing-your-own-task) |
| Change anything else about a run | [Run config](interfaces/run-config.md) |
| Steer runs from a script | [HTTP API](interfaces/http-api.md) |

## In a container

With Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/):

```sh
docker compose up
```

Then open the link that it prints. Results appear in `runs` on your computer and belong to the user `root`. Your own examples go into `examples`.

Runs end when the container stops. Press *Continue* on the website to go on from the last checkpoint.

**Not tried yet:** these container files were written without a computer that has Docker.
