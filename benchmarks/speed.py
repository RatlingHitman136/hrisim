"""Speed and GPU memory for different numbers of environments. Run: uv run python benchmarks/speed.py

Every zone slot is in use. With --safety, most of them protect a person and the safety filter runs. With --cart it is
examples/cart_filter.yaml, and --drone and --walker work alike: an obstacle, a person and the filter.
Close other programs that use the GPU first.
"""

import json
import subprocess
import sys
import time
from pathlib import Path


def measure(envs, kind=""):
    """In a process of its own, so that memory starts clean. kind: "", "--safety", "--cart", "--drone" or "--walker"."""
    import torch
    import warp as wp
    import yaml

    wp.config.log_level = wp.LOG_WARNING
    from hrisim.config import check
    from hrisim.simulator.loop import Simulation

    safety, run = kind == "--safety", {"name": "speed", "seed": 1, "num_envs": envs, "episodes_per_env": 50, "episode_length_s": 10}
    wall = {"shape": {"type": "box", "size": [0.3, 0.3, 0.4]}}
    walls = [{"name": f"wall-{i}", "position": [0.6, 0.6, 0.2 + i], **wall} for i in range(6 if safety else 16)]
    extra = {"human": {"type": "scripted", "motion": "reach", "speed": 0.8}, "filters": [{"type": "cbf"}]} if safety else {}
    raw = {
        "schema": 1,
        "robot": {"type": "franka_fr3", "start_noise": 0.2}, "task": {"type": "reach"}, "controller": {"type": "joint_pd"},
        "zones": {"items": walls + ([{"name": "person", "attach_to": "human", "margin": 0.05}] if safety else [])}, **extra,
    }  # fmt: skip
    if drives := kind in ("--cart", "--drone", "--walker"):
        raw = yaml.safe_load((Path(__file__).parent.parent / f"examples/{kind[2:]}_filter.yaml").read_text())
    config, problems = check(raw | {"run": run})
    assert not problems, problems
    free = torch.cuda.mem_get_info()[0]
    simulation = Simulation(config)

    def clock(function, repeat):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeat):
            function()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / repeat * 1000

    clock(simulation.step, 100)
    step = clock(simulation.step, 500)
    return {
        "envs": envs, "step_ms": step, "times_real_time": simulation.period * 1000 / step, "fast_loop_ms": clock(simulation.play, 200),
        "kinematics_ms": clock(simulation.controller.kinematics.work, 200) if not drives else 0.0, "reset_ms": clock(simulation.reset, 200),
        "memory_gb": (free - torch.cuda.mem_get_info()[0]) / 2**30, "stable": not bool(simulation.physics.broken.any()),
    }  # fmt: skip


def in_own_process(envs, kind=""):
    done = subprocess.run([sys.executable, __file__, str(envs), *([kind] if kind else [])], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(done.stdout.splitlines()[-1])


if __name__ == "__main__":
    titles = {"--safety": "Arms with a human and the safety filter:", "--cart": "Carts with an obstacle, a human and the safety filter:",
              "--drone": "Drones with an obstacle, a human and the safety filter:", "--walker": "Robots with legs, an obstacle, a human and the safety filter:"}  # fmt: skip
    kind = next((k for k in titles if k in sys.argv), "")
    sizes = [int(a) for a in sys.argv[1:] if a.isdigit()]
    if sizes:
        print(json.dumps(measure(sizes[0], kind)))
    else:
        print(titles.get(kind, "Arms without a human:"))
        print("| Environments | Control step | Times real time | Fast loop | Kinematics | Reset | Memory |\n|" + " --- |" * 7)
        for envs in (1, 256, 1024, 4096):
            r = in_own_process(envs, kind)
            print(f"| {envs:,} | {r['step_ms']:.1f} ms | {r['times_real_time']:.1f} | {r['fast_loop_ms']:.1f} ms | {r['kinematics_ms']:.1f} ms | {r['reset_ms']:.1f} ms | {r['memory_gb']:.1f} GB |", flush=True)
