"""Speed and GPU memory for different numbers of environments. Run: uv run python benchmarks/speed.py

Every zone slot is in use. Close other programs that use the GPU first.
"""

import json
import subprocess
import sys
import time


def measure(envs):
    """In a process of its own, so that memory starts clean."""
    import torch
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    from hrisim.config import check
    from hrisim.loop import Simulation

    wall = {"shape": {"type": "box", "size": [0.3, 0.3, 0.4]}}
    config, problems = check({
        "schema": 1,
        "run": {"name": "speed", "seed": 1, "num_envs": envs, "episodes_per_env": 50, "episode_length_s": 10},
        "robot": {"type": "franka_fr3", "start_noise": 0.2}, "task": {"type": "reach"}, "controller": {"type": "joint_pd"},
        "zones": {"items": [{"name": f"wall-{i}", "position": [0.6, 0.6, 0.2 + i], **wall} for i in range(16)]},
    })  # fmt: skip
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
        "kinematics_ms": clock(simulation.controller.kinematics.work, 200), "reset_ms": clock(simulation.reset, 200),
        "memory_gb": (free - torch.cuda.mem_get_info()[0]) / 2**30, "stable": not bool(simulation.physics.broken.any()),
    }  # fmt: skip


def in_own_process(envs):
    done = subprocess.run([sys.executable, __file__, str(envs)], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(done.stdout.splitlines()[-1])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(int(sys.argv[1]))))
    else:
        print("| Environments | Control step | Times real time | Fast loop | Kinematics | Reset | Memory |\n|" + " --- |" * 7)
        for envs in (1, 256, 1024, 4096):
            r = in_own_process(envs)
            print(f"| {envs:,} | {r['step_ms']:.1f} ms | {r['times_real_time']:.1f} | {r['fast_loop_ms']:.1f} ms | {r['kinematics_ms']:.1f} ms | {r['reset_ms']:.1f} ms | {r['memory_gb']:.1f} GB |", flush=True)
