"""Speed and precision of the safety filter. Run: uv run python benchmarks/cbf_solver.py

1,024 robots stand among 16 zones and want to move at random speeds, so most of them are held back by several zones.
Close other programs that use the GPU first.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

wp.config.log_level = wp.LOG_WARNING
sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))

from conftest import make_config  # noqa: E402
from test_safety import exact  # noqa: E402

from hrisim.simulator.loop import Simulation  # noqa: E402
from hrisim.simulator.observe import Observation  # noqa: E402

ROBOTS = 1024


def main():
    around = [{"min": 0.2, "max": 0.8}, {"min": -0.5, "max": 0.5}, {"min": 0.1, "max": 0.8}]
    shapes = {"type": "sphere", "radius": 0.12}, {"type": "box", "size": [0.25, 0.25, 0.25]}
    items = [{"name": f"zone-{i}", "shape": shapes[i % 2], "position": around} for i in range(16)]
    sim = Simulation(make_config(run={"num_envs": ROBOTS}, robot={"start_noise": 0.5}, zones={"items": items}, filters=[{"type": "cbf"}]))
    starting = sim.reset()
    wanted = (2 * torch.rand(ROBOTS, 7, device="cuda:0", generator=torch.Generator("cuda:0").manual_seed(0)) - 1) * sim.fastest
    filter_ = sim.filters[0]

    def whole():
        """Everything the filter adds to a control step, including the robot's motion model."""
        return filter_.apply(Observation("benchmark", **sim.observe(starting)), wanted)

    def clock(function, repeat=200):
        function()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeat):
            function()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / repeat * 1000

    result = whole()
    joints, rate = sim.robot_view.joint_position, filter_.params.approach_rate
    low, high = ((rate * (end - joints)).clamp(-sim.fastest, sim.fastest) for end in (sim.lower, sim.upper))
    solver = lambda: filter_.solver(filter_.rows, filter_.least, wanted, low, high)
    speed, possible = (t.cpu().numpy() for t in solver())
    rows, least = (wp.to_torch(a).cpu().double().numpy() for a in (filter_.rows, filter_.least))
    expected = [exact(rows[i][least[i] > -1e8], least[i][least[i] > -1e8], *(t[i].cpu().double().numpy() for t in (wanted, low, high))) for i in range(ROBOTS)]
    truth = np.array([e is not None for e in expected])
    error = max(np.abs(speed[i] - expected[i]).max() for i in np.flatnonzero(truth & possible))
    print(f"Held back by a zone: {result.changed.float().mean():.0%} of the robots. No safe speed: {1 - truth.mean():.0%}")
    print(f"Largest difference to a trusted CPU solver: {error:.6f} rad/s")
    print(f"Wrong about whether a safe speed exists: {(possible != truth).sum()} of {ROBOTS}")
    print(f"Time of the whole filter: {clock(whole):.2f} ms, of which the solver: {clock(solver):.2f} ms")


if __name__ == "__main__":
    main()
