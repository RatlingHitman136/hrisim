"""The wrapper for controllers that were written for one robot."""

import torch
from conftest import WALL, make_config

from hrisim.simulator.loop import Simulation


def test_a_wrapped_controller_does_the_same_as_its_batched_version(device):
    run = {"num_envs": 4, "episodes_per_env": 2, "episode_length_s": 0.25}  # long enough to begin a second episode
    both = [Simulation(make_config(run=run, controller={"type": f"helpers:{name}"}), device) for name in ("Homes", "WrappedHomes")]
    for step in range(40):
        for sim in both:
            sim.step()
        (batched, wrapped) = both
        assert torch.allclose(batched.physics.q, wrapped.physics.q, atol=2e-4), step
        assert torch.equal(batched.physics.finger_target, wrapped.physics.finger_target), step
    assert (both[1].episode == 1).all()


def test_one_robot_sees_its_own_row_of_everything(device):
    human = {"type": "scripted", "motion": "reach", "speed": 1}
    sim = Simulation(make_config(run={"num_envs": 3}, controller={"type": "helpers:WrappedReader"}, zones={"items": [WALL]}, human=human), device)
    sim.step()
    seen = sim.controller.seen  # of the last environment
    links, slots = sim.zones.shape[1:]
    assert seen["clearance"].shape == (links, slots) and seen["direction"].shape == (links, slots, 3)
    assert seen["plane"].shape == (len(seen["link"]), slots, 3) and len(seen["link"]) > links
    assert seen["head"].shape == (10, 3) and seen["jacobian"].shape == (6, 7) and seen["torque"].shape == (7,)
    assert seen["opening"].shape == seen["time"].shape == () and seen["source"] == "ground truth"
