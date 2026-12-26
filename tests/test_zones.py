import numpy as np
import pytest
import torch
import warp as wp
from conftest import WALL, make_config

from hrisim.simulator import zones as Z
from hrisim.robot import CRAZYFLIE, FR3, Link
from hrisim.simulator.zones import Zones

SHAPES = {
    "sphere": {"type": "sphere", "radius": 0.6},
    "capsule": {"type": "capsule", "radius": 0.5, "length": 0.6},
    "box": {"type": "box", "size": [1.2, 1.5, 1.0]},
    "half_space": {"type": "half_space"},
}


def rotate(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


class OneCapsule:
    """A robot with a single link, to test the zone math on its own."""

    links = (Link("stick", "stick", (((0.02, 0.0, -0.1), (-0.01, 0.03, 0.15), 0.06),)),)


class TwoCapsules:
    links = (Link("bend", "bend", (((0.02, 0.0, -0.1), (-0.01, 0.03, 0.15), 0.06), ((0.2, 0.0, 0.0), (0.2, 0.3, 0.0), 0.03))),)


def random_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    turn = rng.normal(size=(n, 4))
    return np.concatenate([rng.uniform(-0.6, 0.6, (n, 3)), turn / np.linalg.norm(turn, axis=1, keepdims=True)], 1).astype(np.float32)


def measure(robot, items, poses, device, tick=0, dt=0.01, details=False):
    n = len(poses)
    section = make_config(zones={"capacity": max(1, len(items)), "items": items}).zones
    zones = Zones(section, [None] * len(items), None, robot, [0] * len(robot.links), n, device)
    body_q = wp.array(poses[:, None], dtype=wp.transform, device=device)
    zones.measure(body_q, wp.full(n, tick, dtype=int, device=device), 0, dt)
    found = zones.clearance.cpu().numpy()
    return (found, *(v.cpu().numpy() for v in zones.details(body_q))) if details else found


def reference(capsule, zone, pose, samples=10001):
    """Slow, independent version in 64-bit: try many points along the link."""
    a, b, r = (np.array(v, dtype=float) for v in capsule)
    pose, shape = pose.astype(float), zone["shape"]
    p = a + np.linspace(0, 1, samples)[:, None] * (b - a)
    p = rotate(pose[3:][None], p) + pose[:3] - np.array(zone["position"])
    turn = np.array(zone["orientation"]) / np.linalg.norm(zone["orientation"])
    p = rotate((turn * [-1, -1, -1, 1])[None], p)
    if shape["type"] == "box":
        q = np.abs(p) - np.array(shape["size"]) / 2
        d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    elif shape["type"] == "half_space":
        d = p[:, 2]
    else:
        half = shape.get("length", 0) / 2
        d = np.linalg.norm(p - np.clip(p, [0, 0, -half], [0, 0, half]), axis=1) - shape["radius"]
    return (-d.max() if zone["rule"] == "keep_in" else d.min()) - r - zone["margin"]


@pytest.mark.parametrize("rule", ["keep_out", "keep_in"])
@pytest.mark.parametrize("shape", SHAPES)
def test_clearance_matches_a_slow_exact_version(shape, rule, device):
    poses = random_poses(500)
    zone = {"name": "z", "shape": SHAPES[shape], "rule": rule, "position": [0.1, -0.2, 0.05], "orientation": [0.3, -0.5, 0.2, 0.7], "margin": 0.03}
    exact = np.array([[reference(c, zone, pose) for c in TwoCapsules.links[0].capsules] for pose in poses]).min(1)
    found = measure(TwoCapsules, [zone], poses, device)[:, 0, 0]
    assert np.abs(found - exact).max() < 1e-4
    assert (exact < 0).any() and (exact > 0).any(), "the test should cover both sides"


@pytest.mark.parametrize("rule", ["keep_out", "keep_in"])
@pytest.mark.parametrize("shape", SHAPES)
def test_no_other_direction_gains_clearance_faster(shape, rule, device):
    poses, step = random_poses(300, seed=1), 1e-3
    zone = {"name": "z", "shape": SHAPES[shape], "rule": rule, "position": [0, 0, 0], "orientation": [0.3, -0.5, 0.2, 0.7], "margin": 0.03}
    before, direction, link_point, zone_point, _ = (v[:, 0, 0] for v in measure(OneCapsule, [zone], poses, device, details=True))
    assert np.allclose(np.linalg.norm(direction, axis=1), 1, atol=1e-4)

    def gain(towards):
        moved = poses.copy()
        moved[:, :3] += step * towards
        return (measure(OneCapsule, [zone], moved, device)[:, 0, 0] - before) / step

    others = np.random.default_rng(2).normal(size=(200, 3))
    best = np.max([gain(d / np.linalg.norm(d)) for d in others], axis=0)
    good = gain(direction) > best - 0.02
    assert good.mean() > 0.98, f"{(~good).sum()} of {len(good)} directions are not the fastest"
    # The points are as far apart as the clearance without the margin, and one of them lies on the real zone.
    assert np.allclose(np.linalg.norm(link_point - zone_point, axis=1), np.abs(before + 0.03), atol=1e-3)
    dot = ((0, 0, 0), (0, 0, 0), 0.0)
    plain = {**zone, "rule": "keep_out", "margin": 0}
    assert max(abs(reference(dot, plain, np.array([*p, 0, 0, 0, 1]), samples=2)) for p in zone_point) < 1e-3


def test_center_of_a_sphere_still_has_a_direction(device):
    robot = type("Dot", (), {"links": (Link("dot", "dot", (((0, 0, 0), (0, 0, 0), 0.01),)),)})
    _, direction, *_ = measure(robot, [{"name": "z", "shape": SHAPES["sphere"]}], np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32), device, details=True)
    assert np.isclose(np.linalg.norm(direction[0, 0, 0]), 1)


def test_zones_apply_only_to_their_links(device):
    poses = random_poses(1)
    default, only_base = (measure(FR3, [{**WALL, **extra}], poses, device)[0, :, 0] < Z.NOT_VALID for extra in ({}, {"links": ["base"]}))
    names = np.array(FR3.link_names)
    assert list(names[default]) == [n for n in names if n not in ("base", "payload")]
    assert list(names[only_base]) == ["base"] and names[-1] == "payload"


def test_zones_apply_only_in_their_time_windows(device):
    zone = {"name": "z", "shape": SHAPES["sphere"], "active": [[0.1, 0.2], [0.3, 0.4]]}
    on = [measure(OneCapsule, [zone], random_poses(1), device, tick=t)[0, 0, 0] < Z.NOT_VALID for t in (5, 15, 25, 35, 45)]
    assert on == [False, True, False, True, False]


def test_free_slots_are_not_valid(device):
    zones = Zones(make_config().zones, [], None, FR3, [0] * 12, 2, device)
    zones.measure(wp.array(random_poses(2)[:, None], dtype=wp.transform, device=device), wp.zeros(2, dtype=int, device=device), 0, 0.01)
    assert zones.shape == (2, 12, 16) and (zones.clearance == Z.NOT_VALID).all()


def test_goal_inside_a_zone_is_found(device):
    late = {"name": "late", "shape": SHAPES["sphere"], "active": [[1, 2]]}
    zones = Zones(make_config(zones={"items": [late, {**WALL, "margin": 0.1}]}).zones, [None, None], None, FR3, [0] * 12, 3, device)
    points = torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.35, 0.2], [0.6, 0.35, 0.45]], device=device)
    assert zones.find_blocked(points).tolist() == [False, True, True] and zones.blocked.tolist() == [-1, 1, 1]


@pytest.mark.parametrize("robot", [FR3, CRAZYFLIE], ids=lambda robot: robot.name)
def test_capsules_cover_the_real_links(robot):
    from hrisim.robot.fit import outside, sticks_out, surface_points

    links = [link for link in robot.links if link.name != "payload"]
    surfaces = surface_points(robot, [link.body for link in links])
    for link in links:
        points = surfaces[link.body]
        assert np.min([outside(points, c) for c in link.capsules], axis=0).max() <= 0, f"{link.name} is not covered"
        roomy = ("base", "body")  # "body" is the whole drone, which is flat inside of its ball
        assert sticks_out(points, link.capsules) < (0.06 if link.name in roomy else 0.035), link.name
