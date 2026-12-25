"""Fits link capsules to a robot's collision shapes. Run: uv run python -m hrisim.robot.fit franka_fr3, or my_robot:MINE

Prints the table that goes into the robot description. A link gets a second capsule when that makes it clearly tighter.
"""

import math
import sys

import newton
import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree

from hrisim.config import find_class
from hrisim.robot.model import add_file

WORTH_A_SECOND = 0.007  # meters that a second capsule has to save


def surface_points(robot, body_names, count=20000):
    """Points spread over the collision surface of each body, in the frame of that body."""
    builder = newton.ModelBuilder()
    names = add_file(builder, robot)
    simple = {
        newton.GeoType.BOX: lambda s: trimesh.creation.box(2 * s), newton.GeoType.SPHERE: lambda s: trimesh.creation.icosphere(radius=s[0]),
        newton.GeoType.CYLINDER: lambda s: trimesh.creation.cylinder(s[0], 2 * s[1]), newton.GeoType.CAPSULE: lambda s: trimesh.creation.capsule(2 * s[1], s[0]),
    }  # fmt: skip
    surfaces = {}
    for name in body_names:
        parts = []
        for s, body in enumerate(builder.shape_body):
            if body != names.index(name) or not builder.shape_flags[s] & newton.ShapeFlags.COLLIDE_SHAPES:
                continue
            scale = np.array(builder.shape_scale[s])
            if builder.shape_type[s] in simple:
                mesh = simple[builder.shape_type[s]](scale)
            else:
                source = builder.shape_source[s]
                mesh = trimesh.Trimesh(np.asarray(source.vertices) * scale, np.asarray(source.indices).reshape(-1, 3))
            x = np.array(builder.shape_transform[s], dtype=float)
            turn = trimesh.transformations.quaternion_matrix(x[[6, 3, 4, 5]])[:3, :3]
            points = np.concatenate([mesh.vertices, trimesh.sample.sample_surface(mesh, count, seed=0)[0]])
            parts.append(points @ turn.T + x[:3])
        surfaces[name] = np.concatenate(parts)
    return surfaces


def outside(points, capsule):
    """Distance from each point to the capsule, negative inside."""
    a, b, r = (np.asarray(v, dtype=float) for v in capsule)
    d = b - a
    t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(points - a - t[:, None] * d, axis=1) - r


def fit_one(points):
    """Smallest capsule found that covers all points."""
    points = points[ConvexHull(points).vertices]

    def volume(ends):
        r = outside(points, (ends[:3], ends[3:], 0.0)).max()
        return math.pi * r * r * (np.linalg.norm(ends[3:] - ends[:3]) + 4 / 3 * r) * 1e4

    center, found = points.mean(0), []
    for axis in np.linalg.svd(points - center, full_matrices=False)[2]:
        reach = (points - center) @ axis
        guess = np.concatenate([center + 0.5 * reach.min() * axis, center + 0.5 * reach.max() * axis])
        found.append(minimize(volume, guess, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6}))
    ends = min(found, key=lambda f: f.fun).x
    return ends[:3], ends[3:], outside(points, (ends[:3], ends[3:], 0.0)).max()


def sticks_out(points, capsules):
    """Largest distance from the surface of the capsules to the real link."""
    directions = trimesh.creation.icosphere(subdivisions=4).vertices
    surface = np.concatenate([e + r * directions for a, b, r in capsules for e in np.linspace(a, b, 15)])
    hidden = np.min([outside(surface, c) for c in capsules], axis=0) < -1e-6
    return cKDTree(points).query(surface[~hidden])[0].max()


def fit_two(points):
    """Split the link across each of its main axes in turn and keep the split that fits best."""
    center, best = points.mean(0), None
    for axis in np.linalg.svd(points - center, full_matrices=False)[2]:
        along = (points - center) @ axis
        for share in (0.3, 0.4, 0.5, 0.6, 0.7):
            cut = np.quantile(along, share)
            pair = [fit_one(points[along <= cut + 0.004]), fit_one(points[along >= cut - 0.004])]
            out = sticks_out(points, pair)
            if best is None or out < best[0]:
                best = (out, pair)
    return best[1]


def fit(points):
    capsules, pair = [fit_one(points)], fit_two(points)
    if sticks_out(points, capsules) - sticks_out(points, pair) > WORTH_A_SECOND:
        capsules = pair
    # Rounding up by a millimeter keeps the whole link covered after the numbers are written down.
    return [(np.round(a, 4), np.round(b, 4), math.ceil(r * 1000 + 0.5) / 1000) for a, b, r in capsules]


if __name__ == "__main__":
    sys.path.insert(0, "")  # your own robot may be in the folder where you are
    robot = find_class("robot", sys.argv[1])
    links = [link for link in robot.links if link.name != "payload"]
    surfaces = surface_points(robot, [link.body for link in links])
    for link in links:
        points = surfaces[link.body]
        capsules = fit(points)
        print(f"# {link.name}: sticks out at most {sticks_out(points, capsules) * 1000:.0f} mm")
        for a, b, r in capsules:
            print(f"    ({tuple(a.tolist())}, {tuple(b.tolist())}, {r}),")
