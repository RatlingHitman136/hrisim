"""Whether the gripper holds an object: while both fingers touch it."""

import math

import warp as wp

from hrisim.kinematics import recorded

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

TOUCH = 0.001  # meters. Closer than this counts as touching


@wp.kernel
def _touching(
    count: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), world: wp.array(dtype=int), dist: wp.array(dtype=float),
    to_shape: wp.array2d(dtype=int), shape_body: wp.array(dtype=int), bodies: int, item: int, left: int, right: int,
    touch: wp.array2d(dtype=int),
):  # fmt: skip
    """Mark which finger touches the object, for every contact that MuJoCo found."""
    i = wp.tid()
    if i >= count[0] or dist[i] > TOUCH:
        return
    w = world[i]
    first, second = shape_body[to_shape[w, geom[i][0]]], shape_body[to_shape[w, geom[i][1]]]
    if first < 0 or second < 0:  # the floor
        return
    mine, other = first - w * bodies, second - w * bodies
    if other == item:
        mine, other = other, mine
    if mine == item and other == left:
        touch[w, 0] = 1
    if mine == item and other == right:
        touch[w, 1] = 1


@wp.kernel
def _decide(touch: wp.array2d(dtype=int), held: wp.array(dtype=bool)):
    env = wp.tid()
    held[env] = touch[env, 0] == 1 and touch[env, 1] == 1
    touch[env, 0] = 0
    touch[env, 1] = 0


def box_capsule(size):
    """A capsule around a box (full lengths), along its longest side."""
    axis = max(range(3), key=lambda i: size[i])
    a, b = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    a[axis], b[axis] = -size[axis] / 2, size[axis] / 2
    return tuple(a), tuple(b), math.hypot(*(size[i] / 2 for i in range(3) if i != axis))


class Grasp:
    """Watches one object. shortcut: only the task's first object can be held, enough for pick_and_place; extend for tasks with several."""

    def __init__(self, physics, robot, num_envs, device):
        names = physics.body_names
        data, solver, model = physics.solver.mjw_data, physics.solver, physics.model
        self.held_wp = wp.zeros(num_envs, dtype=bool, device=device)
        self.held = wp.to_torch(self.held_wp)
        touch = wp.zeros((num_envs, 2), dtype=int, device=device)
        fingers = [names.index(link.body) for link in robot.links if link.name in ("left_finger", "right_finger")]
        inputs = [data.nacon, data.contact.geom, data.contact.worldid, data.contact.dist, solver.mjc_geom_to_newton_shape, model.shape_body,
                  model.body_count // num_envs, physics.object_bodies[0], *fingers]  # fmt: skip

        def work():
            wp.launch(_touching, data.naconmax, inputs=inputs, outputs=[touch], device=device)
            wp.launch(_decide, num_envs, inputs=[touch], outputs=[self.held_wp], device=device)

        work()
        self.update = recorded(work, device)
