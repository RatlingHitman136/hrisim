"""Whether the robot touches something solid that is not the floor."""

import newton
import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

TOUCH = 0.001  # meters. Closer than this counts as touching


@wp.kernel
def _find(
    count: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), world: wp.array(dtype=int), dist: wp.array(dtype=float),
    to_shape: wp.array2d(dtype=int), shape_body: wp.array(dtype=int), solid: wp.array(dtype=bool), bodies: int, robot_bodies: int,
    touching: wp.array(dtype=int),
):  # fmt: skip
    """For every contact that MuJoCo found: is it between the robot and an obstacle?"""
    i = wp.tid()
    if i >= count[0] or dist[i] > TOUCH:
        return
    w = world[i]
    a, b = to_shape[w, geom[i][0]], to_shape[w, geom[i][1]]
    if a < 0 or b < 0 or solid[a] == solid[b]:
        return
    body = shape_body[a]
    if solid[a]:
        body = shape_body[b]
    if body >= 0 and body - w * bodies < robot_bodies:
        touching[w] = 1


class Collisions:
    """`touching` is 1 where the robot touched an obstacle in the last physics step."""

    def __init__(self, physics):
        model, data, self.n, self.device = physics.model, physics.solver.mjw_data, physics.n, physics.device
        self.touching = wp.zeros(self.n, dtype=int, device=self.device)
        kinds, owners = model.shape_type.numpy(), model.shape_body.numpy()
        solid = wp.array((kinds == int(newton.GeoType.BOX)) & (owners < 0), dtype=bool, device=self.device)
        self.most = data.naconmax
        self.inputs = [data.nacon, data.contact.geom, data.contact.worldid, data.contact.dist, physics.solver.mjc_geom_to_newton_shape, model.shape_body, solid,
                       model.body_count // self.n, len(physics.body_names)]  # fmt: skip

    def look(self):
        """After every physics step, inside the recorded loop."""
        self.touching.zero_()
        wp.launch(_find, self.most, inputs=self.inputs, outputs=[self.touching], device=self.device)
