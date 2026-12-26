"""The propellers of a robot that flies: what the air does with the thrust that its flight controller asks for."""

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster


@wp.kernel
def _push(
    wanted: wp.array2d(dtype=float), most: float, share: float, effects: wp.array2d(dtype=float), body_q: wp.array2d(dtype=wp.transform),
    now: wp.array2d(dtype=float), body_f: wp.array2d(dtype=wp.spatial_vector),
):  # fmt: skip
    """A rotor cannot pull, has a limit, and needs time to change its speed."""
    env = wp.tid()
    total = wp.vec4()  # a push up and a twist around x, y and z, as seen from the body
    for r in range(wanted.shape[1]):
        now[env, r] += (wp.clamp(wanted[env, r], 0.0, most) - now[env, r]) * share
        for i in range(4):
            total[i] += effects[i, r] * now[env, r]
    q = wp.transform_get_rotation(body_q[env, 0])
    body_f[env, 0] = wp.spatial_vector(wp.quat_rotate(q, wp.vec3(0.0, 0.0, total[0])), wp.quat_rotate(q, wp.vec3(total[1], total[2], total[3])))


class Rotors:
    """shortcut: still air without drag, wind, or the cushion above the floor; add them when a test depends on them."""

    def __init__(self, physics, robot):
        rotors, model, self.n, self.device = robot.rotors, physics.model, physics.n, physics.device
        center = model.body_com.numpy()[0]
        self.wanted, self.now_wp = (wp.zeros((self.n, len(rotors.places)), dtype=float, device=self.device) for _ in range(2))
        self.now = wp.to_torch(self.now_wp)
        weight = float(model.body_mass.numpy()[0]) * float(-model.gravity.numpy()[0][2])
        self.hover = torch.tensor(rotors.shares(center)[:, 0] * weight, dtype=torch.float32, device=self.now.device)
        effects = wp.array(rotors.effects(center), dtype=float, device=self.device)
        self.settings = [self.wanted, rotors.max_thrust, min(physics.dt / rotors.lag, 1.0), effects, physics.body_q_wp]
        self.body_f = physics.state.body_f.reshape((self.n, -1))

    def start(self, starting):
        """A new episode begins in the air, so the rotors turn already."""
        self.now[:] = torch.where(starting[:, None], self.hover, self.now)

    def push(self):
        """Before every physics step, after its forces were cleared."""
        wp.launch(_push, self.n, inputs=self.settings, outputs=[self.now_wp, self.body_f], device=self.device)
