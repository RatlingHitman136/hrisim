"""The protective stop. It watches every physics step and has the last word over the controller and the filters."""

import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

FREE, REACTING, STOPPED = range(3)


@wp.kernel
def _guard(
    stops: int, reaction: int, slowdown: float, clearance: wp.array(dtype=float), held: wp.array(dtype=bool),
    measured: wp.array2d(dtype=float), command: wp.array2d(dtype=float), gain: wp.array(dtype=float), limit: wp.array(dtype=float),
    torque: int, phase: wp.array(dtype=int), wait: wp.array(dtype=int), braking: wp.array2d(dtype=float), count: wp.array(dtype=int),
    target: wp.array2d(dtype=float),
):  # fmt: skip
    """Pass the command on, or brake. Runs at the start of every physics step, with the clearance from the end of the last.

    With torque commands there is no joint drive, so the brake is a damper toward the falling speed.
    """
    env = wp.tid()
    joints = command.shape[1]
    if stops == 1 and not held[env]:
        if phase[env] == FREE and clearance[env] < 0.0:
            phase[env] = REACTING
            wait[env] = reaction
        if phase[env] == REACTING:
            if wait[env] == 0:
                phase[env] = STOPPED
                count[env] += 1
                for j in range(joints):
                    braking[env, j] = measured[env, j]
            else:
                wait[env] -= 1
        if phase[env] == STOPPED:
            fastest = float(0.0)
            for j in range(joints):
                speed = wp.max(wp.abs(braking[env, j]) - slowdown, 0.0)
                braking[env, j] = wp.sign(braking[env, j]) * speed
                fastest = wp.max(fastest, speed)
            if fastest == 0.0 and clearance[env] >= 0.0:
                phase[env] = FREE
    for j in range(joints):
        target[env, j] = command[env, j]
        if phase[env] == STOPPED:
            target[env, j] = braking[env, j]
            if torque == 1:
                target[env, j] = wp.clamp(gain[j] * (braking[env, j] - measured[env, j]), -limit[j], limit[j])


class Monitor:
    def __init__(self, section, robot, physics, dt, num_envs, device, torque=False):
        """torque: whether the command is joint torques instead of joint speeds."""
        self.n, self.device, self.physics = num_envs, device, physics
        self.joints = [wp.array(v, dtype=float, device=device) for v in (robot.velocity_gain, robot.max_torque)] + [int(torque)]
        self.target = physics.torque_wp if torque else physics.target_velocity_wp
        deceleration = section.joint_deceleration or robot.deceleration
        self.rules = [int(section.mode == "stop"), round(section.reaction_time_s / dt), deceleration * dt]
        zeros = lambda: wp.zeros(num_envs, dtype=int, device=device)
        self.phase_wp, self.wait, self.stops_wp = zeros(), zeros(), zeros()
        self.braking, self.command_wp = (wp.zeros((num_envs, physics.joints), dtype=float, device=device) for _ in range(2))
        self.phase, self.stops, self.command = wp.to_torch(self.phase_wp), wp.to_torch(self.stops_wp), wp.to_torch(self.command_wp)

    def start(self, starting):
        self.phase.masked_fill_(starting, FREE)
        self.stops.masked_fill_(starting, 0)

    def guard(self, clearance, held):
        p = self.physics
        wp.launch(_guard, self.n, inputs=[*self.rules, clearance, held, p.qd_wp, self.command_wp, *self.joints], outputs=[self.phase_wp, self.wait,
                  self.braking, self.stops_wp, self.target], device=self.device)  # fmt: skip
