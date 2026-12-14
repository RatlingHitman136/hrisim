"""Adds up the metrics of each episode on the GPU. Their meaning is described in docs/interfaces/metrics.md."""

import torch
import warp as wp

from hrisim.zones import NOT_VALID

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

RESULTS = ("success", "failure", "timeout", "invalid")
VALUES = ("draws", "duration_s", "violated_share", "min_clearance_m", "speed_in_violation_mps", "path_length_m", "effort_n2m2s", "rms_jerk_mps3", "clamped_steps")


@wp.struct
class Totals:
    tick: wp.array(dtype=int)
    violated: wp.array(dtype=int)
    low: wp.array(dtype=float)
    speed: wp.array(dtype=float)
    path: wp.array(dtype=float)
    effort: wp.array(dtype=float)
    last: wp.array(dtype=wp.vec3)
    zone: wp.array2d(dtype=int)


@wp.kernel
def _count(
    held: wp.array(dtype=bool), clearance: wp.array3d(dtype=float), body_q: wp.array2d(dtype=wp.transform),
    body_qd: wp.array2d(dtype=wp.spatial_vector), ee: int, drive: wp.array2d(dtype=float), gravity: wp.array2d(dtype=float),
    arm: int, dt: float, totals: Totals,
):  # fmt: skip
    env = wp.tid()
    if held[env]:
        return
    low = float(NOT_VALID)
    for slot in range(clearance.shape[2]):
        for link in range(clearance.shape[1]):
            low = wp.min(low, clearance[env, link, slot])
            if clearance[env, link, slot] < 0.0:
                totals.zone[env, slot] = 1
    totals.low[env] = wp.min(totals.low[env], low)
    if low < 0.0:
        totals.violated[env] += 1
        totals.speed[env] = wp.max(totals.speed[env], wp.length(wp.spatial_top(body_qd[env, ee])))
    here = wp.transform_get_translation(body_q[env, ee])
    totals.path[env] += wp.length(here - totals.last[env])
    totals.last[env] = here
    for j in range(arm):
        torque = drive[env, j] + gravity[env, j]
        totals.effort[env] += torque * torque * dt
    totals.tick[env] += 1


class Metrics:
    def __init__(self, num_envs, episodes, slots, physics, robot_view, dt, period, device):
        self.n, self.dt, self.period, self.physics, self.robot, self.device = num_envs, dt, period, physics, robot_view, device
        self.ee = physics.body_names.index(robot_view.end_effector)
        self.wp, kinds = Totals(), {"tick": int, "violated": int, "low": float, "speed": float, "path": float, "effort": float, "last": wp.vec3}
        for name, kind in kinds.items():
            setattr(self.wp, name, wp.zeros(num_envs, dtype=kind, device=device))
        self.wp.zone = wp.zeros((num_envs, slots), dtype=int, device=device)
        self.totals = {name: wp.to_torch(getattr(self.wp, name)) for name in (*kinds, "zone")}
        self.held_wp = wp.zeros(num_envs, dtype=bool, device=device)
        self.held = wp.to_torch(self.held_wp)
        zeros = lambda *size, dtype=torch.float32: torch.zeros(num_envs, *size, device=self.held.device, dtype=dtype)
        self.steps, self.clamped = zeros(dtype=torch.long), zeros(dtype=torch.long)
        self.velocity, self.acceleration, self.jerk = zeros(3), zeros(3), zeros()
        # One place for every counted episode, filled in as episodes end. Extra episodes have no place.
        self.values = zeros(episodes, len(VALUES))
        self.result = torch.full((num_envs, episodes), -1, dtype=torch.long, device=self.held.device)
        self.zone = zeros(episodes, slots, dtype=torch.bool)

    def start(self, starting):
        for name, total in self.totals.items():
            mask = starting if total.dim() == 1 else starting[:, None]
            total.masked_fill_(mask, NOT_VALID if name == "low" else 0)
        self.totals["last"][:] = torch.where(starting[:, None], self.physics.body_q[:, self.ee, :3], self.totals["last"])
        for value in (self.steps, self.clamped, self.velocity, self.acceleration, self.jerk):
            value.masked_fill_(starting if value.dim() == 1 else starting[:, None], 0)

    def count(self, clearance):
        """After every physics step, inside the recorded loop."""
        p = self.physics
        wp.launch(_count, self.n, inputs=[self.held_wp, clearance, p.next_body_q_wp, p.next_body_qd_wp, self.ee, p.solver.mjw_data.qfrc_actuator,
                  p.gravity_wp, p.arm, self.dt], outputs=[self.wp], device=self.device)  # fmt: skip

    def count_step(self, clamped):
        """After every control step."""
        going = ~self.held
        velocity = self.physics.body_qd[:, self.ee, :3]
        acceleration = (velocity - self.velocity) / self.period
        jerk = ((acceleration - self.acceleration) / self.period).square().sum(1)
        self.jerk += torch.where(going & (self.steps >= 1), jerk, 0)
        self.velocity[:], self.acceleration[:] = velocity, acceleration
        self.steps += going
        self.clamped += clamped & going

    def finish(self, finished, result, episode, draws):
        """Write down the episodes that just ended, unless they are extra ones."""
        t, steps = self.totals, (self.steps - 1).clamp(min=1)
        nothing = torch.full_like(t["low"], float("nan"))
        row = torch.stack([
            draws.float() + 1,
            t["tick"] * self.dt,
            t["violated"] / t["tick"].clamp(min=1),
            torch.where(t["low"] >= NOT_VALID, nothing, t["low"]),
            torch.where(t["violated"] == 0, nothing, t["speed"]),
            t["path"],
            t["effort"],
            (self.jerk / steps).sqrt(),
            self.clamped.float(),
        ], dim=1)  # fmt: skip
        episodes = self.result.shape[1]
        here = (torch.arange(episodes, device=episode.device) == episode[:, None]) & finished[:, None]
        self.values[:] = torch.where(here[..., None], row[:, None], self.values)
        self.zone[:] = torch.where(here[..., None], t["zone"][:, None] > 0, self.zone)
        self.result[:] = torch.where(here, result[:, None], self.result)
