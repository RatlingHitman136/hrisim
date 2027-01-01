"""The safety system of the cell. It watches every physics step and tells the robot to stop, whatever the controller wants.

How the robot stops is its own business, see robot/drive.py.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

FREE, REACTING, STOPPED = range(3)


@wp.kernel
def _watch(
    stops: int, reaction: int, clearance: wp.array(dtype=float), room: wp.array(dtype=float), held: wp.array(dtype=bool), standing: wp.array(dtype=bool),
    phase: wp.array(dtype=int), wait: wp.array(dtype=int), count: wp.array(dtype=int), stopped: wp.array(dtype=int), stopping: wp.array(dtype=int),
):  # fmt: skip
    """Runs at the start of every physics step, with the clearance from the end of the last.

    room: what is left of it after the extra distance that some zones want before the robot goes on.
    """
    env = wp.tid()
    if stops == 1 and not held[env]:
        if phase[env] == FREE and clearance[env] < 0.0:
            phase[env] = REACTING
            wait[env] = reaction
        if phase[env] == REACTING:
            if wait[env] == 0:
                phase[env] = STOPPED
                count[env] += 1
            else:
                wait[env] -= 1
        if phase[env] == STOPPED and standing[env] and room[env] >= 0.0:
            phase[env] = FREE
        stopped[env] += int(phase[env] == STOPPED)
    stopping[env] = int(phase[env] == STOPPED)


class Monitor:
    def __init__(self, section, dt, num_envs, device):
        self.n, self.device, self.rules = num_envs, device, [int(section.mode == "stop"), round(section.reaction_time_s / dt)]
        self.phase_wp, self.wait, self.stops_wp, self.stopped_wp, self.stopping = (wp.zeros(num_envs, dtype=int, device=device) for _ in range(5))
        self.phase, self.stops, self.stopped = (wp.to_torch(a) for a in (self.phase_wp, self.stops_wp, self.stopped_wp))  # stopped: for how many steps

    def start(self, starting):
        self.phase.masked_fill_(starting, FREE)
        self.stops.masked_fill_(starting, 0)
        self.stopped.masked_fill_(starting, 0)

    def watch(self, clearance, room, held, standing):
        """standing: whether the robot is at rest, which it has to be before it may go on."""
        outputs = [self.phase_wp, self.wait, self.stops_wp, self.stopped_wp, self.stopping]
        wp.launch(_watch, self.n, inputs=[*self.rules, clearance, room, held, standing], outputs=outputs, device=self.device)
