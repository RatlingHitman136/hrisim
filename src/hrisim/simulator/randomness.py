"""Random numbers that depend only on seed, environment, episode and draw, never on how many environments there are."""

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

ROBOT, ZONES, TASK, HUMAN, BEHAVIOR = range(5)  # separate streams, so adding a zone does not change the goals


@wp.kernel
def _fill(seed: int, first: int, column_offset: int, episode: wp.array(dtype=int), draw: wp.array(dtype=int), out: wp.array2d(dtype=float)):
    env, column = wp.tid()
    state = wp.rand_init(seed, first + env)
    state = wp.rand_init(int(state), episode[env])
    state = wp.rand_init(int(state), draw[env])
    state = wp.rand_init(int(state), column_offset + column)
    out[env, column] = wp.randf(state)


class Draws:
    """Random numbers for the start that is being prepared: episode number and draw number per environment."""

    def __init__(self, seed, episode, draw, first=0):
        """first: number of the first environment, if this is only a part of a run."""
        self.seed, self.first, self.device = seed, first, episode.device
        self.episode, self.draw = wp.from_torch(episode), wp.from_torch(draw)

    def stream(self, number):
        return Stream(self, number)

    def fill(self, offset, count):
        out = torch.empty(len(self.episode), count, device=self.device)
        wp.launch(_fill, out.shape, inputs=[self.seed, self.first, offset, self.episode, self.draw], outputs=[wp.from_torch(out)], device=self.episode.device)
        return out


class Stream:
    def __init__(self, draws, number):
        self.draws, self.next = draws, number * 100_000

    def uniform(self, count):
        """`count` new values from 0 to 1 for every environment."""
        self.next += count
        return self.draws.fill(self.next - count, count)
