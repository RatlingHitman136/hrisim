from hrisim.config import Params


class Task:
    """Defines the goal and what counts as success or failure, for all environments at once."""

    Params = Params
    uses_orientation = False

    def __init__(self, context, params):
        """context: num_envs, device, period (seconds between control steps), robot, forward_kinematics."""
        self.context, self.params = context, params

    def reset(self, starting, random):
        """Choose new goals where `starting` is true. All randomness must come from `random.uniform(count)`."""
        raise NotImplementedError

    def goal(self):
        """The final goal: positions (N x 3) and orientations (N x 4)."""
        raise NotImplementedError

    def target(self):
        """Where the end effector should go next. The goal itself, unless the task says otherwise."""
        return self.goal()

    def status(self, observation):
        """Two true-or-false values per environment: succeeded and failed."""
        raise NotImplementedError
