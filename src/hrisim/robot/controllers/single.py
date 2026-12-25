import numpy as np
import torch

from hrisim.robot.controllers.base import Controller


class Group:
    """One group of the observation as one robot sees it: NumPy arrays without the environment dimension.

    What is read is copied from the GPU once for all environments, and only when somebody reads it.
    """

    def __init__(self, group, env, copies):
        self._group, self._env, self._copies = group, env, copies

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._copies:
            value = getattr(self._group, name)
            if isinstance(value, torch.Tensor):
                value = np.array(value.detach().cpu().numpy())  # a copy, also when the simulation runs on the CPU
            self._copies[name] = value if isinstance(value, np.ndarray | bool | int | float | str | None) else (value, {})
        value = self._copies[name]
        if isinstance(value, tuple):  # a group within a group, such as zones.planes
            return Group(value[0], self._env, value[1])
        return value[self._env] if isinstance(value, np.ndarray) and name != "link" else value  # `link` is the same for all


class View:
    """The observation of one environment."""

    def __init__(self, observation, env, copies):
        self._observation, self._env, self._copies = observation, env, copies

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Group(getattr(self._observation, name), self._env, self._copies.setdefault(name, {}))


class SingleRobot(Controller):
    """Runs a controller that was written for one robot: one of them per environment, called one after the other on the CPU.

    Slow, and meant for a few environments, for example to try an existing controller before porting it.
    """

    def create(self):
        """Return a new controller for one robot.

        It needs `act(observation)`, which returns one command, or a command and a gripper opening. It may have
        `reset()`, which is called before each new episode.
        """
        raise NotImplementedError

    def __init__(self, context, params):
        super().__init__(context, params)
        self.robots = [self.create() for _ in range(context.num_envs)]
        self.gripper = torch.ones(context.num_envs, device=context.device)

    def reset(self, starting):
        self.gripper[starting] = 1.0
        for env in starting.nonzero().flatten().tolist():
            if hasattr(self.robots[env], "reset"):
                self.robots[env].reset()

    def act(self, observation):
        commands, grippers, copies = [], self.gripper.tolist(), {}
        for env, robot in enumerate(self.robots):
            command = robot.act(View(observation, env, copies))
            if isinstance(command, tuple):
                command, gripper = command
                grippers[env] = grippers[env] if gripper is None else float(gripper)
            commands.append(np.asarray(command, dtype=np.float32))
        self.gripper = torch.tensor(grippers, device=self.gripper.device)
        return torch.from_numpy(np.stack(commands)).to(self.gripper.device), self.gripper
