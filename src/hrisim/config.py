"""Reads and checks run configs. The format is described in docs/interfaces/run-config.md."""

import importlib
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, ValidationError, ValidationInfo, model_validator

from hrisim.interface import COMMANDS, GROUPS

SHAPES = ("sphere", "capsule", "box", "half_space")
HUMAN_LINKS = (
    "head", "torso", "left_upper_arm", "left_lower_arm", "left_hand", "right_upper_arm", "right_lower_arm", "right_hand",
    "left_leg", "right_leg",
)  # fmt: skip
BODY_PARTS = tuple(dict.fromkeys(name.removeprefix("left_").removeprefix("right_") for name in HUMAN_LINKS))  # left and right are alike
CLASSES = {
    "task": ("hrisim.scenario.tasks", "Task"), "controller": ("hrisim.robot.controllers", "Controller"),
    "filter": ("hrisim.robot.filters", "Filter"), "behavior": ("hrisim.scenario.zone_behaviors", "ZoneBehavior"), "robot": ("hrisim.robot.models", "Robot"),
    "person behavior": ("hrisim.scenario.behaviors", "Behavior"),
}  # fmt: skip


PARTS = {"fixed_base": "a fixed base", "end_effector": "an end effector", "gripper": "a gripper", "driving": "a drive"}


class ConfigError(Exception):
    def __init__(self, problems):
        self.problems = problems
        super().__init__("\n".join(problems))


class Params(BaseModel):
    """Base for the settings of a controller or task. Unknown names are errors."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Range(Params):
    min: float
    max: float

    @model_validator(mode="after")
    def ordered(self):
        if self.min > self.max:
            raise ValueError("min must not be larger than max")
        return self


# A number in the file, or {min: a, max: b} for a new random value at each reset. In code it is always a Range.
Setting = Annotated[
    Range,
    BeforeValidator(lambda v: {"min": v, "max": v} if isinstance(v, int | float) and not isinstance(v, bool) else v),
    PlainSerializer(lambda r: r.min if r.min == r.max else {"min": r.min, "max": r.max}),
]


def at_least(limit, strict=False):
    def test(r):
        if r.min < limit or (strict and r.min == limit):
            raise ValueError(f"must be {'greater than' if strict else 'at least'} {limit}")
        return r

    return AfterValidator(test)


Length = Annotated[Setting, at_least(0, strict=True)]
Vector = Annotated[list[Setting], Field(min_length=3, max_length=3)]


class Sphere(Params):
    type: Literal["sphere"]
    radius: Length


class Capsule(Params):
    type: Literal["capsule"]
    radius: Length
    length: Length


class Box(Params):
    type: Literal["box"]
    size: Annotated[list[Length], Field(min_length=3, max_length=3)]


class HalfSpace(Params):
    type: Literal["half_space"]


class Part(Params):
    """A task, controller, filter or zone behavior: which one, and its settings."""

    type: str
    params: dict[str, Any] = {}


class Separation(Params):
    """The margin also covers what the robot needs to stop before it reaches the person, at the present speed of both."""

    person_speed: float | None = Field(None, ge=0)  # m/s toward the robot. None: their real one
    resume_distance: float = Field(0.1, ge=0)  # clearance before the robot goes on after a protective stop


class Zone(Params):
    name: str = Field(pattern=r"^[\w-]+$")
    shape: Annotated[Sphere | Capsule | Box | HalfSpace, Field(discriminator="type")] | None = None
    rule: Literal["keep_out", "keep_in"] = "keep_out"
    attach_to: Literal["environment", "human", *HUMAN_LINKS] = "environment"
    position: Vector = [0, 0, 0]
    orientation: Annotated[list[float], Field(min_length=4, max_length=4)] = [0, 0, 0, 1]
    margin: Annotated[Setting, at_least(0)] = 0
    separation: Separation | None = None
    active: list[tuple[Annotated[float, Field(ge=0)], Annotated[float, Field(gt=0)]]] | None = None
    links: Annotated[list[str], Field(min_length=1)] | None = None
    behavior: Part | None = None

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)

    @model_validator(mode="after")
    def sensible(self):
        if sum(v * v for v in self.orientation) < 1e-6:
            raise ValueError("orientation must not be all zeros")
        if any(start >= end for start, end in self.active or []):
            raise ValueError("each active window must end after it starts")
        if self.attach_to == "human":
            if self.shape or self.rule == "keep_in" or any((s.min, s.max) != (0, 0) for s in self.position):
                raise ValueError("a zone around the whole human takes its shape and position from the body, so leave them and the rule out")
        elif self.shape is None:
            raise ValueError("shape is required")
        if self.behavior and self.attach_to != "environment":
            raise ValueError("a zone can follow the human or have a behavior, not both")
        if self.separation and (self.attach_to == "environment" or self.rule == "keep_in"):
            raise ValueError("separation is only for keep-out zones that follow the human")
        return self

    @property
    def names(self):
        """One zone around the whole human stands for one zone per body link."""
        return [f"{self.name}_{link}" for link in HUMAN_LINKS] if self.attach_to == "human" else [self.name]


class TargetPrecision(Params):
    """Keep adding rounds of episodes until a metric is known this well."""

    metric: str
    half_width: float = Field(gt=0)  # of its 95% confidence interval
    max_rounds: int = Field(ge=1)  # episodes per environment at most


class Run(Params):
    name: str = Field(pattern=r"^[\w-]+$")
    seed: int = Field(ge=0, lt=2**31)
    num_envs: int = Field(1024, ge=1)
    episodes_per_env: int = Field(ge=1)
    episode_length_s: float = Field(gt=0)
    target_precision: TargetPrecision | None = None


Gain = Annotated[float, Field(gt=0)] | list[Annotated[float, Field(gt=0)]]


class RobotSection(Params):
    type: str
    start_joints: list[float] | None = None
    start_noise: float = Field(0, ge=0)
    start_position: Annotated[list[Setting], Field(min_length=2, max_length=3)] | None = None  # x and y, only for a free base, and the height if it flies
    start_heading: Setting = Range(min=0, max=0)  # radians, where 0 looks along x
    position_gain: Gain | None = None  # instead of the robot's own, for all joints or one each
    velocity_gain: Gain | None = None


class ControllerSection(Part):
    rate_hz: int = Field(100, ge=1)


class Zones(Params):
    capacity: int = Field(16, ge=1)
    items: list[Zone] = []


class Obstacle(Params):
    """A solid box that stands on the floor. The robot can hit it. To keep it away, put a zone around it."""

    name: str = Field(pattern=r"^[\w-]+$")
    size: Annotated[list[Annotated[float, Field(gt=0)]], Field(min_length=3, max_length=3)]
    position: Annotated[list[float], Field(min_length=2, max_length=2)]  # of its middle, x and y
    heading: float = 0.0  # radians


class BodyPart(Params):
    """What the force of a contact is estimated from. No values are built in, because the table of the standard is not free."""

    mass: float = Field(gt=0)  # kg
    stiffness: float = Field(gt=0)  # N/m
    limit: float | None = Field(None, gt=0)  # N, for a short impact
    source: str = Field(min_length=1)  # where these values come from


class Human(Params):
    type: Literal["scripted"]
    motion: Literal["reach", "walk_in", "walk_across"] | None = None
    behavior: Part | None = None  # instead of a motion
    height: Length = 1.75
    speed: Length
    start_delay_s: Annotated[Setting, at_least(0)] = 0
    position: Vector | None = None
    target: Vector | None = None
    sensing_rate_hz: int = Field(25, ge=1)
    body_parts: dict[Literal[BODY_PARTS], BodyPart] = {}

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)

    @model_validator(mode="after")
    def fill_in(self, info: ValidationInfo):
        """What the motion chooses when the file does not say. The height of the floor depends on the robot."""
        if (self.motion is None) == (self.behavior is None):
            raise ValueError("needs either motion or behavior")
        if self.behavior and (self.target or self.start_delay_s.max > 0):
            raise ValueError("target and start_delay_s are only for motion. A behavior has activities for that")
        fixed, floor = lambda values: [Range(min=v, max=v) for v in values], (info.context or {}).get("floor", 0.0)
        position, target = {
            "reach": ((1.0, 0.0, floor), (0.45, 0.0, 0.4)), "walk_in": ((2.5, 0.0, floor), (0.8, 0.0, floor)), "walk_across": ((1.5, -2.5, floor), (1.5, 2.5, floor)),
            None: ((2.5, 0.0, floor), None),
        }[self.motion]  # fmt: skip
        self.position, self.target = self.position or fixed(position), self.target or target and fixed(target)
        return self


class Monitor(Params):
    mode: Literal["log", "stop", "reset"] = "log"
    reaction_time_s: float = Field(0.1, ge=0)
    joint_deceleration: float | None = Field(None, gt=0)
    near_distance: float = Field(0.5, gt=0)


class Solver(Params):
    contacts_per_env: int = Field(100, ge=1)
    constraints_per_env: int = Field(300, ge=1)


class PhysicsSection(Params):
    rate_hz: int = Field(500, ge=1)
    solver: Solver = Solver()


class Output(Params):
    folder: str = "runs"
    record_env: int | None = Field(0, ge=0)  # the environment kept for replay, or None
    checkpoint_minutes: float = Field(10, gt=0)


SECTIONS = {
    "run": Run, "robot": RobotSection, "task": Part, "controller": ControllerSection, "zones": Zones,
    "monitor": Monitor, "physics": PhysicsSection, "output": Output,
}  # fmt: skip
REQUIRED = ("run", "robot", "task", "controller")
allowed = []  # what `allow` was called with, for the processes of a run that is split


@dataclass
class Config:
    """A checked config. The classes and their settings are ready to be used."""

    run: Run
    robot: RobotSection
    task: Part
    controller: ControllerSection
    zones: Zones
    monitor: Monitor
    physics: PhysicsSection
    output: Output
    robot_description: "hrisim.robot.Robot"  # noqa: F821  imported only when needed, because the robot side imports this module
    task_class: type
    task_params: Params
    controller_class: type
    controller_params: Params
    human: Human | None
    obstacles: list  # of Obstacle
    command: str  # what reaches the robot after all filters
    filters: list  # of (class, its checked settings), in the order in which they run
    behaviors: list  # the same for each zone, or None
    person_behavior: tuple | None  # the same for the person

    @property
    def ticks(self):
        """Physics steps per control step."""
        return self.physics.rate_hz // self.controller.rate_hz

    @property
    def episode_steps(self):
        return max(1, round(self.run.episode_length_s * self.controller.rate_hz))

    @property
    def judges_contact(self):
        """Whether any body part has a limit for the force of a contact."""
        return self.human is not None and any(part.limit for part in self.human.body_parts.values())

    @property
    def solid(self):
        """The obstacles as zones, to measure whether something begins inside of them."""
        shape = lambda item: {"type": "box", "size": item.size}
        turned = lambda item: [0, 0, math.sin(item.heading / 2), math.cos(item.heading / 2)]
        items = [Zone(name=o.name, shape=shape(o), position=[*o.position, o.size[2] / 2], orientation=turned(o)) for o in self.obstacles]
        return Zones(capacity=len(items), items=items)

    def resolved(self):
        """The whole config with every default filled in."""
        out = {"schema": 1} | {name: getattr(self, name).model_dump(mode="json") for name in SECTIONS}
        out["task"]["params"] = self.task_params.model_dump(mode="json")
        out["controller"]["params"] = self.controller_params.model_dump(mode="json")
        if self.obstacles:
            out["obstacles"] = [item.model_dump(mode="json") for item in self.obstacles]
        if self.human:
            out["human"] = self.human.model_dump(mode="json")
            if self.person_behavior:
                out["human"]["behavior"]["params"] = self.person_behavior[1].model_dump(mode="json")
        out["filters"] = [{"type": part.type, "params": params.model_dump(mode="json")} for part, _, params in self.filters]
        for zone, behavior in zip(out["zones"]["items"], self.behaviors):
            if behavior:
                zone["behavior"]["params"] = behavior[1].model_dump(mode="json")
        return out


def _place(*parts):
    text = ""
    for part in parts:
        if isinstance(part, int):
            text += f"[{part}]"
        elif part not in SHAPES:
            text += f".{part}" if text else str(part)
    return text


def _validate(model, data, *where, context=None):
    """The checked model or None, and the problems found."""
    try:
        return model.model_validate(data, context=context), []
    except ValidationError as error:
        problems = []
        for e in error.errors():
            place, message = _place(*where, *e["loc"]), e["msg"].removeprefix("Value error, ")
            if e["type"] == "extra_forbidden":
                message = "unknown key"
            elif e["type"] == "missing":
                message = "is required"
            elif e["type"] == "string_pattern_mismatch":
                message = "may only contain letters, digits, - and _"
            elif place.endswith("attach_to"):
                message = f"unknown '{e['input']}'. Known: environment, human, {', '.join(HUMAN_LINKS)}. Task objects come later"
            problems.append(f"{place}: {message}")
        return None, problems


def find_class(kind, name, imports=True):
    """A built-in task, controller, filter, zone behavior or robot, or your own as 'module:Class'. A robot is not a class but a `Robot`.

    imports: whether the latter is allowed. It runs the code in that module, so the website server forbids it.
    """
    package_name, base_name = CLASSES[kind]
    package = importlib.import_module(package_name)
    own = "module:Class" if imports else "start the server with --allow module:Class and use the name Class"
    if ":" in name and imports:
        module, _, attribute = name.partition(":")
        try:
            found = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"cannot load '{name}': {error}") from error
        base = getattr(package, base_name)
        if not (isinstance(found, base) if kind == "robot" else isinstance(found, type) and issubclass(found, base)):
            raise ValueError(f"'{name}' is not a {package_name}.{base_name}")
        return found
    if name not in package.BUILT_IN:
        raise ValueError(f"unknown {kind} '{name}'. Known: {', '.join(package.BUILT_IN)}. Your own: {own}")
    return package.BUILT_IN[name]


def allow(name):
    """Make your own 'module:Class' known under the name Class, so that configs can use it without an import path."""
    if ":" not in name:
        raise ValueError(f"write '{name}' as module:Class")
    sys.path.insert(0, str(Path.cwd()))
    problems = []
    for kind, (package, _) in CLASSES.items():
        try:
            found = find_class(kind, name)
        except ValueError as error:
            problems.append(str(error))
            continue
        known, short = importlib.import_module(package).BUILT_IN, name.partition(":")[2]
        if known.setdefault(short, found) is not found:
            raise ValueError(f"there is already a {kind} named '{short}'")
        allowed.append(name)
        return
    raise ValueError(problems[0] if problems[0].startswith("cannot load") else f"'{name}' is not a task, controller, filter, zone behavior, robot or person behavior")


def _prepare(kind, part, imports, *where):
    """The class behind a part and its checked settings, or None, and the problems found."""
    try:
        found = find_class(kind, part.type, imports)
    except ValueError as error:
        return None, [f"{_place(*where, 'type')}: {error}"]
    params, problems = _validate(found.Params, part.params, *where, "params")
    return (None if problems else (found, params)), problems


def check(raw, imports=True):
    """Check a config that was read from YAML. Returns the Config or None, and all problems. imports: see `find_class`."""
    if not isinstance(raw, dict):
        return None, ["the file must contain sections such as 'run' and 'robot'"]
    problems = []
    if raw.get("schema") != 1:
        problems.append("schema: must be 1")
    for name in raw:
        if name not in (*SECTIONS, "schema", "human", "filters", "obstacles"):
            problems.append(f"{name}: unknown section")
    parts = {}
    for name, model in SECTIONS.items():
        if name in REQUIRED and raw.get(name) is None:
            problems.append(f"{name}: is required")
            parts[name] = None
            continue
        parts[name], found = _validate(model, raw.get(name) or {}, name)
        problems += found

    human, filters, robot = None, [], None
    if section := parts["robot"]:
        try:
            robot = find_class("robot", section.type, imports)
        except ValueError as error:
            problems.append(f"robot.type: {error}")
    if raw.get("human") is not None:
        human, found = _validate(Human, raw["human"], "human", context={"floor": robot.floor if robot else 0.0})
        problems += found
    obstacles = []
    if not isinstance(raw.get("obstacles") or [], list):
        problems.append("obstacles: must be a list")
    else:
        for i, entry in enumerate(raw.get("obstacles") or []):
            item, found = _validate(Obstacle, entry, f"obstacles[{i}]")
            problems += found
            obstacles += [item] if item else []
        if len({item.name for item in obstacles}) < len(obstacles):
            problems.append("obstacles: two of them have the same name")
    if not isinstance(raw.get("filters") or [], list):
        problems.append("filters: must be a list")
    else:
        for i, entry in enumerate(raw.get("filters") or []):
            part, found = _validate(Part, entry, f"filters[{i}]")
            problems += found
            if part:
                ready, found = _prepare("filter", part, imports, f"filters[{i}]")
                problems += found
                if ready:
                    filters.append((part, *ready))

    # Checks across sections run wherever the sections they need are valid, so one report lists everything.
    if robot and robot.fixed_base and (section.start_position or (section.start_heading.min, section.start_heading.max) != (0, 0)):
        problems.append("robot.start_position, robot.start_heading: only for robots with a free base")
    elif robot and not robot.rotors and len(section.start_position or ()) > 2:
        problems.append("robot.start_position: only x and y, because a robot that does not fly starts on the floor")
    if robot and section.start_joints is not None:
        if len(section.start_joints) != len(robot.joints):
            problems.append(f"robot.start_joints: needs {len(robot.joints)} values, has {len(section.start_joints)}")
        elif not all(lo <= q <= hi for lo, q, hi in zip(robot.lower, section.start_joints, robot.upper)):
            problems.append("robot.start_joints: beyond the joint limits")
    gains = {name: value for name in ("position_gain", "velocity_gain") if robot and (value := getattr(section, name)) is not None}
    if gains and not (robot.fixed_base and robot.joints):
        problems.append(f"robot.{', robot.'.join(gains)}: only for arms with a fixed base")
    elif gains:
        gains = {name: tuple(value) if isinstance(value, list) else (value,) * len(robot.joints) for name, value in gains.items()}
        wrong = [f"robot.{name}: needs one value, or {len(robot.joints)}, has {len(value)}" for name, value in gains.items() if len(value) != len(robot.joints)]
        problems += wrong
        robot = robot if wrong else replace(robot, **gains)
    physics, controller, run, zones, output = (parts[n] for n in ("physics", "controller", "run", "zones", "output"))
    if run and output and output.record_env is not None and output.record_env >= run.num_envs:
        problems.append(f"output.record_env: there are only {run.num_envs} environments, numbered from 0")
    if run and (target := run.target_precision):
        from hrisim.simulator.statistics import METRICS

        if target.metric not in METRICS:
            problems.append(f"run.target_precision.metric: unknown metric '{target.metric}'. Known: {', '.join(METRICS)}")
        if target.max_rounds < run.episodes_per_env:
            problems.append(f"run.target_precision.max_rounds: must be at least episodes_per_env, {run.episodes_per_env}")
    if physics and controller and physics.rate_hz % controller.rate_hz:
        problems.append(f"physics.rate_hz: {physics.rate_hz} is not a whole multiple of controller.rate_hz, {controller.rate_hz}")
    if run and controller and run.episode_length_s * controller.rate_hz < 1:
        problems.append("run.episode_length_s: shorter than one control step")
    if human and controller and controller.rate_hz % human.sensing_rate_hz:
        problems.append(f"human.sensing_rate_hz: controller.rate_hz, {controller.rate_hz}, is not a whole multiple of {human.sensing_rate_hz}")
    if human and human.body_parts and robot and not robot.fixed_base:
        problems.append(f"human.body_parts: the force of a contact can only be estimated for arms with a fixed base, because it is not known how much of the mass of '{section.type}' counts. The speed of contacts is measured without it")
    person_behavior = None
    if human and human.behavior:
        person_behavior, found = _prepare("person behavior", human.behavior, imports, "human.behavior")
        problems += found
        if controller and controller.rate_hz < 12:  # clearly less than the 0.1 s of the shortest activity between two decisions, see simulator/objects.py
            problems.append("controller.rate_hz: must be at least 12 for a person with a behavior, which decides once per control step")
    behaviors = []
    if zones:
        names = [name for zone in zones.items for name in zone.names]
        if len(names) > zones.capacity:
            problems.append(f"zones.items: {len(names)} zones do not fit in a capacity of {zones.capacity}. The whole human counts as {len(HUMAN_LINKS)}")
        seen = set()
        for i, zone in enumerate(zones.items):
            if seen & set(zone.names):
                problems.append(f"zones.items[{i}].name: '{zone.name}' is used twice")
            seen |= set(zone.names)
            if zone.attach_to != "environment" and raw.get("human") is None:
                problems.append(f"zones.items[{i}].attach_to: this run has no human")
            behaviors.append(None)
            if zone.behavior:
                behaviors[i], found = _prepare("behavior", zone.behavior, imports, f"zones.items[{i}].behavior")
                problems += found
            for link in (zone.links or []) if robot else []:
                if link not in robot.link_names:
                    problems.append(f"zones.items[{i}].links: unknown link '{link}'. Known: {', '.join(robot.link_names)}")
    classes, settings = {}, {}
    for kind in ("task", "controller"):
        if parts[kind] is None:
            continue
        ready, found = _prepare(kind, parts[kind], imports, kind)
        problems += found
        if ready:
            classes[kind], settings[kind] = ready
    mode, readers = None, [(f"filters[{i}]", found) for i, (_, found, _) in enumerate(filters)]
    if "controller" in classes:
        mode = classes["controller"].mode
        if mode not in COMMANDS:
            problems.append(f"controller.type: unknown command mode '{mode}'. Known: {', '.join(COMMANDS)}")
        readers.insert(0, ("controller", classes["controller"]))
        if mode in ("joint_position", "end_effector_pose"):
            if robot and not (robot.fixed_base and robot.position_gain and min(robot.velocity_gain) > 0 and (robot.end_effector or mode == "joint_position")):
                problems.append(f"controller.type: commands {mode}. That needs an arm with a fixed base, a position_gain, a velocity_gain above 0 and, for poses, an end effector. '{section.type}' lacks one of them")
            mode = "joint_velocity" if raw.get("filters") else "joint_position"  # filters get the speed that leads there
        elif section and section.position_gain is not None:
            problems.append(f"robot.position_gain: has no effect here, because the controller commands {mode}")
        for where, found in readers[1:]:
            if mode not in found.accepts:
                problems.append(f"{where}.type: accepts {' or '.join(found.accepts)}, but gets {mode}")
            mode = found.returns or mode
    if zones and any(zone.separation for zone in zones.items):
        if robot and (robot.walking or not (robot.fixed_base or robot.driving)):
            # Measured with the Go2: while it stops, its body sways by 3 cm and its legs step up to 9 cm further than calculated.
            problems.append(f"zones.items: separation needs to know how far the robot moves while it stops, and that is not known for '{section.type}', which {'walks' if robot.walking else 'has a free base that nothing drives'}. Use a fixed margin")
        for i, (_, found, _) in enumerate(filters):
            if found.fixed_margins:
                problems.append(f"filters[{i}].type: knows only fixed margins, so it cannot keep the distance of a zone with separation. Leave out the filter or the separation")
    missing = {"zones": zones and not zones.items, "human": raw.get("human") is None}
    for where, found in readers:
        for group in found.groups:
            if missing.get(group):
                problems.append(f"{where}.type: needs the '{group}' observations, but this run has no {group}")
            elif group not in GROUPS:
                problems.append(f"{where}.type: unknown observation group '{group}'")
    for where, found in [*([("task", classes["task"])] if "task" in classes else []), *readers] if robot else []:
        needs = getattr(found, "needs", ())
        for part in needs:
            if part not in robot.parts:
                problems.append(f"{where}.type: needs a robot with {PARTS.get(part, part)}, which '{section.type}' does not have")
        if "model" in getattr(found, "groups", ()) and "fixed_base" not in robot.parts | set(needs) and mode != "body_velocity":
            problems.append(f"{where}.type: needs to know how a command moves the robot. Without a fixed base, that is known only for the command body_velocity")
    if robot and mode == "body_velocity" and "driving" not in robot.parts:
        problems.append(f"controller.type: commands a body velocity, which '{section.type}' cannot follow")
    if robot and mode in ("joint_velocity", "joint_torque") and not robot.joints:
        problems.append(f"controller.type: commands the joints, and '{section.type}' has none")
    if robot and robot.walking and mode == "body_velocity" and physics and physics.rate_hz % robot.walking.rate_hz:
        problems.append(f"physics.rate_hz: {physics.rate_hz} is not a whole multiple of {robot.walking.rate_hz}, which is how often the policy of '{section.type}' decides")
    if mode == "body_velocity" and parts["monitor"] and parts["monitor"].joint_deceleration:
        problems.append("monitor.joint_deceleration: has no effect here. A robot that follows a body velocity brakes as its description says")
    if problems:
        return None, problems
    return Config(**parts, robot_description=robot, task_class=classes["task"], task_params=settings["task"],
                  controller_class=classes["controller"], controller_params=settings["controller"], human=human, filters=filters,
                  behaviors=behaviors, person_behavior=person_behavior, obstacles=obstacles, command=mode), []  # fmt: skip


def load(path):
    """Read and check a file. Raises ConfigError with every problem."""
    path = Path(path)
    sys.path.insert(0, str(path.resolve().parent))  # your own tasks and controllers may sit next to the file
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ConfigError([f"not valid YAML: {error}"]) from error
    config, problems = check(raw)
    if problems:
        raise ConfigError(problems)
    return config
