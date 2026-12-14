"""Reads and checks run configs. The format is described in docs/interfaces/run-config.md."""

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, ValidationError, model_validator

from hrisim import robots

SHAPES = ("sphere", "capsule", "box", "half_space")
LATER = "is described in the docs but not available yet"
NOT_YET = {
    "human", "run.target_precision", "output.record_env", "output.checkpoint_minutes", "monitor.reaction_time_s",
    "monitor.joint_deceleration", "monitor.near_distance",
}  # fmt: skip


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


def _at_least(limit, strict=False):
    def test(r):
        if r.min < limit or (strict and r.min == limit):
            raise ValueError(f"must be {'greater than' if strict else 'at least'} {limit}")
        return r

    return AfterValidator(test)


Length = Annotated[Setting, _at_least(0, strict=True)]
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


class Zone(Params):
    name: str = Field(pattern=r"^[\w-]+$")
    shape: Annotated[Sphere | Capsule | Box | HalfSpace, Field(discriminator="type")]
    rule: Literal["keep_out", "keep_in"] = "keep_out"
    attach_to: Literal["environment"] = "environment"
    position: Vector = [0, 0, 0]
    orientation: Annotated[list[float], Field(min_length=4, max_length=4)] = [0, 0, 0, 1]
    margin: Annotated[Setting, _at_least(0)] = 0
    active: list[tuple[Annotated[float, Field(ge=0)], Annotated[float, Field(gt=0)]]] | None = None
    links: Annotated[list[str], Field(min_length=1)] | None = None

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)

    @model_validator(mode="after")
    def sensible(self):
        if sum(v * v for v in self.orientation) < 1e-6:
            raise ValueError("orientation must not be all zeros")
        if any(start >= end for start, end in self.active or []):
            raise ValueError("each active window must end after it starts")
        return self


class Run(Params):
    name: str = Field(pattern=r"^[\w-]+$")
    seed: int = Field(ge=0, lt=2**31)
    num_envs: int = Field(1024, ge=1)
    episodes_per_env: int = Field(ge=1)
    episode_length_s: float = Field(gt=0)


class RobotSection(Params):
    type: str
    start_joints: list[float] | None = None
    start_noise: float = Field(0, ge=0)


class TaskSection(Params):
    type: str
    params: dict[str, Any] = {}


class ControllerSection(TaskSection):
    rate_hz: int = Field(100, ge=1)


class Zones(Params):
    capacity: int = Field(16, ge=1)
    items: list[Zone] = []


class Monitor(Params):
    mode: Literal["log"] = "log"


class Solver(Params):
    contacts_per_env: int = Field(100, ge=1)
    constraints_per_env: int = Field(300, ge=1)


class PhysicsSection(Params):
    rate_hz: int = Field(500, ge=1)
    solver: Solver = Solver()


class Output(Params):
    folder: str = "runs"


SECTIONS = {
    "run": Run, "robot": RobotSection, "task": TaskSection, "controller": ControllerSection, "zones": Zones,
    "monitor": Monitor, "physics": PhysicsSection, "output": Output,
}  # fmt: skip
REQUIRED = ("run", "robot", "task", "controller")


@dataclass
class Config:
    """A checked config. The classes and their settings are ready to be used."""

    run: Run
    robot: RobotSection
    task: TaskSection
    controller: ControllerSection
    zones: Zones
    monitor: Monitor
    physics: PhysicsSection
    output: Output
    task_class: type
    task_params: Params
    controller_class: type
    controller_params: Params

    @property
    def ticks(self):
        """Physics steps per control step."""
        return self.physics.rate_hz // self.controller.rate_hz

    @property
    def episode_steps(self):
        return max(1, round(self.run.episode_length_s * self.controller.rate_hz))

    def resolved(self):
        """The whole config with every default filled in."""
        out = {"schema": 1} | {name: getattr(self, name).model_dump(mode="json") for name in SECTIONS}
        out["task"]["params"] = self.task_params.model_dump(mode="json")
        out["controller"]["params"] = self.controller_params.model_dump(mode="json")
        return out


def _place(*parts):
    text = ""
    for part in parts:
        if isinstance(part, int):
            text += f"[{part}]"
        elif part not in SHAPES:
            text += f".{part}" if text else str(part)
    return text


def _validate(model, data, *where):
    """The checked model or None, and the problems found."""
    try:
        return model.model_validate(data), []
    except ValidationError as error:
        problems = []
        for e in error.errors():
            place, message = _place(*where, *e["loc"]), e["msg"].removeprefix("Value error, ")
            if e["type"] == "extra_forbidden":
                message = LATER if place in NOT_YET else "unknown key"
            elif e["type"] == "missing":
                message = "is required"
            elif e["type"] == "string_pattern_mismatch":
                message = "may only contain letters, digits, - and _"
            elif place == "monitor.mode" and e["input"] in ("stop", "reset"):
                message = f"'{e['input']}' {LATER}"
            elif place.endswith("attach_to"):
                message = f"attaching to '{e['input']}' {LATER}"
            problems.append(f"{place}: {message}")
        return None, problems


def find_class(kind, name):
    """A built-in task or controller, or your own as 'module:Class'."""
    package = importlib.import_module(f"hrisim.{kind}s")
    if ":" in name:
        module, _, attribute = name.partition(":")
        try:
            found = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"cannot load '{name}': {error}") from error
        base = getattr(package, kind.capitalize())
        if not (isinstance(found, type) and issubclass(found, base)):
            raise ValueError(f"'{name}' is not a hrisim.{kind}s.{kind.capitalize()}")
        return found
    if name not in package.BUILT_IN:
        raise ValueError(f"unknown {kind} '{name}'. Built in: {', '.join(package.BUILT_IN)}. Your own: module:Class")
    return package.BUILT_IN[name]


def check(raw):
    """Check a config that was read from YAML. Returns the Config or None, and all problems."""
    if not isinstance(raw, dict):
        return None, ["the file must contain sections such as 'run' and 'robot'"]
    problems = []
    if raw.get("schema") != 1:
        problems.append("schema: must be 1")
    for name in raw:
        if name not in SECTIONS and name != "schema" and not (name == "filters" and not raw[name]):
            problems.append(f"{name}: {LATER if name in ('human', 'filters') else 'unknown section'}")
    parts = {}
    for name, model in SECTIONS.items():
        if name in REQUIRED and raw.get(name) is None:
            problems.append(f"{name}: is required")
            parts[name] = None
            continue
        parts[name], found = _validate(model, raw.get(name) or {}, name)
        problems += found

    # Checks across sections run wherever the sections they need are valid, so one report lists everything.
    robot = None
    if section := parts["robot"]:
        robot = robots.get(section.type)
        if robot is None:
            problems.append(f"robot.type: unknown robot '{section.type}'")
        elif section.start_joints is not None:
            if len(section.start_joints) != len(robot.joints):
                problems.append(f"robot.start_joints: needs {len(robot.joints)} values, has {len(section.start_joints)}")
            elif not all(lo <= q <= hi for lo, q, hi in zip(robot.lower, section.start_joints, robot.upper)):
                problems.append("robot.start_joints: beyond the joint limits")
    physics, controller, run, zones = (parts[n] for n in ("physics", "controller", "run", "zones"))
    if physics and controller and physics.rate_hz % controller.rate_hz:
        problems.append(f"physics.rate_hz: {physics.rate_hz} is not a whole multiple of controller.rate_hz, {controller.rate_hz}")
    if run and controller and run.episode_length_s * controller.rate_hz < 1:
        problems.append("run.episode_length_s: shorter than one control step")
    if zones:
        if len(zones.items) > zones.capacity:
            problems.append(f"zones.items: {len(zones.items)} zones do not fit in a capacity of {zones.capacity}")
        names = [zone.name for zone in zones.items]
        for i, zone in enumerate(zones.items):
            if zone.name in names[:i]:
                problems.append(f"zones.items[{i}].name: '{zone.name}' is used twice")
            for link in (zone.links or []) if robot else []:
                if link not in robot.link_names:
                    problems.append(f"zones.items[{i}].links: unknown link '{link}'. Known: {', '.join(robot.link_names)}")
    classes, settings = {}, {}
    for kind in ("task", "controller"):
        if parts[kind] is None:
            continue
        try:
            classes[kind] = find_class(kind, parts[kind].type)
        except ValueError as error:
            problems.append(f"{kind}.type: {error}")
            continue
        settings[kind], found = _validate(classes[kind].Params, parts[kind].params, kind, "params")
        problems += found
    if "controller" in classes:
        mode, groups = classes["controller"].mode, set(classes["controller"].groups)
        if mode != "joint_velocity":
            problems.append(f"controller.type: command mode '{mode}' {LATER}")
        for group in sorted(groups - {"meta", "robot", "task"}):
            if group == "zones" and zones and not zones.items:
                problems.append("controller.type: needs the 'zones' observations, but this run has no zones")
            elif group != "zones":
                problems.append(f"controller.type: observation group '{group}' {LATER}")
    if problems:
        return None, problems
    return Config(**parts, task_class=classes["task"], task_params=settings["task"],
                  controller_class=classes["controller"], controller_params=settings["controller"]), []  # fmt: skip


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
