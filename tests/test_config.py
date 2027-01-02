from pathlib import Path

import pytest
import yaml
from conftest import WALL, make_config, raw_config

from hrisim.config import ConfigError, check, load


def problems(**sections):
    return check(raw_config(**sections))[1]


@pytest.mark.parametrize("file", sorted(Path(__file__).parent.parent.glob("examples/*.yaml")), ids=lambda f: f.name)
def test_examples_are_valid(file):
    load(file)


def test_five_mistakes_are_all_reported_with_their_place():
    found = problems(
        run={"num_envs": 0},
        controller={"rate_hz": 30},
        task={"params": {"spred": 1}},
        zones={"items": [{**WALL, "links": ["elbow"]}, {"name": "ball", "shape": {"type": "sphere", "radius": -1}}]},
        robot={"colour": "red"},
    )
    places = {p.split(":")[0] for p in found}
    assert places == {"run.num_envs", "task.params.spred", "robot.colour", "zones.items[1].shape.radius", "physics.rate_hz"}, found


def test_mistakes_across_sections():
    two = problems(zones={"capacity": 1, "items": [WALL, WALL]})
    assert len(two) == 2 and "capacity" in two[0] and "used twice" in two[1]
    assert "unknown link 'elbow'" in problems(zones={"items": [{**WALL, "links": ["elbow"]}]})[0]
    assert "needs 7 values" in problems(robot={"start_joints": [0, 0]})[0]
    assert "beyond the joint limits" in problems(robot={"start_joints": [9, 0, 0, -1, 0, 1, 0]})[0]
    assert "unknown task 'jump'" in problems(task={"type": "jump"})[0]
    assert "has no zones" in problems(controller={"type": "helpers:ReadsZones"})[0]
    assert "cannot load" in problems(controller={"type": "nowhere:Nothing"})[0]
    assert "is not a" in problems(controller={"type": "pathlib:Path"})[0]


def test_mistakes_about_precision_and_output():
    target = {"metric": "success", "half_width": 0.1, "max_rounds": 1}
    found = problems(run={"target_precision": target}, output={"checkpoint_minutes": 0})
    assert len(found) == 3 and "greater than 0" in found[0] and "unknown metric 'success'" in found[1] and "at least episodes_per_env, 2" in found[2], found
    assert "greater than or equal to 0" in problems(output={"record_envs": -1})[0]
    assert problems(output={"record_envs": 0}) == problems(output={"record_envs": 999}) == [], "more than there are records all"


def test_mistakes_about_the_human_and_filters():
    human = {"type": "scripted", "motion": "reach", "speed": 0.5}
    person = {"name": "person", "attach_to": "human"}
    assert "this run has no human" in problems(zones={"items": [person]})[0]
    assert "counts as 10" in problems(human=human, zones={"capacity": 7, "items": [person]})[0]
    assert "leave them and the rule out" in problems(human=human, zones={"items": [{**person, "shape": WALL["shape"]}]})[0]
    assert "shape is required" in problems(zones={"items": [{"name": "nothing"}]})[0]
    assert "unknown 'left_foot'" in problems(human=human, zones={"items": [{**WALL, "attach_to": "left_foot"}]})[0]
    assert "not a whole multiple of 30" in problems(human={**human, "sensing_rate_hz": 30})[0]
    assert {p.split(":")[0] for p in problems(human={"type": "scripted", "motion": "dance"})} == {"human.motion", "human.speed"}
    assert "this run has no zones" in problems(filters=[{"type": "cbf"}])[0]
    assert problems(filters=[{"type": "cbf", "params": {"rate": 1}}], zones={"items": [WALL]}) == ["filters[0].params.rate: unknown key"]
    assert problems(filters={"type": "cbf"}) == ["filters: must be a list"]
    behaving = {**WALL, "behavior": {"type": "back_and_forth", "params": {"travel": [1, 0, 0]}}}
    assert problems(zones={"items": [behaving]}) == ["zones.items[0].behavior.params.speed: is required"]


def test_missing_sections_and_empty_files():
    assert check(None)[1] and check({})[1][0].startswith("schema")
    assert {"run: is required", "robot: is required"} <= set(check({"schema": 1})[1])


def test_numbers_may_be_random_ranges():
    config = make_config(zones={"items": [{**WALL, "margin": {"min": 0.1, "max": 0.2}}]})
    zone = config.zones.items[0]
    assert (zone.margin.min, zone.margin.max) == (0.1, 0.2) and zone.position[0].min == zone.position[0].max == 0.6
    assert "min must not be larger" in problems(zones={"items": [{**WALL, "margin": {"min": 2, "max": 1}}]})[0]


def test_resolved_config_describes_the_same_run(tmp_path):
    moving = {**WALL, "name": "moving", "behavior": {"type": "back_and_forth", "params": {"travel": [0, 1, 0], "speed": 0.5}}}
    config = make_config(
        zones={"items": [WALL, moving, {"name": "person", "attach_to": "human"}]}, filters=[{"type": "cbf"}],
        human={"type": "scripted", "motion": "walk_in", "speed": {"min": 0.5, "max": 1}},
    )  # fmt: skip
    file = tmp_path / "resolved.yaml"
    file.write_text(yaml.safe_dump(config.resolved()))
    assert load(file).resolved() == config.resolved()


def test_your_own_controller_can_sit_next_to_the_config(tmp_path):
    (tmp_path / "my_controller.py").write_text("from hrisim.robot.controllers import Controller\nclass Mine(Controller):\n    pass\n")
    file = tmp_path / "run.yaml"
    file.write_text(yaml.safe_dump(raw_config(controller={"type": "my_controller:Mine"})))
    assert load(file).controller_class.__name__ == "Mine"


def test_broken_yaml_is_a_normal_problem(tmp_path):
    file = tmp_path / "broken.yaml"
    file.write_text("run: [")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load(file)
