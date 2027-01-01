"""The examples in the docs have to work exactly as they are written."""

import re
import sys
from pathlib import Path

import pytest
import yaml
from conftest import WALL, make_config

from hrisim import cli
from hrisim.config import check
from hrisim.simulator.loop import Simulation

DOCS = Path(__file__).parent.parent / "docs/interfaces"


def blocks(page, language):
    return re.findall(rf"```{language}\n(.*?)```", (DOCS / page).read_text(), re.S)


@pytest.mark.parametrize(
    "page, name, where",
    [
        ("controller.md", "Brake", "controller"), ("controller.md", "SlowNearZones", "filter"), ("controller.md", "ManyHoming", "controller"),
        ("controller.md", "Follow", "controller"),
        ("zones.md", "Grows", "behavior"), ("task.md", "Touch", "task"), ("behavior.md", "Hesitant", "person"),
    ],  # fmt: skip
)
def test_code_examples_run(page, name, where, tmp_path, monkeypatch, device):
    module = f"docs_{name.lower()}"
    (tmp_path / f"{module}.py").write_text(next(b for b in blocks(page, "python") if f"class {name}(" in b))
    monkeypatch.syspath_prepend(tmp_path)
    part = {"type": f"{module}:{name}"}
    sections = {"task": {"task": part}, "controller": {"controller": part}, "filter": {"filters": [part], "zones": {"items": [WALL]}}, "behavior": {"zones": {"items": [{**WALL, "behavior": part}]}},
                "person": {"human": {"type": "scripted", "speed": 1, "behavior": part}}}  # fmt: skip
    sim = Simulation(make_config(**sections[where]), device)
    for _ in range(5):
        sim.step()
    assert not sim.physics.broken.any() and not (sim.episode > 0).any()


def test_the_example_task_can_be_done(tmp_path, monkeypatch, device):
    (tmp_path / "my_tasks.py").write_text(blocks("task.md", "python")[0])
    monkeypatch.syspath_prepend(tmp_path)
    sim = Simulation(make_config(task={"type": "my_tasks:Touch"}, run={"episodes_per_env": 1, "episode_length_s": 6}), device)
    while not sim.done():
        sim.step()
    assert (sim.metrics.result == 0).all()


def test_the_quick_start_works_as_written(tmp_path, monkeypatch, device, capsys):
    """Both files as they are in the docs, next to each other, and the command that uses them."""
    (code,), (config,) = blocks("../quick-start.md", "python"), blocks("../quick-start.md", "yaml")
    (tmp_path / "my_controller.py").write_text(code)
    (tmp_path / "my_run.yaml").write_text(config)
    assert "uv run hrisim run my_run.yaml" in (DOCS / "../quick-start.md").read_text()
    monkeypatch.setitem(sys.modules, "my_controller", None)  # other tests have a file of that name. Afterwards all is as before
    del sys.modules["my_controller"]
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run", "my_run.yaml", "--device", device]) == 0
    shown = capsys.readouterr().out
    assert "Episodes        128:" in shown and float(re.search(r"Success rate +([\d.]+)%", shown).group(1)) > 90


def test_config_examples_are_valid():
    whole = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if b.startswith("schema")))
    filters = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if b.startswith("filters")))
    human = {"type": "scripted", "motion": "walk_in", "speed": 1}
    precise = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if "target_precision" in b and "schema" not in b))
    assert check(whole)[1] == [] and check({**whole, **filters})[1] == [] and check({**whole, "run": {**whole["run"], **precise["run"]}})[1] == []
    solid = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if b.startswith("obstacles")))
    assert check({**whole, **solid})[1] == [] and solid["obstacles"]
    person = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if "type: sequence" in b))
    assert check({**whole, **person})[1] == []
    for block in blocks("zones.md", "yaml"):
        if block.startswith("- name"):
            assert check({**whole, "human": human, "zones": {"items": yaml.safe_load(block)}})[1] == [], block
