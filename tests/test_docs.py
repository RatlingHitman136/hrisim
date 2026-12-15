"""The examples in the docs have to work exactly as they are written."""

import re
from pathlib import Path

import pytest
import yaml
from conftest import WALL, make_config

from hrisim.config import check
from hrisim.loop import Simulation

DOCS = Path(__file__).parent.parent / "docs/interfaces"


def blocks(page, language):
    return re.findall(rf"```{language}\n(.*?)```", (DOCS / page).read_text(), re.S)


@pytest.mark.parametrize(
    "page, name, where",
    [("controller.md", "Brake", "controller"), ("controller.md", "SlowNearZones", "filter"), ("zones.md", "Grows", "behavior")],
)
def test_code_examples_run(page, name, where, tmp_path, monkeypatch, device):
    module = f"docs_{name.lower()}"
    (tmp_path / f"{module}.py").write_text(next(b for b in blocks(page, "python") if f"class {name}(" in b))
    monkeypatch.syspath_prepend(tmp_path)
    part = {"type": f"{module}:{name}"}
    sections = {"controller": {"controller": part}, "filter": {"filters": [part], "zones": {"items": [WALL]}}, "behavior": {"zones": {"items": [{**WALL, "behavior": part}]}}}
    sim = Simulation(make_config(**sections[where]), device)
    for _ in range(5):
        sim.step()
    assert not sim.physics.broken.any() and not (sim.episode > 0).any()


def test_config_examples_are_valid():
    whole = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if b.startswith("schema")))
    filters = yaml.safe_load(next(b for b in blocks("run-config.md", "yaml") if b.startswith("filters")))
    human = {"type": "scripted", "motion": "walk_in", "speed": 1}
    assert check(whole)[1] == [] and check({**whole, **filters})[1] == []
    for block in blocks("zones.md", "yaml"):
        if block.startswith("- name"):
            assert check({**whole, "human": human, "zones": {"items": yaml.safe_load(block)}})[1] == [], block
