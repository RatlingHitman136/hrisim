"""The border between the robot and the simulator, as described in src/hrisim/interface.py."""

import ast
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).parent.parent / "src/hrisim"
# Who may not import whom. Everything below `runs` can use everything else.
FORBIDDEN = {
    "robot": ("simulator", "scenario", "runs", "server"),  # it would also exist without any simulator
    "scenario": ("robot", "simulator", "runs", "server"),
    "simulator": ("robot.controllers", "robot.filters", "scenario", "runs", "server"),  # it knows the robot, but not what controls it
    "interface.py": ("robot", "simulator", "scenario", "runs", "server"),
}


def imports(path):
    """Every module of this package that a file imports, also inside functions."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: write imports in full"
            yield from (f"{node.module}.{name.name}" for name in node.names)


@pytest.mark.parametrize("part", FORBIDDEN)
def test_the_parts_stay_apart(part):
    files = [SOURCE / part] if part.endswith(".py") else sorted((SOURCE / part).rglob("*.py"))
    assert files
    for path in files:
        for name in imports(path):
            for other in FORBIDDEN[part]:
                assert not (name + ".").startswith(f"hrisim.{other}."), f"{path.relative_to(SOURCE)} imports {name}"


def test_nothing_was_left_outside():
    assert {p.name for p in SOURCE.iterdir() if p.name != "__pycache__"} == {
        "__init__.py", "cli.py", "config.py", "gpu.py", "interface.py", "robot", "runs", "scenario", "server", "simulator", "web",
    }  # fmt: skip


def test_git_ignores_none_of_it():
    """The folder for results is called `runs` too. An ignored file is missing from every commit and from the package."""
    if not (SOURCE.parents[1] / ".git").exists():
        pytest.skip("not a git checkout")
    files = [str(p) for p in SOURCE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert subprocess.run(["git", "check-ignore", *files], cwd=SOURCE, capture_output=True, text=True).stdout == ""
