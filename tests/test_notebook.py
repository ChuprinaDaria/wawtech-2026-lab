"""The Colab notebook of project 4, checked without Colab: it is well formed and points at what exists."""
import ast
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = json.loads((ROOT / "p4-detector" / "train.ipynb").read_text(encoding="utf-8"))
CODE = ["".join(cell["source"]) for cell in NOTEBOOK["cells"] if cell["cell_type"] == "code"]


def test_format():
    assert NOTEBOOK["nbformat"] == 4 and len(NOTEBOOK["cells"]) > 8
    assert all(cell["cell_type"] in ("code", "markdown") for cell in NOTEBOOK["cells"])


def test_it_is_saved_clean():
    assert all(cell["outputs"] == [] and cell["execution_count"] is None
               for cell in NOTEBOOK["cells"] if cell["cell_type"] == "code")


def test_code_cells_are_python():
    for source in CODE:
        python = "\n".join(line for line in source.splitlines() if not line.startswith(("!", "%")))
        ast.parse(python)


def test_it_installs_the_versions_of_the_lock():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    pins = [d for d in project["optional-dependencies"]["train"] + project["dependencies"]
            if d.startswith(("ultralytics==", "onnxruntime=="))]
    assert len(pins) == 2 and all(pin in CODE[0] for pin in pins), pins


def test_every_script_it_calls_exists():
    text = json.dumps(NOTEBOOK)
    scripts = set(re.findall(r"p4-detector/\w+\.py", text))
    assert {"p4-detector/tiles.py", "p4-detector/train.py", "p4-detector/worst.py"} <= scripts
    assert all((ROOT / s).exists() for s in scripts)
    assert all((ROOT / "p4-detector" / "train.py").read_text().count(flag) for flag in re.findall(r"--[a-z-]+", " ".join(
        line for line in text.split("\\n") if "train.py" in line)))
