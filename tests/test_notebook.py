"""What a reader runs first must keep working: the notebook's cells and the README's example."""

from __future__ import annotations

import contextlib
import copy
import io
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebook" / "big_data_ai_agents.ipynb"


def printed(cell) -> str:
    return "".join(o.get("text", "") for o in cell.get("outputs", []) if o.output_type == "stream").strip()


def test_the_notebook_runs_and_prints_what_it_ships_with():
    shipped = nbformat.read(NOTEBOOK, as_version=4)
    fresh = copy.deepcopy(shipped)
    for cell in fresh.cells:
        cell.pop("outputs", None) if cell.cell_type != "code" else cell.update(outputs=[], execution_count=None)
    NotebookClient(fresh, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    for i, (a, b) in enumerate(zip(shipped.cells, fresh.cells, strict=True)):
        if a.cell_type == "code":
            assert printed(b) == printed(a), f"cell {i}"


def test_the_readme_example_prints_what_it_says():
    code = re.search(r"^```python\n(.*?)^```", (ROOT / "README.md").read_text("utf-8"), re.M | re.S).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {})  # noqa: S102  (our own README)
    said = re.findall(r"^print\(.*\)\s+# (.+)$", code, re.M)
    assert said and out.getvalue().splitlines() == said
