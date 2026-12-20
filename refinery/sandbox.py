"""Running model-written code on this laptop, as safely as a plain subprocess allows.

Each run gets a fresh temporary folder, Python in isolated mode (-I: no user site, no current-folder
imports), a timeout, a cap on how much output is kept, and an environment with every key and token
removed. An import allowlist is checked on the syntax tree before anything runs.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

KEEP_ENV = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "PATHEXT", "COMSPEC", "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL")
OUTPUT_CAP = 20_000   # characters kept from each of stdout and stderr


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    blocked: str = ""      # why the code was refused before running, if it was


def imports_of(code: str) -> set[str]:
    """Top-level module names a piece of code imports (syntax tree only, nothing is executed)."""
    names = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV}
    env["PATH"] = str(Path(sys.executable).parent)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"
    if extra:
        env.update(extra)
    return env


def _strip(text: str, folder: Path) -> str:
    """Output without the run's temporary folder, so the same code reads the same every time it runs."""
    for f in sorted({str(folder), str(folder.resolve())}, key=len, reverse=True):
        text = text.replace(f + os.sep, "").replace(f, ".")
    return text


def run_python(code: str, *, files: dict[str, str] | None = None, timeout: float = 30.0,
               allow: set[str] | None = None, python: str | None = None, args: list[str] | None = None,
               cwd: Path | None = None, stdout_cap: int = OUTPUT_CAP) -> RunResult:
    """Run `code` as main.py in a fresh folder holding `files` (name -> text)."""
    if allow is not None:
        try:
            used = imports_of(code)
        except SyntaxError as e:
            return RunResult(1, "", f"SyntaxError: {e}", False, blocked="syntax")
        extra = sorted(used - allow)
        if extra:
            return RunResult(1, "", f"blocked imports: {extra}", False, blocked="imports")
    with tempfile.TemporaryDirectory(prefix="pr_") as tmp:
        work = Path(cwd) if cwd else Path(tmp)
        for name, text in (files or {}).items():
            p = work / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")
        (work / "main.py").write_text(code, encoding="utf-8", newline="\n")
        cmd = [python or sys.executable, "-I", str(work / "main.py"), *(args or [])]
        try:
            proc = subprocess.run(cmd, cwd=work, env=clean_env(), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout)
            return RunResult(proc.returncode, _strip(proc.stdout, work)[:stdout_cap],
                             _strip(proc.stderr, work)[:OUTPUT_CAP], False)
        except subprocess.TimeoutExpired as e:
            out = _strip(e.stdout, work)[:stdout_cap] if isinstance(e.stdout, str) else ""
            return RunResult(-1, out, f"timed out after {timeout} s", True)
