"""tools/check_seal.py: the sealed predictions and exam rules, hashed and checked (notes/hypotheses.md).

    python tools/check_seal.py write    seal now: writes notes/hypotheses.sha256 (refused when a seal exists)
    python tools/check_seal.py check    every sealed item against its hash; exit 1 on any change

An item is a whole file ('refinery/matching.py') or one function's source inside a file
('refinery/toolbox.py::parse_date'), so a file that also serves other parts (the choosers' toolbox) can change
elsewhere without breaking the seal. A change after sealing is recorded as an amendment in notes/hypotheses.md and a
new seal line, never by editing the old one.
"""

from __future__ import annotations

import ast
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEAL = ROOT / "notes" / "hypotheses.sha256"
ITEMS = ("notes/hypotheses.md", "refinery/matching.py", "refinery/toolbox.py::parse_date",
         "refinery/toolbox.py::to_number", "refinery/cuad.py", "data/cuad/gold.json")


def source_of(item: str) -> bytes:
    """The bytes an item stands for: a whole file, or one top-level function's exact source lines."""
    path, _, fn = item.partition("::")
    data = (ROOT / path).read_bytes()
    if not fn:
        return data
    text = data.decode("utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            lines = text.splitlines(keepends=True)
            return "".join(lines[node.lineno - 1:node.end_lineno]).encode("utf-8")
    raise KeyError(f"{fn} not found in {path}")


def digest(item: str) -> str:
    return hashlib.sha256(source_of(item)).hexdigest()


def read_seal(path: Path = SEAL) -> dict[str, str]:
    """The latest sealed hash of every item (a later line for the same item is an amendment)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            h, item = line.split(maxsplit=1)
            out[item] = h
    return out


def write(path: Path = SEAL, items=ITEMS) -> list[str]:
    if path.exists():
        raise SystemExit(f"{path.name} exists: an amendment appends lines, it never rewrites the seal")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    lines = [f"# sealed {stamp}, before session B runs version 1 on any exam document and before any grading"]
    lines += [f"{digest(i)}  {i}" for i in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return lines


def check(path: Path = SEAL) -> list[str]:
    """The items whose content no longer matches their latest sealed hash."""
    return [i for i, h in read_seal(path).items() if digest(i) != h]


def main(argv: list[str] | None = None) -> None:
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    if cmd == "write":
        print("\n".join(write()))
        return
    changed = check()
    print("seal holds" if not changed else f"changed since sealed: {changed}")
    sys.exit(1 if changed else 0)


if __name__ == "__main__":
    main()
