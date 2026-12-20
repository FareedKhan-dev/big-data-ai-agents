"""refinery/programs.py: the extraction programs the Engineer writes, checked, budgeted and run.

A program serves one kind of document. It is a list of named RE2 patterns, a map from each field to the
patterns that can fill it, and a short chooser function that picks one candidate per field from the text
around each hit. RE2's time grows only with the text's length, so no pattern can hang, and RE2 itself refuses
lookbehind, lookahead and back-references at compile time.

Budgets are counted, never timed (this PC's speed says nothing about the VM): at most MAX_PATTERNS patterns, a
total compiled size of at most MAX_PROGRAM_SIZE, and the characters scanned (patterns times text length) are
reported per document. The chooser is vetted on its syntax tree before it can run: one function, no imports,
no loops that can run forever, no names that reach files, the network or the interpreter. It runs with a short
list of builtins plus refinery.toolbox's helpers.

The Tester runs programs here on at most config.TESTER_DOC_LIMIT documents at a time, in a fresh subprocess
with a timeout and no keys in its environment (run_sandboxed). On the VM, after the review has read each program,
they run in-process (run).
"""

from __future__ import annotations

import ast
import builtins
import itertools
import json
import re
from dataclasses import asdict, dataclass, field

import numpy as np
import re2

from . import config, sandbox, toolbox

MAX_PATTERNS = 16
MAX_PROGRAM_SIZE = 12_000  # the sum of RE2's compiled sizes; a realistic 16-pattern program is 7,457 (D10). The final
# budget is set from session A's timing of that program (vm/gates.py), never guessed on this PC
CONTEXT = 80  # characters of text the chooser sees on each side of a hit
MAX_CANDIDATES = 50  # hits kept per field and document, in text order
MIN_MEMORIZED = 12  # a label at least this long, found in a program, means the program memorized an answer

SAFE_BUILTINS = {name: getattr(builtins, name)
                 for name in ("len", "min", "max", "sorted", "enumerate", "range", "int", "float", "str", "bool",
                              "list", "dict", "set", "tuple", "abs", "any", "all", "zip", "round", "sum",
                              "isinstance", "reversed")}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "memoryview", "type", "object", "super", "dir",
                   "classmethod", "staticmethod", "property", "help", "exit", "quit", "print"}
FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef,
                   ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef, ast.With, ast.Raise, ast.Delete)

try:
    _OPTS = re2.Options()
    _OPTS.log_errors = False  # a refused pattern is reported to the Engineer, not printed to stderr
except Exception:  # noqa: BLE001  an older wrapper without options: compile with the defaults
    _OPTS = None


def _compile(pattern: str):
    return re2.compile(pattern, options=_OPTS) if _OPTS is not None else re2.compile(pattern)


@dataclass
class Program:
    """One extraction program, stored as data until the sandbox runs it."""
    kind: str
    # Pattern name to RE2 pattern, where group 1 is the value
    patterns: dict[str, str]
    # Field to the names of the patterns that can fill it
    fields: dict[str, list[str]]
    # Python source that defines choose(field, cands)
    chooser: str
    name: str = ""
    version: int = 1

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text: str) -> "Program":
        return Program(**json.loads(text))


@dataclass
class Extraction:
    value: str
    start: int
    end: int
    pattern: str
    n_candidates: int


@dataclass
class RunStats:
    char_scans: int = 0  # patterns times characters, the program's counted cost on this document
    hits: int = 0
    errors: list[str] = field(default_factory=list)


def compiles(pattern: str) -> bool:
    try:
        _compile(pattern)
        return True
    except Exception:  # noqa: BLE001  RE2 refuses lookaround, back-references, bad syntax
        return False


def vet(p: Program) -> list[str]:
    """Every reason the program may not run; [] when it may."""
    problems = []
    if not p.patterns:
        problems.append("the program has no patterns")
    if len(p.patterns) > MAX_PATTERNS:
        problems.append(f"{len(p.patterns)} patterns, more than the budget of {MAX_PATTERNS}")
    size = 0
    for name, pat in p.patterns.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name):
            problems.append(f"pattern name {name!r} is not a short lowercase identifier")
        try:
            rx = _compile(pat)
            size += rx.programsize
        except Exception as exc:  # noqa: BLE001  RE2 refuses lookaround, back-references, bad syntax
            problems.append(f"pattern {name} does not compile under RE2: {str(exc)[:120]}")
    if size > MAX_PROGRAM_SIZE:
        problems.append(f"compiled size {size} is over the budget of {MAX_PROGRAM_SIZE}")
    for f, names in p.fields.items():
        missing = [n for n in names if n not in p.patterns]
        if missing:
            problems.append(f"field {f} names unknown patterns {missing}")
    problems += vet_chooser(p.chooser)
    return problems


def vet_chooser(src: str) -> list[str]:
    """The chooser's syntax tree checked: choose(field, cands) defined once at the top level, safe parts only.

    Helper functions, beside choose or inside it, are allowed (D32): with no imports and the short builtins they
    can do nothing choose cannot, and the Engineer writes them by habit (a third of its first programs were refused
    for one). A constant pattern given to the toolbox's search or sub must compile under RE2."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"the chooser does not parse: {exc.msg} (line {exc.lineno})"]
    problems = []
    chooses = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "choose"]
    if not (len(chooses) == 1 and len(chooses[0].args.args) == 2):
        problems.append("the chooser must define choose(field, cands) once, at the top level")
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.Assign, ast.Expr)):
            problems.append(f"top-level {type(n).__name__} is not allowed")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            problems.append(f"{type(node).__name__} is not allowed in a chooser")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"the name {node.id} is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            problems.append(f"the attribute {node.attr} is not allowed")
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in toolbox.REGEX_HELPERS
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                and not compiles(node.args[0].value)):
            problems.append(f"the pattern {node.args[0].value[:60]!r} given to {node.func.id} does not compile "
                            f"under RE2")
    return sorted(set(problems))


def memorized(p: Program, labels: set[str]) -> list[str]:
    """Training labels of MIN_MEMORIZED or more characters that appear in the program's text: a program that
    contains its answers would score well and learn nothing, so it is refused."""
    blob = (" ".join(p.patterns.values()) + " " + p.chooser).lower()
    unescaped = re.sub(r"\\(.)", r"\1", blob)
    found = []
    for lab in labels:
        s = toolbox.squash(lab).lower()
        if len(s) >= MIN_MEMORIZED and (s in blob or s in unescaped or re.escape(s) in blob):
            found.append(lab)
    return sorted(found)


def value_span(m, groups: int) -> tuple[int, int]:
    """Where a hit's value is: the whole match when the pattern has no group, else from the start of the first group
    that took part in the match to the end of the last (a date in three groups is the date). A group that did not
    take part has the span (-1, -1). Before D31 a pattern with two groups was refused."""
    spans = [m.span(i) for i in range(1, groups + 1)]
    spans = [(x, y) for x, y in spans if x >= 0]
    if not spans:
        return m.start(), m.end()
    return min(x for x, _ in spans), max(y for _, y in spans)


class _CharMap:
    """Byte offsets to character offsets in one UTF-8 encoded region (D38)."""

    __slots__ = ("raw", "_chars")

    def __init__(self, raw: bytes):
        self.raw, self._chars = raw, None

    def at_char(self, k: int) -> bool:
        """Whether byte offset k starts a character, or is the end: a UTF-8 continuation byte is 10xxxxxx."""
        return k >= len(self.raw) or (self.raw[k] & 0xC0) != 0x80

    def char(self, k: int) -> int:
        """The character offset of byte offset k (a character's start, or the end)."""
        if self._chars is None:
            starts = (np.frombuffer(self.raw, dtype=np.uint8) & 0xC0) != 0x80
            self._chars = np.concatenate(([0], np.cumsum(starts))).tolist()
        return self._chars[k]

    def width(self, k: int) -> int:
        """The bytes of the character that starts at byte offset k."""
        b = self.raw[k]
        return 1 if b < 0x80 else 2 if b < 0xE0 else 3 if b < 0xF0 else 4


def encode_region(view: str) -> tuple[bytes, _CharMap | None]:
    """A region's UTF-8 bytes, encoded once for all its patterns, and its byte-to-character map (None when ASCII)."""
    raw = view.encode("utf-8")
    return raw, None if view.isascii() else _CharMap(raw)


def spans_of(rx, view: str, raw: bytes, cmap: _CharMap | None) -> list[tuple[int, int]]:
    """The value spans, in characters of `view`, of the first MAX_CANDIDATES matches of rx: what
    `rx.finditer(view)` gives, found on the region's bytes (`raw`, encoded once for every pattern), with no
    decoding of each match back to characters (D38).

    The wrapper's str path encodes the whole text for every call and decodes every match. Its bytes path finds the
    same matches: it calls RE2 with the same bytes and positions, and moves past a match to its end the same way.
    Only an empty match differs (the bytes path steps one byte, the str path one character), so an ASCII region
    uses the bytes path as it is, and any other region steps one character itself. A match that does not start and
    end on a character (only a byte pattern such as \\C can do that) sends the pattern back to the str path."""
    if cmap is None:  # ASCII: one byte is one character
        return [value_span(m, rx.groups) for m in itertools.islice(rx.finditer(raw), MAX_CANDIDATES)]
    out, pos, n = [], 0, len(raw)
    while len(out) < MAX_CANDIDATES:
        m = rx.search(raw, pos)
        if m is None:
            break
        ms, me = m.span()
        s, e = value_span(m, rx.groups)
        if not (cmap.at_char(ms) and cmap.at_char(me) and cmap.at_char(s) and cmap.at_char(e)):
            return [value_span(x, rx.groups) for x in itertools.islice(rx.finditer(view), MAX_CANDIDATES)]
        out.append((cmap.char(s), cmap.char(e)))
        if pos == n:
            break
        pos = pos + cmap.width(pos) if pos == me else me
    return out


class Compiled:
    """A vetted program, compiled once and run on many documents in this process."""

    def __init__(self, p: Program):
        problems = vet(p)
        if problems:
            raise ValueError("; ".join(problems))
        self.program = p
        self.rx = {name: _compile(pat) for name, pat in p.patterns.items()}
        # RE2's literal prefilter (FilteredRE2) learns from the words each pattern requires which patterns could
        # match the text, and only those are searched: a pattern whose required words are all missing has no match,
        # so the hits are the same (D39). It replaces D18's RE2 Set, whose one automaton over all the patterns cost
        # session B's tier 63% of its time. A pattern that requires no word is always searched. Without the
        # wrapper's Filter, every pattern is searched.
        self.names = list(self.rx)
        self.prefilter = None
        if len(self.rx) > 1:
            try:
                f = re2.Filter()
                for pat in p.patterns.values():
                    f.Add(pat, _OPTS if _OPTS is not None else re2.Options())
                f.Compile()
                self.prefilter = f
            except Exception:  # noqa: BLE001
                self.prefilter = None
        scope = {"__builtins__": dict(SAFE_BUILTINS), **toolbox.HELPERS}
        exec(compile(p.chooser, f"<chooser {p.kind} {p.name}>", "exec"), scope)  # noqa: S102  vetted above
        self.choose = scope["choose"]

    def run(self, text: str, region: tuple[int, int] | None = None) -> tuple[dict[str, Extraction | None], RunStats]:
        """Every field's value on one document, scanning `region` (default: the full text)."""
        a, b = region or (0, len(text))
        view = text[a:b]
        st = RunStats(char_scans=len(view) * len(self.rx))  # the budget's count: every pattern over the text
        raw, cmap = encode_region(view)  # once for every pattern (D38)
        live = self.could_match(raw)
        hits: dict[str, list[dict]] = {}
        for name, rx in self.rx.items():
            out = []
            for s, e in (spans_of(rx, view, raw, cmap) if live is None or name in live else ()):
                s, e = s + a, e + a
                out.append({"pattern": name, "value": text[s:e], "start": s, "end": e,
                            "before": text[max(0, s - CONTEXT):s], "after": text[e:e + CONTEXT]})
            hits[name] = out
            st.hits += len(out)
        return self._choose(hits, st)

    def could_match(self, raw: bytes) -> set[str] | None:
        """The patterns the prefilter cannot rule out on these bytes; None when there is no prefilter (all run)."""
        if self.prefilter is None:
            return None
        return {self.names[i] for i in self.prefilter.Match(raw, True) or ()}

    def run_reference(self, text: str, region: tuple[int, int] | None = None) -> tuple[dict[str, Extraction | None],
                                                                                         RunStats]:
        """run as it was before D38 (the wrapper's str path), kept so the tests can check run against it."""
        a, b = region or (0, len(text))
        view = text[a:b]
        st = RunStats(char_scans=len(view) * len(self.rx))
        live = None
        if self.prefilter is not None:
            live = {self.names[i] for i in self.prefilter.Match(view, True) or ()}
        hits: dict[str, list[dict]] = {}
        for name, rx in self.rx.items():
            out = []
            for m in (rx.finditer(view) if live is None or name in live else ()):
                s, e = value_span(m, rx.groups)
                s, e = s + a, e + a
                out.append({"pattern": name, "value": text[s:e], "start": s, "end": e,
                            "before": text[max(0, s - CONTEXT):s], "after": text[e:e + CONTEXT]})
                if len(out) >= MAX_CANDIDATES:
                    break
            hits[name] = out
            st.hits += len(out)
        return self._choose(hits, st)

    def _choose(self, hits: dict[str, list[dict]], st: RunStats) -> tuple[dict[str, Extraction | None], RunStats]:
        """One value per field from its patterns' hits, by the chooser."""
        result: dict[str, Extraction | None] = {}
        for f, names in self.program.fields.items():
            cands = sorted((c for n in names for c in hits.get(n, [])), key=lambda c: c["start"])[:MAX_CANDIDATES]
            result[f] = None
            if not cands:
                continue
            try:
                pick = self.choose(f, [dict(c) for c in cands])
            except Exception as exc:  # noqa: BLE001  a chooser error costs this field only
                st.errors.append(f"{f}: {type(exc).__name__}: {str(exc)[:80]}")
                continue
            if isinstance(pick, dict) and isinstance(pick.get("cand"), int) and 0 <= pick["cand"] < len(cands):
                c = cands[pick["cand"]]
                value = pick.get("value")
                result[f] = Extraction(str(value) if value is not None else c["value"], c["start"], c["end"],
                                       c["pattern"], len(cands))
            elif pick is not None:
                st.errors.append(f"{f}: choose returned {type(pick).__name__}, not {{'cand': index, 'value': ...}}")
        return result, st


def run(p: Program, texts: list[str]) -> list[tuple[dict[str, Extraction | None], RunStats]]:
    """In-process run (the VM, after review); this PC may run at most config.PC_DOC_LIMIT documents."""
    config.size_guard(len(texts), "programs.run")
    cp = Compiled(p)
    return [cp.run(t) for t in texts]


# The runner's own results: a chooser cannot print (vet refuses print), so stdout holds only this JSON. The
# sandbox's default cap (20,000 characters, for untrusted output) cut 100 documents' results, which then failed to
# parse and read as "does not run" (D31).
RESULT_CAP = 64_000_000

RUNNER = """
import json, sys
sys.path.insert(0, {root!r})
from refinery import programs
p = programs.Program.from_json(open("program.json", encoding="utf-8").read())
texts = json.load(open("docs.json", encoding="utf-8"))
cp = programs.Compiled(p)
out = []
for t in texts:
    res, st = cp.run(t)
    out.append({{"fields": {{f: (x.__dict__ if x else None) for f, x in res.items()}},
                 "char_scans": st.char_scans, "hits": st.hits, "errors": st.errors}})
print(json.dumps(out))
"""


def run_sandboxed(p: Program, texts: list[str], timeout: float = 120.0) -> list[dict]:
    """The Tester's run on this PC: a fresh subprocess, a timeout, no keys, at most TESTER_DOC_LIMIT documents."""
    if len(texts) > config.TESTER_DOC_LIMIT:
        raise config.TooBigForThisPC(f"the Tester runs at most {config.TESTER_DOC_LIMIT} documents at a time")
    problems = vet(p)
    if problems:
        raise ValueError("; ".join(problems))
    r = sandbox.run_python(RUNNER.format(root=str(config.ROOT)), timeout=timeout,
                           files={"program.json": p.to_json(), "docs.json": json.dumps(texts)},
                           stdout_cap=RESULT_CAP)
    if r.timed_out:
        raise TimeoutError(f"the program ran past {timeout} s on {len(texts)} documents")
    if r.returncode != 0:
        raise RuntimeError(f"the sandboxed run failed: {r.stderr[-400:]}")
    if len(r.stdout) >= RESULT_CAP:
        raise RuntimeError(f"the run's results reached {RESULT_CAP:,} characters and were cut")
    return json.loads(r.stdout)
