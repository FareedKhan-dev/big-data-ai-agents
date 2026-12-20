"""refinery/passplan.py: the plain logic of session C's single pass (D29), kept apart from the VM's threads, pools and
card so it can be tested here.

  plan        every file's row groups in order, which of them get the full pipeline (the 10M's shards and the
              outside ones) and which keep every document's votes (the exam shards)
  todo        what a run still has to do after a stop: a file's tier rows are one task (written whole, so a
              stopped file starts again), each full shard another (lake.shard_done)
  TierFiles   the tier's rows of each file as its row groups come back in any order; a file is complete when
              every row group has come back, and only then is it written
  HardQueue   hard documents for the text reader during the pass, best expected gain per cost first, kept only
              above the cut the trial measured; the reader takes them while its budget lasts
  cut_for     that cut: on the trial's hard documents, the ratio at which the documents above it, scaled to the
              number of documents the pass will see, use the reader's budget
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field


@dataclass
class FilePlan:
    file: int
    path: str
    groups: list[tuple[int, str, int]]  # (row group, shard, rows)
    full: set[str] = field(default_factory=set)
    exam: set[str] = field(default_factory=set)


def plan(index_rows: list[dict], full: set[str], exam: set[str]) -> list[FilePlan]:
    """Every file of the index in order, its row groups in order. A shard in `exam` must also be in `full`."""
    if not exam <= full:
        raise ValueError("an exam shard that does not get the full pipeline")
    by_file: dict[int, FilePlan] = {}
    for r in sorted(index_rows, key=lambda r: (r["file"], r["row_group"])):
        fp = by_file.setdefault(r["file"], FilePlan(r["file"], r["path"], []))
        if fp.path != r["path"]:
            raise ValueError(f"file {r['file']} has two paths")
        fp.groups.append((r["row_group"], r["shard"], r["rows"]))
        if r["shard"] in full:
            fp.full.add(r["shard"])
        if r["shard"] in exam:
            fp.exam.add(r["shard"])
    known = {s for fp in by_file.values() for _, s, _ in fp.groups}
    if full - known:
        raise ValueError(f"{len(full - known)} full shards are not in the index")
    return [by_file[f] for f in sorted(by_file)]


@dataclass
class Todo:
    file: FilePlan
    tier: bool  # the file's tier rows are still to be written
    full: list[str]  # its full shards still to be written, in row-group order


def todo(plans: list[FilePlan], tier_done, shard_done) -> list[Todo]:
    """What is left: files whose tier rows or full shards are not written yet, in file order."""
    out = []
    for fp in plans:
        t = not tier_done(fp.file)
        rest = [s for _, s, _ in fp.groups if s in fp.full and not shard_done(s)]
        if t or rest:
            out.append(Todo(fp, t, rest))
    return out


def order(items: list[Todo], first: set[int], seed: int = 0) -> list[Todo]:
    """The files to read, those in `first` (the ones the exams need) before the rest, each group in a seeded random
    order (D43): a pass stopped by its deadline then holds every exam file and an even share of the others."""
    import random

    head = [t for t in items if t.file.file in first]
    tail = [t for t in items if t.file.file not in first]
    random.Random(seed).shuffle(head)
    random.Random(seed + 1).shuffle(tail)
    return head + tail

class TierFiles:
    """The tier's rows per file, complete when every row group of the file has come back."""

    def __init__(self):
        self.expected: dict[int, int] = {}
        self.parts: dict[int, dict[int, object]] = {}

    def open(self, fp: FilePlan, expected: int | None = None) -> None:
        """A file whose tier rows come back as `expected` row groups (all of its row groups unless said, D56)."""
        self.expected[fp.file] = len(fp.groups) if expected is None else expected
        self.parts[fp.file] = {}

    def add(self, file: int, row_group: int, part) -> list | None:
        """One row group's rows; returns the file's parts in row-group order when this one completes it."""
        parts = self.parts[file]
        if row_group in parts:
            raise ValueError(f"file {file} row group {row_group} came back twice")
        parts[row_group] = part
        if len(parts) < self.expected[file]:
            return None
        done = [parts[g] for g in sorted(parts)]
        del self.parts[file], self.expected[file]
        return done

    def open_files(self) -> int:
        return len(self.parts)


class HardQueue:
    """Hard documents for the text reader, best gain per cost first, above a fixed cut, within a budget."""

    def __init__(self, cut: float, budget: float):
        self.cut, self.budget, self.spent = cut, budget, 0.0
        self.heap: list[tuple[float, str, float]] = []
        self.pushed = self.skipped = 0

    def push(self, key: str, gain: float, cost: float) -> bool:
        ratio = gain / cost if cost > 0 else 0.0
        if ratio < self.cut or gain <= 0:
            self.skipped += 1
            return False
        heapq.heappush(self.heap, (-ratio, key, cost))
        self.pushed += 1
        return True

    def take(self) -> tuple[str, float] | None:
        """The best waiting document while the budget lasts; its cost is spent when it is taken."""
        if not self.heap or self.spent >= self.budget:
            return None
        _, key, cost = heapq.heappop(self.heap)
        self.spent += cost
        return key, cost

    def __len__(self) -> int:
        return len(self.heap)


def cut_for(ratios_costs: list[tuple[float, float]], budget: float, scale: float) -> float:
    """The gain-per-cost cut for the pass: walking the trial's hard documents from the best ratio down, the cut is
    the ratio at which their costs, times `scale` (the pass's documents over the trial's), reach the budget. When the
    budget covers them all, every document with a gain is worth reading (cut 0)."""
    used = 0.0
    for ratio, cost in sorted(ratios_costs, key=lambda x: -x[0]):
        used += cost * scale
        if used >= budget:
            return ratio
    return 0.0
