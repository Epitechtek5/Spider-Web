"""Group-aware train/val/test split (by board or by source, never by cell).

Cells of one board are strongly correlated (same theme, same photo, same
lighting), and several photos can show the same board. Splitting by cell or by
image would leak near-duplicates into the test set, so the unit is a *group*:

- ``board``: ``board_id`` (all photos/screenshots of one game state together);
- ``source``: the whole capture source (one clone, one phone, ...) - the
  strictest setting, it measures generalisation to an unseen clone.

The assignment is a stable hash of the group key: adding new data never
moves existing groups to another split, which keeps DVC versions comparable.
``holdout_sources`` forces whole sources into the test set.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..schema import iter_annotations

SPLITS = ("train", "val", "test")


def _bucket(key: str, seed: int) -> float:
    h = hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:12], 16) / 16**12


def group_key(ann, group: str) -> str:
    if group == "board":
        return ann.board_id
    if group == "source":
        return ann.source
    raise ValueError(f"group must be 'board' or 'source', got {group!r}")


def make_splits(roots: list[str | Path], group: str = "board", val: float = 0.15, test: float = 0.15,
                holdout_sources: tuple[str, ...] = (), seed: int = 0, require_cells: bool = False) -> dict:
    entries = []
    for root in roots:
        if not Path(root).exists():
            print(f"[split] skipping missing root {root}")
            continue
        for path, ann in iter_annotations(root):
            if require_cells and ann.cells is None:
                continue
            entries.append((str(path), ann))

    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    groups: dict[str, set[str]] = defaultdict(set)
    for path, ann in entries:
        key = group_key(ann, group)
        if ann.source in holdout_sources:
            split = "test"
        else:
            u = _bucket(key, seed)
            split = "test" if u < test else "val" if u < test + val else "train"
        out[split].append(path)
        groups[key].add(split)
    leaks = {k: v for k, v in groups.items() if len(v) > 1}
    if leaks:  # cannot happen with hashing, kept as a guard against future edits
        raise AssertionError(f"groups present in several splits: {list(leaks)[:5]}")
    split_of = {p: s for s in SPLITS for p in out[s]}
    check_no_board_leak({s: [a for p, a in entries if split_of[p] == s] for s in SPLITS})

    stats = {s: summarise([a for p, a in entries if split_of[p] == s]) for s in SPLITS}
    return {"group": group, "seed": seed, "val": val, "test": test,
            "holdout_sources": list(holdout_sources), "stats": stats, **out}


def check_no_board_leak(anns_by_split: dict) -> None:
    """A board_id must never appear in two splits, whatever the grouping."""
    seen: dict[str, str] = {}
    for s in SPLITS:
        for a in anns_by_split[s]:
            b = a.board_id
            if seen.setdefault(b, s) != s:
                raise AssertionError(f"board {b} is in both {seen[b]} and {s}")


def summarise(anns) -> dict:
    cls = Counter()
    for a in anns:
        if a.cells:
            cls.update(c for row in a.cells for c in row)
    return {"images": len(anns), "boards": len({a.board_id for a in anns}),
            "sources": dict(Counter(a.source for a in anns)), "kinds": dict(Counter(a.kind for a in anns)),
            "cells": dict(sorted(cls.items()))}


def save_splits(splits: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=1))


def load_splits(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
