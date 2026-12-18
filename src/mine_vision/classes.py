"""Cell classes shared by the dataset, the models and the pipeline output."""

from __future__ import annotations

# Order matters: the index is the label id used by every model.
CLASSES: list[str] = [
    "closed",  # unrevealed cell
    "0",  # revealed, no adjacent mine (empty)
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "flag",
    "mine",  # revealed mine (end of game), exploded or not
]
NUM_CLASSES = len(CLASSES)
CLASS_TO_ID: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

# Classes we know are rare on real boards: used for over-sampling and reporting.
RARE_CLASSES = ("6", "7", "8")


def class_id(name: str | int) -> int:
    """Accept a class name ("3", "flag") or an int (3 → "3") and return its id."""
    if isinstance(name, int):
        if not 0 <= name <= 8:
            raise ValueError(f"numeric cell value must be in 0..8, got {name}")
        return CLASS_TO_ID[str(name)]
    if name not in CLASS_TO_ID:
        raise KeyError(f"unknown cell class {name!r}; expected one of {CLASSES}")
    return CLASS_TO_ID[name]
