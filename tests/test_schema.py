import pytest
from pydantic import ValidationError

from demineur.schema import BoardState, Geometry, Move, Moves


def test_valid_board():
    s = BoardState(rows=2, cols=3, grid=["?1.", "F2?"])
    assert s.cell(0, 1) == "1" and s.status == "playing"


def test_wrong_row_count():
    with pytest.raises(ValidationError):
        BoardState(rows=3, cols=2, grid=["??", "??"])


def test_wrong_col_count():
    with pytest.raises(ValidationError):
        BoardState(rows=1, cols=3, grid=["??"])


def test_invalid_char():
    with pytest.raises(ValidationError):
        BoardState(rows=1, cols=2, grid=["?9"])


def test_geometry_center():
    g = Geometry(x0=100, y0=200, cell=30)
    assert g.center(0, 0) == (115, 215)
    assert g.center(2, 1) == (145, 275)


def test_moves_roundtrip():
    m = Moves(moves=[Move(action="reveal", r=1, c=2)])
    assert Moves.model_validate_json(m.model_dump_json()) == m
