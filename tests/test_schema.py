import json

import pytest
from pydantic import ValidationError

from demineur.schema import CELL_CHARS, BoardState, Geometry, Move, Moves


def test_valid_board():
    s = BoardState(rows=2, cols=3, grid=["?1.", "F2?"])
    assert s.cell(0, 1) == "1" and s.status == "playing"


def test_all_valid_cell_chars_accepted():
    chars = "".join(sorted(CELL_CHARS))
    s = BoardState(rows=1, cols=len(chars), grid=[chars])
    assert set(s.grid[0]) == CELL_CHARS


def test_wrong_row_count():
    with pytest.raises(ValidationError):
        BoardState(rows=3, cols=2, grid=["??", "??"])


def test_wrong_col_count():
    with pytest.raises(ValidationError):
        BoardState(rows=1, cols=3, grid=["??"])


def test_invalid_char():
    with pytest.raises(ValidationError):
        BoardState(rows=1, cols=2, grid=["?9"])


def test_invalid_dimensions_and_status():
    with pytest.raises(ValidationError):
        BoardState(rows=0, cols=2, grid=[])
    with pytest.raises(ValidationError):
        BoardState(rows=1, cols=0, grid=[""])
    with pytest.raises(ValidationError):
        BoardState(status="paused", rows=1, cols=1, grid=["?"])


def test_geometry_center_and_validation():
    g = Geometry(x0=100, y0=200, cell=30)
    assert g.center(0, 0) == (115, 215)
    assert g.center(2, 1) == (145, 275)
    with pytest.raises(ValidationError):
        Geometry(x0=0, y0=0, cell=0)
    with pytest.raises(ValidationError):
        Geometry(x0=0, y0=0, cell=-10)


def test_board_state_json_contract_roundtrip():
    raw = json.dumps(
        {
            "status": "playing",
            "rows": 2,
            "cols": 3,
            "grid": ["?1.", "F38"],
            "mines_left": 5,
            "geometry": {"x0": 120.5, "y0": 210.0, "cell": 34.0},
        }
    )
    state = BoardState.model_validate_json(raw)
    assert state.mines_left == 5
    assert state.geometry is not None and state.geometry.cell == 34.0
    assert BoardState.model_validate_json(state.model_dump_json()) == state


def test_board_state_invalid_json_fails():
    with pytest.raises(ValidationError):
        BoardState.model_validate_json('{"rows": 2, "cols": 2}')
    with pytest.raises(ValidationError):
        BoardState.model_validate_json("not-json")


def test_moves_roundtrip_and_validation():
    m = Moves(
        moves=[
            Move(action="reveal", r=1, c=2, confidence="certain", reason="1 satisfait"),
            Move(action="flag", r=0, c=0, confidence="guess"),
        ]
    )
    assert Moves.model_validate_json(m.model_dump_json()) == m

    with pytest.raises(ValidationError):
        Move(action="chord", r=0, c=0)
    with pytest.raises(ValidationError):
        Move(action="reveal", r=-1, c=0)
    with pytest.raises(ValidationError):
        Move(action="reveal", r=0, c=0, confidence="maybe")
