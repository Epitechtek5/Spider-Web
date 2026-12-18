import json

import numpy as np
import pytest

from mine_vision.classes import CLASSES
from mine_vision.dataset.split import make_splits
from mine_vision.geometry import corner_error, extract_cells, quad_iou
from mine_vision.schema import BoardAnnotation, order_corners
from mine_vision.synth.board import flood_reveal, neighbour_counts, plant_rare_clusters, random_game_state


def test_neighbour_counts():
    mines = np.zeros((3, 3), bool)
    mines[0, 0] = mines[2, 2] = True
    c = neighbour_counts(mines)
    assert c[1, 1] == 2 and c[0, 1] == 1 and c[2, 0] == 0


def test_flood_reveal_stops_at_numbers():
    mines = np.zeros((5, 5), bool)
    mines[4, 4] = True
    counts = neighbour_counts(mines)
    rev = np.zeros_like(mines)
    flood_reveal(rev, counts, mines, 0, 0)
    assert rev.sum() == 24 and not rev[4, 4]


def test_rare_clusters_give_6_to_8():
    rng = np.random.default_rng(0)
    mines = np.zeros((10, 10), bool)
    centers = plant_rare_clusters(mines, rng, 1)
    r, c = centers[0]
    assert 6 <= neighbour_counts(mines)[r, c] <= 8 and not mines[r, c]


@pytest.mark.parametrize("seed", range(20))
def test_game_state_is_consistent(seed):
    rng = np.random.default_rng(seed)
    cells = random_game_state(9, 12, rng, rare_boost=0.5)
    assert len(cells) == 9 and all(len(r) == 12 for r in cells)
    assert {c for r in cells for c in r} <= set(CLASSES)


def test_order_corners_and_metrics():
    sq = np.array([[10, 0], [0, 0], [0, 10], [10, 10]], np.float32)
    o = order_corners(sq)
    assert o.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert quad_iou(sq, o) == pytest.approx(1.0)
    assert corner_error(sq, o) == pytest.approx(0.0)


def test_extract_cells_hits_the_right_cells():
    rows, cols, s = 3, 4, 20
    img = np.zeros((rows * s + 40, cols * s + 40, 3), np.uint8)
    colors = np.random.default_rng(0).integers(0, 255, (rows, cols, 3))
    for r in range(rows):
        for c in range(cols):
            img[20 + r * s: 20 + (r + 1) * s, 20 + c * s: 20 + (c + 1) * s] = colors[r, c]
    corners = np.array([[20, 20], [20 + cols * s, 20], [20 + cols * s, 20 + rows * s], [20, 20 + rows * s]])
    crops = extract_cells(img, corners, rows, cols, out_px=16, margin=0.0)
    centre = crops[:, :, 8, 8].astype(int)
    assert np.abs(centre - colors).max() <= 2


def _write(tmp, name, source, board, cells=True):
    ann = BoardAnnotation(image=f"{name}.png", source=source, board_id=board, kind="photo",
                          corners=[[0, 0], [10, 0], [10, 10], [0, 10]], rows=2, cols=2,
                          cells=[["closed", "1"], ["flag", "0"]] if cells else None)
    ann.save(tmp / f"{name}.json")


def test_split_groups_boards_and_holds_out_sources(tmp_path):
    for b in range(40):
        for v in range(3):  # 3 photos of each board
            _write(tmp_path, f"b{b}_v{v}", f"src{b % 4}", f"src{b % 4}/b{b}")
    s = make_splits([tmp_path], group="board", holdout_sources=("src3",))
    where = {}
    for split in ("train", "val", "test"):
        for p in s[split]:
            board = BoardAnnotation.load(p).board_id
            assert where.setdefault(board, split) == split  # no board in two splits
            if board.startswith("src3/"):
                assert split == "test"
    assert s["train"] and s["test"]


def test_split_is_stable_when_data_is_added(tmp_path):
    for b in range(30):
        _write(tmp_path, f"b{b}", "s", f"s/b{b}")
    before = make_splits([tmp_path])
    for b in range(30, 60):
        _write(tmp_path, f"b{b}", "s", f"s/b{b}")
    after = make_splits([tmp_path])
    for split in ("train", "val", "test"):
        assert set(before[split]) <= set(after[split])


def test_split_by_source(tmp_path):
    for b in range(40):
        _write(tmp_path, f"b{b}", f"src{b % 8}", f"src{b % 8}/b{b}")
    s = make_splits([tmp_path], group="source")
    for split in ("train", "val", "test"):
        srcs = {BoardAnnotation.load(p).source for p in s[split]}
        for other in ("train", "val", "test"):
            if other != split:
                assert not srcs & {BoardAnnotation.load(p).source for p in s[other]}


def test_annotation_validation(tmp_path):
    _write(tmp_path, "ok", "s", "s/ok")
    data = json.loads((tmp_path / "ok.json").read_text())
    data["cells"][0][0] = "9"
    (tmp_path / "bad.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        BoardAnnotation.load(tmp_path / "bad.json")
