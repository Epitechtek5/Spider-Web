"""Tests de MinesweeperAgent (mock Playwright), pipeline E2E, dHash anti-fuite et explicabilité."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from demineur.agent import MinesweeperAgent
from demineur.eval.e2e_metrics import benchmark_api_latency, evaluate_e2e_pipeline
from demineur.eval.golden_set import (
    GoldenManifest,
    GoldenSample,
    add_sample_to_manifest,
    compute_dhash,
    hamming_distance,
    save_manifest,
    sha256_bytes,
    verify_golden_set,
)
from demineur.eval.reporting import render_failure_cases_markdown, write_report_bundle
from demineur.eval.synthetic import SyntheticReferenceVision, render_board_image
from demineur.eval.tracking import flatten_e2e_metrics
from demineur.eval.vision_metrics import evaluate_vision
from demineur.schema import BoardState, Geometry, Move
from demineur.vision.mock import MockVision

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_MANIFEST = ROOT / "data" / "golden" / "manifest.json"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from annotate_golden import parse_annotation_text  # noqa: E402
from explain_failures import explain_model_failures  # noqa: E402
from test_api_integration import _ApiAdapter, _make_reference_wsgi_app  # noqa: E402
from test_solver_and_fusion import ReferenceLogicalSolver  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers mock Playwright pour MinesweeperAgent
# ---------------------------------------------------------------------------
def _solid_png(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), rgb).save(buf, format="PNG")
    return buf.getvalue()


class _FakeMouse:
    def __init__(self) -> None:
        self.clicks: list[tuple[float, float, str]] = []

    def click(self, x: float, y: float, button: str = "left") -> None:
        self.clicks.append((x, y, button))


class _FakePage:
    def __init__(self, frames: list[bytes] | None = None) -> None:
        self.mouse = _FakeMouse()
        self._frames = frames or [_solid_png((100, 150, 200))]
        self._idx = 0

    def screenshot(self) -> bytes:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame


def _make_mocked_agent(vision, decision, *, max_steps=10, log_dir=None, frames=None):
    agent = MinesweeperAgent(
        vision,
        decision,
        max_steps=max_steps,
        log_dir=log_dir,
        click_delay=0.0,
    )
    fake_page = _FakePage(frames=frames)
    agent.start = lambda url="": setattr(agent, "page", fake_page)  # type: ignore[method-assign]
    agent.close = lambda: None  # type: ignore[method-assign]
    agent.wait_stable = lambda timeout=0.1, interval=0.0: None  # type: ignore[method-assign]
    return agent, fake_page


# ---------------------------------------------------------------------------
# 1. Tests unitaires MinesweeperAgent
# ---------------------------------------------------------------------------
def test_agent_apply_clicks_right_coordinates_and_buttons():
    state = BoardState(
        rows=2, cols=2, grid=["??", "??"], geometry=Geometry(x0=100, y0=200, cell=40)
    )
    agent, page = _make_mocked_agent(MockVision([state]), ReferenceLogicalSolver())
    agent.page = page

    agent.apply(Move(action="reveal", r=0, c=1), state)
    agent.apply(Move(action="flag", r=1, c=0), state)

    assert page.mouse.clicks == [
        (160.0, 220.0, "left"),
        (120.0, 260.0, "right"),
    ]

    state_no_geom = BoardState(rows=1, cols=1, grid=["?"])
    with pytest.raises(ValueError, match="geometry"):
        agent.apply(Move(action="reveal", r=0, c=0), state_no_geom)


def test_agent_wait_stable_exits_on_identical_frames():
    f1 = _solid_png((10, 10, 10))
    f2 = _solid_png((20, 20, 20))
    agent = MinesweeperAgent(MockVision([]), ReferenceLogicalSolver(), log_dir=None)
    agent.page = _FakePage(frames=[f1, f2, f2])
    agent.wait_stable(timeout=1.0, interval=0.0)
    assert agent.page._idx == 3


def test_agent_run_won_and_logs_artifacts(tmp_path: Path):
    s1 = BoardState(
        status="playing",
        rows=2,
        cols=2,
        grid=["?1", "11"],
        geometry=Geometry(x0=0, y0=0, cell=30),
    )
    s2 = BoardState(
        status="won",
        rows=2,
        cols=2,
        grid=["F1", "11"],
        geometry=Geometry(x0=0, y0=0, cell=30),
    )
    agent, page = _make_mocked_agent(
        MockVision([s1, s2]),
        ReferenceLogicalSolver(),
        log_dir=tmp_path,
    )
    assert agent.run() == "won"
    assert len(page.mouse.clicks) == 1
    assert agent.log_dir is not None
    assert (agent.log_dir / "0000.png").is_file()
    payload = json.loads((agent.log_dir / "0000.json").read_text(encoding="utf-8"))
    assert payload["state"]["status"] == "playing"
    assert len(payload["moves"]["moves"]) == 1


def test_agent_run_stuck_on_repeated_unchanged_grid():
    stuck_state = BoardState(
        status="playing",
        rows=2,
        cols=2,
        grid=["??", "??"],
        geometry=Geometry(x0=0, y0=0, cell=30),
    )
    agent, _ = _make_mocked_agent(
        MockVision([stuck_state]),
        ReferenceLogicalSolver(),
        max_steps=20,
    )
    assert agent.run() == "stuck"


# ---------------------------------------------------------------------------
# 2. Tests pipeline bout en bout Vision -> Décision -> Simulateur
# ---------------------------------------------------------------------------
def test_e2e_pipeline_separates_captures_and_photos():
    rep = evaluate_e2e_pipeline(
        SyntheticReferenceVision(),
        ReferenceLogicalSolver,
        vision_name="SyntheticRef",
        decision_name="LogicalSolver",
        difficulty="easy",
        games_per_source=3,
        seed=10,
        max_steps=60,
    )
    assert set(rep.by_source.keys()) == {"capture", "photo", "all"}
    assert rep.by_source["capture"].games == 3
    assert rep.by_source["photo"].games == 3
    assert rep.by_source["all"].games == 6
    assert rep.by_source["capture"].exact_board_read_rate == pytest.approx(1.0)
    assert rep.by_source["capture"].total_invalid_moves == 0
    if rep.by_source["capture"].safe_move_precision is not None:
        assert rep.by_source["capture"].safe_move_precision == pytest.approx(1.0)

    flat = flatten_e2e_metrics(rep)
    assert "e2e.capture.exact_board_read_rate" in flat
    assert "e2e.photo.win_rate" in flat


# ---------------------------------------------------------------------------
# 3. Tests benchmark latence API & reporting enrichi (SVG + failure_cases.md)
# ---------------------------------------------------------------------------
def test_api_latency_benchmark_and_enriched_report_bundle(tmp_path: Path):
    adapter = _ApiAdapter(wsgi_app=_make_reference_wsgi_app())

    def requester(method: str, path: str, body: bytes, ctype: str):
        if method == "GET":
            return adapter.get(path)
        return adapter.post(path, data=body, content_type=ctype)

    gt = BoardState(
        rows=4,
        cols=5,
        grid=["123??", "F832?", "...1?", "....?"],
        geometry=Geometry(x0=30, y0=30, cell=34),
    )
    png, _ = render_board_image(gt, canvas_size=(300, 240), source="capture")
    api_rep = benchmark_api_latency(
        requester, sample_png=png, sample_state=gt, iterations=5, target="wsgi-ref"
    )
    assert len(api_rep.endpoints) == 4
    assert all(ep.errors == 0 for ep in api_rep.endpoints)

    manifest = GOLDEN_MANIFEST
    from demineur.eval.golden_set import load_manifest

    v_rep = evaluate_vision(SyntheticReferenceVision(), load_manifest(manifest), manifest)
    paths = write_report_bundle(tmp_path / "bundle", [v_rep], api_reports=[api_rep])
    assert paths["failures_markdown"].is_file()
    html_text = paths["html"].read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "Latence de l'API HTTP" in html_text
    assert "Documentation des cas d'échec" in render_failure_cases_markdown([v_rep])


# ---------------------------------------------------------------------------
# 4. Tests dHash anti-fuite (JPEG recompressé) & annotation golden set
# ---------------------------------------------------------------------------
def test_dhash_catches_recompressed_jpeg_leak_in_train(tmp_path: Path):
    state = BoardState(
        rows=3, cols=4, grid=["123?", "F832", "...1"], geometry=Geometry(x0=20, y0=20, cell=34)
    )
    png, corners = render_board_image(state, canvas_size=(220, 180), source="capture")

    # Vérifie que le dHash est quasi-identique après recompression JPEG
    buf = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(buf, format="JPEG", quality=85)
    jpg = buf.getvalue()
    assert sha256_bytes(png) != sha256_bytes(jpg)
    assert hamming_distance(compute_dhash(png), compute_dhash(jpg)) <= 4

    gdir = tmp_path / "golden"
    (gdir / "captures").mkdir(parents=True)
    (gdir / "captures" / "g0.png").write_bytes(png)
    mpath = gdir / "manifest.json"
    save_manifest(
        GoldenManifest(
            samples=[
                GoldenSample(
                    id="g0",
                    image_path="captures/g0.png",
                    source="capture",
                    ground_truth=state,
                    corners=corners,
                    sha256=sha256_bytes(png),
                )
            ]
        ),
        mpath,
    )

    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "recompressed.jpg").write_bytes(jpg)

    rep = verify_golden_set(mpath, train_dirs=[train_dir])
    assert not rep.ok
    assert len(rep.near_duplicates_in_train) == 1


def test_parse_annotation_text_and_add_sample_with_leak_rollback(tmp_path: Path):
    txt = """
    # Annotation réelle
    status=playing
    difficulty=easy
    mines_left=3
    geometry=20,20,34
    tags=real,contains_3_and_8
    ---
    123?
    F832
    ...1
    """
    parsed = parse_annotation_text(txt)
    assert parsed["ground_truth"].rows == 3
    assert parsed["ground_truth"].cols == 4
    assert parsed["ground_truth"].mines_left == 3
    assert len(parsed["corners"]) == 4
    assert "contains_3_and_8" in parsed["tags"]

    png, _ = render_board_image(
        parsed["ground_truth"], canvas_size=(220, 180), source="photo", seed=1
    )
    raw_img = tmp_path / "incoming.png"
    raw_img.write_bytes(png)
    mpath = tmp_path / "golden" / "manifest.json"
    train_dir = tmp_path / "train"
    train_dir.mkdir()

    # Ajout OK sans fuite
    sample = add_sample_to_manifest(
        mpath,
        raw_img,
        sample_id="photo_real_01",
        source="photo",
        ground_truth=parsed["ground_truth"],
        corners=parsed["corners"],
        tags=parsed["tags"],
        train_dirs=[train_dir],
    )
    assert sample.id == "photo_real_01"

    # Si une seconde image est présente dans train_dir, l'ajout doit échouer avec rollback
    (train_dir / "leaked.png").write_bytes(png)
    with pytest.raises(ValueError, match="Fuite détectée"):
        add_sample_to_manifest(
            mpath,
            raw_img,
            sample_id="photo_real_02",
            source="photo",
            ground_truth=parsed["ground_truth"],
            train_dirs=[train_dir],
        )


# ---------------------------------------------------------------------------
# 5. Test script d'explicabilité des cas d'échec
# ---------------------------------------------------------------------------
def test_explain_model_failures_generates_panels_and_markdown(tmp_path: Path):
    md_path = explain_model_failures(
        SyntheticReferenceVision(),
        GOLDEN_MANIFEST,
        tmp_path / "exp",
        model_name="SyntheticReferenceVision",
        max_cases=3,
    )
    assert md_path.is_file()
    md = md_path.read_text(encoding="utf-8")
    assert "Explicabilité des cas d'échec" in md
    panels = list((tmp_path / "exp").glob("panel_*.png"))
    assert len(panels) >= 1
