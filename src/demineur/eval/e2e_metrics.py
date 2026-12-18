"""Métriques bout en bout (Vision -> Décision -> Simulateur) et benchmark de latence API.

Contrairement à `evaluate_decision` (qui donne le BoardState parfait du simulateur au solveur),
`evaluate_e2e_pipeline` rend chaque état en image PNG (`capture` ou `photo`), le fait lire par
le modèle de vision, puis passe l'état prédit au modèle de décision. On mesure ainsi :
- % de plateaux lus entièrement correctement en cours de partie,
- % de coups « sûrs » réellement sûrs malgré d'éventuelles erreurs de vision,
- taux de victoire bout en bout et latence complète (vision + décision),
le tout séparé entre `capture` et `photo`.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

from ..decision.base import DecisionModel
from ..schema import BoardState, Geometry
from ..sim.minesweeper import MinesweeperSim
from ..vision.base import VisionModel
from .golden_set import SourceType
from .synthetic import render_board_image
from .vision_metrics import LatencyMetrics, compute_latency_metrics


@dataclass
class E2ESubsetMetrics:
    source: str
    games: int
    win_rate: float
    loss_rate: float
    stuck_rate: float
    total_steps: int
    exact_board_reads: int
    exact_board_read_rate: float
    vision_crashes: int
    certain_moves_total: int
    certain_moves_truly_safe: int
    safe_move_precision: float | None
    total_invalid_moves: int
    vision_latency: LatencyMetrics
    decision_latency: LatencyMetrics
    e2e_latency: LatencyMetrics


@dataclass
class E2EEvaluationReport:
    vision_name: str
    decision_name: str
    difficulty: str
    by_source: dict[str, E2ESubsetMetrics]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _play_one_e2e_game(
    vision: VisionModel,
    decision: DecisionModel,
    *,
    difficulty: str,
    source: SourceType,
    seed: int,
    max_steps: int,
    cell_size: int = 34,
) -> dict[str, Any]:
    sim = MinesweeperSim.from_preset(difficulty, seed=seed)
    canvas_w = sim.C * cell_size + 100
    canvas_h = sim.R * cell_size + 100

    vision_lats: list[float] = []
    decision_lats: list[float] = []
    e2e_lats: list[float] = []

    steps = exact_reads = vision_crashes = invalid = 0
    certain_total = certain_safe = 0
    result = "max_steps"
    unchanged = 0
    prev_gt_grid: list[str] | None = None

    for step_idx in range(1, max_steps + 1):
        gt_raw = sim.state()
        gt = BoardState(
            status=gt_raw.status,
            rows=gt_raw.rows,
            cols=gt_raw.cols,
            grid=gt_raw.grid,
            mines_left=gt_raw.mines_left,
            geometry=Geometry(x0=40.0, y0=40.0, cell=float(cell_size)),
        )
        png, _ = render_board_image(
            gt,
            canvas_size=(canvas_w, canvas_h),
            source=source,
            seed=seed * 1000 + step_idx,
        )

        steps += 1
        t_start = time.perf_counter()
        try:
            pred = vision.analyze(png)
        except Exception:  # noqa: BLE001
            vision_crashes += 1
            result = "stuck"
            break
        t_vis = time.perf_counter()
        vision_lats.append((t_vis - t_start) * 1000.0)

        if pred.rows == gt.rows and pred.cols == gt.cols and pred.grid == gt.grid:
            exact_reads += 1

        moves = decision.decide(pred)
        t_dec = time.perf_counter()
        decision_lats.append((t_dec - t_vis) * 1000.0)
        e2e_lats.append((t_dec - t_start) * 1000.0)

        if not moves.moves:
            result = "stuck"
            break

        revealed_at_start = set(sim.revealed)
        for m in moves.moves:
            in_bounds = 0 <= m.r < sim.R and 0 <= m.c < sim.C
            cell = (m.r, m.c)
            if m.confidence == "certain":
                certain_total += 1
                if m.action == "reveal":
                    if in_bounds and (sim.mines is None or cell not in sim.mines):
                        certain_safe += 1
                elif in_bounds and sim.mines is not None and cell in sim.mines:
                    certain_safe += 1

            ok = sim.reveal(m.r, m.c) if m.action == "reveal" else sim.toggle_flag(m.r, m.c)
            if not ok and not (cell in sim.revealed and cell not in revealed_at_start):
                invalid += 1
            if sim.status != "playing":
                break

        if sim.status != "playing":
            result = sim.status
            break

        # Garde-fou anti-boucle infinie si la vision se trompe toujours sur la même case
        cur_grid = sim.state().grid
        unchanged = unchanged + 1 if cur_grid == prev_gt_grid else 0
        prev_gt_grid = cur_grid
        if unchanged >= 3:
            result = "stuck"
            break

    return {
        "result": result,
        "steps": steps,
        "exact_reads": exact_reads,
        "vision_crashes": vision_crashes,
        "certain_total": certain_total,
        "certain_safe": certain_safe,
        "invalid": invalid,
        "vision_lats": vision_lats,
        "decision_lats": decision_lats,
        "e2e_lats": e2e_lats,
    }


def _aggregate_e2e(source: str, games_data: list[dict[str, Any]]) -> E2ESubsetMetrics:
    n = len(games_data)
    wins = sum(g["result"] == "won" for g in games_data)
    losses = sum(g["result"] == "lost" for g in games_data)
    stuck = sum(g["result"] in ("stuck", "max_steps") for g in games_data)
    total_steps = sum(g["steps"] for g in games_data)
    exact_reads = sum(g["exact_reads"] for g in games_data)
    crashes = sum(g["vision_crashes"] for g in games_data)
    c_tot = sum(g["certain_total"] for g in games_data)
    c_safe = sum(g["certain_safe"] for g in games_data)
    invalid = sum(g["invalid"] for g in games_data)

    v_lats = [x for g in games_data for x in g["vision_lats"]]
    d_lats = [x for g in games_data for x in g["decision_lats"]]
    e_lats = [x for g in games_data for x in g["e2e_lats"]]

    return E2ESubsetMetrics(
        source=source,
        games=n,
        win_rate=(wins / n) if n else 0.0,
        loss_rate=(losses / n) if n else 0.0,
        stuck_rate=(stuck / n) if n else 0.0,
        total_steps=total_steps,
        exact_board_reads=exact_reads,
        exact_board_read_rate=(exact_reads / total_steps) if total_steps else 0.0,
        vision_crashes=crashes,
        certain_moves_total=c_tot,
        certain_moves_truly_safe=c_safe,
        safe_move_precision=(c_safe / c_tot) if c_tot > 0 else None,
        total_invalid_moves=invalid,
        vision_latency=compute_latency_metrics(v_lats),
        decision_latency=compute_latency_metrics(d_lats),
        e2e_latency=compute_latency_metrics(e_lats),
    )


def evaluate_e2e_pipeline(
    vision: VisionModel,
    decision_factory: Callable[[], DecisionModel],
    *,
    vision_name: str | None = None,
    decision_name: str | None = None,
    difficulty: str = "easy",
    games_per_source: int = 5,
    sources: Sequence[SourceType] = ("capture", "photo"),
    seed: int = 0,
    max_steps: int = 120,
) -> E2EEvaluationReport:
    """Évalue la chaîne complète Vision -> Décision -> Simulateur séparée par source."""
    v_name = vision_name or type(vision).__name__
    d_name = decision_name or type(decision_factory()).__name__

    raw_by_source: dict[str, list[dict[str, Any]]] = {"capture": [], "photo": [], "all": []}
    for src in sources:
        for i in range(games_per_source):
            g = _play_one_e2e_game(
                vision,
                decision_factory(),
                difficulty=difficulty,
                source=src,
                seed=seed + i,
                max_steps=max_steps,
            )
            raw_by_source[src].append(g)
            raw_by_source["all"].append(g)

    by_source = {src: _aggregate_e2e(src, items) for src, items in raw_by_source.items()}
    return E2EEvaluationReport(
        vision_name=v_name,
        decision_name=d_name,
        difficulty=difficulty,
        by_source=by_source,
    )


@dataclass
class EndpointLatencyReport:
    endpoint: str
    requests: int
    errors: int
    error_rate: float
    latency: LatencyMetrics


@dataclass
class ApiLatencyReport:
    target: str
    endpoints: list[EndpointLatencyReport]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark_api_latency(
    requester: Callable[[str, str, bytes, str], tuple[int, Any]],
    *,
    sample_png: bytes,
    sample_state: BoardState,
    iterations: int = 10,
    target: str = "api",
) -> ApiLatencyReport:
    """Mesure la latence de l'API sur `/health`, `/analyze`, `/decide` et `/solve`.

    `requester(method, path, body, content_type) -> (status_code, body)` permet de brancher
    indifféremment un `TestClient` FastAPI, un adaptateur WSGI ou un client HTTP distant.
    """
    state_bytes = sample_state.model_dump_json().encode("utf-8")
    specs: list[tuple[str, str, bytes, str]] = [
        ("GET", "/health", b"", ""),
        ("POST", "/analyze", sample_png, "image/png"),
        ("POST", "/decide", state_bytes, "application/json"),
        ("POST", "/solve", sample_png, "image/png"),
    ]
    reports: list[EndpointLatencyReport] = []
    for method, path, body, ctype in specs:
        lats: list[float] = []
        errors = 0
        for _ in range(iterations):
            t0 = time.perf_counter()
            code, _ = requester(method, path, body, ctype)
            lats.append((time.perf_counter() - t0) * 1000.0)
            if code >= 400:
                errors += 1
        reports.append(
            EndpointLatencyReport(
                endpoint=f"{method} {path}",
                requests=iterations,
                errors=errors,
                error_rate=(errors / iterations) if iterations else 0.0,
                latency=compute_latency_metrics(lats),
            )
        )
    return ApiLatencyReport(target=target, endpoints=reports)


def make_http_requester(base_url: str, timeout: float = 10.0):
    """Crée un `requester` HTTP standard pour benchmarker une API distante (`http://...`)."""
    base = base_url.rstrip("/")

    def _request(method: str, path: str, body: bytes, content_type: str) -> tuple[int, Any]:
        headers = {"Content-Type": content_type} if content_type else {}
        req = urllib.request.Request(
            f"{base}{path}",
            data=body if method != "GET" else None,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8", errors="replace")

    return _request
