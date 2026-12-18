"""Tests d'intégration de l'API HTTP (FastAPI `TestClient` ou WSGI in-process).

Contrat testé :
- `GET  /health`  -> 200 `{"status": "ok"}`
- `POST /analyze` -> image PNG en corps -> 200 `BoardState` (400/422 si image invalide)
- `POST /decide`  -> `BoardState` JSON -> 200 `Moves` (422 si schéma invalide)
- `POST /solve`   -> image PNG -> 200 `{"state": BoardState, "moves": Moves}` + SLA latence

Dès qu'un module `demineur.api` exposant `app` (FastAPI) est ajouté au dépôt, les tests le
ciblent automatiquement via `TestClient`. En attendant, ils tournent sur une application WSGI
in-process conforme au contrat (aucun port réseau requis en CI).
"""
from __future__ import annotations

import importlib
import io
import json
import time
from typing import Any

import pytest
from pydantic import ValidationError

from demineur.decision.mock import RandomDecision
from demineur.eval.synthetic import SyntheticReferenceVision, render_board_image
from demineur.eval.vision_metrics import compute_latency_metrics
from demineur.schema import BoardState, Geometry, Moves


def _make_reference_wsgi_app():
    vision = SyntheticReferenceVision()
    decision = RandomDecision(seed=0)

    def _json_response(start_response, status: str, payload: dict[str, Any]) -> list[bytes]:
        body = json.dumps(payload).encode("utf-8")
        start_response(
            status,
            [("Content-Type", "application/json"), ("Content-Length", str(len(body)))],
        )
        return [body]

    def app(environ: dict[str, Any], start_response) -> list[bytes]:
        method = environ["REQUEST_METHOD"]
        path = environ["PATH_INFO"]
        length = int(environ.get("CONTENT_LENGTH") or 0)
        raw = environ["wsgi.input"].read(length) if length > 0 else b""

        if method == "GET" and path == "/health":
            return _json_response(start_response, "200 OK", {"status": "ok"})

        if method == "POST" and path == "/analyze":
            try:
                state = vision.analyze(raw)
            except Exception as exc:  # noqa: BLE001
                return _json_response(start_response, "400 Bad Request", {"detail": str(exc)})
            return _json_response(start_response, "200 OK", state.model_dump())

        if method == "POST" and path == "/decide":
            try:
                state = BoardState.model_validate_json(raw)
            except ValidationError as exc:
                return _json_response(
                    start_response,
                    "422 Unprocessable Entity",
                    {"detail": json.loads(exc.json())},
                )
            moves = decision.decide(state)
            return _json_response(start_response, "200 OK", moves.model_dump())

        if method == "POST" and path == "/solve":
            try:
                state = vision.analyze(raw)
            except Exception as exc:  # noqa: BLE001
                return _json_response(start_response, "400 Bad Request", {"detail": str(exc)})
            moves = decision.decide(state)
            return _json_response(
                start_response,
                "200 OK",
                {"state": state.model_dump(), "moves": moves.model_dump()},
            )

        return _json_response(start_response, "404 Not Found", {"detail": "not found"})

    return app


class _ApiAdapter:
    """Adaptateur uniforme entre FastAPI `TestClient` et WSGI in-process."""

    def __init__(self, *, wsgi_app: Any = None, test_client: Any = None):
        self.wsgi_app = wsgi_app
        self.test_client = test_client

    def _call_wsgi(
        self, method: str, path: str, data: bytes = b"", content_type: str = ""
    ) -> tuple[int, dict[str, Any]]:
        status_holder: list[int] = []

        def start_response(status: str, _headers: list[tuple[str, str]]) -> None:
            status_holder.append(int(status.split(" ", 1)[0]))

        environ = {
            "REQUEST_METHOD": method,
            "PATH_INFO": path,
            "CONTENT_LENGTH": str(len(data)),
            "CONTENT_TYPE": content_type,
            "wsgi.input": io.BytesIO(data),
        }
        chunks = b"".join(self.wsgi_app(environ, start_response))
        return status_holder[0], json.loads(chunks.decode("utf-8"))

    def get(self, path: str) -> tuple[int, dict[str, Any]]:
        if self.test_client is not None:
            resp = self.test_client.get(path)
            return resp.status_code, resp.json()
        return self._call_wsgi("GET", path)

    def post(
        self,
        path: str,
        *,
        data: bytes,
        content_type: str,
    ) -> tuple[int, dict[str, Any]]:
        if self.test_client is not None:
            resp = self.test_client.post(
                path, content=data, headers={"Content-Type": content_type}
            )
            return resp.status_code, resp.json()
        return self._call_wsgi("POST", path, data=data, content_type=content_type)


@pytest.fixture(scope="module")
def api_client():
    # Si `demineur.api:app` (FastAPI) existe et `fastapi` est installé, on le cible directement
    try:
        api_mod = importlib.import_module("demineur.api")
        from fastapi.testclient import TestClient

        if hasattr(api_mod, "app"):
            with TestClient(api_mod.app) as client:
                yield _ApiAdapter(test_client=client)
            return
    except ImportError:
        pass

    yield _ApiAdapter(wsgi_app=_make_reference_wsgi_app())


def _sample_board_png() -> tuple[BoardState, bytes]:
    gt = BoardState(
        rows=4,
        cols=5,
        grid=["123??", "F832?", "...1?", "....?"],
        geometry=Geometry(x0=30, y0=30, cell=34),
    )
    png, _ = render_board_image(gt, canvas_size=(300, 240), source="capture")
    return gt, png


def test_api_health(api_client: _ApiAdapter):
    code, body = api_client.get("/health")
    assert code == 200
    assert body.get("status") == "ok"


def test_api_analyze_valid_and_corrupted_png(api_client: _ApiAdapter):
    gt, png = _sample_board_png()
    code, body = api_client.post("/analyze", data=png, content_type="image/png")
    assert code == 200
    parsed = BoardState.model_validate(body)
    assert parsed.grid == gt.grid
    assert parsed.geometry is not None

    bad_code, _ = api_client.post("/analyze", data=b"not-a-png", content_type="image/png")
    assert bad_code in (400, 422)


def test_api_decide_valid_and_invalid_schema(api_client: _ApiAdapter):
    gt, _ = _sample_board_png()
    code, body = api_client.post(
        "/decide",
        data=gt.model_dump_json().encode("utf-8"),
        content_type="application/json",
    )
    assert code == 200
    moves = Moves.model_validate(body)
    assert len(moves.moves) >= 1

    bad_payload = json.dumps({"rows": 2, "cols": 2, "grid": ["?9", "??"]}).encode("utf-8")
    bad_code, _ = api_client.post("/decide", data=bad_payload, content_type="application/json")
    assert bad_code == 422


def test_api_solve_end_to_end_and_latency_sla(api_client: _ApiAdapter):
    gt, png = _sample_board_png()
    latencies_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        code, body = api_client.post("/solve", data=png, content_type="image/png")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert code == 200
        state = BoardState.model_validate(body["state"])
        moves = Moves.model_validate(body["moves"])
        assert state.grid == gt.grid
        assert len(moves.moves) >= 1

    stats = compute_latency_metrics(latencies_ms)
    assert stats.p95_ms < 500.0
