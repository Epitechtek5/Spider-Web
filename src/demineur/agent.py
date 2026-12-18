"""Agent : pilote Chromium, capture l'écran, appelle vision puis décision, clique.

Contrainte du projet : l'état du jeu est lu UNIQUEMENT sur les pixels (captures).
Playwright ne sert qu'à lancer le navigateur, capturer et envoyer des clics aux coordonnées.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

from .decision.base import DecisionModel
from .schema import BoardState, Move, Moves
from .vision.base import VisionModel

URL = "https://www.google.com/search?q=minesweeper"


class MinesweeperAgent:
    def __init__(self, vision: VisionModel, decision: DecisionModel, *, max_steps: int = 500,
                 log_dir: str | Path | None = "runs", click_delay: float = 0.05,
                 viewport: tuple[int, int] = (1280, 900)):
        self.vision, self.decision = vision, decision
        self.max_steps, self.click_delay, self.viewport = max_steps, click_delay, viewport
        self.log_dir = Path(log_dir) / time.strftime("%Y%m%d-%H%M%S") if log_dir else None
        self.pw = self.browser = self.page = None

    # -------------------------------------------------- navigateur
    def start(self, url: str = URL) -> None:
        from playwright.sync_api import sync_playwright  # import tardif : tests sans playwright

        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(headless=False)
        self.page = self.browser.new_page(viewport={"width": self.viewport[0],
                                                    "height": self.viewport[1]})
        self.page.goto(url)

    def close(self) -> None:
        if self.browser:
            self.browser.close()
        if self.pw:
            self.pw.stop()

    # -------------------------------------------------- perception
    def screenshot(self) -> bytes:
        return self.page.screenshot()

    def wait_stable(self, timeout: float = 3.0, interval: float = 0.15) -> None:
        """Attend que deux captures successives soient identiques (fin des animations)."""
        from PIL import Image, ImageChops

        prev = Image.open(io.BytesIO(self.screenshot()))
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(interval)
            cur = Image.open(io.BytesIO(self.screenshot()))
            if ImageChops.difference(prev, cur).getbbox() is None:
                return
            prev = cur

    # -------------------------------------------------- action
    def apply(self, move: Move, state: BoardState) -> None:
        if state.geometry is None:
            raise ValueError("BoardState.geometry est requis pour cliquer sur la vraie page")
        x, y = state.geometry.center(move.r, move.c)
        self.page.mouse.click(x, y, button="left" if move.action == "reveal" else "right")
        time.sleep(self.click_delay)

    # -------------------------------------------------- journal
    def _log(self, step: int, png: bytes, state: BoardState, moves) -> None:
        if not self.log_dir:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / f"{step:04d}.png").write_bytes(png)
        payload = {"state": state.model_dump(), "moves": moves.model_dump()}
        (self.log_dir / f"{step:04d}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1))

    # -------------------------------------------------- boucle
    def run(self) -> str:
        """Retourne 'won', 'lost', 'stuck' ou 'max_steps'."""
        self.start()
        try:
            self.wait_stable()
            unchanged = 0
            prev_grid = None
            for step in range(self.max_steps):
                png = self.screenshot()
                state = self.vision.analyze(png)
                if state.status in ("won", "lost"):
                    self._log(step, png, state, Moves())
                    return state.status
                moves = self.decision.decide(state)
                self._log(step, png, state, moves)
                if not moves.moves:
                    return "stuck"
                for m in moves.moves:
                    self.apply(m, state)
                self.wait_stable()
                # garde-fou : les clics n'ont rien changé (mauvaise géométrie, page bloquée...)
                unchanged = unchanged + 1 if state.grid == prev_grid else 0
                prev_grid = state.grid
                if unchanged >= 3:
                    return "stuck"
            return "max_steps"
        finally:
            self.close()
