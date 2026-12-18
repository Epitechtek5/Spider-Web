"""Collecte de captures pour construire le jeu de données de la vision.

Ouvre Chromium sur le démineur de Google. Joue à la main ; à chaque appui sur Entrée dans
le terminal, une capture est enregistrée dans data/captures/. Ctrl+C pour quitter.
Viewport fixe : gardez la même taille et le même zoom que pour l'agent.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from playwright.sync_api import sync_playwright  # noqa: E402

from demineur.agent import URL  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "captures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        page = pw.chromium.launch(headless=False).new_page(viewport={"width": 1280, "height": 900})
        page.goto(URL)
        n = 0
        try:
            while True:
                input("Entrée = capturer (Ctrl+C = quitter) ")
                path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-{n:03d}.png"
                page.screenshot(path=str(path))
                print("->", path)
                n += 1
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
