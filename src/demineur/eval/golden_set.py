"""Jeu de test figé (« golden set ») pour l'évaluation de la vision et du bout en bout.

Le golden set est séparé par source (`capture` vs `photo`), protégé par empreinte SHA-256
pour détecter toute modification et empêcher toute fuite dans le jeu d'entraînement.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..schema import BoardState

SourceType = Literal["capture", "photo"]
Point2D = tuple[float, float]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def geometry_to_corners(state: BoardState) -> list[Point2D] | None:
    """Calcule les 4 coins (TL, TR, BR, BL) en pixels depuis `state.geometry`."""
    if state.geometry is None:
        return None
    g = state.geometry
    w = state.cols * g.cell
    h = state.rows * g.cell
    return [
        (g.x0, g.y0),
        (g.x0 + w, g.y0),
        (g.x0 + w, g.y0 + h),
        (g.x0, g.y0 + h),
    ]


class GoldenSample(BaseModel):
    """Une entrée annotée du golden set."""

    id: str = Field(min_length=1)
    image_path: str  # chemin relatif au répertoire du manifeste
    source: SourceType
    difficulty: Literal["easy", "medium", "hard", "custom"] = "easy"
    ground_truth: BoardState
    # 4 coins (TL, TR, BR, BL) explicites pour photos en perspective ; sinon déduits de geometry
    corners: list[Point2D] | None = None
    sha256: str = Field(min_length=64, max_length=64)
    split: Literal["golden"] = "golden"
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_corners(self) -> "GoldenSample":
        if self.corners is not None and len(self.corners) != 4:
            raise ValueError(
                f"corners doit contenir 4 points (TL, TR, BR, BL), reçu {len(self.corners)}"
            )
        return self

    def expected_corners(self) -> list[Point2D] | None:
        return self.corners if self.corners is not None else geometry_to_corners(self.ground_truth)


class GoldenManifest(BaseModel):
    """Manifeste complet d'un golden set figé."""

    version: str = "1.0"
    frozen: bool = True
    description: str = "Jeu de test figé (jamais utilisé pour l'entraînement)."
    samples: list[GoldenSample] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> "GoldenManifest":
        ids = [s.id for s in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("Les identifiants d'échantillons du golden set doivent être uniques")
        return self

    def by_source(self, source: SourceType) -> list[GoldenSample]:
        return [s for s in self.samples if s.source == source]


class GoldenIntegrityReport(BaseModel):
    ok: bool
    total_samples: int
    missing_files: list[str] = Field(default_factory=list)
    hash_mismatches: list[str] = Field(default_factory=list)
    leaked_in_train: list[str] = Field(default_factory=list)


def load_manifest(manifest_path: str | Path) -> GoldenManifest:
    path = Path(manifest_path)
    return GoldenManifest.model_validate_json(path.read_text(encoding="utf-8"))


def save_manifest(manifest: GoldenManifest, manifest_path: str | Path) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def resolve_sample_image(manifest_path: str | Path, sample: GoldenSample) -> Path:
    return Path(manifest_path).resolve().parent / sample.image_path


def verify_golden_set(
    manifest_path: str | Path,
    *,
    train_dirs: list[str | Path] | None = None,
) -> GoldenIntegrityReport:
    """Vérifie l'intégrité (présence + SHA-256) et l'absence de fuite dans les dossiers train."""
    mpath = Path(manifest_path).resolve()
    manifest = load_manifest(mpath)

    missing: list[str] = []
    mismatches: list[str] = []
    golden_hashes: dict[str, str] = {}

    for sample in manifest.samples:
        img_path = mpath.parent / sample.image_path
        if not img_path.is_file():
            missing.append(sample.id)
            continue
        actual_hash = sha256_file(img_path)
        if actual_hash != sample.sha256:
            mismatches.append(sample.id)
        golden_hashes[sample.sha256] = sample.id

    leaked: list[str] = []
    if train_dirs:
        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        for tdir in train_dirs:
            p = Path(tdir)
            if not p.exists():
                continue
            for candidate in p.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in image_exts:
                    h = sha256_file(candidate)
                    if h in golden_hashes:
                        leaked.append(f"{golden_hashes[h]} -> {candidate}")

    ok = not missing and not mismatches and not leaked
    return GoldenIntegrityReport(
        ok=ok,
        total_samples=len(manifest.samples),
        missing_files=missing,
        hash_mismatches=mismatches,
        leaked_in_train=leaked,
    )
