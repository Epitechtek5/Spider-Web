"""Jeu de test figé (« golden set ») pour l'évaluation de la vision et du bout en bout.

Le golden set est séparé par source (`capture` vs `photo`), protégé par empreinte SHA-256
pour détecter toute modification et par hash perceptuel (`dhash`) pour empêcher toute fuite
(même après recompression JPEG ou redimensionnement) dans le jeu d'entraînement.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from ..schema import BoardState

SourceType = Literal["capture", "photo"]
Point2D = tuple[float, float]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def compute_dhash(data: bytes, hash_size: int = 8) -> int:
    """Calcule un hash perceptuel (difference hash 64 bits) résistant au resize/JPEG."""
    with Image.open(io.BytesIO(data)) as im:
        gray = im.convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        raw = gray.tobytes()
    bits = 0
    row_w = hash_size + 1
    for r in range(hash_size):
        offset = r * row_w
        for c in range(hash_size):
            bits = (bits << 1) | int(raw[offset + c] > raw[offset + c + 1])
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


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
    near_duplicates_in_train: list[str] = Field(default_factory=list)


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
    dhash_max_distance: int = 4,
) -> GoldenIntegrityReport:
    """Vérifie intégrité (présence + SHA-256) et absence de fuite exacte ou quasi-doublon."""
    mpath = Path(manifest_path).resolve()
    manifest = load_manifest(mpath)

    missing: list[str] = []
    mismatches: list[str] = []
    golden_hashes: dict[str, str] = {}
    golden_dhashes: list[tuple[str, int]] = []

    for sample in manifest.samples:
        img_path = mpath.parent / sample.image_path
        if not img_path.is_file():
            missing.append(sample.id)
            continue
        raw = img_path.read_bytes()
        actual_hash = sha256_bytes(raw)
        if actual_hash != sample.sha256:
            mismatches.append(sample.id)
        golden_hashes[sample.sha256] = sample.id
        if train_dirs and dhash_max_distance >= 0:
            try:
                golden_dhashes.append((sample.id, compute_dhash(raw)))
            except Exception:  # noqa: BLE001
                pass

    leaked: list[str] = []
    near_dups: list[str] = []
    if train_dirs:
        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        for tdir in train_dirs:
            p = Path(tdir)
            if not p.exists():
                continue
            for candidate in p.rglob("*"):
                if not (candidate.is_file() and candidate.suffix.lower() in image_exts):
                    continue
                raw = candidate.read_bytes()
                h = sha256_bytes(raw)
                if h in golden_hashes:
                    leaked.append(f"{golden_hashes[h]} -> {candidate}")
                    continue
                if dhash_max_distance >= 0 and golden_dhashes:
                    try:
                        cand_dh = compute_dhash(raw)
                    except Exception:  # noqa: BLE001
                        continue
                    for sid, g_dh in golden_dhashes:
                        dist = hamming_distance(cand_dh, g_dh)
                        if dist <= dhash_max_distance:
                            near_dups.append(f"{sid} ~= {candidate} (dHash={dist})")
                            break

    ok = not missing and not mismatches and not leaked and not near_dups
    return GoldenIntegrityReport(
        ok=ok,
        total_samples=len(manifest.samples),
        missing_files=missing,
        hash_mismatches=mismatches,
        leaked_in_train=leaked,
        near_duplicates_in_train=near_dups,
    )


def add_sample_to_manifest(
    manifest_path: str | Path,
    image_src: str | Path,
    *,
    sample_id: str,
    source: SourceType,
    ground_truth: BoardState,
    difficulty: Literal["easy", "medium", "hard", "custom"] = "easy",
    corners: list[Point2D] | None = None,
    tags: list[str] | None = None,
    train_dirs: list[str | Path] | None = None,
) -> GoldenSample:
    """Copie une image réelle dans le dossier golden, vérifie l'anti-fuite et met à jour le JSON."""
    mpath = Path(manifest_path).resolve()
    src_file = Path(image_src).resolve()
    if not src_file.is_file():
        raise FileNotFoundError(f"Image introuvable : {src_file}")

    manifest = load_manifest(mpath) if mpath.is_file() else GoldenManifest(version="1.0")
    if any(s.id == sample_id for s in manifest.samples):
        raise ValueError(f"Un échantillon avec l'id {sample_id!r} existe déjà dans le golden set")

    subdir = "captures" if source == "capture" else "photos"
    ext = src_file.suffix.lower() or ".png"
    rel_path = f"{subdir}/{sample_id}{ext}"
    dst_file = mpath.parent / rel_path
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if src_file != dst_file:
        shutil.copy2(src_file, dst_file)

    raw = dst_file.read_bytes()
    sample = GoldenSample(
        id=sample_id,
        image_path=rel_path,
        source=source,
        difficulty=difficulty,
        ground_truth=ground_truth,
        corners=corners,
        sha256=sha256_bytes(raw),
        tags=tags or [],
    )
    manifest.samples.append(sample)
    save_manifest(manifest, mpath)

    if train_dirs:
        check = verify_golden_set(mpath, train_dirs=train_dirs)
        if not check.ok:
            # Rollback propre si fuite détectée
            manifest.samples.pop()
            save_manifest(manifest, mpath)
            if src_file != dst_file and dst_file.exists():
                dst_file.unlink()
            raise ValueError(
                f"Fuite détectée dans les dossiers train : "
                f"exact={check.leaked_in_train}, quasi-doublons={check.near_duplicates_in_train}"
            )
    return sample
