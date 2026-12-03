"""Leitura de RX + política de aumento para o treino do Raul.

Não baixa a base e não define a arquitetura. O notebook de GPU só precisa
chamar `load_gray` / `augment_image` no split de treino.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from tp2.src.augmentation import augment_image

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def find_image(image_dir: Path, image_id: str | int) -> Path:
    stem = str(image_id)
    for ext in IMAGE_EXTS:
        path = image_dir / f"{stem}{ext}"
        if path.is_file():
            return path
    matches = list(image_dir.rglob(f"{stem}.*"))
    if not matches:
        raise FileNotFoundError(f"imagem {stem} não encontrada em {image_dir}")
    return matches[0]


def load_gray(path: Path, size: tuple[int, int] = (224, 224)) -> Image.Image:
    with Image.open(path) as src:
        return ImageOps.grayscale(src).resize(size, Image.Resampling.LANCZOS)


def train_image(
    image_dir: Path,
    image_id: str | int,
    policy: str,
    *,
    seed: int,
    epoch: int,
    size: tuple[int, int] = (224, 224),
) -> Image.Image:
    image = load_gray(find_image(image_dir, image_id), size=size)
    return augment_image(image, policy, seed=seed, image_id=image_id, epoch=epoch)


def eval_image(
    image_dir: Path,
    image_id: str | int,
    size: tuple[int, int] = (224, 224),
) -> Image.Image:
    return load_gray(find_image(image_dir, image_id), size=size)
