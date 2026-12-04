"""Grade visual das políticas de aumento.

Uso:
  python tp2/src/make_aug_grid.py
  python tp2/src/make_aug_grid.py --image-dir CAMINHO --n 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tp2.src.augmentation import AUG_ALT, AUG_MAIN, augment_image  # noqa: E402

OUT_DEFAULT = ROOT / "docs" / "figuras" / "tp2_grade_aumento.png"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _synthetic_hand(size: int = 224, kind: int = 0) -> Image.Image:
    """RX sintético só para testar o pipeline, não é a base RSNA."""
    arr = np.full((size, size), 18, dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(img)
    palm = (70 + kind * 4, 110, 154 - kind * 2, 200)
    draw.ellipse(palm, fill=90 + kind * 8)
    fingers = [
        (96, 18, 112, 120),
        (114, 10, 130, 118),
        (78, 28, 94, 122),
        (132, 32, 146, 118),
        (62, 70, 78, 140),
    ]
    for box in fingers:
        draw.rounded_rectangle(box, radius=6, fill=100 + kind * 5)
    # carpo / rádio aproximados
    draw.ellipse((88, 168, 136, 214), fill=80)
    draw.rectangle((98, 196, 126, 223), fill=70)
    return img.filter(ImageFilter.GaussianBlur(radius=1.2))


def load_images(image_dir: Path | None, n: int) -> list[tuple[str, Image.Image]]:
    found: list[tuple[str, Image.Image]] = []
    if image_dir is not None and image_dir.is_dir():
        files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        for path in files[:n]:
            with Image.open(path) as src:
                found.append((path.stem, ImageOps.grayscale(src).resize((224, 224), Image.Resampling.LANCZOS)))
    if len(found) >= n:
        return found[:n]
    while len(found) < n:
        kind = len(found)
        found.append((f"sintetica_{kind}", _synthetic_hand(kind=kind)))
    return found


def build_grid(samples: list[tuple[str, Image.Image]], seed: int) -> plt.Figure:
    policies = [("original", None), ("aug_main", AUG_MAIN), ("aug_alt", AUG_ALT)]
    n_rows, n_cols = len(samples), len(policies)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9.2, 2.7 * n_rows), squeeze=False)
    for i, (image_id, image) in enumerate(samples):
        for j, (label, cfg) in enumerate(policies):
            ax = axes[i][j]
            if cfg is None:
                shown = ImageOps.grayscale(image)
            else:
                shown = augment_image(image, cfg, seed=seed, image_id=image_id, epoch=0)
            ax.imshow(shown, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label, fontsize=11)
            if j == 0:
                ax.set_ylabel(image_id, fontsize=8)
    synthetic = any(image_id.startswith("sintetica_") for image_id, _ in samples)
    source = (
        "Imagens sintéticas (teste do pipeline, não são da base RSNA)."
        if synthetic
        else "Imagens da base RSNA (conjunto de treino)."
    )
    fig.suptitle(
        f"Políticas de aumento (somente treino). Sem espelhamento. {source}",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera a grade visual das políticas de aumento.")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    samples = load_images(args.image_dir, args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_grid(samples, args.seed)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"grade: {args.out}")


if __name__ == "__main__":
    main()
