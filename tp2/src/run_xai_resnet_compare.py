"""Mapas XAI da melhor CNN (ResNet-18 FT) e do ResNet congelado nos 12 casos.

Também aplica sanity Adebayo: cabeça randomizada e backbone randomizado.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from tp2.src.explainability import (
    gradcam_map,
    integrated_gradients_map,
    load_regressor,
    overlay_gray,
    preprocess_image,
    sanity_randomize_backbone,
    sanity_randomize_head,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FT = ROOT / (
    "tp2/checkpoints/resnet18_imagenet/tp2_results/refit/"
    "resnet18_ft_constant_224_aug_main/seed_42/last_model.pt"
)
DEFAULT_FROZEN = ROOT / (
    "tp2/checkpoints/resnet18_imagenet/tp2_results/refit/"
    "resnet18_frozen_224_aug_main/seed_42/last_model.pt"
)


def _find_image(image_dir: Path, image_id: int | str) -> Path:
    stem = str(image_id)
    for path in image_dir.rglob(f"{stem}.png"):
        return path
    raise FileNotFoundError(f"imagem {stem}.png não encontrada em {image_dir}")


def _maps(model, tensor, image_size: int, ig_steps: int):
    gcam = gradcam_map(model, tensor, image_size=image_size)
    ig = integrated_gradients_map(model, tensor, steps=ig_steps)
    head = sanity_randomize_head(model)
    back = sanity_randomize_backbone(model, seed=0)
    gcam_head = gradcam_map(head, tensor, image_size=image_size)
    gcam_back = gradcam_map(back, tensor, image_size=image_size)
    ig_head = integrated_gradients_map(head, tensor, steps=ig_steps)
    ig_back = integrated_gradients_map(back, tensor, steps=ig_steps)
    return {
        "gcam": gcam,
        "ig": ig,
        "gcam_head": gcam_head,
        "gcam_back": gcam_back,
        "ig_head": ig_head,
        "ig_back": ig_back,
        "corr_gcam_head": _safe_corr(gcam, gcam_head),
        "corr_gcam_back": _safe_corr(gcam, gcam_back),
        "corr_ig_head": _safe_corr(ig, ig_head),
        "corr_ig_back": _safe_corr(ig, ig_back),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if float(a.std()) < 1e-8 or float(b.std()) < 1e-8:
        return 0.0
    value = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    if np.isnan(value):
        return 0.0
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ft-checkpoint", type=Path, default=DEFAULT_FT)
    parser.add_argument("--frozen-checkpoint", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--cases", type=Path, default=Path("tp2/splits/xai_case_ids.csv"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw/xai_images/flat"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figuras/xai"))
    parser.add_argument("--ig-steps", type=int, default=24)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ft = load_regressor(
        args.ft_checkpoint,
        architecture="resnet18",
        strategy="ft_constant",
        device=device,
    )
    frozen = load_regressor(
        args.frozen_checkpoint,
        architecture="resnet18",
        strategy="frozen",
        device=device,
    )
    preprocessing = ft.preprocessing
    image_size = int(preprocessing["image_size"])
    rows = list(csv.DictReader(args.cases.open(encoding="utf-8")))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Grade: original | Grad-CAM FT | Grad-CAM frozen | IG FT | IG FT head-rand | IG FT back-rand
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(14, 2.35 * n), squeeze=False)
    summary: list[dict[str, object]] = []

    for i, row in enumerate(rows):
        image_id = int(row["image_id"])
        path = _find_image(args.image_dir, image_id)
        tensor, letter = preprocess_image(path, preprocessing)
        with torch.no_grad():
            pred_ft = float(ft(tensor.to(device)).item())
            pred_fr = float(frozen(tensor.to(device)).item())
        m_ft = _maps(ft, tensor, image_size, args.ig_steps)
        m_fr = _maps(frozen, tensor, image_size, args.ig_steps)
        panels = [
            ("original", letter.astype(np.float32) / 255.0),
            ("Grad-CAM FT", overlay_gray(letter, m_ft["gcam"])),
            ("Grad-CAM frozen", overlay_gray(letter, m_fr["gcam"])),
            ("IG FT", overlay_gray(letter, m_ft["ig"])),
            ("IG FT cabeça rand.", overlay_gray(letter, m_ft["ig_head"])),
            ("IG FT backbone rand.", overlay_gray(letter, m_ft["ig_back"])),
        ]
        for j, (title, panel) in enumerate(panels):
            ax = axes[i][j]
            ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(
                    f"{image_id}\n{row.get('grupo','')}\n"
                    f"FT={pred_ft:.1f}\nfr={pred_fr:.1f}",
                    fontsize=7,
                )
        summary.append(
            {
                "image_id": image_id,
                "grupo": row.get("grupo", ""),
                "pred_resnet_ft": pred_ft,
                "pred_resnet_frozen": pred_fr,
                "corr_gcam_ft_vs_head": m_ft["corr_gcam_head"],
                "corr_gcam_ft_vs_backbone": m_ft["corr_gcam_back"],
                "corr_ig_ft_vs_head": m_ft["corr_ig_head"],
                "corr_ig_ft_vs_backbone": m_ft["corr_ig_back"],
                "corr_gcam_frozen_vs_head": m_fr["corr_gcam_head"],
                "corr_gcam_frozen_vs_backbone": m_fr["corr_gcam_back"],
            }
        )
        print(f"ok {image_id} FT={pred_ft:.2f} frozen={pred_fr:.2f}")

    fig.suptitle(
        "XAI ResNet-18 (seed 42): FT vs frozen + sanity cabeça/backbone (Adebayo).",
        fontsize=11,
    )
    fig.tight_layout()
    grid = args.out_dir / "tp2_xai_resnet_ft_vs_frozen.png"
    fig.savefig(grid, dpi=130)
    plt.close(fig)

    summary_path = Path("tp2/splits/xai_resnet_sanity_summary.csv")
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"grade: {grid}")
    print(f"resumo: {summary_path}")


if __name__ == "__main__":
    main()
