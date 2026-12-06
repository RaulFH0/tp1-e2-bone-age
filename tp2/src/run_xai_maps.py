"""Gera mapas Grad-CAM, Integrated Gradients e sanity check nos 12 casos.

Uso (Colab/Kaggle GPU recomendado):
  python tp2/src/run_xai_maps.py \\
    --checkpoint tp2/checkpoints/.../best_model.pt \\
    --config tp2/checkpoints/.../configuration.json \\
    --cases tp2/splits/xai_case_ids.csv \\
    --image-dir data/raw/xai_images/flat \\
    --out-dir docs/figuras/xai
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
    load_config,
    load_regressor,
    overlay_gray,
    preprocess_image,
    sanity_randomize_head,
)


def _find_image(image_dir: Path, image_id: int | str) -> Path:
    stem = str(image_id)
    for path in image_dir.rglob(f"{stem}.png"):
        return path
    raise FileNotFoundError(f"imagem {stem}.png não encontrada em {image_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mapas de explicabilidade TP2")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path("tp2/splits/xai_case_ids.csv"))
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figuras/xai"))
    parser.add_argument("--ig-steps", type=int, default=32)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_regressor(
        args.checkpoint,
        architecture=cfg.get("architecture", "vit_b_16"),
        strategy=cfg.get("strategy", "ft_scheduler"),
        image_size=int(cfg.get("image_size", 224)),
        device=device,
    )
    sanity = sanity_randomize_head(model)
    preprocessing = cfg.get("preprocessing") or model.preprocessing

    rows = list(csv.DictReader(args.cases.open(encoding="utf-8")))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.4 * n), squeeze=False)
    for i, row in enumerate(rows):
        image_id = int(row["image_id"])
        path = _find_image(args.image_dir, image_id)
        tensor, letter = preprocess_image(path, preprocessing)
        with torch.no_grad():
            pred = float(model(tensor.to(device)).item())
        gcam = gradcam_map(model, tensor, image_size=int(preprocessing["image_size"]))
        ig = integrated_gradients_map(model, tensor, steps=args.ig_steps)
        ig_rand = integrated_gradients_map(sanity, tensor, steps=args.ig_steps)
        attn_rand = gradcam_map(sanity, tensor, image_size=int(preprocessing["image_size"]))
        panels = [
            ("original", letter.astype(np.float32) / 255.0),
            ("Attn rollout", overlay_gray(letter, gcam)),
            ("IG", overlay_gray(letter, ig)),
            ("IG cabeça rand.", overlay_gray(letter, ig_rand)),
        ]
        for j, (title, panel) in enumerate(panels):
            ax = axes[i][j]
            ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(
                    f"{image_id}\n{row.get('grupo','')}\nŷ={pred:.1f}",
                    fontsize=8,
                )
        np.savez_compressed(
            args.out_dir / f"maps_{image_id}.npz",
            attn_rollout=gcam,
            ig=ig,
            ig_random_head=ig_rand,
            attn_random_head=attn_rand,
            letterbox=letter,
            predicted_age_months=pred,
        )
        summary_rows.append(
            {
                "image_id": image_id,
                "grupo": row.get("grupo", ""),
                "predicted_age_months_reload": pred,
                "predicted_age_months_csv": row.get("predicted_age_months", ""),
                "idade_meses": row.get("idade_meses", ""),
                "corr_attn_vs_random_head": float(np.corrcoef(gcam.ravel(), attn_rand.ravel())[0, 1]),
                "corr_ig_vs_random_head": float(np.corrcoef(ig.ravel(), ig_rand.ravel())[0, 1]),
            }
        )
        print(f"ok {image_id} pred={pred:.2f}")

    fig.suptitle(
        "XAI no ViT-B/16 ft_scheduler seed 42 (dev_internal). "
        "Attn rollout + IG; sanity Adebayo no IG (cabeça randomizada).",
        fontsize=11,
    )
    fig.tight_layout()
    grid_path = args.out_dir / "tp2_xai_grade.png"
    fig.savefig(grid_path, dpi=140)
    plt.close(fig)

    summary_path = args.out_dir / "xai_sanity_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"grade: {grid_path}")
    print(f"resumo: {summary_path}")


if __name__ == "__main__":
    main()
