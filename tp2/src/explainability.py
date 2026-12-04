"""Esqueleto de Grad-CAM e Integrated Gradients.

Não treina. Quando o Raul publicar o checkpoint, preencher load_regressor
e o nome da camada-alvo. Os IDs vêm de tp2/src/select_xai_cases.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

TARGET_LAYERS = {
    "resnet": "layer4",
    "efficientnet": "conv_head",
    "convnext": "stages.3",
    "vit": "blocks.11.norm1",
}


@dataclass
class ExplainerSpec:
    method: str
    family: str
    target_layer: str


def load_regressor(weights_path: Path) -> Any:
    """Carrega o modelo do Raul. Implementação quando o .pth existir."""
    raise NotImplementedError(
        f"aguardando checkpoint em {weights_path}; "
        "conectar o mesmo código de inferência do treino"
    )


def gradcam_map(model: Any, image_chw: np.ndarray, target_layer: str) -> np.ndarray:
    """Mapa Grad-CAM [H, W] em [0, 1]. Requer pytorch-grad-cam no treino real."""
    raise NotImplementedError("instalar pytorch-grad-cam e ligar ao modelo do Raul")


def integrated_gradients_map(
    model: Any,
    image_chw: np.ndarray,
    baseline: np.ndarray | None = None,
    steps: int = 32,
) -> np.ndarray:
    """Atribuição Integrated Gradients. Requer Captum no treino real."""
    raise NotImplementedError("instalar captum e ligar ao modelo do Raul")


def sanity_randomize_head(model: Any, randomize: Callable[[Any], Any]) -> Any:
    """Cópia com a cabeça re-sorteada (Adebayo et al., NeurIPS 2018)."""
    return randomize(model)


def overlay_gray(image_hw: np.ndarray, heatmap_hw: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Sobrepõe o mapa a um RX em cinza; útil quando o Captum ainda não está no ambiente."""
    img = image_hw.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    heat = heatmap_hw.astype(np.float32)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return np.clip((1.0 - alpha) * img + alpha * heat, 0.0, 1.0)
