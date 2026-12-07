"""Grad-CAM (tokens do ViT) e Integrated Gradients para o regressor do Raul."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from tp2.modelos.architectures import build_model
from tp2.modelos.dataset import LetterboxResize

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass
class ExplainerSpec:
    method: str
    family: str
    target_layer: str


def load_regressor(
    weights_path: Path,
    *,
    architecture: str = "vit_b_16",
    strategy: str = "ft_scheduler",
    image_size: int = 224,
    device: str | torch.device | None = None,
) -> nn.Module:
    """Carrega BoneAgeRegressor a partir do best_model.pt do Raul."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(architecture, strategy=strategy, image_size=image_size)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def preprocess_image(
    image_path: Path,
    preprocessing: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Retorna tensor [1,3,H,W] normalizado e RX letterbox [H,W] em uint8."""
    preprocessing = preprocessing or {
        "mean": list(MEAN),
        "std": list(STD),
        "image_size": 224,
    }
    with Image.open(image_path) as src:
        gray = ImageOps.grayscale(src)
    letter = LetterboxResize(preprocessing["image_size"])(gray)
    rgb = Image.merge("RGB", (letter, letter, letter))
    # Letterbox já aplicado; só ToTensor+Normalize (igual à eval do Raul).
    tensor = transforms_only_normalize(rgb, preprocessing).unsqueeze(0)
    return tensor, np.asarray(letter, dtype=np.uint8)


def transforms_only_normalize(
    rgb: Image.Image,
    preprocessing: dict[str, Any],
) -> torch.Tensor:
    from torchvision import transforms

    pipeline = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=preprocessing["mean"],
                std=preprocessing["std"],
            ),
        ]
    )
    return pipeline(rgb)


def _vit_encoder(model: nn.Module) -> nn.Module:
    backbone = model.backbone
    if hasattr(backbone, "encoder"):
        return backbone.encoder
    raise AttributeError("backbone ViT sem encoder")


def reshape_vit_tokens(activations: torch.Tensor, image_size: int = 224, patch: int = 16) -> torch.Tensor:
    """[B, 1+N, C] -> [B, C, H, W] descartando o token de classe."""
    tokens = activations[:, 1:, :]
    side = image_size // patch
    b, n, c = tokens.shape
    if n != side * side:
        side = int(n**0.5)
    return tokens.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()


def gradcam_map(
    model: nn.Module,
    image_bchw: torch.Tensor,
    *,
    image_size: int = 224,
) -> np.ndarray:
    """Mapa de ativação/gradiente conforme a família do backbone.

    - CNN (ResNet): Grad-CAM clássico em ``layer4``.
    - ViT: Grad-CAM nos patches degenera (só o token de classe tem gradiente);
      usamos attention rollout (Abnar & Zuidema, 2020).
    """
    arch = getattr(model, "architecture", "")
    if str(arch).startswith("resnet") or hasattr(model.backbone, "layer4"):
        return resnet_gradcam_map(model, image_bchw, image_size=image_size)
    return attention_rollout_map(model, image_bchw, image_size=image_size)


def resnet_gradcam_map(
    model: nn.Module,
    image_bchw: torch.Tensor,
    *,
    image_size: int = 224,
    target_layer: str = "layer4",
) -> np.ndarray:
    """Grad-CAM na última etapa convolucional da ResNet."""
    device = next(model.parameters()).device
    image_bchw = image_bchw.to(device)
    layer = getattr(model.backbone, target_layer)
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def _forward_hook(_module, _inp, out):
        activations["value"] = out

    def _backward_hook(_module, _gin, gout):
        gradients["value"] = gout[0]

    handles = [
        layer.register_forward_hook(_forward_hook),
        layer.register_full_backward_hook(_backward_hook),
    ]
    try:
        model.zero_grad(set_to_none=True)
        image_bchw = image_bchw.detach().requires_grad_(True)
        pred = model(image_bchw)
        pred.sum().backward()
        acts = activations["value"]
        grads = gradients["value"]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
        heat = cam[0, 0].detach().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
    return _normalize01(heat)


def attention_rollout_map(
    model: nn.Module,
    image_bchw: torch.Tensor,
    *,
    image_size: int = 224,
    patch: int = 16,
) -> np.ndarray:
    """Attention rollout das 12 camadas; mapa CLS → patches."""
    device = next(model.parameters()).device
    image_bchw = image_bchw.to(device)
    attn_matrices: list[torch.Tensor] = []
    encoder = _vit_encoder(model)
    originals: list[tuple[Any, Any]] = []

    for block in encoder.layers:
        module = block.self_attention
        original = module.forward

        def _make_wrapped(orig):
            def _wrapped(query, key, value, *args, **kwargs):
                kwargs = dict(kwargs)
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = False
                out, weights = orig(query, key, value, *args, **kwargs)
                attn_matrices.append(weights.detach())
                return out, None

            return _wrapped

        module.forward = _make_wrapped(original)  # type: ignore[method-assign]
        originals.append((module, original))

    try:
        with torch.no_grad():
            _ = model(image_bchw)
        if not attn_matrices:
            raise RuntimeError("não foi possível capturar pesos de atenção do ViT")
        eye = None
        result = None
        for attn in attn_matrices:
            if attn.dim() == 4:
                attn = attn.mean(dim=1)
            n = attn.shape[-1]
            if eye is None:
                eye = torch.eye(n, device=attn.device).unsqueeze(0)
            attn = attn + eye
            attn = attn / attn.sum(dim=-1, keepdim=True)
            result = attn if result is None else torch.bmm(attn, result)
        assert result is not None
        cls_to_patch = result[0, 0, 1:]
        side = image_size // patch
        heat = cls_to_patch.reshape(side, side).cpu().numpy()
        heat = _upsample_heat(heat, image_size)
    finally:
        for module, original in originals:
            module.forward = original  # type: ignore[method-assign]
    return _normalize01(heat)


def _upsample_heat(heat: np.ndarray, image_size: int) -> np.ndarray:
    heat01 = _normalize01(heat)
    img = Image.fromarray((heat01 * 255).astype(np.uint8), mode="L")
    img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def integrated_gradients_map(
    model: nn.Module,
    image_bchw: torch.Tensor,
    *,
    steps: int = 32,
    baseline: torch.Tensor | None = None,
) -> np.ndarray:
    """Integrated Gradients com baseline nula na normalização ImageNet."""
    device = next(model.parameters()).device
    image_bchw = image_bchw.to(device)
    if baseline is None:
        mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        baseline = (torch.zeros_like(image_bchw) - mean) / std
    else:
        baseline = baseline.to(device)

    scaled = baseline + torch.linspace(0, 1, steps, device=device).view(steps, 1, 1, 1) * (
        image_bchw - baseline
    )
    scaled.requires_grad_(True)
    preds = model(scaled)
    grads = torch.autograd.grad(preds.sum(), scaled)[0]
    avg_grads = grads.mean(dim=0, keepdim=True)
    attributions = (image_bchw - baseline) * avg_grads
    heat = attributions.abs().sum(dim=1)[0].detach().cpu().numpy()
    return _normalize01(heat)


def sanity_randomize_head(model: nn.Module) -> nn.Module:
    """Cópia com a cabeça linear re-sorteada (Adebayo et al., 2018)."""
    clone = copy.deepcopy(model)
    nn.init.normal_(clone.head.weight, mean=0.0, std=0.01)
    nn.init.constant_(clone.head.bias, 0.0)
    clone.eval()
    return clone


def sanity_randomize_backbone(model: nn.Module, seed: int = 0) -> nn.Module:
    """Cópia com pesos do backbone re-sorteados (camadas do extrator)."""
    clone = copy.deepcopy(model)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    with torch.no_grad():
        for param in clone.backbone.parameters():
            noise = torch.randn(param.shape, generator=rng, dtype=param.dtype)
            param.copy_(noise * param.std().clamp_min(1e-3) + param.mean())
    clone.eval()
    return clone


def overlay_gray(image_hw: np.ndarray, heatmap_hw: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    img = image_hw.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    heat = _normalize01(heatmap_hw)
    return np.clip((1.0 - alpha) * img + alpha * heat, 0.0, 1.0)


def _normalize01(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)
