"""Políticas de aumento do TP2: só treino, idade óssea em RX de mão.

Sem espelhamento, recorte agressivo ou deformação elástica. Ver
tp2/docs/politica_aumento.md.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


@dataclass(frozen=True)
class AugmentConfig:
    name: str
    rotate_deg: float
    translate_frac: float
    scale_min: float
    scale_max: float
    brightness: float
    contrast: float
    gamma_min: float
    gamma_max: float
    noise_std: float
    p_geom: float
    p_photo: float
    mixup_alpha: float
    p_mixup: float


AUG_MAIN = AugmentConfig(
    name="aug_main",
    rotate_deg=12.0,
    translate_frac=0.06,
    scale_min=0.92,
    scale_max=1.08,
    brightness=0.15,
    contrast=0.15,
    gamma_min=0.90,
    gamma_max=1.10,
    noise_std=0.02,
    p_geom=0.8,
    p_photo=0.7,
    mixup_alpha=0.0,
    p_mixup=0.0,
)

AUG_ALT = AugmentConfig(
    name="aug_alt",
    rotate_deg=12.0,
    translate_frac=0.06,
    scale_min=0.92,
    scale_max=1.08,
    brightness=0.25,
    contrast=0.25,
    gamma_min=0.80,
    gamma_max=1.25,
    noise_std=0.04,
    p_geom=0.8,
    p_photo=0.7,
    mixup_alpha=0.2,
    p_mixup=0.5,
)

NOAUG = AugmentConfig(
    name="noaug",
    rotate_deg=0.0,
    translate_frac=0.0,
    scale_min=1.0,
    scale_max=1.0,
    brightness=0.0,
    contrast=0.0,
    gamma_min=1.0,
    gamma_max=1.0,
    noise_std=0.0,
    p_geom=0.0,
    p_photo=0.0,
    mixup_alpha=0.0,
    p_mixup=0.0,
)

POLICIES = {cfg.name: cfg for cfg in (NOAUG, AUG_MAIN, AUG_ALT)}


def rng_for(seed: int, image_id: str | int, epoch: int) -> np.random.Generator:
    material = f"{seed}:{image_id}:{epoch}".encode("utf-8")
    hashed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**32)
    return np.random.default_rng(hashed)


def _to_float01(image: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(image)
    return np.asarray(gray, dtype=np.float32) / 255.0


def _from_float01(pixels: np.ndarray) -> Image.Image:
    clipped = np.clip(pixels, 0.0, 1.0)
    return Image.fromarray((clipped * 255.0).round().astype(np.uint8), mode="L")


def apply_geometric(image: Image.Image, cfg: AugmentConfig, rng: np.random.Generator) -> Image.Image:
    if cfg.p_geom <= 0.0 or rng.random() >= cfg.p_geom:
        return ImageOps.grayscale(image)
    angle = float(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    scale = float(rng.uniform(cfg.scale_min, cfg.scale_max))
    max_dx = cfg.translate_frac * image.size[0]
    max_dy = cfg.translate_frac * image.size[1]
    dx = float(rng.uniform(-max_dx, max_dx))
    dy = float(rng.uniform(-max_dy, max_dy))
    gray = ImageOps.grayscale(image)
    # Affine: a, b, c, d, e, f  (sem flip; det > 0).
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad) * scale, math.sin(rad) * scale
    cx, cy = gray.size[0] / 2.0, gray.size[1] / 2.0
    a, b = cos_a, sin_a
    d, e = -sin_a, cos_a
    c = cx - a * cx - b * cy + dx
    f = cy - d * cx - e * cy + dy
    return gray.transform(gray.size, Image.Transform.AFFINE, (a, b, c, d, e, f), resample=Image.Resampling.BICUBIC, fillcolor=0)


def apply_photometric(image: Image.Image, cfg: AugmentConfig, rng: np.random.Generator) -> Image.Image:
    gray = ImageOps.grayscale(image)
    if cfg.p_photo <= 0.0 or rng.random() >= cfg.p_photo:
        return gray
    b = 1.0 + float(rng.uniform(-cfg.brightness, cfg.brightness))
    c = 1.0 + float(rng.uniform(-cfg.contrast, cfg.contrast))
    g = float(rng.uniform(cfg.gamma_min, cfg.gamma_max))
    out = ImageEnhance.Brightness(gray).enhance(b)
    out = ImageEnhance.Contrast(out).enhance(c)
    pixels = _to_float01(out)
    pixels = np.clip(pixels, 0.0, 1.0) ** g
    if cfg.noise_std > 0.0:
        pixels = pixels + rng.normal(0.0, cfg.noise_std, size=pixels.shape).astype(np.float32)
    return _from_float01(pixels)


def augment_image(
    image: Image.Image,
    policy: str | AugmentConfig,
    *,
    seed: int,
    image_id: str | int,
    epoch: int = 0,
) -> Image.Image:
    cfg = POLICIES[policy] if isinstance(policy, str) else policy
    rng = rng_for(seed, image_id, epoch)
    out = apply_geometric(image, cfg, rng)
    return apply_photometric(out, cfg, rng)


def maybe_mixup(
    image_a: np.ndarray,
    age_a: float,
    image_b: np.ndarray,
    age_b: float,
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Mixup só na política alternativa. Arrays float32 em [0, 1], H×W."""
    if cfg.p_mixup <= 0.0 or rng.random() >= cfg.p_mixup:
        return image_a, age_a
    lam = float(rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
    mixed = lam * image_a + (1.0 - lam) * image_b
    age = lam * age_a + (1.0 - lam) * age_b
    return mixed.astype(np.float32), float(age)


def config_id(model_id: str, policy: str) -> str:
    return f"{model_id}_{policy}"
