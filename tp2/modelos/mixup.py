"""Mixup reproduzivel para regressao de idade ossea."""

import numpy as np
import torch


def mixup_batch(
    images,
    targets,
    rng,
    alpha=0.2,
    probability=0.5,
):
    """Interpola imagens e idades com os mesmos coeficientes."""

    size = images.size(0)

    if size < 2 or probability <= 0:
        return images, targets

    if not 0 <= probability <= 1:
        raise ValueError("Probabilidade de mixup invalida.")

    if alpha <= 0:
        raise ValueError("Alpha deve ser positivo.")

    # Pareamento sem associar um exemplo consigo mesmo.
    order = rng.permutation(size)
    partners = np.empty(size, dtype=np.int64)
    partners[order] = np.roll(order, 1)

    selected = rng.random(size) < probability

    lambdas = np.ones(size, dtype=np.float32)

    lambdas[selected] = rng.beta(
        alpha,
        alpha,
        size=int(selected.sum()),
    ).astype(np.float32)

    indices = torch.as_tensor(
        partners,
        dtype=torch.long,
        device=images.device,
    )

    coefficients = torch.as_tensor(
        lambdas,
        dtype=images.dtype,
        device=images.device,
    )

    image_weights = coefficients.reshape(
        size, *([1] * (images.ndim - 1))
    )

    target_weights = coefficients.to(
        device=targets.device,
        dtype=targets.dtype,
    ).reshape(
        size, *([1] * (targets.ndim - 1))
    )

    mixed_images = (
        image_weights * images
        + (1 - image_weights) * images[indices]
    )

    mixed_targets = (
        target_weights * targets
        + (1 - target_weights) * targets[indices]
    )

    return mixed_images, mixed_targets
