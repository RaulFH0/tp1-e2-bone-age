import numpy as np
import pytest
import torch

from tp2.modelos.mixup import mixup_batch


def make_batch():
    targets = torch.linspace(20, 180, 32)
    images = targets[:, None, None, None].expand(
        -1, 3, 8, 8
    ).clone() / 200

    return images, targets


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_determinism(seed):
    images, targets = make_batch()

    x1, y1 = mixup_batch(
        images, targets, np.random.default_rng(seed)
    )

    x2, y2 = mixup_batch(
        images, targets, np.random.default_rng(seed)
    )

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_disabled_mixup():
    images, targets = make_batch()

    x, y = mixup_batch(
        images,
        targets,
        np.random.default_rng(42),
        probability=0,
    )

    assert torch.equal(x, images)
    assert torch.equal(y, targets)


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_image_target_consistency(seed):
    images, targets = make_batch()

    x, y = mixup_batch(
        images,
        targets,
        np.random.default_rng(seed),
        alpha=0.2,
        probability=0.5,
    )

    assert x.shape == images.shape
    assert y.shape == targets.shape

    assert torch.allclose(
        x[:, 0, 0, 0] * 200,
        y,
        atol=1e-4,
    )

    assert torch.isfinite(x).all()
    assert torch.isfinite(y).all()

    assert not torch.equal(x, images)
    assert not torch.equal(y, targets)

    assert y.min() >= targets.min()
    assert y.max() <= targets.max()


def test_batch_size_one():
    images, targets = make_batch()

    x, y = mixup_batch(
        images[:1],
        targets[:1],
        np.random.default_rng(42),
    )

    assert torch.equal(x, images[:1])
    assert torch.equal(y, targets[:1])


def test_different_seeds():
    images, targets = make_batch()

    x1, y1 = mixup_batch(
        images, targets, np.random.default_rng(42)
    )

    x2, y2 = mixup_batch(
        images, targets, np.random.default_rng(123)
    )

    assert not torch.equal(x1, x2)
    assert not torch.equal(y1, y2)


def test_original_batch_preserved():
    images, targets = make_batch()

    original_images = images.clone()
    original_targets = targets.clone()

    mixup_batch(
        images,
        targets,
        np.random.default_rng(42),
    )

    assert torch.equal(images, original_images)
    assert torch.equal(targets, original_targets)
