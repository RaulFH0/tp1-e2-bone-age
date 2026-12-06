"""Integracao da politica de augmentation do Felipe."""

import sys
from pathlib import Path

TP2_DIR = Path(__file__).resolve().parents[1]

if str(TP2_DIR) not in sys.path:
    sys.path.insert(0, str(TP2_DIR))

from src.augmentation import augment_image


class FelipeAugmentation:

    source_commit = "4941547"

    def __init__(self, policy="aug_main", seed=42):

        if policy not in ("aug_main", "noaug"):
            raise ValueError(
                "Politica alternativa exige integracao "
                "adicional do mixup."
            )

        self.policy = policy
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):

        self.epoch = int(epoch)

    def __call__(self, image, image_id):

        result = augment_image(
            image=image,
            policy=self.policy,
            seed=self.seed,
            image_id=image_id,
            epoch=self.epoch,
        )

        return result.convert("RGB")

    def __repr__(self):

        return (
            f"FelipeAugmentation("
            f"policy={self.policy}, "
            f"seed={self.seed}, "
            f"source_commit={self.source_commit})"
        )
