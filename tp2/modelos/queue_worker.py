"""Executor individual de experimentos da fila TP2."""

import os
import sys
import json
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from modelos.run_experiments import run_experiment
from modelos.augmentation_adapter import FelipeAugmentation


def main():

    torch.set_num_threads(1)

    config = json.loads(sys.argv[1])

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    seed = int(config["seed"])

    augmentation_id = config.get(
        "augmentation_id", "aug_main"
    )

    augmentation = FelipeAugmentation(
        policy=augmentation_id,
        seed=seed,
    )

    print("GPU fisica:", os.environ["CUDA_VISIBLE_DEVICES"])
    print("GPU logica:", torch.cuda.get_device_name(0))
    print("Arquitetura:", config["architecture"])
    print("Estrategia:", config["strategy"])
    print("Semente:", seed)

    run_experiment(
        architecture=config["architecture"],
        strategy=config["strategy"],
        seed=seed,
        train_manifest=Path(config["train_manifest"]),
        dev_manifest=(
            Path(config["dev_manifest"])
            if config.get("dev_manifest")
            else None
        ),
        final_manifest=(
            Path(config["final_manifest"])
            if config.get("final_manifest")
            else None
        ),
        image_root=Path(config["image_root"]),
        output_dir=Path(config["output_dir"]),
        augmentation=augmentation,
        augmentation_id=augmentation_id,
        phase=config.get("phase", "development"),
        run_final=config.get("run_final", False),
        image_size=config.get("image_size", 224),
        batch_size=config.get("batch_size", 16),
        epochs=config.get("epochs", 5),
        num_workers=config.get("num_workers", 1),
        lr_head=config.get("lr_head", 0.001),
        lr_backbone=config.get("lr_backbone", 0.00001),
        weight_decay=config.get("weight_decay", 0.0001),
        mixed_precision=True,
        device="cuda:0",
    )

    print("EXPERIMENTO CONCLUIDO!", flush=True)


if __name__ == "__main__":
    main()
