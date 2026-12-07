"""Automatizacao dos experimentos de regressao do TP2."""

import gc
import copy
import json
import hashlib
import subprocess
from pathlib import Path

import pandas as pd
import torch

from .architectures import build_model
from .augmentation_adapter import FelipeAugmentation

from .dataset import (
    BoneAgeDataset,
    build_transforms,
    build_dataloader,
    validate_split_disjointness,
)

from .reproducibility import SEEDS, set_seed
from .train import fit
from .predict import predict, export_predictions


def file_hash(path):
    """Identifica a versao do manifesto."""
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        text=True,
    ).strip()


def run_experiment(
    architecture,
    strategy,
    seed,
    train_manifest,
    dev_manifest,
    image_root,
    output_dir,
    augmentation=None,
    augmentation_id="none",
    final_manifest=None,
    run_final=False,
    image_size=224,
    batch_size=16,
    epochs=20,
    num_workers=2,
    lr_head=1e-3,
    lr_backbone=1e-5,
    weight_decay=1e-4,
    mixed_precision=True,
    device="cuda:0",
    phase="development",
):

    if phase not in ("development", "refit"):
        raise ValueError("Fase experimental invalida.")

    if phase == "development":

        if dev_manifest is None:
            raise ValueError(
                "Desenvolvimento exige dev_manifest."
            )

        if run_final or final_manifest is not None:
            raise ValueError(
                "Conjunto final reservado durante desenvolvimento."
            )

    if phase == "refit" and dev_manifest is not None:
        raise ValueError(
            "Retreinamento exige dev_manifest=None."
        )

    if augmentation is not None:

        augmentation = copy.deepcopy(augmentation)

        if isinstance(augmentation, FelipeAugmentation):
            augmentation.seed = int(seed)
            augmentation.set_epoch(0)

            if augmentation.policy != augmentation_id:
                raise ValueError(
                    "ID de augmentation divergente da politica."
                )

    if not augmentation_id.replace("_", "").isalnum():
        raise ValueError("ID de augmentation invalido.")

    if strategy != "frozen" and augmentation is None:
        if augmentation_id != "none_ablation":
            raise ValueError(
                "Fine-tuning exige a politica principal "
                "ou uma ablacao explicitamente identificada."
            )

    if run_final and final_manifest is None:
        raise ValueError(
            "Manifesto de avaliacao final ausente."
        )

    config_id = (
        f"{architecture}_{strategy}_"
        f"{image_size}_{augmentation_id}"
    )

    output_dir = Path(output_dir) / phase

    run_dir = (
        output_dir
        / config_id
        / f"seed_{seed}"
    )

    if run_dir.exists():
        raise FileExistsError(
            f"Experimento ja iniciado: {run_dir}. "
            "Use outro diretorio ou verifique os arquivos."
        )

    set_seed(seed)

    model = build_model(
        architecture=architecture,
        strategy=strategy,
        image_size=image_size,
    )

    train_transform = build_transforms(
        model.preprocessing,
        training=True,
        augmentation=augmentation,
    )

    eval_transform = build_transforms(
        model.preprocessing,
        training=False,
    )

    train_dataset = BoneAgeDataset(
        manifest=train_manifest,
        image_root=image_root,
        transform=train_transform,
        require_labels=True,
    )

    dev_dataset = None
    datasets = [train_dataset]

    if dev_manifest is not None:

        dev_dataset = BoneAgeDataset(
            manifest=dev_manifest,
            image_root=image_root,
            transform=eval_transform,
            require_labels=True,
        )

        datasets.append(dev_dataset)

    final_dataset = None

    if final_manifest is not None:
        final_dataset = BoneAgeDataset(
            manifest=final_manifest,
            image_root=image_root,
            transform=eval_transform,
            require_labels=False,
        )

        datasets.append(final_dataset)

    validate_split_disjointness(*datasets)

    train_loader = build_dataloader(
        train_dataset,
        batch_size=batch_size,
        training=True,
        seed=seed,
        num_workers=num_workers,
    )

    dev_loader = None

    if dev_dataset is not None:

        dev_loader = build_dataloader(
            dev_dataset,
            batch_size=batch_size,
            training=False,
            seed=seed,
            num_workers=num_workers,
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    configuration = {
        "config_id": config_id,
        "architecture": architecture,
        "strategy": strategy,
        "seed": seed,
        "git_commit": git_commit(),
        "phase": phase,
        "preprocessing": model.preprocessing,
        "checkpoint_selection": (
            "last_epoch"
            if phase == "refit"
            else "best_dev_mae"
        ),
        "weights_id": model.weights_id,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "num_workers": num_workers,
        "lr_head": lr_head,
        "lr_backbone": lr_backbone,
        "weight_decay": weight_decay,
        "mixed_precision": mixed_precision,
        "augmentation_id": augmentation_id,
        "augmentation": repr(augmentation),
        "device": device,
        "train_manifest": str(train_manifest),
        "dev_manifest": (
            str(dev_manifest) if dev_manifest else None
        ),
        "train_manifest_sha256": file_hash(train_manifest),
        "dev_manifest_sha256": (
            file_hash(dev_manifest) if dev_manifest else None
        ),
        "train_images": len(train_dataset),
        "dev_images": (
            len(dev_dataset) if dev_dataset is not None else 0
        ),
        "final_manifest": (
            str(final_manifest)
            if final_manifest else None
        ),
        "final_manifest_sha256": (
            file_hash(final_manifest)
            if final_manifest else None
        ),
        "run_final": run_final,
    }

    (run_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("CONFIGURACAO:", config_id)
    print("SEMENTE:", seed)
    print("TREINO:", len(train_dataset))
    print("FASE:", phase)
    print(
        "DESENVOLVIMENTO:",
        len(dev_dataset) if dev_dataset is not None else 0
    )
    print("=" * 60)

    summary = fit(
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        device=device,
        output_dir=output_dir,
        config_id=config_id,
        seed=seed,
        strategy=strategy,
        epochs=epochs,
        lr_head=lr_head,
        lr_backbone=lr_backbone,
        weight_decay=weight_decay,
        mixed_precision=mixed_precision,
    )

    if dev_loader is not None:

        dev_predictions = predict(
            model=model,
            loader=dev_loader,
            device=device,
            config_id=config_id,
            seed=seed,
        )

        export_predictions(
            dev_predictions,
            run_dir / "predictions_dev.csv",
        )

    if run_final:

        final_loader = build_dataloader(
            final_dataset,
            batch_size=batch_size,
            training=False,
            seed=seed,
            num_workers=num_workers,
        )

        final_predictions = predict(
            model=model,
            loader=final_loader,
            device=device,
            config_id=config_id,
            seed=seed,
        )

        export_predictions(
            final_predictions,
            run_dir / "predictions_final.csv",
        )

    (run_dir / "completed.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    del model

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def run_configurations(
    configurations,
    seeds=SEEDS,
    **kwargs,
):
    """Executa uma matriz de configuracoes e sementes."""

    seeds = tuple(seeds)

    if len(set(seeds)) < 3:
        raise ValueError(
            "Experimentos cientificos exigem "
            "pelo menos tres sementes distintas."
        )

    results = []

    for configuration in configurations:

        options = {
            **kwargs,
            **configuration,
        }

        for seed in seeds:

            summary = run_experiment(
                seed=seed,
                **options,
            )

            results.append(summary)

    return pd.DataFrame(results)
