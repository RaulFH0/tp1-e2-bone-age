"""Pipeline compartilhado de treinamento do TP2."""

import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from .architectures import (
    count_parameters,
    initialize_regression_head,
)
from .reproducibility import get_environment


def build_optimizer(
    model,
    lr_head=1e-3,
    lr_backbone=1e-5,
    weight_decay=1e-4,
):
    """Cria o otimizador com taxas por componente."""

    return torch.optim.AdamW(
        [
            {
                "params": model.backbone.parameters(),
                "lr": lr_backbone,
                "name": "backbone",
            },
            {
                "params": model.head.parameters(),
                "lr": lr_head,
                "name": "head",
            },
        ],
        weight_decay=weight_decay,
    )


def build_scheduler(
    optimizer,
    strategy,
    epochs,
    warmup_epochs=2,
):
    """Configura o agendador de aprendizado."""

    if strategy in ("frozen", "ft_constant"):
        return None

    if strategy not in (
        "ft_scheduler",
        "ft_gradual",
    ):
        raise ValueError(
            f"Estrategia invalida: {strategy}"
        )

    warmup_epochs = min(
        warmup_epochs,
        max(0, epochs - 1),
    )

    def lr_factor(epoch):

        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs

        progress = (
            (epoch - warmup_epochs)
            / max(1, epochs - warmup_epochs - 1)
        )

        progress = min(1.0, progress)

        return 0.1 + 0.9 * (
            1 + math.cos(math.pi * progress)
        ) / 2

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_factor,
    )


def configure_gradual_unfreezing(
    model,
    epoch,
    epochs,
):
    """Libera os blocos do topo para a base."""

    model.freeze_backbone()

    backbone = model.backbone

    if model.architecture in ("resnet18", "resnet18_medical"):

        stages = [
            backbone.layer4,
            backbone.layer3,
            backbone.layer2,
            backbone.layer1,
        ]

    elif model.architecture == "vit_b_16":

        stages = list(
            reversed(
                list(backbone.encoder.layers)
            )
        )

    elif model.architecture == "dinov2_vits14":

        stages = list(
            reversed(
                list(backbone.blocks)
            )
        )

    else:
        raise ValueError(
            "Arquitetura sem estrategia gradual."
        )

    progress = epoch / max(1, epochs - 1)

    if progress >= 0.75:

        model.unfreeze_backbone()
        return

    if progress < 0.25:
        return

    if progress < 0.50:

        amount = max(
            1,
            math.ceil(len(stages) * 0.25),
        )

    else:

        amount = max(
            1,
            math.ceil(len(stages) * 0.50),
        )

    for stage in stages[:amount]:

        stage.requires_grad_(True)
        stage.train()


from .mixup import mixup_batch


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler,
    mixed_precision=True,
    mixup_rng=None,
):

    total_loss = 0.0
    total_samples = 0
    optimizer_steps = 0
    skipped_steps = 0

    use_amp = (
        mixed_precision
        and device.type == "cuda"
    )

    for batch in tqdm(
        loader,
        desc="Treino",
        leave=False,
    ):

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        targets = batch["target"].to(
            device,
            non_blocking=True,
        )

        if mixup_rng is not None:
            images, targets = mixup_batch(
                images,
                targets,
                rng=mixup_rng,
                alpha=0.2,
                probability=0.5,
            )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):

            predictions = model(images)

            loss = criterion(
                predictions.float(),
                targets.float(),
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Perda nao finita detectada."
            )

        scaler.scale(loss).backward()

        previous_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        current_scale = scaler.get_scale()

        if current_scale < previous_scale:
            skipped_steps += 1
        else:
            optimizer_steps += 1

        batch_size = targets.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Treino vazio.")

    return (
        total_loss / total_samples,
        optimizer_steps,
        skipped_steps,
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
):

    model.eval()

    absolute_error = 0.0
    squared_error = 0.0
    total_samples = 0

    for batch in loader:

        images = batch["image"].to(device)
        targets = batch["target"].to(device)

        predictions = model(images).float()

        errors = predictions - targets

        if not torch.isfinite(errors).all():
            raise RuntimeError(
                "Previsoes nao finitas."
            )

        absolute_error += (
            errors.abs().sum().item()
        )

        squared_error += (
            errors.square().sum().item()
        )

        total_samples += targets.numel()

    if total_samples == 0:
        raise ValueError("Desenvolvimento vazio.")

    return {
        "mae": absolute_error / total_samples,
        "rmse": math.sqrt(
            squared_error / total_samples
        ),
        "n_samples": total_samples,
    }


def fit(
    model,
    train_loader,
    dev_loader,
    device,
    output_dir,
    config_id,
    seed,
    strategy="frozen",
    epochs=20,
    lr_head=1e-3,
    lr_backbone=1e-5,
    weight_decay=1e-4,
    mixed_precision=True,
    warmup_epochs=2,
):

    """Treina com selecao por MAE ou epocas fixas."""

    fixed_epochs = dev_loader is None

    checkpoint_selection = (
        "last_epoch"
        if fixed_epochs
        else "best_dev_mae"
    )

    if epochs < 1:
        raise ValueError("Numero de epocas invalido.")

    if strategy not in (
        "frozen",
        "ft_constant",
        "ft_scheduler",
        "ft_gradual",
    ):
        raise ValueError("Estrategia invalida.")

    if strategy == "ft_gradual" and epochs < 4:
        raise ValueError(
            "Descongelamento gradual exige "
            "pelo menos quatro epocas."
        )

    device = torch.device(device)

    output_dir = (
        Path(output_dir)
        / config_id
        / f"seed_{seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = model.to(device)
    # Inicializacao baseada exclusivamente
    # nos rotulos do conjunto de treinamento.

    target_mean = float(
        train_loader.dataset.df["bone_age"].mean()
    )

    initialize_regression_head(
        model,
        target_mean,
    )

    if strategy in ("frozen", "ft_gradual"):
        model.freeze_backbone()
    else:
        model.unfreeze_backbone()

    optimizer = build_optimizer(
        model,
        lr_head=lr_head,
        lr_backbone=lr_backbone,
        weight_decay=weight_decay,
    )

    scheduler = build_scheduler(
        optimizer,
        strategy,
        epochs,
        warmup_epochs,
    )

    criterion = nn.L1Loss()

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0,
        enabled=(
            mixed_precision
            and device.type == "cuda"
        ),
    )

    history = []

    best_mae = None if fixed_epochs else float("inf")
    best_epoch = None

    checkpoint_path = (
        output_dir / (
            "last_model.pt"
            if fixed_epochs
            else "best_model.pt"
        )
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(
            device
        )

    start_time = time.perf_counter()

    for epoch in range(epochs):

        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)

        epoch_start = time.perf_counter()

        model.train()

        if strategy == "ft_gradual":

            configure_gradual_unfreezing(
                model,
                epoch,
                epochs,
            )

        mixup_rng = None

        if config_id.endswith("_aug_alt"):
            import numpy as np

            mixup_rng = np.random.default_rng(
                np.random.SeedSequence([
                    int(seed),
                    int(epoch),
                    20261207,
                ])
            )

        train_mae, optimizer_steps, skipped_steps = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            mixed_precision=mixed_precision,
            mixup_rng=mixup_rng,
        )

        if optimizer_steps == 0:
            raise RuntimeError(
                f"Nenhuma atualizacao na epoca {epoch + 1}."
            )

        metrics = (
            {"mae": None, "rmse": None}
            if fixed_epochs
            else evaluate(model, dev_loader, device)
        )

        record = {
            "epoch": epoch + 1,
            "train_mae": train_mae,
            "optimizer_steps": optimizer_steps,
            "skipped_steps": skipped_steps,
            "amp_scale": scaler.get_scale(),
            "dev_mae": metrics["mae"],
            "dev_rmse": metrics["rmse"],
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
            "parameters": count_parameters(model),
            "duration_seconds": (
                time.perf_counter() - epoch_start
            ),
        }

        history.append(record)

        should_save = (
            epoch == epochs - 1
            if fixed_epochs
            else metrics["mae"] < best_mae
        )

        if should_save:

            best_mae = metrics["mae"]
            best_epoch = epoch + 1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": model.architecture,
                    "weights_id": model.weights_id,
                    "preprocessing": model.preprocessing,
                    "config_id": config_id,
                    "seed": seed,
                    "strategy": strategy,
                    "epoch": best_epoch,
                    "dev_mae": best_mae,
                    "checkpoint_selection": checkpoint_selection,
                },
                checkpoint_path,
            )

        message = (
            f"Epoca {epoch + 1}/{epochs} | "
            f"Treino MAE: {train_mae:.4f}"
        )

        if not fixed_epochs:
            message += f" | Dev MAE: {metrics['mae']:.4f}"

        print(message)

        print(
            f"Optimizer steps: {optimizer_steps} | "
            f"Skipped steps: {skipped_steps} | "
            f"AMP scale: {scaler.get_scale()}"
        )

        if scheduler is not None and optimizer_steps > 0:
            scheduler.step()

        with open(
            output_dir / "history.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                history,
                file,
                indent=2,
            )

    if sum(r["optimizer_steps"] for r in history) == 0:
        raise RuntimeError(
            "Nenhuma atualizacao do otimizador realizada."
        )

    summary = {
        "config_id": config_id,
        "seed": seed,
        "architecture": model.architecture,
        "weights_id": model.weights_id,
        "strategy": strategy,
        "preprocessing": model.preprocessing,
        "epochs": epochs,
        "lr_head": lr_head,
        "lr_backbone": lr_backbone,
        "weight_decay": weight_decay,
        "mixed_precision": mixed_precision,
        "amp_initial_scale": 1024.0,
        "optimizer_steps_total": sum(
            r["optimizer_steps"] for r in history
        ),
        "skipped_steps_total": sum(
            r["skipped_steps"] for r in history
        ),
        "warmup_epochs": warmup_epochs,
        "optimizer": "AdamW",
        "loss": "L1Loss",
        "best_epoch": best_epoch,
        "selected_epoch": best_epoch,
        "checkpoint_selection": checkpoint_selection,
        "phase": "refit" if fixed_epochs else "development",
        "best_dev_mae": best_mae,
        "train_images": len(train_loader.dataset),
        "dev_images": (
            0 if fixed_epochs else len(dev_loader.dataset)
        ),
        "batch_size": train_loader.batch_size,
        "duration_seconds": (
            time.perf_counter() - start_time
        ),
        "device": str(device),
        "environment": get_environment(),
        "checkpoint": str(checkpoint_path),
        "head_initialization": "training_target_mean",
        "training_target_mean": target_mean,
    }

    if device.type == "cuda":

        summary["peak_gpu_memory_gb"] = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return summary