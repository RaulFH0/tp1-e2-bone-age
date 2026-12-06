"""Utilitarios de reprodutibilidade dos experimentos do TP2."""

import os
import random
import platform

import numpy as np
import torch


SEEDS = (42, 123, 2026)


def set_seed(seed: int) -> None:
    """Configura as sementes dos geradores aleatorios."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.use_deterministic_algorithms(
        True,
        warn_only=False
    )


def seed_worker(worker_id: int) -> None:
    """Configura a semente de cada worker do DataLoader."""

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Cria um gerador reproduzivel para o DataLoader."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator


def get_environment() -> dict:
    """Registra o ambiente computacional utilizado."""

    gpu_names = [
        torch.cuda.get_device_name(i)
        for i in range(torch.cuda.device_count())
    ]

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": gpu_names,
        "cpu_count": os.cpu_count(),
    }
