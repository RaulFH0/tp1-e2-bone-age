"""Carregamento das radiografias para os modelos do TP2."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .reproducibility import seed_worker, make_generator
from .augmentation_adapter import FelipeAugmentation
from .image_cache import load_cached_image



class LetterboxResize:
    """Redimensiona preservando a proporcao anatomica."""

    def __init__(self, size):
        self.size = int(size)

    def __call__(self, image):

        width, height = image.size

        scale = self.size / max(width, height)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        image = image.resize(
            (new_width, new_height),
            resample=Image.Resampling.BICUBIC,
        )

        left = (self.size - new_width) // 2
        top = (self.size - new_height) // 2

        right = self.size - new_width - left
        bottom = self.size - new_height - top

        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=0,
        )


def build_transforms(
    preprocessing,
    training=False,
    augmentation=None,
):
    """Cria as transformacoes de entrada."""

    if augmentation is not None and not training:
        raise ValueError(
            "Augmentation permitido apenas no treino."
        )

    image_size = preprocessing["image_size"]

    operations = [
        LetterboxResize(image_size)
    ]

    contextual_augmentation = None

    if training and augmentation is not None:

        if isinstance(augmentation, FelipeAugmentation):
            contextual_augmentation = augmentation
        else:
            operations.append(augmentation)

    operations.extend([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=preprocessing["mean"],
            std=preprocessing["std"],
        ),
    ])

    pipeline = transforms.Compose(operations)
    pipeline.contextual_augmentation = contextual_augmentation

    return pipeline


class BoneAgeDataset(Dataset):
    """Dataset de regressao de idade ossea."""

    def __init__(
        self,
        manifest,
        image_root,
        transform,
        require_labels=True,
    ):

        self.manifest = Path(manifest)
        self.image_root = Path(image_root)
        self.transform = transform
        self.require_labels = require_labels

        self.df = pd.read_csv(
            self.manifest,
            dtype={
                "image_id": str,
                "image_path": str,
            },
        )

        self.validate_manifest()

    def resolve_path(self, image_path):

        path = Path(image_path)

        if path.is_absolute():
            return path

        return self.image_root / path

    def validate_manifest(self):

        required = {"image_id", "image_path"}

        if self.require_labels:
            required.add("bone_age")

        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(
                f"Colunas ausentes: {missing}"
            )

        if self.df.empty:
            raise ValueError("Manifesto vazio.")

        if self.df[list(required)].isna().any().any():
            raise ValueError("Valores ausentes no manifesto.")

        if self.df["image_id"].duplicated().any():
            raise ValueError("IDs duplicados no manifesto.")

        if self.df["image_id"].str.strip().eq("").any():
            raise ValueError("ID de imagem vazio.")

        if self.require_labels:

            ages = pd.to_numeric(
                self.df["bone_age"],
                errors="raise",
            )

            if not np.isfinite(ages).all():
                raise ValueError("Rotulos nao finitos.")

            if (ages < 0).any():
                raise ValueError("Idades negativas.")

            self.df["bone_age"] = ages

        missing_files = []

        for image_path in self.df["image_path"]:

            path = self.resolve_path(image_path)

            if not path.is_file():
                missing_files.append(str(path))

        if missing_files:
            raise FileNotFoundError(
                f"{len(missing_files)} imagens ausentes. "
                f"Exemplos: {missing_files[:5]}"
            )

    def set_epoch(self, epoch):

        contextual = getattr(
            self.transform,
            "contextual_augmentation",
            None,
        )

        if contextual is not None:
            contextual.set_epoch(epoch)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = self.resolve_path(row["image_path"])

        operations = getattr(
            self.transform,
            "transforms",
            None,
        )

        if (
            operations
            and isinstance(operations[0], LetterboxResize)
        ):

            image = load_cached_image(
                path,
                operations[0],
            )

            contextual = getattr(
                self.transform,
                "contextual_augmentation",
                None,
            )

            if contextual is not None:
                image = contextual(
                    image,
                    image_id=row["image_id"],
                )

            for operation in operations[1:]:
                image = operation(image)

        else:

            with Image.open(path) as source:
                image = source.convert("L").convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

        sample = {
            "image": image,
            "image_id": row["image_id"],
        }

        if self.require_labels:

            sample["target"] = torch.tensor(
                float(row["bone_age"]),
                dtype=torch.float32,
            )

        return sample


def build_dataloader(
    dataset,
    batch_size=16,
    training=False,
    seed=42,
    num_workers=2,
):

    """Cria um DataLoader com sementes controladas."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        drop_last=False,
    )


def validate_split_disjointness(*datasets):

    """Verifica sobreposicao de IDs entre conjuntos."""

    for i, first in enumerate(datasets):

        first_ids = set(first.df["image_id"])

        for second in datasets[i + 1:]:

            second_ids = set(second.df["image_id"])

            overlap = first_ids & second_ids

            if overlap:
                raise ValueError(
                    f"Sobreposicao de {len(overlap)} imagens."
                )

            if (
                "patient_id" in first.df.columns
                and "patient_id" in second.df.columns
                and first.df["patient_id"].notna().all()
                and second.df["patient_id"].notna().all()
            ):

                patients_first = set(
                    first.df["patient_id"].astype(str)
                )

                patients_second = set(
                    second.df["patient_id"].astype(str)
                )

                patients_overlap = (
                    patients_first & patients_second
                )

                if patients_overlap:
                    raise ValueError(
                        "Sobreposicao de pacientes."
                    )

    return True