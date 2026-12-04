"""Arquiteturas pre-treinadas para regressao de idade ossea."""

import torch
from torch import nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
    vit_b_16,
    ViT_B_16_Weights,
)


class BoneAgeRegressor(nn.Module):
    """Extrator de caracteristicas com cabeca linear."""

    def __init__(
        self,
        backbone,
        feature_dim,
        architecture,
        weights_id,
        preprocessing,
    ):
        super().__init__()

        self.backbone = backbone
        self.head = nn.Linear(feature_dim, 1)

        self.architecture = architecture
        self.weights_id = weights_id
        self.preprocessing = preprocessing

        self.backbone_frozen = False

    def forward(self, images):

        features = self.backbone(images)

        predictions = self.head(features)

        return predictions.squeeze(-1)

    def freeze_backbone(self):

        self.backbone_frozen = True

        self.backbone.requires_grad_(False)
        self.head.requires_grad_(True)

        self.backbone.eval()

    def unfreeze_backbone(self):

        self.backbone_frozen = False

        self.backbone.requires_grad_(True)
        self.backbone.train(self.training)

    def train(self, mode=True):

        super().train(mode)

        # Evita atualizar BatchNorm e Dropout
        # quando o extrator estiver congelado.
        if self.backbone_frozen:
            self.backbone.eval()

        return self


def build_model(
    architecture,
    strategy="frozen",
    image_size=224,
):

    """Constroi um modelo com pesos pre-treinados."""

    if architecture == "resnet18":

        weights = ResNet18_Weights.IMAGENET1K_V1

        backbone = resnet18(weights=weights)

        feature_dim = backbone.fc.in_features

        backbone.fc = nn.Identity()

        weights_id = "ResNet18_Weights.IMAGENET1K_V1"

        preprocessing = {
            "mean": list(weights.transforms().mean),
            "std": list(weights.transforms().std),
            "image_size": image_size,
        }

    elif architecture == "vit_b_16":

        if image_size != 224:
            raise ValueError(
                "ViT-B/16 requer 224 nesta implementacao."
            )

        weights = ViT_B_16_Weights.IMAGENET1K_V1

        backbone = vit_b_16(weights=weights)

        feature_dim = backbone.heads.head.in_features

        backbone.heads = nn.Identity()

        weights_id = "ViT_B_16_Weights.IMAGENET1K_V1"

        preprocessing = {
            "mean": list(weights.transforms().mean),
            "std": list(weights.transforms().std),
            "image_size": image_size,
        }

    elif architecture == "dinov2_vits14":

        import timm

        if image_size % 14 != 0:
            raise ValueError(
                "A resolucao deve ser divisivel por 14."
            )

        weights_id = "vit_small_patch14_dinov2.lvd142m"

        backbone = timm.create_model(
            weights_id,
            pretrained=True,
            num_classes=0,
            img_size=image_size,
        )

        feature_dim = backbone.num_features

        data_config = timm.data.resolve_model_data_config(
            backbone
        )

        preprocessing = {
            "mean": list(data_config["mean"]),
            "std": list(data_config["std"]),
            "image_size": image_size,
        }

    else:

        raise ValueError(
            f"Arquitetura desconhecida: {architecture}"
        )

    model = BoneAgeRegressor(
        backbone=backbone,
        feature_dim=feature_dim,
        architecture=architecture,
        weights_id=weights_id,
        preprocessing=preprocessing,
    )

    if strategy == "frozen":

        model.freeze_backbone()

    elif strategy in (
        "ft_constant",
        "ft_scheduler",
    ):

        model.unfreeze_backbone()

    elif strategy == "ft_gradual":

        # O treinamento controlara o descongelamento.
        model.freeze_backbone()

    else:

        raise ValueError(
            f"Estrategia desconhecida: {strategy}"
        )

    return model


def count_parameters(model):

    """Retorna a quantidade de parametros do modelo."""

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }

def initialize_regression_head(
    model,
    target_mean,
):
    """Inicializa a regressao na media dos rotulos de treino."""

    target_mean = float(target_mean)

    if not torch.isfinite(
        torch.tensor(target_mean)
    ):
        raise ValueError(
            "Media dos rotulos invalida."
        )

    if target_mean < 0:
        raise ValueError(
            "Media de idade negativa."
        )

    with torch.no_grad():

        nn.init.normal_(
            model.head.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.constant_(
            model.head.bias,
            target_mean,
        )