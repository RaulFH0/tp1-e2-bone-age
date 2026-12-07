# Seções de Felipe (fechamento TP2)

## Ablação de aumento (dev_internal, ViT scheduler)

Fonte: `tp2/docs/ablacao_augmentation.md` (Raul, PR #16 → `tp2`).

| Política | MAE (meses) |
|---|---|
| noaug | **11,3203 ± 0,0286** |
| aug_main | 11,3893 ± 0,0038 |
| aug_alt | 12,0896 ± 0,0463 |

Interpretação: aumento **não** melhorou o MAE neste protocolo; noaug ligeiramente melhor; aug_alt ~6,8% pior que noaug. Sem afirmar superioridade sem teste pareado. Oficial continua com aug_main (11,5485 ± 0,2219).

## Explicabilidade

- ViT: `docs/figuras/xai/tp2_xai_grade.png`
- ResNet FT vs frozen + sanity cabeça/backbone: `docs/figuras/xai/tp2_xai_resnet_ft_vs_frozen.png`
