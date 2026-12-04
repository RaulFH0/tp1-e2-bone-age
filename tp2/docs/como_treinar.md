# Onde e como o Felipe treina (TP2)

Não treinar no PC, salvo GPU local. O enunciado exige o **conjunto oficial completo**.

## Ambiente

Combinar **um** com o Raul: Google Colab GPU ou Kaggle Notebook GPU. O professor recomenda Kaggle (dados sem baixar ~9 GB). A equipe usou Colab no TP1.

1. Conta no Kaggle, aceitar os termos de `kmader/rsna-bone-age`.
2. No Colab: `kagglehub` / `kaggle.json` fora do Git, como no TP1.
3. No Kaggle: *Add Input* → dataset `rsna-bone-age` (versão 2, a mesma do TP1, mas **todas** as imagens de treino, não os 4.000).

## O que esperar do Raul

- notebook ou script de treino da configuração de referência;
- nome do modelo para o `config_id` (ex.: `resnet50_ft`);
- caminho do checkpoint `.pth` se ele já tiver o `noaug`.

O aumento entra **só no Dataset de treino**, chamando `tp2.src.augmentation.augment_image` com `aug_main` ou `aug_alt`. Validação e teste: `noaug`.

## Três corridas, mesma divisão e semente

| config_id | policy |
|---|---|
| `{modelo}_noaug` | `noaug` |
| `{modelo}_aug_main` | `aug_main` |
| `{modelo}_aug_alt` | `aug_alt` |

Exportar `image_id,config_id,seed,predicted_age_months` com `tp2.src.export_predictions`.

Mapas de explicabilidade só depois desses CSVs. IDs: `python tp2/src/select_xai_cases.py --predictions ... --labels ...`.
