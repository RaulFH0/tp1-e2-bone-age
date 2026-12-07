# Reprodução dos experimentos de modelos profundos — TP2

## Notebook principal

`tp2/notebooks/TP2_modelos_finetuning.ipynb`

O notebook disponibiliza dois modos de utilização:

- Consulta dos resultados científicos publicados.
- Reprodução dos treinamentos e da avaliação oficial.

Por padrão, os treinamentos estão desativados.

## Ambiente computacional utilizado

- Kaggle Notebooks.
- Duas GPUs NVIDIA Tesla T4.
- Python 3.13.16.
- PyTorch 2.11.0+cu130.
- Torchvision 0.26.0+cu130.
- CUDA 13.0.
- Precisão mista FP16.

As versões das dependências estão registradas em
`tp2/requirements-modelos.txt`.

## Reprodução

1. Abra o notebook no Kaggle.
2. Configure o acelerador GPU T4 x2.
3. Habilite a conexão com a internet.
4. Adicione o dataset `kmader/rsna-bone-age`.
5. Configure os pesos médicos RadiologyNET conforme
   `tp2/docs/pesos_pre_treinados.md`.
6. Ative `RUN_DEVELOPMENT` para reproduzir o desenvolvimento.
7. Ative `RUN_REFIT` para reproduzir o retreinamento final
   e a avaliação oficial.
8. Execute as células na ordem apresentada.

O notebook utiliza uma referência fixa do código versionado,
evitando alterações inesperadas durante a reprodução.

## Protocolo

- Desenvolvimento: 11.350 imagens de treino e 1.261 de desenvolvimento.
- Retreinamento: 12.611 imagens oficiais de treinamento.
- Avaliação final: 1.425 imagens da validação oficial RSNA.
- Sementes: 42, 123 e 2026.
- Cinco épocas por configuração.
- Dez configurações experimentais.

A seleção de hiperparâmetros utiliza exclusivamente o
desenvolvimento interno. A avaliação oficial não participa
da seleção de checkpoints.

## Resultados e artefatos

Os resultados do desenvolvimento estão em:

`tp2/results/development/`

Os resultados finais serão disponibilizados separadamente.

Cada arquivo de previsões utiliza o formato:

    image_id,config_id,seed,predicted_age_months

Os checkpoints não são armazenados diretamente no GitHub
devido ao tamanho dos arquivos.

## Testes automatizados

Para verificar os artefatos científicos sem utilizar GPU:

    python -m pip install pytest numpy pandas PyYAML
    python -m pytest tp2/tests/test_modelos.py -v

Foram aprovados cinco testes automatizados de integridade.

## Retomada de experimentos

O gerenciador de filas identifica experimentos concluídos
e evita sua repetição.

Execuções interrompidas são preservadas e reiniciadas.
Não há retomada automática a partir da última época.

Os arquivos em /kaggle/working são temporários.
Preserve os resultados e checkpoints antes de encerrar
a sessão do Kaggle.

## Limitações

A independência por paciente não foi confirmada.
A ausência absoluta de sobreposição com todos os dados
de pré-treinamento não foi demonstrada.

O protocolo completo e os resultados experimentais
estão documentados em `tp2/docs/experimentos_modelos.md`.

## Disponibiliza??o dos checkpoints finais

Os 30 checkpoints dos modelos retreinados nas 12.611 imagens
do conjunto oficial de treinamento est?o dispon?veis para download
no Google Drive:

[Download dos checkpoints finais](https://drive.google.com/drive/folders/1aEJV8pWROELi5pY6ZtOhqfRPbtCrIyEe?usp=sharing)

| Arquivo | Checkpoints |
| --- | ---: |
| tp2_final_vit_b_16.zip | 12 |
| tp2_final_dinov2_vits14.zip | 6 |
| tp2_final_resnet18_imagenet.zip | 6 |
| tp2_final_resnet18_medical.zip | 6 |
| Total | 30 |

Os checkpoints correspondem a dez configura??es experimentais,
com as sementes 42, 123 e 2026.

Os invent?rios de integridade est?o dispon?veis no reposit?rio:

- `tp2/results/checkpoints/checkpoint_inventory_sha256.csv`
- `tp2/results/checkpoints/backup_manifest.csv`

Os pesos permitem a reutiliza??o dos modelos treinados para
infer?ncia e reprodu??o dos resultados, sem a necessidade
de repetir o treinamento.

Os arquivos de desenvolvimento utilizados na explicabilidade
n?o devem ser confundidos com os checkpoints do retreinamento final.
