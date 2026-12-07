# Ablacao das politicas de aumento de dados

## Protocolo experimental

A ablacao utilizou o ViT-B/16 com fine-tuning completo,
scheduler cosseno com warmup, resolucao de 224 x 224,
batch size 16 e cinco epocas.

Foram mantidas as sementes 42, 123 e 2026, o treinamento
interno de 11.350 imagens e o desenvolvimento de 1.261 imagens.

As politicas comparadas foram:

- noaug: sem aumento de dados;
- aug_main: politica principal de aumento;
- aug_alt: politica alternativa, incluindo Mixup.

A referencia aug_main foi recuperada dos experimentos
anteriores, com correspondencia exata das previsoes.

## Resultados no desenvolvimento

| Politica | MAE medio | Desvio padrao | RMSE medio | Bias medio |
|---|---:|---:|---:|---:|
| noaug | 11.3203 | 0.0286 | 14.3243 | 0.4685 |
| aug_main | 11.3893 | 0.0038 | 14.4140 | 0.6554 |
| aug_alt | 12.0896 | 0.0463 | 15.3217 | 0.2894 |

Todas as metricas de erro sao expressas em meses.

## Interpretacao

A ausencia de aumento apresentou o menor MAE nas tres
sementes avaliadas. A politica principal apresentou
MAE medio apenas 0.0690 mes superior, mas menor
variabilidade entre as sementes.

A politica alternativa apresentou MAE aproximadamente
6.80% superior ao treinamento sem aumento.

Os resultados indicam que as politicas de aumento
avaliadas nao melhoraram o MAE neste protocolo.
Entretanto, a pequena diferenca entre noaug e aug_main
nao permite afirmar superioridade estatistica sem
analise inferencial apropriada.

Nao e possivel atribuir isoladamente ao Mixup o
desempenho inferior da politica alternativa, pois
outros componentes da politica tambem diferem.

## Relacao com a avaliacao oficial

Esta ablacao complementar foi conduzida exclusivamente
no conjunto de desenvolvimento interno.

As 30 execucoes da avaliacao oficial permanecem
inalteradas. O ViT-B/16 com scheduler e aug_main
apresentou MAE oficial de 11.5485 +/- 0.2219 meses.

Nao foram realizadas novas avaliacoes oficiais para
noaug e aug_alt.

## Reprodutibilidade

- Sementes: 42, 123 e 2026.
- Hardware: duas GPUs Tesla T4.
- Novos treinamentos: 6.
- Experimentos comparados: 9.
- Previsoes validadas: 11.349.
- Tempo da fila paralela: 42.42 minutos.
- Falhas: 0.
- Testes automatizados: 23 aprovados.

## Artefatos

Os resultados estao disponiveis em:

- tp2/results/augmentation/predictions_augmentation_dev.csv
- tp2/results/augmentation/metrics_augmentation_by_seed.csv
- tp2/results/augmentation/ranking_augmentation.csv
- tp2/results/augmentation/checkpoint_inventory_sha256.csv

Os seis checkpoints adicionais foram preservados em
arquivos ZIP separados por politica, com verificacao
de integridade e registro SHA-256.
