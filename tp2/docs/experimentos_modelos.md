# TP2 — Experimentos de modelos profundos

## Protocolo experimental

O conjunto oficial de treinamento da RSNA contém 12.611
radiografias. Para o desenvolvimento dos modelos, foi utilizada
uma divisão fixa de 11.350 imagens para treinamento e 1.261
para desenvolvimento, compartilhada por todas as configurações.

A validação oficial, composta por 1.425 radiografias, foi
reservada exclusivamente para a avaliação final.

A ausência de sobreposição entre os conjuntos por ID de imagem
foi verificada. A independência por paciente não foi confirmada.

## Configurações experimentais

- ResNet-18 com pesos ImageNet.
- ViT-B/16 com pesos ImageNet.
- DINOv2 ViT-S/14.
- ResNet-18 com pesos médicos RadiologyNET.

Foram comparados extratores congelados com cabeça linear
de regressão e modelos submetidos a ajuste fino.

## Hiperparâmetros

| Parâmetro | Valor |
|---|---|
| Resolução | 224 x 224 |
| Sementes | 42, 123, 2026 |
| Épocas | 5 |
| Batch size | 16 |
| Otimizador | AdamW |
| Função de perda | L1Loss |
| LR da cabeça | 0.001 |
| LR do backbone | 0.00001 |
| Weight decay | 0.0001 |
| Precisão mista | FP16 |
| Augmentation | aug_main |

O pré-processamento preserva a proporção anatômica das
radiografias por meio de redimensionamento bicúbico e
preenchimento das bordas.

## Resultados de desenvolvimento

Os resultados abaixo correspondem à média e ao desvio padrão
amostral do MAE em meses, obtidos com três sementes.

| Arquitetura | Estratégia | MAE médio | Desvio padrão |
|---|---|---:|---:|
| ViT-B/16 | Scheduler | 11.3893 | 0.0038 |
| ViT-B/16 | LR constante | 11.6774 | 0.4206 |
| ResNet-18 | LR constante | 11.8571 | 0.0481 |
| ViT-B/16 | Gradual | 12.6017 | 0.2513 |
| RadiologyNET | LR constante | 16.6080 | 0.1685 |
| DINOv2 | LR constante | 18.1838 | 9.7046 |
| DINOv2 | Frozen | 20.8256 | 0.0670 |
| ViT-B/16 | Frozen | 22.2718 | 0.0404 |
| ResNet-18 | Frozen | 26.4040 | 0.0299 |
| RadiologyNET | Frozen | 32.0159 | 0.0801 |

Foram concluídos 30 treinamentos distintos, distribuídos
em dez configurações, produzindo 37.830 previsões válidas
no conjunto de desenvolvimento.

## Ablação das estratégias de fine-tuning

A arquitetura ViT-B/16 foi selecionada para a ablação por
apresentar o menor MAE médio entre as configurações iniciais.

| Estratégia | MAE médio | Desvio padrão | RMSE médio | Tempo médio (min) |
|---|---:|---:|---:|---:|
| Scheduler | 11.3893 | 0.0038 | 14.4140 | 13.3059 |
| LR constante | 11.6774 | 0.4206 | 14.7712 | 13.5242 |
| Gradual | 12.6017 | 0.2513 | 16.0226 | 11.8679 |

A estratégia com scheduler apresentou o menor MAE médio e
a menor variabilidade entre as três sementes avaliadas.

Esses resultados são descritivos e não demonstram, isoladamente,
significância estatística.

## Instabilidade do DINOv2

Durante o ajuste fino com taxa constante, o DINOv2 apresentou
MAEs de 29.3837, 12.2681 e 12.8995 meses para as sementes
42, 123 e 2026, respectivamente.

Todas as sementes foram mantidas na análise, evitando a seleção
retrospectiva de execuções favoráveis. A causa da instabilidade
ainda não foi determinada.

## Custos computacionais e otimização

Os experimentos foram executados no Kaggle utilizando duas
GPUs Tesla T4, PyTorch 2.11.0 com CUDA 13.0 e precisão mista.

Foi implementado um cache sem perdas das imagens redimensionadas,
preservando a aplicação do aumento de dados a cada época.

O teste de equivalência produziu 576 comparações aprovadas.
No benchmark de 256 imagens, o tempo de carregamento passou
de 14.93 segundos para 1.61 segundo, representando aceleração
de aproximadamente 9.29 vezes.

O ganho refere-se ao carregamento das imagens, não ao
treinamento completo.

A fila automática permitiu distribuir experimentos independentes
entre as duas GPUs, registrando configurações, métricas,
checkpoints e logs individuais.

## Seleção e retreinamento final

O ViT-B/16 com scheduler foi selecionado como configuração
principal exclusivamente pelos resultados de desenvolvimento.

Para a comparação final, as dez configurações foram definidas
previamente para retreinamento nas 12.611 imagens oficiais,
com cinco épocas fixas e três sementes por configuração.

Os checkpoints finais correspondem à última época, sem seleção
baseada no desempenho da validação oficial.

## Avaliação oficial

Em execução. Os resultados serão adicionados após a conclusão
dos experimentos e a validação das previsões exportadas.

## Observacao de reproducibilidade

A primeira semente da ResNet-18 congelada foi executada
sem cache e com dois workers. As execucoes seguintes
utilizaram cache e um worker por processo de treinamento.

O cache foi validado por equivalencia exata dos tensores
em 576 comparacoes. A mudanca foi computacional, mantendo
a politica de aumento de dados e os hiperparametros.

O arquivo configs/modelos.yaml documenta o protocolo
experimental consolidado. Os arquivos configuration.json
registram os parametros efetivos de cada execucao.


## Resultados da avaliacao oficial

Foram executados 30 retreinamentos finais, correspondentes a
10 configuracoes experimentais e tres sementes (42, 123 e 2026).
Os modelos foram retreinados nas 12.611 imagens oficiais de treino
e avaliados nas 1.425 imagens da validacao oficial do RSNA.

As configuracoes foram definidas previamente no desenvolvimento.
O conjunto de avaliacao final nao foi utilizado para ajustar
hiperparametros ou selecionar checkpoints.

### Resultados por configuracao

| Configuracao | MAE medio (meses) | DP (meses) | Sementes |
|---|---:|---:|---:|
| vit_b_16_ft_scheduler_224_aug_main | 11.5485 | 0.2219 | 3 |
| resnet18_ft_constant_224_aug_main | 11.8349 | 0.2042 | 3 |
| vit_b_16_ft_constant_224_aug_main | 12.1776 | 0.9372 | 3 |
| dinov2_vits14_ft_constant_224_aug_main | 12.3781 | 0.7156 | 3 |
| vit_b_16_ft_gradual_224_aug_main | 12.9036 | 0.2148 | 3 |
| resnet18_medical_ft_constant_224_aug_main | 16.2537 | 0.1554 | 3 |
| dinov2_vits14_frozen_224_aug_main | 20.1307 | 0.1375 | 3 |
| vit_b_16_frozen_224_aug_main | 23.0854 | 0.0134 | 3 |
| resnet18_frozen_224_aug_main | 26.7660 | 0.1653 | 3 |
| resnet18_medical_frozen_224_aug_main | 32.6667 | 0.0813 | 3 |

### Analise dos resultados

O ViT-B/16 com scheduler apresentou o menor MAE medio,
de 11.5485 meses, com desvio padrao de
0.2219 meses entre as tres sementes.
A configuracao tambem havia obtido o melhor resultado
no conjunto de desenvolvimento interno.

Em relacao ao baseline HOG + Gradient Boosting, com MAE de
20.2915 meses, a reducao descritiva do erro foi
de 43.09%. Em relacao ao baseline da media
do treinamento, a reducao foi de 66.02%.
Essas diferencas nao implicam significancia estatistica
sem a realizacao dos testes pareados correspondentes.

O ajuste fino apresentou menor MAE medio do que o extrator
congelado em todas as variantes de arquitetura avaliadas.
O pre-treinamento medico RadiologyNET nao superou os pesos
ImageNet da ResNet-18 nas configuracoes comparaveis.
Essa observacao e especifica ao protocolo executado e nao
constitui uma conclusao geral sobre pre-treinamento medico.

### Custo computacional da avaliacao final

- Ambiente: Kaggle, Linux, Python 3.13.16.
- PyTorch: 2.11.0+cu130.
- CUDA: 13.0.
- Hardware: duas GPUs Tesla T4.
- Resolucao: 224 x 224 pixels.
- Batch size: 16.
- Epocas por treinamento: 5.
- Otimizador: AdamW.
- Funcao de perda: L1Loss.
- Precisao mista: habilitada.
- Tempo de parede da fila final: 165,90 minutos.
- Treinamentos concluidos: 30.
- Falhas na execucao final: 0.

O tempo informado corresponde a fila final concluida.
Nao inclui preparacao dos dados, cache ou tentativas
anteriores interrompidas.

### Integridade dos resultados

- Previsoes finais: 42.750.
- Imagens unicas: 1.425.
- Configuracoes: 10.
- Sementes por configuracao: 3.
- Duplicatas: 0.
- Valores nao finitos: 0.

Arquivos publicados em `tp2/results/final/`:

- `predictions_final.csv`
- `metrics_by_seed.csv`
- `ranking.csv`

Commit de publicacao dos resultados: `689ffb6`.

### Limitacoes

A ausencia de identificadores de pacientes impede confirmar
a independencia dos conjuntos em nivel de paciente.
Foi verificada a separacao por identificador de imagem.
O conjunto oficial de teste com 200 imagens nao foi utilizado
para calculo de metricas devido a indisponibilidade dos rotulos.
A ausencia absoluta de sobreposicao entre os dados do desafio
e todos os conjuntos de pre-treinamento nao foi comprovada.
Os resultados correspondem ao protocolo de cinco epocas e
nao demonstram necessariamente convergencia completa.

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
