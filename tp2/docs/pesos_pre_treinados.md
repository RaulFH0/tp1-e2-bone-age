# Pesos pre-treinados - TP2

## Objetivo

Investigar a contribuicao da transferencia de aprendizado
de dominios gerais e medicos para a estimativa da idade ossea.

## Modelos gerais implementados

| Modelo | Origem dos pesos |
|---|---|
| ResNet-18 | ImageNet IMAGENET1K_V1 |
| ViT-B/16 | ImageNet IMAGENET1K_V1 |
| DINOv2 ViT-S/14 | LVD-142M |

Os tres modelos passaram por testes funcionais de
carregamento, propagacao e retropropagacao.

## Candidatos medicos

### RadiologyNET

Arquitetura candidata: ResNet-18.

Vantagem: permite comparar a mesma arquitetura
com diferentes origens de pre-treinamento.

Referencia:
https://www.nature.com/articles/s41598-025-05009-w

Status: candidato em investigacao.
Checkpoint e procedencia ainda nao validados.

### TorchXRayVision

Arquitetura candidata: ResNet-50.
Checkpoint: resnet50-res512-all.

Dominio: radiografias de torax.

Referencias:
https://github.com/mlmed/torchxrayvision
https://huggingface.co/torchxrayvision/resnet50-res512-all

Status: alternativa em investigacao.

### RadImageNet

Arquitetura candidata: ResNet-50.

Dominio: tomografia, ressonancia e ultrassom.

Referencia:
https://github.com/BMEII-AI/RadImageNet

DOI: 10.1148/ryai.210315

Status: alternativa em investigacao.

## Controle de contaminacao experimental

Nao utilizar checkpoints previamente ajustados
sobre o conjunto de avaliacao final do RSNA Bone Age.

Antes da incorporacao de um checkpoint medico:

1. Identificar a fonte original.
2. Identificar os dados de pre-treinamento.
3. Verificar possivel sobreposicao com RSNA Bone Age.
4. Registrar versao e hash dos pesos.
5. Verificar licenca de utilizacao.
6. Validar arquitetura e normalizacao.
7. Executar teste funcional.

A ausencia de sobreposicao ainda nao foi comprovada
para os candidatos investigados.

## Situacao experimental

Nenhum modelo medico foi treinado ou avaliado nesta etapa.
