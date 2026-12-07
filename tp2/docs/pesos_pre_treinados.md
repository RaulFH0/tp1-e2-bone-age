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

## Checkpoint RadiologyNET selecionado

Arquitetura: ResNet-18.

Fonte:
https://github.com/AIlab-RITEH/RadiologyNET-TL-models

### Arquivo original compactado

- Nome: radiologynet_resnet18.tar.gz
- Tamanho: 116.71 MiB
- SHA256:
  c8209161e349fcc2424b30e5d8e4036ce53afc7b2f1ad40caddaf505d7885a84

### Checkpoint extraido

- Nome: ResNet18.pth
- Tamanho: 128.25 MiB
- SHA256:
  ab87b770bd69b321f5fd4a7db9f4d032638e5391c493a20ee5c2931aa51f7bdb

### Backbone exportado

- Nome: radiologynet_resnet18_backbone.pt
- Tamanho: 42.71 MiB
- SHA256:
  b44d5b5613c828438c34d87a352fad80cc582dc62911d6e596a93d40ca2ce62c

### Adaptacao para regressao

- Remocao do prefixo model. dos parametros.
- Remocao do classificador original de 36 classes.
- Carregamento estrito dos parametros do backbone.
- Nova cabeca linear de 512 caracteristicas para uma saida.
- Inicializacao da regressao pela media dos rotulos de treino.
- Verificacao SHA256 antes do carregamento.
- Normalizacao explicita obrigatoria.

### Limitacoes

A procedencia documentada e a estrutura do checkpoint
sao consistentes com o pre-treinamento RadiologyNET.

A ausencia absoluta de sobreposicao de imagens nao
foi comprovada.

A normalizacao original foi confirmada no codigo dos autores.

Nenhum resultado cientifico foi produzido com este modelo.


## Normalizacao RadiologyNET confirmada

Repositorio de referencia:
https://github.com/AIlab-RITEH/RadiologyNET-TL-models

Commit consultado: 675e2d6.

Arquivos de referencia:

- pretraining/Utils/dataloader.py: linhas 223-226.
- pretraining/Utils/models.py: linhas 619-626.
- datasets/RSNA_PBA/Utils/models.py: linhas 291-298.

Pre-processamento:

- Conversao dos pixels para float32.
- Escalonamento dos pixels por 255.
- Replicacao da escala de cinza em tres canais.
- Media: [0.485, 0.456, 0.406].
- Desvio-padrao: [0.229, 0.224, 0.225].

A normalizacao coincide com a utilizada pelos pesos
ImageNet da ResNet-18, favorecendo uma comparacao
controlada entre as origens de pre-treinamento.

A resolucao de 224 pixels e o letterbox pertencem
ao protocolo experimental do TP2.

A resolucao original de pre-treinamento nao foi
confirmada nesta auditoria.

### Restauracao do backbone RadiologyNET

O checkpoint original foi recuperado com verificacao SHA256.

O backbone reconstruido apresentou o SHA256:
852a0f45a7125d353bbad3d733ad17476d234a3b5e3f3133983ca589e534bf97

A igualdade dos 120 tensores foi verificada diretamente
contra o checkpoint original, incluindo seus tipos de dados.

A divergencia no hash do arquivo serializado nao implica
divergencia nos parametros do modelo.

O carregador reconhece ambos os hashes verificados,
mantendo a protecao contra arquivos desconhecidos.
