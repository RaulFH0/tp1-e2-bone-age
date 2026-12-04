# Auditoria inicial da base RSNA - TP2

Data: 04/12/2026

## Fonte

Kaggle Dataset: kmader/rsna-bone-age

https://www.kaggle.com/datasets/kmader/rsna-bone-age

## Treinamento

- Imagens PNG: 12611
- Registros no CSV: 12611
- IDs unicos: 12611
- Correspondencias CSV/PNG: 12611
- IDs duplicados: 0
- Imagens ausentes: 0
- Valores ausentes: 0
- Arquivos com falha na verificacao: 0
- Modo das imagens: L (8 bits, escala de cinza)

## Distribuicao das idades

- Unidade: meses
- Media: 127.320752
- Desvio-padrao: 41.182021
- Minimo: 1
- Primeiro quartil: 96
- Mediana: 132
- Terceiro quartil: 156
- Maximo: 228

## Resolucao original

- Largura minima: 521
- Largura mediana: 1277
- Largura maxima: 3001
- Altura minima: 640
- Altura mediana: 1624
- Altura maxima: 2989

## Teste disponivel nesta fonte

- Imagens PNG: 200
- Registros CSV: 200
- Colunas: Case ID, Sex
- Rotulos de idade ossea: indisponiveis no CSV
- Sobreposicao de IDs PNG com treinamento: 0
- Correspondencia CSV/PNG: 200 de 200 (100%)

## Limitacoes

A auditoria nao comprova equivalencia integral com os arquivos
oficiais, nem independencia entre pacientes.

A validacao oficial de 1425 imagens nao foi localizada nesta fonte.

O protocolo definitivo de avaliacao depende da confirmacao
do integrante responsavel pelos dados.

Nenhum resultado de treinamento cientifico foi produzido nesta etapa.


## Auditoria complementar do teste

- IDs unicos no CSV: 200
- IDs unicos nos PNGs: 200
- Correspondencias: 200
- IDs sem imagem: 0
- Imagens sem registro: 0
- IDs duplicados: 0
- Rotulos de idade ossea: indisponiveis

A avaliacao quantitativa desse conjunto depende do acesso
aos rotulos ou de um mecanismo oficial de submissicao.
