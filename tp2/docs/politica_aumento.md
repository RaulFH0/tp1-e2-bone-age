# Políticas de aumento de dados (TP2 — Felipe)

O aumento é aplicado **somente ao treino**. Validação e teste usam a imagem original, redimensionada e normalizada como o pré-treino do modelo do Raul.

Finalidade: **regularização**. A idade óssea é contínua; não há classes a rebalancear por mixagem de rótulos discretos. Se o Daniel publicar pesos por faixa etária ou sexo, isso entra na perda, não nestas transforms.

## O que não entra nas duas políticas

| Transformação | Motivo |
|---|---|
| Espelhamento horizontal ou vertical | Troca mão esquerda/direita e a relação espacial do rádio e da ulna. A idade numérica permanece, mas o modelo pode aprender um atalho de laterality. |
| Recorte aleatório agressivo | Pode eliminar epífises distais do rádio/ulna ou o carpo, que sustentam o rótulo. |
| Deformação elástica forte | Distorce a geometria das fises, que é o sinal clínico. |
| Inversão de polaridade / CLAHE aleatório pesado | Pode apagar a linha fisária. |
| CutMix / cutout grande | Tampe regiões anatomicamente necessárias. |

## Política principal (`aug_main`)

Geometria leve + fotometria leve, pensadas para variação de posicionamento e de exposição, não para inventar anatomia.

| Transformação | Faixa | Por que preserva o rótulo |
|---|---|---|
| Rotação | ±12° | O posicionamento da mão no detector varia; a idade não muda. |
| Translação | até 6% da aresta | Recorte da palma no colimador, sem tirar o punho do campo na maioria dos casos. |
| Escala | 0,92–1,08 | Distância foco–filme / tamanho da mão. |
| Brilho e contraste | ±15% | Exposição e pós-processamento do equipamento. |
| Gama | 0,90–1,10 | Curva do detector, sem saturar a fise. |
| Ruído gaussiano | σ ≤ 0,02 em [0, 1] | Grão do RX. |

Probabilidade de cada bloco geométrico: 0,8. Fotometria: 0,7. Semente fixa por `image_id` + `epoch` + `seed` do treino, para as três sementes do enunciado serem reproduzíveis.

## Política alternativa (`aug_alt`)

Mesma geometria da principal, com fotometria mais forte e **mixup** entre dois exemplos de treino (Zhang et al., ICLR 2018). O rótulo misturado é a média ponderada das idades em meses: \(\tilde{y} = \lambda y_i + (1-\lambda) y_j\), \(\lambda \sim \mathrm{Beta}(0{,}2, 0{,}2)\). Em regressão isso interpola o alvo em vez de corromper uma classe.

Diferenças em relação à principal:

- contraste e brilho ±25%;
- gama 0,80–1,25;
- ruído σ ≤ 0,04;
- mixup com probabilidade 0,5.

Serve para testar se regularização extra ainda ajuda ou se já distorce o sinal das epífises.

## Comparação exigida pelo enunciado

Sobre a **mesma** configuração de referência do Raul, **mesma divisão e semente**:

1. `noaug` — sem aumento;
2. `aug_main` — política principal;
3. `aug_alt` — política alternativa.

CSV: `image_id,config_id,seed,predicted_age_months` (ver `tp2/README.md`).

O `config_id` concatena o modelo do Raul e a política, por exemplo `resnet50_ft_aug_main`. Nomes finais fecham quando o Raul publicar o checkpoint.

## Grade visual

`python -m tp2.src.make_aug_grid` grava `docs/figuras/tp2_grade_aumento.png`. Com `--image-dir` usa radiografias reais; sem pasta, gera uma demonstração sintética só para validar o código. A figura do artigo deve ser regenerada com IDs oficiais.
