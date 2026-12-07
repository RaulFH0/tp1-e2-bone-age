# Critério de seleção dos casos de explicabilidade (TP2 — Felipe)

Os IDs são escolhidos **pelos erros de predição**, antes de gerar qualquer mapa. Não se escolhe mapa “convincente”.

## Métodos (naturezas distintas)

1. **Gradiente / ativação:** Grad-CAM na última camada convolucional da melhor CNN (Selvaraju et al., ICCV 2017). No ViT-B/16 do Raul a cabeça só lê o token de classe, então o Grad-CAM clássico nos patches fica degenerado; usamos **attention rollout** (Abnar e Zuidema, ACL 2020) como mapa de ativação/atenção, sem tratar atenção como atribuição causal.
2. **Perturbação / atribuição:** Integrated Gradients na mesma imagem (Sundararajan et al., ICML 2017), baseline = imagem nula na normalização do pré-treino.

Checkpoints usados nos mapas:
- ViT desenvolvimento: `vit_b_16_ft_scheduler_224_aug_main`, seed `42` → `tp2/src/run_xai_maps.py`
- ResNet-18 final FT e frozen (seed `42`) → `tp2/src/run_xai_resnet_compare.py`
  (Grad-CAM + IG; sanity com cabeça **e** backbone randomizados)

Figuras: `docs/figuras/xai/tp2_xai_grade.png` (ViT) e `docs/figuras/xai/tp2_xai_resnet_ft_vs_frozen.png` (CNN).

Comparar, nos **mesmos IDs**: melhor CNN com ajuste fino, melhor ViT com ajuste fino, e o extrator **congelado** correspondente. Isso responde se o pré-treino, a família e o ajuste fino mudam as regiões usadas.

Teste de sanidade: repetir o Grad-CAM com pesos da cabeça (e, se couber, da rede) randomizados (Adebayo et al., NeurIPS 2018). Mapa que não muda é evidência de que a explicação não depende do modelo.

A RSNA Bone Age não publica caixas do carpo. A checagem quantitativa de pointing game fica para um subconjunto anotado à mão (carpo e epífises do rádio, da ulna e dos metacarpianos), sem pretender cobertura clínica.

## Conjunto de desenvolvimento (lista fixa do Daniel)

Os IDs de XAI em desenvolvimento usam **somente** `split = dev_internal` do arquivo
`tp2/splits/internal_seed42.csv` (1.261 imagens, as mesmas do Raul). A validação
oficial fica reservada para a avaliação final e **não** entra na seleção de
desenvolvimento. A lista congelada do pool está em `tp2/splits/xai_dev_pool_ids.csv`.

Os **12 casos** de desenvolvimento foram congelados em `tp2/splits/xai_case_ids.csv`
a partir de `predictions_dev_complete.csv` (branch `feature/tp2-modelos`, commit `8ac582d`),
modelo `vit_b_16_ft_scheduler_224_aug_main`, semente `42` (melhor ranking do Raul).

```bash
python tp2/src/select_xai_cases.py \
  --predictions tp2/results/development/predictions_dev_complete.csv \
  --labels data/raw/labels/boneage-training-dataset.csv \
  --config-id vit_b_16_ft_scheduler_224_aug_main \
  --seed 42 \
  --split-manifest tp2/splits/internal_seed42.csv \
  --split dev_internal \
  --out tp2/splits/xai_case_ids.csv
```

## Seleção, com previsões em mãos

Arquivo de entrada: CSV do formato combinado + idade verdadeira e sexo.

Para cada modelo comparado, no conjunto de **desenvolvimento** (`dev_internal`, não no treino):

| Grupo | Definição | k |
|---|---|---|
| Acertos | menores \|ŷ − y\| | 4 |
| Erros | maiores \|ŷ − y\| | 4 |
| Limiar | \|ŷ − y\| mais próximo de 12 meses (um ano, margem clínica usual) | 4 |

Os 12 casos são estratificados de forma que haja pelo menos um masculino e um feminino, e pelo menos um exemplo em duas faixas distintas entre [0, 72), [72, 132), [132, 192) e [192, 240) meses. Empate: menor `image_id`.

A lista congelada sai em `tp2/results/xai_case_ids.csv` (`image_id`, `grupo`, `sexo`, `idade_meses`, `erro_abs`). Mapas só depois desse CSV existir.

## O que anotar em cada figura

- contorno aproximado do **carpo** e das **epífises** visíveis;
- se o mapa cai nessas estruturas, na diáfise, na borda do colimador, em texto/etiqueta ou no fundo;
- se CNN, ViT e o modelo congelado concordam.

Atalhos a procurar: marcadores de texto, dispositivos, borda preta do colimador, lado da mão, diferença de exposição entre faixas etárias (DeGrave et al., 2021).
