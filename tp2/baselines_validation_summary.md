# Baselines do TP2 na validação oficial

Foram avaliadas 1.425 imagens da validação oficial, com semente 42. O MAE foi
recalculado em meses cruzando cada previsão por `image_id` com a idade de
referência de `Validation Dataset.csv`.

| Baseline | Cobertura | MAE (meses) |
| --- | ---: | ---: |
| Média do treino (`media_treino_tp1`) | 1.425/1.425 | 33,9899 |
| HOG + Gradient Boosting (`hog_gb_tp1`) | 1.425/1.425 | 20,2915 |

Cada baseline tem uma previsão por ID, sem duplicatas. O MAE do HOG + Gradient
Boosting foi **13,6984 meses menor** que o da média do treino.

A independência por paciente não foi verificada.
