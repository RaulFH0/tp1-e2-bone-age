# Seções de Felipe (fechamento TP2)

Números finais da validação oficial (Raul, branch `tp2`, commit `af2d20a`).

## Aumento de dados

Política `aug_main` (somente treino, sem espelhamento): rotação ±12°, translação 6%, escala [0,92; 1,08], brilho/contraste ±15%, gama [0,90; 1,10], ruído σ≤0,02. Usada nos 30 retreinamentos finais. Figura: `docs/figuras/tp2_grade_aumento.png`.

## Explicabilidade

12 casos em `tp2/splits/xai_case_ids.csv` (dev_internal, ViT scheduler seed 42). Métodos: attention rollout + Integrated Gradients; sanity com cabeça randomizada. Figura: `docs/figuras/xai/tp2_xai_grade.png`. Attn não passa Adebayo (corr≈1); IG muda (corr 0,54–0,80).

## Resultado oficial a citar

| Modelo | MAE (meses) |
|---|---|
| ViT-B/16 FT scheduler + aug_main | **11,5485 ± 0,2219** |
| ResNet-18 FT + aug_main | 11,8349 ± 0,2042 |
| HOG + GB (baseline oficial) | 20,2915 |
| Redução vs HOG+GB | **43,09%** |
