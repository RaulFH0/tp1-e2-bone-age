# TP2 - Estimativa de idade óssea

Equipe: Daniel, Raul e Felipe.

Todos os modelos e baselines exportam um CSV em UTF-8 com estas colunas:

    image_id,config_id,seed,predicted_age_months

Exemplo fictício:

    12345,hog_gb_tp1,42,120.75

Use o ID original da imagem sem extensão, um nome fixo para a configuração,
uma semente inteira e a idade prevista em meses com ponto decimal.
Exporte uma linha por imagem, configuração e semente.
Salve as previsões de desenvolvimento e de avaliação final em arquivos separados.

## Aumento de dados e explicabilidade (Felipe)

Políticas: `tp2/docs/politica_aumento.md` (retreinamentos finais usaram `aug_main`).
Critério e casos: `tp2/docs/criterio_explicabilidade.md`, `tp2/splits/xai_case_ids.csv`.
Figuras: `docs/figuras/tp2_grade_aumento.png`, `docs/figuras/xai/tp2_xai_grade.png`.
Artigo IEEE (números da validação oficial): `tp2/docs/artigo_ieee/main.tex`.
Anexo A: `tp2/docs/anexo_a.html`. Roteiro do vídeo: `tp2/docs/roteiro_video.md`.
Mapas: `python tp2/src/run_xai_maps.py` (checkpoint de desenvolvimento do ViT scheduler seed 42).

Resultado oficial a citar (branch `tp2`): ViT-B/16 FT scheduler + `aug_main` → MAE **11,5485 ± 0,2219** meses na validação oficial (1.425 imagens); −43,09% vs HOG+GB (20,2915).

