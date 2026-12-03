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

Políticas e justificativas: `tp2/docs/politica_aumento.md`.
Critério dos mapas (antes de olhar o CAM): `tp2/docs/criterio_explicabilidade.md`.
Onde treinar (Colab/Kaggle GPU): `tp2/docs/como_treinar.md`.
Rascunho IEEE: `tp2/docs/artigo_ieee/`. Overleaf: upload `main.tex` + `refs.bib`, compiler pdfLaTeX, template IEEEtran conference.
Anexo A: `tp2/docs/anexo_a.html`. Roteiro do vídeo: `tp2/docs/roteiro_video.md`.
Notebook: `notebooks/05_tp2_felipe_aumento.ipynb`.

Três `config_id` de aumento, concatenados ao modelo do Raul:

- `{modelo}_noaug`
- `{modelo}_aug_main`
- `{modelo}_aug_alt`

Grade visual:

    python tp2/src/make_aug_grid.py
    python tp2/src/make_aug_grid.py --image-dir CAMINHO_DAS_IMAGENS

Seleção dos casos de explicabilidade, depois das previsões:

    python tp2/src/select_xai_cases.py --predictions PREVISOES.csv --labels ROTULOS.csv

