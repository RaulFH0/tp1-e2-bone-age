# Roteiro do vídeo (máx. 5:00) — TP2 E2 idade óssea

Exibição corta em 5:00. Falar devagar. Uma tela por bloco.

| Tempo | Quem | O que mostrar | O que dizer |
|---|---|---|---|
| 0:00–0:40 | Daniel | 1 RX de mão + carpo/epífises | Problema: idade óssea em meses (crescimento/endocrino). Base RSNA: 12.611 treino, 1.425 validação oficial. |
| 0:40–1:20 | Daniel | Tabela baselines | Piso: média do treino MAE 33,99; HOG+GB MAE 20,29 na validação oficial. |
| 1:20–2:20 | Raul | CNN / ViT / DINO, congelado vs fine-tune | Melhor: ViT-B/16 + scheduler + aug_main. MAE **11,55 ± 0,22** meses (3 sementes). −43,1% vs HOG+GB. Congelado fica >20 meses. |
| 2:20–3:10 | Felipe | Grade `tp2_grade_aumento.png` | Aumento só no treino, **sem flip**. Política aug_main (rotação/exposição leves). Por que não espelhar: lateralidade rádio–ulna. |
| 3:10–4:20 | Felipe | Grade XAI `tp2_xai_grade.png` | 12 IDs escolhidos pelos erros *antes* do mapa. Attn rollout + IG. Sanity: attn não muda com cabeça rand.; IG muda (corr 0,54–0,80). |
| 4:20–5:00 | os três | 3 bullets | Vale: fine-tuning + aug_main. Cuidado: atenção ≠ causalidade. Limitação: sem caixas de carpo; testes pareados no fechamento do Daniel. |

Não mostrar treino em andamento. “Melhor” descritivo = menor MAE médio; teste pareado fica com o Daniel.
