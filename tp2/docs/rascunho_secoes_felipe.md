# Rascunho das seções de Felipe (IEEE, tom impessoal)

Texto para colar no artigo quando houver números. Não afirma superioridade sem teste.

## Aumento de dados (Métodos)

A política principal combina rotações de até 12°, translação de até 6% da aresta, escala em [0,92; 1,08], variação de brilho e contraste de 15%, correção gama em [0,90; 1,10] e ruído gaussiano com desvio 0,02. As transformações simulam posicionamento e exposição do exame e não alteram a idade óssea. Não se aplica espelhamento, porque a lateralidade da mão e a relação rádio–ulna fariam parte do atalho visual. Recortes agressivos e deformações elásticas são evitados para não remover ou distorcer epífises. O aumento ocorre somente no treino. A política alternativa mantém a geometria e reforça a fotometria, com mixup de alvo contínuo (Zhang et al., 2018): a idade misturada é a média ponderada das idades em meses. A finalidade é regularização, não rebalanceamento de classes.

Sobre a configuração de referência, comparam-se três condições com a mesma divisão e as mesmas sementes: ausência de aumento, política principal e política alternativa.

## Explicabilidade (Métodos)

Dois métodos de naturezas distintas são aplicados aos mesmos exames: Grad-CAM (Selvaraju et al., 2017) e Integrated Gradients (Sundararajan et al., 2017). No Vision Transformer, os tokens são rearranjados em grade espacial. Os exames são escolhidos pelos erros absolutos — menores erros, maiores erros e erros próximos de 12 meses — com estratificação por sexo e faixa etária, antes da inspeção dos mapas. Os mapas da melhor CNN, do melhor ViT e de um extrator congelado são comparados. A sanidade segue a randomização de pesos de Adebayo et al. (2018). Anotam-se carpo e epífises visíveis; investigam-se atalhos de colimação, texto e dispositivos (DeGrave et al., 2021).

## Resultados (placeholders)

A política principal obteve MAE de X,XX ± X,XX meses frente a Y,YY ± Y,YY sem aumento e Z,ZZ ± Z,ZZ na alternativa (N sementes; IC 95% por bootstrap em nível de paciente a preencher). Diferenças dentro do intervalo são descritas como inconclusivas.

Os mapas de Grad-CAM da CNN ajustada concentraram-se em …; o modelo congelado …; o ViT …. A randomização da cabeça … (alterou / não alterou) o mapa.

## Referências a incluir (além do artigo do desafio e de Menegola)

- Selvaraju et al., ICCV 2017, Grad-CAM.
- Sundararajan et al., ICML 2017, Integrated Gradients.
- Adebayo et al., NeurIPS 2018, sanity checks.
- Zhang et al., ICLR 2018, mixup.
- Abnar e Zuidema, ACL 2020, attention rollout.
- DeGrave et al., Nature Machine Intelligence 2021.
- Halabi et al., Radiology 2019 (desafio RSNA bone age), se ainda não estiver no conjunto do grupo.
