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

## Manifestos oficiais

Execute os comandos a partir da raiz do repositório. O gerador usa a biblioteca
padrão do Python. A pasta de entrada deve conter estes quatro arquivos:

- `Bone+Age+Training+Set.zip`
- `Bone+Age+Training+Set+Annotations.zip` (contém `train.csv`)
- `Bone+Age+Validation+Set.zip` (contém os dois ZIPs de imagens)
- `Validation Dataset.csv`

O script lista as entradas dos ZIPs e cruza os nomes dos PNGs, sem a extensão,
com os IDs dos CSVs. Ele gera `train_official.csv` (12.611 pares) e
`validation_official.csv` (1.425 pares) em `data/raw/tp2/manifests` por padrão.
Use `--output-dir` para mudar o destino. Os dois arquivos têm as colunas
`image_id,image_path,bone_age`, com idade em meses. Se houver divergência nas
contagens, IDs duplicados, IDs sem par ou sobreposição entre os conjuntos, o
script imprime o relatório e encerra com código 1 antes de gravar os CSVs.

`image_path` usa barras `/` e é relativo à raiz de imagens escolhida para o
treinamento ou a avaliação. Por exemplo, abra `Path(image_root) / row["image_path"]`
para uma linha lida com `csv.DictReader`. A raiz pode estar em qualquer disco ou
diretório e deve conter diretamente estas três pastas:

```text
<raiz de imagens>/
  boneage-training-dataset/
  boneage-validation-dataset-1/
  boneage-validation-dataset-2/
```

### Windows (PowerShell)

```powershell
$BasesDir = 'C:\Users\Carlim\Documents\TP2\Bases-TP1'
python tp2/generate_official_manifests.py --bases-dir "$BasesDir"
```

Quando precisar carregar os PNGs, defina `$ImageRoot` e extraia cada ZIP de
imagens diretamente nessa raiz. Os comandos usam os ZIPs internos de validação
da pasta já extraída. Se essa pasta ainda não existir, use o comando comentado
para prepará-la em `data/raw`.

```powershell
$ImageRoot = 'data/raw/tp2/images'
$ValidationParts = Join-Path $BasesDir 'Bone+Age+Validation+Set/Bone Age Validation Set'
# python -m zipfile -e (Join-Path $BasesDir 'Bone+Age+Validation+Set.zip') 'data/raw/tp2/validation-zips'
# $ValidationParts = 'data/raw/tp2/validation-zips/Bone Age Validation Set'
python -m zipfile -e (Join-Path $BasesDir 'Bone+Age+Training+Set.zip') "$ImageRoot"
python -m zipfile -e (Join-Path $ValidationParts 'boneage-validation-dataset-1.zip') "$ImageRoot"
python -m zipfile -e (Join-Path $ValidationParts 'boneage-validation-dataset-2.zip') "$ImageRoot"
```

### Colab

Coloque os quatro arquivos em uma pasta do Google Drive e monte o Drive
em uma célula Python:

```python
from google.colab import drive

drive.mount("/content/drive")
```

Com o repositório como diretório atual, execute a célula abaixo. Ajuste
`BASES_DIR` ao local dos seus arquivos.

```bash
%%bash
set -e
BASES_DIR="/content/drive/MyDrive/Bases-TP1"
python tp2/generate_official_manifests.py --bases-dir "$BASES_DIR"
```

Quando precisar carregar os PNGs, execute outra célula. Ajuste `IMAGE_ROOT` e
use o mesmo valor no código que abre as imagens.

```bash
%%bash
set -e
BASES_DIR="/content/drive/MyDrive/Bases-TP1"
IMAGE_ROOT="/content/tp2-images"
VALIDATION_ZIPS="/content/tp2-validation-zips"
python -m zipfile -e "$BASES_DIR/Bone+Age+Validation+Set.zip" "$VALIDATION_ZIPS"
python -m zipfile -e "$BASES_DIR/Bone+Age+Training+Set.zip" "$IMAGE_ROOT"
for part in 1 2; do
  python -m zipfile -e "$VALIDATION_ZIPS/Bone Age Validation Set/boneage-validation-dataset-$part.zip" "$IMAGE_ROOT"
done
```

## Divisão interna do treino oficial

Use [splits/internal_seed42.csv](splits/internal_seed42.csv) para reproduzir a
divisão interna. A lista foi extraída dos manifestos `train_internal.csv` e
`dev_internal.csv` e tem apenas as colunas `image_id` e `split`. Ela reúne
11.350 IDs em `train_internal` e 1.261 em `dev_internal`.

Cruze a lista com o manifesto de treino oficial por `image_id`, usando o ID
original sem extensão. Use `split == "train_internal"` para ajustar os modelos
e `split == "dev_internal"` para avaliá-los durante o desenvolvimento. Confira
se cada ID corresponde a uma única imagem no manifesto e se os dois grupos
mantêm as contagens acima. A lista já fixa a divisão, sem novo sorteio.

### Seleção de casos de XAI

Cruze as previsões de desenvolvimento com os IDs de `dev_internal` e com a
idade de referência (`bone_age`) pelo `image_id`. Para uma configuração e
semente fixas, calcule o erro absoluto em meses. Para ilustrar acertos e erros,
selecione casos entre os menores e maiores erros, usando a ordem numérica de
`image_id` para desempatar. Registre os IDs escolhidos, a configuração, a
semente e o critério de seleção para repetir a análise ou comparar as
explicações dos mesmos casos entre modelos.

### Origem da divisão

O gerador divide os 12.611 registros de `train_official.csv` em
`train_internal.csv` (11.350 imagens) e `dev_internal.csv` (1.261 imagens).
Os CSVs preservam `image_id,image_path,bone_age`, os caminhos relativos e a
idade em meses. O `train.csv` do ZIP de anotações fornece o campo `male`
pelo ID de imagem.

O script ordena numericamente por ID antes do sorteio e usa a semente 42.
Reutiliza as faixas de [src/01_split_data.py](../src/01_split_data.py)
em meses: `[0,72)`, `[72,132)`, `[132,192)` e `[192,240)`. Distribui
as vagas de desenvolvimento proporcionalmente por faixa e sexo. Após o
arredondamento para baixo, atribui as vagas restantes aos maiores restos,
desempatando por faixa e pelo valor de `male`. Cada CSV sai em ordem de ID.

Execute a partir da raiz da pasta de trabalho:

```powershell
python tp2/generate_internal_split.py --train-manifest 'data/raw/tp2/manifests/train_official.csv' --annotations-zip 'C:\Users\Carlim\Documents\TP2\Bases-TP1\Bone+Age+Training+Set+Annotations.zip'
```

Ajuste `--train-manifest` se o manifesto estiver em outra pasta de trabalho.
Os resultados ficam em `data/raw/tp2/manifests` por padrão, sob a regra de
exclusão do Git para `data/raw/`. Use `--output-dir` para mudar o destino.
O relatório mostra as contagens, a cobertura por ID e a distribuição por
faixa e sexo.

O `train.csv` oficial contém `id,boneage,male` e o ZIP de imagens de treino
contém os PNGs identificados por imagem. Nos arquivos de treino inspecionados
não há chave documentada de paciente. A divisão foi conferida por imagem e a
independência por paciente não pôde ser verificada.

## Baselines do TP1 no treino oficial

- `media_treino_tp1` prevê a média das idades do conjunto usado para ajuste,
  conforme `run_family` em [src/11_test_evaluation.py](../src/11_test_evaluation.py).
- `hog_gb_tp1` usa o [pré-processamento comum do TP1](../src/image_preprocessing.py)
  (cinza, 224×224, Lanczos, pixels em [0, 1]) e os parâmetros de
  [src/02_hog_baseline.py](../src/02_hog_baseline.py) (9 orientações, células
  16×16, blocos 2×2 e vetor de atributos). O atributo `male` é concatenado
  como 0 ou 1. O `StandardScaler` ajustado no treino e o
  `GradientBoostingRegressor` com 300 árvores, profundidade 3, taxa de
  aprendizado 0,05 e semente 42 vêm de
  [src/11_test_evaluation.py](../src/11_test_evaluation.py).

Execute a partir da raiz do repositório. Se ainda não tiver o ambiente do TP1,
instale as dependências usadas pelos baselines nas versões de `requirements.txt`:

```powershell
python -m pip install Pillow==12.3.0 numpy==2.3.5 scipy==1.17.0 scikit-image==0.26.0 scikit-learn==1.8.0 joblib==1.5.3
```

O script usa
`data/raw/tp2/manifests/train_official.csv` por padrão e lê os PNGs diretamente
de `Bone+Age+Training+Set.zip`. Ele cruza os 12.611 IDs e idades com
`train.csv` de `Bone+Age+Training+Set+Annotations.zip` para recuperar `male`.
A pasta indicada em `--bases-dir` deve conter os dois ZIPs.

### Teste de execução

```powershell
python -m tp2.run_baselines --bases-dir 'C:\Users\Carlim\Documents\TP2\Bases-TP1' --smoke
```

O teste ajusta e exporta previsões para os primeiros 24 IDs do manifesto de
treino, com a configuração completa dos dois baselines. A saída
`results/tp2/baselines_smoke.csv` tem 48 linhas de dados, duas por imagem.

### Treino completo

```powershell
python -m tp2.run_baselines --bases-dir 'C:\Users\Carlim\Documents\TP2\Bases-TP1'
```

A execução completa ajusta os baselines com as 12.611 imagens e gera
`results/tp2/baselines_train.csv`, com 25.222 previsões no próprio treino.
Ambos os modos exportam previsões em meses no formato
`image_id,config_id,seed,predicted_age_months`, com semente 42. São execuções
de treino sem cálculo de métricas. A validação oficial fica reservada para
uma etapa posterior.

## Disponibiliza??o dos checkpoints finais

Os 30 checkpoints dos modelos retreinados nas 12.611 imagens
do conjunto oficial de treinamento est?o dispon?veis para download
no Google Drive:

[Download dos checkpoints finais](https://drive.google.com/drive/folders/1aEJV8pWROELi5pY6ZtOhqfRPbtCrIyEe?usp=sharing)

| Arquivo | Checkpoints |
| --- | ---: |
| tp2_final_vit_b_16.zip | 12 |
| tp2_final_dinov2_vits14.zip | 6 |
| tp2_final_resnet18_imagenet.zip | 6 |
| tp2_final_resnet18_medical.zip | 6 |
| Total | 30 |

Os checkpoints correspondem a dez configura??es experimentais,
com as sementes 42, 123 e 2026.

Os invent?rios de integridade est?o dispon?veis no reposit?rio:

- `tp2/results/checkpoints/checkpoint_inventory_sha256.csv`
- `tp2/results/checkpoints/backup_manifest.csv`

Os pesos permitem a reutiliza??o dos modelos treinados para
infer?ncia e reprodu??o dos resultados, sem a necessidade
de repetir o treinamento.

Os arquivos de desenvolvimento utilizados na explicabilidade
n?o devem ser confundidos com os checkpoints do retreinamento final.
