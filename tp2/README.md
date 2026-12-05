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
