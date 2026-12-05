"""Generate the stratified TP2 split from the official training manifest."""

import argparse
import csv
import io
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile


FIELDS = ("image_id", "image_path", "bone_age")
AGE_BINS = (0, 72, 132, 192, 240)
TOTAL_SIZE = 12_611
DEV_SIZE = 1_261
SEED = 42
OUTPUT_DIR = Path("data/raw/tp2/manifests")


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"O manifesto deve conter as colunas {', '.join(FIELDS)}.")
        rows = {}
        for row in reader:
            image_id = int(row["image_id"])
            age = int(row["bone_age"])
            if image_id <= 0 or image_id in rows:
                raise ValueError(f"ID invalido ou duplicado no manifesto: {image_id}.")
            if None in row or not row["image_path"] or not AGE_BINS[0] <= age < AGE_BINS[-1]:
                raise ValueError(f"Linha invalida no manifesto para o ID {image_id}.")
            rows[image_id] = row
    if len(rows) != TOTAL_SIZE:
        raise ValueError(f"O manifesto deve ter {TOTAL_SIZE} imagens; encontradas: {len(rows)}.")
    return rows


def read_sexes(path):
    with ZipFile(path) as archive, archive.open("train.csv") as member:
        with io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not {"id", "male"}.issubset(reader.fieldnames or ()):
                raise ValueError("train.csv deve conter id e male.")
            sexes = {}
            for row in reader:
                image_id = int(row["id"])
                male = (row["male"] or "").casefold()
                if image_id in sexes or male not in {"true", "false"}:
                    raise ValueError(f"ID duplicado ou sexo invalido em train.csv: {image_id}.")
                sexes[image_id] = male
    return sexes


def make_split(rows, sexes):
    if rows.keys() != sexes.keys():
        missing = rows.keys() - sexes.keys()
        extra = sexes.keys() - rows.keys()
        raise ValueError(f"ID sem sexo: {len(missing)}; ID de train.csv fora do manifesto: {len(extra)}.")

    strata = defaultdict(list)
    ordered = sorted(rows)
    for image_id in ordered:
        band = bisect_right(AGE_BINS, int(rows[image_id]["bone_age"])) - 1
        strata[band, sexes[image_id]].append(image_id)

    # Distribui as vagas inteiras e dá as restantes aos maiores restos.
    keys = sorted(strata)
    quotas = {}
    remainders = {}
    for key in keys:
        quotas[key], remainders[key] = divmod(len(strata[key]) * DEV_SIZE, len(rows))
    spare = DEV_SIZE - sum(quotas.values())
    for key in sorted(keys, key=lambda key: (-remainders[key], key))[:spare]:
        quotas[key] += 1

    rng = random.Random(SEED)
    dev_ids = {image_id for key in keys for image_id in rng.sample(strata[key], quotas[key])}
    dev = sorted(dev_ids)
    train = [image_id for image_id in ordered if image_id not in dev_ids]
    unique_train = set(train)
    if (
        len(train) != TOTAL_SIZE - DEV_SIZE or len(unique_train) != len(train)
        or len(dev) != DEV_SIZE or unique_train & dev_ids
        or unique_train | dev_ids != rows.keys()
    ):
        raise RuntimeError("A divisao tem contagens incorretas, IDs repetidos ou cobertura incompleta.")
    return train, dev, strata


def report(train, dev, strata):
    dev_ids = set(dev)
    print(f"Treino interno: {len(train)} | Desenvolvimento: {len(dev)} | Total: {len(train) + len(dev)}")
    print("IDs duplicados: 0 | IDs em comum: 0 | IDs oficiais sem par: 0")
    print("Faixa (meses)  male   Oficial      Treino          Dev")
    max_delta = 0.0
    for (band, male), ids in sorted(strata.items()):
        total = len(ids)
        dev_count = sum(image_id in dev_ids for image_id in ids)
        train_count = total - dev_count
        train_pct = 100 * train_count / len(train)
        dev_pct = 100 * dev_count / len(dev)
        interval = f"[{AGE_BINS[band]},{AGE_BINS[band + 1]})"
        max_delta = max(max_delta, abs(train_pct - dev_pct))
        print(f"{interval:14} {male:5} {total:7} {train_count:7} ({train_pct:5.2f}%) "
              f"{dev_count:7} ({dev_pct:5.2f}%)")
    print(f"Maior diferenca por estrato entre treino e dev: {max_delta:.3f} p.p.")
    print("Conferencia por imagem. Independencia por paciente nao verificada.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, default=OUTPUT_DIR / "train_official.csv")
    parser.add_argument("--annotations-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    try:
        rows = read_manifest(args.train_manifest)
        sexes = read_sexes(args.annotations_zip)
        train, dev, strata = make_split(rows, sexes)
        report(train, dev, strata)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for filename, ids in (("train_internal.csv", train), ("dev_internal.csv", dev)):
            destination = args.output_dir / filename
            with destination.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows[image_id] for image_id in ids)
            print(f"Gerado: {destination.resolve()}")
    except (OSError, BadZipFile, csv.Error, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Falha ao gerar a divisao interna: {exc}\n")


if __name__ == "__main__":
    main()
