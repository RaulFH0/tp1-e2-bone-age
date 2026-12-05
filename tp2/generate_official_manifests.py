"""Build the official TP2 manifests from the ZIP member lists and labels."""

import argparse
import csv
import io
import re
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from uuid import uuid4
from zipfile import BadZipFile, ZipFile


TRAIN_ARCHIVE = "Bone+Age+Training+Set.zip"
TRAIN_ANNOTATIONS = "Bone+Age+Training+Set+Annotations.zip"
VALIDATION_ARCHIVE = "Bone+Age+Validation+Set.zip"
VALIDATION_PARTS = {
    "boneage-validation-dataset-1": 800,
    "boneage-validation-dataset-2": 625,
}
EXPECTED_TRAIN = 12_611
EXPECTED_VALIDATION = 1_425
FIELDS = ("image_id", "image_path", "bone_age")


def read_images(archive, directory, images, issues):
    count = 0
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or path.suffix.lower() != ".png":
            continue
        count += 1
        if not re.fullmatch(r"[0-9]+", path.stem) or entry.filename != f"{directory}/{path.name}":
            issues.append(f"PNG fora do formato esperado em {directory}: {entry.filename!r}")
            continue
        images[path.stem].append(path.as_posix())
    return count


def read_labels(stream, id_column, age_column, source, issues):
    rows = csv.DictReader(stream, strict=True)
    if not {id_column, age_column}.issubset(rows.fieldnames or ()):
        raise ValueError(f"{source}: colunas esperadas: {id_column!r}, {age_column!r}")
    labels = defaultdict(list)
    count = 0
    for row in rows:
        count += 1
        image_id = row[id_column] or ""
        bone_age = row[age_column] or ""
        if not re.fullmatch(r"[0-9]+", image_id):
            issues.append(f"{source}, linha {rows.line_num}: ID invalido {image_id!r}")
            continue
        if not re.fullmatch(r"[0-9]+", bone_age):
            issues.append(f"{source}, linha {rows.line_num}: idade invalida {bone_age!r}")
        labels[image_id].append(bone_age)
    return labels, count


def report_ids(title, ids):
    ordered = sorted(ids, key=lambda value: (int(value), value))
    sample = ", ".join(ordered[:10])
    suffix = " ..." if len(ordered) > 10 else ""
    print(f"  {title}: {len(ordered)}" + (f" [{sample}]{suffix}" if ordered else ""))
    return bool(ordered)


def report_split(name, images, labels, image_count, label_count, expected):
    print(f"{name} (esperado: {expected} pares)")
    print(f"  Imagens: {image_count} | IDs unicos nas imagens: {len(images)}")
    print(f"  Rotulos: {label_count} | IDs unicos nos rotulos: {len(labels)}")
    checks = [
        report_ids("IDs duplicados nas imagens", {i for i, paths in images.items() if len(paths) > 1}),
        report_ids("IDs duplicados nos rotulos", {i for i, ages in labels.items() if len(ages) > 1}),
        report_ids("Rotulos sem imagem", labels.keys() - images.keys()),
        report_ids("Imagens sem rotulo", images.keys() - labels.keys()),
    ]
    return not any(checks) and image_count == label_count == len(images) == len(labels) == expected


def write_manifests(output_dir, splits):
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        for filename, images, labels in splits:
            destination = output_dir / filename
            temporary = output_dir / f".{filename}.{uuid4().hex}.tmp"
            with temporary.open("x", encoding="utf-8", newline="") as stream:
                staged.append((temporary, destination))
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(FIELDS)
                for image_id in sorted(images, key=int):
                    writer.writerow((image_id, images[image_id][0], labels[image_id][0]))
        for temporary, destination in staged:
            temporary.replace(destination)
            print(f"Gerado: {destination.resolve()}")
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def generate(bases_dir, output_dir):
    issues = []
    train_images = defaultdict(list)
    with ZipFile(bases_dir / TRAIN_ARCHIVE) as archive:
        train_count = read_images(archive, "boneage-training-dataset", train_images, issues)
    with ZipFile(bases_dir / TRAIN_ANNOTATIONS) as archive:
        with archive.open("train.csv") as member, io.TextIOWrapper(
            member, encoding="utf-8-sig", newline=""
        ) as stream:
            train_labels, train_rows = read_labels(stream, "id", "boneage", "train.csv", issues)

    validation_images = defaultdict(list)
    validation_count = 0
    with ZipFile(bases_dir / VALIDATION_ARCHIVE) as archive:
        for directory, expected in VALIDATION_PARTS.items():
            member_name = f"Bone Age Validation Set/{directory}.zip"
            with archive.open(member_name) as member, ZipFile(member) as part:
                count = read_images(part, directory, validation_images, issues)
            validation_count += count
            print(f"{directory}.zip: {count} PNGs (esperado: {expected})")
            if count != expected:
                issues.append(f"{directory}.zip tem {count} PNGs, esperado: {expected}")
    with (bases_dir / "Validation Dataset.csv").open(encoding="utf-8-sig", newline="") as stream:
        validation_labels, validation_rows = read_labels(
            stream, "Image ID", "Bone Age (months)", "Validation Dataset.csv", issues
        )

    train_ok = report_split(
        "Treino", train_images, train_labels, train_count, train_rows, EXPECTED_TRAIN
    )
    validation_ok = report_split(
        "Validacao", validation_images, validation_labels,
        validation_count, validation_rows, EXPECTED_VALIDATION,
    )
    train_ids = train_images.keys() | train_labels.keys()
    validation_ids = validation_images.keys() | validation_labels.keys()
    overlap = report_ids("Sobreposicao entre treino e validacao", train_ids & validation_ids)
    for issue in issues:
        print(f"  {issue}")
    if issues or not train_ok or not validation_ok or overlap:
        print("Divergencias encontradas. Nenhum manifesto foi gravado.", file=sys.stderr)
        return 1

    write_manifests(output_dir, (
        ("train_official.csv", train_images, train_labels),
        ("validation_official.csv", validation_images, validation_labels),
    ))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases-dir", type=Path, required=True, help="Pasta com os ZIPs e o CSV.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/raw/tp2/manifests"),
        help="Pasta dos CSVs gerados (padrao: %(default)s).",
    )
    args = parser.parse_args()
    try:
        return generate(args.bases_dir, args.output_dir)
    except (OSError, BadZipFile, KeyError, ValueError, csv.Error) as exc:
        print(f"Falha ao gerar os manifestos: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
