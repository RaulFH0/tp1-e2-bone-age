"""Valida a cobertura, calcula MAEs e compara previsões do TP2 por imagem."""

import argparse
import csv
from decimal import Decimal, DecimalException, InvalidOperation
from itertools import combinations
from pathlib import Path
import re


VALIDATION_SIZE = 1_425
PREDICTION_FIELDS = ["image_id", "config_id", "seed", "predicted_age_months"]


def group_name(group):
    config_id, seed = group
    return f"{config_id} [seed={seed}]"


def parse_age(value, description, location):
    try:
        age = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{location}: {description} invalida: {value!r}.") from exc
    if not age.is_finite():
        raise ValueError(f"{location}: {description} nao finita: {value!r}.")
    return age


def read_labels(path):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"Image ID", "Bone Age (months)"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: esperadas as colunas Image ID e Bone Age (months).")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{location}: linha com numero incorreto de colunas.")
            image_id = row["Image ID"]
            if not re.fullmatch(r"[0-9]+", image_id):
                raise ValueError(f"{location}: ID oficial invalido: {image_id!r}.")
            if image_id in labels:
                raise ValueError(f"{location}: ID duplicado nos rotulos: {image_id}.")
            age = parse_age(row["Bone Age (months)"], "Idade oficial", location)
            if age < 0:
                raise ValueError(f"{location}: idade oficial negativa para o ID {image_id}.")
            labels[image_id] = age
    if len(labels) != VALIDATION_SIZE:
        raise ValueError(f"{path}: encontrados {len(labels)} IDs oficiais, esperados {VALIDATION_SIZE}.")
    return labels


def read_predictions(paths):
    predictions = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != PREDICTION_FIELDS:
                raise ValueError(f"{path}: cabecalho esperado: {','.join(PREDICTION_FIELDS)}.")
            has_predictions = False
            for row in reader:
                has_predictions = True
                location = f"{path}:{reader.line_num}"
                if None in row or None in row.values():
                    raise ValueError(f"{location}: linha com numero incorreto de colunas.")
                image_id = row["image_id"]
                config_id = row["config_id"].strip()
                seed = row["seed"].strip()
                if not re.fullmatch(r"[0-9]+", image_id):
                    raise ValueError(f"{location}: image_id invalido: {image_id!r}.")
                if not config_id or not re.fullmatch(r"[+-]?[0-9]+", seed):
                    raise ValueError(f"{location}: config_id vazio ou seed invalida.")
                group = (config_id, int(seed))
                by_id = predictions.setdefault(group, {})
                if image_id in by_id:
                    raise ValueError(f"{location}: ID duplicado {image_id} em {group_name(group)}.")
                by_id[image_id] = parse_age(row["predicted_age_months"], "Idade prevista", location)
            if not has_predictions:
                raise ValueError(f"{path}: arquivo sem previsoes.")
    return predictions


def describe_ids(ids):
    sample = ", ".join(sorted(ids, key=lambda image_id: (len(image_id), image_id))[:5])
    return f"{len(ids)} [{sample}]" if ids else "0"


def absolute_errors(labels, predictions):
    errors = {}
    for group, by_id in predictions.items():
        missing = labels.keys() - by_id.keys()
        extra = by_id.keys() - labels.keys()
        if missing or extra:
            raise ValueError(
                f"Cobertura invalida para {group_name(group)}: "
                f"ausentes={describe_ids(missing)}, extras={describe_ids(extra)}."
            )
        errors[group] = {image_id: abs(by_id[image_id] - age) for image_id, age in labels.items()}
    return errors


def print_comparison(errors):
    mae = {group: sum(by_id.values()) / len(by_id) for group, by_id in errors.items()}
    groups = sorted(mae, key=lambda group: (-mae[group], group))
    print("Configuracao | cobertura de IDs | MAE (meses)")
    for group in groups:
        print(f"{group_name(group)} | {len(errors[group])}/{VALIDATION_SIZE} | {mae[group]:.4f}")

    print("\nComparacao pareada por image_id (descritiva, sementes mantidas separadas).")
    print("A independencia por paciente nao foi verificada.")
    if len({config_id for config_id, _ in groups}) < 2:
        print("A comparacao requer pelo menos duas configuracoes distintas.")
        return
    print("A vs B | imagens | diferenca de MAE A - B (meses) | menor erro A/B/empates")
    for first, second in combinations(groups, 2):
        if first[0] == second[0]:
            continue
        deltas = [error - errors[second][image_id] for image_id, error in errors[first].items()]
        mean_delta = sum(deltas) / len(deltas)
        first_better = sum(delta < 0 for delta in deltas)
        second_better = sum(delta > 0 for delta in deltas)
        ties = len(deltas) - first_better - second_better
        print(
            f"{group_name(first)} vs {group_name(second)} | n={len(deltas)} | "
            f"{mean_delta:.4f} | {first_better}/{second_better}/{ties}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Arquivo oficial Validation Dataset.csv.")
    parser.add_argument("predictions", type=Path, nargs="+", metavar="CSV", help="CSVs de previsoes.")
    args = parser.parse_args()
    try:
        labels = read_labels(args.labels)
        predictions = read_predictions(args.predictions)
        print_comparison(absolute_errors(labels, predictions))
    except (OSError, csv.Error, DecimalException, ValueError) as exc:
        parser.exit(1, f"Falha na comparacao: {exc}\n")


if __name__ == "__main__":
    main()
