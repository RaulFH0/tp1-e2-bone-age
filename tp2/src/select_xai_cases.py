"""Congela os IDs da explicabilidade a partir dos erros, antes dos mapas.

Entrada: CSV com image_id, predicted_age_months, e colunas de rótulo
boneage (meses) e male/sexo. Aceita também o formato combinado do TP2
juntado a um CSV de anotações.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

AGE_BINS = (0, 72, 132, 192, 240)
K_PER_GROUP = 4
CLINICAL_MARGIN = 12.0


def _sex_column(frame: pd.DataFrame) -> pd.Series:
    if "male" in frame.columns:
        return frame["male"].map(lambda v: "M" if bool(v) else "F")
    if "sexo" in frame.columns:
        return frame["sexo"].astype(str).str.upper().str[0]
    raise ValueError("é preciso a coluna male ou sexo")


def _age_column(frame: pd.DataFrame) -> pd.Series:
    for name in ("boneage", "idade_meses", "age_months", "true_age_months"):
        if name in frame.columns:
            return frame[name].astype(float)
    raise ValueError("é preciso a coluna boneage ou idade_meses")


def assign_band(age: float) -> str:
    edges = AGE_BINS
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= age < hi:
            return f"[{lo},{hi})"
    return f"[{edges[-2]},{edges[-1]})"


def select_cases(frame: pd.DataFrame, k: int = K_PER_GROUP) -> pd.DataFrame:
    data = frame.copy()
    data["idade_meses"] = _age_column(data)
    data["sexo"] = _sex_column(data)
    data["erro_abs"] = (data["predicted_age_months"].astype(float) - data["idade_meses"]).abs()
    data["faixa"] = data["idade_meses"].map(assign_band)
    data = data.sort_values(["erro_abs", "image_id"]).reset_index(drop=True)

    acertos = data.head(k).assign(grupo="acerto")
    erros = data.sort_values(["erro_abs", "image_id"], ascending=[False, True]).head(k).assign(grupo="erro")
    near = data.assign(dist_limiar=(data["erro_abs"] - CLINICAL_MARGIN).abs())
    limiar = near.sort_values(["dist_limiar", "image_id"]).head(k).assign(grupo="limiar")

    chosen = pd.concat([acertos, erros, limiar], ignore_index=True)
    chosen = chosen.drop_duplicates(subset=["image_id"], keep="first")

    # Garante diversidade mínima de sexo e faixa; completa com o próximo ID livre.
    def _needs_more(subset: pd.DataFrame) -> bool:
        return subset["sexo"].nunique() < 2 or subset["faixa"].nunique() < 2

    used = set(chosen["image_id"].tolist())
    pool = data[~data["image_id"].isin(used)]
    for _, row in pool.iterrows():
        if not _needs_more(chosen):
            break
        extra = row.to_frame().T.assign(grupo="diversidade")
        chosen = pd.concat([chosen, extra], ignore_index=True)

    cols = ["image_id", "grupo", "sexo", "idade_meses", "predicted_age_months", "erro_abs", "faixa"]
    return chosen[cols].sort_values(["grupo", "image_id"]).reset_index(drop=True)


def filter_split(
    frame: pd.DataFrame,
    split_manifest: Path,
    split_name: str,
) -> pd.DataFrame:
    """Mantém só IDs do split pedido (ex.: dev_internal)."""
    splits = pd.read_csv(split_manifest)
    if not {"image_id", "split"}.issubset(splits.columns):
        raise ValueError("o manifesto de split precisa das colunas image_id e split")
    keep = set(splits.loc[splits["split"] == split_name, "image_id"].astype(frame["image_id"].dtype))
    filtered = frame[frame["image_id"].isin(keep)].copy()
    if filtered.empty:
        raise ValueError(f"nenhuma previsão bateu com split={split_name!r} em {split_manifest}")
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description="Seleciona IDs de explicabilidade pelos erros.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None, help="CSV com image_id/id, boneage, male se não vier nas previsões")
    parser.add_argument("--config-id", type=str, default=None, help="Filtra uma configuração (ex.: melhor ViT)")
    parser.add_argument("--seed", type=int, default=None, help="Filtra uma semente")
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("tp2/splits/internal_seed42.csv"),
        help="CSV image_id,split (lista fixa do Daniel)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev_internal",
        help="Nome do split para XAI de desenvolvimento (não use validation_official)",
    )
    parser.add_argument("--out", type=Path, default=Path("tp2/splits/xai_case_ids.csv"))
    parser.add_argument("--k", type=int, default=K_PER_GROUP)
    args = parser.parse_args()

    preds = pd.read_csv(args.predictions)
    if args.config_id is not None:
        preds = preds[preds["config_id"] == args.config_id]
    if args.seed is not None:
        preds = preds[preds["seed"] == args.seed]
    if args.labels is not None:
        labels = pd.read_csv(args.labels)
        if "image_id" not in labels.columns and "id" in labels.columns:
            labels = labels.rename(columns={"id": "image_id"})
        preds = preds.merge(labels, on="image_id", how="inner")
    if args.split_manifest is not None:
        preds = filter_split(preds, args.split_manifest, args.split)
    selected = select_cases(preds, k=args.k)
    if args.config_id is not None:
        selected.insert(1, "config_id", args.config_id)
    if args.seed is not None:
        selected.insert(2 if args.config_id is not None else 1, "seed", args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.out, index=False)
    print(f"casos: {args.out} ({len(selected)} linhas) split={args.split}")


if __name__ == "__main__":
    main()
