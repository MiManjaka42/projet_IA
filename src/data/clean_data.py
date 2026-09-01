"""
Nettoyage du dataset de scoring crédit.

Traite les 5 problèmes identifiés dans l'EDA (notebooks/eda_01.ipynb,
notebooks/eda_02.ipynb) :
  1. Codes sentinelles (96/98) dans les colonnes de retard de paiement
     -> remplacés par NaN (ce ne sont pas de vrais comptages).
  2. age == 0 (valeur impossible) -> lignes supprimées.
  3. Outliers extrêmes sur les ratios (RevolvingUtilizationOfUnsecuredLines,
     DebtRatio) -> clipping au percentile 99.
  4. MonthlyIncome manquant (~20%) -> imputation par la médiane
     (distribution asymétrique, la médiane est robuste aux hauts revenus).
  5. NumberOfDependents manquant -> imputation par le mode
     (hypothèse la plus neutre en l'absence d'info).

L'ordre d'exécution compte : sentinelles -> lignes impossibles -> clipping
-> imputation. Sinon les statistiques de clipping/imputation seraient
faussées par des valeurs aberrantes encore présentes.

Usage :
    python -m src.data.clean_data
"""

import numpy as np
import pandas as pd

RAW_DATA_PATH = "data/data.csv"
CLEAN_DATA_PATH = "data/data-clean.csv"

PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

OUTLIER_COLS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
]


def handle_sentinel_past_due_values(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace les codes d'erreur de saisie (96/98) par NaN."""
    df = df.copy()
    for col in PAST_DUE_COLS:
        n_sentinels = df[col].isin([96, 98]).sum()
        print(
            f"Colonne {col}: {n_sentinels} valeur(s) sentinelle(s) (96/98) -> NaN"
        )
        df.loc[df[col].isin([96, 98]), col] = np.nan
    return df


def remove_impossible_age(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les lignes avec un âge impossible (age == 0)."""
    n_before = len(df)
    df = df[df["age"] > 0].copy()
    n_removed = n_before - len(df)
    print(f"Suppression de {n_removed} ligne(s) avec age == 0")
    return df


def clip_outliers(
    df: pd.DataFrame, columns: list[str], upper_quantile: float = 0.99
) -> pd.DataFrame:
    """Clippe les valeurs extrêmes des colonnes données au percentile donné."""
    df = df.copy()
    for col in columns:
        cap = df[col].quantile(upper_quantile)
        n_clipped = (df[col] > cap).sum()
        print(
            f"Colonne {col}: {n_clipped} valeur(s) clippée(s) "
            f"au-dessus de {cap:.4f} (p{int(upper_quantile * 100)})"
        )
        df[col] = df[col].clip(upper=cap)
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute les valeurs manquantes : médiane pour les valeurs continues,
    mode pour les comptages discrets."""
    df = df.copy()

    monthly_income_median = df["MonthlyIncome"].median()
    n_income_missing = df["MonthlyIncome"].isna().sum()
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(monthly_income_median)
    print(
        f"MonthlyIncome: {n_income_missing} valeur(s) manquante(s) "
        f"imputée(s) par la médiane ({monthly_income_median:.2f})"
    )

    dependents_mode = df["NumberOfDependents"].mode(dropna=True).iloc[0]
    n_dependents_missing = df["NumberOfDependents"].isna().sum()
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(dependents_mode)
    print(
        f"NumberOfDependents: {n_dependents_missing} valeur(s) manquante(s) "
        f"imputée(s) par le mode ({dependents_mode})"
    )

    for col in PAST_DUE_COLS:
        col_median = df[col].median()
        n_missing = df[col].isna().sum()
        df[col] = df[col].fillna(col_median)
        print(
            f"{col}: {n_missing} valeur(s) manquante(s) "
            f"imputée(s) par la médiane ({col_median:.2f})"
        )

    return df


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Enchaîne les étapes de nettoyage dans le bon ordre."""
    df = handle_sentinel_past_due_values(df)
    df = remove_impossible_age(df)
    df = clip_outliers(df, OUTLIER_COLS)
    df = impute_missing_values(df)
    return df


def main() -> None:
    df = pd.read_csv(RAW_DATA_PATH, index_col=0)
    df_clean = clean_pipeline(df)

    n_missing_remaining = df_clean.isna().sum().sum()
    if n_missing_remaining == 0:
        print("Aucune valeur manquante restante après nettoyage.")
    else:
        print(f"ATTENTION: {n_missing_remaining} valeur(s) manquante(s) restante(s).")

    print(f"Fin du pipeline de nettoyage. Shape final: {df_clean.shape}")

    df_clean.to_csv(CLEAN_DATA_PATH)
    print(f"Dataset nettoyé sauvegardé dans {CLEAN_DATA_PATH}")


if __name__ == "__main__":
    main()