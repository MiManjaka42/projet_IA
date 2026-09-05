import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CLEAN_DATA_PATH = "data/data-clean.csv"
TARGET_COL = "SeriousDlqin2yrs"

X_TRAIN_PATH = "data/X_train.csv"
X_TEST_PATH = "data/X_test.csv"
Y_TRAIN_PATH = "data/y_train.csv"
Y_TEST_PATH = "data/y_test.csv"
SCALER_PATH = "models/scaler.pkl"
FEATURE_NAMES_PATH = "models/feature_names.pkl"

PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

AGE_BINS = [0, 25, 35, 45, 55, 65, 120]
AGE_LABELS = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["age_group"] = pd.cut(
        df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=True
    )

    df["total_past_due"] = df[PAST_DUE_COLS].sum(axis=1)

    df["income_per_dependent"] = df["MonthlyIncome"] / (
        df["NumberOfDependents"] + 1
    )

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, columns=["age_group"], drop_first=True)


def split_and_scale(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    print(
        f"Split train/test stratifié: train={X_train_scaled.shape}, "
        f"test={X_test_scaled.shape}"
    )
    print(
        f"  (taux positif train={y_train.mean():.3f}, "
        f"test={y_test.mean():.3f})"
    )
    print(
        f"StandardScaler fit sur X_train uniquement "
        f"({X_train_scaled.shape[1]} features), appliqué à X_test."
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def main() -> None:
    df = pd.read_csv(CLEAN_DATA_PATH, index_col=0)

    df = add_derived_features(df)
    df = encode_categoricals(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    X_train.to_csv(X_TRAIN_PATH)
    X_test.to_csv(X_TEST_PATH)
    y_train.to_csv(Y_TRAIN_PATH)
    y_test.to_csv(Y_TEST_PATH)
    joblib.dump(scaler, SCALER_PATH)

    joblib.dump(list(X_train.columns), FEATURE_NAMES_PATH)

    print(f"Fichiers sauvegardés : {X_TRAIN_PATH}, {X_TEST_PATH}, "
          f"{Y_TRAIN_PATH}, {Y_TEST_PATH}, {SCALER_PATH}, {FEATURE_NAMES_PATH}")


if __name__ == "__main__":
    main()