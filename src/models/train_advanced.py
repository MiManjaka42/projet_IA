"""
Modèles avancés — Random Forest (balanced) et Gradient Boosting (SMOTE),
avec tracking MLflow, à comparer face à la baseline (src/models/train_baseline.py).

Pourquoi comparer deux stratégies de gestion du déséquilibre de classes :
  - Random Forest + class_weight="balanced" : pénalise les erreurs sur la
    classe minoritaire sans toucher aux données.
  - Gradient Boosting + SMOTE : SMOTE génère des exemples synthétiques de
    la classe minoritaire, mais UNIQUEMENT sur X_train — jamais sur le
    test set, sinon on évaluerait le modèle sur des données artificielles
    (ça fausserait complètement le diagnostic de performance réelle).

Les deux runs sont loggés dans l'expérience "credit_scoring_rf_tuned", à
comparer avec le run "logreg_baseline" de l'expérience
"credit_scoring_baseline" dans mlflow ui (http://localhost:5000).

Usage :
    python -m src.models.train_advanced

Prérequis : avoir déjà exécuté `python -m src.features.build_features`
(ce script lit data/X_train.csv, X_test.csv, y_train.csv, y_test.csv).
"""

import mlflow
import mlflow.sklearn
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

X_TRAIN_PATH = "data/X_train.csv"
X_TEST_PATH = "data/X_test.csv"
Y_TRAIN_PATH = "data/y_train.csv"
Y_TEST_PATH = "data/y_test.csv"

EXPERIMENT_NAME = "credit_scoring_rf_tuned"

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}

GB_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "random_state": 42,
}


def load_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Charge les artefacts produits par src/features/build_features.py."""
    X_train = pd.read_csv(X_TRAIN_PATH, index_col=0)
    X_test = pd.read_csv(X_TEST_PATH, index_col=0)
    y_train = pd.read_csv(Y_TRAIN_PATH, index_col=0).iloc[:, 0]
    y_test = pd.read_csv(Y_TEST_PATH, index_col=0).iloc[:, 0]
    return X_train, X_test, y_train, y_test


def compute_metrics(y_test: pd.Series, y_pred, y_proba) -> dict:
    return {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def print_metrics(run_name: str, metrics: dict) -> None:
    print(f"Run '{run_name}' loggé dans l'expérience '{EXPERIMENT_NAME}'")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def train_random_forest(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> RandomForestClassifier:
    """Random Forest avec class_weight='balanced' — pénalise les erreurs
    sur la classe minoritaire sans modifier les données d'entraînement."""

    run_name = "random_forest_balanced"
    with mlflow.start_run(run_name=run_name):
        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred, y_proba)

        mlflow.log_params(RF_PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        print_metrics(run_name, metrics)

    return model


def train_gradient_boosting_smote(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> GradientBoostingClassifier:
    """Gradient Boosting entraîné sur des données rééquilibrées par SMOTE.

    SMOTE n'est appliqué QUE sur X_train/y_train. L'évaluation se fait sur
    X_test/y_test ORIGINAUX (non SMOTE-isés), sinon on mesurerait la
    performance du modèle sur des exemples synthétiques au lieu de vraies
    données — un diagnostic totalement faussé.
    """

    run_name = "gradient_boosting_smote"
    with mlflow.start_run(run_name=run_name):
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)  # SMOTE seulement ici

        model = GradientBoostingClassifier(**GB_PARAMS)
        model.fit(X_train_res, y_train_res)

        y_proba = model.predict_proba(X_test)[:, 1]  # X_test original
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred, y_proba)

        mlflow.log_params({**GB_PARAMS, "resampling": "SMOTE"})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        print_metrics(run_name, metrics)

    return model


def main() -> None:
    X_train, X_test, y_train, y_test = load_features()

    mlflow.set_experiment(EXPERIMENT_NAME)

    train_random_forest(X_train, X_test, y_train, y_test)
    train_gradient_boosting_smote(X_train, X_test, y_train, y_test)

    print(
        "\nComparez ces deux runs avec 'logreg_baseline' "
        "(expérience credit_scoring_baseline) dans mlflow ui "
        "(http://localhost:5000) avant de choisir le modèle final."
    )


if __name__ == "__main__":
    main()