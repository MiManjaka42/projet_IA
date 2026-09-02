"""
Modèle baseline — régression logistique, avec tracking MLflow.

Pourquoi commencer par une régression logistique : c'est un modèle simple
et interprétable qui sert de référence. Si un modèle plus complexe (Étape
2.4) ne fait pas mieux que cette baseline, ce n'est pas la peine de le
garder.

class_weight="balanced" : sans ça, un modèle qui prédit toujours "pas de
défaut" obtiendrait déjà ~93% d'accuracy sur ce dataset déséquilibré (voir
taux positif ~0.067 mesuré à l'étape de feature engineering), sans avoir
rien appris d'utile. Ce paramètre pénalise davantage les erreurs sur la
classe minoritaire (les vrais défauts), ce qui est exactement ce qui compte
métier (rater un défaut coûte plus cher que refuser un bon client).

Usage :
    python -m src.models.train_baseline

Prérequis : avoir déjà exécuté `python -m src.features.build_features`
(ce script lit data/X_train.csv, X_test.csv, y_train.csv, y_test.csv).
"""

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

X_TRAIN_PATH = "data/X_train.csv"
X_TEST_PATH = "data/X_test.csv"
Y_TRAIN_PATH = "data/y_train.csv"
Y_TEST_PATH = "data/y_test.csv"

EXPERIMENT_NAME = "credit_scoring_baseline"
RUN_NAME = "logreg_baseline"

MODEL_PARAMS = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": 42,
}


def load_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Charge les artefacts produits par src/features/build_features.py."""
    X_train = pd.read_csv(X_TRAIN_PATH, index_col=0)
    X_test = pd.read_csv(X_TEST_PATH, index_col=0)
    y_train = pd.read_csv(Y_TRAIN_PATH, index_col=0).iloc[:, 0]
    y_test = pd.read_csv(Y_TEST_PATH, index_col=0).iloc[:, 0]
    return X_train, X_test, y_train, y_test


def train_and_log(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> LogisticRegression:
    """Entraîne la régression logistique baseline et logge tout dans MLflow."""

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=RUN_NAME):
        model = LogisticRegression(**MODEL_PARAMS)
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        metrics = {
            "roc_auc": roc_auc_score(y_test, y_proba),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }

        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"Run '{RUN_NAME}' loggé dans l'expérience '{EXPERIMENT_NAME}'")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")

    return model


def main() -> None:
    X_train, X_test, y_train, y_test = load_features()
    train_and_log(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()