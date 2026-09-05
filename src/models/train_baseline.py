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