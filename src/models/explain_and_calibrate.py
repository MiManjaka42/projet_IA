import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

MODEL_PATH = "models/model.pkl"
X_TEST_PATH = "data/X_test.csv"
Y_TEST_PATH = "data/y_test.csv"

SHAP_SUMMARY_PLOT_PATH = "reports/shap_summary.png"
THRESHOLD_OUTPUT_PATH = "models/decision_threshold.json"
COST_FALSE_NEGATIVE = 5
COST_FALSE_POSITIVE = 1


def load_artifacts() -> tuple:
    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(X_TEST_PATH, index_col=0)
    y_test = pd.read_csv(Y_TEST_PATH, index_col=0).iloc[:, 0]
    return model, X_test, y_test


def run_shap_analysis(model, X_test: pd.DataFrame) -> None:

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        values_for_positive_class = shap_values[1]
    elif shap_values.ndim == 3:
        values_for_positive_class = shap_values[:, :, 1]
    else:
        values_for_positive_class = shap_values

    plt.figure()
    shap.summary_plot(values_for_positive_class, X_test, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_SUMMARY_PLOT_PATH, dpi=150)
    plt.close()

    print(f"Summary plot SHAP sauvegardé dans {SHAP_SUMMARY_PLOT_PATH}")


def find_optimal_threshold(
    y_test: pd.Series,
    y_proba: np.ndarray,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> tuple[float, float]:
    
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []

    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        fn = ((y_pred_t == 0) & (y_test == 1)).sum()
        fp = ((y_pred_t == 1) & (y_test == 0)).sum()
        costs.append(cost_fn * fn + cost_fp * fp)

    best_idx = int(np.argmin(costs))
    best_threshold = float(thresholds[best_idx])
    best_cost = float(costs[best_idx])

    default_cost = costs[thresholds.tolist().index(
        min(thresholds, key=lambda t: abs(t - 0.5))
    )]

    print(
        f"Seuil optimal (coût métier minimal) : {best_threshold:.2f} "
        f"(coût={best_cost:.0f}, vs coût={default_cost:.0f} au seuil 0.5)"
    )

    return best_threshold, best_cost


def save_threshold(best_threshold: float, best_cost: float) -> None:
    payload = {
        "optimal_threshold": best_threshold,
        "cost_at_optimal_threshold": best_cost,
        "cost_false_negative": COST_FALSE_NEGATIVE,
        "cost_false_positive": COST_FALSE_POSITIVE,
        "note": (
            "Seuil calculé sur data/X_test.csv / y_test.csv avec des coûts "
            "d'exemple (à recalibrer avec les vrais chiffres métier). "
            "Utilisé par src/models/decision_rule.py."
        ),
    }
    with open(THRESHOLD_OUTPUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Seuil optimal sauvegardé dans {THRESHOLD_OUTPUT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Calibrate the decision threshold without generating SHAP plots.",
    )
    args = parser.parse_args()

    model, X_test, y_test = load_artifacts()

    if not args.skip_shap:
        run_shap_analysis(model, X_test)

    y_proba = model.predict_proba(X_test)[:, 1]
    best_threshold, best_cost = find_optimal_threshold(y_test, y_proba)
    save_threshold(best_threshold, best_cost)


if __name__ == "__main__":
    main()