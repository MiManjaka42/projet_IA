"""
Interprétabilité (SHAP) et optimisation du seuil de décision par coût métier.

Pourquoi SHAP : un modèle de type "boîte noire" (Random Forest) donne une
prédiction sans expliquer pourquoi. Pour un crédit refusé, l'institution
(et parfois la réglementation) doit pouvoir dire *pourquoi*. SHAP attribue
à chaque feature sa contribution à la prédiction, pour chaque client
individuellement, et permet aussi une vue globale (quelles features pèsent
le plus en moyenne).

Pourquoi optimiser le seuil par coût métier plutôt qu'un seuil arbitraire
(0.5) : rater un vrai défaut (faux négatif) coûte généralement plus cher
qu'un refus abusif (faux positif). On teste tous les seuils possibles et on
choisit celui qui minimise le coût total. cost_fn/cost_fp sont des valeurs
d'exemple (ratio 5:1, un défaut raté coûte 5x plus cher qu'un refus abusif)
— à recalibrer avec les vrais chiffres de l'institution avant mise en
production réelle.

Ce script part du modèle déjà exporté par export_model.py
(models/model.pkl), pas d'un run MLflow, pour rester utilisable même
longtemps après l'entraînement.

Usage :
    python -m src.models.explain_and_calibrate
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")  # pas d'affichage interactif, on sauvegarde en fichier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

MODEL_PATH = "models/model.pkl"
X_TEST_PATH = "data/X_test.csv"
Y_TEST_PATH = "data/y_test.csv"

SHAP_SUMMARY_PLOT_PATH = "reports/shap_summary.png"
THRESHOLD_OUTPUT_PATH = "models/decision_threshold.json"

# Coûts métier relatifs (à calibrer avec les vrais chiffres de l'institution) :
# rater un défaut (faux négatif) coûte 5x plus cher qu'un refus abusif (faux positif).
COST_FALSE_NEGATIVE = 5
COST_FALSE_POSITIVE = 1


def load_artifacts() -> tuple:
    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(X_TEST_PATH, index_col=0)
    y_test = pd.read_csv(Y_TEST_PATH, index_col=0).iloc[:, 0]
    return model, X_test, y_test


def run_shap_analysis(model, X_test: pd.DataFrame) -> None:
    """Calcule les valeurs SHAP et sauvegarde un summary plot (impact
    global de chaque feature sur la prédiction)."""

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Selon la version de shap et du modèle, shap_values pour un
    # classifieur binaire peut être :
    #   - une liste [array_classe_0, array_classe_1] (anciennes versions)
    #   - un tableau numpy 3D (n_samples, n_features, n_classes) (shap récent)
    # Dans les deux cas, on veut la classe positive (probabilité de défaut).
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
    """Teste tous les seuils possibles et retourne celui qui minimise le
    coût métier total (cost_fn * faux négatifs + cost_fp * faux positifs)."""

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
    model, X_test, y_test = load_artifacts()

    run_shap_analysis(model, X_test)

    y_proba = model.predict_proba(X_test)[:, 1]
    best_threshold, best_cost = find_optimal_threshold(y_test, y_proba)
    save_threshold(best_threshold, best_cost)


if __name__ == "__main__":
    main()