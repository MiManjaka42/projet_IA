"""
Exporter automatiquement le meilleur modèle (AUC-ROC le plus élevé) parmi
toutes les expériences MLflow du projet.

Pourquoi un script dédié : automatiser la sélection évite de copier
manuellement un fichier au hasard depuis mlruns/, source d'erreur
("est-ce que j'ai bien pris le dernier run ? le meilleur run ?").

Contrairement à la version minimale du guide (qui ne cherche que dans une
seule expérience), ce script compare TOUS les runs de TOUTES les
expériences listées, pour permettre de choisir objectivement le meilleur
modèle même s'il vient de la baseline (credit_scoring_baseline) plutôt que
des modèles avancés (credit_scoring_rf_tuned).

Un fichier de provenance (models/model_provenance.json) est écrit à côté du
modèle exporté, pour tracer d'où vient exactement models/model.pkl
(run_id, expérience, nom du run, métriques) — sans ça, impossible de
retrouver après coup quel run a produit le modèle en production.

Usage :
    python -m src.models.export_model
    python -m src.models.export_model --experiments credit_scoring_baseline credit_scoring_rf_tuned
"""

import argparse
import json

import joblib
import mlflow.sklearn
from mlflow.tracking import MlflowClient

DEFAULT_EXPERIMENTS = ["credit_scoring_baseline", "credit_scoring_rf_tuned"]
MODEL_OUTPUT_PATH = "models/model.pkl"
PROVENANCE_OUTPUT_PATH = "models/model_provenance.json"


def find_best_run(client: MlflowClient, experiment_names: list[str]):
    """Cherche, parmi toutes les expériences données, le run avec le
    meilleur roc_auc. Retourne (best_run, experiment_name_du_run)."""

    best_run = None
    best_experiment_name = None

    for experiment_name in experiment_names:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            print(f"Attention : expérience '{experiment_name}' introuvable, ignorée.")
            continue

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.roc_auc DESC"],
            max_results=1,
        )
        if not runs:
            print(f"Attention : aucun run dans '{experiment_name}', ignorée.")
            continue

        candidate = runs[0]
        candidate_auc = candidate.data.metrics.get("roc_auc", float("-inf"))

        if best_run is None or candidate_auc > best_run.data.metrics.get(
            "roc_auc", float("-inf")
        ):
            best_run = candidate
            best_experiment_name = experiment_name

    if best_run is None:
        raise RuntimeError(
            "Aucun run trouvé dans les expériences données. "
            "Avez-vous bien exécuté train_baseline.py et train_advanced.py ?"
        )

    return best_run, best_experiment_name


def export_model(best_run, best_experiment_name: str) -> None:
    """Charge le modèle du meilleur run et le sauvegarde en .pkl, avec un
    fichier de provenance à côté."""

    model = mlflow.sklearn.load_model(f"runs:/{best_run.info.run_id}/model")
    joblib.dump(model, MODEL_OUTPUT_PATH)

    provenance = {
        "run_id": best_run.info.run_id,
        "run_name": best_run.data.tags.get("mlflow.runName"),
        "experiment_name": best_experiment_name,
        "metrics": dict(best_run.data.metrics),
        "params": dict(best_run.data.params),
    }
    with open(PROVENANCE_OUTPUT_PATH, "w") as f:
        json.dump(provenance, f, indent=2)

    print(f"Meilleur run sélectionné : '{provenance['run_name']}' "
          f"(expérience '{best_experiment_name}')")
    print(f"  roc_auc: {provenance['metrics'].get('roc_auc'):.4f}")
    print(f"Modèle exporté vers {MODEL_OUTPUT_PATH}")
    print(f"Provenance tracée dans {PROVENANCE_OUTPUT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exporter le meilleur modèle MLflow (AUC-ROC max)."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=DEFAULT_EXPERIMENTS,
        help="Liste des expériences MLflow à comparer (par défaut : toutes).",
    )
    args = parser.parse_args()

    client = MlflowClient()
    best_run, best_experiment_name = find_best_run(client, args.experiments)
    export_model(best_run, best_experiment_name)


if __name__ == "__main__":
    main()