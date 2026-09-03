"""
Règle de décision business — traduit une probabilité de défaut en décision
métier (accordé / accordé sous condition / refusé).

Pourquoi séparer ce fichier du modèle : la probabilité que sort le modèle
est une valeur continue (ex: 0.23). L'institution a besoin d'une décision
(accorder ou non). En isolant cette logique ici, on peut **changer les
seuils sans ré-entraîner le modèle** — utile si l'appétit au risque de
l'institution change.

Deux jeux de seuils possibles :
  - DEFAULT_THRESHOLDS : seuils fixes raisonnables par défaut (0.10 / 0.30),
    utilisables même si l'optimisation par coût métier n'a pas encore été
    faite.
  - Seuils dérivés de models/decision_threshold.json (produit par
    src/models/explain_and_calibrate.py) : le seuil qui minimise le coût
    métier réel (faux négatifs vs faux positifs), à privilégier une fois
    disponible.
"""

import json
from dataclasses import dataclass

DECISION_THRESHOLD_PATH = "models/decision_threshold.json"


@dataclass
class DecisionThresholds:
    approve_below: float = 0.10
    reject_at_or_above: float = 0.30


DEFAULT_THRESHOLDS = DecisionThresholds()


def load_calibrated_thresholds(
    margin: float = 0.10,
) -> DecisionThresholds:
    """Construit des seuils de décision à partir du seuil optimal calculé
    par explain_and_calibrate.py (optimisation par coût métier).

    Le seuil optimal sert de frontière "refusé" ; on ouvre une zone
    "accordé sous condition" en dessous (marge de precaution), plutôt que
    de trancher tout en binaire — cohérent avec le comportement à 2 seuils
    du guide.

    Si le fichier n'existe pas encore (explain_and_calibrate.py pas encore
    exécuté), retombe sur DEFAULT_THRESHOLDS.
    """
    try:
        with open(DECISION_THRESHOLD_PATH) as f:
            payload = json.load(f)
        optimal = payload["optimal_threshold"]
        return DecisionThresholds(
            approve_below=max(optimal - margin, 0.0),
            reject_at_or_above=optimal,
        )
    except FileNotFoundError:
        print(
            f"Attention : {DECISION_THRESHOLD_PATH} introuvable, "
            "utilisation des seuils par défaut. Exécutez "
            "src/models/explain_and_calibrate.py pour calibrer un seuil "
            "optimal par coût métier."
        )
        return DEFAULT_THRESHOLDS


def decide(
    probability_default: float, thresholds: DecisionThresholds = DEFAULT_THRESHOLDS
) -> str:
    """Traduit une probabilité de défaut en décision métier."""
    if probability_default < thresholds.approve_below:
        return "accordé"
    elif probability_default < thresholds.reject_at_or_above:
        return "accordé sous condition"
    else:
        return "refusé"