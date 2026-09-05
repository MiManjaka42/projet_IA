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

    if probability_default < thresholds.approve_below:
        return "accordé"
    elif probability_default < thresholds.reject_at_or_above:
        return "accordé sous condition"
    else:
        return "refusé"