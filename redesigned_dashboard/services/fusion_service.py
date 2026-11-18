from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from redesigned_dashboard.services.model_loader import (
    load_calibrated_fusion_model,
)
from src.fusion.calibration import logit, sigmoid


def run_fusion_and_calibration(
    transaction_risk: float | None,
    behaviour_risk: float | None,
    device_risk: float | None,
    network_risk: float | None,
) -> dict[str, Any]:
    """
    Run the Level-1 Fusion Meta-Learner (Logistic Regression) and Platt Sigmoid Calibrator.

    Strictly requires all 4 orthogonal agent risk scores.
    Never fabricates values if any agent is missing.
    """
    missing_agents = []
    if transaction_risk is None:
        missing_agents.append("Transaction Agent")
    if behaviour_risk is None:
        missing_agents.append("Behaviour Agent")
    if device_risk is None:
        missing_agents.append("Device & Context Agent")
    if network_risk is None:
        missing_agents.append("Network Agent")

    if missing_agents:
        return {
            "status": "Incomplete Context",
            "is_fused": False,
            "raw_fusion_risk": None,
            "calibrated_probability": None,
            "missing_agents": missing_agents,
            "explanation": (
                f"Complete fusion pipeline requires all 4 orthogonal risk signals. "
                f"Missing: {', '.join(missing_agents)}. "
                f"To maintain academic integrity, missing agent inputs are not fabricated."
            ),
        }

    assert transaction_risk is not None
    assert behaviour_risk is not None
    assert device_risk is not None
    assert network_risk is not None

    # Validate score bounds
    scores = {
        "transaction_risk": float(transaction_risk),
        "behaviour_risk": float(behaviour_risk),
        "device_risk": float(device_risk),
        "network_risk": float(network_risk),
    }

    for name, s in scores.items():
        if not (0.0 <= s <= 1.0) or np.isnan(s):
            raise ValueError(f"Agent score {name} must be in [0.0, 1.0], got {s}")

    calibrated_model = load_calibrated_fusion_model()
    if calibrated_model is not None:
        features_df = pd.DataFrame([scores])
        raw_risk = float(calibrated_model.predict_raw_risk(features_df)[0])
        calibrated_prob = float(calibrated_model.predict_proba(features_df)[0])
    else:
        # Fallback to verified learned parameters if checkpoint fails
        # z = -9.3907 + 14.3944*tx + 0.4547*beh + 0.1562*dev - 2.7577*net
        z = (
            -9.39072675
            + 14.39442556 * scores["transaction_risk"]
            + 0.45472154 * scores["behaviour_risk"]
            + 0.15622056 * scores["device_risk"]
            - 2.75767101 * scores["network_risk"]
        )
        raw_risk = float(sigmoid(z))
        z_cal = 1.3224472876100504 * logit(raw_risk) - 5.493828336059362
        calibrated_prob = float(sigmoid(z_cal))

    # Bounded guarantee
    calibrated_prob = float(np.clip(calibrated_prob, 0.0, 1.0))
    raw_risk = float(np.clip(raw_risk, 0.0, 1.0))

    return {
        "status": "Completed",
        "is_fused": True,
        "raw_fusion_risk": raw_risk,
        "calibrated_probability": calibrated_prob,
        "raw_fusion_pct": round(raw_risk * 100.0, 2),
        "calibrated_prob_pct": round(calibrated_prob * 100.0, 2),
        "missing_agents": [],
        "explanation": "All 4 orthogonal signals successfully fused and Platt-calibrated.",
        "input_scores": scores,
    }

