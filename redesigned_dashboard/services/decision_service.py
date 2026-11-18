from __future__ import annotations

from typing import Any

from redesigned_dashboard.services.model_loader import load_decision_engine
from src.decision.decision_engine import DecisionEngine, DecisionResult, DecisionState


def evaluate_decision(
    calibrated_probability: float,
    agent_risks: dict[str, float] | None = None,
) -> DecisionResult:
    """
    Apply the Tri-State Decision Policy (NORMAL / REVIEW / BLOCK) to a calibrated probability.

    Thresholds:
    - NORMAL: p < 0.0900 (Simulated Approval (Normal Baseline))
    - REVIEW: 0.0900 <= p < 0.1520 (Simulated Step-Up Authentication Recommendation)
    - BLOCK:  p >= 0.1520 (Simulated Decline (High Risk))
    """
    engine = load_decision_engine()
    if engine is None:
        # Fallback to default vetted thresholds
        engine = DecisionEngine(review_threshold=0.0900, block_threshold=0.1520)

    return engine.decide(
        calibrated_probability=calibrated_probability,
        agent_risks=agent_risks,
    )

