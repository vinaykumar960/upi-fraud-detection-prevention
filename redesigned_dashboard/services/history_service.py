from __future__ import annotations

from datetime import datetime
from typing import Any
import uuid

import pandas as pd
import streamlit as st


SESSION_KEY = "prediction_history"


# In-memory fallback if run outside Streamlit runtime
_FALLBACK_HISTORY: list[dict[str, Any]] = []


def init_history() -> list[dict[str, Any]]:
    """Initialize session prediction history list if not present."""
    try:
        if SESSION_KEY not in st.session_state:
            st.session_state[SESSION_KEY] = []
        return st.session_state[SESSION_KEY]
    except Exception:
        return _FALLBACK_HISTORY


def add_prediction_record(
    amount: float,
    transaction_type: str,
    step: int,
    sender_id: str,
    receiver_id: str,
    transaction_risk: float | None,
    behaviour_risk: float | None,
    device_risk: float | None,
    network_risk: float | None,
    raw_fusion_risk: float | None,
    calibrated_probability: float | None,
    decision: str,
    reason_code: str,
    contributing_signal: str | None = None,
    source: str = "Interactive Input",
) -> dict[str, Any]:
    """Add a prediction record to session state history."""
    history = init_history()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ref_id = f"TX-{uuid.uuid4().hex[:8].upper()}"

    record = {
        "timestamp": now_str,
        "reference_id": ref_id,
        "source": source,
        "step": int(step),
        "sender_id": str(sender_id) if sender_id else "N/A",
        "receiver_id": str(receiver_id) if receiver_id else "N/A",
        "type": str(transaction_type),
        "amount": float(amount),
        "transaction_risk": round(transaction_risk, 4) if transaction_risk is not None else None,
        "behaviour_risk": round(behaviour_risk, 4) if behaviour_risk is not None else None,
        "device_risk": round(device_risk, 4) if device_risk is not None else None,
        "network_risk": round(network_risk, 4) if network_risk is not None else None,
        "fusion_risk": round(raw_fusion_risk, 4) if raw_fusion_risk is not None else None,
        "calibrated_probability": round(calibrated_probability, 6) if calibrated_probability is not None else None,
        "risk_percentage": round(calibrated_probability * 100.0, 2) if calibrated_probability is not None else None,
        "decision": str(decision),
        "reason_code": str(reason_code),
        "contributing_signal": str(contributing_signal) if contributing_signal else "N/A",
    }

    # Prepend to display newest first
    history.insert(0, record)
    return record


def get_history_df() -> pd.DataFrame:
    """Return session prediction history as a pandas DataFrame."""
    history = init_history()
    if not history:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "reference_id",
                "source",
                "step",
                "sender_id",
                "receiver_id",
                "type",
                "amount",
                "transaction_risk",
                "behaviour_risk",
                "device_risk",
                "network_risk",
                "fusion_risk",
                "calibrated_probability",
                "risk_percentage",
                "decision",
                "reason_code",
                "contributing_signal",
            ]
        )
    return pd.DataFrame(history)


def clear_history() -> None:
    """Clear all session prediction history."""
    try:
        st.session_state[SESSION_KEY] = []
    except Exception:
        _FALLBACK_HISTORY.clear()


def export_history_csv() -> bytes:
    """Export prediction history DataFrame as CSV bytes."""
    df = get_history_df()
    return df.to_csv(index=False).encode("utf-8")
