from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
import torch

from src.agents.behaviour_agent import BehaviourAgent
from src.agents.device_agent import DeviceContextAgent
from src.agents.network_agent import NetworkAgent
from src.agents.transaction_agent import TransactionAgent
from src.decision.decision_engine import DecisionEngine, DecisionEngineConfig
from src.features.network_features import NetworkFeatureScaler
from src.fusion.calibration import CalibratedFusionModel
from src.fusion.fusion_model import FusionMetaLearner

# Resolve project root dynamically
SERVICE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVICE_DIR.parent.parent

# Model Paths
TRANSACTION_MODEL_PATH = PROJECT_ROOT / "models" / "transaction" / "transaction_xgboost.joblib"
BEHAVIOUR_MODEL_PATH = PROJECT_ROOT / "models" / "behaviour" / "behaviour_gru.pt"
BEHAVIOUR_SCALER_PATH = PROJECT_ROOT / "models" / "behaviour" / "behaviour_scaler.joblib"
DEVICE_MODEL_PATH = PROJECT_ROOT / "models" / "device" / "device_context_agent.joblib"
DEVICE_TRANSFORMER_PATH = PROJECT_ROOT / "models" / "device" / "device_feature_transformer.joblib"
NETWORK_MODEL_PATH = PROJECT_ROOT / "models" / "network" / "network_graphsage_agent.pt"
NETWORK_SCALER_PATH = PROJECT_ROOT / "models" / "network" / "network_feature_scaler.joblib"
FUSION_MODEL_PATH = PROJECT_ROOT / "models" / "fusion" / "fusion_model.joblib"
CALIBRATED_FUSION_MODEL_PATH = PROJECT_ROOT / "models" / "fusion" / "calibrated_fusion_model.joblib"
DECISION_CONFIG_PATH = PROJECT_ROOT / "models" / "decision" / "decision_config.json"
DECISION_MODEL_PATH = PROJECT_ROOT / "models" / "decision" / "decision_engine.joblib"

# Artifact Paths
FINAL_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "final_test_metrics.json"
CALIBRATION_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "calibration_metrics.json"
FUSION_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "fusion_metrics.json"
FINAL_PREDICTIONS_PATH = PROJECT_ROOT / "artifacts" / "predictions" / "final_test_predictions.csv"


@st.cache_data(show_spinner=False)
def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hash of a file for integrity verification (cached for performance)."""
    if not path.exists():
        return "FILE_NOT_FOUND"
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


# ---------------------------------------------------------------------
# Cached Model Resources
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_transaction_agent() -> TransactionAgent | None:
    if not TRANSACTION_MODEL_PATH.exists():
        return None
    try:
        return TransactionAgent.load(TRANSACTION_MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load TransactionAgent: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_behaviour_agent() -> BehaviourAgent | None:
    if not BEHAVIOUR_MODEL_PATH.exists():
        return None
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return BehaviourAgent.load(BEHAVIOUR_MODEL_PATH, device=device)
    except Exception as e:
        st.error(f"Failed to load BehaviourAgent: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_behaviour_scaler() -> Any | None:
    if not BEHAVIOUR_SCALER_PATH.exists():
        return None
    try:
        return joblib.load(BEHAVIOUR_SCALER_PATH)
    except Exception as e:
        st.error(f"Failed to load BehaviourFeatureScaler: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_device_agent() -> DeviceContextAgent | None:
    if not DEVICE_MODEL_PATH.exists():
        return None
    try:
        return DeviceContextAgent.load(DEVICE_MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load DeviceContextAgent: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_device_feature_transformer() -> Any | None:
    if not DEVICE_TRANSFORMER_PATH.exists():
        return None
    try:
        return joblib.load(DEVICE_TRANSFORMER_PATH)
    except Exception as e:
        st.error(f"Failed to load DeviceFeatureTransformer: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_network_agent_and_scaler() -> tuple[NetworkAgent | None, NetworkFeatureScaler | None]:
    if not NETWORK_MODEL_PATH.exists() or not NETWORK_SCALER_PATH.exists():
        return None, None
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        agent = NetworkAgent.load_model(NETWORK_MODEL_PATH, device=device)
        scaler = joblib.load(NETWORK_SCALER_PATH)
        return agent, scaler
    except Exception as e:
        st.error(f"Failed to load NetworkAgent: {e}")
        return None, None


@st.cache_resource(show_spinner=False)
def load_calibrated_fusion_model() -> CalibratedFusionModel | None:
    if not CALIBRATED_FUSION_MODEL_PATH.exists():
        return None
    try:
        return CalibratedFusionModel.load(CALIBRATED_FUSION_MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load CalibratedFusionModel: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_fusion_meta_learner() -> FusionMetaLearner | None:
    if not FUSION_MODEL_PATH.exists():
        return None
    try:
        return FusionMetaLearner.load(FUSION_MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load FusionMetaLearner: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_decision_engine() -> DecisionEngine | None:
    if not DECISION_CONFIG_PATH.exists():
        return None
    try:
        return DecisionEngine.load_config(DECISION_CONFIG_PATH)
    except Exception as e:
        st.error(f"Failed to load DecisionEngine: {e}")
        return None


# ---------------------------------------------------------------------
# Cached Data & Metrics
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_final_test_metrics() -> dict[str, Any] | None:
    if not FINAL_METRICS_PATH.exists():
        return None
    with open(FINAL_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_calibration_metrics() -> dict[str, Any] | None:
    if not CALIBRATION_METRICS_PATH.exists():
        return None
    with open(CALIBRATION_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_fusion_metrics() -> dict[str, Any] | None:
    if not FUSION_METRICS_PATH.exists():
        return None
    with open(FUSION_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_decision_config() -> dict[str, Any] | None:
    if not DECISION_CONFIG_PATH.exists():
        return None
    with open(DECISION_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_benchmark_step_timeseries() -> pd.DataFrame:
    """Aggregate quarantined test partition by chronological step (cached for instant performance)."""
    if not FINAL_PREDICTIONS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(FINAL_PREDICTIONS_PATH, usecols=["step", "isFraud", "amount", "decision"])
    agg = df.groupby("step").agg(
        total_tx=("isFraud", "count"),
        fraud_tx=("isFraud", "sum"),
        blocked_tx=("decision", lambda s: (s == "BLOCK").sum()),
        reviewed_tx=("decision", lambda s: (s == "REVIEW").sum()),
        total_amount=("amount", "sum"),
    ).reset_index()
    return agg


@st.cache_data(show_spinner=False)
def load_benchmark_test_predictions() -> pd.DataFrame | None:
    if not FINAL_PREDICTIONS_PATH.exists():
        return None
    df = pd.read_csv(FINAL_PREDICTIONS_PATH)
    if "calibrated_probability" in df.columns:
        df["risk_score"] = df["calibrated_probability"]
    elif "fusion_risk" in df.columns:
        df["risk_score"] = df["fusion_risk"]
    if "risk_score" in df.columns:
        df["risk_score_pct"] = (df["risk_score"] * 100.0).round(2)
    return df


@st.cache_data(show_spinner=False)
def get_model_status_summary() -> dict[str, dict[str, Any]]:
    """Return live status, architecture, and verification hashes for all models (cached for fast reruns)."""
    return {
        "Transaction Agent": {
            "algorithm": "XGBoost Classifier",
            "role": "Tabular transaction & cyclic time features",
            "file": str(TRANSACTION_MODEL_PATH.name),
            "exists": TRANSACTION_MODEL_PATH.exists(),
            "sha256": compute_file_sha256(TRANSACTION_MODEL_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(TRANSACTION_MODEL_PATH),
            "status": "Active" if TRANSACTION_MODEL_PATH.exists() else "Missing",
        },
        "Behaviour Agent": {
            "algorithm": "GRU Recurrent Neural Network",
            "role": "Historical sequential velocity bursts (seq len=5)",
            "file": str(BEHAVIOUR_MODEL_PATH.name),
            "exists": BEHAVIOUR_MODEL_PATH.exists(),
            "sha256": compute_file_sha256(BEHAVIOUR_MODEL_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(BEHAVIOUR_MODEL_PATH),
            "status": "Active" if BEHAVIOUR_MODEL_PATH.exists() else "Missing",
        },
        "Device & Context Agent": {
            "algorithm": "Hybrid Ensemble (70% XGBoost + 30% Isolation Forest)",
            "role": "Contextual hardware & session anomaly scoring",
            "file": str(DEVICE_MODEL_PATH.name),
            "exists": DEVICE_MODEL_PATH.exists(),
            "sha256": compute_file_sha256(DEVICE_MODEL_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(DEVICE_MODEL_PATH),
            "status": "Active" if DEVICE_MODEL_PATH.exists() else "Missing",
        },
        "Network Agent": {
            "algorithm": "GraphSAGE (Graph Neural Network)",
            "role": "Bipartite transaction graph & mule entity clustering",
            "file": str(NETWORK_MODEL_PATH.name),
            "exists": NETWORK_MODEL_PATH.exists(),
            "sha256": compute_file_sha256(NETWORK_MODEL_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(NETWORK_MODEL_PATH),
            "status": "Active" if NETWORK_MODEL_PATH.exists() else "Missing",
        },
        "Fusion Meta-Learner": {
            "algorithm": "Regularized Logistic Regression (C=0.1, L2)",
            "role": "Combines 4 agent risk signals into uncalibrated logit",
            "file": str(FUSION_MODEL_PATH.name),
            "exists": FUSION_MODEL_PATH.exists(),
            "sha256": compute_file_sha256(FUSION_MODEL_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(FUSION_MODEL_PATH),
            "status": "Locked" if FUSION_MODEL_PATH.exists() else "Missing",
        },
        "Platt Calibrator": {
            "algorithm": "Sigmoid Logit Probability Calibration",
            "role": "Maps raw log-odds to estimated fraud probability using calibration data",
            "file": str(CALIBRATED_FUSION_MODEL_PATH.name),
            "exists": CALIBRATED_FUSION_MODEL_PATH.exists(),
            "sha256": compute_file_sha256(CALIBRATED_FUSION_MODEL_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(CALIBRATED_FUSION_MODEL_PATH),
            "status": "Locked" if CALIBRATED_FUSION_MODEL_PATH.exists() else "Missing",
        },
        "Decision Engine": {
            "algorithm": "Deterministic Tri-State Rule Engine",
            "role": "Maps calibrated probability to NORMAL / REVIEW / BLOCK",
            "file": str(DECISION_CONFIG_PATH.name),
            "exists": DECISION_CONFIG_PATH.exists(),
            "sha256": compute_file_sha256(DECISION_CONFIG_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(DECISION_CONFIG_PATH),
            "status": "Locked" if DECISION_CONFIG_PATH.exists() else "Missing",
        },
        "Behaviour Feature Scaler": {
            "algorithm": "BehaviourFeatureScaler (Standardization)",
            "role": "Standardizes 11 temporal sequence features on BankSim training split",
            "file": str(BEHAVIOUR_SCALER_PATH.name),
            "exists": BEHAVIOUR_SCALER_PATH.exists(),
            "sha256": compute_file_sha256(BEHAVIOUR_SCALER_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(BEHAVIOUR_SCALER_PATH),
            "status": "Active" if BEHAVIOUR_SCALER_PATH.exists() else "Missing",
        },
        "Device Feature Transformer": {
            "algorithm": "DeviceFeatureTransformer (Imputation and Frequency Encoding)",
            "role": "Imputes IEEE-CIS hardware fields and frequency maps on training split",
            "file": str(DEVICE_TRANSFORMER_PATH.name),
            "exists": DEVICE_TRANSFORMER_PATH.exists(),
            "sha256": compute_file_sha256(DEVICE_TRANSFORMER_PATH)[:16] + "...",
            "full_sha256": compute_file_sha256(DEVICE_TRANSFORMER_PATH),
            "status": "Active" if DEVICE_TRANSFORMER_PATH.exists() else "Missing",
        },
    }

