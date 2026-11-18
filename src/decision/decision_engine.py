from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

# Strict test partition upper bound
MAX_ALLOWED_STEP: int = 631

# Default vetted thresholds selected on training fold (steps 522-580)
DEFAULT_REVIEW_THRESHOLD: float = 0.0900
DEFAULT_BLOCK_THRESHOLD: float = 0.1520

# Locked Agent Feature Names for Reason Code Attribution
RISK_FEATURE_NAMES: list[str] = [
    "transaction_risk",
    "behaviour_risk",
    "device_risk",
    "network_risk",
]

# Reason Code Mapping
REASON_CODE_MAP: dict[str, str] = {
    "transaction_risk": "HIGH_TRANSACTION_RISK",
    "behaviour_risk": "HIGH_BEHAVIOUR_RISK",
    "device_risk": "HIGH_DEVICE_RISK",
    "network_risk": "HIGH_NETWORK_RISK",
}

REASON_DESC_MAP: dict[str, str] = {
    "transaction_risk": "Transaction risk score is elevated relative to baseline volume and velocity patterns.",
    "behaviour_risk": "User behavioural risk profile diverges significantly from historical activity sequences.",
    "device_risk": "Device and context fingerprint indicates unrecognized hardware or suspicious session signals.",
    "network_risk": "Network graph topology indicates association with high-risk payment entity clusters.",
}


class DecisionState(str, Enum):
    """Deterministic decision states produced by the Decision Engine."""
    NORMAL = "NORMAL"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


@dataclass
class DecisionEngineConfig:
    """Configuration schema for DecisionEngine thresholds and metadata."""
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD
    block_threshold: float = DEFAULT_BLOCK_THRESHOLD
    version: str = "1.0.0"
    calibrated_model_source: str = "models/fusion/calibrated_fusion_model.joblib"
    selection_methodology: str = (
        "Empirical trade-off optimization on chronological training fold (steps 522-580). "
        "Block threshold set at 0.1520 to maximize training-fold F1 score (0.4422). "
        "Review threshold set at 0.0900 based on the measurable precision/alert-volume trade-off elbow."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionEngineConfig:
        return cls(
            review_threshold=float(data["review_threshold"]),
            block_threshold=float(data["block_threshold"]),
            version=str(data.get("version", "1.0.0")),
            calibrated_model_source=str(data.get("calibrated_model_source", "")),
            selection_methodology=str(data.get("selection_methodology", "")),
        )


@dataclass
class DecisionResult:
    """Single transaction decision payload."""
    calibrated_probability: float
    decision: DecisionState
    review_threshold: float
    block_threshold: float
    reason_code: str
    reason: str
    contributing_signal: Optional[str] = None
    contributing_signal_score: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrated_probability": float(self.calibrated_probability),
            "decision": self.decision.value,
            "review_threshold": float(self.review_threshold),
            "block_threshold": float(self.block_threshold),
            "reason_code": self.reason_code,
            "reason": self.reason,
            "contributing_signal": self.contributing_signal,
            "contributing_signal_score": (
                float(self.contributing_signal_score)
                if self.contributing_signal_score is not None
                else None
            ),
        }


class DecisionEngine:
    """
    Production Decision Engine for UPI Fraud Detection.

    Consumes ONLY the calibrated fraud probability produced by the Platt-calibrated
    Fusion model (CalibratedFusionModel). Does NOT consume raw fusion_risk.

    Produces three deterministic decisions:
    - NORMAL: calibrated_probability < review_threshold
              (Seamless simulated approval for low-risk genuine users)
    - REVIEW: review_threshold <= calibrated_probability < block_threshold
              (Simulated Step-Up Authentication Recommendation / manual fraud investigation)
    - BLOCK : calibrated_probability >= block_threshold
              (Immediate simulated decline of high-confidence fraud attempts)

    Guarantees:
    - Threshold hierarchy: 0.0 <= review_threshold < block_threshold <= 1.0
    - Full input probability validation (finite, in [0.0, 1.0], not NaN)
    - Strict test partition isolation (steps 632-743 locked)
    - Deterministic, explainable reason code assignment based on strongest risk signal
    """

    def __init__(
        self,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
        config: Optional[DecisionEngineConfig] = None,
    ) -> None:
        if config is not None:
            self.config = config
            self.review_threshold = float(config.review_threshold)
            self.block_threshold = float(config.block_threshold)
        else:
            self.review_threshold = float(review_threshold)
            self.block_threshold = float(block_threshold)
            self.config = DecisionEngineConfig(
                review_threshold=self.review_threshold,
                block_threshold=self.block_threshold,
            )

        self._validate_thresholds()

    def _validate_thresholds(self) -> None:
        """Enforce strict threshold bounds and ordering."""
        r_th = self.review_threshold
        b_th = self.block_threshold

        if np.isnan(r_th) or np.isnan(b_th):
            raise ValueError(f"Thresholds must not be NaN: review={r_th}, block={b_th}")

        if not (0.0 <= r_th <= 1.0):
            raise ValueError(
                f"review_threshold must be in range [0.0, 1.0], got {r_th}"
            )
        if not (0.0 <= b_th <= 1.0):
            raise ValueError(
                f"block_threshold must be in range [0.0, 1.0], got {b_th}"
            )
        if r_th >= b_th:
            raise ValueError(
                f"Threshold ordering violation: review_threshold ({r_th}) must be "
                f"strictly less than block_threshold ({b_th})"
            )

    @staticmethod
    def _validate_probability(prob: float | np.ndarray) -> None:
        """Validate that a probability value or array is valid and in [0.0, 1.0]."""
        p_arr = np.asarray(prob, dtype=np.float64)
        if np.isnan(p_arr).any():
            raise ValueError("Calibrated probability contains NaN values")
        if np.isinf(p_arr).any():
            raise ValueError("Calibrated probability contains infinite values")
        if (p_arr < 0.0).any():
            raise ValueError(
                f"Calibrated probability out of bounds (< 0.0): min={p_arr.min()}"
            )
        if (p_arr > 1.0).any():
            raise ValueError(
                f"Calibrated probability out of bounds (> 1.0): max={p_arr.max()}"
            )

    @staticmethod
    def _validate_partition(df: pd.DataFrame) -> None:
        """Enforce test partition isolation (steps 632-743 locked)."""
        if "step" in df.columns:
            max_step = int(df["step"].max())
            if max_step > MAX_ALLOWED_STEP:
                raise ValueError(
                    f"CRITICAL TEST PARTITION LEAKAGE: Step {max_step} exceeds maximum "
                    f"allowed step {MAX_ALLOWED_STEP}. Test partition (632-743) is locked!"
                )

    def _resolve_reason(
        self,
        decision: DecisionState,
        agent_risks: Optional[dict[str, float]] = None,
    ) -> tuple[str, str, Optional[str], Optional[float]]:
        """
        Derive explainable reason code without adding another ML model.
        Pinpoints the strongest contributing risk signal among locked agents.
        """
        if decision == DecisionState.NORMAL:
            return "LOW_FRAUD_RISK", "Transaction risk falls below the alert review threshold.", None, None

        if agent_risks:
            # Find the strongest contributing agent risk signal
            valid_risks = {
                k: float(v)
                for k, v in agent_risks.items()
                if k in RISK_FEATURE_NAMES and not np.isnan(v)
            }
            if valid_risks:
                top_signal = max(valid_risks.items(), key=lambda item: item[1])
                signal_name, signal_val = top_signal
                reason_code = REASON_CODE_MAP.get(signal_name, "ELEVATED_FRAUD_RISK")
                prefix = "ACTION: SIMULATED DECLINE. " if decision == DecisionState.BLOCK else "ACTION: SIMULATED STEP-UP REVIEW. "
                desc = prefix + REASON_DESC_MAP.get(signal_name, f"Strongest risk indicator: {signal_name}={signal_val:.4f}.")
                return reason_code, desc, signal_name, signal_val

        # Fallback if specific agent risk signals are not provided
        if decision == DecisionState.BLOCK:
            return (
                "HIGH_FRAUD_PROBABILITY",
                "ACTION: SIMULATED DECLINE. Calibrated fraud probability exceeds the block threshold.",
                None,
                None,
            )
        else:
            return (
                "SUSPICIOUS_FRAUD_PROBABILITY",
                "ACTION: SIMULATED STEP-UP REVIEW. Calibrated fraud probability exceeds the review threshold.",
                None,
                None,
            )

    def decide(
        self,
        calibrated_probability: float,
        agent_risks: Optional[dict[str, float]] = None,
    ) -> DecisionResult:
        """
        Make a deterministic fraud decision for a single transaction.

        Args:
            calibrated_probability: Platt-calibrated fraud probability in [0.0, 1.0].
            agent_risks: Optional dictionary of agent risk scores for reason code attribution.

        Returns:
            DecisionResult containing calibrated_probability, decision, thresholds, and reason.
        """
        self._validate_probability(calibrated_probability)
        prob = float(calibrated_probability)

        if prob < self.review_threshold:
            decision = DecisionState.NORMAL
        elif prob < self.block_threshold:
            decision = DecisionState.REVIEW
        else:
            decision = DecisionState.BLOCK

        reason_code, reason, sig_name, sig_val = self._resolve_reason(decision, agent_risks)

        return DecisionResult(
            calibrated_probability=prob,
            decision=decision,
            review_threshold=self.review_threshold,
            block_threshold=self.block_threshold,
            reason_code=reason_code,
            reason=reason,
            contributing_signal=sig_name,
            contributing_signal_score=sig_val,
        )

    def decide_batch(
        self,
        calibrated_probabilities: Union[np.ndarray, list[float], pd.Series],
        agent_risks_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Make deterministic decisions for a batch of calibrated probabilities.

        Args:
            calibrated_probabilities: 1D array/series of calibrated probabilities.
            agent_risks_df: Optional DataFrame containing agent risk features.

        Returns:
            pd.DataFrame with decision results.
        """
        p_arr = np.asarray(calibrated_probabilities, dtype=np.float64).ravel()
        self._validate_probability(p_arr)

        decisions = np.full(len(p_arr), DecisionState.NORMAL.value, dtype=object)
        decisions[(p_arr >= self.review_threshold) & (p_arr < self.block_threshold)] = DecisionState.REVIEW.value
        decisions[p_arr >= self.block_threshold] = DecisionState.BLOCK.value

        result_df = pd.DataFrame(
            {
                "calibrated_probability": p_arr,
                "decision": decisions,
                "review_threshold": self.review_threshold,
                "block_threshold": self.block_threshold,
            }
        )

        # Vectorized reason code assignment
        if agent_risks_df is not None:
            available_features = [col for col in RISK_FEATURE_NAMES if col in agent_risks_df.columns]
            if available_features:
                feature_vals = agent_risks_df[available_features].to_numpy(dtype=np.float64)
                max_indices = np.argmax(feature_vals, axis=1)
                top_features = np.array(available_features)[max_indices]
                max_scores = np.max(feature_vals, axis=1)

                reason_codes = np.full(len(p_arr), "LOW_FRAUD_RISK", dtype=object)
                alert_mask = p_arr >= self.review_threshold
                reason_codes[alert_mask] = [
                    REASON_CODE_MAP.get(feat, "ELEVATED_FRAUD_RISK")
                    for feat in top_features[alert_mask]
                ]

                result_df["reason_code"] = reason_codes
                result_df["contributing_signal"] = np.where(alert_mask, top_features, None)
                result_df["contributing_signal_score"] = np.where(alert_mask, max_scores, None)
                return result_df

        # Default reason codes if agent_risks_df not provided
        reason_codes = np.full(len(p_arr), "LOW_FRAUD_RISK", dtype=object)
        reason_codes[(p_arr >= self.review_threshold) & (p_arr < self.block_threshold)] = "SUSPICIOUS_FRAUD_PROBABILITY"
        reason_codes[p_arr >= self.block_threshold] = "HIGH_FRAUD_PROBABILITY"
        result_df["reason_code"] = reason_codes
        return result_df

    def process_dataframe(
        self,
        df: pd.DataFrame,
        prob_col: str = "fusion_prob_calibrated",
    ) -> pd.DataFrame:
        """
        Process a full predictions DataFrame, validating partition bounds and appending decisions.
        """
        self._validate_partition(df)

        if prob_col not in df.columns:
            raise ValueError(
                f"Missing required probability column '{prob_col}' in DataFrame. "
                "The Decision Engine must consume ONLY calibrated probabilities."
            )

        decisions_df = self.decide_batch(df[prob_col], agent_risks_df=df)

        out_df = df.copy()
        out_df["calibrated_probability"] = decisions_df["calibrated_probability"].values
        out_df["decision"] = decisions_df["decision"].values
        out_df["review_threshold"] = self.review_threshold
        out_df["block_threshold"] = self.block_threshold
        out_df["reason_code"] = decisions_df["reason_code"].values
        if "contributing_signal" in decisions_df.columns:
            out_df["contributing_signal"] = decisions_df["contributing_signal"].values
            out_df["contributing_signal_score"] = decisions_df["contributing_signal_score"].values

        return out_df

    def evaluate(
        self,
        df: pd.DataFrame,
        y_true_col: str = "isFraud",
        prob_col: str = "fusion_prob_calibrated",
    ) -> dict[str, Any]:
        """
        Compute comprehensive evaluation metrics for each decision state and overall system.

        Reports:
        - For each state (NORMAL, REVIEW, BLOCK):
            - number of transactions & percentage
            - fraud count & percentage of all fraud captured
            - precision, recall, false positives, false negatives, F1
        - Overall system (Alert = REVIEW + BLOCK vs NORMAL):
            - total transactions, total fraud cases
            - overall fraud recall, overall precision, overall F1
            - false-positive rate (FPR), alert volume
        """
        self._validate_partition(df)

        if prob_col not in df.columns:
            raise ValueError(f"Missing '{prob_col}' in DataFrame.")
        if y_true_col not in df.columns:
            raise ValueError(f"Missing ground truth column '{y_true_col}' in DataFrame.")

        scored_df = self.process_dataframe(df, prob_col=prob_col)
        y_true = scored_df[y_true_col].to_numpy(dtype=np.int8)
        decisions = scored_df["decision"].to_numpy()

        n_total = len(y_true)
        n_fraud = int(y_true.sum())
        n_genuine = n_total - n_fraud

        # State masks
        normal_mask = decisions == DecisionState.NORMAL.value
        review_mask = decisions == DecisionState.REVIEW.value
        block_mask = decisions == DecisionState.BLOCK.value
        alert_mask = review_mask | block_mask

        def _state_metrics(mask: np.ndarray, state_name: str) -> dict[str, Any]:
            n_state = int(mask.sum())
            pct_state = (n_state / n_total) * 100.0 if n_total > 0 else 0.0
            fraud_state = int(y_true[mask].sum())
            genuine_state = n_state - fraud_state

            # Fraud capture rate (% of all frauds present in this state)
            fraud_capture_rate = (fraud_state / n_fraud) * 100.0 if n_fraud > 0 else 0.0

            # State-specific precision (fraud density in this state)
            state_precision = (fraud_state / n_state) if n_state > 0 else 0.0

            # Binary one-vs-rest confusion statistics for fraud detection in this state
            tp = fraud_state
            fp = genuine_state
            fn = n_fraud - fraud_state
            tn = n_genuine - genuine_state

            # State F1 score (harmonic mean of state precision and fraud capture recall)
            rec = fraud_capture_rate / 100.0
            denom = state_precision + rec
            f1 = (2 * state_precision * rec / denom) if denom > 0 else 0.0

            return {
                "state": state_name,
                "transactions": n_state,
                "percentage_transactions": pct_state,
                "fraud_count": fraud_state,
                "genuine_count": genuine_state,
                "fraud_rate": state_precision,
                "fraud_capture_recall": fraud_capture_rate,
                "precision": state_precision,
                "false_positives": fp,
                "false_negatives": fn,
                "f1": f1,
            }

        normal_metrics = _state_metrics(normal_mask, "NORMAL")
        review_metrics = _state_metrics(review_mask, "REVIEW")
        block_metrics = _state_metrics(block_mask, "BLOCK")

        # Overall System (Alert = REVIEW + BLOCK vs NORMAL)
        n_alert = int(alert_mask.sum())
        pct_alert = (n_alert / n_total) * 100.0 if n_total > 0 else 0.0
        tp_system = int(y_true[alert_mask].sum())
        fp_system = n_alert - tp_system
        fn_system = int(y_true[normal_mask].sum())  # Frauds missed in NORMAL
        tn_system = int((normal_mask & (y_true == 0)).sum())

        overall_precision = (tp_system / n_alert) if n_alert > 0 else 0.0
        overall_recall = (tp_system / n_fraud) if n_fraud > 0 else 0.0
        overall_f1 = (
            (2 * overall_precision * overall_recall / (overall_precision + overall_recall))
            if (overall_precision + overall_recall) > 0
            else 0.0
        )
        fpr = (fp_system / n_genuine) * 100.0 if n_genuine > 0 else 0.0

        return {
            "review_threshold": self.review_threshold,
            "block_threshold": self.block_threshold,
            "total_transactions": n_total,
            "total_fraud_cases": n_fraud,
            "total_genuine_cases": n_genuine,
            "empirical_fraud_rate": (n_fraud / n_total) if n_total > 0 else 0.0,
            "overall_system": {
                "alert_volume_count": n_alert,
                "alert_volume_percentage": pct_alert,
                "fraud_captured_count": tp_system,
                "fraud_missed_count": fn_system,
                "overall_recall": overall_recall,
                "overall_precision": overall_precision,
                "overall_f1": overall_f1,
                "false_positive_rate": fpr,
                "tp": tp_system,
                "fp": fp_system,
                "tn": tn_system,
                "fn": fn_system,
            },
            "states": {
                "NORMAL": normal_metrics,
                "REVIEW": review_metrics,
                "BLOCK": block_metrics,
            },
        }

    def save_config(self, path: str | Path) -> None:
        """Save configuration to JSON file."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.review_threshold = self.review_threshold
        self.config.block_threshold = self.block_threshold
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(self.config.to_dict(), f, indent=2)

    def save(self, path: str | Path) -> None:
        """Persist DecisionEngine instance using joblib."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "review_threshold": self.review_threshold,
                "block_threshold": self.block_threshold,
                "config": self.config.to_dict(),
            },
            save_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> DecisionEngine:
        """Load DecisionEngine instance from joblib file."""
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"DecisionEngine checkpoint not found at {load_path}")
        payload = joblib.load(load_path)
        cfg_dict = payload.get("config", {})
        config = DecisionEngineConfig.from_dict(cfg_dict) if cfg_dict else None
        return cls(
            review_threshold=payload["review_threshold"],
            block_threshold=payload["block_threshold"],
            config=config,
        )

    @classmethod
    def load_config(cls, path: str | Path) -> DecisionEngine:
        """Initialize DecisionEngine from JSON config file."""
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"DecisionEngine config not found at {load_path}")
        with open(load_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        config = DecisionEngineConfig.from_dict(data)
        return cls(config=config)
