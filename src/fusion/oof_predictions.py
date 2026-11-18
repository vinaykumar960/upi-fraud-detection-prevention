from __future__ import annotations

from pathlib import Path
from typing import Iterator
import hashlib

import joblib
import numpy as np
import pandas as pd
import torch

from src.agents.behaviour_agent import BehaviourAgent
from src.agents.device_agent import DeviceContextAgent
from src.agents.network_agent import NetworkAgent
from src.agents.transaction_agent import TransactionAgent
from src.data.network_loader import (
    get_network_snapshot_data,
    iter_temporal_network_snapshots,
)
from src.features.network_features import NetworkFeatureScaler
from src.features.transaction_features import create_transaction_features


DEFAULT_PAYSIM_PATH = Path("data/raw/paysim/PS_20174392719_1491204439457_log.csv")

# Locked temporal partition steps
VAL_START_STEP = 522
VAL_END_STEP = 631
TEST_START_STEP = 632  # Strictly isolated for final evaluation


class MultiAgentPipeline:
    """
    Coordinates inference across all four fraud detection agents:
      1. TransactionAgent
      2. BehaviourAgent
      3. DeviceContextAgent
      4. NetworkAgent
    """

    def __init__(
        self,
        transaction_agent: TransactionAgent,
        behaviour_agent: BehaviourAgent,
        device_agent: DeviceContextAgent,
        network_agent: NetworkAgent,
        network_scaler: NetworkFeatureScaler,
    ) -> None:
        self.transaction_agent = transaction_agent
        self.behaviour_agent = behaviour_agent
        self.device_agent = device_agent
        self.network_agent = network_agent
        self.network_scaler = network_scaler
        # Rolling causal user history cache across streaming steps
        self.user_history: dict[str, list[tuple[float, float]]] = {}

    @classmethod
    def load(
        cls,
        models_dir: str | Path = "models",
        device: str | torch.device | None = None,
    ) -> "MultiAgentPipeline":
        """Load all 4 agent models and scalers from disk."""
        base_dir = Path(models_dir)

        tx_path = base_dir / "transaction" / "transaction_xgboost.joblib"
        beh_path = base_dir / "behaviour" / "behaviour_gru.pt"
        dev_path = base_dir / "device" / "device_context_agent.joblib"
        net_path = base_dir / "network" / "network_graphsage_agent.pt"
        net_scaler_path = base_dir / "network" / "network_feature_scaler.joblib"

        for p in [tx_path, beh_path, dev_path, net_path, net_scaler_path]:
            if not p.exists():
                raise FileNotFoundError(f"Required model artifact not found: {p}")

        tx_agent = TransactionAgent.load(tx_path)
        beh_agent = BehaviourAgent.load(beh_path, device=device)
        dev_agent = DeviceContextAgent.load(dev_path)
        net_agent = NetworkAgent.load_model(net_path, device=device)
        net_scaler = joblib.load(net_scaler_path)

        return cls(
            transaction_agent=tx_agent,
            behaviour_agent=beh_agent,
            device_agent=dev_agent,
            network_agent=net_agent,
            network_scaler=net_scaler,
        )

    def extract_behaviour_sequences(
        self,
        target_edges: pd.DataFrame,
        sequence_length: int = 5,
    ) -> np.ndarray:
        """
        Construct causal behavioural sequences of length 5 (11 features each)
        for target transactions using historical transaction data strictly
        prior to each target transaction.
        """
        n_targets = len(target_edges)
        seqs = np.zeros((n_targets, sequence_length, 11), dtype=np.float32)

        amounts = target_edges["amount"].to_numpy(dtype=np.float32)
        steps = target_edges["step"].to_numpy(dtype=np.float32)
        log_amounts = np.log1p(amounts)
        users = target_edges["nameOrig"].astype(str).to_numpy()

        # Vectorized baseline initialization for final timestep
        seqs[:, -1, 0] = amounts
        seqs[:, -1, 1] = log_amounts
        seqs[:, -1, 2] = steps
        seqs[:, -1, 7] = amounts  # default mean_amt = cur_amount

        # Update historical statistics only for users who have prior events
        if self.user_history:
            for idx in range(n_targets):
                u = users[idx]
                hist = self.user_history.get(u)
                if not hist:
                    continue

                cur_step = float(steps[idx])
                cur_amt = float(amounts[idx])
                hist_before = [item for item in hist if item[0] < cur_step]
                if not hist_before:
                    continue

                n_prior = len(hist_before)
                prior_amounts = [x[1] for x in hist_before]
                prior_steps = [x[0] for x in hist_before]
                mean_amt = float(np.mean(prior_amounts))
                std_amt = float(np.std(prior_amounts))
                step_delta = float(cur_step - prior_steps[-1])
                tx_prev_step = float(sum(1 for s in prior_steps if s == cur_step - 1))
                tx_24_steps = float(sum(1 for s in prior_steps if s >= cur_step - 24))
                amt_24_steps = float(
                    sum(a for s, a in hist_before if s >= cur_step - 24)
                )
                zscore = (cur_amt - mean_amt) / (std_amt + 1e-6)

                seqs[idx, -1, 3] = step_delta
                seqs[idx, -1, 4] = tx_prev_step
                seqs[idx, -1, 5] = tx_24_steps
                seqs[idx, -1, 6] = amt_24_steps
                seqs[idx, -1, 7] = mean_amt
                seqs[idx, -1, 8] = std_amt
                seqs[idx, -1, 9] = zscore
                seqs[idx, -1, 10] = float(n_prior)

                # Fill preceding sequence timesteps
                for t_idx, (h_step, h_amt) in enumerate(
                    hist_before[-(sequence_length - 1) :]
                ):
                    pos = (
                        sequence_length
                        - 1
                        - len(hist_before[-(sequence_length - 1) :])
                        + t_idx
                    )
                    seqs[idx, pos, 0] = h_amt
                    seqs[idx, pos, 1] = np.log1p(h_amt)
                    seqs[idx, pos, 2] = h_step

        return seqs

    def extract_device_features(
        self,
        target_edges: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct the 59-feature DeviceContext input matrix.
        Combines genuine transaction monetary/temporal fields with
        representative device/session telemetry.
        """
        n_targets = len(target_edges)
        feature_names = self.device_agent.feature_names
        device_df = pd.DataFrame(
            np.zeros((n_targets, len(feature_names)), dtype=np.float64),
            columns=feature_names,
            index=target_edges.index,
        )

        amounts = target_edges["amount"].to_numpy(dtype=np.float64)
        steps = target_edges["step"].to_numpy(dtype=np.float64)

        hours = (steps % 24).astype(np.float64)
        days = (steps // 24).astype(np.float64)

        device_df["TransactionAmt"] = amounts
        device_df["log_transaction_amt"] = np.log1p(amounts)
        device_df["transaction_hour"] = hours
        device_df["transaction_day"] = days
        device_df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
        device_df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)

        # Baseline mobile UPI context features
        device_df["identity_available"] = 1.0
        device_df["DeviceType_encoded"] = 1.0  # Mobile
        device_df["ProductCD_encoded"] = 1.0
        device_df["device_platform_encoded"] = 1.0  # Android / iOS

        return device_df

    def score_snapshot(
        self,
        snapshot,
    ) -> pd.DataFrame:
        """
        Score all candidate target transactions in a temporal snapshot across all 4 agents.
        Returns an aligned DataFrame with all 4 standardized risk columns.
        """
        target_edges = snapshot.target_edges
        n_targets = len(target_edges)

        if n_targets == 0:
            return pd.DataFrame(
                columns=[
                    "step",
                    "nameOrig",
                    "nameDest",
                    "amount",
                    "transaction_risk",
                    "behaviour_risk",
                    "device_risk",
                    "network_risk",
                    "isFraud",
                ]
            )

        # 1. Transaction Agent
        tx_features = create_transaction_features(target_edges)
        transaction_risk = self.transaction_agent.predict_proba(tx_features)

        # 2. Network Agent
        (
            node_features,
            edge_index,
            source_nodes,
            destination_nodes,
            edge_features,
            labels,
        ) = get_network_snapshot_data(snapshot)

        node_feat_copy = np.array(node_features, copy=True, dtype=np.float32)
        edge_feat_copy = np.array(edge_features, copy=True, dtype=np.float32)
        node_feat_copy[:, 3:5] = np.log1p(node_feat_copy[:, 3:5])
        edge_feat_copy[:, 0] = np.log1p(edge_feat_copy[:, 0])

        node_scaled, edge_scaled = self.network_scaler.transform(
            node_feat_copy,
            edge_feat_copy,
        )

        source_nodes_arr = np.array(source_nodes, copy=True, dtype=np.int64)
        dest_nodes_arr = np.array(destination_nodes, copy=True, dtype=np.int64)

        network_risk = self.network_agent.predict_proba(
            node_scaled,
            edge_index,
            source_nodes_arr,
            dest_nodes_arr,
            edge_scaled,
        )

        # 3. Behaviour Agent
        seqs = self.extract_behaviour_sequences(target_edges)
        behaviour_risk = self.behaviour_agent.predict_proba(seqs)

        # 4. Device & Context Agent
        device_features = self.extract_device_features(target_edges)
        device_risk = self.device_agent.predict_proba(device_features)

        aligned_df = pd.DataFrame(
            {
                "step": target_edges["step"].to_numpy(),
                "nameOrig": target_edges["nameOrig"].to_numpy(),
                "nameDest": target_edges["nameDest"].to_numpy(),
                "amount": target_edges["amount"].to_numpy(),
                "transaction_risk": transaction_risk,
                "behaviour_risk": behaviour_risk,
                "device_risk": device_risk,
                "network_risk": network_risk,
                "isFraud": target_edges["isFraud"].to_numpy(dtype=int),
            }
        )

        # After scoring candidate transactions, causally update rolling user history
        # for subsequent steps, and prune records older than 24 hours.
        step_val = float(target_edges["step"].iloc[0])
        for _, row in target_edges[["nameOrig", "step", "amount"]].iterrows():
            u = str(row["nameOrig"])
            if u not in self.user_history:
                self.user_history[u] = []
            self.user_history[u].append((float(row["step"]), float(row["amount"])))

        min_step_kept = step_val - 24
        for u in list(self.user_history.keys()):
            self.user_history[u] = [
                item for item in self.user_history[u] if item[0] >= min_step_kept
            ]
            if not self.user_history[u]:
                del self.user_history[u]

        return aligned_df


def generate_aligned_validation_data(
    file_path: str | Path = DEFAULT_PAYSIM_PATH,
    start_step: int = VAL_START_STEP,
    end_step: int = VAL_END_STEP,
    history_window: int = 24,
    step_stride: int = 1,
    max_snapshots: int | None = None,
    models_dir: str | Path = "models",
    output_path: str | Path | None = "artifacts/predictions/fusion_validation_aligned.csv",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Generate aligned multi-agent risk scores across the FULL PaySim validation partition (steps 522–631).

    PRIMARY SPINE: PaySim validation partition (steps 522 to 631).
    Test partition (steps 632 to 743) is strictly untouched.
    """
    if start_step >= TEST_START_STEP or end_step >= TEST_START_STEP:
        raise ValueError(
            f"Validation generation must not access test partition (step >= {TEST_START_STEP}). "
            f"Received start_step={start_step}, end_step={end_step}."
        )

    if start_step > end_step:
        raise ValueError(
            f"start_step ({start_step}) must be <= end_step ({end_step})."
        )

    pipeline = MultiAgentPipeline.load(models_dir=models_dir)

    all_dfs = []
    total_processed = 0

    if verbose:
        print(f"Streaming PaySim validation partition: steps {start_step} to {end_step}...")

    for step, snapshot in iter_temporal_network_snapshots(
        file_path=file_path,
        start_step=start_step,
        end_step=end_step,
        history_window=history_window,
        step_stride=step_stride,
        max_snapshots=max_snapshots,
    ):
        snapshot_df = pipeline.score_snapshot(snapshot)
        if not snapshot_df.empty:
            all_dfs.append(snapshot_df)
            total_processed += len(snapshot_df)
            if verbose and (len(all_dfs) % 10 == 0 or len(all_dfs) == 1):
                fraud_c = int(snapshot_df["isFraud"].sum())
                print(
                    f"  Processed step {step:>3} | "
                    f"rows: {len(snapshot_df):>6,} (fraud: {fraud_c}) | "
                    f"cumulative rows: {total_processed:>7,}"
                )

    if not all_dfs:
        raise RuntimeError(
            f"No validation snapshots generated between steps {start_step} and {end_step}."
        )

    result_df = pd.concat(all_dfs, ignore_index=True)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(out, index=False)
        if verbose:
            print(f"Saved aligned validation dataset: {out} ({len(result_df):,} rows)")

    return result_df

