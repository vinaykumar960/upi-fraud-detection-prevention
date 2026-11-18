from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


NETWORK_REQUIRED_COLUMNS = {
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud",
}


@dataclass(frozen=True)
class NetworkGraphSnapshot:
    """Causal historical graph snapshot for a target time step."""

    node_features: np.ndarray
    edge_index: np.ndarray
    node_ids: list[str]
    target_edges: pd.DataFrame


def validate_network_dataframe(df: pd.DataFrame) -> None:
    """Validate the PaySim columns required by the Network Agent."""

    missing = NETWORK_REQUIRED_COLUMNS.difference(df.columns)

    if missing:
        raise ValueError(
            "Missing Network Agent columns: "
            f"{sorted(missing)}"
        )

    if df.empty:
        raise ValueError(
            "Network Agent dataframe cannot be empty."
        )

    if df["step"].isna().any():
        raise ValueError(
            "Network Agent data contains missing step values."
        )

    if (df["step"] < 1).any():
        raise ValueError(
            "PaySim step values must be >= 1."
        )

    if df["amount"].isna().any():
        raise ValueError(
            "Network Agent data contains missing amount values."
        )

    if (df["amount"] < 0).any():
        raise ValueError(
            "Transaction amounts cannot be negative."
        )

    if df["nameOrig"].isna().any():
        raise ValueError(
            "nameOrig contains missing values."
        )

    if df["nameDest"].isna().any():
        raise ValueError(
            "nameDest contains missing values."
        )

    labels = set(df["isFraud"].dropna().unique())

    if not labels.issubset({0, 1}):
        raise ValueError(
            "isFraud must contain only binary values."
        )


def prepare_network_dataframe(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare PaySim data while preserving chronological ordering.

    No fraud labels are used to construct graph features.
    """

    validate_network_dataframe(df)

    data = df[
        [
            "step",
            "type",
            "amount",
            "nameOrig",
            "nameDest",
            "isFraud",
        ]
    ].copy()

    data["step"] = pd.to_numeric(
        data["step"],
        errors="raise",
    ).astype(np.int64)

    data["amount"] = pd.to_numeric(
        data["amount"],
        errors="raise",
    ).astype(np.float64)

    data["nameOrig"] = data["nameOrig"].astype(str)
    data["nameDest"] = data["nameDest"].astype(str)

    data["isFraud"] = pd.to_numeric(
        data["isFraud"],
        errors="raise",
    ).astype(np.int8)

    # Stable ordering is important when multiple transactions
    # occur at the same PaySim step.
    data["_original_index"] = np.arange(
        len(data),
        dtype=np.int64,
    )

    data = data.sort_values(
        ["step", "_original_index"],
        kind="mergesort",
    ).reset_index(drop=True)

    return data


def build_node_index(
    df: pd.DataFrame,
) -> tuple[dict[str, int], list[str]]:
    """
    Create a deterministic account -> integer node mapping.

    The mapping is based only on account identifiers.
    """

    validate_network_dataframe(df)

    accounts = pd.concat(
        [
            df["nameOrig"].astype(str),
            df["nameDest"].astype(str),
        ],
        ignore_index=True,
    ).drop_duplicates()

    node_ids = sorted(accounts.tolist())

    node_to_index = {
        node_id: index
        for index, node_id in enumerate(node_ids)
    }

    return node_to_index, node_ids


def build_historical_graph(
    df: pd.DataFrame,
    target_step: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Build a graph using ONLY transactions before target_step.

    Returns
    -------
    node_features:
        Shape (num_nodes, 6).

        Features:
        0. historical transaction count
        1. historical sent transaction count
        2. historical received transaction count
        3. historical sent amount
        4. historical received amount
        5. historical unique counterparties

    edge_index:
        Shape (2, num_edges).

    node_ids:
        Integer-index-to-account mapping.
    """

    validate_network_dataframe(df)

    if not isinstance(target_step, (int, np.integer)):
        raise TypeError(
            "target_step must be an integer."
        )

    if target_step <= 1:
        historical = df.iloc[0:0].copy()
    else:
        historical = df[
            df["step"] < target_step
        ].copy()

    node_to_index, node_ids = build_node_index(df)

    num_nodes = len(node_ids)

    node_features = np.zeros(
        (num_nodes, 6),
        dtype=np.float32,
    )

    if historical.empty:
        return (
            node_features,
            np.empty((2, 0), dtype=np.int64),
            node_ids,
        )

    source_indices = historical["nameOrig"].map(
        node_to_index
    ).to_numpy(dtype=np.int64)

    destination_indices = historical["nameDest"].map(
        node_to_index
    ).to_numpy(dtype=np.int64)

    amounts = historical["amount"].to_numpy(
        dtype=np.float64
    )

    # ---------------------------------------------------------
    # Historical transaction counts
    # ---------------------------------------------------------

    np.add.at(
        node_features[:, 0],
        source_indices,
        1,
    )

    np.add.at(
        node_features[:, 0],
        destination_indices,
        1,
    )

    # Sent count
    np.add.at(
        node_features[:, 1],
        source_indices,
        1,
    )

    # Received count
    np.add.at(
        node_features[:, 2],
        destination_indices,
        1,
    )

    # Sent amount
    np.add.at(
        node_features[:, 3],
        source_indices,
        amounts,
    )

    # Received amount
    np.add.at(
        node_features[:, 4],
        destination_indices,
        amounts,
    )

    # ---------------------------------------------------------
    # Unique historical counterparties
    # ---------------------------------------------------------

    if len(source_indices) > 0:
        src_all = np.concatenate([source_indices, destination_indices]).astype(np.int64)
        dst_all = np.concatenate([destination_indices, source_indices]).astype(np.int64)
        packed = (src_all << 32) | dst_all
        unique_packed = np.unique(packed)
        unique_sources = unique_packed >> 32
        counts = np.bincount(unique_sources, minlength=num_nodes)
        node_features[:, 5] = counts[:num_nodes].astype(np.float32)

    # ---------------------------------------------------------
    # Historical graph edges
    # ---------------------------------------------------------

    edge_index = np.vstack(
        [
            source_indices,
            destination_indices,
        ]
    )

    return (
        node_features,
        edge_index,
        node_ids,
    )


def build_target_edges(
    df: pd.DataFrame,
    target_step: int,
) -> pd.DataFrame:
    """
    Return transactions at target_step.

    These transactions are NOT inserted into the historical
    graph. They are scored separately as candidate edges.
    """

    validate_network_dataframe(df)

    target_edges = df[
        df["step"] == target_step
    ].copy()

    if target_edges.empty:
        raise ValueError(
            f"No transactions found for target_step={target_step}."
        )

    target_edges["log_amount"] = np.log1p(
        target_edges["amount"]
    )

    return target_edges.reset_index(drop=True)


def build_network_snapshot(
    df: pd.DataFrame,
    target_step: int,
) -> NetworkGraphSnapshot:
    """Build a complete causal graph snapshot."""

    node_features, edge_index, node_ids = (
        build_historical_graph(
            df,
            target_step,
        )
    )

    target_edges = build_target_edges(
        df,
        target_step,
    )

    return NetworkGraphSnapshot(
        node_features=node_features,
        edge_index=edge_index,
        node_ids=node_ids,
        target_edges=target_edges,
    )
def build_temporal_snapshot(
    df: pd.DataFrame,
    target_step: int,
    history_window: int = 24,
) -> NetworkGraphSnapshot:
    """
    Build a rolling causal graph snapshot.

    Historical graph:
        target_step - history_window <= step < target_step

    Target transactions:
        step == target_step

    Target accounts that have never appeared in the historical
    window are added as isolated nodes with zero historical features.

    No future transaction is used.
    """

    validate_network_dataframe(df)

    if not isinstance(target_step, (int, np.integer)):
        raise TypeError("target_step must be an integer.")

    if history_window <= 0:
        raise ValueError("history_window must be greater than zero.")

    history_start = max(
        1,
        int(target_step) - history_window,
    )

    historical = df[
        (df["step"] >= history_start)
        & (df["step"] < target_step)
    ].copy()

    target_edges = build_target_edges(
        df,
        target_step,
    )

    # ---------------------------------------------------------
    # 1. Build historical graph
    # ---------------------------------------------------------

    if historical.empty:
        historical_node_ids: list[str] = []
        historical_node_features = np.empty(
            (0, 6),
            dtype=np.float32,
        )
        historical_edge_index = np.empty(
            (2, 0),
            dtype=np.int64,
        )
    else:
        (
            historical_node_features,
            historical_edge_index,
            historical_node_ids,
        ) = build_historical_graph(
            historical,
            target_step=target_step,
        )

    # ---------------------------------------------------------
    # 2. Add target accounts to node vocabulary
    # ---------------------------------------------------------
    #
    # IMPORTANT:
    # Target accounts are NOT used to calculate historical
    # features. They are only added as zero-feature nodes if
    # they were unseen in the historical window.
    #

    target_accounts = sorted(
        set(target_edges["nameOrig"].astype(str))
        |
        set(target_edges["nameDest"].astype(str))
    )

    node_ids = list(historical_node_ids)
    hist_node_set = set(historical_node_ids)

    unseen_target_accounts = [
        account
        for account in target_accounts
        if account not in hist_node_set
    ]

    if unseen_target_accounts:
        node_ids.extend(unseen_target_accounts)

    # Deterministic ordering is useful for reproducibility.
    # Rebuild mapping after adding unseen target accounts.
    node_ids = sorted(set(node_ids))

    node_to_index = {
        node_id: index
        for index, node_id in enumerate(node_ids)
    }

    # ---------------------------------------------------------
    # 3. Re-align historical node features
    # ---------------------------------------------------------

    node_features = np.zeros(
        (len(node_ids), 6),
        dtype=np.float32,
    )

    if historical_node_ids:
        old_to_new = np.asarray(
            [
                node_to_index[node_id]
                for node_id in historical_node_ids
            ],
            dtype=np.int64,
        )
        node_features[old_to_new] = historical_node_features
    else:
        old_to_new = np.empty((0,), dtype=np.int64)

    # ---------------------------------------------------------
    # 4. Re-index historical graph edges
    # ---------------------------------------------------------

    if historical_edge_index.shape[1] == 0:
        edge_index = np.empty(
            (2, 0),
            dtype=np.int64,
        )
    else:
        edge_index = old_to_new[
            historical_edge_index
        ]

    # ---------------------------------------------------------
    # 5. Add node indices for target transactions
    # ---------------------------------------------------------

    target_edges = target_edges.copy()

    target_edges["source_node"] = (
        target_edges["nameOrig"]
        .astype(str)
        .map(node_to_index)
        .astype(np.int64)
    )

    target_edges["destination_node"] = (
        target_edges["nameDest"]
        .astype(str)
        .map(node_to_index)
        .astype(np.int64)
    )

    if target_edges[
        ["source_node", "destination_node"]
    ].isna().any().any():
        raise RuntimeError(
            "Failed to map one or more target accounts "
            "to graph node indices."
        )

    return NetworkGraphSnapshot(
        node_features=node_features,
        edge_index=edge_index,
        node_ids=node_ids,
        target_edges=target_edges.reset_index(drop=True),
    )


class NetworkFeatureScaler:
    """
    Feature scaler for Network Agent inputs.

    Applies log1p transformation to monetary features:
      - node_features[:, 3:5] (historical sent and received amounts)
      - edge_features[:, 0]   (current transaction amount)

    Followed by StandardScaler across all feature dimensions.
    Must be fitted strictly on training data and used to transform
    validation and test data without data leakage.
    """

    def __init__(self) -> None:
        self.node_scaler = StandardScaler()
        self.edge_scaler = StandardScaler()
        self._fitted = False

    def fit(
        self,
        node_features: np.ndarray,
        edge_features: np.ndarray,
    ) -> NetworkFeatureScaler:
        nodes = np.asarray(node_features, dtype=np.float32).copy()
        edges = np.asarray(edge_features, dtype=np.float32).copy()

        # Log1p on monetary amounts
        nodes[:, 3] = np.log1p(nodes[:, 3])
        nodes[:, 4] = np.log1p(nodes[:, 4])
        edges[:, 0] = np.log1p(edges[:, 0])

        self.node_scaler.fit(nodes)
        self.edge_scaler.fit(edges)
        self._fitted = True
        return self

    def transform(
        self,
        node_features: np.ndarray,
        edge_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("NetworkFeatureScaler is not fitted yet.")

        nodes = np.asarray(node_features, dtype=np.float32).copy()
        edges = np.asarray(edge_features, dtype=np.float32).copy()

        # Log1p on monetary amounts
        nodes[:, 3] = np.log1p(nodes[:, 3])
        nodes[:, 4] = np.log1p(nodes[:, 4])
        edges[:, 0] = np.log1p(edges[:, 0])

        scaled_nodes = self.node_scaler.transform(nodes)
        scaled_edges = self.edge_scaler.transform(edges)

        return scaled_nodes.astype(np.float32), scaled_edges.astype(np.float32)

    def fit_transform(
        self,
        node_features: np.ndarray,
        edge_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(node_features, edge_features).transform(
            node_features, edge_features
        )


def scale_network_dataset(
    data: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ],
    scaler: NetworkFeatureScaler,
    fit: bool = False,
) -> tuple[
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ],
    NetworkFeatureScaler,
]:
    """
    Scale node features and edge features in a snapshot tuple.

    Parameters
    ----------
    data:
        Tuple of (node_features, edge_index, source_nodes, destination_nodes, edge_features, labels).
    scaler:
        NetworkFeatureScaler instance.
    fit:
        If True, fit the scaler on the provided data before transforming.
    """
    (
        node_features,
        edge_index,
        source_nodes,
        destination_nodes,
        edge_features,
        labels,
    ) = data

    if fit:
        scaler.fit(node_features, edge_features)

    scaled_nodes, scaled_edges = scaler.transform(
        node_features,
        edge_features,
    )

    scaled_data = (
        scaled_nodes,
        edge_index,
        source_nodes,
        destination_nodes,
        scaled_edges,
        labels,
    )

    return scaled_data, scaler