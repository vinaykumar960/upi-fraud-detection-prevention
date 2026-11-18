import numpy as np
import pandas as pd
import pytest
import torch

from src.features.network_edge_features import (
    NETWORK_EDGE_FEATURE_COLUMNS,
    build_network_edge_features,
)

from src.agents.network_agent import (
    EdgeClassifier,
    GATEncoder,
    GraphSAGEEncoder,
    NetworkAgent,
    NetworkModel,
)
from src.features.network_features import (
    build_historical_graph,
    build_network_snapshot,
    build_node_index,
    build_target_edges,
    build_temporal_snapshot,
    prepare_network_dataframe,
    validate_network_dataframe,
)
def test_network_edge_features_shape_and_columns():
    df = pd.DataFrame(
        {
            "step": [1, 25, 48, 72, 100],
            "type": [
                "PAYMENT",
                "TRANSFER",
                "CASH_OUT",
                "CASH_IN",
                "DEBIT",
            ],
            "amount": [
                100.0,
                2500.0,
                750.0,
                500.0,
                50.0,
            ],
        }
    )

    values, features = build_network_edge_features(df)

    assert values.shape == (5, 11)

    assert list(features.columns) == (
        NETWORK_EDGE_FEATURE_COLUMNS
    )

    assert values.dtype == np.float32

    assert np.isfinite(values).all()
    
def test_network_edge_features_do_not_use_fraud_label():
    base = pd.DataFrame(
        {
            "step": [1, 2, 3],
            "type": [
                "PAYMENT",
                "TRANSFER",
                "CASH_OUT",
            ],
            "amount": [
                100.0,
                200.0,
                300.0,
            ],
        }
    )

    with_label = base.copy()
    with_label["isFraud"] = [0, 1, 0]

    values_without_label, _ = (
        build_network_edge_features(base)
    )

    values_with_label, _ = (
        build_network_edge_features(with_label)
    )

    assert np.allclose(
        values_without_label,
        values_with_label,
    )

def test_network_edge_transaction_type_encoding():
    df = pd.DataFrame(
        {
            "step": [1, 2, 3, 4, 5],
            "type": [
                "CASH_IN",
                "CASH_OUT",
                "DEBIT",
                "PAYMENT",
                "TRANSFER",
            ],
            "amount": [1, 1, 1, 1, 1],
        }
    )

    values, features = build_network_edge_features(df)

    type_columns = [
        "type_CASH_IN",
        "type_CASH_OUT",
        "type_DEBIT",
        "type_PAYMENT",
        "type_TRANSFER",
    ]

    type_matrix = features[type_columns].to_numpy()

    assert np.all(type_matrix.sum(axis=1) == 1)
    assert np.all(type_matrix.sum(axis=0) == 1)

    assert values.shape[1] == 11
@pytest.fixture
def sample_paysim():
    return pd.DataFrame(
        {
            "step": [1, 1, 2, 2, 3, 3, 4],
            "type": [
                "TRANSFER",
                "CASH_OUT",
                "TRANSFER",
                "PAYMENT",
                "TRANSFER",
                "CASH_OUT",
                "TRANSFER",
            ],
            "amount": [
                100.0,
                50.0,
                200.0,
                25.0,
                300.0,
                75.0,
                400.0,
            ],
            "nameOrig": [
                "A",
                "B",
                "A",
                "C",
                "A",
                "D",
                "A",
            ],
            "nameDest": [
                "B",
                "C",
                "C",
                "D",
                "D",
                "A",
                "E",
            ],
            "isFraud": [0, 0, 0, 0, 1, 0, 0],
        }
    )


# ---------------------------------------------------------------------
# Network feature tests
# ---------------------------------------------------------------------


def test_validate_network_dataframe(sample_paysim):
    validate_network_dataframe(sample_paysim)


def test_prepare_network_dataframe(sample_paysim):
    prepared = prepare_network_dataframe(sample_paysim)

    assert set(
    [
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "isFraud",
    ]
).issubset(prepared.columns)

    assert "_original_index" in prepared.columns

    assert prepared["step"].dtype.kind in "iu"
    assert prepared["amount"].dtype.kind in "fiu"
    assert prepared["isFraud"].isin([0, 1]).all()


def test_build_node_index(sample_paysim):
    prepared = prepare_network_dataframe(sample_paysim)

    node_to_index, node_ids = build_node_index(prepared)

    assert len(node_ids) == 5
    assert set(node_ids) == {"A", "B", "C", "D", "E"}

    for node_id in node_ids:
        assert node_id in node_to_index


def test_build_historical_graph(sample_paysim):
    prepared = prepare_network_dataframe(sample_paysim)

    node_features, edge_index, node_ids = build_historical_graph(
        prepared,
        target_step=3,
    )

    assert node_features.ndim == 2
    assert node_features.shape[1] == 6

    assert edge_index.ndim == 2
    assert edge_index.shape[0] == 2

    assert len(node_ids) == node_features.shape[0]

    # Only steps < 3 should be included.
    # Steps 1 and 2 contain four transactions.
    assert edge_index.shape[1] == 4

    assert np.isfinite(node_features).all()


def test_build_target_edges(sample_paysim):
    prepared = prepare_network_dataframe(sample_paysim)

    target_edges = build_target_edges(
        prepared,
        target_step=3,
    )

    assert len(target_edges) == 2
    assert set(target_edges["step"]) == {3}
    assert set(target_edges["nameOrig"]) == {"A", "D"}
    assert "isFraud" in target_edges.columns


def test_build_network_snapshot(sample_paysim):
    prepared = prepare_network_dataframe(sample_paysim)

    snapshot = build_network_snapshot(
        prepared,
        target_step=3,
    )

    assert snapshot.node_features.ndim == 2
    assert snapshot.node_features.shape[1] == 6

    assert snapshot.edge_index.shape[0] == 2

    assert len(snapshot.node_ids) == snapshot.node_features.shape[0]

    assert len(snapshot.target_edges) == 2


def test_network_features_are_temporal(sample_paysim):
    prepared = prepare_network_dataframe(sample_paysim)

    node_features, edge_index, node_ids = build_historical_graph(
        prepared,
        target_step=3,
    )

    # No target/future transaction may enter the historical graph.
    assert edge_index.shape[1] == 4

    target_edges = build_target_edges(
        prepared,
        target_step=3,
    )

    assert set(target_edges["step"]) == {3}

    # Future step 4 must not appear in the historical graph.
    future = prepared[prepared["step"] >= 3]
    assert len(future) == 3


# ---------------------------------------------------------------------
# Network model tests
# ---------------------------------------------------------------------


def test_graphsage_encoder():
    torch.manual_seed(42)

    x = torch.randn(5, 6)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )

    encoder = GraphSAGEEncoder(
        in_channels=6,
        hidden_channels=16,
        embedding_dim=8,
    )

    output = encoder(
        x,
        edge_index,
    )

    assert output.shape == (5, 8)
    assert torch.isfinite(output).all()


def test_gat_encoder():
    torch.manual_seed(42)

    x = torch.randn(5, 6)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )

    encoder = GATEncoder(
        in_channels=6,
        hidden_channels=16,
        embedding_dim=8,
        heads=2,
    )

    output = encoder(
        x,
        edge_index,
    )

    assert output.shape == (5, 8)
    assert torch.isfinite(output).all()


def test_edge_classifier():
    classifier = EdgeClassifier(
        embedding_dim=8,
        edge_feature_dim=7,
        hidden_dim=16,
    )

    source = torch.randn(4, 8)
    destination = torch.randn(4, 8)
    edge_features = torch.randn(4, 7)

    output = classifier(
        source,
        destination,
        edge_features,
    )

    assert output.shape == (4,)
    assert torch.isfinite(output).all()


def test_network_model_forward():
    torch.manual_seed(42)

    x = torch.randn(5, 6)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )

    target_sender = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    target_receiver = torch.tensor(
        [2, 3],
        dtype=torch.long,
    )

    target_edge_features = torch.randn(2, 7)

    encoder = GraphSAGEEncoder(
        in_channels=6,
        hidden_channels=16,
        embedding_dim=8,
    )

    model = NetworkModel(
        encoder=encoder,
        embedding_dim=8,
        edge_feature_dim=7,
    )

    output = model(
        x,
        edge_index,
        target_sender,
        target_receiver,
        target_edge_features,
    )

    assert output.shape == (2,)
    assert torch.isfinite(output).all()


def test_network_agent_predict_proba():
    torch.manual_seed(42)

    x = torch.randn(5, 6)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )

    sender = torch.tensor([0, 1], dtype=torch.long)
    receiver = torch.tensor([2, 3], dtype=torch.long)

    edge_features = torch.randn(2, 7)

    encoder = GraphSAGEEncoder(
        in_channels=6,
        hidden_channels=16,
        embedding_dim=8,
    )

    model = NetworkModel(
        encoder=encoder,
        embedding_dim=8,
        edge_feature_dim=7,
    )

    agent = NetworkAgent(
        model=model,
        device="cpu",
    )

    probabilities = agent.predict_proba(
        x,
        edge_index,
        sender,
        receiver,
        edge_features,
    )

    assert probabilities.shape == (2,)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_network_agent_training():
    torch.manual_seed(42)

    x = torch.randn(5, 6)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )

    sender = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    receiver = torch.tensor([1, 2, 3, 4], dtype=torch.long)

    edge_features = torch.randn(4, 7)
    y = torch.tensor([0, 0, 1, 0], dtype=torch.float32)

    data = (
        x.numpy(),
        edge_index.numpy(),
        sender.numpy(),
        receiver.numpy(),
        edge_features.numpy(),
        y.numpy(),
)
    encoder = GraphSAGEEncoder(
        in_channels=6,
        hidden_channels=16,
        embedding_dim=8,
    )

    model = NetworkModel(
        encoder=encoder,
        embedding_dim=8,
        edge_feature_dim=7,
    )

    agent = NetworkAgent(
        model=model,
        device="cpu",
    )

    history = agent.fit(
        train_data=data,
        validation_data=data,
        epochs=2,
        learning_rate=1e-3,
        patience=2,
    )

    assert len(history) >= 1

    probabilities = agent.predict_proba(
        x.numpy(),
        edge_index.numpy(),
        sender.numpy(),
        receiver.numpy(),
        edge_features.numpy(),
)

    assert probabilities.shape == (4,)
    assert np.isfinite(probabilities).all()


# ---------------------------------------------------------------------
# Temporal network tests
# ---------------------------------------------------------------------


def test_temporal_window_excludes_old_transactions(sample_paysim):
    snapshot = build_temporal_snapshot(
        sample_paysim,
        target_step=3,
        history_window=1,
    )

    assert snapshot.edge_index.shape == (2, 2)
    assert set(snapshot.target_edges["step"]) == {3}


def test_temporal_window_never_uses_future(sample_paysim):
    snapshot = build_temporal_snapshot(
        sample_paysim,
        target_step=2,
        history_window=24,
    )

    assert snapshot.edge_index.shape == (2, 2)
    assert set(snapshot.target_edges["step"]) == {2}


def test_temporal_window_rejects_invalid_window(sample_paysim):
    with pytest.raises(ValueError):
        build_temporal_snapshot(
            sample_paysim,
            target_step=3,
            history_window=0,
        )
def test_temporal_snapshot_adds_unseen_target_accounts():
    df = pd.DataFrame(
        {
            "step": [1, 1, 2, 3],
            "type": [
                "TRANSFER",
                "TRANSFER",
                "TRANSFER",
                "TRANSFER",
            ],
            "amount": [
                100.0,
                200.0,
                300.0,
                400.0,
            ],
            "nameOrig": [
                "C1",
                "C2",
                "C1",
                "C_NEW",
            ],
            "nameDest": [
                "C2",
                "C3",
                "C3",
                "C4",
            ],
            "isFraud": [
                0,
                0,
                0,
                1,
            ],
        }
    )

    snapshot = build_temporal_snapshot(
        df,
        target_step=3,
        history_window=2,
    )

    assert "C_NEW" in snapshot.node_ids
    assert "C4" in snapshot.node_ids

    new_sender_index = snapshot.node_ids.index("C_NEW")
    new_receiver_index = snapshot.node_ids.index("C4")

    # These accounts have no historical activity.
    assert np.allclose(
        snapshot.node_features[new_sender_index],
        0.0,
    )

    assert np.allclose(
        snapshot.node_features[new_receiver_index],
        0.0,
    )

    assert (
        snapshot.target_edges.loc[0, "source_node"]
        == new_sender_index
    )

    assert (
        snapshot.target_edges.loc[0, "destination_node"]
        == new_receiver_index
    )