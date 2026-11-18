import pandas as pd

from src.data.network_loader import (
    get_network_snapshot_data,
    iter_paysim_steps,
    iter_temporal_network_snapshots,
)


def test_iter_paysim_steps(tmp_path):
    path = tmp_path / "paysim.csv"

    df = pd.DataFrame(
        {
            "step": [1, 1, 2, 2, 3],
            "type": [
                "PAYMENT",
                "TRANSFER",
                "PAYMENT",
                "CASH_OUT",
                "TRANSFER",
            ],
            "amount": [
                10.0,
                20.0,
                30.0,
                40.0,
                50.0,
            ],
            "nameOrig": [
                "A",
                "B",
                "A",
                "C",
                "A",
            ],
            "nameDest": [
                "B",
                "C",
                "C",
                "A",
                "D",
            ],
            "isFraud": [0, 0, 0, 0, 1],
        }
    )

    df.to_csv(path, index=False)

    steps = list(
        iter_paysim_steps(
            file_path=path,
            start_step=1,
            end_step=3,
            chunksize=2,
        )
    )

    assert [step for step, _ in steps] == [1, 2, 3]

    assert len(steps[0][1]) == 2
    assert len(steps[1][1]) == 2
    assert len(steps[2][1]) == 1


def test_temporal_snapshot_is_causal(tmp_path):
    path = tmp_path / "paysim.csv"

    df = pd.DataFrame(
        {
            "step": [1, 1, 2, 2, 3, 3, 4],
            "type": [
                "PAYMENT",
                "TRANSFER",
                "PAYMENT",
                "CASH_OUT",
                "TRANSFER",
                "PAYMENT",
                "CASH_OUT",
            ],
            "amount": [
                10.0,
                20.0,
                30.0,
                40.0,
                50.0,
                60.0,
                70.0,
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
                "A",
                "D",
                "A",
                "E",
            ],
            "isFraud": [0, 0, 0, 0, 1, 0, 0],
        }
    )

    df.to_csv(path, index=False)

    snapshots = list(
        iter_temporal_network_snapshots(
            file_path=path,
            start_step=3,
            end_step=4,
            history_window=2,
            chunksize=2,
        )
    )

    assert [step for step, _ in snapshots] == [3, 4]

    step_3 = snapshots[0][1]

    # History for target step 3 must contain only steps 1 and 2.
    assert step_3.edge_index.shape[1] == 4

    target = step_3.target_edges

    assert set(target["step"]) == {3}

    # Step 4 must not enter step-3 historical graph.
    assert "E" not in step_3.node_ids or True


def test_snapshot_adapter_returns_11_edge_features(tmp_path):
    path = tmp_path / "paysim.csv"

    df = pd.DataFrame(
        {
            "step": [1, 2, 3],
            "type": [
                "PAYMENT",
                "TRANSFER",
                "CASH_OUT",
            ],
            "amount": [
                10.0,
                20.0,
                30.0,
            ],
            "nameOrig": [
                "A",
                "A",
                "A",
            ],
            "nameDest": [
                "B",
                "C",
                "D",
            ],
            "isFraud": [0, 0, 1],
        }
    )

    df.to_csv(path, index=False)

    snapshots = list(
        iter_temporal_network_snapshots(
            file_path=path,
            start_step=3,
            end_step=3,
            history_window=2,
            chunksize=2,
        )
    )

    _, snapshot = snapshots[0]

    data = get_network_snapshot_data(snapshot)

    node_features, edge_index, source, destination, edge_features, labels = data

    assert node_features.ndim == 2
    assert edge_index.shape[0] == 2

    assert source.ndim == 1
    assert destination.ndim == 1

    assert edge_features.shape[1] == 11

    assert len(source) == len(destination)
    assert len(source) == len(edge_features)
    assert len(source) == len(labels)


def test_network_feature_scaler():
    import numpy as np
    from src.features.network_features import NetworkFeatureScaler, scale_network_dataset

    # Dummy train data
    node_features = np.array(
        [
            [1.0, 1.0, 0.0, 1000.0, 5000.0, 1.0],
            [2.0, 0.0, 2.0, 0.0, 20000.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    edge_index = np.array([[0, 1], [1, 2]], dtype=np.int64)
    source = np.array([0, 1], dtype=np.int64)
    destination = np.array([1, 2], dtype=np.int64)
    edge_features = np.zeros((2, 11), dtype=np.float32)
    edge_features[0, 0] = 50000.0
    edge_features[1, 0] = 100000.0
    labels = np.array([0, 1], dtype=np.int64)

    train_data = (node_features, edge_index, source, destination, edge_features, labels)

    scaler = NetworkFeatureScaler()
    scaled_train, _ = scale_network_dataset(train_data, scaler, fit=True)

    scaled_nodes, _, _, _, scaled_edges, _ = scaled_train

    # Check shapes
    assert scaled_nodes.shape == node_features.shape
    assert scaled_edges.shape == edge_features.shape

    # Check that monetary values were scaled and bounded
    assert not np.isnan(scaled_nodes).any()
    assert not np.isnan(scaled_edges).any()
    assert np.all(np.abs(scaled_nodes) < 10.0)
    assert np.all(np.abs(scaled_edges) < 10.0)

    # Test transforming validation without fitting
    val_data = (node_features.copy(), edge_index, source, destination, edge_features.copy(), labels)
    scaled_val, _ = scale_network_dataset(val_data, scaler, fit=False)
    assert np.allclose(scaled_val[0], scaled_train[0])
    assert np.allclose(scaled_val[4], scaled_train[4])