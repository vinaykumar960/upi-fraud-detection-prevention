import numpy as np
import pandas as pd

from src.features.device_features import (
    CATEGORICAL_COLUMNS,
    DeviceFeatureTransformer,
    ID_NUMERIC_COLUMNS,
)


def make_sample():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [86400, 90000, 93600, 97200],
            "TransactionAmt": [100.0, 250.0, 50.0, 500.0],
            "ProductCD": ["W", "W", "C", "R"],
            "isFraud": [0, 1, 0, 0],
            "DeviceType": [
                "desktop",
                "mobile",
                np.nan,
                "desktop",
            ],
            "DeviceInfo": [
                "Windows",
                "SM-A300H Build/LRX22G",
                np.nan,
                "iOS Device",
            ],
            "id_01": [1.0, 2.0, np.nan, 4.0],
            "id_02": [10.0, 20.0, 30.0, np.nan],
            "id_05": [1.0, 2.0, 3.0, 4.0],
            "id_06": [1.0, 2.0, 3.0, 4.0],
            "id_11": [1.0, 2.0, 3.0, 4.0],
            "id_12": ["Found", "Found", "NotFound", "Found"],
            "id_13": [1.0, 2.0, 3.0, 4.0],
            "id_15": ["Found", "New", np.nan, "Found"],
            "id_16": ["Found", "Found", "NotFound", "Found"],
            "id_17": [1.0, 2.0, 3.0, 4.0],
            "id_19": [1.0, 2.0, 3.0, 4.0],
            "id_20": [1.0, 2.0, 3.0, 4.0],
            "id_28": ["Found", "Found", "New", "Found"],
            "id_29": ["Found", "Found", "New", "Found"],
            "id_30": ["Windows 10", "Android 7", np.nan, "iOS 11"],
            "id_31": ["Chrome", "Chrome Mobile", np.nan, "Safari"],
            "id_32": [24.0, 32.0, np.nan, 16.0],
            "id_33": ["1920x1080", "720x1280", np.nan, "1024x768"],
            "id_34": ["match", "match", np.nan, "match"],
            "id_35": ["T", "F", "T", "T"],
            "id_36": ["T", "F", "T", "T"],
            "id_37": ["T", "F", "T", "T"],
            "id_38": ["T", "F", "T", "T"],
        }
    )


def test_transformer_produces_finite_features():
    df = make_sample()

    transformer = DeviceFeatureTransformer()

    X = transformer.fit_transform(df)

    assert len(X) == len(df)
    assert len(X.columns) > 0
    assert np.isfinite(X.to_numpy()).all()


def test_feature_columns_are_consistent():
    df = make_sample()

    transformer = DeviceFeatureTransformer()

    X_train = transformer.fit_transform(df)
    X_test = transformer.transform(df)

    assert X_train.columns.tolist() == X_test.columns.tolist()


def test_missing_identity_is_handled():
    df = make_sample()

    transformer = DeviceFeatureTransformer()

    X = transformer.fit_transform(df)

    assert "identity_available" in X.columns
    assert X["identity_available"].isin([0, 1]).all()


def test_selected_identity_columns_are_present():
    from src.features.device_features import ID_CATEGORICAL_COLUMNS

    assert "id_01" in ID_NUMERIC_COLUMNS
    assert "id_38" in ID_CATEGORICAL_COLUMNS