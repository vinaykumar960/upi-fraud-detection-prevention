from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# IEEE-CIS identity features
# ---------------------------------------------------------------------------

ID_NUMERIC_COLUMNS = [
    "id_01",
    "id_02",
    "id_05",
    "id_06",
    "id_11",
    "id_13",
    "id_17",
    "id_19",
    "id_20",
    "id_32",
]


ID_CATEGORICAL_COLUMNS = [
    "id_12",
    "id_15",
    "id_16",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
]


# ---------------------------------------------------------------------------
# Base transaction/context features
# ---------------------------------------------------------------------------

BASE_TRANSACTION_COLUMNS = [
    "TransactionAmt",
    "log_transaction_amt",
    "transaction_hour",
    "transaction_day",
    "hour_sin",
    "hour_cos",
]


# Main categorical context features
CATEGORICAL_COLUMNS = [
    "ProductCD",
    "DeviceType",
    "device_platform",
]


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _normalise_string(value: object) -> str:
    """Convert a categorical value into a stable normalized string."""

    if pd.isna(value):
        return "__MISSING__"

    value = str(value).strip().lower()

    if not value:
        return "__MISSING__"

    return value


def _extract_device_platform(value: object) -> str:
    """
    Extract a general device platform from DeviceInfo.

    The raw DeviceInfo field contains many highly specific device/browser
    strings. Using the complete raw value can cause overfitting, so we
    convert it into broader platform categories.
    """

    value = _normalise_string(value)

    if value == "__MISSING__":
        return "__MISSING__"

    android_patterns = [
        "android",
        "build/",
        "sm-",
        "gt-",
        "moto ",
        "huawei",
        "honor",
        "xiaomi",
        "redmi",
        "oneplus",
        "pixel",
    ]

    ios_patterns = [
        "ios",
        "iphone",
        "ipad",
        "ipod",
    ]

    windows_patterns = [
        "windows",
        "win32",
        "win64",
    ]

    mac_patterns = [
        "macintosh",
        "mac os x",
        "macos",
    ]

    linux_patterns = [
        "linux",
        "ubuntu",
    ]

    if any(pattern in value for pattern in android_patterns):
        return "android"

    if any(pattern in value for pattern in ios_patterns):
        return "ios"

    if any(pattern in value for pattern in windows_patterns):
        return "windows"

    if any(pattern in value for pattern in mac_patterns):
        return "macos"

    if any(pattern in value for pattern in linux_patterns):
        return "linux"

    return "other"


# ---------------------------------------------------------------------------
# Transaction feature engineering
# ---------------------------------------------------------------------------


def _add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transaction amount and temporal context features."""

    result = df.copy()

    # -----------------------------------------------------------------------
    # Transaction amount
    # -----------------------------------------------------------------------

    amount = pd.to_numeric(
        result["TransactionAmt"],
        errors="coerce",
    )

    if amount.isna().any():
        raise ValueError(
            "TransactionAmt contains invalid values."
        )

    if (amount < 0).any():
        raise ValueError(
            "TransactionAmt contains negative values."
        )

    result["TransactionAmt"] = amount

    result["log_transaction_amt"] = np.log1p(amount)

    # -----------------------------------------------------------------------
    # TransactionDT
    # -----------------------------------------------------------------------

    # IEEE-CIS TransactionDT represents elapsed time from a reference point.
    seconds_per_day = 24 * 60 * 60

    elapsed_seconds = pd.to_numeric(
        result["TransactionDT"],
        errors="coerce",
    )

    if elapsed_seconds.isna().any():
        raise ValueError(
            "TransactionDT contains invalid values."
        )

    # Hour of day in [0, 24).
    result["transaction_hour"] = (
        (elapsed_seconds % seconds_per_day) / 3600
    ).astype(float)

    # Relative day number.
    result["transaction_day"] = (
        elapsed_seconds // seconds_per_day
    ).astype(float)

    # -----------------------------------------------------------------------
    # Cyclic time representation
    # -----------------------------------------------------------------------

    angle = (
        2
        * np.pi
        * result["transaction_hour"]
        / 24
    )

    result["hour_sin"] = np.sin(angle)
    result["hour_cos"] = np.cos(angle)

    return result


# ---------------------------------------------------------------------------
# Device feature engineering
# ---------------------------------------------------------------------------


def _add_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create general device/context representations."""

    result = df.copy()

    # Normalize DeviceType.
    result["DeviceType"] = result["DeviceType"].map(
        _normalise_string
    )

    # Reduce raw DeviceInfo to a general platform category.
    result["device_platform"] = result["DeviceInfo"].map(
        _extract_device_platform
    )

    # Explicitly preserve whether identity information exists.
    result["identity_available"] = (
        (result["DeviceType"] != "__MISSING__")
        | (result["device_platform"] != "__MISSING__")
    ).astype("int8")

    return result


# ---------------------------------------------------------------------------
# Leakage-safe feature transformer
# ---------------------------------------------------------------------------


@dataclass
class DeviceFeatureTransformer:
    """
    Leakage-safe feature transformer for the Device & Context Agent.

    All categorical mappings, frequency statistics, and numeric
    imputation values are learned only from the training partition.
    """

    category_maps: dict[str, dict[str, int]]
    frequency_maps: dict[str, dict[str, float]]
    numeric_medians: dict[str, float]
    feature_names: list[str]

    def __init__(self) -> None:
        self.category_maps = {}
        self.frequency_maps = {}
        self.numeric_medians = {}
        self.feature_names = []

    # -----------------------------------------------------------------------
    # Fit
    # -----------------------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
    ) -> "DeviceFeatureTransformer":
        """
        Fit encodings and statistics using training data only.
        """

        prepared = _add_transaction_features(
            _add_device_features(train_df)
        )

        # -------------------------------------------------------------------
        # Main categorical features
        # -------------------------------------------------------------------

        for column in CATEGORICAL_COLUMNS:
            values = prepared[column].map(
                _normalise_string
            )

            categories = sorted(
                values.unique()
            )

            self.category_maps[column] = {
                category: index
                for index, category in enumerate(categories)
            }

            frequencies = values.value_counts(
                normalize=True
            )

            self.frequency_maps[column] = (
                frequencies.to_dict()
            )

        # -------------------------------------------------------------------
        # Identity categorical features
        # -------------------------------------------------------------------

        for column in ID_CATEGORICAL_COLUMNS:
            values = prepared[column].map(
                _normalise_string
            )

            categories = sorted(
                values.unique()
            )

            self.category_maps[column] = {
                category: index
                for index, category in enumerate(categories)
            }

            frequencies = values.value_counts(
                normalize=True
            )

            self.frequency_maps[column] = (
                frequencies.to_dict()
            )

        # -------------------------------------------------------------------
        # Identity numeric features
        # -------------------------------------------------------------------

        for column in ID_NUMERIC_COLUMNS:
            values = pd.to_numeric(
                prepared[column],
                errors="coerce",
            )

            median = values.median()

            if pd.isna(median):
                median = 0.0

            self.numeric_medians[column] = float(
                median
            )

        # Build the frozen feature schema.
        self.feature_names = (
            self._build_feature_names()
        )

        return self

    # -----------------------------------------------------------------------
    # Transform
    # -----------------------------------------------------------------------

    def transform(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Transform data using only statistics learned during fit().
        """

        if not self.feature_names:
            raise RuntimeError(
                "DeviceFeatureTransformer must be fitted "
                "before transform()."
            )

        prepared = _add_transaction_features(
            _add_device_features(df)
        )

        features = pd.DataFrame(
            index=prepared.index
        )

        # -------------------------------------------------------------------
        # Transaction/context features
        # -------------------------------------------------------------------

        for column in BASE_TRANSACTION_COLUMNS:
            features[column] = pd.to_numeric(
                prepared[column],
                errors="coerce",
            )

        # -------------------------------------------------------------------
        # Identity numeric features
        # -------------------------------------------------------------------

        for column in ID_NUMERIC_COLUMNS:
            values = pd.to_numeric(
                prepared[column],
                errors="coerce",
            )

            # Training median is used for missing values.
            features[column] = values.fillna(
                self.numeric_medians[column]
            )

            # Missingness is explicitly retained.
            features[f"{column}_missing"] = (
                values.isna().astype("int8")
            )

        # -------------------------------------------------------------------
        # Main categorical features
        # -------------------------------------------------------------------

        for column in CATEGORICAL_COLUMNS:
            values = prepared[column].map(
                _normalise_string
            )

            mapping = self.category_maps[column]
            frequencies = self.frequency_maps[column]

            # Unknown validation/test categories become -1.
            features[f"{column}_encoded"] = (
                values
                .map(mapping)
                .fillna(-1)
                .astype("int32")
            )

            # Unknown categories receive frequency 0.
            features[f"{column}_frequency"] = (
                values
                .map(frequencies)
                .fillna(0.0)
            )

        # -------------------------------------------------------------------
        # Selected IEEE-CIS identity categorical features
        # -------------------------------------------------------------------

        for column in ID_CATEGORICAL_COLUMNS:
            values = prepared[column].map(
                _normalise_string
            )

            mapping = self.category_maps[column]
            frequencies = self.frequency_maps[column]

            features[f"{column}_encoded"] = (
                values
                .map(mapping)
                .fillna(-1)
                .astype("int32")
            )

            features[f"{column}_frequency"] = (
                values
                .map(frequencies)
                .fillna(0.0)
            )

        # -------------------------------------------------------------------
        # Identity availability
        # -------------------------------------------------------------------

        features["identity_available"] = (
            prepared["identity_available"]
            .astype("int8")
        )

        # -------------------------------------------------------------------
        # Final numerical safety check
        # -------------------------------------------------------------------

        features = features.replace(
            [np.inf, -np.inf],
            np.nan,
        ).fillna(0.0)

        if not np.isfinite(
            features.to_numpy()
        ).all():
            raise ValueError(
                "Device feature matrix contains "
                "non-finite values."
            )

        # Always return exactly the frozen feature schema.
        return features[
            self.feature_names
        ]

    # -----------------------------------------------------------------------
    # Fit + transform
    # -----------------------------------------------------------------------

    def fit_transform(
        self,
        train_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Fit on training data and transform it."""

        return self.fit(
            train_df
        ).transform(
            train_df
        )

    # -----------------------------------------------------------------------
    # Feature schema
    # -----------------------------------------------------------------------

    def _build_feature_names(
        self,
    ) -> list[str]:
        """Build the frozen feature-column list."""

        names = list(
            BASE_TRANSACTION_COLUMNS
        )

        # Numeric identity features + missing indicators.
        for column in ID_NUMERIC_COLUMNS:
            names.append(column)
            names.append(
                f"{column}_missing"
            )

        # Main categorical features.
        for column in CATEGORICAL_COLUMNS:
            names.append(
                f"{column}_encoded"
            )
            names.append(
                f"{column}_frequency"
            )

        # Identity categorical features.
        for column in ID_CATEGORICAL_COLUMNS:
            names.append(
                f"{column}_encoded"
            )
            names.append(
                f"{column}_frequency"
            )

        # Identity availability.
        names.append(
            "identity_available"
        )

        return names


# ---------------------------------------------------------------------------
# Complete train/validation/test preparation
# ---------------------------------------------------------------------------


def prepare_device_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    DeviceFeatureTransformer,
]:
    """
    Prepare leakage-safe train/validation/test feature matrices.

    The transformer is fitted exclusively on train_df.
    Validation and test data are transformed using frozen
    training statistics.
    """

    transformer = (
        DeviceFeatureTransformer()
    )

    X_train = transformer.fit_transform(
        train_df
    )

    X_validation = transformer.transform(
        validation_df
    )

    X_test = transformer.transform(
        test_df
    )

    return (
        X_train,
        X_validation,
        X_test,
        transformer,
    )