from __future__ import annotations

import pandas as pd


def temporal_split(
    df: pd.DataFrame,
    time_column: str = "step",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split transaction data chronologically using time boundaries.

    All transactions belonging to the same time step remain
    in the same partition.

    Earlier time steps are used for training, followed by
    validation, followed by the final test set.
    """

    total_fraction = (
        train_fraction
        + validation_fraction
        + test_fraction
    )

    if abs(total_fraction - 1.0) > 1e-9:
        raise ValueError(
            "train_fraction + validation_fraction + "
            "test_fraction must equal 1.0."
        )

    if time_column not in df.columns:
        raise ValueError(
            f"Time column '{time_column}' not found in dataframe."
        )

    if df.empty:
        raise ValueError("Cannot split an empty dataframe.")

    # Sort chronologically.
    data = df.sort_values(time_column).reset_index(drop=True)

    unique_steps = sorted(data[time_column].unique())

    if len(unique_steps) < 3:
        raise ValueError(
            "At least 3 unique time steps are required "
            "for a train/validation/test split."
        )

    n_steps = len(unique_steps)

    train_step_count = max(
        1,
        int(n_steps * train_fraction),
    )

    validation_step_count = max(
        1,
        int(n_steps * validation_fraction),
    )

    # Make sure at least one time step remains for test.
    if train_step_count + validation_step_count >= n_steps:
        validation_step_count = max(
            1,
            n_steps - train_step_count - 1,
        )

    train_end = train_step_count
    validation_end = train_step_count + validation_step_count

    train_steps = unique_steps[:train_end]
    validation_steps = unique_steps[train_end:validation_end]
    test_steps = unique_steps[validation_end:]

    train = data[
        data[time_column].isin(train_steps)
    ].copy()

    validation = data[
        data[time_column].isin(validation_steps)
    ].copy()

    test = data[
        data[time_column].isin(test_steps)
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "Temporal split produced an empty dataset partition."
        )

    # Explicit temporal leakage checks.
    if train[time_column].max() >= validation[time_column].min():
        raise RuntimeError(
            "Temporal leakage detected between train and validation."
        )

    if validation[time_column].max() >= test[time_column].min():
        raise RuntimeError(
            "Temporal leakage detected between validation and test."
        )

    return train, validation, test