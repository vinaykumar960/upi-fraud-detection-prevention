from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.behaviour_features import create_behaviour_features
from src.features.sequence_builder import SequenceDataset


def prepare_temporal_behaviour_sequences(
    df: pd.DataFrame,
    user_column: str,
    target_column: str = "isFraud",
    step_column: str = "step",
    train_end: float | None = None,
    validation_end: float | None = None,
    sequence_length: int = 5,
) -> tuple[SequenceDataset, SequenceDataset, SequenceDataset]:
    """
    Build causal behavioural sequences using temporal train/validation/test
    boundaries.

    Historical transactions are allowed to cross a split boundary because
    they represent information that would genuinely have been available
    before the target transaction.

    The target transaction itself determines the partition.

    For BankSim:
        train      = steps <= train_end
        validation = train_end < step <= validation_end
        test       = step > validation_end
    """
    required = {
        user_column,
        target_column,
        step_column,
        "amount",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Input dataframe is missing required columns: {sorted(missing)}"
        )

    if train_end is None or validation_end is None:
        raise ValueError(
            "train_end and validation_end must both be provided."
        )

    if train_end >= validation_end:
        raise ValueError(
            "train_end must be smaller than validation_end."
        )

    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")

    work = df.copy()

    # Preserve the original row identity so predictions can later be joined
    # back to the source transaction table.
    work["_original_index"] = np.arange(len(work))

    work[step_column] = pd.to_numeric(
        work[step_column],
        errors="coerce",
    )

    work[target_column] = pd.to_numeric(
        work[target_column],
        errors="coerce",
    )

    work["amount"] = pd.to_numeric(
        work["amount"],
        errors="coerce",
    )

    if work[step_column].isna().any():
        raise ValueError("step contains invalid values.")

    if work[target_column].isna().any():
        raise ValueError("target contains invalid values.")

    if work["amount"].isna().any():
        raise ValueError("amount contains invalid values.")

    if not np.isin(work[target_column].to_numpy(), [0, 1]).all():
        raise ValueError("target must contain only 0 and 1.")

    # Deterministic chronological ordering.
    #
    # BankSim has a step field but not an exact timestamp. Therefore,
    # original row order is used only as a deterministic tie-breaker for
    # transactions occurring at the same step.
    work[user_column] = work[user_column].astype(str)

    work = work.sort_values(
        [
            user_column,
            step_column,
            "_original_index",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    features = create_behaviour_features(
        work,
        user_column=user_column,
        step_column=step_column,
    )

    feature_values = features.to_numpy(dtype=np.float32)

    targets = work[target_column].to_numpy(dtype=np.int64)

    users = work[user_column].to_numpy(dtype=str)

    steps = work[step_column].to_numpy(dtype=np.float64)

    original_indices = work["_original_index"].to_numpy(dtype=np.int64)

    # Metadata belongs to the TARGET transaction, not the history window.
    metadata = pd.DataFrame(
    {
        "target_index": original_indices,
        "customer": users,
        "target_step": steps,
        "amount": work["amount"].to_numpy(dtype=np.float64),
        "isFraud": targets,
    }
)

    train_X = []
    train_y = []
    train_metadata = []

    validation_X = []
    validation_y = []
    validation_metadata = []

    test_X = []
    test_y = []
    test_metadata = []

    group_start = 0

    while group_start < len(work):
        group_end = group_start + 1
        current_user = users[group_start]

        while group_end < len(work) and users[group_end] == current_user:
            group_end += 1

        for i in range(
            group_start + sequence_length,
            group_end,
        ):
            X_sequence = feature_values[
                i - sequence_length : i
            ]

            target = targets[i]
            target_step = steps[i]
            target_metadata = metadata.iloc[i].to_dict()

            if target_step <= train_end:
                train_X.append(X_sequence)
                train_y.append(target)
                train_metadata.append(target_metadata)

            elif target_step <= validation_end:
                validation_X.append(X_sequence)
                validation_y.append(target)
                validation_metadata.append(target_metadata)

            else:
                test_X.append(X_sequence)
                test_y.append(target)
                test_metadata.append(target_metadata)

        group_start = group_end

    n_features = feature_values.shape[1]

    def make_dataset(
        X_list: list[np.ndarray],
        y_list: list[int],
        metadata_list: list[dict],
    ) -> SequenceDataset:
        if X_list:
            X = np.asarray(X_list, dtype=np.float32)
            y = np.asarray(y_list, dtype=np.int64)
        else:
            X = np.empty(
                (
                    0,
                    sequence_length,
                    n_features,
                ),
                dtype=np.float32,
            )
            y = np.empty(
                (0,),
                dtype=np.int64,
            )

        metadata_df = pd.DataFrame(metadata_list)

        return SequenceDataset(
            X=X,
            y=y,
            metadata=metadata_df,
        )

    return (
        make_dataset(
            train_X,
            train_y,
            train_metadata,
        ),
        make_dataset(
            validation_X,
            validation_y,
            validation_metadata,
        ),
        make_dataset(
            test_X,
            test_y,
            test_metadata,
        ),
    )