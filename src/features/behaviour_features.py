from __future__ import annotations

import numpy as np
import pandas as pd


BEHAVIOUR_FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "step",
    "step_delta",
    "transactions_previous_step",
    "transactions_last_24_steps",
    "amount_last_24_steps",
    "user_mean_amount_before",
    "user_std_amount_before",
    "amount_zscore_before",
    "user_transaction_count_before",
]


def create_behaviour_features(
    df: pd.DataFrame,
    user_column: str | None = None,
    step_column: str = "step",
) -> pd.DataFrame:
    """
    Create causal behavioural features.

    Every historical feature is calculated using only transactions
    strictly before the current transaction.

    BankSim `step` is treated as simulation order/index.
    It is NOT interpreted as a real-world calendar timestamp.
    """

    required = {"amount", step_column}

    if user_column is not None:
        required.add(user_column)

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required behaviour columns: {sorted(missing)}"
        )

    work = df.copy()

    # Preserve original input order.
    work["_original_index"] = np.arange(len(work))

    work[step_column] = pd.to_numeric(
        work[step_column],
        errors="coerce",
    )

    work["amount"] = pd.to_numeric(
        work["amount"],
        errors="coerce",
    )

    if work[step_column].isna().any():
        raise ValueError(
            "Behaviour step contains invalid values."
        )

    if work["amount"].isna().any():
        raise ValueError(
            "Behaviour amount contains invalid values."
        )

    if (work["amount"] < 0).any():
        raise ValueError(
            "Behaviour amount cannot be negative."
        )

    # Create the behavioural user identifier.
    if user_column is None:
        work["_behaviour_user"] = "personal_user"
    else:
        if work[user_column].isna().any():
            raise ValueError(
                "Behaviour user column contains missing values."
            )

        work["_behaviour_user"] = (
            work[user_column]
            .astype(str)
            .str.strip()
        )

    # Stable chronological ordering.
    #
    # When multiple transactions have the same BankSim step,
    # original row order is used only as a deterministic tie-breaker.
    work = work.sort_values(
        [
            "_behaviour_user",
            step_column,
            "_original_index",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    work["log_amount"] = np.log1p(
        work["amount"]
    )

    feature_arrays = {
        column: np.zeros(
            len(work),
            dtype=np.float64,
        )
        for column in BEHAVIOUR_FEATURE_COLUMNS
    }

    users = work["_behaviour_user"].to_numpy()

    steps = work[step_column].to_numpy(
        dtype=np.float64
    )

    amounts = work["amount"].to_numpy(
        dtype=np.float64
    )

    start = 0

    while start < len(work):

        end = start + 1

        user = users[start]

        while (
            end < len(work)
            and users[end] == user
        ):
            end += 1

        user_steps = steps[start:end]

        user_amounts = amounts[start:end]

        history_steps: list[float] = []

        history_amounts: list[float] = []

        for local_index in range(
            end - start
        ):
            row_index = start + local_index

            current_step = user_steps[
                local_index
            ]

            current_amount = user_amounts[
                local_index
            ]

            # ---------------------------------------------------------
            # All features inside this block use ONLY previous rows.
            # ---------------------------------------------------------

            if history_steps:

                previous_step = history_steps[-1]

                feature_arrays[
                    "step_delta"
                ][row_index] = (
                    current_step
                    - previous_step
                )

                previous_amounts = np.asarray(
                    history_amounts,
                    dtype=np.float64,
                )

                mean_amount = (
                    previous_amounts.mean()
                )

                feature_arrays[
                    "user_mean_amount_before"
                ][row_index] = mean_amount

                if len(previous_amounts) > 1:
                    std_amount = (
                        previous_amounts.std()
                    )
                else:
                    std_amount = 0.0

                feature_arrays[
                    "user_std_amount_before"
                ][row_index] = std_amount

                if std_amount > 0:
                    feature_arrays[
                        "amount_zscore_before"
                    ][row_index] = (
                        current_amount
                        - mean_amount
                    ) / std_amount

                feature_arrays[
                    "user_transaction_count_before"
                ][row_index] = len(
                    previous_amounts
                )

                history_steps_array = np.asarray(
                    history_steps,
                    dtype=np.float64,
                )

                # Previous 24 simulation steps.
                recent_24_mask = (
                    (
                        history_steps_array
                        >= current_step - 24
                    )
                    & (
                        history_steps_array
                        < current_step
                    )
                )

                feature_arrays[
                    "transactions_last_24_steps"
                ][row_index] = (
                    recent_24_mask.sum()
                )

                feature_arrays[
                    "amount_last_24_steps"
                ][row_index] = (
                    previous_amounts[
                        recent_24_mask
                    ].sum()
                )

                # Transactions exactly one simulation step earlier.
                previous_step_mask = (
                    history_steps_array
                    == current_step - 1
                )

                feature_arrays[
                    "transactions_previous_step"
                ][row_index] = (
                    previous_step_mask.sum()
                )

            # Add CURRENT transaction to history only AFTER
            # calculating all historical features.
            history_steps.append(
                current_step
            )

            history_amounts.append(
                current_amount
            )

        start = end

    # Current transaction features.
    feature_arrays["amount"] = amounts

    feature_arrays["log_amount"] = np.log1p(
        amounts
    )

    feature_arrays["step"] = steps

    features = pd.DataFrame(
        feature_arrays,
        index=work.index,
    )

    # Restore exact input order.
    features["_original_index"] = (
        work["_original_index"].to_numpy()
    )

    features = features.sort_values(
        "_original_index",
        kind="mergesort",
    )

    features = features[
        BEHAVIOUR_FEATURE_COLUMNS
    ].reset_index(drop=True)

    values = features.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Behaviour features contain NaN "
            "or infinite values."
        )

    return features