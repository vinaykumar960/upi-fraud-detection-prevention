from __future__ import annotations

import pandas as pd


BANKSIM_BEHAVIOUR_COLUMNS = [
    "step",
    "amount",
    "transaction_type",
    "direction",
    "customer",
    "isFraud",
]


def prepare_banksim_behaviour_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Map BankSim into the canonical Behaviour Agent format.

    BankSim step is retained directly as simulation time/order.
    No artificial calendar timestamp is created.
    """

    required = {
        "step",
        "customer",
        "category",
        "amount",
        "fraud",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Missing required BankSim columns: "
            f"{sorted(missing)}"
        )

    work = df.copy()

    work["step"] = pd.to_numeric(
        work["step"],
        errors="coerce",
    )

    work["amount"] = pd.to_numeric(
        work["amount"],
        errors="coerce",
    )

    work["transaction_type"] = (
        work["category"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # BankSim does not provide transaction direction.
    # We therefore use a single explicit DEBIT convention
    # instead of inventing direction labels.
    work["direction"] = "DEBIT"

    work["customer"] = (
        work["customer"]
        .astype(str)
        .str.strip()
    )

    work["isFraud"] = pd.to_numeric(
        work["fraud"],
        errors="coerce",
    )

    if work["step"].isna().any():
        raise ValueError(
            "BankSim contains invalid step values."
        )

    if (work["step"] < 0).any():
        raise ValueError(
            "BankSim step must be non-negative."
        )

    if work["amount"].isna().any():
        raise ValueError(
            "BankSim contains invalid amounts."
        )

    if (work["amount"] < 0).any():
        raise ValueError(
            "BankSim amount cannot be negative."
        )

    if work["isFraud"].isna().any():
        raise ValueError(
            "BankSim contains invalid fraud labels."
        )

    if not work["isFraud"].isin([0, 1]).all():
        raise ValueError(
            "BankSim fraud labels must be 0 or 1."
        )

    return (
        work[BANKSIM_BEHAVIOUR_COLUMNS]
        .reset_index(drop=True)
    )