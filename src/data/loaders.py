from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd


DEFAULT_PAYSIM_PATH = (
    Path("data")
    / "raw"
    / "paysim"
    / "PS_20174392719_1491204439457_log.csv"
)


def load_paysim(
    file_path: str | Path = DEFAULT_PAYSIM_PATH,
    chunksize: int | None = None,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    """
    Load the PaySim dataset.

    Parameters
    ----------
    file_path:
        Path to the PaySim CSV.

    chunksize:
        If None, load the complete dataset.
        Otherwise return an iterator of DataFrame chunks.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"PaySim dataset is empty: {path}"
        )

    return pd.read_csv(
        path,
        chunksize=chunksize,
    )


def load_paysim_sample(
    file_path: str | Path = DEFAULT_PAYSIM_PATH,
    nrows: int = 100_000,
) -> pd.DataFrame:
    """
    Load a small sequential sample of PaySim.

    Useful for development and pipeline testing.
    """

    if nrows <= 0:
        raise ValueError(
            "nrows must be greater than zero."
        )

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {path}"
        )

    return pd.read_csv(
        path,
        nrows=nrows,
    )


def load_paysim_temporal_partitions(
    file_path: str | Path = DEFAULT_PAYSIM_PATH,
    train_end_step: int = 520,
    validation_end_step: int = 631,
    chunksize: int = 250_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load PaySim into chronological train/validation/test partitions.

    Only Transaction Agent columns are loaded:

        step
        type
        amount
        isFraud

    Split boundaries:

        Train      : step <= 520
        Validation : 521 <= step <= 631
        Test       : step >= 632
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"PaySim dataset is empty: {path}"
        )

    if train_end_step >= validation_end_step:
        raise ValueError(
            "train_end_step must be smaller than "
            "validation_end_step."
        )

    if chunksize <= 0:
        raise ValueError(
            "chunksize must be greater than zero."
        )

    usecols = [
        "step",
        "type",
        "amount",
        "isFraud",
    ]

    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        chunksize=chunksize,
    ):

        train_chunk = chunk[
            chunk["step"] <= train_end_step
        ]

        validation_chunk = chunk[
            (chunk["step"] > train_end_step)
            & (chunk["step"] <= validation_end_step)
        ]

        test_chunk = chunk[
            chunk["step"] > validation_end_step
        ]

        if not train_chunk.empty:
            train_parts.append(
                train_chunk.copy()
            )

        if not validation_chunk.empty:
            validation_parts.append(
                validation_chunk.copy()
            )

        if not test_chunk.empty:
            test_parts.append(
                test_chunk.copy()
            )

    if not train_parts:
        raise ValueError(
            "No training transactions found."
        )

    if not validation_parts:
        raise ValueError(
            "No validation transactions found."
        )

    if not test_parts:
        raise ValueError(
            "No test transactions found."
        )

    train = pd.concat(
        train_parts,
        ignore_index=True,
    )

    validation = pd.concat(
        validation_parts,
        ignore_index=True,
    )

    test = pd.concat(
        test_parts,
        ignore_index=True,
    )

    return train, validation, test