from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.features.network_features import build_temporal_snapshot


DEFAULT_PAYSIM_PATH = (
    Path("data")
    / "raw"
    / "paysim"
    / "PS_20174392719_1491204439457_log.csv"
)

NETWORK_USECOLS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud",
]


def validate_network_loader_args(
    start_step: int,
    end_step: int | None,
    history_window: int,
    chunksize: int,
) -> None:
    if start_step < 1:
        raise ValueError("start_step must be >= 1.")

    if end_step is not None and end_step < start_step:
        raise ValueError("end_step must be >= start_step.")

    if history_window < 1:
        raise ValueError("history_window must be >= 1.")

    if chunksize <= 0:
        raise ValueError("chunksize must be > 0.")


def iter_paysim_steps(
    file_path: str | Path = DEFAULT_PAYSIM_PATH,
    start_step: int = 1,
    end_step: int | None = 743,
    chunksize: int = 250_000,
) -> Iterator[tuple[int, pd.DataFrame]]:
    """
    Stream PaySim one complete step at a time.

    The PaySim dataset is ordered chronologically by `step`.
    Chunk boundaries may split a step, so rows are buffered until
    the complete step is available.
    """

    if end_step is None:
        end_step = 743

    validate_network_loader_args(
        start_step=start_step,
        end_step=end_step,
        history_window=1,
        chunksize=chunksize,
    )

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"PaySim dataset is empty: {path}"
        )

    pending_step: int | None = None
    pending_rows: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        path,
        usecols=NETWORK_USECOLS,
        chunksize=chunksize,
    ):
        chunk["step"] = pd.to_numeric(
            chunk["step"],
            errors="raise",
        ).astype("int64")

        # PaySim is chronological, but sorting the chunk gives
        # deterministic behavior even if a source chunk is not.
        chunk = chunk.sort_values(
            ["step"],
            kind="stable",
        )

        for step, step_df in chunk.groupby(
            "step",
            sort=False,
        ):
            step = int(step)

            if pending_step is None:
                pending_step = step

            if step != pending_step:
                complete_step = pd.concat(
                    pending_rows,
                    ignore_index=True,
                )

                if (
                    pending_step >= start_step
                    and pending_step <= end_step
                ):
                    yield pending_step, complete_step

                if pending_step > end_step:
                    return

                pending_step = step
                pending_rows = []

            pending_rows.append(
                step_df.copy()
            )

    # Flush final buffered step.
    if pending_step is not None and pending_rows:
        complete_step = pd.concat(
            pending_rows,
            ignore_index=True,
        )

        if (
            pending_step >= start_step
            and pending_step <= end_step
        ):
            yield pending_step, complete_step


def iter_temporal_network_snapshots(
    file_path: str | Path = DEFAULT_PAYSIM_PATH,
    start_step: int = 1,
    end_step: int | None = 743,
    history_window: int = 24,
    step_stride: int = 1,
    max_snapshots: int | None = None,
    chunksize: int = 250_000,
) -> Iterator[tuple[int, object]]:
    """
    Stream causal Network Agent snapshots.

    For target step t:

        history = [t-history_window, ..., t-1]
        target  = t

    No transaction from step t or later enters the historical graph.

    The stream starts at step 1 internally so that validation/test
    targets can still use historical context from earlier partitions.
    """

    if end_step is None:
        end_step = 743

    if step_stride < 1:
        raise ValueError("step_stride must be >= 1.")

    validate_network_loader_args(
        start_step=start_step,
        end_step=end_step,
        history_window=history_window,
        chunksize=chunksize,
    )

    # We need to read from the beginning to preserve history for
    # validation/test steps.
    required_read_start = max(
        1,
        start_step - history_window,
    )

    history: deque[
        tuple[int, pd.DataFrame]
    ] = deque(maxlen=history_window)

    yielded_count = 0
    next_target_step = start_step

    for step, current_df in iter_paysim_steps(
        file_path=file_path,
        start_step=required_read_start,
        end_step=end_step,
        chunksize=chunksize,
    ):
        if step < start_step:
            history.append(
                (step, current_df)
            )
            continue

        if step >= next_target_step:
            # If step_stride > 1 (sampling mode), require both fraud and non-fraud classes
            # so we only build snapshots that are valid for model training and evaluation.
            if step_stride > 1 and current_df["isFraud"].nunique() < 2:
                history.append(
                    (step, current_df)
                )
                continue

            history_df = (
                pd.concat(
                    [df for _, df in history],
                    ignore_index=True,
                )
                if history
                else pd.DataFrame(
                    columns=NETWORK_USECOLS
                )
            )

            combined = pd.concat(
                [history_df, current_df],
                ignore_index=True,
            )

            snapshot = build_temporal_snapshot(
                combined,
                target_step=step,
                history_window=history_window,
            )

            yield step, snapshot
            yielded_count += 1

            if max_snapshots is not None and yielded_count >= max_snapshots:
                break

            next_target_step = step + step_stride

        history.append(
            (step, current_df)
        )


def get_network_snapshot_data(snapshot):
    """
    Convert a NetworkGraphSnapshot into the tuple expected by
    NetworkAgent.fit() / NetworkAgent.predict_proba().
    """

    from src.features.network_edge_features import (
        build_target_edge_features,
    )

    target_edges = snapshot.target_edges

    edge_features, _ = build_target_edge_features(
        target_edges
    )

    source_nodes = target_edges[
        "source_node"
    ].to_numpy(dtype="int64")

    destination_nodes = target_edges[
        "destination_node"
    ].to_numpy(dtype="int64")

    labels = target_edges[
        "isFraud"
    ].to_numpy(dtype="int64")

    return (
        snapshot.node_features,
        snapshot.edge_index,
        source_nodes,
        destination_nodes,
        edge_features,
        labels,
    )