from __future__ import annotations

from pathlib import Path

import pandas as pd


BANKSIM_PATH = Path(
    "data/raw/banksim/bs140513_032310.csv"
)

CHUNK_SIZE = 100_000


def main() -> None:
    if not BANKSIM_PATH.exists():
        raise FileNotFoundError(
            f"BankSim file not found: {BANKSIM_PATH}"
        )

    print("=" * 60)
    print("BankSim Dataset Audit")
    print("=" * 60)
    print(f"File: {BANKSIM_PATH}")
    print(f"Size: {BANKSIM_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print()

    # ---------------------------------------------------------
    # Read header first
    # ---------------------------------------------------------
    header = pd.read_csv(BANKSIM_PATH, nrows=5)

    print("Columns:")
    for column in header.columns:
        print(f"  - {column}")

    print()

    # ---------------------------------------------------------
    # Scan dataset in chunks
    # ---------------------------------------------------------
    total_rows = 0
    total_fraud = 0

    customer_counts = {}
    fraud_customers = set()

    min_step = None
    max_step = None

    missing_counts = None

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            BANKSIM_PATH,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        total_rows += len(chunk)

        print(
            f"Processed chunk {chunk_number} | "
            f"rows: {total_rows:,}"
        )

        # Missing values
        chunk_missing = chunk.isna().sum()

        if missing_counts is None:
            missing_counts = chunk_missing
        else:
            missing_counts += chunk_missing

        # Fraud
        if "fraud" in chunk.columns:
            fraud_mask = chunk["fraud"].eq(1)

            total_fraud += int(fraud_mask.sum())

        # Customer history
        if "customer" in chunk.columns:
            counts = chunk["customer"].value_counts()

            for customer, count in counts.items():
                customer_counts[customer] = (
                    customer_counts.get(customer, 0) + int(count)
                )

            if "fraud" in chunk.columns:
                fraud_customer_values = chunk.loc[
                    fraud_mask,
                    "customer",
                ]

                fraud_customers.update(
                    fraud_customer_values.dropna().unique()
                )

        # Temporal range
        if "step" in chunk.columns:
            chunk_min = chunk["step"].min()
            chunk_max = chunk["step"].max()

            if min_step is None:
                min_step = chunk_min
            else:
                min_step = min(min_step, chunk_min)

            if max_step is None:
                max_step = chunk_max
            else:
                max_step = max(max_step, chunk_max)

    # ---------------------------------------------------------
    # Results
    # ---------------------------------------------------------
    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)

    print(f"Total transactions : {total_rows:,}")

    if "fraud" in header.columns:
        print(f"Fraud transactions  : {total_fraud:,}")

        if total_rows:
            fraud_rate = total_fraud / total_rows * 100
            print(f"Fraud rate          : {fraud_rate:.4f}%")

    if customer_counts:
        unique_customers = len(customer_counts)

        print(f"Unique customers    : {unique_customers:,}")
        print()

        print("Customer history")
        print("-" * 60)

        thresholds = [1, 2, 3, 5, 6, 10, 20, 50, 100]

        for threshold in thresholds:
            count = sum(
                transactions >= threshold
                for transactions in customer_counts.values()
            )

            print(
                f"Customers with >= {threshold:>3} transactions:"
                f" {count:,}"
            )

        print()

        print("Potential sequence counts")
        print("-" * 60)

        for sequence_length in [3, 5, 10, 20]:
            sequences = sum(
                max(transactions - sequence_length, 0)
                for transactions in customer_counts.values()
            )

            print(
                f"Sequence length {sequence_length:>2}: "
                f"{sequences:,}"
            )

        print()

        print("Customer transaction distribution")
        print("-" * 60)

        distribution = {}

        for count in customer_counts.values():
            distribution[count] = (
                distribution.get(count, 0) + 1
            )

        for transactions in sorted(distribution):
            if transactions <= 20:
                print(
                    f"{transactions:>3} transaction(s): "
                    f"{distribution[transactions]:,} customers"
                )

        print()

        print(
            f"Customers involved in fraud: "
            f"{len(fraud_customers):,}"
        )

    if min_step is not None:
        print()
        print("Temporal range")
        print("-" * 60)
        print(f"Minimum step        : {min_step}")
        print(f"Maximum step        : {max_step}")

    if missing_counts is not None:
        print()
        print("Missing values")
        print("-" * 60)

        missing_found = False

        for column, count in missing_counts.items():
            if count > 0:
                missing_found = True
                print(f"{column}: {count:,}")

        if not missing_found:
            print("No missing values found.")

    print()
    print("Audit complete.")


if __name__ == "__main__":
    main()