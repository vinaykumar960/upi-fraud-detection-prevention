from __future__ import annotations

from collections import Counter

import pandas as pd


PAYSim_PATH = (
    "data/raw/paysim/"
    "PS_20174392719_1491204439457_log.csv"
)

CHUNK_SIZE = 500_000


def main() -> None:
    print("Loading PaySim user statistics...")
    print(f"File: {PAYSim_PATH}")
    print()

    user_counts: Counter[str] = Counter()
    user_fraud_counts: Counter[str] = Counter()

    total_rows = 0
    total_fraud = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            PAYSim_PATH,
            usecols=["nameOrig", "isFraud"],
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        total_rows += len(chunk)

        fraud_mask = chunk["isFraud"].eq(1)
        total_fraud += int(fraud_mask.sum())

        counts = chunk["nameOrig"].value_counts()
        user_counts.update(counts.to_dict())

        fraud_users = chunk.loc[fraud_mask, "nameOrig"]
        if not fraud_users.empty:
            fraud_counts = fraud_users.value_counts()
            user_fraud_counts.update(fraud_counts.to_dict())

        print(
            f"Processed chunk {chunk_number} | "
            f"rows: {total_rows:,}"
        )

    print()
    print("=" * 60)
    print("PaySim Behaviour User Analysis")
    print("=" * 60)

    unique_users = len(user_counts)

    users_1_plus = sum(
        count >= 1
        for count in user_counts.values()
    )

    users_2_plus = sum(
        count >= 2
        for count in user_counts.values()
    )

    users_3_plus = sum(
        count >= 3
        for count in user_counts.values()
    )

    users_5_plus = sum(
        count >= 5
        for count in user_counts.values()
    )

    users_6_plus = sum(
        count >= 6
        for count in user_counts.values()
    )

    users_10_plus = sum(
        count >= 10
        for count in user_counts.values()
    )

    users_20_plus = sum(
        count >= 20
        for count in user_counts.values()
    )

    users_50_plus = sum(
        count >= 50
        for count in user_counts.values()
    )

    print(f"Total transactions : {total_rows:,}")
    print(f"Total fraud        : {total_fraud:,}")
    print(f"Unique users       : {unique_users:,}")
    print()

    print("Users by minimum transaction history")
    print("-" * 60)

    print(f"≥ 1 transaction    : {users_1_plus:,}")
    print(f"≥ 2 transactions   : {users_2_plus:,}")
    print(f"≥ 3 transactions   : {users_3_plus:,}")
    print(f"≥ 5 transactions   : {users_5_plus:,}")
    print(f"≥ 6 transactions   : {users_6_plus:,}")
    print(f"≥ 10 transactions  : {users_10_plus:,}")
    print(f"≥ 20 transactions  : {users_20_plus:,}")
    print(f"≥ 50 transactions  : {users_50_plus:,}")

    print()
    print("Potential sequence counts")
    print("-" * 60)

    # A sequence length of 5 requires at least
    # 6 transactions per user to make one prediction.
    potential_sequences_5 = sum(
        max(count - 5, 0)
        for count in user_counts.values()
    )

    potential_sequences_10 = sum(
        max(count - 10, 0)
        for count in user_counts.values()
    )

    print(
        "Sequence length 5  : "
        f"{potential_sequences_5:,}"
    )

    print(
        "Sequence length 10 : "
        f"{potential_sequences_10:,}"
    )

    print()
    print("Users containing fraud")
    print("-" * 60)

    fraud_users = len(user_fraud_counts)

    print(f"Users with fraud    : {fraud_users:,}")

    fraud_with_history_5 = sum(
        user_counts[user] >= 6
        for user in user_fraud_counts
    )

    print(
        "Fraud users with "
        "≥6 transactions    : "
        f"{fraud_with_history_5:,}"
    )

    print()
    print("Transaction-history distribution")
    print("-" * 60)

    distribution = Counter(user_counts.values())

    for transaction_count in sorted(distribution):
        if transaction_count <= 10:
            print(
                f"{transaction_count:>3} transaction(s): "
                f"{distribution[transaction_count]:,} users"
            )

    print()
    print("Analysis complete.")


if __name__ == "__main__":
    main()