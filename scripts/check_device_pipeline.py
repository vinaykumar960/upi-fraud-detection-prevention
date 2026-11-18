from pathlib import Path

from src.data.ieee_cis_loader import load_ieee_cis, temporal_split
from src.features.device_features import prepare_device_features


TRAIN_END = 10_437_998
VALIDATION_END = 13_151_846


def main() -> None:
    print("Loading IEEE-CIS data...")

    df = load_ieee_cis()

    print(f"Loaded rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(
        f"Identity available: "
        f"{df['identity_available'].mean() * 100:.2f}%"
    )

    train, validation, test = temporal_split(
        df,
        train_end=TRAIN_END,
        validation_end=VALIDATION_END,
    )

    print("\nTemporal split:")
    print(f"Train:       {len(train):,}")
    print(f"Validation:  {len(validation):,}")
    print(f"Test:        {len(test):,}")

    print("\nFraud distribution:")

    for name, split in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        fraud_rate = split["isFraud"].mean() * 100

        print(
            f"{name:<12}: "
            f"{split['isFraud'].sum():,} fraud / "
            f"{len(split):,} transactions "
            f"({fraud_rate:.4f}%)"
        )

    print("\nPreparing feature matrices...")

    X_train, X_validation, X_test, transformer = (
        prepare_device_features(
            train,
            validation,
            test,
        )
    )

    print("\nFeature matrix:")
    print(f"X_train:       {X_train.shape}")
    print(f"X_validation:  {X_validation.shape}")
    print(f"X_test:        {X_test.shape}")

    print("\nFeature names:")
    for i, feature in enumerate(transformer.feature_names, start=1):
        print(f"{i:>3}. {feature}")

    print("\nFinite-value check:")

    print(f"Train:      {X_train.notna().all().all()}")
    print(f"Validation: {X_validation.notna().all().all()}")
    print(f"Test:       {X_test.notna().all().all()}")

    print("\nPipeline check completed successfully.")


if __name__ == "__main__":
    main()