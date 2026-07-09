"""Trains the baseline fraud classifier on engineered features and reports test-set metrics."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.services.fraud_ring_classifier_service import FraudRingClassifierService

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FEATURES_PATH = os.path.join(DATA_DIR, "account_features.csv")


def main() -> None:
    features = pd.read_csv(FEATURES_PATH, index_col="account_id")

    metrics = FraudRingClassifierService().train_and_evaluate(features)

    print(f"precision={metrics.precision:.3f} recall={metrics.recall:.3f} "
          f"f1={metrics.f1:.3f} roc_auc={metrics.roc_auc:.3f}")
    print("Feature importances:")
    for feature, importance in sorted(
        metrics.feature_importances.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {feature}: {importance:.3f}")


if __name__ == "__main__":
    main()
