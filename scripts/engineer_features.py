"""Computes graph-theoretic account features and writes them to data/."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.graph_feature_engineering_service import (
    GraphFeatureEngineeringService,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INPUT_PATH = os.path.join(DATA_DIR, "identity_graph.graphml")
OUTPUT_PATH = os.path.join(DATA_DIR, "account_features.csv")


def main() -> None:
    repository = NetworkXGraphRepository()
    graph = repository.load_graphml(INPUT_PATH)

    features = GraphFeatureEngineeringService().compute_features(graph)
    features.to_csv(OUTPUT_PATH)

    fraud_features = features[features["is_fraud"]]
    legit_features = features[~features["is_fraud"]]
    print(f"Accounts: {len(features)} ({len(fraud_features)} fraud, {len(legit_features)} legit)")
    for column in [
        "max_resource_sharing_degree",
        "shared_device_neighbors",
        "shared_ip_neighbors",
        "shared_payment_neighbors",
        "community_size",
    ]:
        print(
            f"{column}: fraud mean={fraud_features[column].mean():.2f}, "
            f"legit mean={legit_features[column].mean():.2f}"
        )
    print(f"Saved features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
