"""Trains the graph neural network classifier and reports test-set metrics."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.gnn_data_preparation_service import GNNDataPreparationService
from src.services.gnn_fraud_ring_classifier_service import GNNFraudRingClassifierService

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
GRAPH_PATH = os.path.join(DATA_DIR, "identity_graph.graphml")


def main() -> None:
    repository = NetworkXGraphRepository()
    graph = repository.load_graphml(GRAPH_PATH)

    dataset = GNNDataPreparationService().prepare(graph)
    metrics = GNNFraudRingClassifierService().train_and_evaluate(dataset)

    print(f"precision={metrics.precision:.3f} recall={metrics.recall:.3f} "
          f"f1={metrics.f1:.3f} roc_auc={metrics.roc_auc:.3f}")


if __name__ == "__main__":
    main()
