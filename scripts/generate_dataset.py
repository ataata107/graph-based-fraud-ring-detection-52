"""Generates the synthetic identity graph dataset and writes it to data/."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.graph_generation_config import GraphGenerationConfig
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_PATH = os.path.join(DATA_DIR, "identity_graph.graphml")


def main() -> None:
    config = GraphGenerationConfig()
    generator = IdentityGraphGeneratorService(config)
    repository = NetworkXGraphRepository()

    graph_data = generator.generate()
    graph = repository.to_graph(graph_data)

    os.makedirs(DATA_DIR, exist_ok=True)
    repository.save_graphml(graph, OUTPUT_PATH)

    num_fraud_accounts = sum(1 for n in graph_data.nodes if n.is_fraud)
    print(f"Nodes: {graph.number_of_nodes()}, Edges: {graph.number_of_edges()}")
    print(f"Fraud ring accounts: {num_fraud_accounts}")
    print(f"Saved graph to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
