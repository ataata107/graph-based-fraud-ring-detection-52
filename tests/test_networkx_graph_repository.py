import os
import tempfile

from src.config.graph_generation_config import GraphGenerationConfig
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def test_to_graph_produces_matching_node_and_edge_counts():
    data = IdentityGraphGeneratorService(
        GraphGenerationConfig(num_legitimate_accounts=15, num_fraud_rings=2)
    ).generate()

    graph = NetworkXGraphRepository().to_graph(data)

    assert graph.number_of_nodes() == len(data.nodes)
    assert graph.number_of_edges() == len(data.edges)


def test_save_and_load_graphml_round_trips_node_count():
    data = IdentityGraphGeneratorService(
        GraphGenerationConfig(num_legitimate_accounts=10, num_fraud_rings=1)
    ).generate()
    repository = NetworkXGraphRepository()
    graph = repository.to_graph(data)

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "graph.graphml")
        repository.save_graphml(graph, path)
        assert os.path.exists(path)

        loaded = repository.load_graphml(path)
        assert loaded.number_of_nodes() == graph.number_of_nodes()
        assert loaded.number_of_edges() == graph.number_of_edges()
