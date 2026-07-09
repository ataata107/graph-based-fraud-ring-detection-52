import torch

from src.config.graph_generation_config import GraphGenerationConfig
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.gnn_data_preparation_service import GNNDataPreparationService
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def _graph(**overrides):
    config = GraphGenerationConfig(**overrides)
    data = IdentityGraphGeneratorService(config).generate()
    return NetworkXGraphRepository().to_graph(data)


def _dataset(**overrides):
    return GNNDataPreparationService().prepare(_graph(**overrides))


def test_dataset_shapes_match_account_count():
    dataset = _dataset(num_legitimate_accounts=20, num_fraud_rings=3)
    num_accounts = len(dataset.account_ids)

    assert dataset.node_features.shape == (num_accounts, 2)
    assert dataset.normalized_adjacency.shape == (num_accounts, num_accounts)
    assert dataset.labels.shape == (num_accounts,)


def test_node_features_exclude_hand_engineered_relational_signal():
    dataset = _dataset(num_legitimate_accounts=20, num_fraud_rings=3)

    # Only a constant bias term and (z-scored) transaction degree -- no
    # shared-resource counts or community size may leak in here.
    assert torch.all(dataset.node_features[:, 0] == 1.0)


def test_adjacency_is_symmetric_with_self_loops():
    dataset = _dataset(num_legitimate_accounts=15, num_fraud_rings=2)
    adjacency = dataset.normalized_adjacency

    assert torch.allclose(adjacency, adjacency.T)
    assert torch.all(torch.diagonal(adjacency) > 0)


def test_labels_match_fraud_ring_membership():
    graph = _graph(num_legitimate_accounts=20, num_fraud_rings=3)
    dataset = GNNDataPreparationService().prepare(graph)

    fraud_account_count = sum(
        1 for _, data in graph.nodes(data=True) if data.get("is_fraud")
    )
    assert dataset.labels.sum().item() == fraud_account_count
