from src.config.graph_generation_config import GraphGenerationConfig
from src.config.gnn_config import GNNConfig
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.gnn_data_preparation_service import GNNDataPreparationService
from src.services.gnn_fraud_ring_classifier_service import GNNFraudRingClassifierService
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def test_trains_and_evaluates_end_to_end_on_generated_graph():
    config = GraphGenerationConfig(
        num_legitimate_accounts=150,
        num_fraud_rings=15,
        fraud_ring_size_min=5,
        fraud_ring_size_max=8,
    )
    data = IdentityGraphGeneratorService(config).generate()
    graph = NetworkXGraphRepository().to_graph(data)

    dataset = GNNDataPreparationService().prepare(graph)
    metrics = GNNFraudRingClassifierService(
        GNNConfig(num_epochs=200, random_seed=1)
    ).train_and_evaluate(dataset)

    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    # A clearly-structured fraud ring, propagated over two GCN layers, should
    # be recoverable well above chance on held-out accounts.
    assert metrics.recall > 0.5
    assert metrics.roc_auc > 0.6


def test_training_is_deterministic_given_a_fixed_seed():
    config = GraphGenerationConfig(num_legitimate_accounts=60, num_fraud_rings=5)
    data = IdentityGraphGeneratorService(config).generate()
    graph = NetworkXGraphRepository().to_graph(data)
    dataset = GNNDataPreparationService().prepare(graph)

    gnn_config = GNNConfig(num_epochs=50, random_seed=7)
    metrics_a = GNNFraudRingClassifierService(gnn_config).train_and_evaluate(dataset)
    metrics_b = GNNFraudRingClassifierService(gnn_config).train_and_evaluate(dataset)

    assert metrics_a == metrics_b
