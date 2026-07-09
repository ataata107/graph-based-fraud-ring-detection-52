import pandas as pd
import pytest

from src.config.classifier_config import ClassifierConfig
from src.config.graph_generation_config import GraphGenerationConfig
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.fraud_ring_classifier_service import FraudRingClassifierService
from src.services.graph_feature_engineering_service import (
    GraphFeatureEngineeringService,
)
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def _synthetic_features() -> pd.DataFrame:
    rows = []
    for i in range(60):
        rows.append(
            {
                "account_id": f"legit_{i}",
                "is_fraud": False,
                "transaction_degree": 1,
                "shared_device_neighbors": 0,
                "shared_ip_neighbors": 0,
                "shared_payment_neighbors": 0,
                "max_resource_sharing_degree": 1,
                "community_size": 1,
            }
        )
    for i in range(20):
        rows.append(
            {
                "account_id": f"fraud_{i}",
                "is_fraud": True,
                "transaction_degree": 5,
                "shared_device_neighbors": 4,
                "shared_ip_neighbors": 4,
                "shared_payment_neighbors": 4,
                "max_resource_sharing_degree": 5,
                "community_size": 5,
            }
        )
    return pd.DataFrame(rows).set_index("account_id")


def test_classifier_achieves_strong_separation_on_clearly_separable_features():
    features = _synthetic_features()
    metrics = FraudRingClassifierService(ClassifierConfig(test_size=0.3)).train_and_evaluate(
        features
    )

    assert metrics.precision >= 0.9
    assert metrics.recall >= 0.9
    assert metrics.roc_auc >= 0.9


def test_feature_importances_cover_all_input_features_and_sum_to_one():
    features = _synthetic_features()
    metrics = FraudRingClassifierService().train_and_evaluate(features)

    assert set(metrics.feature_importances.keys()) == {
        "transaction_degree",
        "shared_device_neighbors",
        "shared_ip_neighbors",
        "shared_payment_neighbors",
        "max_resource_sharing_degree",
        "community_size",
    }
    assert sum(metrics.feature_importances.values()) == pytest.approx(1.0, abs=1e-6)


def test_classifier_trains_end_to_end_on_generated_graph_features():
    config = GraphGenerationConfig(
        num_legitimate_accounts=150,
        num_fraud_rings=15,
        fraud_ring_size_min=5,
        fraud_ring_size_max=8,
    )
    data = IdentityGraphGeneratorService(config).generate()
    graph = NetworkXGraphRepository().to_graph(data)
    features = GraphFeatureEngineeringService().compute_features(graph)

    metrics = FraudRingClassifierService().train_and_evaluate(features)

    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert metrics.roc_auc > 0.5
