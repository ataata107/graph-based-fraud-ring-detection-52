from src.config.graph_generation_config import GraphGenerationConfig
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.graph_feature_engineering_service import (
    GraphFeatureEngineeringService,
)
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def _features(**overrides):
    config = GraphGenerationConfig(**overrides)
    data = IdentityGraphGeneratorService(config).generate()
    graph = NetworkXGraphRepository().to_graph(data)
    return GraphFeatureEngineeringService().compute_features(graph)


def test_feature_table_has_one_row_per_account():
    features = _features(num_legitimate_accounts=20, num_fraud_rings=3)
    assert len(features) == 20 + features["is_fraud"].sum()
    assert all(idx.startswith("account_") for idx in features.index)


def test_legitimate_accounts_have_no_shared_resources():
    features = _features(
        num_legitimate_accounts=25, num_fraud_rings=0, legitimate_transaction_prob=0.0
    )
    legit = features[~features["is_fraud"]]

    assert (legit["shared_device_neighbors"] == 0).all()
    assert (legit["shared_ip_neighbors"] == 0).all()
    assert (legit["shared_payment_neighbors"] == 0).all()
    assert (legit["max_resource_sharing_degree"] <= 1).all()
    assert (legit["community_size"] == 1).all()


def test_fraud_ring_accounts_have_higher_shared_resource_counts_than_legit():
    features = _features(
        num_legitimate_accounts=30,
        num_fraud_rings=4,
        fraud_ring_size_min=5,
        fraud_ring_size_max=5,
        shared_resources_per_ring_min=1,
        shared_resources_per_ring_max=1,
        legitimate_transaction_prob=0.0,
    )
    fraud = features[features["is_fraud"]]
    legit = features[~features["is_fraud"]]

    assert fraud["max_resource_sharing_degree"].mean() > legit["max_resource_sharing_degree"].mean()
    assert fraud["shared_device_neighbors"].mean() > legit["shared_device_neighbors"].mean()
    # With a single shared device/IP/payment pool per 5-account ring, every
    # ring member should see exactly 4 other accounts sharing each resource.
    assert (fraud["max_resource_sharing_degree"] == 5).all()


def test_fraud_ring_forms_its_own_community_separate_from_legit_accounts():
    features = _features(
        num_legitimate_accounts=10,
        num_fraud_rings=1,
        fraud_ring_size_min=6,
        fraud_ring_size_max=6,
        shared_resources_per_ring_min=1,
        shared_resources_per_ring_max=1,
        legitimate_transaction_prob=0.0,
    )
    fraud = features[features["is_fraud"]]
    legit = features[~features["is_fraud"]]

    assert (fraud["community_size"] == 6).all()
    assert (legit["community_size"] == 1).all()
