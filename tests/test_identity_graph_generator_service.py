from collections import defaultdict

from src.config.graph_generation_config import GraphGenerationConfig
from src.enums.edge_type import EdgeType
from src.enums.node_type import NodeType
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def _generate(**overrides):
    config = GraphGenerationConfig(**overrides)
    return IdentityGraphGeneratorService(config).generate()


def test_generates_expected_number_of_legitimate_accounts():
    data = _generate(num_legitimate_accounts=50, num_fraud_rings=0)

    legit_accounts = [
        n for n in data.nodes if n.node_type == NodeType.ACCOUNT and not n.is_fraud
    ]
    assert len(legit_accounts) == 50


def test_fraud_rings_have_ring_ids_and_expected_size_bounds():
    data = _generate(
        num_legitimate_accounts=10,
        num_fraud_rings=5,
        fraud_ring_size_min=3,
        fraud_ring_size_max=6,
    )

    ring_accounts = defaultdict(list)
    for node in data.nodes:
        if node.node_type == NodeType.ACCOUNT and node.is_fraud:
            assert node.ring_id is not None
            ring_accounts[node.ring_id].append(node.id)

    assert len(ring_accounts) == 5
    for accounts in ring_accounts.values():
        assert 3 <= len(accounts) <= 6


def test_fraud_ring_accounts_share_resources_within_ring():
    data = _generate(
        num_legitimate_accounts=5,
        num_fraud_rings=1,
        fraud_ring_size_min=4,
        fraud_ring_size_max=4,
        shared_resources_per_ring_min=1,
        shared_resources_per_ring_max=1,
    )

    device_edges = [e for e in data.edges if e.edge_type == EdgeType.USES_DEVICE]
    fraud_account_ids = {
        n.id for n in data.nodes if n.node_type == NodeType.ACCOUNT and n.is_fraud
    }

    devices_used_by_fraud_accounts = {
        e.target_id for e in device_edges if e.source_id in fraud_account_ids
    }
    # With a single-device pool of size 1 shared by all 4 ring accounts,
    # exactly one device should be shared across all of them.
    assert len(devices_used_by_fraud_accounts) == 1

    edges_to_shared_device = [
        e for e in device_edges if e.target_id in devices_used_by_fraud_accounts
    ]
    assert len(edges_to_shared_device) == 4


def test_legitimate_accounts_each_have_unique_resources():
    data = _generate(num_legitimate_accounts=20, num_fraud_rings=0)

    device_targets = [
        e.target_id for e in data.edges if e.edge_type == EdgeType.USES_DEVICE
    ]
    assert len(device_targets) == len(set(device_targets)) == 20


def test_generation_is_deterministic_given_same_seed():
    data_a = _generate(num_legitimate_accounts=30, num_fraud_rings=3, random_seed=7)
    data_b = _generate(num_legitimate_accounts=30, num_fraud_rings=3, random_seed=7)

    ids_a = sorted(n.id for n in data_a.nodes)
    ids_b = sorted(n.id for n in data_b.nodes)
    assert ids_a == ids_b
    assert len(data_a.edges) == len(data_b.edges)
