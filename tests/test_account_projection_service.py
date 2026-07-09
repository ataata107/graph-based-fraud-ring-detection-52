from src.config.graph_generation_config import GraphGenerationConfig
from src.enums.node_type import NodeType
from src.repositories.networkx_graph_repository import NetworkXGraphRepository
from src.services.account_projection_service import AccountProjectionService
from src.services.identity_graph_generator_service import (
    IdentityGraphGeneratorService,
)


def _graph(**overrides):
    config = GraphGenerationConfig(**overrides)
    data = IdentityGraphGeneratorService(config).generate()
    return NetworkXGraphRepository().to_graph(data)


def _account_ids(graph):
    return [
        node_id
        for node_id, data in graph.nodes(data=True)
        if data.get("node_type") == NodeType.ACCOUNT.value
    ]


def test_fraud_ring_members_are_connected_in_the_projection():
    graph = _graph(
        num_legitimate_accounts=10,
        num_fraud_rings=1,
        fraud_ring_size_min=4,
        fraud_ring_size_max=4,
        shared_resources_per_ring_min=1,
        shared_resources_per_ring_max=1,
        legitimate_transaction_prob=0.0,
    )
    account_ids = _account_ids(graph)
    service = AccountProjectionService()

    resource_to_accounts = service.resource_to_accounts(graph, account_ids)
    projection = service.build_account_projection(graph, account_ids, resource_to_accounts)

    ring_accounts = [
        account_id for account_id in account_ids if graph.nodes[account_id]["is_fraud"]
    ]
    assert len(ring_accounts) == 4
    for account_a in ring_accounts:
        for account_b in ring_accounts:
            if account_a != account_b:
                assert projection.has_edge(account_a, account_b)


def test_isolated_legitimate_accounts_have_no_projection_edges():
    graph = _graph(
        num_legitimate_accounts=10, num_fraud_rings=0, legitimate_transaction_prob=0.0
    )
    account_ids = _account_ids(graph)
    service = AccountProjectionService()

    resource_to_accounts = service.resource_to_accounts(graph, account_ids)
    projection = service.build_account_projection(graph, account_ids, resource_to_accounts)

    assert projection.number_of_edges() == 0


def test_transaction_degree_counts_both_directions():
    graph = _graph(num_legitimate_accounts=20, num_fraud_rings=0)
    account_ids = _account_ids(graph)
    service = AccountProjectionService()

    total_transaction_edges = sum(
        1
        for _, _, data in graph.edges(data=True)
        if data.get("edge_type") == "transacts_with"
    )
    total_degree = sum(
        service.transaction_degree(graph, account_id) for account_id in account_ids
    )
    assert total_degree == 2 * total_transaction_edges
