from collections import defaultdict

import networkx as nx

from src.enums.edge_type import EdgeType
from src.enums.node_type import NodeType

RESOURCE_EDGE_TYPES = (
    EdgeType.USES_DEVICE.value,
    EdgeType.USES_IP.value,
    EdgeType.USES_PAYMENT_INSTRUMENT.value,
)


class AccountProjectionService:
    """Derives the account-to-account view of the identity graph.

    Two accounts are connected here if they share a device/IP/payment
    instrument or transact with each other directly. Both the hand-engineered
    feature baseline and the graph neural network consume this exact same
    notion of "which accounts are graph-connected", so it lives here once
    instead of being redefined by each consumer.
    """

    def resource_to_accounts(
        self, graph: nx.MultiDiGraph, account_ids: list[str]
    ) -> dict[str, set[str]]:
        resource_to_accounts: dict[str, set[str]] = defaultdict(set)
        for account_id in account_ids:
            for _, resource_id, data in graph.out_edges(account_id, data=True):
                if data.get("edge_type") in RESOURCE_EDGE_TYPES:
                    resource_to_accounts[resource_id].add(account_id)
        return resource_to_accounts

    def build_account_projection(
        self,
        graph: nx.MultiDiGraph,
        account_ids: list[str],
        resource_to_accounts: dict[str, set[str]],
    ) -> nx.Graph:
        projection = nx.Graph()
        projection.add_nodes_from(account_ids)

        for accounts_sharing_resource in resource_to_accounts.values():
            for account_a in accounts_sharing_resource:
                for account_b in accounts_sharing_resource:
                    if account_a < account_b:
                        projection.add_edge(account_a, account_b)

        for source_id, target_id, data in graph.edges(data=True):
            if (
                data.get("edge_type") == EdgeType.TRANSACTS_WITH.value
                and source_id in projection
                and target_id in projection
            ):
                projection.add_edge(source_id, target_id)

        return projection

    def transaction_degree(self, graph: nx.MultiDiGraph, account_id: str) -> int:
        out_count = sum(
            1
            for _, _, data in graph.out_edges(account_id, data=True)
            if data.get("edge_type") == EdgeType.TRANSACTS_WITH.value
        )
        in_count = sum(
            1
            for _, _, data in graph.in_edges(account_id, data=True)
            if data.get("edge_type") == EdgeType.TRANSACTS_WITH.value
        )
        return out_count + in_count
