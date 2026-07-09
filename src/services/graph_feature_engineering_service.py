from collections import defaultdict

import networkx as nx
import pandas as pd
from networkx.algorithms.community import greedy_modularity_communities

from src.enums.edge_type import EdgeType
from src.enums.node_type import NodeType


class GraphFeatureEngineeringService:
    """Derives per-account graph features from an identity graph.

    Individual accounts can be built to look statistically normal in
    isolation, so the features here are all relational: how many other
    accounts share a device/IP/payment instrument with this one, and how
    large and dense the account's neighborhood is once shared resources and
    transactions are taken into account. These are the engineered-feature
    baseline that a later graph neural network will be compared against.
    """

    def compute_features(self, graph: nx.MultiDiGraph) -> pd.DataFrame:
        account_ids = [
            node_id
            for node_id, data in graph.nodes(data=True)
            if data.get("node_type") == NodeType.ACCOUNT.value
        ]

        resource_to_accounts = self._resource_to_accounts(graph, account_ids)
        account_projection = self._build_account_projection(
            graph, account_ids, resource_to_accounts
        )
        community_size_by_account = self._community_sizes(
            account_projection, account_ids
        )

        rows = []
        for account_id in account_ids:
            node_data = graph.nodes[account_id]
            shared_counts = self._shared_neighbor_counts(
                graph, account_id, resource_to_accounts
            )
            rows.append(
                {
                    "account_id": account_id,
                    "is_fraud": bool(node_data.get("is_fraud", False)),
                    "ring_id": node_data.get("ring_id") or None,
                    "transaction_degree": self._transaction_degree(graph, account_id),
                    "shared_device_neighbors": shared_counts[NodeType.DEVICE],
                    "shared_ip_neighbors": shared_counts[NodeType.IP_ADDRESS],
                    "shared_payment_neighbors": shared_counts[
                        NodeType.PAYMENT_INSTRUMENT
                    ],
                    "max_resource_sharing_degree": self._max_resource_sharing_degree(
                        graph, account_id, resource_to_accounts
                    ),
                    "community_size": community_size_by_account[account_id],
                }
            )

        return pd.DataFrame(rows).set_index("account_id")

    def _resource_to_accounts(
        self, graph: nx.MultiDiGraph, account_ids: list[str]
    ) -> dict[str, set[str]]:
        resource_to_accounts: dict[str, set[str]] = defaultdict(set)
        for account_id in account_ids:
            for _, resource_id, data in graph.out_edges(account_id, data=True):
                if data.get("edge_type") in (
                    EdgeType.USES_DEVICE.value,
                    EdgeType.USES_IP.value,
                    EdgeType.USES_PAYMENT_INSTRUMENT.value,
                ):
                    resource_to_accounts[resource_id].add(account_id)
        return resource_to_accounts

    def _shared_neighbor_counts(
        self,
        graph: nx.MultiDiGraph,
        account_id: str,
        resource_to_accounts: dict[str, set[str]],
    ) -> dict[NodeType, int]:
        by_resource_type: dict[NodeType, set[str]] = {
            NodeType.DEVICE: set(),
            NodeType.IP_ADDRESS: set(),
            NodeType.PAYMENT_INSTRUMENT: set(),
        }
        edge_type_to_node_type = {
            EdgeType.USES_DEVICE.value: NodeType.DEVICE,
            EdgeType.USES_IP.value: NodeType.IP_ADDRESS,
            EdgeType.USES_PAYMENT_INSTRUMENT.value: NodeType.PAYMENT_INSTRUMENT,
        }

        for _, resource_id, data in graph.out_edges(account_id, data=True):
            node_type = edge_type_to_node_type.get(data.get("edge_type"))
            if node_type is None:
                continue
            other_accounts = resource_to_accounts[resource_id] - {account_id}
            by_resource_type[node_type].update(other_accounts)

        return {node_type: len(accounts) for node_type, accounts in by_resource_type.items()}

    def _max_resource_sharing_degree(
        self,
        graph: nx.MultiDiGraph,
        account_id: str,
        resource_to_accounts: dict[str, set[str]],
    ) -> int:
        max_degree = 0
        for _, resource_id, data in graph.out_edges(account_id, data=True):
            if data.get("edge_type") in (
                EdgeType.USES_DEVICE.value,
                EdgeType.USES_IP.value,
                EdgeType.USES_PAYMENT_INSTRUMENT.value,
            ):
                max_degree = max(max_degree, len(resource_to_accounts[resource_id]))
        return max_degree

    def _transaction_degree(self, graph: nx.MultiDiGraph, account_id: str) -> int:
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

    def _build_account_projection(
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

    def _community_sizes(
        self, account_projection: nx.Graph, account_ids: list[str]
    ) -> dict[str, int]:
        edgeless_nodes = [
            node for node in account_projection if account_projection.degree(node) == 0
        ]
        connected_graph = account_projection.copy()
        connected_graph.remove_nodes_from(edgeless_nodes)

        community_size_by_account: dict[str, int] = {node: 1 for node in edgeless_nodes}

        if connected_graph.number_of_edges() > 0:
            communities = greedy_modularity_communities(connected_graph)
            for community in communities:
                for account_id in community:
                    community_size_by_account[account_id] = len(community)

        return {account_id: community_size_by_account.get(account_id, 1) for account_id in account_ids}
