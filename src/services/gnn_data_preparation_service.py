import networkx as nx
import numpy as np
import torch

from src.enums.node_type import NodeType
from src.models.gnn_dataset import GNNDataset
from src.services.account_projection_service import AccountProjectionService


class GNNDataPreparationService:
    """Converts an identity graph into the tensors a GCN needs to train.

    The adjacency comes from the same account-projection graph the
    engineered-feature baseline uses (shared resources + direct
    transactions). The node features deliberately exclude that baseline's
    hand-computed relational statistics (shared-resource counts, community
    size) -- each account only contributes its own transaction count, a
    signal readable from that single account in isolation. Any fraud-ring
    signal beyond that has to be recovered by the GCN's message passing.
    """

    def __init__(self, account_projection_service: AccountProjectionService | None = None):
        self._account_projection_service = account_projection_service or AccountProjectionService()

    def prepare(self, graph: nx.MultiDiGraph) -> GNNDataset:
        account_ids = sorted(
            node_id
            for node_id, data in graph.nodes(data=True)
            if data.get("node_type") == NodeType.ACCOUNT.value
        )
        index_by_account = {account_id: i for i, account_id in enumerate(account_ids)}

        resource_to_accounts = self._account_projection_service.resource_to_accounts(
            graph, account_ids
        )
        projection = self._account_projection_service.build_account_projection(
            graph, account_ids, resource_to_accounts
        )

        node_features = self._node_features(graph, account_ids)
        normalized_adjacency = self._normalized_adjacency(
            projection, account_ids, index_by_account
        )
        labels = torch.tensor(
            [
                1 if graph.nodes[account_id].get("is_fraud") else 0
                for account_id in account_ids
            ],
            dtype=torch.long,
        )

        return GNNDataset(
            account_ids=account_ids,
            node_features=node_features,
            normalized_adjacency=normalized_adjacency,
            labels=labels,
        )

    def _node_features(self, graph: nx.MultiDiGraph, account_ids: list[str]) -> torch.Tensor:
        transaction_degrees = np.array(
            [
                self._account_projection_service.transaction_degree(graph, account_id)
                for account_id in account_ids
            ],
            dtype=np.float32,
        )
        bias = np.ones_like(transaction_degrees)
        features = np.stack([bias, self._z_score(transaction_degrees)], axis=1)
        return torch.tensor(features, dtype=torch.float32)

    def _normalized_adjacency(
        self,
        projection: nx.Graph,
        account_ids: list[str],
        index_by_account: dict[str, int],
    ) -> torch.Tensor:
        num_accounts = len(account_ids)
        adjacency = np.eye(num_accounts, dtype=np.float32)
        for source_id, target_id in projection.edges():
            i, j = index_by_account[source_id], index_by_account[target_id]
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

        degree = adjacency.sum(axis=1)
        inverse_sqrt_degree = np.where(degree > 0, np.power(degree, -0.5), 0.0)
        normalized = inverse_sqrt_degree[:, None] * adjacency * inverse_sqrt_degree[None, :]
        return torch.tensor(normalized, dtype=torch.float32)

    @staticmethod
    def _z_score(values: np.ndarray) -> np.ndarray:
        std = values.std()
        if std == 0:
            return np.zeros_like(values)
        return (values - values.mean()) / std
