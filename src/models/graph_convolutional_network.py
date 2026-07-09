import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolutionLayer(nn.Module):
    """One spectral graph-convolution step (Kipf & Welling, 2017): aggregate
    each node's symmetric-normalized neighborhood (including itself), then
    apply a learned linear transform."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(
        self, node_features: torch.Tensor, normalized_adjacency: torch.Tensor
    ) -> torch.Tensor:
        aggregated_neighbors = normalized_adjacency @ node_features
        return self.linear(aggregated_neighbors)


class GraphConvolutionalNetwork(nn.Module):
    """Two-layer GCN node classifier over the account-projection graph.

    Each layer lets every account absorb its direct neighbors' state; two
    stacked layers let it reach two hops out, which is enough to recognize a
    tightly-connected fraud ring by its shape rather than by any single
    hand-computed statistic.
    """

    def __init__(
        self, in_features: int, hidden_dim: int, num_classes: int = 2, dropout: float = 0.3
    ):
        super().__init__()
        self.conv1 = GraphConvolutionLayer(in_features, hidden_dim)
        self.conv2 = GraphConvolutionLayer(hidden_dim, num_classes)
        self._dropout = dropout

    def forward(
        self, node_features: torch.Tensor, normalized_adjacency: torch.Tensor
    ) -> torch.Tensor:
        hidden = F.relu(self.conv1(node_features, normalized_adjacency))
        hidden = F.dropout(hidden, p=self._dropout, training=self.training)
        return self.conv2(hidden, normalized_adjacency)
