from dataclasses import dataclass

import torch


@dataclass
class GNNDataset:
    """Tensor inputs for the graph neural network classifier.

    node_features holds a minimal, non-relational per-account signal (see
    GNNDataPreparationService); all of the relational fraud-ring signal must
    come from propagating through normalized_adjacency during training.
    """

    account_ids: list[str]
    node_features: torch.Tensor
    normalized_adjacency: torch.Tensor
    labels: torch.Tensor
