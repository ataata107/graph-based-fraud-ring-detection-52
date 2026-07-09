import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config.gnn_config import GNNConfig
from src.models.classification_metrics import ClassificationMetrics
from src.models.gnn_dataset import GNNDataset
from src.models.graph_convolutional_network import GraphConvolutionalNetwork


class GNNFraudRingClassifierService:
    """Trains a graph convolutional network to flag fraud-ring accounts.

    Unlike FraudRingClassifierService, no shared-resource counts or
    community sizes are computed by hand: the model receives only a minimal
    per-account feature and the raw account-projection adjacency, and has to
    recover the fraud-ring signal itself via message passing during
    training. Its held-out metrics are directly comparable to the
    engineered-feature baseline's.
    """

    def __init__(self, config: GNNConfig | None = None):
        self._config = config or GNNConfig()

    def train_and_evaluate(self, dataset: GNNDataset) -> ClassificationMetrics:
        torch.manual_seed(self._config.random_seed)

        train_mask, test_mask = self._train_test_masks(dataset)

        model = GraphConvolutionalNetwork(
            in_features=dataset.node_features.shape[1],
            hidden_dim=self._config.hidden_dim,
            dropout=self._config.dropout,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self._config.learning_rate,
            weight_decay=self._config.weight_decay,
        )
        class_weights = self._class_weights(dataset.labels[train_mask])

        model.train()
        for _ in range(self._config.num_epochs):
            optimizer.zero_grad()
            logits = model(dataset.node_features, dataset.normalized_adjacency)
            loss = F.cross_entropy(
                logits[train_mask], dataset.labels[train_mask], weight=class_weights
            )
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(dataset.node_features, dataset.normalized_adjacency)
            fraud_probabilities = F.softmax(logits, dim=1)[:, 1]
            predictions = logits.argmax(dim=1)

        y_true = dataset.labels[test_mask].numpy()
        y_pred = predictions[test_mask].numpy()
        y_score = fraud_probabilities[test_mask].numpy()

        return ClassificationMetrics(
            precision=precision_score(y_true, y_pred, zero_division=0),
            recall=recall_score(y_true, y_pred, zero_division=0),
            f1=f1_score(y_true, y_pred, zero_division=0),
            roc_auc=roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan"),
            feature_importances={},
        )

    def _train_test_masks(
        self, dataset: GNNDataset
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_accounts = len(dataset.account_ids)
        train_idx, test_idx = train_test_split(
            np.arange(num_accounts),
            test_size=self._config.test_size,
            random_state=self._config.random_seed,
            stratify=dataset.labels.numpy(),
        )
        train_mask = torch.zeros(num_accounts, dtype=torch.bool)
        train_mask[train_idx] = True
        test_mask = torch.zeros(num_accounts, dtype=torch.bool)
        test_mask[test_idx] = True
        return train_mask, test_mask

    @staticmethod
    def _class_weights(train_labels: torch.Tensor) -> torch.Tensor:
        counts = torch.bincount(train_labels, minlength=2).float()
        counts[counts == 0] = 1.0
        return counts.sum() / (2.0 * counts)
