from dataclasses import dataclass


@dataclass(frozen=True)
class GNNConfig:
    """Parameters controlling the graph neural network's architecture and training."""

    hidden_dim: int = 16
    num_epochs: int = 200
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    dropout: float = 0.3
    test_size: float = 0.3
    random_seed: int = 42
