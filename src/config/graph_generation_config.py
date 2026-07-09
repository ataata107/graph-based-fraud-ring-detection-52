from dataclasses import dataclass


@dataclass(frozen=True)
class GraphGenerationConfig:
    """Parameters controlling synthetic identity-graph generation."""

    num_legitimate_accounts: int = 900
    num_fraud_rings: int = 15
    fraud_ring_size_min: int = 3
    fraud_ring_size_max: int = 9
    shared_resources_per_ring_min: int = 1
    shared_resources_per_ring_max: int = 3
    legitimate_transaction_prob: float = 0.02
    random_seed: int = 42
