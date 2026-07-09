from dataclasses import dataclass


@dataclass(frozen=True)
class ClassifierConfig:
    """Parameters controlling the baseline fraud classifier's train/test split and model."""

    test_size: float = 0.3
    random_seed: int = 42
    num_trees: int = 200
