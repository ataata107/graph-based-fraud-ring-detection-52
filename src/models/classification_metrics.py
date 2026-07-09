from dataclasses import dataclass


@dataclass(frozen=True)
class ClassificationMetrics:
    """Held-out test-set performance of a fraud classifier.

    This is the scorecard the later graph neural network baseline will need
    to beat: it captures both how well the model separates fraud rings from
    legitimate accounts (precision/recall/f1/roc_auc) and which engineered
    features it relied on to do so (feature_importances).
    """

    precision: float
    recall: float
    f1: float
    roc_auc: float
    feature_importances: dict[str, float]
