import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config.classifier_config import ClassifierConfig
from src.models.classification_metrics import ClassificationMetrics

FEATURE_COLUMNS = [
    "transaction_degree",
    "shared_device_neighbors",
    "shared_ip_neighbors",
    "shared_payment_neighbors",
    "max_resource_sharing_degree",
    "community_size",
]
TARGET_COLUMN = "is_fraud"


class FraudRingClassifierService:
    """Trains a supervised baseline that flags fraud-ring accounts from engineered graph features.

    This is intentionally a non-graph model (a random forest over the
    per-account feature table from GraphFeatureEngineeringService): it exists
    to give the later graph neural network node-classifier a concrete
    baseline to beat, using only the relational signal that has already been
    hand-engineered rather than learned end-to-end from graph structure.
    """

    def __init__(self, config: ClassifierConfig | None = None):
        self._config = config or ClassifierConfig()

    def train_and_evaluate(self, features: pd.DataFrame) -> ClassificationMetrics:
        x = features[FEATURE_COLUMNS]
        y = features[TARGET_COLUMN].astype(int)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self._config.test_size,
            random_state=self._config.random_seed,
            stratify=y,
        )

        model = RandomForestClassifier(
            n_estimators=self._config.num_trees,
            class_weight="balanced",
            random_state=self._config.random_seed,
        )
        model.fit(x_train, y_train)

        predictions = model.predict(x_test)
        fraud_probabilities = model.predict_proba(x_test)[:, 1]

        return ClassificationMetrics(
            precision=precision_score(y_test, predictions, zero_division=0),
            recall=recall_score(y_test, predictions, zero_division=0),
            f1=f1_score(y_test, predictions, zero_division=0),
            roc_auc=roc_auc_score(y_test, fraud_probabilities),
            feature_importances=dict(zip(FEATURE_COLUMNS, model.feature_importances_)),
        )
