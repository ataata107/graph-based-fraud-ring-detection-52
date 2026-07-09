# Graph-Based Fraud Ring Detection

A small end-to-end project exploring how graph analytics can surface
organized fraud that looks invisible when accounts are analyzed one at a
time. The core idea: individual fraudulent accounts can be built to look
statistically normal, but when a group of accounts shares the same device,
IP address, or payment instrument far more than chance would predict, that
shared-resource pattern is a strong signal of a coordinated fraud ring or
synthetic identity network.

## Project plan

1. **Synthetic identity graph generation** — produce a graph of accounts,
   devices, IP addresses, and payment instruments, with a configurable
   number of injected fraud rings that abnormally share resources.
2. **Graph-theoretic feature engineering** — degree, shared-neighbor counts,
   and community detection as a baseline fraud signal.
3. **Baseline supervised classifier** (this iteration) — a non-graph model
   trained on the engineered features, giving a concrete number the later
   graph neural network needs to beat.
4. A graph neural network node-classification model that learns to flag
   fraud-ring accounts directly from graph structure, compared against the
   engineered-feature baseline.
5. A lightweight service layer that scores new accounts against the graph.

## Current status: baseline supervised classifier

`src/services/fraud_ring_classifier_service.py` trains a random forest
(`class_weight="balanced"`, since fraud rings are a small minority of
accounts) on the engineered feature table to predict `is_fraud`, using a
stratified train/test split so the reported metrics are on held-out
accounts. It deliberately excludes `ring_id` from the feature set even
though it is present in the feature table, since `ring_id` is only ever
set on fraud accounts and would leak the label directly.

Running `scripts/train_baseline_classifier.py` on the generated dataset
gets perfect held-out precision/recall/ROC-AUC, because the injected fraud
rings share resources so much more than legitimate accounts that the
engineered features already separate the two classes almost linearly. The
`max_resource_sharing_degree`, `community_size`, and `transaction_degree`
features drive most of the model's decisions. This score is the baseline
the graph neural network in the next step needs to match without relying
on hand-engineered features.

### Train and evaluate the baseline classifier

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py
python scripts/engineer_features.py
python scripts/train_baseline_classifier.py
```

## Earlier status: graph feature engineering

`src/services/graph_feature_engineering_service.py` turns the identity
graph into a per-account feature table:

- `shared_device_neighbors` / `shared_ip_neighbors` / `shared_payment_neighbors`
  — how many other accounts share each resource type with this account.
- `max_resource_sharing_degree` — the largest number of accounts ever seen
  sharing a single resource this account uses.
- `transaction_degree` — how many `TRANSACTS_WITH` edges touch this account.
- `community_size` — the size of the community this account falls into once
  accounts are connected by shared resources and transactions, found via
  greedy modularity community detection over that account-projection graph.

These features exist because none of them are visible from an individual
account record in isolation -- they only emerge from the account's position
in the graph, which is exactly the blind spot graph analytics is meant to
close. Running `scripts/engineer_features.py` on the generated dataset
confirms the separation: fraud-ring accounts average a
`max_resource_sharing_degree` of ~6.5 versus ~1.0 for legitimate accounts,
and fall into communities of ~7 accounts versus one dominant community of
hundreds for the loosely-connected legitimate population.

### Generate features

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py
python scripts/engineer_features.py
```

This writes `data/account_features.csv` and prints fraud-vs-legitimate
feature means.

## Earlier status: synthetic data generation

`src/services/identity_graph_generator_service.py` generates a synthetic
identity graph:

- Legitimate accounts each get their own device, IP address, and payment
  instrument, plus a low background rate of transactions with each other.
- Fraud rings are generated as groups of accounts drawn from a small shared
  pool of devices/IPs/payment instruments, simulating synthetic identity
  fraud and organized account takeover rings.

The graph is built and persisted with `src/repositories/networkx_graph_repository.py`
(NetworkX in memory, GraphML on disk), kept separate from generation logic so
the storage backend can change later without touching the generator.

### Generate the dataset

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py
```

This writes `data/identity_graph.graphml` and prints summary node/edge
counts.

### Run tests

```bash
pytest
```

## Project layout

```
src/
  enums/         node and edge type enumerations
  models/        graph entities (Node, Edge, IdentityGraphData) and result types (ClassificationMetrics)
  config/        generation and classifier configuration
  repositories/  graph construction and persistence (NetworkX/GraphML)
  services/      graph generation, feature engineering, and classification
scripts/         CLI entry points
tests/           unit tests
data/            generated graph and feature output (not committed)
```
