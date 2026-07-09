# Graph-Based Fraud Ring Detection

A small end-to-end project exploring how graph analytics can surface
organized fraud that looks invisible when accounts are analyzed one at a
time. The core idea: individual fraudulent accounts can be built to look
statistically normal, but when a group of accounts shares the same device,
IP address, or payment instrument far more than chance would predict, that
shared-resource pattern is a strong signal of a coordinated fraud ring or
synthetic identity network.

## Project plan

1. **Synthetic identity graph generation** (this iteration) — produce a
   graph of accounts, devices, IP addresses, and payment instruments, with
   a configurable number of injected fraud rings that abnormally share
   resources.
2. Graph-theoretic feature engineering (degree, shared-neighbor counts,
   community detection) as a baseline fraud signal.
3. A graph neural network node-classification model that learns to flag
   fraud-ring accounts directly from graph structure, compared against the
   engineered-feature baseline.
4. A lightweight service layer that scores new accounts against the graph.

## Current status: synthetic data generation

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
  models/        graph entity dataclasses (Node, Edge, IdentityGraphData)
  config/        generation configuration
  repositories/  graph construction and persistence (NetworkX/GraphML)
  services/      graph generation and (later) analytics/modeling logic
scripts/         CLI entry points
tests/           unit tests
data/            generated graph output (not committed)
```
