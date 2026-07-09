from dataclasses import dataclass, field
from typing import Optional

from src.enums.edge_type import EdgeType
from src.enums.node_type import NodeType


@dataclass(frozen=True)
class Node:
    """A single entity (account, device, IP, payment instrument) in the identity graph."""

    id: str
    node_type: NodeType
    is_fraud: bool = False
    ring_id: Optional[str] = None
    attributes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    """A directed relationship between two nodes in the identity graph."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    attributes: dict = field(default_factory=dict)


@dataclass
class IdentityGraphData:
    """The full set of nodes and edges produced by graph generation."""

    nodes: list[Node]
    edges: list[Edge]
