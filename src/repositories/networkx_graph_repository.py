import networkx as nx

from src.models.entities import IdentityGraphData


class NetworkXGraphRepository:
    """Builds and persists an identity graph backed by NetworkX.

    Isolates the in-memory graph library and file format from the services
    that generate or analyze the graph, so the storage backend (NetworkX
    today, a property graph database in the future) can change independently.
    """

    def to_graph(self, data: IdentityGraphData) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()

        for node in data.nodes:
            graph.add_node(
                node.id,
                node_type=node.node_type.value,
                is_fraud=node.is_fraud,
                ring_id=node.ring_id or "",
            )

        for edge in data.edges:
            graph.add_edge(
                edge.source_id, edge.target_id, edge_type=edge.edge_type.value
            )

        return graph

    def save_graphml(self, graph: nx.MultiDiGraph, path: str) -> None:
        nx.write_graphml(graph, path)

    def load_graphml(self, path: str) -> nx.MultiDiGraph:
        return nx.read_graphml(path)
