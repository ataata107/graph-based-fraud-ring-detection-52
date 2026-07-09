import random

from src.config.graph_generation_config import GraphGenerationConfig
from src.enums.edge_type import EdgeType
from src.enums.node_type import NodeType
from src.models.entities import Edge, IdentityGraphData, Node


class IdentityGraphGeneratorService:
    """Generates a synthetic identity graph of accounts, devices, IPs and
    payment instruments, with a configurable number of injected fraud rings.

    Legitimate accounts each get their own device/IP/payment instrument and
    occasionally transact with one another. Fraud rings simulate organized
    identity fraud by having multiple accounts abnormally share a small pool
    of devices/IPs/payment instruments -- the shared-resource pattern is the
    signal that graph-based fraud detection is designed to surface, since it
    is invisible to models that only look at individual accounts in isolation.
    """

    def __init__(self, config: GraphGenerationConfig):
        self._config = config
        self._random = random.Random(config.random_seed)
        self._node_counters: dict[NodeType, int] = {}
        self._ring_counter = 0

    def generate(self) -> IdentityGraphData:
        nodes: list[Node] = []
        edges: list[Edge] = []

        legitimate_account_ids = self._generate_legitimate_accounts(nodes, edges)
        self._generate_fraud_rings(nodes, edges)
        self._generate_legitimate_transactions(legitimate_account_ids, edges)

        return IdentityGraphData(nodes=nodes, edges=edges)

    def _generate_legitimate_accounts(
        self, nodes: list[Node], edges: list[Edge]
    ) -> list[str]:
        account_ids: list[str] = []
        for _ in range(self._config.num_legitimate_accounts):
            account = self._new_node(NodeType.ACCOUNT, is_fraud=False)
            device = self._new_node(NodeType.DEVICE)
            ip = self._new_node(NodeType.IP_ADDRESS)
            payment = self._new_node(NodeType.PAYMENT_INSTRUMENT)

            nodes.extend([account, device, ip, payment])
            edges.append(self._new_edge(account.id, device.id, EdgeType.USES_DEVICE))
            edges.append(self._new_edge(account.id, ip.id, EdgeType.USES_IP))
            edges.append(
                self._new_edge(
                    account.id, payment.id, EdgeType.USES_PAYMENT_INSTRUMENT
                )
            )
            account_ids.append(account.id)

        return account_ids

    def _generate_fraud_rings(self, nodes: list[Node], edges: list[Edge]) -> None:
        for _ in range(self._config.num_fraud_rings):
            ring_id = f"ring_{self._ring_counter}"
            self._ring_counter += 1
            ring_size = self._random.randint(
                self._config.fraud_ring_size_min, self._config.fraud_ring_size_max
            )

            shared_devices = self._new_shared_resource_pool(NodeType.DEVICE, nodes)
            shared_ips = self._new_shared_resource_pool(NodeType.IP_ADDRESS, nodes)
            shared_payments = self._new_shared_resource_pool(
                NodeType.PAYMENT_INSTRUMENT, nodes
            )

            ring_account_ids: list[str] = []
            for _ in range(ring_size):
                account = self._new_node(NodeType.ACCOUNT, is_fraud=True, ring_id=ring_id)
                nodes.append(account)
                ring_account_ids.append(account.id)

                device = self._random.choice(shared_devices)
                ip = self._random.choice(shared_ips)
                payment = self._random.choice(shared_payments)
                edges.append(
                    self._new_edge(account.id, device, EdgeType.USES_DEVICE)
                )
                edges.append(self._new_edge(account.id, ip, EdgeType.USES_IP))
                edges.append(
                    self._new_edge(
                        account.id, payment, EdgeType.USES_PAYMENT_INSTRUMENT
                    )
                )

            self._connect_ring_transactions(ring_account_ids, edges)

    def _new_shared_resource_pool(
        self, node_type: NodeType, nodes: list[Node]
    ) -> list[str]:
        pool_size = self._random.randint(
            self._config.shared_resources_per_ring_min,
            self._config.shared_resources_per_ring_max,
        )
        pool_ids: list[str] = []
        for _ in range(pool_size):
            resource = self._new_node(node_type)
            nodes.append(resource)
            pool_ids.append(resource.id)
        return pool_ids

    def _connect_ring_transactions(
        self, ring_account_ids: list[str], edges: list[Edge]
    ) -> None:
        for i, source_id in enumerate(ring_account_ids):
            for target_id in ring_account_ids[i + 1 :]:
                if self._random.random() < 0.5:
                    edges.append(
                        self._new_edge(source_id, target_id, EdgeType.TRANSACTS_WITH)
                    )

    def _generate_legitimate_transactions(
        self, account_ids: list[str], edges: list[Edge]
    ) -> None:
        for i, source_id in enumerate(account_ids):
            for target_id in account_ids[i + 1 :]:
                if self._random.random() < self._config.legitimate_transaction_prob:
                    edges.append(
                        self._new_edge(source_id, target_id, EdgeType.TRANSACTS_WITH)
                    )

    def _new_node(
        self,
        node_type: NodeType,
        is_fraud: bool = False,
        ring_id: str | None = None,
    ) -> Node:
        prefix = node_type.value
        count = self._node_counters.get(node_type, 0)
        self._node_counters[node_type] = count + 1
        return Node(
            id=f"{prefix}_{count}",
            node_type=node_type,
            is_fraud=is_fraud,
            ring_id=ring_id,
        )

    def _new_edge(self, source_id: str, target_id: str, edge_type: EdgeType) -> Edge:
        return Edge(source_id=source_id, target_id=target_id, edge_type=edge_type)
