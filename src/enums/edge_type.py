from enum import Enum


class EdgeType(str, Enum):
    """Relationship types that can connect nodes in the identity graph."""

    USES_DEVICE = "uses_device"
    USES_IP = "uses_ip"
    USES_PAYMENT_INSTRUMENT = "uses_payment_instrument"
    TRANSACTS_WITH = "transacts_with"
