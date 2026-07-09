from enum import Enum


class NodeType(str, Enum):
    """Entity types that can appear as nodes in the identity graph."""

    ACCOUNT = "account"
    DEVICE = "device"
    IP_ADDRESS = "ip_address"
    PAYMENT_INSTRUMENT = "payment_instrument"
