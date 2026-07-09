import torch

from src.models.graph_convolutional_network import GraphConvolutionalNetwork


def test_forward_pass_produces_per_class_logits_for_every_node():
    num_nodes, in_features, num_classes = 6, 3, 2
    node_features = torch.rand(num_nodes, in_features)
    identity_adjacency = torch.eye(num_nodes)

    model = GraphConvolutionalNetwork(
        in_features=in_features, hidden_dim=4, num_classes=num_classes
    )
    logits = model(node_features, identity_adjacency)

    assert logits.shape == (num_nodes, num_classes)


def test_message_passing_lets_a_node_see_its_neighbors():
    # Two isolated nodes with identical features must get identical logits;
    # connecting one to a differently-featured neighbor should change its
    # output, proving the adjacency actually participates in the forward pass.
    node_features = torch.tensor([[1.0], [1.0], [5.0]])
    isolated_adjacency = torch.eye(3)
    connected_adjacency = torch.tensor(
        [[0.5, 0.5, 0.0], [0.5, 0.5, 0.5], [0.0, 0.5, 1.0]]
    )

    torch.manual_seed(0)
    model = GraphConvolutionalNetwork(in_features=1, hidden_dim=4, num_classes=2)
    model.eval()

    logits_isolated = model(node_features, isolated_adjacency)
    logits_connected = model(node_features, connected_adjacency)

    assert torch.allclose(logits_isolated[0], logits_isolated[1])
    assert not torch.allclose(logits_connected[1], logits_isolated[1])
