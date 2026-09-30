"""Small reference architectures used across tests."""
from tensor_engine import Graph


def mlp(depth: int = 2, act: str = "relu", biases: bool = True) -> Graph:
    """Input (fixed) -> `depth` hidden layers (width) -> output (fixed)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(depth):
        name = "W_in" if i == 0 else f"W_h{i}"
        h = g.linear(h, n, name)
        if biases:
            h = g.bias(h, "b_in" if i == 0 else f"b_h{i}")
        h = g.act(h, act, name=f"h{i}")
    y = g.linear(h, d_out, "W_out")
    if biases:
        y = g.bias(y, "b_out")
    g.loss(y)
    return g
