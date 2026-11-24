## Case: residual message-passing graph network on a batch of small dense graphs

A graph regression network. Each example is a directed graph with a fixed number of nodes (6), given densely: node
features (4 per node), edge features (3 per ordered node pair) and a 0/1 adjacency matrix (`adj[b, i, j] = 1` when
node j sends a message to node i; it differs from graph to graph). Linear node and edge encoders lift the features to
the hidden size; the encoded edge features are computed once and read by every layer. Then L residual
message-passing layers, each pre-LayerNorm: with x = LayerNorm(h),

    m_ij = message_out(relu(message_in([x_i, x_j, e_ij])))      (a message for every ordered pair i, j)
    a_i  = sum_j adj_ij m_ij                                      (sum over node i's in-neighbours)
    h_i <- h_i + update([x_i, a_i])                               (update: a two-layer ReLU MLP, input [x_i, a_i])

`message_in` is one linear map of the concatenation [x_i, x_j, e_ij] (fan-in 3 x width), stored as its three
blocks (receiver block with the bias, sender block, edge block) and applied blockwise, which is the same function.
After the last layer a final LayerNorm, the mean over the graph's nodes, and a two-layer ReLU MLP readout give one
scalar per graph; the loss is the mean squared error against a target.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each with its own `lr`, `eps` and `weight_decay`;
betas fixed at (0.9, 0.999). Per step, for each parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

### Axes

- `width` (n): the hidden size. Grows: the encoders' outputs, the residual stream, the LayerNorms, every block of
  `message_in` (n x n each), `message_out`, the update MLP (input 2n, hidden n, output n), the readout's hidden
  layer (n x n) and the readout's input. Fixed: node count 6, node / edge input features (4 / 3), one target.
- `depth` (L): the number of message-passing layers (each with its own parameters; the edge encoding is shared by
  all of them).
- Fixed: the graphs (node count, input features, adjacency density), batch size and number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 graphs (node features
  4 x 6 x 4, edge features 4 x 6 x 6 x 3, adjacency 4 x 6 x 6).

### Knobs

None. The source has no rescalable scalar constant: residual updates are added unscaled, the aggregation is a plain
sum over neighbours and the pooling a plain mean over nodes; everything must be done through init std, lr, eps and
wd.

### Parameters

- `node_encoder.weight`: n x 4; `node_encoder.bias`: n.
- `edge_encoder.weight`: n x 3; `edge_encoder.bias`: n.
- `layers.*.norm.weight`, `layers.*.norm.bias`: the layer's pre-LayerNorm gain and bias, n each.
- `layers.*.message_in.receiver.weight` (n x n) and `layers.*.message_in.receiver.bias` (n): the block of the first
  message layer acting on x_i, plus that layer's bias.
- `layers.*.message_in.sender.weight`: the block acting on x_j, n x n.
- `layers.*.message_in.edge.weight`: the block acting on e_ij, n x n.
- `layers.*.message_out.weight`: second message layer, n x n; `layers.*.message_out.bias`: n.
- `layers.*.update.0.weight`: first update layer, n x 2n; `layers.*.update.0.bias`: n.
- `layers.*.update.2.weight`: second update layer (writes into the residual stream), n x n; `layers.*.update.2.bias`:
  n.
- `norm.weight`, `norm.bias`: final LayerNorm gain and bias, n each.
- `readout.0.weight`: readout hidden layer, n x n; `readout.0.bias`: n.
- `readout.2.weight`: readout output layer, 1 x n; `readout.2.bias`: 1.
