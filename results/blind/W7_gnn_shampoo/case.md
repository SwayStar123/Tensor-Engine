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

Shampoo with inverse fourth roots (no grafting) for every 2-d weight (every `.weight` of a linear layer, taken as
stored: rows = outputs, cols = inputs); Adam for every 1-d parameter (biases, LayerNorm gains and biases). Each
parameter tensor is its own parameter group with its own **lr**, **eps** and **wd** (decoupled decay); betas are fixed
at (beta1, beta2) = (0.9, 0.99), and the inverse roots are recomputed every 10 steps (fixed). Weight decay is
decoupled and applied first, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step
t = 1, 2, ...; all states start at zero.

For a 2-d weight with gradient G (rows x cols):

    L <- beta2 L + (1 - beta2) G G^T                  (rows x rows)
    R <- beta2 R + (1 - beta2) G^T G                  (cols x cols)
    m <- beta1 m + (1 - beta1) G
    if (t - 1) % 10 == 0:
        P_L <- (L / (1 - beta2^t) + eps I)^(-1/4)     (by eigendecomposition; eigenvalues clamped below at eps)
        P_R <- (R / (1 - beta2^t) + eps I)^(-1/4)
    U = P_L (m / (1 - beta1^t)) P_R

So a weight's eps is added to the eigenvalues of the two Gram statistics L and R (it is the same eps in both), and
the update's norm is whatever the two inverse roots leave: it is not rescaled to the norm of any other update.

For a 1-d parameter with gradient g: `m <- beta1 m + (1 - beta1) g`, `v <- beta2 v + (1 - beta2) g^2`,
`U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)`.

**Given premises on the gradient (facts of this task, not something to derive).** For every 2-d weight, with fans
f_in and f_out:

- Rank: each step's gradient is a sum of one outer-product term per distinct input vector the weight acts on in the
  step: 24 (4 graphs x 6 nodes) for `node_encoder.weight`, `message_in.receiver.weight`, `message_in.sender.weight`
  and both `update` weights; 144 (4 graphs x 36 ordered pairs) for `edge_encoder.weight`, `message_in.edge.weight`
  and `message_out.weight`; 4 (one per graph) for both `readout` weights. Its rank is r = min(that count, f_in,
  f_out), and its inputs and backward signals span those r directions. The scaling asked for is the one at widths
  above these counts, where r is the fixed count (or the fixed fan); note that at the base width 32 the 144-count
  weights are still limited by their fans. Past the first step the moments' history can add fresh directions, by at
  most a fixed factor that does not grow with width or depth, never above min(f_in, f_out).
- Flat spectrum: the gradient's r nonzero singular values are comparable (its Frobenius norm is spread evenly over
  them); eps is to be sized against such a typical singular value (in the units of the quantity it is added to).
- Diagonal in the eigenbases: within the statistics' memory (about 1 / (1 - beta2) steps) and the 10-step refresh
  window, the gradient stays diagonal in the eigenbases of L and R to within eps (signal-dominated: no fresh
  direction for a cached inverse root to amplify), so the update acts on the gradient's own singular directions.
- Attained step: the update is not shrunk by cancellation; on the directions carrying the input's energy the
  statistics' eigenvalues are not below eps.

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
