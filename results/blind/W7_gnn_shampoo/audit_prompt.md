# Task: try to falsify a claimed set of hyperparameter-scaling exponents by measurement

A derivation claims the scaling exponents listed at the end for the model below (the question it answered, the
model source, the optimizer and the axes are given). Nobody has measured them. Your job is adversarial: find cells
where the claim is WRONG under the stated target regime. You have no repository and no reference table; do not
search the web for one. Judge on evidence only; a claim surviving your tests is a fine outcome, and so is a
falsified one.

1. Read the claims and pick the cells most likely to be wrong (at least ten, covering every parameter class and
   every axis; include every exponent that looks unusual or that your own derivation disputes, and at least one init, lr, eps and wd cell where they exist).
   Derive each picked exponent yourself first.
2. MEASURE each picked cell with small PyTorch experiments on the given source (CPU;
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`), with the claimed scalings applied to the
   whole model: at least three sizes along the axis, several seeds, fitted log-log slope with its standard error.
   Typical measurements: coordinate scales of activations / logits at init; the change of a layer's output and of
   the logits caused by one optimizer step on one parameter alone (it should be size-independent under a correct
   lr; Theta(1/L) per block along depth); the ratio of eps to the quantity it is added to at init AND after a few
   training steps; the decay's effect against the update's effect; training a few steps and checking nothing blows
   up or freezes as size grows. State before each run what slope the claim predicts and what slope the nearest
   plausible alternatives predict. Keep sizes small enough to finish (a few minutes of CPU per cell at most);
   report every slope honestly, including pre-asymptotic or inconclusive ones. Inconclusive is never support.
3. Verdict per picked cell: `HOLDS` (measurement separates the claim from the alternatives and agrees),
   `FALSIFIED` (give the exponent the evidence supports), `INCONCLUSIVE`, or `CONVENTION` (the claim is one
   defensible reading of the regime and another reading gives a different exponent: name both).

## Answer format

Per-cell reasoning with the measurement table, then one fenced JSON block:

```json
{"cells": [{"id": "<cell id>", "claimed": "<exponent>", "verdict": "HOLDS|FALSIFIED|INCONCLUSIVE|CONVENTION",
            "supported": "<exponent the evidence supports>", "measured": "<slope +- se>", "confidence":
            "high|medium|low", "why": "<two sentences>"}]}
```


## The question

A user tunes O(1) *base constants* on a small model (base init std, base lr, base eps, base weight decay per
parameter) and wants to reuse them at a larger size. For every trainable parameter tensor P and every axis a, give
the exponent of each coefficient, so that

    coefficient(P, at sizes) = base(P) * prod_a (size_a / base_size_a) ^ exponent_a

for these coefficients:

- `init_std`: std of P's entries at initialisation (for a zero- or constant-initialised parameter say `"zero"` or
  `"const"`; it keeps that init);
- `lr`: P's learning rate (per-parameter-group lr of the optimizer described below);
- `eps_init` and `eps_trained`: the optimizer's epsilon for P, if the optimizer has one, under two readings of
  criterion 4 below (give both, even when equal): `eps_init` keeps eps a fixed ratio to the quantity it is added to
  as that quantity stands over the first optimizer steps from initialisation; `eps_trained` keeps it a fixed ratio
  to that quantity once training has aligned things (the regime of criterion 2);
- `wd`: P's decoupled weight-decay coefficient, in the convention `P <- P * (1 - lr * wd)` each step
  (`torch.optim.AdamW`'s); answer it for every parameter, including ones the user may choose not to decay;
- each *knob*: the case lists the scalar constants of the source that you may rescale. Give each knob's exponents.

Nothing else may change: the forward pass is exactly the source, no extra multipliers, no other init or optimizer
changes. Momentum/beta coefficients stay fixed, except where the case lists them as coefficients (then give their
exponents like any other coefficient, as exponents of `1 - beta`). Batch size, sequence length, vocabulary / class count, input
dimension and number of training steps stay fixed unless the case lists them as an axis.

## The target regime (what "correct" means)

As every listed axis grows (jointly, in any order), at initialisation and after any fixed number of steps:

1. **Stability.** Every pre-activation / residual-stream coordinate, every attention logit and every output logit
   stays O(1) (no blow-up), and hidden coordinates stay Theta(1) (no collapse to zero) at init.
2. **Maximal update.** Every trainable tensor learns as fast as stability allows: one optimizer step on P alone
   changes the output of the layer P feeds by as much as it can without violating 1 after training correlates
   things (the feature-learning / mu-P limit, not the kernel / lazy limit). Use the standard worst-case alignment
   assumptions (updates are correlated with the inputs they act on; after training, queries align with keys, etc.).
3. **Depth.** Each of the L residual blocks changes the stream by Theta(1/L) both at init-plus-training and through
   its own parameter updates, with every block's parameters still learning features inside the block as L grows
   (no block becomes linearised / lazy): the total function change per step stays Theta(1).
4. **Epsilon.** eps keeps a fixed ratio to the quantity it is added to (so the optimizer's behaviour is
   size-independent). If that quantity's scale differs between parameters, eps differs. The quantity's scale can
   differ between the first steps and the trained regime: hence the two cells `eps_init` and `eps_trained`.
5. **Weight decay.** Decay stays the size of the update, measured where it matters: one step's decay of P
   (`lr * wd * P`) changes the output of the layer P feeds by the same order as one step's gradient-driven update
   of P does in the trained (aligned) regime, so the balance between decay and learning does not move with size.
   If this criterion is ambiguous or inapplicable for some tensor, say so and state the reading you used.

6. **Batch size / training length** (only where the case lists them as axes). The case's "Training regime" section
   states what is held fixed and which regime the run is in (it is a given of the task, not something to derive).
   The coefficients must keep the training trajectory, as a function of the fraction of the run completed, the same
   in distribution to leading order as these axes move (same drift and same noise per unit of that time), with
   criteria 1-5 still holding per step.

Where the theory genuinely leaves an exponent open (a degenerate direction, a parameter with exactly zero
gradient, a symmetry that lets two exponents trade off), say so and give the family, with the member you would pick
under "no extra multipliers".



# The case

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

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NODES = 6          # nodes per graph (fixed)
NODE_FEATURES = 4  # input features per node
EDGE_FEATURES = 3  # input features per (directed) edge
TARGETS = 1        # regression targets per graph
LN_EPS = 1e-5


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


def mlp(fan_in, width, out):
    return nn.Sequential(nn.Linear(fan_in, width), nn.ReLU(), nn.Linear(width, out))


class PairLinear(nn.Module):
    """The first message layer: a linear map of the concatenation [x_i, x_j, e_ij] (fan-in 3 * width), stored as its
    three blocks: W [x_i, x_j, e_ij] + b = W_r x_i + W_s x_j + W_e e_ij + b."""

    def __init__(self, width):
        super().__init__()
        self.receiver = nn.Linear(width, width)
        self.sender = nn.Linear(width, width, bias=False)
        self.edge = nn.Linear(width, width, bias=False)

    def forward(self, x, e):
        return self.receiver(x).unsqueeze(2) + self.sender(x).unsqueeze(1) + self.edge(e)   # [b, i, j]


class MessagePassing(nn.Module):
    """One residual message-passing layer on a batch of dense graphs (pre-LayerNorm), with x = norm(h):
    m_ij = message_out(relu(message_in([x_i, x_j, e_ij]))); a_i = sum_j adj_ij m_ij; h_i <- h_i + update([x_i, a_i])."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.message_in = PairLinear(width)
        self.message_out = nn.Linear(width, width)
        self.update = mlp(2 * width, width, width)

    def forward(self, h, e, adj):
        x = self.norm(h)                                                   # (batch, nodes, width)
        messages = self.message_out(F.relu(self.message_in(x, e)))        # (batch, nodes, nodes, width)
        aggregated = (messages * adj.unsqueeze(-1)).sum(dim=2)             # sum over neighbours j of i
        return h + self.update(torch.cat([x, aggregated], dim=-1))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.node_encoder = nn.Linear(NODE_FEATURES, width)
        self.edge_encoder = nn.Linear(EDGE_FEATURES, width)
        self.layers = nn.ModuleList(MessagePassing(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.readout = mlp(width, width, TARGETS)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):                              # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.in_features))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for layer in self.layers:                                          # fan-in of [x_i, x_j, e_ij] is 3 width
            for block in (layer.message_in.receiver, layer.message_in.sender, layer.message_in.edge):
                _normal(block.weight, 1.0 / math.sqrt(3 * block.in_features))

    def forward(self, nodes, edges, adj):
        """nodes: (batch, NODES, NODE_FEATURES); edges: (batch, NODES, NODES, EDGE_FEATURES), edges[b, i, j] the
        features of the edge j -> i; adj: (batch, NODES, NODES) 0/1, adj[b, i, j] = 1 when j sends to i."""
        h = self.node_encoder(nodes)
        e = self.edge_encoder(edges)
        for layer in self.layers:
            h = layer(h, e, adj)
        return self.readout(self.norm(h).mean(dim=1))                      # mean pool over nodes -> (batch, TARGETS)


def example(batch=4):
    nodes = torch.randn(batch, NODES, NODE_FEATURES)
    edges = torch.randn(batch, NODES, NODES, EDGE_FEATURES)
    adj = (torch.rand(batch, NODES, NODES) < 0.5).float() * (1 - torch.eye(NODES))
    return nodes, edges, adj


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    inputs = example()
    out = model(*inputs)
    assert out.shape == (4, TARGETS)
    F.mse_loss(out, torch.randn(4, TARGETS)).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
```

# Claimed exponents

Exponents are per axis (width n, base 32; depth L, base 1): coefficient = base * (n/32)^w * (L/1)^d. "zero" / "const": the parameter is zero- / constant-initialised and keeps that init. eps_init / eps_trained: the optimizer epsilon for the parameter under the two readings of criterion 4 (first steps from initialisation / trained, aligned regime).

| id | parameter | coefficient | axis | exponent |
|---|---|---|---|---|
| node_encoder.weight:init_std:width | node_encoder.weight | init_std | width | 0 |
| node_encoder.weight:init_std:depth | node_encoder.weight | init_std | depth | 0 |
| node_encoder.weight:lr:width | node_encoder.weight | lr | width | 1/2 |
| node_encoder.weight:lr:depth | node_encoder.weight | lr | depth | 0 |
| node_encoder.weight:eps_init:width | node_encoder.weight | eps_init | width | -1 |
| node_encoder.weight:eps_init:depth | node_encoder.weight | eps_init | depth | 0 |
| node_encoder.weight:eps_trained:width | node_encoder.weight | eps_trained | width | -1 |
| node_encoder.weight:eps_trained:depth | node_encoder.weight | eps_trained | depth | 0 |
| node_encoder.weight:wd:width | node_encoder.weight | wd | width | -1/2 |
| node_encoder.weight:wd:depth | node_encoder.weight | wd | depth | 0 |
| node_encoder.bias:init_std:width | node_encoder.bias | init_std | width | zero |
| node_encoder.bias:init_std:depth | node_encoder.bias | init_std | depth | zero |
| node_encoder.bias:lr:width | node_encoder.bias | lr | width | 0 |
| node_encoder.bias:lr:depth | node_encoder.bias | lr | depth | 0 |
| node_encoder.bias:eps_init:width | node_encoder.bias | eps_init | width | -1 |
| node_encoder.bias:eps_init:depth | node_encoder.bias | eps_init | depth | 0 |
| node_encoder.bias:eps_trained:width | node_encoder.bias | eps_trained | width | -1 |
| node_encoder.bias:eps_trained:depth | node_encoder.bias | eps_trained | depth | 0 |
| node_encoder.bias:wd:width | node_encoder.bias | wd | width | 0 |
| node_encoder.bias:wd:depth | node_encoder.bias | wd | depth | 0 |
| edge_encoder.weight:init_std:width | edge_encoder.weight | init_std | width | 0 |
| edge_encoder.weight:init_std:depth | edge_encoder.weight | init_std | depth | 1/2 |
| edge_encoder.weight:lr:width | edge_encoder.weight | lr | width | 1/2 |
| edge_encoder.weight:lr:depth | edge_encoder.weight | lr | depth | 0 |
| edge_encoder.weight:eps_init:width | edge_encoder.weight | eps_init | width | -1 |
| edge_encoder.weight:eps_init:depth | edge_encoder.weight | eps_init | depth | -1 |
| edge_encoder.weight:eps_trained:width | edge_encoder.weight | eps_trained | width | -1 |
| edge_encoder.weight:wd:width | edge_encoder.weight | wd | width | -1/2 |
| edge_encoder.weight:wd:depth | edge_encoder.weight | wd | depth | 0 |
| edge_encoder.bias:init_std:width | edge_encoder.bias | init_std | width | zero |
| edge_encoder.bias:init_std:depth | edge_encoder.bias | init_std | depth | zero |
| edge_encoder.bias:lr:width | edge_encoder.bias | lr | width | 0 |
| edge_encoder.bias:lr:depth | edge_encoder.bias | lr | depth | 0 |
| edge_encoder.bias:eps_init:width | edge_encoder.bias | eps_init | width | -1 |
| edge_encoder.bias:eps_init:depth | edge_encoder.bias | eps_init | depth | -1/2 |
| edge_encoder.bias:eps_trained:width | edge_encoder.bias | eps_trained | width | -1 |
| edge_encoder.bias:wd:width | edge_encoder.bias | wd | width | 0 |
| edge_encoder.bias:wd:depth | edge_encoder.bias | wd | depth | 0 |
| layers.*.norm.weight:init_std:width | layers.*.norm.weight | init_std | width | const |
| layers.*.norm.weight:init_std:depth | layers.*.norm.weight | init_std | depth | const |
| layers.*.norm.weight:lr:width | layers.*.norm.weight | lr | width | 0 |
| layers.*.norm.weight:lr:depth | layers.*.norm.weight | lr | depth | 0 |
| layers.*.norm.weight:eps_init:width | layers.*.norm.weight | eps_init | width | -1 |
| layers.*.norm.weight:eps_init:depth | layers.*.norm.weight | eps_init | depth | -1 |
| layers.*.norm.weight:eps_trained:width | layers.*.norm.weight | eps_trained | width | -1 |
| layers.*.norm.weight:eps_trained:depth | layers.*.norm.weight | eps_trained | depth | -1 |
| layers.*.norm.weight:wd:width | layers.*.norm.weight | wd | width | 0 |
| layers.*.norm.weight:wd:depth | layers.*.norm.weight | wd | depth | 0 |
| layers.*.norm.bias:init_std:width | layers.*.norm.bias | init_std | width | zero |
| layers.*.norm.bias:init_std:depth | layers.*.norm.bias | init_std | depth | zero |
| layers.*.norm.bias:lr:width | layers.*.norm.bias | lr | width | 0 |
| layers.*.norm.bias:lr:depth | layers.*.norm.bias | lr | depth | 0 |
| layers.*.norm.bias:eps_init:width | layers.*.norm.bias | eps_init | width | -1 |
| layers.*.norm.bias:eps_init:depth | layers.*.norm.bias | eps_init | depth | -1 |
| layers.*.norm.bias:eps_trained:width | layers.*.norm.bias | eps_trained | width | -1 |
| layers.*.norm.bias:eps_trained:depth | layers.*.norm.bias | eps_trained | depth | -1 |
| layers.*.norm.bias:wd:width | layers.*.norm.bias | wd | width | 0 |
| layers.*.norm.bias:wd:depth | layers.*.norm.bias | wd | depth | 0 |
| layers.*.message_in.receiver.weight:init_std:width | layers.*.message_in.receiver.weight | init_std | width | -1/2 |
| layers.*.message_in.receiver.weight:init_std:depth | layers.*.message_in.receiver.weight | init_std | depth | 0 |
| layers.*.message_in.receiver.weight:lr:width | layers.*.message_in.receiver.weight | lr | width | -1/2 |
| layers.*.message_in.receiver.weight:lr:depth | layers.*.message_in.receiver.weight | lr | depth | 0 |
| layers.*.message_in.receiver.weight:eps_init:width | layers.*.message_in.receiver.weight | eps_init | width | 0 |
| layers.*.message_in.receiver.weight:eps_init:depth | layers.*.message_in.receiver.weight | eps_init | depth | -2 |
| layers.*.message_in.receiver.weight:eps_trained:width | layers.*.message_in.receiver.weight | eps_trained | width | 0 |
| layers.*.message_in.receiver.weight:eps_trained:depth | layers.*.message_in.receiver.weight | eps_trained | depth | -2 |
| layers.*.message_in.receiver.weight:wd:width | layers.*.message_in.receiver.weight | wd | width | 0 |
| layers.*.message_in.receiver.weight:wd:depth | layers.*.message_in.receiver.weight | wd | depth | 0 |
| layers.*.message_in.receiver.bias:init_std:width | layers.*.message_in.receiver.bias | init_std | width | zero |
| layers.*.message_in.receiver.bias:init_std:depth | layers.*.message_in.receiver.bias | init_std | depth | zero |
| layers.*.message_in.receiver.bias:lr:width | layers.*.message_in.receiver.bias | lr | width | 0 |
| layers.*.message_in.receiver.bias:lr:depth | layers.*.message_in.receiver.bias | lr | depth | 0 |
| layers.*.message_in.receiver.bias:eps_init:width | layers.*.message_in.receiver.bias | eps_init | width | -1 |
| layers.*.message_in.receiver.bias:eps_init:depth | layers.*.message_in.receiver.bias | eps_init | depth | -1 |
| layers.*.message_in.receiver.bias:eps_trained:width | layers.*.message_in.receiver.bias | eps_trained | width | -1 |
| layers.*.message_in.receiver.bias:eps_trained:depth | layers.*.message_in.receiver.bias | eps_trained | depth | -1 |
| layers.*.message_in.receiver.bias:wd:width | layers.*.message_in.receiver.bias | wd | width | 0 |
| layers.*.message_in.receiver.bias:wd:depth | layers.*.message_in.receiver.bias | wd | depth | 0 |
| layers.*.message_in.sender.weight:init_std:width | layers.*.message_in.sender.weight | init_std | width | -1/2 |
| layers.*.message_in.sender.weight:init_std:depth | layers.*.message_in.sender.weight | init_std | depth | 0 |
| layers.*.message_in.sender.weight:lr:width | layers.*.message_in.sender.weight | lr | width | 0 |
| layers.*.message_in.sender.weight:lr:depth | layers.*.message_in.sender.weight | lr | depth | 0 |
| layers.*.message_in.sender.weight:eps_init:width | layers.*.message_in.sender.weight | eps_init | width | 0 |
| layers.*.message_in.sender.weight:eps_init:depth | layers.*.message_in.sender.weight | eps_init | depth | -2 |
| layers.*.message_in.sender.weight:eps_trained:width | layers.*.message_in.sender.weight | eps_trained | width | 0 |
| layers.*.message_in.sender.weight:eps_trained:depth | layers.*.message_in.sender.weight | eps_trained | depth | -5/2 |
| layers.*.message_in.sender.weight:wd:width | layers.*.message_in.sender.weight | wd | width | 0 |
| layers.*.message_in.sender.weight:wd:depth | layers.*.message_in.sender.weight | wd | depth | 0 |
| layers.*.message_in.edge.weight:init_std:width | layers.*.message_in.edge.weight | init_std | width | -1/2 |
| layers.*.message_in.edge.weight:init_std:depth | layers.*.message_in.edge.weight | init_std | depth | 0 |
| layers.*.message_in.edge.weight:lr:width | layers.*.message_in.edge.weight | lr | width | 0 |
| layers.*.message_in.edge.weight:lr:depth | layers.*.message_in.edge.weight | lr | depth | 0 |
| layers.*.message_in.edge.weight:eps_init:width | layers.*.message_in.edge.weight | eps_init | width | 0 |
| layers.*.message_in.edge.weight:eps_init:depth | layers.*.message_in.edge.weight | eps_init | depth | -2 |
| layers.*.message_in.edge.weight:eps_trained:width | layers.*.message_in.edge.weight | eps_trained | width | 0 |
| layers.*.message_in.edge.weight:eps_trained:depth | layers.*.message_in.edge.weight | eps_trained | depth | -2 |
| layers.*.message_in.edge.weight:wd:width | layers.*.message_in.edge.weight | wd | width | 0 |
| layers.*.message_in.edge.weight:wd:depth | layers.*.message_in.edge.weight | wd | depth | 0 |
| layers.*.message_out.weight:init_std:width | layers.*.message_out.weight | init_std | width | -1/2 |
| layers.*.message_out.weight:init_std:depth | layers.*.message_out.weight | init_std | depth | 0 |
| layers.*.message_out.weight:lr:width | layers.*.message_out.weight | lr | width | 0 |
| layers.*.message_out.weight:lr:depth | layers.*.message_out.weight | lr | depth | 0 |
| layers.*.message_out.weight:eps_init:width | layers.*.message_out.weight | eps_init | width | 0 |
| layers.*.message_out.weight:eps_init:depth | layers.*.message_out.weight | eps_init | depth | -2 |
| layers.*.message_out.weight:eps_trained:width | layers.*.message_out.weight | eps_trained | width | 0 |
| layers.*.message_out.weight:eps_trained:depth | layers.*.message_out.weight | eps_trained | depth | -2 |
| layers.*.message_out.weight:wd:width | layers.*.message_out.weight | wd | width | 0 |
| layers.*.message_out.weight:wd:depth | layers.*.message_out.weight | wd | depth | 0 |
| layers.*.message_out.bias:init_std:width | layers.*.message_out.bias | init_std | width | zero |
| layers.*.message_out.bias:init_std:depth | layers.*.message_out.bias | init_std | depth | zero |
| layers.*.message_out.bias:lr:width | layers.*.message_out.bias | lr | width | 0 |
| layers.*.message_out.bias:lr:depth | layers.*.message_out.bias | lr | depth | 0 |
| layers.*.message_out.bias:eps_init:width | layers.*.message_out.bias | eps_init | width | -1 |
| layers.*.message_out.bias:eps_init:depth | layers.*.message_out.bias | eps_init | depth | -1 |
| layers.*.message_out.bias:eps_trained:width | layers.*.message_out.bias | eps_trained | width | -1 |
| layers.*.message_out.bias:eps_trained:depth | layers.*.message_out.bias | eps_trained | depth | -1 |
| layers.*.message_out.bias:wd:width | layers.*.message_out.bias | wd | width | 0 |
| layers.*.message_out.bias:wd:depth | layers.*.message_out.bias | wd | depth | 0 |
| layers.*.update.0.weight:init_std:width | layers.*.update.0.weight | init_std | width | -1/2 |
| layers.*.update.0.weight:init_std:depth | layers.*.update.0.weight | init_std | depth | 0 |
| layers.*.update.0.weight:lr:width | layers.*.update.0.weight | lr | width | 0 |
| layers.*.update.0.weight:lr:depth | layers.*.update.0.weight | lr | depth | 0 |
| layers.*.update.0.weight:eps_init:width | layers.*.update.0.weight | eps_init | width | 0 |
| layers.*.update.0.weight:eps_init:depth | layers.*.update.0.weight | eps_init | depth | -2 |
| layers.*.update.0.weight:eps_trained:width | layers.*.update.0.weight | eps_trained | width | 0 |
| layers.*.update.0.weight:eps_trained:depth | layers.*.update.0.weight | eps_trained | depth | -2 |
| layers.*.update.0.weight:wd:width | layers.*.update.0.weight | wd | width | 0 |
| layers.*.update.0.weight:wd:depth | layers.*.update.0.weight | wd | depth | 0 |
| layers.*.update.0.bias:init_std:width | layers.*.update.0.bias | init_std | width | zero |
| layers.*.update.0.bias:init_std:depth | layers.*.update.0.bias | init_std | depth | zero |
| layers.*.update.0.bias:lr:width | layers.*.update.0.bias | lr | width | 0 |
| layers.*.update.0.bias:lr:depth | layers.*.update.0.bias | lr | depth | 0 |
| layers.*.update.0.bias:eps_init:width | layers.*.update.0.bias | eps_init | width | -1 |
| layers.*.update.0.bias:eps_init:depth | layers.*.update.0.bias | eps_init | depth | -1 |
| layers.*.update.0.bias:eps_trained:width | layers.*.update.0.bias | eps_trained | width | -1 |
| layers.*.update.0.bias:eps_trained:depth | layers.*.update.0.bias | eps_trained | depth | -1 |
| layers.*.update.0.bias:wd:width | layers.*.update.0.bias | wd | width | 0 |
| layers.*.update.0.bias:wd:depth | layers.*.update.0.bias | wd | depth | 0 |
| layers.*.update.2.weight:init_std:width | layers.*.update.2.weight | init_std | width | -1/2 |
| layers.*.update.2.weight:init_std:depth | layers.*.update.2.weight | init_std | depth | -1 |
| layers.*.update.2.weight:lr:width | layers.*.update.2.weight | lr | width | 0 |
| layers.*.update.2.weight:lr:depth | layers.*.update.2.weight | lr | depth | -1 |
| layers.*.update.2.weight:eps_init:width | layers.*.update.2.weight | eps_init | width | 0 |
| layers.*.update.2.weight:eps_init:depth | layers.*.update.2.weight | eps_init | depth | 0 |
| layers.*.update.2.weight:eps_trained:width | layers.*.update.2.weight | eps_trained | width | 0 |
| layers.*.update.2.weight:eps_trained:depth | layers.*.update.2.weight | eps_trained | depth | 0 |
| layers.*.update.2.weight:wd:width | layers.*.update.2.weight | wd | width | 0 |
| layers.*.update.2.weight:wd:depth | layers.*.update.2.weight | wd | depth | 1 |
| layers.*.update.2.bias:init_std:width | layers.*.update.2.bias | init_std | width | zero |
| layers.*.update.2.bias:init_std:depth | layers.*.update.2.bias | init_std | depth | zero |
| layers.*.update.2.bias:lr:width | layers.*.update.2.bias | lr | width | 0 |
| layers.*.update.2.bias:lr:depth | layers.*.update.2.bias | lr | depth | -1 |
| layers.*.update.2.bias:eps_init:width | layers.*.update.2.bias | eps_init | width | -1 |
| layers.*.update.2.bias:eps_init:depth | layers.*.update.2.bias | eps_init | depth | 0 |
| layers.*.update.2.bias:eps_trained:width | layers.*.update.2.bias | eps_trained | width | -1 |
| layers.*.update.2.bias:eps_trained:depth | layers.*.update.2.bias | eps_trained | depth | 0 |
| layers.*.update.2.bias:wd:width | layers.*.update.2.bias | wd | width | 0 |
| layers.*.update.2.bias:wd:depth | layers.*.update.2.bias | wd | depth | 1 |
| norm.weight:init_std:width | norm.weight | init_std | width | const |
| norm.weight:init_std:depth | norm.weight | init_std | depth | const |
| norm.weight:lr:width | norm.weight | lr | width | 0 |
| norm.weight:lr:depth | norm.weight | lr | depth | 0 |
| norm.weight:eps_init:width | norm.weight | eps_init | width | -1 |
| norm.weight:eps_init:depth | norm.weight | eps_init | depth | 0 |
| norm.weight:eps_trained:width | norm.weight | eps_trained | width | -1 |
| norm.weight:eps_trained:depth | norm.weight | eps_trained | depth | 0 |
| norm.weight:wd:width | norm.weight | wd | width | 0 |
| norm.weight:wd:depth | norm.weight | wd | depth | 0 |
| norm.bias:init_std:width | norm.bias | init_std | width | zero |
| norm.bias:init_std:depth | norm.bias | init_std | depth | zero |
| norm.bias:lr:width | norm.bias | lr | width | 0 |
| norm.bias:lr:depth | norm.bias | lr | depth | 0 |
| norm.bias:eps_init:width | norm.bias | eps_init | width | -1 |
| norm.bias:eps_init:depth | norm.bias | eps_init | depth | 0 |
| norm.bias:eps_trained:width | norm.bias | eps_trained | width | -1 |
| norm.bias:eps_trained:depth | norm.bias | eps_trained | depth | 0 |
| norm.bias:wd:width | norm.bias | wd | width | 0 |
| norm.bias:wd:depth | norm.bias | wd | depth | 0 |
| readout.0.weight:init_std:width | readout.0.weight | init_std | width | -1/2 |
| readout.0.weight:init_std:depth | readout.0.weight | init_std | depth | 0 |
| readout.0.weight:lr:width | readout.0.weight | lr | width | 0 |
| readout.0.weight:lr:depth | readout.0.weight | lr | depth | 0 |
| readout.0.weight:eps_init:width | readout.0.weight | eps_init | width | 0 |
| readout.0.weight:eps_init:depth | readout.0.weight | eps_init | depth | 0 |
| readout.0.weight:eps_trained:width | readout.0.weight | eps_trained | width | 0 |
| readout.0.weight:eps_trained:depth | readout.0.weight | eps_trained | depth | 0 |
| readout.0.weight:wd:width | readout.0.weight | wd | width | 0 |
| readout.0.weight:wd:depth | readout.0.weight | wd | depth | 0 |
| readout.0.bias:init_std:width | readout.0.bias | init_std | width | zero |
| readout.0.bias:init_std:depth | readout.0.bias | init_std | depth | zero |
| readout.0.bias:lr:width | readout.0.bias | lr | width | 0 |
| readout.0.bias:lr:depth | readout.0.bias | lr | depth | 0 |
| readout.0.bias:eps_init:width | readout.0.bias | eps_init | width | -1 |
| readout.0.bias:eps_init:depth | readout.0.bias | eps_init | depth | 0 |
| readout.0.bias:eps_trained:width | readout.0.bias | eps_trained | width | -1 |
| readout.0.bias:eps_trained:depth | readout.0.bias | eps_trained | depth | 0 |
| readout.0.bias:wd:width | readout.0.bias | wd | width | 0 |
| readout.0.bias:wd:depth | readout.0.bias | wd | depth | 0 |
| readout.2.weight:init_std:width | readout.2.weight | init_std | width | -1 |
| readout.2.weight:init_std:depth | readout.2.weight | init_std | depth | 0 |
| readout.2.weight:lr:width | readout.2.weight | lr | width | -1/2 |
| readout.2.weight:lr:depth | readout.2.weight | lr | depth | 0 |
| readout.2.weight:eps_init:width | readout.2.weight | eps_init | width | 1 |
| readout.2.weight:eps_init:depth | readout.2.weight | eps_init | depth | 0 |
| readout.2.weight:eps_trained:width | readout.2.weight | eps_trained | width | 1 |
| readout.2.weight:eps_trained:depth | readout.2.weight | eps_trained | depth | 0 |
| readout.2.weight:wd:width | readout.2.weight | wd | width | 1/2 |
| readout.2.weight:wd:depth | readout.2.weight | wd | depth | 0 |
| readout.2.bias:init_std:width | readout.2.bias | init_std | width | zero |
| readout.2.bias:init_std:depth | readout.2.bias | init_std | depth | zero |
| readout.2.bias:lr:width | readout.2.bias | lr | width | 0 |
| readout.2.bias:lr:depth | readout.2.bias | lr | depth | 0 |
| readout.2.bias:eps_init:width | readout.2.bias | eps_init | width | 0 |
| readout.2.bias:eps_init:depth | readout.2.bias | eps_init | depth | 0 |
| readout.2.bias:eps_trained:width | readout.2.bias | eps_trained | width | 0 |
| readout.2.bias:eps_trained:depth | readout.2.bias | eps_trained | depth | 0 |
| readout.2.bias:wd:width | readout.2.bias | wd | width | 0 |
| readout.2.bias:wd:depth | readout.2.bias | wd | depth | 0 |
