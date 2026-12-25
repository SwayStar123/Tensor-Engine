# F200-V23d blind hand derivation (written before running the engine)

Models. GCN: `h1 = act(Â X W_in)`, `h2 = act(Â h1 W_hid)`, `y = Â h2 W_out` with `Â = D^-1/2 (A+I) D^-1/2`
(index_add / scatter over edges). GAT: `z = h W`, `e_ij = leaky(a_src·z_i + a_dst·z_j)`, `α = softmax_j∈N(i) e_ij`,
`h'_i = Σ_j α_ij z_j`. Fixed d_in, classes; width n = hidden dim (single head, head dim = n); node count N.
Loss = mean over nodes. Gauge: multiplier 1 everywhere (abc-symmetry: any other gauge is equivalent).

Width (exponents of n): init std / multiplier / lr.

| tensor | init | mult | SGD | AdamW | sign | Muon |
|---|---|---|---|---|---|---|
| W_in (d_in→n) | 0 | 0 | +1 | 0 | 0 | +1/2 |
| W_hid (n→n) | -1/2 | 0 | 0 | -1 | -1 | 0 |
| W_out (n→c) | -1 | 0 | -1 | -1 | -1 | -1/2 |
| GAT a_src, a_dst (n→1 readout to a logit) | -1 | 0 | -1 | -1 | -1 | -1/2 |
| GAT W (as W_in / W_hid by position) | as row | 0 | as row | as row | as row | as row |

Reasoning. Aggregation (degree-normalised sum, attention softmax) mixes over nodes, never contracts width: it
carries no width exponent, so the width rules are the MLP μP rules. The attention vector is a width-n readout to a
scalar logit with an aligned input (z built from the same features its gradient carries) -> readout rules (logits
Θ(n^-1/2) at init, Θ(1) after updates). Muon: spectral normalisation, RMS->RMS operator norm √(fan_out/fan_in)
(vector updates normalised as 1×n matrices).

Node axis N: all exponents 0 (init, mult, lr, all optimizers): normalised aggregation is a weighted mean (Θ(1) when
neighbour features share a mean component, which post-activation features do); mean loss makes each weight
gradient an LLN average over nodes (Θ(1)), so even SGD's lr is N-independent. Sum loss would give SGD N^-1.
