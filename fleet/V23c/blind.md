# F200-V23c blind hand derivation (written before running the engine)

Model: DiT block (adaLN-Zero). Width n = hidden size; fixed: patch dim p_in = C·P², output dim p_out, timestep
frequency dim (256), class count, head dim *or* head count (stated below). LayerNorms have no affine (DiT).
Gauge: all multipliers n^0 (TP5 "standard μP" form); init = exponent of init variance; lr exponent per optimizer.
Backward convention: μP, so dL/dh = Θ(1/n) per coordinate on width-n activations, Θ(1) on the output.
Equivalent tables under the abc symmetry (a,b,c) -> (a+θ, b-θ, c-θ) [Adam/sign/Muon] or (a+θ, b-θ, c-2θ) [SGD]
are the same answer.

| parameter (shape) | class | init var | mult | SGD | AdamW | sign | Muon |
|---|---|---|---|---|---|---|---|
| patch embed W (n × p_in) | input | n^0 | 1 | n^1 | n^0 | n^0 | n^½ |
| patch embed b, all hidden biases (n) | input | n^0 (zero) | 1 | n^1 | n^0 | n^0 | n^½ (column view) |
| t-MLP W1 (n × 256) | input | n^0 | 1 | n^1 | n^0 | n^0 | n^½ |
| t-MLP W2 (n × n) | hidden | n^-1 | 1 | n^0 | n^-1 | n^-1 | n^0 |
| class embedding (classes × n) | input | n^0 | 1 | n^1 | n^0 | n^0 | n^½ |
| adaLN mod W (6n × n), zero-init | hidden | zero | 1 | n^0 | n^-1 | n^-1 | n^0 |
| adaLN mod b (6n), zero-init | input | zero | 1 | n^1 | n^0 | n^0 | n^½ |
| qkv W (3n × n), proj W (n × n) | hidden | n^-1 | 1 | n^0 | n^-1 | n^-1 | n^0 |
| MLP fc1 (4n × n), fc2 (n × 4n) | hidden | n^-1 | 1 | n^0 | n^-1 | n^-1 | n^0 |
| final adaLN W (2n × n), zero | hidden | zero | 1 | n^0 | n^-1 | n^-1 | n^0 |
| final linear W (p_out × n), zero | output | zero (≤ n^-2) | 1 | n^-1 | n^-1 | n^-1 | n^-½ |
| final linear b (p_out) | output bias | zero | 1 | n^0 | n^0 | n^0 | n^0 |
| attention logit scale | — | — | n^-1 (μP, d_head ∝ n, fixed heads); n^-½ if heads ∝ n, fixed d_head | | | | |

Reasoning (one line each):
- Input-like (fixed fan_in): CLT needs var Θ(1); update ΔW x with |x| = Θ(1) must give Θ(1) coords.
  SGD: ΔW x = η g|x|², g = Θ(1/n) -> η ∝ n. Adam/sign: entries η, x fixed-dim -> η ∝ 1.
- Hidden: var 1/fan_in; ΔW h sums n aligned terms (LLN): SGD η·(1/n)·n -> η ∝ 1; Adam/sign η·n -> η ∝ 1/n.
- Output: g = Θ(1); SGD η·n -> 1/n; Adam η·n -> 1/n; zero init is allowed (μP output may start below n^-1 var).
- Muon: orthogonalised update has spectral norm η; Θ(1)-coordinate change needs ‖ΔW‖ ∝ √(fan_out/fan_in):
  hidden n^0, input n^½, output n^-½ (alignment assumed full, as in μP).
- adaLN-Zero: zero init changes no exponent. At step 0 gate = 0 so branch weights get zero gradient, but the gate's
  gradient <g, branch> ~ (1/n)·Θ(1) per coordinate is hidden-sized, so W_mod is hidden-class; at step ≥1 gates are Θ(1)
  and the branch weights train as hidden. shift/scale/gate enter elementwise (x̂(1+scale)+shift, x + gate·f), which is
  scale-neutral.
- Unpatchify and sin-cos position / frequency embeddings have no parameters.
- Biases: fan_in 1 => input-like except the network-output bias (grad Θ(1) -> SGD n^0).
