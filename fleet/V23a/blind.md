# F200-V23a blind derivation (committed before looking at engine output)

Mamba block: x -> in_proj (d -> 2·di: x, z) -> depthwise conv1d (K) -> silu -> x_proj (di -> R + 2N: dt_low, B, C)
-> dt = softplus(dt_proj(dt_low) + b) -> selective scan (A = -exp(A_log), per channel c, state s)
-> y = C·h + D·x -> y·silu(z) -> out_proj (di -> d), residual. Width n: d, di = E·d, R = d/16 all ∝ n; N, K = O(1).

Conventions: hidden activations Θ(1) per coordinate, their raw gradients Θ(1/n) (μP head). Exponents are powers of n,
in the gauge multiplier = n^0 for every tensor (compare across gauges by abc-invariants: Adam/sign/Muon (a+b, a+c),
SGD (a+b, 2a+c) for output n^-a·W, init std n^-b, lr n^-c).

Roles (from fan-in / fan-out):
- hidden (n -> n): in_proj, x_proj dt rows, dt_proj.weight, out_proj.
- vector-like (fan-in O(1), one coordinate per channel): conv1d weight/bias, dt_proj.bias, A_log (di x N), D.
- output-like (n -> O(1)): x_proj B and C rows. B, C enter y only through an O(1) sum over N states, so the
  readout argument applies: with init 1/√n, the upstream gradient W_B^T g_B is Θ(1/√n) per coordinate (≫ 1/n), and
  an update of u aligned with W_B moves B by √n (Adam) / upstream SGD updates blow up. So init ≤ 1/n.

| tensor | init std | mult | SGD lr | AdamW lr | sign lr | Muon lr |
|---|---|---|---|---|---|---|
| in_proj.weight | -1/2 | 0 | 0 | -1 | -1 | 0 |
| conv1d.weight, .bias | 0 | 0 | +1 | 0 | 0 | +1/2 (as di x K / di x 1 matrix) |
| x_proj.weight (one tensor) | -1 | 0 | -1 (dt rows then sub-maximal) | -1 | -1 | -1/2 (U of the stacked grad is dominated by the B/C rows) |
| ... if split: dt rows | -1/2 | 0 | 0 | -1 | -1 | 0 |
| ... if split: B, C rows | -1 | 0 | -1 | -1 | -1 | -1/2 |
| dt_proj.weight | -1/2 | 0 | 0 | -1 | -1 | 0 |
| dt_proj.bias | 0 | 0 | +1 | 0 | 0 | +1/2 |
| A_log | 0 | 0 | +1 | 0 | 0 | +1/2 |
| D | 0 | 0 | +1 | 0 | 0 | +1/2 |
| out_proj.weight | -1/2 | 0 | 0 | -1 | -1 | 0 |

Muon lr follows the RMS->RMS spectral rule √(fan_out/fan_in) (A_log: √(di/N) = n^{1/2}). Muon on 1-D tensors is
off-label; the entry assumes the n x 1 orthogonalisation g/|g|.

Theory notes (not cells):
- x_proj mixes roles in one tensor: one init/lr cannot be maximal for both; stability forces the B/C exponents.
  For Adam/sign only the init differs (lr 1/fan_in for both roles).
- With B, C init 1/n the SSM path starts at the bilinear saddle B = C = 0 (g_B ∝ C, g_C ∝ B). Adam/sign/Muon escape
  in one step (scale-invariant); SGD stays there in the limit, so the scan is dead at infinite width under SGD-μP.
- Alignment: correlated sums (g_B, hidden updates) assumed LLN (Θ(n)), as in the engine's default.
