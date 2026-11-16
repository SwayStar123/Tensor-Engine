P89 / P90 referee checks (sign-descent first-step atoms: limit-only ties; finite-width rates of the readout correction).
numpy (+ torch for the brute-force autograd check in `p89/attention_mc.py`). Each script exits 1 on a failed check.

- `python referee/p89/attention_mc.py [--quick]`: the answer's causal-attention example (§7-8). Autograd on the m x m
  model vs the exact reduction (pathwise, 1e-16), then an exact low-dimensional sampler at m = 64..16384, 200k trials:
  (7.23), (8.3)-(8.4), (8.13)-(8.15), (8.19), (7.24), pathwise W (7.17), Prop 8 on a gamma = 1 held row; Gaussian
  embeddings against the referee's replacement E b -> eta^2 lam^2 v / (pi^2 (v + q)).
- `python referee/p89/example14_mc.py [--quick]`: Example 14 (mean gain moves), direct finite-width simulation.
- `python referee/p90/rates_mc.py [--quick] [--only=known|k4|partial|sec7|sbfail]`: the prompt's table extended to
  m = 16384, the §6 K = 4 counterexample, an engine-shaped partial tie (one token, K = 4, labels (1,1,2,3)), the §7
  boundary term at finite width and its oscillation, and a law violating (SB) (rate m^-1/4).

The report is the referee's final message (the session), not a file here. P80's `referee/p80/atoms_mc.py` is on this
branch's base.
