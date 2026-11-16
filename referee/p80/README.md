P80 referee checks (sign-descent r0 atoms). `python referee/p80/atoms_mc.py [--quick] [--only=<case>]`; numpy only.

Cases (exact finite-width simulation at m = 64..4096, 40k trials, vs limit predictions from the declared law):
`known` (K=2, B=2: 0.369 vs 0.637), `control` (K=2, B=3, no atoms), `k3b3` (K=3, B=3, two tokens), `rank2`
(K=2, B=4, rank-2 atom environment), `relu` (K=2, B=3, per-column atoms with no balanced batch), `hidden` (hidden
matrix group, K=3, B=3), `gate` (answer Prop 8.1), `adam` (eps fixed, Thm 10.1/10.4), `partial` (eps = 0.1/sqrt(m),
Thm 11.1). The report is the referee's final message (the session), not a file here.
