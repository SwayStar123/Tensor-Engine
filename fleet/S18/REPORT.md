# F200-S18: first-step constants, joins without an established joint law

Master bbf02df. Repros: `fleet/S18/formula_repro.py` (the engine's own functions against a torch Monte Carlo, 3 seeds,
2e6 samples; output `formula_repro.out`) and `fleet/S18/graph_repro.py` (`step_constants` against
`validate.measure_first_step`, 48 hashed seeds in 3 blocks; output `graph_repro.out`; needs the compiled core).
Ratios are engine / measured. Six findings; the known three (SGD cross term, Adam active columns, shortconv Adam) are
not repeated. B may be one mechanism behind the shortconv 7-13%: not checked on that model.

| # | Join | file:line | engine / MC | level |
|---|------|-----------|-------------|-------|
| A | E sqrt(Sum_u w_u) over K uses read as `effective_uses` i.i.d. energies; inputs correlated across uses | `step_constants.py:1213` | 1.03 (K 4, rho .5), 1.04 (K 16, rho .5), 1.18 (K 4, rho 1) | formula |
| B | Gamma-matched root of an energy with an atom at 0 (relu input), no error bound | `step_constants.py:886-891`, `:947`, `:1213` | 1.07 (K 2), 1.04 (K 3), 1.03 (K 4), 1.01 (K 8) | formula; graph W2 Adam 1.07 +- 0.02 |
| C | `sum_root`: one Edgeworth term clipped to [1/2, 3/2], no error bound | `step_constants.py:951-962` | 1.10 / 1.05 / 1.02 (c 2/3/4, signal g relu'); 1.42 / 1.17 / 1.03 (cross-entropy two-point signal, V 100) | formula; graph embed Adam 1.22 +- 0.04 |
| D | Column blocks: norm of one use's signal Gamma-matched from the entry kurtosis, entries read independent | `step_constants.py:1689-1690` | 0.92 (V 8), 0.89 (V 100) | formula |
| E | Sphere gain: E<G,T(G)> / sqrt(E norm(T(G))^2) for E[<G,T(G)> / norm(T(G))] | `step_constants.py:1875`, `calculus.py:1238-1242` | 1.13 (4x4, K 1), 1.03 (16x16), 1.01 (64x64) | formula |
| F | Whole-vector block: sqrt(numel E norm(g)^2) for sqrt(numel) E norm(g) | `calculus.py:1740-1741` | 1.25 (numel 1), 1.13 (2), 1.03 (8) | formula |

## What establishes each join today, and the fix

- **A.** Nothing: `effective_uses` is tr(Gamma S), the gradient's variance, and equals K whenever the signals are
  independent, however correlated the inputs. The root's law then needs the energies' covariance across uses (S o S),
  not a count. Shared source: the inputs of two uses (a position embedding across sequences, a repeated token).
  Fix: the root of a correlated quadratic form from `Uses` (its first two moments are tr and tr of the square of
  Gamma o S), bracketed between sqrt(E X) (Jensen) and the fully coherent value; independent only on a core fact that
  the uses' inputs are.
- **B.** A two-moment match; the docstring quotes one measurement, no bound. `Stat.atom` already carries the atom's
  mass and is not read here. Fix: mix over the Binomial number of live uses (exact for an atom at 0), else a bracket.
- **C.** A series truncated and clipped; the clip is where it has already failed. Fix: the exact two-point and
  atom-mixture sums where the law is one of those (the loss law and `Stat.atom` say so), else the bracket
  [E abs of one term, sqrt(c) sigma] (the second by Jensen), refused past `ENCLOSURE_TOLERANCE`.
- **D.** The signal's entries share one target per use: the norm of p - onehot is sqrt(1 - 1/V) at uniform p for
  every target, yet it is matched as V independent entries of kurtosis about V. Fix: a row law for backward signals,
  as `Stat.row` gives forward tensors (the loss seeds "fixed norm"); independent entries only with a fact.
- **E, F.** Ratios of expectations. F's docstring says "upper bound by Jensen" and ships the bound as the value; E
  says nothing. Both vanish as 1 / numel, so they bite scalars, small vectors and small heads. Fix: a joint response
  (gain per unit step, computed inside one law) or the bracket [E norm, sqrt(E norm^2)] with the chi / Gamma root.

General form: every join takes a joint response law with three outcomes: independent (a core fact names the
disjoint sources), coherent (a core fact names the shared one and the rule uses it), otherwise an enclosure through
`enclosed_midpoint`, which already refuses above 5%.

## Checked and sound

`y = h * sigmoid(h)` and `y = h + relu(h)` are refused under Adam and SGD ("no rule for correlated operands"):
`product_rule` and `combination` do not join across that shared source. `chi2_mean` is enclosed (`refined`).

## Limits of this report

- A, D, E, F are formula-level only: the engine function is called on a hand-built law, not reached through a graph.
  D needs a column-block second moment on a one-use readout, E a sphere under SGD, F a whole-vector row block.
- Graph runs: `embed_relu` Adam embed 1.22 (blocks 1.28, 1.13, 1.26; vocab 2, batch 2, seq 2, so columns mix c 0-4).
  `relu_input` Adam W2 1.07 with blocks 1.04, 1.05, 1.13: consistent with B, not separated from it at this noise.
  The same graph's W1 reads 1.10 (blocks 1.08, 1.08, 1.14) with a Gaussian input: not explained here.
  SGD on `embed_relu` reads 0.84-0.87 with block spread 0.71-0.97: too noisy to claim.
- Setup: `pip install -e '.[torch,dev]'`, `apt-get update` then `libgmp-dev libuv1-dev cmake`, elan,
  `python tools/build_core.py`. No engine, test or doc file was edited.
