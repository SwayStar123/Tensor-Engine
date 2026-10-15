# Ordinary-training depth propagation (external, unverified)

- **Theorem 1: prefix bound (external, unverified).** A width-first calculation gives the init-map prefix bound for one
  input and one SGD step. For a stack of `L` layers with propagated terms `t_l`, zero-init output maps give a one-step
  counterexample to whole-channel incoherence: the coherence factor
  `kappa = ||sum_l t_l||^2 / sum_l ||t_l||^2` is `Theta(L)` for the grown-map terms. General gradient histories still
  require the whitened-correction bound.
- **(G) Role excitation (external, unverified).** An antipodal-data construction indicates that non-laziness requires
  a residual-to-role excitation certificate rather than residual energy alone.
