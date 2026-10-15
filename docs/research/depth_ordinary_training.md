# Ordinary-training depth propagation (external, unverified)

This note records a 2026-10-16 GPT-Pro result; it has not been independently verified. For the nonzero-init pre-norm stack
`h_{l+1}=h_l+L^{-1/2} B_l phi(A_l N(h_l))`, with Gaussian `A_l,B_l`, tanh or ReLU,
squared loss, one input and one SGD step (`eta_{A,B}=b`, `eta_E=a n`, `eta_v=d n`),
the claimed width-first init-map prefix bound is
`lim_n E||sum_{l<m} Q_l^1||^2 <= L^{-1}(nu^{-1}+(m+1)/(L nu^2)) sum_{l<m} D_l^2`.
Thus this case has the depth-uniform constant `C=nu^{-1}+2 nu^{-2}`.
The proof uses explicit proxies from two-sided Gaussian conditioning on the width-limit space.
An earlier result from the same external source gives a one-step counterexample to whole-channel incoherence: zero-init
output maps can make the grown-map terms collinear, with `kappa=Theta(L)`.

For multiple inputs or later steps, the remaining obligation reduces to the whitened-correction inequality
`m^T Sigma^+ m <= (K_T/L) D^2` (equation (29) in the source).
The engine therefore treats the general init-map prefix bound as an assumption; only the one-input, one-SGD-step,
width-first case has this external claimed derivation. Grown-map propagation remains coherent.
The same source finds that literal fixed raw-epsilon Adam with `eta=a_W L^{-1/2}/n` makes hidden updates vanish in
the width limit.

The source also gives an antipodal-data counterexample to per-role maximal-update lower bounds: residual energy can
lie in a symmetry-forbidden direction while the role Gram matrices vanish. Non-laziness consequently needs a
residual-to-role excitation certificate, not residual energy alone.
