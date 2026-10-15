# Ordinary-training depth propagation (external, unverified)

This note transcribes a 2026-10-15 external GPT-Pro result. Its theorem statements and numerical constants are the
source's, not independently verified. Here `L` is depth, `n` width, `c=L^{-alpha}`, and `kappa` is squared norm of a sum
divided by the sum of squared norms.

## Results

1. **Zero-init one-step counterexample.** For the pre-norm ReLU stack with `B_l^0=0`, squared terminal loss and SGD
   `eta_B=b L^{2 alpha-1}`, the first step has `h_l^1=e+z_l v` exactly and
   `P_l=(bu/L)v[K_{n,l}(z_l)-K_{n,l}(0)]`. Hence all propagated terms are collinear, the stream remains bounded, and
   `L(delta_-/delta_+)^2 <= kappa <= L`. The stated finite-width probability is
   `1-10(L+1) exp(-n delta_*^2/73728)`. Adam's corresponding writer rate is `L^{alpha-1} n^{-1}`. The multiplier and
   zero-init writer update form an abc symmetry, so the one-step trajectory can be alpha-independent.
2. **Forced-response norm.** For `u_{l+1}=A_lu_l+d_l`, the exact operator bound is
   `R_L^2=max_m ||Phi_{m,0}Phi*_{m,0}+(1/L) sum_{j<m} Phi_{m,j+1}Phi*_{m,j+1}||`; uniform robust stability is exactly
   `sup_L R_L<infinity`. This permits coherent small channels.
3. **Adam bound.** With zero moments and positive epsilon, Cauchy--Schwarz gives a finite horizon constant `M_T` for
   `|m_hat/(sqrt(v_hat)+epsilon)|`, without requiring `beta1^2<beta2`.
4. **Own-change bound.** For a two-matrix Lipschitz MLP block, bounded initial operators and Adam rates of order
   `r_L/n` bound both the block and its grown change uniformly; at `alpha=1` this bounds the stream. SGD and Muon need
   separate update bounds.
5. **Reduction to init-map propagation.** Writing displacement as init-map response `Q_l` plus own change `a_l`, the
   prefix condition `E||sum_{l<m}Q_l||^2 <= (C/L) sum_l E||delta h_l||^2`, together with `||a_l||<=U/L`, yields a
   uniform displacement bound. A nested-filtration proxy condition is sufficient; layerwise leave-one-out alone is not.

Certificate status in the source: Theorems 1--2, the Adam lemma/own-change theorem, and the reduction theorem are
claimed proved; unconditional per-layer lower bounds and full-channel `kappa=O(1)` are false. Open are the ordinary-
training init-map certificate, response-energy lower bound (45), uniform finite-width control, and universal response
margins. Attention and Muon require the additional Lipschitz and executed-polynomial certificates stated by the source.

## Engine interpretation and numerical check

The engine now derives coherent summation for grown-map propagation and states independent summation only for a
growing untied init-map channel. A structurally zero last map has no init-map channel, so it states no independence.
The lead's direct float64 calculation (`n=256`, `L=8..128`, three seeds, unit constants) found relative collinearity
below `1e-14`, zero first `A` gradient, maximum stream RMS about `1.58`, and `kappa/L=0.76..0.79`; alpha one-half and
one had identical one-step trajectories. The source's much larger finite-width constant explains slow convergence of
its lower bound.
