## Focus (in priority order)

The referees agree: T1 is OPEN with substantial correct progress. Upper bounds for single-position normalised MLPs and
attention-free ResNets survive with fixable gaps; the matching witnesses fail in several regimes (referee 2: a
downward Onsager-cancellation cascade — a Post-Act cancelled or Pre-Act ε = 0 layer above, or a final ε = 0 norm,
cancels the spike, so the true exponent is larger there; referee 1: the odd-φ RMSNorm-bias case). Attention with
S ≥ 2 positions, depth tying, Theorem 4 and every (LND) clause are unproved.

1. **The exact exponent for normalised MLPs with true backprop (T1a).** Restate Theorem 1 for partial clamping (a
   causally closed set of forward normaliser moments), prove (3.5) on the clamp-inactive event, and write the delta
   proofs of P445b's Lemmas 3, 4, 5, 6b under PL-row with backward statistics in Θ in full. Then find the exact
   per-network exponent: classify each layer as Onsager-active or cancelled (including the downward cascade and the
   odd-φ / zero-mean cases), prove the upper bound in every regime and give a matching witness for every regime. If
   the per-network invariant is not a clean function of the architecture, say exactly what it depends on.
2. **ResNets (T1b):** the same for single-position plain, pre-norm and post-norm ResNets (Type I/II/III blocks), with
   the corrected pre-activation degree bookkeeping (x^L = x⁰ + Σφ_j(g^j) has degree p+1), the Type I/II witnesses
   written out (spike source row = readout matrix; that block's activation keeps the window), and the one-block
   Type I ResNet without W₀ (exponent 1) as a boundary case.
3. **Pre-norm transformer-shaped program (T1c):** write the backward step with S^= ≠ ∅ (the extra Lemma 2 terms,
   exactly collinear positions with λ = 0, singular A_coeff) in full, for S ≥ 2 positions with attention-free
   cross-position mixing first, then 1/n-scaled attention. Give the attention-mixed witnesses or mark the exponent
   open with the obstruction. Depth-tied weights: prove or mark open.
4. Theorem 4 (p = 0, reuse, multi-step SGD): give a full proof for at least two-step SGD on a 2-layer tanh MLP, or
   label it a conjecture; drop "(LND) removes the polylog" unless proved.
5. Lemma B's window as [a, 10³a]; Lemma C for finite intersections of halfspaces; (PD) as positivity.
