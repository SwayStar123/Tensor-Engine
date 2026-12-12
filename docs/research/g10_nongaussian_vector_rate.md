# G10: the non-Gaussian vector rate by transcript likelihood

For polynomially smooth NE⊗OR⊤ programs, the vector half of TP4b Remark 2.6.11
holds under the Setup 2.6.4 draw laws in every finite real tensor Wasserstein
order $q\ge1$, with loss $\varepsilon>0$ in the root rate. The compared
laws are the joint executed vector array (including live Avg feedback) and
iid rows of the joint ket. The initial scalars approach their limiting tuple
at the root rate in every finite real $L^p$, $p\ge1$. Scalar and width
couplings are arbitrary; the draw at each width has independent standardized
stored matrix entries and independent Gaussian input rows. MatMul divides
the stored entries by $\sqrt n$. Trace distance is Frobenius distance
divided by $\sqrt n$.

## Marked comparison at fixed scalars

**Theorem B.** For a smooth frozen prefix with nondegenerate MatMul input kets,
couple the Gaussian and non-Gaussian MatMul transcripts with the same
initial input $x_0$ and exact marked endpoint laws. The trace cost is
$O(n^{-1/2+\delta})$ in every finite real $L^p$, $p\ge1$, for each
$\delta>0$. Here $S$ is the transcript of MatMul responses, not all the
registers or the entry array. The nondegeneracy condition concerns the
limiting input kets within each label and orientation.

1. **Truncation and leverage.** Clip the stored entries, then center and
   standardize them. Their moment envelope is uniform and the clipping
   changes the output in trace cost by an arbitrarily fast polynomial
   rate. Interpolate the truncated entries $T$ and an independent
   Gaussian $G$ as $Y=aT+bG$, with $a=\sin\theta$, $b=\cos\theta$,
   stopping at $b=n^{-1/2+\kappa}$. The empirical Gram bound and
   nondegeneracy give a uniform high-probability leverage estimate along
   the stopped path.
2. **Adaptive fibre and likelihood.** Hold $x_0,T$ fixed when applying the
   Gaussian posterior, then condition on the observed $S$. Each new
   direction is measurable in the answers so far. The posterior covariance
   is the orthogonal residual projection. A displacement in this residual
   space preserves the transcript exactly. Changing a single coordinate
   mean has an observed likelihood determined by its score and leverage.
   The coordinate mean varies; the original mean $aT$ is the fixed base.
3. **Common-base synthesis.** One program-order induction carries ambient
   register and G-variable tangents along a residual shift. It proves
   polynomial coefficients with both synthesis and singleton-column
   bounds; the projector is not differentiated. Expand the weighted
   likelihood through second derivatives. Centering cancels only the
   first two moments of $T$; the skew (cubic) Taylor remainder is bounded,
   not discarded. The coefficient vectors are synthesized at the common
   base before taking norms. Explicit Gaussian majorants and the leverage
   bound control the resulting weighted integrals uniformly in angle.
4. **Stopped path, mesh and gluing.** Project the angular velocity onto
   $(x_0,S)$. The good-event bound uses the likelihood remainders,
   retaining the factor $b$; the exceptional event is controlled in a
   higher moment. Markovized finite meshes glue consecutive marked
   couplings, with orthogonal centered increments. Integrating the
   projected speed to the cutoff costs at most a logarithm in the leading
   bound. A same-draw cutoff-to-truncated comparison and the clipping
   coupling close the two endpoint gaps. The resulting coupling never
   replaces the desired endpoint draw laws with truncated ones. The cutoff
   exponent is $\kappa=\min(\delta/4,1/8)$; the clipping and leverage
   slacks are each $\kappa/4$, and the moment loss is $\kappa/2$.

For the conditional theorem, disintegrate B with respect to the shared
input. Check the conditional marginals against the specified fixed-input
pushforwards and remove the null set on which they disagree. Markov's
inequality, at a sufficiently high moment, gives the requested exceptional
probability power. For row comparison, replay with no matrix operations
through the input and transcript. The replay Lipschitz bound and row
moments transfer the trace cost to selected columns.

RED eliminates MatMul instructions with degenerate input kets by substituting a
combination of prior input kets of the same label and orientation.
Induct on the strict prefix in the transfer estimate; apply B to the reduced,
nondegenerate program. The resulting frozen-scalar comparison holds without
nondegeneracy. For the final vector theorem, freeze the live scalars on the
same non-Gaussian draw, apply the frozen comparison, and compare the Gaussian
draw to its iid joint kets.

## Lean map

Unless otherwise specified, modules are under `Proofs/Programs/OuterNG/General/`.

| Proof step | Lean modules |
| --- | --- |
| Marked plans and finite meshes | `Transcript/Marked`, `Mesh*` |
| Adaptive posterior and sandwich projections | `Proofs/Gaussian/AdaptiveQueries` |
| Program queries, block geometry and fibre | `Transcript/History`, `Geometry`, `Fibre` |
| Standardization, cutoff and leverage | `Transcript/Truncation`, `Interpolator`, `Leverage*` |
| Likelihood and common-base frame | `Transcript/Likelihood*`, `GaussianTilt`, `Frame*`, `StepFrame` |
| Taylor cancellation, synthesis, projected speed | `Transcript/Pairing*`, `CoordinateMean`, `TaylorPair`, `Synthesis*`, `Velocity*` |
| B and conditional marginals | `Transcript/Assembly`, `Conditional` |
| Replay, RED, freezing and the vector theorem | `Perturb`, `Reduce`, `Rows`, `Headline` |

The proof starts from the adaptive-query form of TP4b's Gaussian
conditioning and uses a stopped transcript-likelihood comparison to handle
non-Gaussian draws. Two independent reviews of the preformal argument required
explicit conditioning, a common likelihood base, the skew remainder bound,
and a measurable conditional step. The older cell-gluing and divergence approaches are not
dependencies of the Lean proof.
