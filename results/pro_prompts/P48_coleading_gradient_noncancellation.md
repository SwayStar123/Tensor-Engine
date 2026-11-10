# When co-leading gradient contributions do not cancel

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit (sums over finite index sets, expectations against a stated Gaussian law) so it can be formalised in
Lean 4 / Mathlib.

## Why it is needed

A scaling engine derives per-tensor scale exponents in the width n (and depth L). A tensor's gradient is the sum of its
consumers' backward contributions, g = Σ_c a_c, and a parameter's gradient is the sum over its uses. The engine
certifies a gradient "attained" (Θ, not only O) from lower bounds on the individual contributions. With one contribution
strictly larger than the others in exponent, the sum is attained. With two or more co-leading (same exponent), the sum
can cancel: for h = W x and logits h + (u − h), both backward paths into h are attained, yet ∂/∂W ≡ 0; likewise
y = W x + u − W x. The engine now states a premise ("attained part not cancelled") at every co-leading use, which nearly
every transformer then rests on. We need a structural, graph-decidable condition under which co-leading attained
contributions provably do not cancel, so the premise can be discharged where it holds.

## Setting

A computation graph of Gaussian random matrices W_1, …, W_m ∈ ℝ^{n×n} with i.i.d. N(0, σ_i²/n) entries, independent
of each other and of the inputs, plus coordinatewise nonlinearities φ with bounded, not a.e. vanishing derivatives,
sums and fixed scalar coefficients (a Tensor Program, NETSOR⊤ style). A tensor h ∈ ℝ^n receives backward contributions
a_1, …, a_k ∈ ℝ^n, each a vector in the program (a polynomial-like expression in the W_i, W_iᵀ, φ'(·) and the
cotangent), with (1/n) E|a_c|² → s_c² > 0 for every c (each contribution attained; all co-leading).

## Questions

1. Give a sufficient condition, checkable from the graph alone, under which (1/n) E|Σ_c a_c|² → s² > 0, with an
   explicit lower bound in terms of the s_c². Candidate: for every pair c ≠ c', the limit of (1/n) E⟨a_c, a_c'⟩
   computed by the Master Theorem is ≥ 0, or a_c and a_c' read some W_i (or W_iᵀ) the other does not, so their limit
   inner product vanishes. Prove or refute; if refuted, give the right condition.
2. Characterise the cancelling cases: show that (1/n) E|Σ a_c|² → 0 with every s_c > 0 forces the a_c to be
   (asymptotically) linearly dependent through shared random factors with opposite deterministic coefficients, as in
   the two examples above. State the exact limit object (the Gram of the a_c's Master-Theorem limits) whose
   singularity is necessary and sufficient.
3. Extend 1 to a parameter's gradient summed over its uses, ∇_W = Σ_u δ_u x_uᵀ (outer products), in the Frobenius /
   rms norm used for update sizes.
4. Depth: for a residual stream x_{l+1} = x_l + L^{-α} f_l(x_l), the skip and the branch contributions co-lead in n
   at fixed L. Is the stream gradient attained under the condition of 1, uniformly in L?
