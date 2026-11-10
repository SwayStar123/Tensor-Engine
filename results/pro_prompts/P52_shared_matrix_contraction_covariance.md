I need the fluctuation of a contraction between two vectors produced by the same Gaussian matrix, as a computable expectation over a Tensor Program's limit variables. A Tensor Programs limit calculator represents r^{-1/2} fluctuations by a particle contraction that assumes independent rows; for x = Wu, y = Wv with one W it now refuses, because the between-row covariance is not represented. The calculator would compute it instead of refusing. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
A NETSOR⊤ program at width n with Gaussian matrices W (entries N(0, 1/n)); vectors x = φ(W g_1, ..., ) and y = ψ(W g_2, ...) built from the same W through coordinatewise nonlinearities, with g_i earlier vectors (possibly also depending on W through earlier applications). F = n^{-1/2} Σ_i (x_i y_i − E[x_i y_i]).

## Take as given (proved; quote, do not re-derive)
- For x = Wu, y = Wv with W shared and u, v independent N(0, I_n): Var(n^{-1/2} x·y) = 2 + 1/n (with independent matrices it is 1).
- For a fresh reader (y independent of W), the particle CLT holds with the iid-row variance; the NETSOR⊤ master theorem (fixed program, n → ∞).

## Target
1. F ⇒ N(0, V) with V = V_iid + Δ, where V_iid is the iid-row (particle) variance and Δ is the between-row covariance, given as an explicit expectation over the program's limit variables (Ẑ / Ż, or the Gaussian conditioning on W's earlier applications).
2. Δ for the cases x = φ(Wu), y = ψ(Wv) and x = φ(Wu), y = ψ(Wu') with u, u' correlated, as Gaussian expectations, recovering Δ = 1 for φ = ψ = id.
3. Conditions on the program, decidable from its graph, under which Δ = 0 (which shared-weight readouts are safe).
