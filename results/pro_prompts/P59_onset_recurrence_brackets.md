# When does a gradient-trained network reach its steady update sizes? A max-plus onset recurrence

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need, and say which hypotheses each result uses.

## Setting

**Orders.** A width parameter n → ∞ (several axes n_1, …, n_m along rays n_i = n^{c_i}, c_i > 0 fixed, may be treated
the same way; one axis suffices for the core questions). A random scalar or a vector with i.i.d.-like entries X has
*order* ord X = x ∈ ℚ if its root-mean-square entry is Θ(n^x) in probability (bounded above and below by positive
constants times n^x with probability → 1). Write ord 0 = −∞. Orders obey: ord(XY) = ord X + ord Y for entrywise
products of independent-enough factors; ord(X + Y) ≤ max(ord X, ord Y), with equality under **non-cancellation**
(the leading coefficients do not cancel; generic: they are analytic in the learning rate and not identically zero).

**Sums.** A contraction S = Σ_{i=1}^{K} a_i b_i with K = n^κ terms has ord S = ord a + ord b + γκ with γ = 1/2
(*independent*: centred terms, CLT) or γ = 1 (*aligned*: a Θ(1) correlation between a and b, LLN). For any vectors,
|S| ≤ K·rms(a)·rms(b) (Cauchy–Schwarz), so γ = 1 is always an upper bound.

**Network and training.** A finite computation graph (fixed number of ops, independent of n) of matrix products,
entrywise nonlinearities φ (smooth, φ(0) = 0 allowed), RMS normalisations x ↦ x/rms(x), softmax over a dimension of
size n^σ, and residual adds; parameters W_p with i.i.d. Gaussian init of order s_p, some zero (s_p = −∞). Loss
gradient per output coordinate Θ(1). Gradient training for k = 1, 2, …: W_p(k) = W_p(k−1) − η_p T_p(∇_p L(θ_{k−1})),
where the transform T_p has degree e_p ∈ {0, 1} (e = 1: SGD, T = identity; e = 0: a scale-invariant step such as
sign descent or Adam with ε below the gradient, ord T(g) independent of ord g). Write G_k(p) = ord ∇_p L(θ_{k−1}) and
U_k(p) = ord of p's step k entry: U_k(p) = λ_p + e_p·G_k(p) with λ_p = ord η_p.

**The steady parametrization** (given): orders μ_p (the per-step update order the parametrization targets) and a
*steady gradient* order Ĝ(p) computed by reading every growing sum on a gradient path as aligned (γ = 1) at the state
where every parameter has init order s_p and change order μ_p. For e = 0, λ_p = μ_p. For e = 1 the learning rate is
λ_p = μ_p − P_p for a chosen *peak* P_p.

**The recurrence** (the object to be analysed). State A_k = (A_k(t))_t: the order of the accumulated change of every
tensor t (activations and parameters) after k steps, A_0 = −∞. Given A_{k−1}, the step-k gradient orders are read
off the graph by the usual forward/backward order rules at the state "init + changes of order A_{k−1}", every sum
read with a *coherence* c_k(S) ∈ {independent, aligned, built}:

- *upper bracket* G_k^+: aligned for every sum (k ≥ 2), independent at k = 1;
- *lower bracket* G_k^-: independent for every sum at every k;
- *built reading* G_k^b: ord S = max(ord a⁰ + ord b⁰ + κ/2, ord a + ord b + κ + f_k(S)), with
  f_k(S) = max over the two factors t of (A_{k−1}(t) − A_∞(t)) ∧ 0, a⁰, b⁰ the init values, A_∞ the steady change.

Then U_k = λ + e·G_k, the step-k changes of every tensor follow by the forward order rules from U_k (linearised
change of each op), and A_k = max(A_{k−1}, step-k change orders) (k changes of bounded count add to at most a constant
times the largest; non-cancellation for the lower bound). The *attainment step* of p is
k*(p) = min{k : U_j(p) = μ_p for all j ≥ k}, or ∞ ("at no fixed step") if no such k.

## Questions

1. **Brackets.** Under non-cancellation, prove ord ∇_p L(θ_{k−1}) ∈ [G_k^-(p), G_k^+(p)] for every fixed k (orders of
   the exact finite-step dynamics in the n → ∞ limit at fixed k). Which op rules make G^- fail as a lower bound (e.g.
   normalisations, whose gradient order *falls* as their input grows)? Give the weakest hypothesis on the ops that
   makes both brackets hold.
2. **Built reading.** (a) Prove the built reading is an upper bound: ord S_k ≤ max(init part, aligned part + f_k(S))
   when the steady aligned reading is itself an upper bound at steady. (b) Find the weakest *per-step alignment*
   hypothesis H under which it is also a lower bound, e.g. H: for every step j ≤ k, the step-j change of each factor of
   S has a Θ(1) correlation with the other factor, and the step contributions do not cancel across j. Is H implied by
   the Tensor Programs structure of a gradient step (ΔW_j = −η g_j x_jᵀ makes ΔW_j x aligned with g_j) for sums whose
   factor's change is produced by a gradient through S's own op? Give a counterexample where a factor changes at full
   order but the sum's built coherence stays below aligned.
3. **Gradient factors.** Many trained-aligned sums have a gradient as one factor (dP = Σ_i dO_i V_i in attention; a
   weight gradient's sum over the batch). Define the order of a gradient's change since init, D_k(t) = ord(∇_t L(θ_k) −
   ∇_t L(θ_0)), by order rules, and show the built reading with A replaced by D for gradient factors is an upper
   (and under H a lower) bound.
4. **Monotonicity and termination.** With e_p ∈ {0, 1} and op rules whose order maps are piecewise affine with slopes
   in ℤ (products, sums, normalisations with slope −1, max/min envelopes), prove A_k is nondecreasing, bounded by A_∞,
   and constant after finitely many steps (a bound in the number of ops). With a rational non-integer slope (e.g. a
   degree e = 1/2 transform, a power activation), show by example that A_k may converge only geometrically, so
   k* = ∞ while lim A_k = A_∞; characterise when this happens. Characterise k* = ∞ with lim A_k < A_∞ as cycles of gain
   exactly 1 in the max-plus dependency graph (a closed loop of deficits), and show that in the exact dynamics such a
   loop's deficit shrinks geometrically in k with a ratio > 1 independent of n (so attainment takes Θ(log n) steps).
5. **SGD peak as a fixed point.** For e = 1 the recurrence depends on λ = μ − P. Define
   Φ(P) = max(Ĝ, sup_k G_k^+(P)) and the iteration P_0 = max(Ĝ, G_1^+) (G_1 does not depend on P),
   P_{j+1} = max(P_j, Φ(P_j)). Prove it terminates with Φ(P) ≤ P (no step's update exceeds μ: stability). Is there a
   least P with Φ(P) ≤ P, and does the iteration reach it? Φ need not be monotone (a normalisation's gradient falls as
   its input grows; a larger P means smaller steps, slower growth, larger later gradients). Give a counterexample to
   leastness if it fails.
6. **The deficit bound.** With P from 5, prove that for every step k the executed SGD update satisfies
   μ − (P − G_k^-) ≤ U_k ≤ μ (and with the built reading under H: U_k = μ − (P − G_k^b)), so k* is the first k from
   which G^b = P, and the only steps short at every k are those with P > Ĝ on some ray.

## Given results (you may use them)

- At init (k = 1) every sum on a gradient path is independent unless its two factors share an input (then aligned);
  G_1 is exact, G_1^- = G_1^+ = G_1^b.
- The steady reading Ĝ is an upper bound on the trained gradient order (every growing sum read aligned).
- In the shipped engine on 21 transformer/MoE/attention/stack graphs under SGD, the upper-bracket recurrence reaches
  Ĝ at step 2 or 3 for 77 parameters whose step-1 gradient is n^{-1/2} (or positions^{-1/2}) below Ĝ, and never for
  12 parameters of a residual stack read out of a narrower level (a closed loop) — numerical orders, not proofs.
- Example: in attention with scores q·k/n, dq has the sum dP_{ts} = Σ_{i≤n} dO_{ti} V_{si}: independent at init
  (order of dO + order V + 1/2), aligned once the value and output projections have moved by their steady change,
  which they do at step 1.
