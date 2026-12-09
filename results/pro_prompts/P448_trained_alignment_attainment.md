# P448 — When is the alignment training builds actually built? Trained-alignment attainment for a max-plus order recurrence

Please give complete proofs or explicit counterexamples, with every key step. For each target give a verdict: **PROVED**
(with exactly the hypotheses used), **REFUTED** (with a concrete counterexample and the strongest true replacement), or
**OPEN** (with what you could show). Aim for the complete end-goal theorem below, not the next increment, and go further
where the mathematics leads: generalise, harden hypotheses into checkable graph conditions, and say what the most
valuable next result would be. The givens in §4 are refereed or formalised: use them, do not re-derive them.

## 1. Why this matters

An engine derives per-parameter hyperparameter scalings (init, multipliers, learning rates, Adam ε) for any network built
from a fixed set of primitives, from width exponents alone. Its rules are computed at a *steady state* in which every
sum that training correlates is read as **aligned** (law of large numbers). Whether, and by which step, training
actually builds that alignment is not derived: the engine *states* it ("attainment step undetermined") on 130 models /
566 uses. Removing that statement needs two theorems: (i) the aligned recurrence below is an **upper bound** on the true
orders at every step, and (ii) a **lower bound**: the alignment on each primitive is Θ(1) within a **width-independent**
number of steps after its path's first update.

## 2. Setting (all of it is the engine's model)

**Axes and orders.** Width n → ∞; other axes (heads, sequence positions, batch, experts) may grow along rays
n_i = n^{c_i} (c_i ≥ 0 fixed); one axis suffices for the core results. A random tensor with exchangeable-like entries X
has *order* ord X = x ∈ ℚ if rms(X) = Θ(n^x) in probability; ord 0 = −∞. **Width exponents** are: orders of tensors,
gradients, updates and accumulated changes; init orders s_p (iid Gaussian init of rms n^{s_p}, or exactly zero); target
update orders μ_p; learning-rate orders λ_p; SGD peak orders P_p; sum lengths K = n^κ; coherence exponents γ.
**Θ(1) constants** (not exponents): lr and init multipliers, β1, β2, ε's base constant, momentum, the data law, a fixed
batch, the number of steps k.

**Sums.** Every contraction S = Σ_{i≤K} a_i b_i has ord S = ord a + ord b + γκ with γ ∈ [½, 1]: γ = ½ *independent*
(CLT), γ = 1 *aligned* (a Θ(1) correlation between a and b, LLN). The engine's coherence model is
E S² ≍ K·rms(a)²rms(b)²·(1 + (K−1)c) with c the average pairwise correlation of the terms. By Cauchy–Schwarz γ = 1 is
an upper bound for each single sum.

**Primitives** (each has a forward rule, a backward rule and a linearised change rule; all are piecewise affine in the
orders with slopes in ℤ, except a few listed below). The sums each primitive contains, with the coherence the engine
reads at init (I) and in training (T):
- *Linear* y = Wx, fan-in K: forward Σ_j W_ij x_j (I and T: ½ on the init part W₀x, since W₀ is independent of x).
  Backward dx = Wᵀdy, sum over fan-out (I: ½; T: read aligned, "trained gain"). Weight gradient
  G_W = Σ_{u} dy_u x_uᵀ over the P = batch × position uses (I: ½ unless the uses share an input; T: aligned over an
  effective count). Change Δy = ΔW·x + W₀·Δx + ΔW·Δx: ΔW·x is a sum over fan-in of an update built from past inputs
  x_u against a new input x (aligned when they correlate); W₀·Δx reads max(½κ + ord Δx, κ + ord Δx_built), where
  Δx_built is the part of Δx built through W₀ᵀ by backpropagation (its relative size is a derived "propagation share").
- *Entrywise* φ (smooth, or piecewise linear: ReLU); *products / gates*; *residual adds*.
- *Normalisation* x/rms(x) (RMSNorm; LayerNorm adds centring): backward slope −1 in ord x, so its gradient **falls**
  as its input grows.
- *Attention* softmax(q kᵀ/n^a)V: score sums over head dim; dP_ts = Σ_i dO_ti V_si; dq = Σ_s dS_ts k_s; value sums over
  positions.
- *Means / sums over positions or batch* (e.g. a bias gradient Σ_u dy_u).
- Others with non-integer or non-smooth rules: lookups (sparse ids), top-k routing, scans / delta-rule recurrences, a
  softmax over depth sources.

**Training.** W_p(k) = W_p(k−1) − η_p T_p(∇_p L(θ_{k−1}); history), loss gradient per output coordinate Θ(1). The
transform's **degree** e_p sets the update order U_k(p) = λ_p + e_p·G_k(p), G_k(p) = ord ∇_p L(θ_{k−1}):
- *SGD* (optionally heavy-ball momentum): e = 1, λ_p = μ_p − P_p with the peak P_p ≥ the steady gradient order.
- *Adam / sign / Lion* (entrywise, bias-corrected moments, fixed β's): e = 0 and λ_p = μ_p while ε is below the
  gradient; below ε the step is damped and degree 1 (U = μ_p + (G − ord ε)).
- *Muon*: momentum, then Newton–Schulz orthogonalisation (fixed number K of quintic iterations) of the matrix: e = 0,
  update spectral size set by μ_p; damped below its ε.

**The engine's recurrence** (`onset.orders`). An exact structural-zero analysis first gives, for every tensor, gradient
and parameter, the first step j₀ at which it is nonzero (zero-init parameters delay paths). Then, from A₀ = −∞
(A_k(p) = order of p's accumulated change after k steps): at step k, read the forward at θ_{k−1} (a zero-init parameter
at its grown order), the backward gradient orders G_k under a coherence reading c_k, the update orders U_k, the change
orders of every tensor by the change rules, and A_k = max(A_{k−1}, U_k). Two readings run:
- **upper (aligned)**: step 1 at init coherence (exact at step 1: sums whose factors share an input are aligned, all
  others independent); from step 2 every gradient and change sum read aligned (the training reading T above);
- **lower (unaligned)**: init coherence at every step.

Both stop at the first step whose state repeats (finite for integer slopes; a fractional slope may converge only
geometrically and is cut). The coefficients are computed at the **aligned fixed point**. A quantity whose aligned
fixed-point order differs from its unaligned one "rests on trained alignment" and is stated. A further engine
approximation (stated separately) reads every transient propagation share at its steady value.

**Desired end-goal theorem.** Under hypotheses checkable on (graph, optimizer, init law, data law):
(i) for every fixed k, every true order (n → ∞ at fixed k) is ≤ the upper recurrence's order at step k; and
(ii) there is a *third* recurrence, a lower bound on the alignment built k steps after each path's first update, with
each primitive's alignment Θ(1) (in probability, constants uniform in n), that reaches the aligned fixed point at a step
k* independent of n. Then every steady order holds from step k* on.

## 3. Targets, in priority order

**T1. Nonvanishing width limit (highest value).** Findings so far: *trained attainment reduces to a nonvanishing width
limit*. At fixed k, at the engine's derived scales, the normalised alignment of a sum,
ρ_k(S) = S / (K·rms(a)·rms(b)), should converge to a deterministic limit ρ̄_k(S) (a Tensor Programs limit where one
applies); aligned at step k ⟺ ρ̄_k(S) ≠ 0. For each primitive class above (linear: backward, weight-gradient, ΔW·x and
W₀·Δx_built sums; entrywise; normalisations with centring; attention dP, dq, value sums; position / batch means;
lookups; top-k routing; scans), prove ρ̄_k(S) ≠ 0 once the path is live, under the weakest hypotheses you can, or give a
counterexample primitive (or primitive-plus-data-law) where ρ̄_k(S) = 0 for every k although the path is live and no
exact structural invariance forces it. Say what kind of statement holds: for all Θ(1) constants; for all but a closed
null / discrete set of constants (e.g. ρ̄_k analytic in the learning-rate multipliers and not identically zero: give
the leading nonzero coefficient of its expansion in η at η = 0 as a computable init-limit expectation); or only for
small η. The theorem should apply to the exact optimizers of §2 (Adam's sign-like map and Muon's Newton–Schulz are not
analytic at 0; ReLU is not smooth).

**T2. A width-independent attainment step.** Define the third recurrence (a lower bound on alignment, per primitive,
started at each path's first update j₀) and prove it reaches the aligned fixed point at a step k* independent of n
whenever the hypotheses hold; characterise structurally (on the graph's max-plus dependency structure and the
optimizers' degrees) when no such k* exists. The known obstructions (§5) are product saddles (Θ(log n) steps), a
dependency cycle of gain exactly 1, and fractional slopes (geometric convergence). Show the exact dynamics close a
gain-1 loop's deficit geometrically at a ratio > 1 independent of n, so the step count is Θ(log n), and prove there is
no other obstruction.

**T3. The upper bound at every step.** Prove (i). The all-aligned reading is not obviously an upper bound through
negative slopes: a normalisation's gradient falls as its input grows, and on an engine graph (a residual stack behind a
final norm, under SGD) the unaligned recurrence's step-2 gradient is *above* the aligned one. State the correct upper
recurrence (e.g. a max over per-sum coherences γ ∈ [½, 1], or the max of the two brackets, or an envelope with lower
bounds on every normaliser's input) and prove it; give the weakest hypothesis on the primitive rules under which the
all-aligned recurrence itself is the upper bound (monotone order maps?). A normaliser's gradient upper bound needs a
lower bound on its input's size: say exactly which forward lower bounds (init attainment, no cancellation of the init
part by the change) it needs.

**T4. Which optimizers and primitives need extra hypotheses.** For SGD (with and without momentum), Adam / sign / Lion
(ε damping; momentum cancellation), and Muon (row-space capture, spectral spread, fixed K): which parts of T1–T3 hold
with no extra hypothesis, and what is the minimal extra hypothesis otherwise. Same for normalisations, top-k routing,
lookups, scans and depth softmax.

## 4. Givens (refereed or formalised; quote, do not re-derive)

- **G1 Step-one entry attainment** (finite form formalised; the width-limit form is an accepted but unformalised
  answer). Step one of a matrix fed by P uses: output rows u_i, input columns v_j ∈ ℝ^P, gradient entries
  G_ij = u_i·v_j, tested input x. With A = Σ_i u_i u_iᵀ, B_x = Σ_j x_j² v_j v_jᵀ, B = Σ_j v_j v_jᵀ, m = Σ_j x_j v_j:
  tr(A B_x) = Σ_ij x_j² G_ij², and the x²-weighted share of nonzero entries is positive iff tr(A B_x) > 0;
  mᵀAm = Σ_i(Σ_j G_ij x_j)² ≤ M·tr(A B_x), and tr(A B_x) > 0 ⇒ tr(A B) > 0 (spectral ⇒ entry ⇒ Frobenius
  attainment). Neither converse holds: u = (1, −1), v ∈ {(1, 0), (1, 1)}, x = v₂ has G ≠ 0, tr(A B) > 0 and zero
  weighted share; u = v = 1, x = ±1 has tr(A B_x) = 2 and m = 0. Width-limit form: with F the limiting CDF of
  |G_ij|/rms(G) weighted by x_j²/E x², the entry share 1 − F(0) > 0 iff tr(A B_x) > 0 (given rms(G) → s > 0,
  E x² > 0, converging moments).
- **G2 Damped entry share** (formalised). D_k = g_k/(|g_k| + ε); for w ≥ 0, r > 0, c > 0, d ≥ 0, ε ≤ d r, a weight
  share η on entries with |g_k| ≥ c r gives Σ_k w_k D_k² ≥ η (c/(c+d))²; sharp.
- **G3 Executed Adam tested response** (refereed). Plain entrywise Adam, zero initial moments, fixed 0 ≤ β1 < 1,
  0 < β2 < 1, ε > 0. At step t: a_l = (1−β1)β1^{t−l}/(1−β1^t), b_l = (1−β2)β2^{t−l}/(1−β2^t), V = Σ_l b_l G_l²,
  U = Σ_l a_l G_l/(√V + ε). Let s² = E G_t² > 0, Z = G_t/s, E X² = 1, and assume: (1) E X⁴ ≤ κ_x, E Z⁴ ≤ κ_g,
  E V ≤ L²s², ε/s ≤ e; (2) the joint law of (X, G_t, G_1, …, G_{t−1}) is invariant under simultaneous negation of the
  past gradients; (3) E[X | G_1, …, G_t] = rZ; (4) E[X² 1_{|Z|≥d}] ≥ η. With B = 2√κ_x L/η, A² = Σ_l a_l²/b_l,
  d₀ = (η/4)(a_t d/(B+e))², c₀ = a_t/(√κ_g L + e): m = E[XU] and D = E[X²U²] satisfy d₀ ≤ D ≤ A²,
  c₀|r| ≤ |m| ≤ |r| a_t/√b_t, sign m = sign r; and for n independent copies Y = Σ X U, E Y² = nD + n(n−1)m².
  Hypothesis (2) is load-bearing: at β1 = ½ the history (2Z, −Z) gives a zero numerator. This proves the
  **init-coherence** order of the step, not the aligned one: it does not bound the attainment step of trained alignment.
- **G4 Peak and horizon** (refereed). Heavy-ball m_t = β_t m_{t−1} + g_t: P_K/(1 + max β_t) ≤ max_t ‖m_t‖ ≤
  P_K·max_t Σ_{j≤t} Π_{i=j+1}^{t} β_i. The engine's peak iteration returns a post-fixed ceiling, not necessarily the
  least one. Positive certificate: a repeated full-batch quadratic with Hessian H, block rates D_t, A_{t+1} = (I − H D_t)A_t;
  if block p reduces H, H_pp ⪰ 0 and 0 ≤ η_{p,t}λ ≤ 2 on H_pp's spectrum, the block's peak equals its init value for
  every horizon.
- **G5 Init attainment at fixed extents** (refereed). For Gaussian projections at init and a compact Gram set
  K_{a,t} = {C ⪰ 0 : C_ss ≤ 1 ∀s, C_tt ≥ a}, min_{C∈K} E‖F(C^{1/2}g)‖² > 0 iff for every C ∈ K some support point gives
  F ≠ 0 (F continuous, dominated); a witness at a single Gram does not suffice.
- **G6 Adam step energy** (refereed). For entrywise Adam on a Lipschitz drift with bounded-moment innovations, the
  upper bracket E u² ≤ C·(E B² + E Z²)/(√(E V) + ε)² holds uniformly (B the filtered drift, Z the filtered innovation);
  the matching lower bracket is **false** in general (history-dependent innovation laws, in growing dimension, can
  cancel the numerator energy to o(·) at fixed β's and comparable drift and innovation energies), and holds when innovations are fresh randomness through a Lipschitz map with conditional covariance I.
- **G7 Tensor Programs** (per the paper; check against your own knowledge of it). For a fixed number of steps of SGD in
  a stable abc-parametrisation with pseudo-Lipschitz φ′, the Master Theorem gives deterministic width limits. Its
  feature-learning nontriviality is proved via ∂³_η f̊₁ ≠ 0 at η = 0 for tanh and σ-gelu only, using sign facts of
  Gaussian expectations of φ's derivatives; the claim that x and its updated version have xᵀx̄/n → R ≠ 0 (LLN
  alignment) is a heuristic there, not a theorem.

## 5. Known counterexamples and measurements (your results must survive them)

- **Product saddle** (exact): L = −c·u·v with both factors starting small; gradient descent grows both by the factor
  1 + √(η_u η_v c²) per step, so an order deficit d·log n closes only after ≈ d·log n / log(1 + √(η_u η_v c²)) steps.
- **Growing horizon** (refereed): L(θ) = ½θᵀ(H/n)θ + (n⁻¹, 1)θ, H = [[1, −½], [−½, 1]], θ₀ = 0, unit-rate SGD: the
  first gradient coordinate is ½(a^t − b^t) + (1/2n)(a^t + b^t), a = 1 − 1/(2n), b = 1 − 3/(2n); for every fixed t it is
  (1 + t/2 + o(1))/n, at t = n it tends to (e^{−½} − e^{−3/2})/2 > 0. All fixed-step exponents agree while the run
  value differs by Θ(n).
- **Endpoint ≠ transient** (refereed): the same quadratic with H (not H/n) has gradients (n⁻¹, 1), (½, 1/(2n)),
  (1/(4n), ¼): the first block's last reading is ¼ of its first while its intermediate step is n/2 too large.
- **Sign cancellation** (refereed): independent Rademacher inputs at zero correlation, n = 2, cancel with probability ½;
  the governing quantity is the response μ with E y² = n + n(n−1)μ² (not a covariance-based count).
- **Muon** (executed): row-space capture does not entail attainment: on fixed-fan matrices with a spreading spectrum,
  ‖U‖_F² < 0.01 r while capture stays > 0.9 n/r; fixed-K Newton–Schulz has no rank cutoff ((1, r⁻², …, r⁻²) keeps a
  nonlinear leading direction at any rank).
- **Exact structural zeros** (the engine finds most of these separately and they are out of scope, but one it misses):
  a softmax over a depth stack holding one source has an exactly zero query gradient at every step, while the
  recurrence predicts it nonzero.
- **Measured deficits** (finite width, numerical, not proofs): a transformer under plain SGD at lr 0.05: W_q / W_k's
  updates at steps 2–4 sit at the **unaligned** order (slopes −1.53 to −1.69 against the aligned −1.0), i.e. the
  alignment is not built within 4 steps there; under Adam they are at μ from step 1. A computed Tensor Programs limit
  of a one-layer transformer gives a layer-0 step-1 attention-score change of order n^{−½} where the recurrence reads
  n⁰, while layer 1 is aligned at step 1 (unexplained). Explain these if your theory reaches them: a zero limit
  coefficient, a Θ(log n) onset, or a small constant.

## 6. What to return

1. Per target T1–T4: the verdict, the theorem with its exact hypotheses, the proof with every key step, and for every
   hypothesis an example showing it cannot simply be dropped.
2. The third recurrence written as an explicit rule per primitive class (inputs: orders, coherences, step; output: a
   lower bound on the alignment), with the step k* it yields, or the reason none exists.
3. A table: primitive class × optimizer class → attained by a width-independent step (with k* in terms of the graph),
   attained after Θ(log n) steps, not attained, or open; with the hypothesis each cell rests on.
4. Which statements are cleanly formalisable (Lean 4 + Mathlib) as stated, and the most valuable next result.
