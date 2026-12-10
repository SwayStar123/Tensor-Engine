# P448 — Trained-alignment attainment: combined answer

Sources, on branch `claude/bold-mendel-g4kyy0` (commit 52f8d4f, folder `docs/research/p448_trained_alignment/`:
https://github.com/SwayStar123/Tensor-Engine/tree/52f8d4fd47849dbf4f6b575303dac2f4298a1d28/docs/research/p448_trained_alignment):
`T1a.md` (linear / entrywise / norms / means), `T1b.md` (attention, lookups, top-k, scans, depth softmax), `T2.md`
(attainment step), `T3.md` (upper bound), `verify.md` (independent re-implementation of every counterexample),
`referee.md` (independent proof check). This document applies the referee's must-fix corrections; the source reports
are not revised, so where they differ this document wins. Section numbers like "T2 §3" point to full proofs.

## 0. Verdicts

| Target | Verdict |
|---|---|
| **End goal as posed** | **REFUTED** in both halves. (i) the aligned recurrence is not an upper bound (T3); (ii) a width-independent k* fails for permanent law symmetries, exposure deficits, zero-weight and θ>1 cycles, fractional slopes and non-monotone windows. **Corrected end goal PROVED**: the interval recurrence (§3) is an upper bound at every fixed k. The third recurrence (§2) is a lower bound. They meet by k* ≤ K + ℓ under hypotheses the graph can check, except for (LA): the per-sum k_S, generic for polynomial φ, small-η otherwise. |
| T1 "ρ̄_k ≠ 0 once live, for all constants" | **REFUTED** in every primitive class: isolated lr zeros, accidental zeros, exact Adam momentum cancellation. **PROVED replacement**: a polynomial dichotomy (SGD, polynomial φ) or analytic dichotomy (Muon), leading η-coefficients, and an explicit list of law symmetries (permanent) and readout parity (transient) that force ρ̄ = 0 |
| T2 "k* independent of n; only saddles, gain-1 cycles, fractional slopes obstruct" | **REFUTED as phrased**. There are three more obstructions: θ > 1 cycles give polynomial onset, non-monotone windows, and T1 failures. **PROVED** in precise form (Thm 9 below). Θ(log n) for gain-1 cycles is PROVED for finite-dimensional loops and OPEN for networks (needs uniform linearisation) |
| T3 "aligned recurrence is the upper bound" | **REFUTED** (Model B). The max of both brackets also fails (Model C), and every coherence reading fails at a critical lr (Model D). **PROVED**: the interval recurrence, and a checkable condition (M) under which the aligned recurrence itself bounds |
| T4 | Optimizer update bounds need no hypothesis (Adam/sign/Lion ≤ λ, Muon ≤ 1.2024·η). SGD needs a sound gradient ceiling. Per-cell hypotheses are in the table in §5 |

## 1. Explanations of the measured anomalies (§5 of the problem)

- **Layer-0 step-1 score change n^{−½} (TP reference): explained, PROVED** (T1b L1 + L2 + C1). Assume:
  - H_sym: the readout R is symmetric in law (R ↦ −R) and independent of everything else;
  - the output → 0 at init;
  - H_ind: W_Q and W_K are independent;
  - H_unif: 1/n score scale.
  
  The forward at θ₀ does not depend on R, and the backward is linear in R. So every width sum (1/n)⟨dz, a⟩ of a
  backward vector against a forward vector has a deterministic limit c* with c* = −c*, hence 0. Thus dS̄⁽¹⁾ = 0. By L2,
  the limit score is a continuous function of {dS̄⁽ʲ⁾} that vanishes when they all vanish. So the step-1 score change
  sits at the CLT scale in **every** layer.
  - Only o(1) is proved; Θ(n^{−½}) is measured (slopes −0.52 to −0.57).
  - The parity is **transient**: from step 2 the cross terms are even in R.
  - It is broken by Θ(1) init logits, by a final norm before a tied readout (the referee measured ρ → 0.077), or by
    shared q/k.
  - It survives tied embeddings when the attention-to-logits path is linear or has MLP branches. T1b's claim that tying
    always breaks it is wrong (verify.md and the referee's check).
  - With a zero-init readout the step-1 gradient is identically 0; at step 2 the two cases are indistinguishable (verify).
- **"Layer 1 aligned at step 1": contradicted.** It contradicts the theorem above under H_sym, H_ind and H_unif. A
  2-layer causal transformer (± pre-norm) measures −0.52 to −0.57 in both layers. Either the TP reference breaks one of
  those hypotheses or it has an error. Test: pair its particles antithetically (R, −R); every step-1 backward·forward
  pairing must then be exactly 0. (T1a §7 and T2 §6 gave a different, heuristic layer-0/1 story; it is withdrawn.)
- **SGD W_q/W_k at the unaligned order at steps 2–4: a small constant, not Θ(log n) and not a zero.** Three things
  combine.
  - Parity makes the score gradient's limit 0 at step 1, so under SGD the score change has a one-step window (k_S = 3,
    §2).
  - From step 2 the coefficient is first order in η. P1 (PROVED) gives
    dS̄⁽²⁾(p,q) = −3η c₀ₚ P_pq [h_q − ⟨h⟩_{P_p}], h = C Pᵀc₀.
  - The CLT part therefore dominates until n ≳ (a·η)^{−2}. T1b measured a₂ ≈ 1e-4·η in the engine's check, whose
    labels are drawn independent of the inputs, so only batch overlaps carry signal.
  
  The q·k and W_O·W_V loops are init-saturated, so this is not a product saddle. To tell the cases apart: fit two
  terms per step across widths, measure the per-step growth ratio at fixed n (constant r^k growth would mean a saddle),
  and scan the lr (the crossover width should scale as η^{−2}).
- **Adam at μ from step 1: automatic and real.** The update order is μ by scale invariance. The alignment content is A1:
  a Θ(1) score change with a *random* limit Φ(ξ), and Φ(ξ) ≠ 0 a.s. by the descent identity
  ⟨ξ, Φ(ξ)⟩ = −η√(2/π)(E‖ξκ‖_Γ + E‖ξᵀq‖_{Γ_K}) < 0.
  - Measured slope −0.09 vs SGD −0.49. Scores from two init seeds are uncorrelated even at n = 4096.
  - Hypotheses: layer 0, ε below the CLT gradient (H_ε), Gaussian-init inputs.
  - Gap (must-fix 7): the conditional LLN over columns needs a leave-one-column-out decoupling, since the keys and the
    score gradient depend on every column.
- **Depth-softmax exact zero the engine misses: PROVED** (D1, exact at every n). dl_s = α_s⟨g, v_s − h⟩ with Σ dl_s = 0.
  The query gradient dw ≡ 0 at every read whose support has (i) one source, (ii) all keys equal, or (iii) all values
  equal.

## 2. The third recurrence (T2 §2 shell + the combined activation rule)

**State.**
- Every node v of the unrolled step-k DAG carries a lower order L_v.
- Normaliser inputs also carry the upper order U_v from §3.
- Each sum-site S carries a lower coherence

  γ^L_k(S) = 1 if k ≥ k_S;  γ_I(S) (½, or 1 for same-input sums, G1) if init attainment holds;  else no bound.

**Per-primitive lower rules** (T2 §2 table; Δ = change, G = gradient, F = forward, A = accumulated change):
- **Linear.**
  - F^L(y) ≥ max(s_W + F^L(x) + κ/2, Δ^L(y)).
  - Δ^L(y) ≥ max(A^L(W)+F^L(x)+γκ, s_W+Δ^L(x)+κ/2, s_W+Δ^L_built(x)+γκ, A^L(W)+Δ^L(x)+γκ).
  - G^L(x) ≥ max(s_W+G^L(y)+κ_o/2, A^L(W)+G^L(y)+γκ_o).
  - G^L(W) ≥ G^L(y)+F^L(x)+γ·log_n P.
- **Entrywise.** Integer-slope order rule; Δ^L ≥ Δ^L(h)+ord φ′(h); G^L(h) ≥ G^L(φ)+ord φ′(h). Needs E φ′(h)² > 0
  (G5).
- **Product / gate.** Δ^L ≥ max(Δa+Fb, Fa+Δb, Δa+Δb); G^L(a) ≥ G^L(out)+F^L(b).
- **Residual.** The max of the branches, given no cancellation (NC).
- **RMSNorm / LayerNorm.** F = 0; G^L(x) ≥ G^L(y) − U(F x) (+ tangential share); Δ^L(y) ≥ Δ^L_⊥(x) − U(F x). The
  input's *upper* order enters with slope −1.
- **Attention.**
  - Scores: Δ^L(s) ≥ max(Δ^L q + F^L k + γκ_h − a, …).
  - dP: G^L(P) ≥ max(G^L(O)+F^L(V)+κ_h/2, G^L(O)+Δ^L(V)+γκ_h, …).
  - Position sums: additive in log_n T with γ_T.
- **Optimizers.**
  - SGD: U^L = λ + max_{j≤k} G^L_j.
  - Adam / sign / Lion / Muon: U^L = μ + min(0, M^L − ord ε), M^L = max_{j≤k} G^L_j.
  - A^L_k = max(A^L_{k−1}, U^L_k). Use history-max readings, not the current gradient (must-fix 9).

**Activation step k_S** (the referee's harmonised rule; it combines T1a, T1b and T2):

> k_S = max(2, j₀(S), 1 + j_src(S)), with
> - j₀(S) the first step both factors of S are nonzero (the engine's structural-zero pass, extended by D1);
> - j_src(S) the first step some gradient building S's trained factor is aligned in the limit: ρ̄ ≠ 0 (SGD), or nonzero
>   in law with no atom at 0 (scale-invariant optimizers under H_ε);
> - under H_sym every backward·forward width sum at θ₀ has zero limit. So under **SGD**, sums built from step-1 updates
>   whose gradients are such sums (attention scores, depth logits, router logits, scalar gates) have **k_S = 3** only
>   for type T (a live step-2 gradient) with a training-scale unaligned competitor: type F gives K_S ∩ [2, K] = ∅, and
>   with no competitor 2 ∈ K_S (P452 Thm 2′, refereed; this line as first written was refuted). Ordinary ΔW·x and
>   trained-gain sums built from live weight gradients have **k_S = 2**, given a nonzero leading η-coefficient;
> - under Adam / sign / Lion / Muon with ε ≪ σ (H_ε, P452 regime (a)), score and logit changes have **k_S = 2 in law**
>   (A1). At ε ≍ σ (regime (b), the engine's own ε for zero-limit sources) step 1 is in law with a continuous law and
>   sign and Adam have no atom at k = 2, 3 (P452 Thm 4, Prop 4.4); Lion keeps its atoms;
> - **mean-type sums** (LayerNorm centring, width means of preactivations, position means) need a nonzero-mean source.
>   Under a zero-mean readout every hidden preactivation mean is exactly 0 at step j₀+1 (T1a L3.10), so **k_S = 3**. That
>   it is nonzero at j₀+2 is measured, not proved;
> - **k_S = ∞** (state "not aligned", not "undetermined") under:
>   - odd networks (odd φ, no gates): LayerNorm centring and width means, every optimizer (T1a 3.11a);
>   - a test input orthogonal to the training inputs with odd φ and no trained biases: ΔW·x(test), SGD and Muon (3.11b);
>   - mean-blind bidirectional attention, i.e. frozen value inputs with Gram C, C1 = c1, and uniform init attention (T1b
>     CE1);
>   - softmax supports with one source / key / value (D1, exact);
>   - lookups with V = n^c uniform ids (exposure; reached only at k ≍ V/BT).

**(LA), weakened** (must-fix 10): for k ≥ k_S the normalised alignment is bounded away from 0 in probability. This
covers A1's random limits.

**Theorems** (T2 §3–4, with the referee's corrections):
- **Thm 1 (soundness, PROVED).** Hypotheses: exact step-1 reading (S1); (LA); no cancellation at ⊕ and accumulation (NC);
  sound per-rule lower bounds (RE); the §3 upper bounds at normaliser inputs (RE-up). Claim: L_k ≤ truth ≤ U_k at every
  fixed k. *Proof:* induction on k and topological order. Below k_S the init reading or "no bound" is sound; nonincreasing
  arguments use U; accumulation uses NC.
- **Thm 2 (no window ⇒ exact, PROVED).** Assume k_S ≤ max(2, j₀(S)) for every S, exact rules, and history-max readings.
  Then the true orders equal the aligned recurrence at every fixed k, and k* ≤ ℓ+2. No monotonicity is needed: exactness
  supplies T3's (M). It is not the operative case, because windows are generic (k_S = 3 above).
- **Lemma 3 (catch-up, PROVED, pure order theory).** On a join-semilattice, take Φ monotone, Ψ_k ≤ Φ pointwise with
  Ψ_k = Φ for k ≥ K, and U_{k+1} = U_k ⊔ Φ(U_k), L_{k+1} = L_k ⊔ Ψ_k(L_k), L_0 = U_0. If U stabilises at U_m and L at L_j
  with j ≥ K, then L_j = U_m.
  - *Proof.* (1) L_k ≤ U_k by induction. (2) L_j ≤ U_m. (3) U_k ≤ L_j by induction, since
    U_{k+1} ≤ L_j ⊔ Φ(L_j) = L_j ⊔ Ψ_j(L_j) = L_j. ∎
- **Prop 5 (max-plus path bound, PROVED).** Let x_k = x_{k−1} ⊕ A⊗x_{k−1} ⊕ b with all cycle weights ≤ 0. Then x
  stabilises for m ≥ ℓ+1, where ℓ is the longest simple path. *Proof:* ⊕_{j≤m}A^{⊗j} is constant for m ≥ ℓ, because
  removing a closed sub-walk does not lower its weight. ∎
- **Thm 4 (window + monotone ⇒ width-independent k*, PROVED).** Assume Thm 1's hypotheses plus:
  - (M): every normaliser input is inert, i.e. its lower and upper orders coincide at every step;
  - (I): lattice data with integer slopes;
  - (ST): the steady state is post-fixed.
  
  Then the third recurrence reaches the aligned fixed point by k* ≤ K + ℓ, where K = max_S k_S (not h+2: must-fix 10),
  and k* ≤ K + |V| + q·Σ_v(x̄_v − m_v) in general. The truth equals x̄ for all k ≥ k*. Every quantity in the bound is graph
  data.
- **Thms 7–9 (stalls, PROVED).** The aligned fixed point x̄ falls short of the steady state x^s iff there is a post-fixed
  point in [U_1, x^s).
  - Max-plus-linear pieces: a stall ⇒ a zero-weight cycle inside D₀ = {U_1 < x^s}, with the deficit constant along it.
    The converse holds for isolated cycles, needing Φ^T monotone and Φ^T(x^s) ≤ x^s globally (must-fix 11).
  - General integer slopes: a stall ⇒ a cycle in the x^s-active support graph on D₀.
  - **Thm 9 (no other obstruction, precise form).** Assume S1; RE, RE-up and NC; (LA) with every k_S < ∞; no window or
    (M); (I); (ST); and unit slopes along cycles (H7). If Φ^T has no zero-weight cycle in D₀, the truth equals x^s at
    every fixed k ≥ K + ℓ.

**Obstruction dynamics** (T2 §5):
- **Product saddle (PROVED, exact).** k = d ln n / ln(1 + c√(η_uη_v)) + O(1). Confirmed to 1–2% (verify).
- **Gain-1 cycle.** Growth ratio r = 1 + |λ_min(D_η^{½} Ĥ_C D_η^{½})|; with heavy ball, r solves (r−1)(r−β) = h·r.
  - Under SGD on a loss r > 1, unless the cycle carries critical positive curvature or decay (then r ≤ 1 and it is never
    attained).
  - Θ(log n): PROVED for finite-dimensional loops; OPEN for networks, which need uniform linearisation over C log n
    steps.
  - Scale-invariant optimizers (e = 0) break the cycle and escape in one step (T1a Prop 4.7).
- **θ > 1 cycles (new obstruction).** Two or more deficit factors in one term give polynomial onset: Θ(n^{d(m−2)}) for the
  symmetric m-factor saddle (PROVED for the scalar recursion, confirmed; general case OPEN).
- **Contracting fractional slope.** Never attained at any fixed k (order level, PROVED). Θ(log log n) at finite n is
  conditional on uniformly bounded constants.
- **Negative cycles / growing horizon.** They act only at t ~ n^{|w|}. "From k* on" holds at every fixed k; the
  time-uniform reading is REFUTED.
- **Window + non-inert normaliser.** It can fail at every fixed k (order-level counterexample, Thm 6: upper −½, truth −1).
  Not realised in a network: OPEN as a graph statement.

## 3. The upper bound (T3)

**Counterexamples** (true orders derived, re-implemented independently in verify.md, widths 2^6–2^12, 10 seeds):
- **Model B.** x = M u_t with a fresh Gaussian u_t each step, then RMSNorm, then a readout, under SGD.
  - True G_M orders 0, 0, 0 (measured −0.004, +0.048, −0.003).
  - The aligned reading gives 0, −½, −½: it over-reads the norm input by n^{½} and under-reads the gradient by n^{½}.
  - (The proof's step "dy independent of x₂" is replaced by an angle argument through the fresh component.)
- **Model C.** B plus a trained gain. True step-2 order +½ (measured +0.458 ± 0.017); both brackets read 0.
  - The truth sits at a mixed coherence. Model C's lower-bracket reading matches §2 and the engine (`backward_coherence`
    returns INDEPENDENT at init).
  - **So the engine's SGD peak, `peak_gradients` over the two brackets, is unsound and allows an n^{½} over-step.**
- **Model D.** At ηα = 1 the change cancels the norm input's init part.
  - Measured −0.978 at the critical lr vs −1.480 at a generic one.
  - Every γ-reading fails there; the bad set is a single point.
- **Per-sum coherence max (candidate a).** It is not attained at box vertices: a coherence entering with both signs peaks
  at γ = ¾ in the report's example.

**Theorem 1 (interval recurrence, PROVED).** Unroll k steps into a finite DAG. Carry an upper exponent u_v for every node
and a lower exponent ℓ_v for every node used with a negative slope. A max-plus rule maps

φ^box(u, ℓ) = max_j (c_j + Σ_i (a_ji⁺ u_i − a_ji⁻ ℓ_i)).

Lemma 0: if ℓ ≤ x ≤ u then φ(x) ≤ φ^box, attained at a vertex.

Sound rules (T3 §3.2):

| Rule | Bound |
|---|---|
| R1 | Triangle inequality over a fixed number of terms |
| R2 | Cauchy–Schwarz: u_S ≤ u_a + u_b + κ for every contraction (γ = 1 cap) |
| R2′ | Init matrices: ‖W₀‖_op ≤ σ(√m + √K) for **any** vector, including W₀-dependent Δx_built. So the upper bound needs no propagation share |
| R3 | Lipschitz φ. ReLU's backward change needs a conditional density hypothesis plus control of dy (must-fix 13) |
| R4 | Products, under the fourth-moment regularity (Reg) |
| R5 | RMSNorm: u_dx ≤ u_dy − max(ℓ_x, e/2); u_ΔN ≤ min(0, u_Δx − max(ℓ_x, ℓ_x′, e/2)) |
| R6 | LayerNorm: as R5, with the centred rms |
| R7 | Softmax: ‖dS‖ ≤ max p·‖dP‖, every slope ≥ 0, **no lower bound needed** |
| R8 | Means |
| R10 | Accumulation |
| R11 | Lookups (orders on the rows used) |
| R12 | Top-k: needs a density on the gap at 0, plus a switch term |
| R13 | Scans, with contraction factors |

Soundness: induction over the topological order plus a finite union bound, so the formal core is deterministic.

**Normaliser lower bounds** (T3 §4). RMSNorm needs ℓ on rms(x), LayerNorm on the centred rms. Softmax and Adam's
1/(√V+ε) need none (ε gives a floor of ord ε). Sources for ℓ:
- init attainment (G5) with strict dominance, ord Δx < ord x₀;
- a fresh Gaussian component;
- the change's own attainment (T2: this is where the bounds couple);
- scale-invariant orthogonality;
- the ε floor.

At ties (ord Δx = ord x₀, the generic μP case) the bound is PROVED for small lr multipliers, conditional (T1) off a
closed null set, and false at isolated multipliers (Model D).

**Theorem 3 (PROVED, accumulated-change / history-max form).** Assume (M): every negative-slope argument has a sound
ℓ_x(k) ≥ R(1)_x(k). Then the aligned recurrence R(1) is an upper bound.
- *Proof:* φ_v is non-increasing in negative arguments, so φ_v(R(1)_pos, ℓ_neg) ≤ R(1)_v.
- **Cor 3a.** If no negative-slope argument is reachable from a training sum (a monotone graph), R(1) is the upper bound.
- **Cor 3b (checkable from R(1) and the init forward).** (M) holds at x if:
  - (N1) x₀ is init-attained and R(1)_Δx(k) < ord x₀; or
  - (N2) x is pinned (a normaliser output, a constant, or ε-dominated); or
  - (N3) the change is attained at step k (this is T2's attainment).
- **The suggested test "aligned = unaligned at every normaliser input"** is REFUTED as stated (Model D). It is PROVED
  under the exact-γ hypothesis E (Cor 3c: no cancellation, and every contraction attains its order at some γ*).

**Optimizer bounds (PROVED, no hypothesis).**
- Adam/RMSprop: U ≤ λ by Cauchy–Schwarz over its own history; damped: λ + min(0, max_{l≤k} G_l − ord ε).
- sign / Lion: U ≤ λ.
- Muon (standard quintic): ‖U‖_op ≤ 1.2024·η at any K ≥ 1. The maximum of the iterate on (0,1] is 1.202369, and [0, 1.21]
  is invariant (confirmed).
- SGD needs a gradient ceiling; any post-fixed peak of the *interval* gradient map certifies every step (T3 Thm 4).
- Engine caveat: `_step_order` reads only the current gradient, so its per-step momentum and damped readings under-read
  when gradients fall. The accumulated change is unaffected.

## 4. T1 detail: what kind of statement holds

- **Existence of ρ̄_k.**
  - PROVED for SGD ± momentum (TP4 Master Theorem; pseudo-Lipschitz φ, fixed batch).
  - PROVED for Muon at fixed batch and fixed K: Newton–Schulz maps a rank-r update to a polynomial in two Gram matrices
    over the Frobenius norm. Needs that norm's limit > 0.
  - PROVED for Adam with ε of the gradient's size (TP4b).
  - OPEN for sign, Lion, Adam with small ε, and ReLU′. Sketch under a no-atom hypothesis (NA); NA cannot be dropped,
    since a zero-limit scalar gradient takes a random ±η step (T1a Ex. 2.4).
  - OPEN for batch or positions growing with n.
- **Polynomial dichotomy (PROVED; T1a Thm 3.1 / Cor 3.2 with the coordinate fix).** Under SGD with polynomial φ and
  polynomial ℓ′, every limit scalar is a polynomial in (η_p, β, wd, σ_p², the input coordinates, y). The data are
  parametrised by coordinates, not Gram entries, because rank-deficient batches lie on a subvariety.
  - So each ρ̄_k numerator is identically zero or nonzero off a closed null set, with finitely many zeros on each lr ray.
  - Muon: the same with analytic in place of polynomial. tanh / gelu: OPEN.
- **"For all constants" fails.**
  - ΔW·x has ρ̄ = 0 exactly at η* = 4/3 with both factors live (n^{−½} decay measured there).
  - φ = z² − 1 at one init variance kills a sum for every η.
  - A gradient dies at η = 1/q.
  - Adam has an exact momentum cancellation at η* = χ₀(1+β₁)/m₁ (it cannot occur at small η and fixed batch).
- **Small-η leading coefficients.** Explicit init-limit Gaussian expectations, positive for monotone φ by Gaussian
  interpolation (T1a §4), for:
  - ΔW·x;
  - the trained backward gain;
  - W₀·Δx_built;
  - the readout sum;
  - the RMSNorm projection, 2KΦ₁₁ + K²Φ₂₂ + Φ₀₂ + KΦ₁₃ (matches finite width to 2.5%).
  
  Thm 3.5 ("the same limit for every k ≥ j₀+1") holds only when every trained part of S has a live init-limit gradient.
  It fails for parity-killed parameters (W_Q, W_K, depth logits, gates, routers) and behind zero-init parameters
  (must-fix 1). Attention: P1 above.
- **ReLU.** The linearised change rule can be identically 0 while the true change is live, with rms ∝ |η|^{3/2}, which is
  non-analytic at 0.
- **Top-k.** With a positive limit margin the selection freezes, and the question reduces to the frozen-selection
  network. The router gradient is a backward·forward width mean, so it is zero at step 1 under H_sym; selection is
  deterministic from step 3.
- **Scans.** Linear attention and the delta rule behave like attention without centring, so CE1 cannot occur. Cumsum and
  cumprod copy their input's alignment.

## 5. Table: primitive × optimizer

k is counted in steps. (g) = generic: off a closed null set (polynomial φ). (s) = small η only. "in law" = Θ(1) with a
random limit. j₀ = first live step of the path's backward.

| Primitive / sum | SGD (± momentum) | Adam / sign / Lion (ε below grad, H_ε) | Adam ε-damped (refuted: below) | Muon |
|---|---|---|---|---|
| Linear ΔW·x | k_S = 2 (g; s for smooth φ); never under orthogonal test input + odd φ | k_S = 2 (s), needs NA existence; generic OPEN | as SGD | as SGD, analytic (g) |
| Linear trained backward gain | k_S = 2 (g/s); vector outputs need ⟨χ_u, χ⟩ ≠ 0 at init, else an O(η) constant | 2 (s) | as SGD | as SGD |
| Weight gradient, fixed P | live iff χ ∉ ker(K^{dh}∘K^x) (g) | G1/G2 entry shares | as SGD | live iff momentum live |
| Weight gradient, P = n^c | OPEN | OPEN | OPEN | OPEN (spectral spread) |
| W₀·Δx_built | 2 (g/s) | 2 (s) | as SGD | as SGD |
| Entrywise smooth monotone | inherits Δx | same | same | same |
| Entrywise ReLU | live for every η > 0 in the example; generic OPEN; linearised rule unsound | needs NA | as SGD | as SGD |
| Product / gate (live factors) | (g) | (g) OPEN | (g) | (g) |
| Product saddle (both factors small) | **Θ(log n)** (exact count) | one-step escape | Θ(log n) until the ε crossing | one-step escape |
| θ > 1 cycle | **n^{Θ(1)}** | broken | polynomial until ε | broken |
| Residual add | (g) | (g) OPEN | (g) | (g) |
| RMSNorm projection ⟨y, dy⟩ | k_S = 3 (parity at step 1), then (g/s); never at K = 0 with odd φ | 3, OPEN sketch | as SGD | as SGD |
| LayerNorm centring / width means | **k_S = 3** (zero at j₀+1 for any φ); j₀+2 measured only; **never** for odd networks | same | same | same |
| Position / batch mean, fixed P | (g) | (g) OPEN | (g) | (g) |
| Position / batch mean, P = n^c | OPEN | OPEN | OPEN | OPEN |
| Attention dP, dS | zero limit at j₀ (H_sym); aligned j₀+1 (g), O(η) coefficient (P1); **never** under mean-blindness (CE1) | the gradient is optimizer-independent at step 1 | as SGD | as SGD |
| Attention score change | **k_S = 3** (window at step 2; L2 + P1); never under CE1 | **2 in law** (A1, layer 0; deeper layers / β1 > 0 OPEN) | degree 1: inherits the SGD zero (the TP reference's n^{−½} for Adam) | 2 in law (NS quintic positive) |
| Attention value sum, fixed T | Θ(1) whenever V is | same | same | same |
| Attention value sum, T = n^c | OPEN | OPEN | OPEN | OPEN |
| Depth softmax | **exact 0 at every step** under D1 (i)–(iii); else as attention, k_S = 3 | logit change 2 in law | as SGD | 2 in law |
| Lookups | Θ(1) after a use iff exposure is bounded below: fixed V from step 2; V = n^c uniform ids **never at fixed k** | same (exposure, not scale) | same | same |
| Top-k routing | positive margin: frozen selection, reduce; μP router at init: random selection, deterministic from step 3 | same, given H_ε for the router | same | same |

The "Adam ε-damped" column ("as SGD"; the score change "inherits the SGD zero") is refuted by P452 T5 (refereed): it is
false at super-CLT ε (regime (c)), where 3 ∉ K_S (regime (e)), and for type F; damping is decided by the exact scale
of each step's window leader (Thm 1), with history-max readings (Thm 6).
| Linear attention / delta rule | as attention without CE1: zero at j₀, aligned j₀+1 (g) | in law at j₀ | as SGD | in law |
| Cumsum / cumprod | copies its input | same | same | same |
| **Graph-level k*** | k* ≤ K + ℓ with K = max k_S (Thm 4, needs (M)); exact from step 1 with no window (Thm 2) | same | same | same + Frobenius attainment |

## 6. Hypotheses that cannot be dropped (one example each)

| Hypothesis | What fails without it |
|---|---|
| H_sym | A Θ(1) init output, or a final norm before a tied readout, gives dP an O(1) step-1 part |
| H_ind | Shared q = k is coherent at init: aligned at step 1 |
| H_unif | Score multiplier n^{−½}: Θ(1) random init scores |
| H_mb (not mean-blind) | CE1 and its controls (repeated ids or a causal mask restore alignment; at η = 1 recovery is slow) |
| H_ε | Without it the regime moves (P452 Cor 1.1: the split is at lim √n ε/s); "degree 1, inherits L1's zero" was refuted (P452 T5: super-CLT in (c), 3 ∉ K_S in (e), and type F) |
| NA | Ex. 2.4: random ±η sign steps |
| Generic constants | η* = 4/3, Adam cancellation η* |
| No biases (3.11b) | A trained bias breaks the reflection |
| Monotone (M) | Thm 6 (order level) |
| (LA) uniform | CE1, depth-softmax D1 |
| Unit cycle slopes (H7) | The three-factor saddle |
| r > 1 | ηλ = 2 oscillation; decay or positive curvature |
| Normaliser lower bound | Model D; a LayerNorm input becoming a common mode |
| (Reg) for products | Spike vectors √N·e₁ |
| History-max readings | Falling gradients under momentum |

Weak or order-level only (no network instance yet): T2's window/(M) example, T3 §3.5, and the density hypotheses for
ReLU and top-k.

## 7. Formalisable in Lean 4 + Mathlib as stated

These are deterministic, pure order theory or finite algebra:
1. T3 Lemma 0 (max-plus interval arithmetic) and the per-node soundness induction, in "eventually" form.
2. The T3 R5 norm backward bound ‖dx‖ ≤ ‖dy‖/ρ and Lemma N, ‖a/‖a‖ − b/‖b‖‖ ≤ 2‖a−b‖/max(‖a‖, ‖b‖).
3. The Adam ratio bound via Cauchy–Schwarz, and the Muon quintic: positivity (discriminant −5.19 < 0) and the invariant
   interval [0, 1.21] with sup 1.2024.
4. T2 Lemma 3 (catch-up), Prop 5 (max-plus path bound), Thms 7–8 (stall ⇒ zero-weight cycle / active-support cycle),
   and the exact product-saddle invariant.
5. D1 (depth-softmax / attention structural zero) and the core of L1: a deterministic limit of an odd functional of a
   symmetric variable is 0.
6. P1 for a general Gram (finite algebra), and CE1's conditional-mean step (Gaussian conditioning).

Not cleanly formalisable yet: the existence parts (the Master Theorem is not in Mathlib), the polynomial dichotomy (needs
TP), A1's conditional LLN, and the Θ(log n) network statements.

## 8. Recommended engine changes (theory-backed, not implemented here)

1. **Replace the aligned upper reading by the interval recurrence** (§3), and use it in `peak_gradients`. The current
   two-bracket peak is unsound (Model C, an n^{½} over-step). Where Cor 3b's (N1)/(N2) hold at every normaliser input,
   the aligned reading stays and is now *certified*; elsewhere state the normaliser-input lower-bound premise.
2. **History-max per-step readings** under momentum and damped Adam (`_step_order`).
3. **The D1 structural-zero rule** in the onset pass: a softmax group with one source, one distinct key or one distinct
   value gives its logits a zero gradient. This fixes the missed fuzz-34 zero.
4. **The k_S rule** in the recurrence, replacing "aligned from step 2":
   - SGD score / depth-logit / router / gate changes and mean-type sums: 3;
   - scale-invariant optimizers: 2;
   - law symmetries: ∞, stated as "not aligned".
   
   Then state "attained by step K + ℓ (Thm 4)" in place of "attainment step undetermined" on models satisfying (M),
   (I), (ST) and H7 with no zero-weight cycle in D₀; keep a stated Θ(log n) or polynomial onset where such a cycle
   exists.
5. **Jet certificate for (LA)** (T1a §11.1): per sum, the first nonzero coefficient of the TP-limit η-jet at η = 0
   certifies alignment at that step. It is generic for polynomial φ, small-η otherwise. A jet that is zero to all orders
   flags a symmetry-killed sum.

## 9. Most valuable next result

**An extended Master Theorem for the scale-invariant maps** (sign / Adam with ε → 0 / ReLU′) under no-atom (NA) and
nondegeneracy hypotheses, giving limits in law, together with A1's leave-one-out decoupling. This one result turns every
"(s)" and "OPEN, needs NA" cell for Adam/sign/Lion into a theorem, and it is what (LA) needs for the optimizer the engine
most often meets.

Second: realise T2 Thm 6 (window + non-inert normaliser) as an actual network graph, or prove (M) holds on the engine's
130 models via Cor 3b. That decides whether Thm 4 covers the shipped zoo.

Third: the "symmetry or generic" conjecture (T1a §11.3): if ρ̄ ≡ 0 in all constants, a law-preserving involution forces
it. This would make k_S = ∞ decidable from the graph.
