# P479 — G5: the sharp width region for transposes beyond bounded Stein ratios (Opus)

Convention II throughout (A_m^fwd = n_{d(m)}^{-1/2} W_m, A_m^bwd = n_{c(m)}^{-1/2} W_mᵀ), ν = min_c n_c,
γ_k = √(n_{i_k}/n_{o_k}) with i_k = o_in(k), o_k = o_out(k). D_R := {n : max_T M_T(n) ≤ R} (the Dyck region; trees as in
P449d2-neon §1.4). "w.h.p. on a set 𝒩 of profiles" means: for every s there is K with failure probability ≤ K ν^{-s} for
all n ∈ 𝒩. A usage graph is **simple** if every matrix is used at most once in each orientation (so at most twice: a
*first use* t and possibly one opposite *return* k, written t = t(k)). One forward plus one backward (backprop) pass of a
network with untied weights is simple; multi-step training is not.

## Final status (after round 8, matching the referee's consolidated status)

**Settled** (moment-free programs, Borel gates and tests):
- ∪_R D_R is exactly the region of uniform every-order tracking with tight centres:
  - for simple usage graphs (Theorem 1, Cor 1.1);
  - for arbitrary reuse (Theorem 1R), including two-step SGD with a fixed input (Lemma Z) and condition-(U) zero pivots
    (Corollary S).
  - Quantitatively, tracking holds whenever Λ and 1/π are ν^{o(1)} (Theorem 1′; with reuse π includes λ_min(Σ_B)).
- Beyond D_R:
  - polynomial gates: tracking iff log(1+M_T) = o(log ν), where every ν_T is a fixed power of ν (Theorem 1′,
    Lemma 2(2′)(a), Theorems 2, 2b, 2c);
  - Borel gates: the boundary is bracketed by iterated logarithms of the evaluation widths (Theorem 4 against
    Corollary (ii));
  - every proposed normaliser is refuted: the prompt's global ν, n_{o_k} (Conjecture 2.3), and ν_T for Borel gates.
- Feedback: D_R is necessary (A19) but not sufficient for the Borel feedback class (CE 7.6, A20). It is sufficient for
  θ-smooth feedback with exact zero-pivot reconstruction (Theorem 3). Row channels make edges necessary (Prop 4), and
  Cor 4.2 gives the dichotomy.

**Open:**
- non-structural zero pivots failing (U);
- polynomial gates: sufficiency with the local ν_T, and necessity for trees with unbounded inner subtrees;
- Borel gates: matching the iterated-logarithm bounds (Conjecture 2.3‴);
- PL gates with PL tests;
- the information-pattern iff (Conjecture 4.3);
- A17's invariant for general reuse.

## Verdicts

| # | Statement | Verdict |
|---|---|---|
| T1 | Borel moment-free every-order tracking on D_R, uniformly, **simple usage graphs** (Theorem 1) | **PROVED** (referee fixes (a)–(d) applied) |
| T1 | Consequence: ∪_R D_R is exactly the region of uniform every-order tracking with tight centres, simple graphs | **PROVED** (Theorem 1 + 7.1-Nec(2)) |
| T1 | **Dual-hat oscillation lemma** (Lemma 2*), any reuse, any block prefix, zero pivots substituted in row form | **PROVED** (§1.7) |
| T1 | Population half of Theorem 1 for arbitrary reuse: bounded coefficients and uniform nondegeneracy on D_R (Corollary 2*(1),(2), no zero pivots) | **PROVED** |
| T1 | Lemma 0\* (new): exact finite-width Yang/hat form, with exact empirical causality of the dual coefficients; handles interleaving | **PROVED** (round 5) |
| T1 | Lemma 0\*\* (exact dual representation Ŷ = L̂^{-T}ε̂, adapted coefficients); Lemma 2*Σ (smooth dependence on the source covariance) | **PROVED** (round 6) |
| T1 | **Theorem 1R**: Theorem 1 (and 1′, with π including λ_min(Σ_B)) with arbitrary reuse; structural zero pivots (Lemma Z) and condition-(U) zero pivots allowed | **Proof completed in round 7** (generalized claim (R^R_gen) for combined dual objects, population constancy, recombined κ̂ errors at B° steps); not yet refereed |
| T1 | Missing estimate (i), the CM coupling | **RESOLVED** (exact kernel matching against the hybrid law) |
| T1 | Lemma S (pivot version) and Corollary S (unread members, condition (U)) | **PROVED** |
| T1 | Lemma Z: structural zero pivots (same input re-applied, e.g. two-step SGD with fixed input) reduce to programs without them, on a larger Dyck region | **PROVED** |
| T1 | Quantitative zero-pivot bound for non-structural zero pivots failing (U) | **OPEN**. Obstruction: the coordinate-weight method cannot see κ_u = Σcκ_a; no population counterexample is possible |
| T2 | Prompt conjecture: global ν, polynomial margin | **REFUTED** (§2.1) |
| T2 | Theorem 2: converse at the closing class (inner subtrees bounded) | **PROVED** |
| T2 | Lemma A15-fix: a primitive balanced block on a read path is a valid refocusing tree (A15's outstanding fix) | **PROVED** (round 5); Theorem 2 now rests on a complete chain |
| T2 | Theorem 2b: converse at a downstream class (clean path) | **PROVED** |
| T2 | Lemma 2c: inner fluctuation floor Var(d̂_k) ≥ 2M_T²/n_c, and Theorem 2c: inner-class converse | **PROVED** |
| T2 | Conjectures 2.3 (n_{o_k}) and 2.3′ (ν_T, Borel class) | **REFUTED** (referee counterexamples) |
| T2 | Theorem 4 (margin version, evaluation widths E_j, one-sided window bounds) | **PROVED** |
| T2 | Borel half of Conjecture 2.3″ (normaliser ν_T) | **REFUTED** (referee: windows are evaluated in wide classes) |
| T2 | Theorem 1′ (explicit bound ν^{-κ}(Λ/π)^c off Kν^{-s}, on profiles with J₀ ≤ √ν/2): quantitative Theorem 1. Tracking if max M_T and 1/(pivot floor) are ν^{o(1)}, Borel gates and tests, simple graphs | **PROVED** |
| T2 | Lemma 2(2′): pivot floors. Polynomial gates: π ≥ c. Borel gates: tower bound | **PROVED** |
| T2 | Polynomial gates (Borel tests): tracking iff log(1+M_T) = o(log ν) | **PROVED** where ν_T ≍ ν^{Θ(1)} and the hypotheses of Theorems 2/2b/2c hold. In general OPEN (sufficiency with the local ν_T) |
| T2 | Borel class: necessity at M_T² ≳ 2q* log^{(j)} E_j (Theorem 4); sufficiency at Λ ≤ (log^{(K)} ν)^b (Corollary (ii)) | **PROVED** (both); matching them is **OPEN** (Conjecture 2.3‴) |
| T2 | PL gates with PL tests: iff with log(1+M_T) = o(log ν_T) | **OPEN**. Necessity via polynomial witnesses; sufficiency only through the Borel tower. Obstruction: rare PL pivots break leverage and D̂ accuracy |
| T3 | Sufficiency of D_R for the Borel feedback class (standing hypotheses) | **REFUTED** (CE 7.6, A20 lie in D_R) |
| T3 | Theorem 3: θ-smooth feedback on simple graphs | **PROVED** (round-3 fixes: locally uniform gate bounds with a joint induction; ε′ via ω_ℓ⁻¹) |
| T3 | A17's link-tree/head invariant | **OPEN**; on simple graphs Theorem 3 implies A17's tightness when (F3′) holds |
| T4 | Proposition 4 (row channel ⇒ necessary edge) | **PROVED** (round-3 fixes: subsequence ratio ≥ 4; class allows exactly reconstructed zero pivots) |
| T4 | Corollary 4.2: a necessary edge inside D_R requires a failure of (F1), (F2) or (F3′) | **PROVED** (simple graphs) |
| T4 | Exact iff for information patterns | **OPEN** (Conjecture 4.3) |

Numerical sanity check (scratch, Example Y with Borel indicator gates φ₂ = sign, φ₃ = 1{u>0}, φ₄ = 1{u>0.3}, 40 seeds):
Ave_d(g⁴) = 0.148 ± 0.128, 0.183 ± 0.126, 0.164 ± 0.077, 0.180 ± 0.077 at (n_c, n_d) = (2000, 20), (9000, 20), (9000, 60),
(16000, 40), against the moving centre 0.164 (γ₄ = 10…21). The spread scales like n_d^{-1/2} and does not depend on γ₄,
as Theorem 1 predicts.

---

## 1. T1 — Borel moment-free sufficiency on the Dyck region

### 1.1 Setting, exact finite-width law, moving centre

Moment-free program on a simple usage graph; gates φ_k : ℝ^{in(k)} → ℝ jointly Borel with |φ_k(z)| ≤ A(1+‖z‖)^{p_φ}.
For each class o let 𝒮_o be the steps writing into o (o_s = o); a class-o row is z = (z_s)_{s∈𝒮_o}. F_{k} is the σ-field
of all G-vars and auxiliary Gaussians up to step k.

**Lemma 0 (exact conditional law; §7.1 resampling, specialised).** Conditionally on F_{k−1}:
- first use k: g^k = √q̂_k ξ_k, q̂_k := Ave_{i_k}(x_k²);
- return k with first use t: g^k = d̂_k x_t + √q̂_k (I − P_k) ξ_k, with x_t ∈ ℝ^{n_{o_k}} the input of t,
  d̂_k = γ_k b̂_k / D̂_k, b̂_k := Ave_{i_k}(g^t x_k), D̂_k := Ave_{o_k}(x_t²), q̂_k := Ave_{i_k}(x_k²), P_k = x_t x_tᵀ/‖x_t‖²;

where ξ_k ~ N(0, I_{n_{o_k}}) is independent of F_{k−1}.

*Proof.* For a first use W is independent of F_{k−1}. For a return let V := W^{τ_k} (n_{o_k} × n_{i_k}, iid N(0,1)); the
only information about W in F_{k−1} is Vᵀx_t = √n_{o_k} g^t. Gaussian conditioning gives V = x_t(√n_{o_k} g^t)ᵀ/‖x_t‖² +
(I−P_k)V′ with V′ an independent copy, so g^k = n_{i_k}^{-1/2} V x_k = √(n_{o_k}/n_{i_k}) n_{i_k} b̂_k/(n_{o_k} D̂_k) x_t +
n_{i_k}^{-1/2}(I−P_k)V′x_k, which is the display (the referee of P449d2 recomputed this coefficient). □

**Moving centre.** μ = μ^{γ(n)} is the Convention II regression recursion at the exact ratios of n (realLimit^II of
Theorem 7.1), which on a simple graph reads, class by class with N_s iid N(0,1):
Z^s = √q_s N_s (first use), Z^s = d_s X_{t(s)} + √q_s N_s (return), q_s = E X_s², D_s := q_{t(s)},
d_s = γ_s E[Z^{t(s)} X_s]/D_s.

**Zero pivots.** If q_s = 0 then X_s = 0 μ-a.s.; the class-o law of the positive coordinates has the everywhere positive
density Π_u φ_{q_u}(z_u − d_u x_{t(u)}(z)), so φ_s = 0 Lebesgue-a.e., and at finite width each row of the positive
coordinates is absolutely continuous on the event that all earlier q̂, D̂ are positive and P_ii < 1 (Lemma 0: conditional
row law N(m̂_i, q̂(1 − P_ii))). Hence x_{s,i} = 0 for all rows outside an event that the induction below shows to be
O(ν^{-s}). Delete such steps (replace g^s by 0). Deleting reads only removes trees, so D_R can only grow. From now on every
q_s > 0.

### 1.2 Path weights and the tree identity

For a return s put M̄_s := Σ_{T∈𝒯(s)} M_T(n), 𝒯(s) the refocusing trees for (s, t(s)) (M̄_s = 0 if there is none).
For a class-o first use t and class-o steps v define the **path weight**
S_t(v) := 1{v = t} + Σ Π_{l=1}^{L} M̄_{s_l},
summed over chains of returns s_1 < … < s_L = v in 𝒮_o with t ∈ in(t(s_1)) and s_{l−1} ∈ in(t(s_l)). For a weight vector
w = (w_v) put S_t(w) := Σ_v w_v S_t(v). Two identities follow from the definition:

(1.1) S_t(k) = M̄_k Σ_{v∈in(t(k))} S_t(v) for every return k ≠ t;  S_t(v) = 0 for first uses v ≠ t.

**Lemma 1 (tree identity).** For every return k with first use t: γ_k Σ_{v∈in(k)} S_t(v) = M̄_k.

*Proof.* On a simple graph Õ(s) ∩ supp_h(s) ⊂ {t(s)}, so the branch rule of P449d2 §1.4 reads node(s, t(s), T₁, T₂)
with T₁ a refocusing tree for (s, t(s)) and T₂ a derivation tree witnessing t ∈ supp_h(t(s)). Unfolding T₂ along its last
node gives a bijection between derivation trees witnessing t ∈ supp_h(k) and pairs (chain s_1, …, s_L with s_L ∈ in(k)
or L = 0 with t ∈ in(k); a choice T_l ∈ 𝒯(s_l) for each l). Its γ-weight is Π_{Nodes(T₀)} γ = Π_l γ_{s_l}
Π_{Nodes(T_{l,0})} γ = Π_l M_{T_l}. Multiplying by γ_k and summing gives Σ_{T∈𝒯(k)} M_T. □

On D_R: M̄_s ≤ N_𝒯 R and S_t(v) ≤ C(R) (N_𝒯 = the number of trees, a graph constant).

### 1.3 The population: oscillation propagation, bounded coefficients, nondegeneracy

A function G on class-o rows has **(B,p)-weights w** if |G(z)| ≤ B(1+‖z‖)^p and |G(z) − G(z′)| ≤ B w_v(1+‖z‖+‖z′‖)^p
whenever z, z′ differ only in coordinate v. A gate x_k has (A, p_φ)-weights 2·1_{in(k)}.

**Lemma 2.** There are constants C = C(R, program) such that on D_R:
1. |d_s| ≤ C M̄_s for every return s;
2. q_max ≥ q_s ≥ q_min > 0 for every step s;
3. for every class-o first use t and every G with (B,p)-weights w: |E_μ[Z^t G(Z)]| ≤ C B S_t(w), and
   G_t := E_μ[G | Z_{≤t}] has t-oscillation ≤ C B S_t(w) (with a degree p′ = p′(p)).

*Proof.* Induction over the steps in program order; at step s, (3) is used in class i_s for functions of coordinates < s,
which involves only d_u, q_u with u < s.

*Backward kernels.* For H on (z_{<u}, z_u) put Q_uH(z_{<u}) := E H(z_{<u}, d_u x_{t(u)}(z_{<u}) + √q_u N) (d_u = 0 for
first uses). Then E[G | Z_{≤t}] = Q_{u_1}⋯Q_{u_J}G over the class-o steps u_1 < … < u_J after t.

*Step estimate.* If H has (B,p)-weights w, then Q_uH has weights w′ with
w′_v ≤ C(w_v + |d_u| w_u 1{v ∈ in(t(u))}) (v < u). Indeed, with m = d_u x_{t(u)}(z), m′ = d_u x_{t(u)}(z′), σ = √q_u:
Q_uH(z) − Q_uH(z′) = E[H(z, m+σN) − H(z′, m+σN)] + E[H(z′, m+σN) − H(z′, m′+σN)]. The first term is
≤ B w_v E(1+‖z‖+‖z′‖+2|m+σN|)^p. For the second, with h(y) = H(z′, y),
d/dτ E h(m_τ + σN) = ((m − m′)/σ) E[(h(m_τ+σN) − h(m_τ)) N], so it is ≤ B w_u |m − m′| σ^{-1} E[(1+…+|N|)^p |N|], and
|m − m′| ≤ |d_u| 2A(1+‖z‖+‖z′‖)^{p_φ} vanishes unless v ∈ in(t(u)). Polynomial factors merge into a new degree.

*Propagation.* Iterating from u_J down to the step after t, the t-weight of G_t is
≤ C Σ_v w_v Σ_{chains} Π |d_{s_l}|, the chains being exactly those defining S_t(v). With (1) for earlier returns this is
≤ C S_t(w) (this includes w_t, S_t(t) = 1). Then
E[Z^t G] = √q_t E[N_t (G_t(Z_{<t}, √q_t N_t) − G_t(Z_{<t}, 0))] ≤ C B S_t(w), proving (3).

*(1).* d_s = γ_s E[Z^{t(s)} X_s]/q_{t(s)} and X_s has weights 2·1_{in(s)}, so |d_s| ≤ C γ_s Σ_{v∈in(s)} S_{t(s)}(v) /
q_min = C M̄_s by Lemma 1 (q_min from (2) at earlier steps).

*(2).* Upper bound: all moments of the rows are bounded by induction since d, q are bounded. Lower bound: suppose
inf_{D_R} q_s = 0 for a first such s. Pick n_j ∈ D_R with q_s(n_j) → 0 and (passing to a subsequence) all (d_u, q_u)_{u<s}
convergent, with limits q_u^∞ ≥ q_min > 0. The class-i_s densities p_j(z) = Π_u φ_{q_u}(z_u − d_u x_{t(u)}(z)) converge
pointwise to a density p^∞ > 0, hence in L¹ (Scheffé); polynomial moments are uniformly bounded, so
q_s(n_j) = E_{p_j} X_s² → E_{p^∞} X_s². Since p^∞ and p_j are positive everywhere, E_{p^∞} X_s² = 0 would force φ_s = 0
Lebesgue-a.e., i.e. q_s ≡ 0, contradicting the deletion of zero pivots. □

*Dependence of the constants (fix (a)).* q_min comes from a non-constructive compactness argument over the bounded
parameter set {(d_u, q_u)(n) : n ∈ D_R}. It therefore depends on the gates themselves, not only on A, p_φ, R and the graph.
All constants below depend on (R, program, gates) through q_min, D_min, q_max and the polynomial bounds.

Lemma 2(3) is the cancellation estimate P454 asked for: it involves only polynomial bounds of the gates, never moduli of
continuity, because every perturbation of a Borel gate output enters a later row as a Stein shift that is integrated
against that row's own fresh Gaussian. A polynomial approximation of the gates is never made.

### 1.4 Quantitative fluctuation lemma

**Lemma 3.** Let P be an orthogonal projection on ℝⁿ of rank ≤ 1 with max_i P_ii ≤ ½, D = diag(1 − P_ii),
T = D^{-1/2}(I − P)ξ, ξ ~ N(0, I_n). Let f_i(y; λ), λ ∈ [0,1]^{p₀}, be jointly Borel and, for each y, C^{p₀} in λ (fix
(c): the mixed partials ∂^α_λ, α ∈ {0,1}^{p₀}, exist and are continuous, so the iterated fundamental theorem of calculus in
(i) applies), with envelope E_i(y) := Σ_α sup_λ |∂^α f_i(y;λ)| with (1/n)Σ_i E E_i(Z)^q ≤ M (q ≥ 4). Then for η > 0,
L ≥ 1, r ∈ ℕ:
P(sup_λ |(1/n)Σ_i (f_i(T_i;λ) − E f_i(Z;λ))| ≥ η) ≤ C_{p₀,r} (L²/(nη²))^r + C_{p₀} M/(nη² L^{q−2}).

*Proof.* (i) For φ ∈ C^{p₀}-mixed on the unit cube, sup|φ| ≤ Σ_α ∫|∂^α φ| (iterate |φ(x)| ≤ ∫₀¹|φ| + ∫₀¹|φ′| in each
coordinate). (ii) Split f = f^≤ + f^> with f_i^≤ := 1{E_i(y) ≤ L} f_i; the indicator does not depend on λ, so
|∂^α f^≤| ≤ L. (iii) For fixed α, λ, Lemma II.2(2) of P449b2-neon (refereed) with M = L gives a sub-Gaussian tail
2exp(−nt²/(16L²)) for X_α(λ) := Ave_i(∂^α f_i^≤(T_i;λ) − E ∂^α f_i^≤(Z;λ)), hence E|X_α(λ)|^{2r} ≤ C_r(L²/n)^r; by (i),
Jensen and Fubini, E sup_λ |X^≤|^{2r} ≤ C Σ_α ∫ E|X_α|^{2r} dλ ≤ C(L²/n)^r; Markov. (iv) For the tail part, the
Hermite–Mehler variance bound of P449d2-neon CE 7.7 Step 1 (refereed; trivial for P = 0) gives
E|X^>_α(λ)|² ≤ (3/n) Ave_i E[E_i(Z)² 1{E_i > L}] ≤ 3M/(n L^{q−2}); by (i), E sup|X^>|² ≤ C M/(n L^{q−2}); Chebyshev. □

**Application.** With n = n_o, η = ½ ε ρ_o, ρ_o := √(ν/n_o), L = ν^{1/4}, r = 2s, q = 4s+4, the bound is
≤ C ε^{-4s} ν^{-s} + C M ε^{-2} ν^{-s}: **every order in ν, whatever n_o is** (n_o may be exponential in ν). This is the
only place where a fluctuation is controlled, and it is controlled at the CLT scale of the class being averaged.

### 1.5 Theorem 1 and its proof

**Theorem 1.** Let the program be moment-free on a simple usage graph with Borel polynomially bounded gates, R ≥ 1.
For every class c, every Borel polynomially bounded test f and every ε > 0:
P_n(|Ave_c f(u_i) − E_{μ^{γ(n)}} f| ≥ ε) ≤ K(ε, s) ν^{-s} for all n ∈ D_R and all s.
In addition the moving-centre coefficients are bounded on D_R (Lemma 2), every Stein coefficient satisfies
|d̂_k − d_k| ≤ ε(M̄_k + √(ν/n_{o_k})) w.h.p., and tracking is a.s. under every coupling with one draw per profile on
D_R ∩ {n_b ≤ ν^D ∀b} for every D (Borel–Cantelli exactly as in Thm 7.1(3)).

A **family** is G_n(z;λ), λ in a fixed box of ℝ^{p₀}, jointly Borel, C^{p₀} in λ, with all mixed λ-partials ∂^α
bounded by B(1+‖z‖)^p uniformly in n, λ, and with (B,p)-weights w_n for G_n(·;λ) uniform in λ. Families may depend on n,
and in the proof they also depend on ε (the radius r₀ = ε(M̄_k + ρ_o) below). **Quantifier order (fix (b)):** each claim
reads "for every ε > 0, every family with given (B, p, p₀) (possibly depending on n and ε), and every s, there is
K = K(ε, B, p, p₀, s; R, program, gates) with failure probability ≤ K ν^{-s} for all n ∈ D_R". The induction is finite: a
given test generates a finite tree of derived families. We prove by induction on k the statement H_k:

- (A_k) for every family on any class reading coordinates ≤ k: sup_λ |Ave_o G_n(u_i;λ) − E_μ G_n(Z;λ)| ≤ ε;
- (R_k) for every such family on class o and every class-o first use t ≤ k:
  sup_λ |Ave_o(g^t_i G_n(u_i;λ)) − E_μ[Z^t G_n(Z;λ)]| ≤ ε (S_t(w_n) + ρ_o) (the weights are required to hold for every
  ∂^α_λ G_n as well; every derived family in the proof satisfies this, since parameters enter only through K_G);
- (C_k) for every return s ≤ k: |d̂_s − d_s| ≤ ε(M̄_s + ρ_{o_s}); for every s ≤ k: |q̂_s − q_s| ≤ ε, |D̂_s − D_s| ≤ ε.

H_0 is empty. Assume H_{k−1}.

**Step 1: (C) at k.** q̂_k = Ave_{i_k}(x_k²) and D̂_k = Ave_{o_k}(x_t²) are covered by (A_{k−1}). By (R_{k−1}) with
G = x_k (weights 2·1_{in(k)}) and Lemma 1, |b̂_k − b_k| ≤ ε(2Σ_{v∈in(k)} S_t(v) + ρ_{i_k}) = ε(2M̄_k/γ_k + ρ_{i_k}),
b_k := E[Z^t X_k]. Since γ_k ρ_{i_k} = ρ_{o_k} and |γ_k b_k| = |d_k| D_k ≤ C M̄_k,
|d̂_k − d_k| ≤ γ_k|b̂_k − b_k|/D̂_k + |γ_k b_k| |D̂_k − D_k|/(D_k D̂_k) ≤ Cε(M̄_k + ρ_{o_k}) on {|D̂_k − D_k| ≤ D_min/2}.

**Step 2: (A_k), (R_k) for o = o_k** (other classes are unchanged). Work on the good event 𝒢: q̂_k ≥ q_min/2,
D̂_k ≥ D_min/2, Ave_{o}(x_t⁴) ≤ M₄, |d̂_k| ≤ C, max_i P_ii ≤ J₀ n_o^{-1/2} ≤ ½ (P449d2 Lemma 1.1(3)), and
Ave_o(1+‖u_i‖)^{p″} ≤ C for the finitely many degrees used; 𝒢 holds w.h.p. by H_{k−1} and Step 1. Write
K_G(z_{<k}; m, σ; λ) := E G(z_{<k}, m + σN; λ), m̂_i := d̂_k x_{t′,i}, m_i := d_k x_{t′,i} (t′ = t(k); m̂ = m = 0 for
a first use), σ̂_i := √q̂_k √(1 − P_ii), σ := √q_k, so that Q_kG(z_{<k}) = K_G(z_{<k}; d_k x_{t′}(z), σ). Telescoping one step:

Ave_o F(u_i) − E_μ F = Fluct + Coef + [Ave_o Q_kF − E_μ Q_kF],
Fluct := Ave_i[F(u_i^{<k}, g^k_i) − K_F(u_i^{<k}; m̂_i, σ̂_i)], Coef := Ave_i[K_F(·; m̂_i, σ̂_i) − K_F(·; m_i, σ)].

Conditionally on F_{k−1}, g^k_i = m̂_i + σ̂_i T_i with T as in Lemma 3 (Lemma 0), so **Fluct ≤ ½ερ_o w.h.p.** by Lemma 3
applied to f_i(y;λ) = F(u_i^{<k}, m̂_i + σ̂_i y; λ), whose envelope moments are bounded on 𝒢.

*(A_k).* F = G. Lemma II.1 of P449b2-neon (K_f Lipschitz in (m, σ) with polynomial constants for σ in a compact subset of
(0,∞)) gives |Coef| ≤ C Ave_i[(1+‖u_i‖)^{p″}(|d̂_k − d_k||x_{t′,i}| + |√q̂_k − √q_k| + P_ii)] ≤ Cε, using
Ave_i(poly·P_ii) ≤ Ave_i(poly·x_{t′,i}²)/(n_o D̂_k) = O(n_o^{-1}). The last bracket is ≤ ε by (A_{k−1}) for the family
Q_kG. So (A_k) holds.

*(R_k), case t < k.* F = z_t G and, because z_t is a past coordinate, K_F = z_t K_G and Q_kF = z_t Q_kG.

- Last bracket: ≤ ε(S_t(w(Q_kG)) + ρ_o) by (R_{k−1}). By the step estimate, w_v(Q_kG) ≤ C(w_v + |d_k| w_k 1{v∈in(t′)}),
  so with |d_k| ≤ CM̄_k and (1.1), S_t(w(Q_kG)) ≤ C(S_t(w∖k) + w_k M̄_k Σ_{v∈in(t′)} S_t(v)) = C S_t(w).
- Coef. Put H(z; a, b; λ) := K_G(z; a x_{t′}(z), b; λ). The P_ii part of σ̂_i costs O(n_o^{-1}) ≤ ερ_o as above. The rest is
  Ave_i[g^t_i(H(u_i; d̂_k, √q̂_k) − H(u_i; d_k, σ))] = ∫₀¹ [(d̂_k − d_k) A_1(τ) + (√q̂_k − σ) A_2(τ)] dτ,
  A_j(τ) := Ave_i[g^t_i ∂_jH(u_i; a_τ, b_τ)], (a_τ, b_τ) on the segment. Parametrise a_τ = d_k + ϱ r₀ with
  r₀ := ε(M̄_k + ρ_o), ϱ ∈ [−1, 1] (on the event of (C_k)), and b in [σ_min/2, 2σ_max]; then ∂_aH, ∂_bH are families
  reading coordinates ≤ k−1, and (R_{k−1}) plus Lemma 2(3) give |A_j| ≤ C S_t(w(∂_jH)) + ερ_o uniformly.
  Weights: ∂_aH = x_{t′} ∂_mK_G(·; a x_{t′}, b), and |∂_mK_G| ≤ C w_k, |∂²_mK_G| ≤ C w_k, |∂_mK_{G(z)−G(z′)}| ≤ C w_v
  (write ∂_mK_G = σ^{-1}E[(G(m+σN) − G(m))N], similarly for ∂²_m with N² − 1). Hence
  w_v(∂_aH) ≤ C(w_k(1+|a|)1{v∈in(t′)} + w_v) and w_v(∂_bH) ≤ C(w_v + |a| w_k 1{v∈in(t′)}). With |a| ≤ C(M̄_k + ρ_o),
  (1.1), M̄_k ≤ C and ρ_o ≤ 1:
  |d̂_k − d_k| · C S_t(w(∂_aH)) ≤ Cε(M̄_k + ρ_o)(w_k Σ_{v∈in(t′)}S_t(v) + S_t(w)) ≤ Cε(w_k S_t(k) + S_t(w) + ρ_o),
  |√q̂_k − σ| · C S_t(w(∂_bH)) ≤ Cε(S_t(w) + (M̄_k + ρ_o) w_k Σ_{v∈in(t′)} S_t(v)) ≤ Cε(S_t(w) + ρ_o).
  So |Coef| ≤ Cε(S_t(w) + ρ_o). A first use k is the same with a ≡ 0.

*(R_k), case t = k (a first use).* Here g^k = √q̂_k ξ_k with no projection. Q_kF(z_{<k}) = K′_q(z_{<k}) :=
E[√q N G(z_{<k}, √q N)] at q = q_k; |K′_q| ≤ C w_k(1+‖z‖)^{p″} because K′_q = √q E[N(G(√qN) − G(0))], and |∂_qK′_q| ≤ C w_k
by the same centring (∫ y ∂_qφ_q(y)dy = 0). Fluct ≤ ½ερ_o by Lemma 3 (P = 0); |Coef| ≤ |q̂_k − q_k| C w_k ≤ Cε w_k; and
Ave_o K′ − E_μ K′ ≤ ε w_k by (A_{k−1}) applied to K′/w_k. Since S_k(w) = w_k (paths from k only reach later steps), this
is (R_k).

H_K with the family {f} is Theorem 1. The constants depend on R, the graph and the gates, the gates entering through q_min
(fix (a)). □

### 1.6 Remarks

- **What was missing in P454.** The forest proofs expanded moments of polynomial bodies; a Borel body has no expansion, and
  a polynomial approximation error at a return is multiplied by one unbounded γ. Here the expansion is replaced by the
  oscillation weights of conditional expectations (Lemma 2), whose path sums are refocusing monomials (Lemma 1), and the
  fluctuations are handled at the CLT scale of the averaging class with the floor ρ_o = √(ν/n_o) (Lemma 3), which is
  exactly what the identity γ_k ρ_{i_k} = ρ_{o_k} can absorb. Relative accuracy (the bound ε M̄_k, not ε) is propagated for
  the Stein coefficients; absolute accuracy would fail at the first small M̄.
- Theorem 1 contains Example Y (CE 7.7) at every order and uniformly, the forward-bridged A^bwd B^fwd A^fwd of P449d2 §1.4,
  and the referee's 3-class M_T ≡ 1 example.
- **Corollary 1.1 (fix (d)).** On simple usage graphs, ∪_R D_R is exactly the region of uniform every-order tracking with
  tight centres. Let 𝒩 be a set of profiles with ν → ∞ on which every Borel moment-free program tracks uniformly at every
  order and every polynomial test has a bounded moving centre. Then 𝒩 ⊂ D_R for some R. Proof: if some M_T is unbounded
  on 𝒩, Thm 7.1-Nec(2) gives E X_n ≥ M_T and P(|X_n| ≥ ½M_T) ≥ c for the linear witness X_n = Ave(u_k), so either the
  centre of u_k is unbounded or u_k fails to track. Conversely Theorem 1 gives uniform tracking on D_R, and Lemma 2 gives
  bounded centres. Tracking without tight centres extends beyond ∪_R D_R (S14, A18, §2).
- No Nelson hypercontractivity is used.

### 1.7 Arbitrary reuse: the dual-hat oscillation lemma (PROVED) and what remains (OPEN)

**Setting.** Moment-free program, any reuse, at one profile n (population, ratio γ(n)). Fix a class o. A *block* B is the
set of uses of one matrix in one orientation whose outputs lie in o. Its retained (positive-pivot) members P_B have hats
Ẑ_{P_B} ~ N(0, Σ_B), Σ_B = (E X_a X_{a′})_{a,a′∈P_B} ≻ 0 (inputs in class i_B), and different blocks are independent.
A zero pivot u ∈ B ∖ P_B satisfies X_u = Σ_a c_{u,a} X_a a.e. The coefficients are ratio-independent (moment-free
rigidity, P449d2 Prop 7.1-MF / `vardim_null_ratio_invariance`), and Ẑ^u := Σ_a c_{u,a} Ẑ^a.

**Yang form (exact for Borel gates).** Every class-o step s (retained or not) has Z^s = Ẑ^s + Ż^s with
Ż^s = γ_s Σ_{t∈P(B′_{<s})} κ_{s,t} X_t(Z) and κ_{s,·} := Σ_{B′_{<s}}^{-1} E[Ẑ_{B′_{<s}} X_s]. Here B′_{<s} is the block
of retained opposite uses of s's matrix before s; its outputs are in i_s and its inputs X_t in o. This is the regression
recursion of the givens rewritten as follows. The regression Stein vector D^{-1}E[Z^{O}R_s] equals
κ(X_s) − Σ_a c_{s,a} κ(X_a), because E[Ż^{t}R_s] = 0 (R_s ⊥ every earlier same-orientation input) and κ(X_a) is
supported on O(a) by causality. Adding Σ_a c_{s,a}Z^a = Σ_a c_{s,a}(Ẑ^a + Ż^a) gives Ẑ^s + Ż^s, with
Ẑ^s = Σ c_{s,a}Ẑ^a + √q_s N_s.

**Lemma 2* (dual-hat oscillation).** Let R be a Borel function of the class-o row with |R| ≤ B(1+‖z‖)^p and row-weights w.
Let B° be any **prefix** of a block (its retained members up to some time, e.g. B′_{<s}), t ∈ B° retained, and
Y := Σ_{B°}^{-1}Ẑ_{B°}. Later block members do not matter: R depends on hats after the prefix only through the causal
kernels, and the shift in (A) does not move them. Then
|E[Y_t R]| ≤ C B Σ_v w_v W°(t → v),
with W°(t → v) := 1{v = t} + Σ_{u ∈ B∖P_B} |c_{u,t}| 1{v = u} + Σ over chains of **Stein links** of Π |γ_s κ_{s,t′}|.
A Stein link goes from a coordinate v′ to s whenever v′ ∈ in(t′) for some t′ ∈ P(B′_{<s}). The chains start at t or at a
zero-pivot block-mate u with c_{u,t} ≠ 0. There are **no c-links** (hat correlations never transmit). C depends on p, the
coefficient bounds and q_min := min of the causal residual variances q_u of retained class-o hats.

*Proof.* (A) *Cameron–Martin.* Shifting Ẑ_B by h e_t multiplies the density by exp(hY_t − h²(Σ_B^{-1})_{tt}/2). So
E[Y_t R(Ψ(Ẑ))] = d/dh E[R(Ψ(Ẑ + h e_t))]|_{h=0}, and polynomial moments justify the differentiation. Here Ψ is the
triangular map hats → rows: Z^s = Ẑ^s + Ż^s(Z_{<s}) for retained s. Zero-pivot rows are substituted in **row form**,
z_u = Σ_a c_{u,a} z_a (exact, since g^u = Σ c g^a at finite width and in the limit). In the shifted world only Ẑ^t moves;
every other hat is the same realisation, and zero-pivot rows follow through the row substitution.

(B) *Backward integration in hat space.* Order the retained class-o hats by time, u_1 < … < u_J, with causal kernels
Ẑ^u | Ẑ_{<u} ~ N(m_u(ẑ_{<u}), q_u), m_u linear in earlier hats of u's block. For G(ẑ_{≤u}, z_{≤u}) put
𝒬_uG(ẑ_{<u}, z_{<u}) := ∫ G(ẑ_{<u}, y, z_{<u}, y + Ż^u(z_{<u})) φ_{q_u}(y − m_u(ẑ_{<u})) dy. Zero-pivot rows are
substituted as z_u = Σ c_{u,a}z_a, linear in **rows only**, so G stays smooth in hats (the round-2 fix: substituting
through hats would make G Borel in hats and break the all-order hat invariant). Each such substitution adds the row-weight
w_a += w_u·1{c_{u,a} ≠ 0} (weights are sup-type; the factor |c| belongs only to the source shift). With G_t := 𝒬_{u_{j+1}}⋯𝒬_{u_J}R (t = u_j), the later hats have
the same causal law in both worlds and the rows before t coincide. Hence
E[R(Ψ(Ẑ + he_t))] = E[G_t(Ẑ_{≤t}, Z_{<t}, Z^t + h)] (zero-pivot rows after t shift by c_{u,t}h automatically through
the row substitution).

(C) *Invariant.* Let 𝒢(w) be the class of G(ẑ, z) such that, for every hat multi-index α, |∂^α_ẑ G| ≤ C_α B P, and for z, z′
differing only in coordinate v, |∂^α_ẑ(G(ẑ,z) − G(ẑ,z′))| ≤ C_α B w_v P (P polynomial). R ∈ 𝒢(w) (no hat dependence).
Claim: 𝒬_u maps 𝒢(w) into 𝒢(w′) with w′_v ≤ C(w_v + w_u Σ_{t′} |γ_uκ_{u,t′}| 1{v∈in(t′)}).
- Hat derivatives: differentiate under the integral; derivatives falling on the kernel through m_u produce Hermite
  weights, so ∂^α 𝒬_uG = Σ_{β≤α} ∫ ∂^β_ẑ G · W_{α−β}(y − m_u) φ dy with polynomial W.
- Row difference in z_v (v < u): split as K₁ + K₂. K₁ := ∫[G(…, z, y+Ż(z)) − G(…, z′, y+Ż(z))]φ is bounded, with its
  derivatives, by w_v. K₂ := ∫[G̃(y, y + a + Δ) − G̃(y, y + a)] ψ(y) dy, with G̃(y, ζ) := ∂^β_ẑG(…, ẑ_u = y, z′, z_u = ζ),
  a = Ż^u(z′), Δ = Ż^u(z) − Ż^u(z′), |Δ| ≤ Σ_{t′}|γ_uκ_{u,t′}| 1{v∈in(t′)} 2A P, and ψ a smooth Gaussian-type weight.
- *Shift lemma.* If |G̃(y,ζ) − G̃(y,ζ′)| ≤ wP and |∂_y(G̃(y,ζ) − G̃(y,ζ′))| ≤ wP, put K(y;ζ) := G̃(y,ζ) − G̃(y,a). The
  G̃(y,a) part cancels exactly. Translating the integration variable by Δ,
  ∫[K(y; y+a+Δ) − K(y; y+a)]ψ = ∫[K(y′−Δ; y′+a) − K(y′; y′+a)]ψ(y′−Δ) + ∫K(y′; y′+a)(ψ(y′−Δ) − ψ(y′)),
  which is ≤ C w |Δ| P̃.
- Here w = C w_u, because the y-derivative of G̃ is a hat derivative of order |β|+1 of a row difference in z_u, which 𝒢
  controls at all orders. Each step consumes one order, but R has all orders, so all orders persist.

(D) *Source.* Unrolling (C) gives G_t ∈ 𝒢(w^{(t)}) with w^{(t)}_t ≤ C Σ_v w_v W°(t → v). The zero-pivot rows that shift
with t contribute the c_{u,t} terms. The shift lemma at t (kernel N(m_t, q_t), q_t ≥ q_min) gives
|E[G_t(…, Z^t + h)] − E[G_t(…, Z^t)]| ≤ C w^{(t)}_t |h|. Divide by h. □

Lemma 2* is the analogue of Lemma 2(3) with the dual coordinate: the hat shift is a single-coordinate Cameron–Martin shift
in hat space, so the hats of t's block that are correlated with Ẑ^t stay fixed and never transmit. The causal
overestimate of the first version (d′ = L^{-T}ι) disappears. The referee's worry about conditioning is handled by q_min
(causal residual variances of retained hats only) and by treating zero pivots as exact substitutions.

**Corollary 2* (population half for arbitrary reuse).**
1. *No zero pivots.* For every step s and t ∈ O(s), |γ_s κ_{s,t}| ≤ C Σ_{T for (s,t)} M_T. Hence all moving-centre
   coefficients (Yang κ, regression c, d′) are bounded on D_R. Proof: κ_{s,t} = E[Y_t X_s] in class i_s; Lemma 2* with
   R = X_s; κ_{u,t′} ≠ 0 forces W°(t′ → in(u)) > 0, hence t′ ∈ supp_h(u) (induction over time). So each chain is a G9
   derivation and the bijection of Lemma 1 applies verbatim. The r′ of each node is the t′ of its Stein link, so no
   mismatch occurs.
2. *Uniform nondegeneracy.* q_min > 0 and λ_min(Σ_B) > 0 uniformly on D_R, by Lemma 2(2)'s compactness. The row density on
   retained coordinates is φ_Σ(Ẑ(z)), with Ẑ(z) = z − Ż(z) everywhere positive and pointwise continuous in the bounded
   parameters. The zero-pivot pattern and coefficients are ratio-independent.
3. *With zero pivots.* The bound in 1 holds with Σ over trees of s rooted at **any** r ∈ O(s) (re-rooting at a zero-pivot
   block-mate u of t with c_{u,t} ≠ 0). The composition of chains is then matched to a syntactic tree only when the
   zero-pivot relation X_u = Σc X_a is visible in u's reads ("syntactically transparent"). Whether re-rooted monomials are
   always bounded on D_R is **OPEN**: zero pivots can create semantic influence paths that the syntactic supports of G9 do
   not list.

**Lemma 0\* (finite-width Yang form; round 5, PROVED).** Arbitrary reuse, moment-free, one matrix V. Call its uses in
one orientation σ the "block" and those in the other orientation −σ the "opposite uses". Define recursively over the
program, for every use s:
- the hat ĥ^s := g^s − Ż_n^s;
- the finite-width Yang term Ż_n^s := γ_s Σ_{r ∈ O_{<s}} κ̂_{s,r} x_r;
- the empirical Yang coefficient κ̂_{s,·} := D̂_{O_{<s}}^{-1} (Ave_{i_s}(ĥ^r x_s))_{r ∈ O_{<s}}.
Here O_{<s} are the retained opposite uses before s, with inputs x_r in o_s, empirical Gram D̂_{O_{<s}}, and outputs
(hats ĥ^r) in i_s. Then, exactly at every finite width, conditionally on F_{s−1}:
(a) ĥ^s = Σ_{a∈F_s} ĉ_{s,a} ĥ^a + √q̂_s (I − P_{U_{<s}}) ξ_s, with ĉ the empirical regression of x_s on earlier
    same-orientation inputs, q̂_s = Ave(x_s^{⊥2}), and ξ_s fresh;
(b) *exact empirical causality:* for a < s in the same orientation, the vector D̂_{O_{<s}}^{-1}(Ave(ĥ^r x_a))_r vanishes
    in every component r with a < r < s, and equals κ̂_{a,·} in the others;
(c) the Stein vector of Lemma 0 is γ_s D̂^{-1}b̂ = γ_s[κ̂(x_s) − Σ_a ĉ_{s,a} κ̂_a].

*Proof.* Induction over the program.
- (b): write v_r := Ave(ĥ^r x_a). For r > a, (a) applied to the opposite use r gives
  ĥ^r = Σ_{r″<r} ĉ_{r,r″} ĥ^{r″} + √q̂_r(I − P_{X_{<r}})ξ_r. The projection removes span{x_{a′} : a′ < r}, which contains
  x_a, so Ave(fresh_r · x_a) = 0 **exactly**, and v_r = Σ_{r″<r} ĉ_{r,r″} v_{r″}. Let w solve D̂_{<a} w = v_{<a}, padded
  by zeros. Since Σ_{r″<a} w_{r″} u_{r″} ∈ span{u_{<r}}, (D̂w)_r = ⟨Π_{<r}u_r, Σ w u⟩/n = Σ ĉ_{r,r″}(D̂w)_{r″} for every r.
  So D̂w = v by induction over r, and D̂^{-1}v = w.
- (c): Ave(Ż_n^r x_s^⊥) = 0 exactly, since Ż_n^r is a combination of same-orientation inputs before s, and x_s^⊥ is
  empirically orthogonal to them. So b̂_r = Ave(g^r x_s^⊥) = Ave(ĥ^r x_s^⊥). Expand x_s^⊥ = x_s − Σĉ x_a and use (b).
- (a): Lemma 0 gives g^s = Σ ĉ g^a + γ_s D̂^{-1}b̂ · u + fresh. By (c) and γ_a = γ_s,
  g^s = Σ ĉ_a g^a + Ż_n^s − Σ ĉ_a Ż_n^a + fresh. Subtract Ż_n^s. □

*Consequences.*
- The round-1 "mixing" through D̂^{-1}(D − D̂)d′ does not exist at finite width: the empirical Stein vector is exactly the
  difference of empirical direct influences.
- The finite-width hats obey the population hat recursion with (ĉ, q̂) in place of (c, q) and projected fresh noise.
- Interleaving of opposite uses is handled: the projections P_{U_{<s}} and causality (b) are exact.
- This is the finite-width joint representation of a block asked for: the block hats are an empirical-Gram Gaussian
  recursion driven by fresh projected innovations.

**Lemma 0\*\* (round 6, exact dual representation).** Let B° be a prefix of a block with empirical input Gram
D̂ = L̂L̂ᵀ (Cholesky in time order; the Gram–Schmidt quantities of D̂ are exactly the (ĉ, q̂) of Lemma 0\*(a)). Put
ε̂_s := ((I − P_{U_{<s}})ξ_s) for s ∈ B°. Then exactly:
- ĥ_{B°} = L̂ ε̂, hence the empirical dual source is Ŷ := D̂^{-1}ĥ_{B°} = L̂^{-T} ε̂;
- every coefficient (L̂^{-1})_{st} depends on the Gram of the members ≤ s (round-7 correction: Cholesky entries use
  earlier indices too), so it is F_{s−1}-measurable; the leading block of L̂^{-1} is the inverse of the leading block, so
  Ŷ_t = Ŷ_t^{≤j} + Σ_{s>j}(L̂^{-1})_{st}ε̂_s, with Ŷ^{≤j} the dual source of the prefix B°_{≤j};
- the Stein term of any step k is γ_k Σ_s Ave(ε̂_s x_k) x̃_s, with x̃ := L̂^{-1}x the normalised Gram–Schmidt residual
  inputs.
*Proof.* Lemma 0\*(a) iterated over the block gives ĥ = L̂ε̂; then D̂^{-1}L̂ = L̂^{-T}. Inverses of lower-triangular
matrices are lower triangular, with leading blocks inverting leading blocks. For the Stein term,
κ̂ᵀx = Ave(ε̂x_k)ᵀ L̂^{-1}x. □

**Hybrid laws.** For the source block B° (the opposite uses of a step k) and a positive-definite Σ near the population
Gram Σ_{B°}, let μ^{(Σ)} be the population recursion with the hat covariance of B° replaced by Σ. Every other coefficient
(all κ, the other blocks' c and q) stays at its population value, so μ^{(Σ_{B°})} = μ.

**Lemma 2*Σ (smooth dependence on the source covariance).** Lemma 2* holds for μ^{(Σ)} with constants uniform for Σ in a
compact set of positive-definite matrices (only λ_min and the coefficient bounds enter). Moreover
|∂_Σ E_{μ^{(Σ)}}[Y_t G]| ≤ C B Σ_v w_v W°(t → v).
*Proof.* E_Σ[Y_t G] = ∂_h E_Σ[G(Ψ(Ẑ + h e_t))]|₀ (Lemma 2*(A)), and
∂_Σ E_Σ[F] = ½ E_Σ[(Σ^{-1}ẐẐᵀΣ^{-1} − Σ^{-1}) F]. So ∂_Σ E_Σ[Y_tG] = ½ ∂_h E_Σ[H₂(Ẑ) G(Ψ(Ẑ + he_t))]|₀, where the
smooth polynomial weight H₂ acts on **unshifted** hats. The invariant class 𝒢(w) of Lemma 2*(C) allows smooth polynomial
hat dependence, so steps (B)–(D) apply verbatim to H₂·R. The same argument bounds parameter derivatives in any step's
kernel parameters (c, q, κ). □

*Higher-order derivatives (round 8).* For every finite multi-index α of source-covariance and kernel parameters
(c, q, κ, at any steps),
|∂^α E^{(λ)}[Y_t G]| ≤ C_α B Σ_v w_v W°(t → v), uniformly for λ in a compact parameter ball.
*Proof.* Three facts:
1. A Σ-derivative of a Gaussian expectation inserts the weight H₂ = ½(Σ^{-1}ẐẐᵀΣ^{-1} − Σ^{-1}) on unshifted hats, and
   iterating inserts products of such weights (polynomials in the hats, and in Σ^{-1}).
2. A derivative in a hat-kernel parameter of step u (c_u or q_u) is a Gaussian-density derivative of the conditional law
   of Ẑ^u. It inserts a Hermite polynomial in the unshifted standardized innovation of u, again a hat polynomial.
3. A derivative in κ_{u,r} differentiates the deterministic map Ψ. It replaces the integrand by
   γ_u X_r(z) ∂_{z_u}(·), a row-shift derivative in the u-channel. By the shift lemma of Lemma 2*(C) this is again in
   𝒢(w): the derivative of the u-smoothed kernel is a Hermite-1 weight in u's unshifted hat. The extra factor X_r has
   row-weights 2·1_{in(r)}, which add only syntactic Stein links.
Hence ∂^α E^{(λ)}[Y_tG] = ∂_h E^{(λ)}[P_α(Ẑ) R_α(Ψ(Ẑ + he_t))]|₀, with P_α a polynomial weight on unshifted hats and
R_α a finite sum of products of the gates and their X_r factors, polynomially bounded with the same or syntactically
extended reads. Since 𝒢(w) admits polynomial hat weights, steps (B)–(D) of Lemma 2* apply verbatim. The constant C_α
grows with |α| and the polynomial degrees. Only finitely many α occur in the recursion (at most the stage depth K). □

**Theorem 1R (Theorem 1 with arbitrary reuse; round 7).** Moment-free program, any reuse, Borel polynomially bounded
gates. Zero pivots are allowed if they are **structural** (Lemma Z below) or satisfy condition (U) of Corollary S; other
zero pivots are excluded. Then Theorem 1's conclusion holds on D_R: every-order tracking, uniformly. Theorem 1′ holds as
well, with the pivot floor π_n := min(q_min, D_min, min_B λ_min(Σ_B)) (round-7 fix: with reuse, π must include the
smallest eigenvalue of every block's hat covariance).

*Proof.* Structural zero pivots are first removed by Lemma Z; condition-(U) zero pivots are handled through Corollary S
inside step 2. Then run §1.5 with the following changes.

1. *Kernels in hat form.* Reduce the class-o steps backwards with Lemma 0\*(a): conditionally on F_{s−1},
   ĥ^s = Σĉ ĥ^a + √q̂_s ε̂_s and g^s = ĥ^s + Ż_n^s(g), with functions G(ĥ, g) of hats and rows. Fluct terms use Lemma 3
   with rank-≤K projections: II.2(2) for any projection with P_ii ≤ ½; Gebelein with ‖|P|‖_op ≤ K for the variance;
   leverage from P449d2 Lemma 1.1(3) with |S_U| ≤ K.

2. *Combined dual objects (the generalized induction claim; round 7).* Fix a step k, its source block B° = O_{<k} with
   empirical Gram D̂ = L̂L̂ᵀ, and t ∈ B°. Let μ^{hyb} := μ^{(D̂)} be the hybrid law. Its hat kernel at B° steps uses the
   Cholesky quantities of D̂, hence coincides with the empirical (ĉ, q̂); every κ and the other blocks stay at population
   values. Given a family G, define the **combined objects** at stage j (all class-o steps > j reduced) recursively from
   (F_J, F⁰_J) = (G, 0):
   - j ∉ B°: (F_{j−1}, F⁰_{j−1}) := (𝒬^{hyb}_j F_j, 𝒬^{hyb}_j F⁰_j);
   - j ∈ B°: (F_{j−1}, F⁰_{j−1}) := (𝒬^{hyb}_j F_j, 𝒬^{hyb}_j F⁰_j + λ_j 𝒦_j F_j), where λ_j := (L̂^{-1})_{jt} and
     𝒦_jF := E_N[N F(·, ĥ^j = m^h + √q̂_j N, g^j = ĥ^j + Ż^j)] is the hybrid Hermite-1 functional of j's innovation.

   Put Φ_j := Ave_o(Ŷ^{≤j}_t F_j + F⁰_j). Gaussian integration by parts at each B° step and the tower property give the
   **population constancy** E_{hyb}[Y^{≤j}_t F_j + F⁰_j] = E_{hyb}[Y_t G] for every j.

   **The class 𝒪(G) (round 8, exact statement).** Fix a generating family G with weights w; it may depend on n and ε and
   satisfies the bounds of §1.5. 𝒪(G) is the smallest class of pairs (j; F, F⁰) that
   - contains (J; G, 0);
   - is closed under the hybrid reduction (j; F, F⁰) ↦ (j−1; 𝒬^{hyb}_j F, 𝒬^{hyb}_j F⁰ + 1{j∈B°} λ_j 𝒦_j F);
   - is closed under at most K kernel-parameter derivatives in total (∂_λ of a stage-(j−1) pair with respect to a
     parameter of a step ≥ j, evaluated at λ′ in a compact ball).
   Each pair has the population value P(F, F⁰) := E_{hyb}[Y^{≤j}_t F + F⁰]. By population constancy this equals
   ∂^α E^{(λ′)}_{hyb}[Y_t G] for the multi-index α of derivatives taken.

   **(R^R_gen).** For every ε, every generating G, every pair in 𝒪(G) and every s:
   |Ave_o(Ŷ^{≤j}_t F + F⁰) − P(F, F⁰)| ≤ ε(S°_t(w) + ρ_o) w.h.p., uniformly over λ′,
   with the scale S°_t(w) := Σ_v w_v W°(t → v) **of the generating G**. The case (J; G, 0) is the bracket Ave(Ŷ_t G).
   By higher-order Lemma 2*Σ, |P(F, F⁰)| ≤ C S°_t(w) for every pair in 𝒪(G). Since 𝒪(G) is finite up to the parameters
   λ′, the recursion below terminates.

   *Proof.* Telescope Φ_J − Φ_0 = Σ_j (Φ_j − Φ_{j−1}), with Φ_0 = E_{hyb}[Y_tG]. Each step is Fluct_j + Coef_j.
   - *Fluct_j.* Conditionally on F_{j−1}, the integrand at stage j is a function of the single projected Gaussian row
     T_i (for j ∈ B° it is linear in ε̂_{j,i} with F_{j−1}-measurable coefficient λ_j). Lemma 3 gives ≤ ½ερ_o: an
     **absolute** floor, which (R^R_gen) allows. The O(B) hat channel of 𝒦_jF_j enters only here.
   - *Coef_j.* This is the difference between the empirical and hybrid kernels at step j, applied to the whole combined
     integrand. At j ∈ B° the hat kernels coincide, so only the κ̂_j-error (j's own Yang term, which is not frozen; the
     round-6 fix) and the O(n_o^{-1}) leverage factors remain. At j ∉ B° the errors are in ĉ_j, q̂_j, κ̂_j. In both cases
     Coef_j = (parameter error of step j)·Ave_o(∂_λ[Ŷ^{≤j−1}_t F_{j−1} + F⁰_{j−1}](λ′)) for λ′ on a segment. The parameter
     error is common to all terms, including the λ_j𝒦_jF_j term, so the combined object is never split.
   - The averaged object is the ∂_λ-derivative pair at stage j−1, which lies in 𝒪(G). Its population value is
     ∂_λ E^{(λ′)}_{hyb}[Y_t G], bounded by C S°_t(w) by higher-order Lemma 2*Σ. Its empirical accuracy is (R^R_gen) for
     that pair, at the same scale S°_t(w). This is a finite recursion: the stage decreases and at most K derivatives
     are taken.
   - The weights of derived families and the products with the relative errors |γ_j(κ̂_j − κ_j)| ≤ ε(M̄_j + ρ) are exactly
     the §1.5 Step 2 bookkeeping, with S° in place of S. M̄_j is bounded by G9 trees through Cor 2*(1), with chains
     identified as trees by Lemma A15-fix.
   - Parameters depending on later rows (later D̂ entries, λ_s for s > j) enter only smoothly; handle them by families
     uniform over a ball (Lemma 3 is uniform in parameters), then substitute. □

   So relative accuracy survives the c-links: the O(B) hat channel and the c-link coefficients λ_j = O(ĉ) appear only
   inside combined objects, whose population values are complete dual influences. No pointwise smallness of the pieces is
   needed; the population-constancy identity replaces the pointwise invariant the referee asked for.

3. *Hybrid to population.* |E_{hyb}[Y_tG] − E_μ[Y_tG]| ≤ C|D̂ − Σ_{B°}| S°_t(w) ≤ Cε S°_t(w), by Lemma 2*Σ and (A_{k−1}).

4. *Coefficient claim.* γ_k|κ̂_{k,t} − κ_{k,t}| ≤ ε(Σ_{T for (k,t)} M_T + ρ_{o_k}), from (R^R_gen) at j = J with G = x_k,
   Cor 2*(1), and γ_k ρ_{i_k} = ρ_{o_k}.

5. *Nondegeneracy.* Cor 2*(2) gives uniform λ_min(Σ_B) and q_min on D_R.

Everything else (floors, the identity γ_kρ_{i_k} = ρ_{o_k}, absolute claims (A), the source's own row) is §1.5
verbatim. □

**Lemma Z (structural zero pivots; round 7).** Call a zero pivot u **structural** if its gate is syntactically
φ_u = Σ_a c_{u,a} φ_a over earlier same-orientation uses a of its matrix (same read set, same functions). This includes
re-applying a matrix to the same input vector, as in two-step SGD with a fixed input.
- Then g^u = Σ c_{u,a} g^a **exactly at every width** (linearity of the matrix product), and the program 𝒫′ obtained by
  deleting u and replacing every read of g^u by the linear combination Σ c g^a executes identically.
- Moreover D_R(𝒫) ⊂ D_R(𝒫′). Since x_u reads the union of the reads of the x_a and O(a) ⊂ O(u), we get
  supp_h(a) ⊂ supp_h(u) and S̃^⊥_a ⊂ S̃^⊥_u. So every derivation through a read of a in 𝒫′ is matched by the same
  derivation through u in 𝒫 (node a ↦ node u, T₁ unchanged since the reads coincide). Nodes a and u carry the same edge
  (same matrix and orientation), so the monomials coincide.
- Hence Theorem 1R for 𝒫′ (no structural zero pivot) gives it for 𝒫 on D_R(𝒫).
- Two-step SGD with a fixed input x reuses W₀x in both forward passes: this is structural and covered. □

**Corollary S (unread pivot member; round 7, PROVED).**

*Condition (U).* For every block, the read zero pivots u_1, …, u_p of the block are non-structural, and their relation
coefficients on the block's **unread** retained members j*_1, …, j*_q have full row rank p. A member is unread if its row
is read by no gate (no G-var input, no Stein input, no test).

*Claim.* Under (U), Lemma 2* holds with these zero pivots at the syntactic G9 monomials. Hence Cor 2*(1) holds, and
Theorem 1R applies.

*Proof.*
- Write each read zero pivot in Yang form z_u = ẑ_u + Ż^u(z), with ẑ_u = Σ_a c_{u,a} ŷ_a and Ż^u = γ Σ κ_{u,r} X_r. This
  is an exact pointwise identity (round 5), and its Stein links are syntactic.
- The unread hats ŷ_{j*} enter no row except through the ẑ_u, and enter later kernel means only smoothly. So in the
  backward hat integration of Lemma 2*(B) they can be integrated **first** among the block's not-yet-integrated hats,
  at the stage of the latest relation member, w.r.t. their conditional Gaussian law given all other hats.
- Full row rank and λ_min(Σ_B) > 0 make the image of (ŷ_{j*}) ↦ (ẑ_{u_i}) a nondegenerate Gaussian in ℝ^p.
  Integrating it turns the Borel dependence on (z_{u_i}) into a smooth function of (Σ_{a read} c_{u_i,a}ŷ_a + Ż^{u_i}(z))_i,
  with derivatives ≤ C w_{u_i}/√λ_min.
- After that step no zero-pivot row is a Borel channel. Its remaining dependence is smooth in hats (allowed in 𝒢(w)) and
  smooth in Ż^{u_i}(z), whose row perturbations travel only along u_i's own syntactic Stein links.
- The rest of Lemma 2*(B)–(D) is unchanged, with weights w_v += C w_{u_i} |γ κ_{u_i,r}| 1{v ∈ in(r)}. So W° counts only
  syntactic paths, and the tree bijection of Cor 2*(1) applies. □

*Not covered.* A non-structural zero pivot all of whose relation members are read (or more generally, failing (U)). There
the coordinate-weight method cannot see κ_u = Σcκ_a (round 6); the case remains OPEN.

**Missing estimate (i), resolved.** The finite-width Cameron–Martin coupling is not needed in coupling form. Lemma 0\*\*
gives the dual source exactly as L̂^{-T}ε̂, with coefficients adapted to the filtration (each (L̂^{-1})_{st} is
F_{s−1}-measurable). Comparing with the **hybrid** law at the frozen empirical Gram makes the source block's kernels match
exactly step by step, despite adaptivity: the projections P_{U_{<s}} and (ĉ, q̂) are F_{s−1}-measurable. The rank-≤K
projections cost O(n_o^{-1}) per average through the (1 − P_ii) factors and are absorbed by the floor.

**Missing estimate (ii): the structured two-channel shift lemma (round 6).** The round-5 general statement is false
(referee: G = 1{ζ₁ − ζ₂/c ≥ θ} depends only on a y-free combination).

*Lemma S (pivot version, PROVED).* Let y = (y_1, …, y_m) be block hats, jointly Gaussian with λ_min ≥ λ₀ > 0, integrated
**jointly**. Let ζ_j = y_j + α_j + Δ_j be the retained rows and ζ_u = Σ c_j ζ_j a zero-pivot row (so Δ_u = Σ c_jΔ_j).
Let G be smooth in hats with the invariant of Lemma 2*(C), with oscillation weights w_j in ζ_j and w_u in ζ_u. Then for
every j* with c_{j*} ≠ 0,
|E[G(Δ) − G(0)]| ≤ C [Σ_{j≠j*} (w_j + w_{j*})|Δ_j| + (w_{j*} + w_u)|Δ_u|].
*Proof.* Decompose Δ = Σ_{j≠j*} Δ_j(e_j − (c_j/c_{j*})e_{j*}) + (Δ_u/c_{j*})e_{j*}. Each summand direction d moves only the
channels it touches: the first kind preserves ζ_u, since Σc·d = 0. Translate y along d. The reference part G(y, ζ⁰_{moved},
ζ_{unmoved}) is invariant along d, because unmoved channels are linear in y and constant along d; so it cancels exactly.
The remainder is bounded by the weights of the moved channels times |d|, plus the hat-Lipschitz term, as in the shift lemma
of Lemma 2*. □

*Consequence.* If every zero pivot u read in the program has, in its exact relation, a retained block-mate j* whose row is
read by no gate (only through zero pivots), then w_{j*} = 0 and Lemma S is sharp: Lemma 2* holds with zero pivots at the
syntactic G9 monomials, and Theorem 1R extends to such programs.

*Semantic side (round 5, refereed as qualitative).* For a zero pivot u with X_u = Σ c_a X_a, κ_u = Σ c_a κ_a. So
Ż^u = Σ c_a Ż^a pointwise, and κ_{u,r} ≠ 0 forces r ∈ supp_h(u). True influence therefore follows G9's syntactic
supports, and E[Y_r X_u] = 0 when no G9 path exists.

*The general case remains OPEN, with the obstruction identified exactly.*
- When every block-mate in u's relation is read, joint integration is incompatible with the causal smoothing of Lemma 2*:
  intermediate rows depend on earlier block rows through Borel gates, so the earlier hats must be integrated after them.
- One-hat-at-a-time integration charges the zero-pivot channel w_u with each individual |Δ_j|, whereas semantically only
  Δ_u = Σc_jΔ_j = ΔŻ^u matters. Semantically ΔŻ^u is syntactic (round 5).
- Any decomposition that avoids this cross-charges a retained block-mate's channel with another's Stein shift. The
  oscillation-weight method cannot see the cancellation κ_u = Σ c_a κ_a.
- No counterexample is possible from the population (semantic side), so this is a limitation of the technique, not a
  failure of the theorem. A proof needs a weight calculus over linear combinations of rows (channels = the row functionals
  actually read), not over coordinates.

### Lean plan (Theorem 1)

Statement: in `Proofs/BorelFeedback/VarDim/` define `SimpleUsage` (each matrix at most once per orientation), the path
weights and `DyckRegion R`; theorem `vardim_dyck_moment_free_rate` : for a moment-free simple `VardimReal.Spec` with Borel
polynomially bounded gates, `∀ ε s, ∃ K, ∀ n ∈ DyckRegion R, law {|classAvg − limLaw-integral| ≥ ε} ≤ K ν^{-s}`.
Existing: the exact resampling law (`GenX.resampleGen_law`, the active-window design of `ActiveWindow.lean`), the leverage
bounds (`leverage_le`, `leverage_le_half`), the Gaussian product inequality (`gaussian_product_ineq_R_le_2I`) and the
polynomial projected concentration (`stdPi_projected_le`, `projected_innovation_concentration`). **Not existing:** the
exponential form Lemma II.2(2). The polynomial form's constant contains (32s/η²)^{2s}, so at η = ερ_o it cannot give the
CLT-scale floor. **Not reusable:** the compact-cover route `vardim_borel_balanced_rate` (BorelBox.lean), since D_R has
unbounded γ; Theorem 1 needs the direct induction. New:
(a) Lemma II.2(2) from `gaussian_product_ineq_R_le_2I` plus Hoeffding's lemma (~100 lines);
(b) rank-1 Mehler, or Gebelein, variance bound (~250; there is no Hermite machinery in the tree);
(c) mixed-partial C^{p₀} sup bound on a cube (~150) and Lemma 3 (~300);
(d) backward kernels, oscillation weights, Lemma 2 with the Scheffé compactness (~900);
(e) `Usage.Simple`, a `Fintype (Refocusing U k r)` instance (needed for M̄_k), and Lemma 1 as
`refocusing_path_sum (hU : U.Simple) : edgeRatio U k n * ∑ v ∈ U.reads k, pathWeight U n t v =
∑ T : Refocusing U k t, Refocusing.monomial U T n` (~400, reusing `Refocusing` from Necessity.lean);
(f) the induction H_k with families (~1500).
Total ≈ 3.6k lines. Lemma 2* adds hat-space kernels and the shift lemma (~700). No Nelson inequality is needed.

---

## 2. T2 — The exact tracking region

### 2.1 The conjecture as stated is false

*(a) "fixed program tracks iff every non-cancelling M_T is ν^{o(1)}" (ν = global minimum width).* Take three classes a, b,
e: g = A1 into class a, y = Aᵀh(g) into class b (A: n_a × n_b), and an independent g′ = C1 into class e.
Profiles n_e = m, n_b = 2^m, n_a = 2^m m^{2δ}. The only tree (y, g) has M_T = γ = m^δ = ν^δ, which is not ν^{o(1)}, and for
h(t) = t it is non-cancelling (d* = γ ≠ 0). Yet log(1+γ) = δ log m = o(log min(n_a, n_b)) = o(m), so by S14 (refereed)
every Borel h and every Borel polynomially bounded readout track at fast rate in min(n_a, n_b) ≥ ν; class e is iid.
So the "only if" fails for fixed programs and for the class. The relevant width is that of the classes the tree closes on,
not the global minimum.

*(b) "every order iff with a polynomial margin".* On the two-use slice S14 gives every-order tracking under
log(1+γ) = o(log ν) alone, e.g. n_a = ⌈n_b (log n_b)²⌉ (γ = log n_b, no polynomial margin); A18 gives every order for all
polynomial programs on subpower schedules. So probability and every order have the same boundary, with no margin.

### 2.2 A moving-centre converse beyond the direct return

**Theorem 2.** Let the usage graph be simple, T a refocusing tree for (k, r) with chain u_0 = r < … < u_{2ℓ−1} = k, and
o := o_k (the class T closes on). Along a schedule with ν → ∞ suppose (i) every proper subtree of T has monomial ≤ R,
(ii) M_T(n) ≥ n_o^δ for some δ > 0. Take the chain program φ_{u_0} ≡ 1, φ_{u_j}(z) = z_{u_{j−1}}, all other gates 0.

*Reduction (referee fix).* Gates that read nothing may be viewed on the reduced usage graph: delete the zero-gate steps and
set in(u_j) := {u_{j−1}}. In that chain graph every matrix occurs in exactly one matched pair of the unique Dyck matching
of T (simple graph), and each derivation is forced: u_j reads only u_{j−1}. So the refocusing trees of the program
truncated before k are exactly the proper subtrees T_s of T, one per inner pair, and (i) says that this truncated program
lies in its own D_R.
Then for p := ⌈1/(2δ)⌉ + 2 one of the tests u_k, u_k², …, u_k^{p+1} on class o does not track its moving centre in
probability.

*Proof.* (1) *Centre.* In the population, d*_k = M_T. By induction over the Dyck blocks: inside a matched pair (r_s, s)
the chain starts with a first use (a fresh Gaussian), so Z^{prev(s)} = κ_s Z^{r_s} + (inner innovations), with κ_s the
product of the d's of the top-level inner blocks. Hence d_s = γ_s E[Z^{r_s} X_s]/E X_{r_s}² = γ_s κ_s = M_{T_s}
(induction), and d*_k = M_T. Since x_r = 1: Z^k = M_T + √q*_k N, and the centre of Ave_o(u_k^j) is Φ_j(d*, q*) with
Φ_j(d, q) := E(d + √q N)^j.

(2) *Exact empirical form.* By Lemma 0 with x_r = 1 (D̂_k = 1, P_k = 11ᵀ/n_o): g^k = d̂_k 1 + √q̂_k Y,
Y := (I − P_k)ξ_k, so Ave_o Y = 0 exactly and X_j := Ave_o (g^k)^j = Σ_i C(j,i) d̂_k^{j−i} q̂_k^{i/2} H_i,
H_i := Ave_o Y^i, H_0 = 1, H_1 = 0, H_i − E N^i = O_P(n_o^{-1/2}).

(3) *A fluctuation floor.* Let G′ be generated by all matrices except W_A (r's matrix). Then g^r = W_A1/√n_o ~ N(0, I) is
independent of G′ and x_k = L g^r with L the G′-measurable product of the inner normalised matrices, so
b̂_k = n_i^{-1} (g^r)ᵀ L g^r (n_i := n_{i_k}) and Var(b̂_k | G′) = 2n_i^{-2}‖L_sym‖_F² = n_i^{-2}(‖L‖_F² + tr L²).
Every Wick term of a product of Gaussian entries is ≥ 0 (as in Thm 7.1-Nec(2)), so E tr L² ≥ 0 and E‖L‖_F²/n_i ≥ the
ladder term, which is exactly 1 (each step preserves the normalised squared norm). Hence Var(d̂_k) = γ_k² Var(b̂_k) ≥
γ_k²/n_i = 1/n_o. D := d̂_k − d*_k is a polynomial of degree 2ℓ in Gaussians, so E D⁴ ≤ 9^{2ℓ}(E D²)² (Gaussian 4–2
hypercontractivity, as in Thm 7.1-Nec), and Paley–Zygmund gives P(|D| ≥ ½ n_o^{-1/2}) ≥ c_ℓ > 0.

(4) *Elimination.* Assume every X_j, j ≤ p+1, tracks. j = 1: X_1 = d̂_k, so D → 0 in probability. By the reduction and
(i), the truncated program is an affine chain on its own Dyck region, and q̂_k = Ave_{i_k}(x_k²) is a polynomial readout.
So the refereed A15 (equivalently Theorem 1) gives Δ := q̂_k − q*_k → 0 as ν → ∞, with q*_k bounded; also
η_i := H_i − E N^i = O_P(n_o^{-1/2}). Put e_j := X_j − Φ_j(d*, q*) and A_i := Ave_o((g^k − d*)^i) − E(√q* N)^i.
Expanding around d* gives exactly e_j = Σ_{i=1}^{j} C(j,i) d*^{j−i} A_i, with
A_1 = D, A_2 = v := (q̂_k H_2 − q*) + D² (using Ave_o Y = 0), and, for i ≥ 3,
A_i = δ_i + i D μ̂_{i−1} + C(i,2) D² μ̂_{i−2} + …, μ̂_m := q̂_k^{m/2} H_m, δ_i := μ̂_i − q*^{i/2} E N^i.
For odd i, δ_i = O(|η|). For even i, δ_i is a polynomial in Δ vanishing at Δ = 0, plus O(|η|), and
Δ = (v − D² − q*η_2)/(1 + η_2). So on the event {|D|, |Δ|, |η| ≤ 1} each A_i (i ≥ 3) is a combination of D and v with
bounded random coefficients, plus O(|η|). Dividing by d*^{j−2}, with u := d*D:
E_j := e_j/d*^{j−2} = a_j u + c_j v + ρ_j, a_j = j + O(d*^{-2}), c_j = C(j,2) + O(d*^{-2}), ρ_j = O(|η|/d*),
uniformly for j ≤ p+1. Tracking of X_j means E_j = o_P(d*^{-(j−2)}). For j = p, p+1 the coefficient matrix tends to the
nonsingular [[p, C(p,2)], [p+1, C(p+1,2)]], so u = o_P(d*^{-(p−2)}) + O_P(|η|/d*), i.e.
|D| ≤ o_P(d*^{-(p−1)}) + O_P(|η|/d*²). On the event {|D| ≥ ½n_o^{-1/2}, |η| ≤ K n_o^{-1/2}}, whose probability is
≥ c_ℓ/2 for K large, this forces n_o^{-1/2}(½ − O(d*^{-2})) ≤ o(d*^{-(p−1)}). That is impossible, since
d*^{p−1} ≥ n_o^{δ(p−1)} ≥ n_o^{1/2}. □

This generalises A22 (the case ℓ = 1) to every refocusing tree and gives necessity in the moving-centre sense, not only
non-tightness. It rests on refereed givens (A15, Thm 7.1-Nec's Wick positivity and the 4–2 bound). If (i) is dropped, the
same proof works whenever q̂_k − q*_k → 0 and q*_k = O(1).

**Lemma A15-fix (primitive block ⇒ valid refocusing tree; round 5).** This closes the outstanding fix of the refereed A15
(P454-referee row A15), on which Theorem 2's step Δ → 0 rests.

*Setting.* Let v_0 < v_1 < … < v_m be a read path (v_{j−1} ∈ in(v_j), actual syntactic reads). Let [a, b] be a
*primitive balanced block* of a non-crossing matching of its positions: positions are matched in pairs (x, y), x < y,
with v_x and v_y opposite uses of the same matrix. The block is fully matched internally, a is matched to b, and the
interior [a+1, b−1] is a concatenation of primitive blocks.

*Claim.* Then v_a ∈ S̃^⊥_{v_b}, and there is a refocusing tree T for (v_b, v_a) in the sense of P449d2 §1.4 whose
right-node set is exactly {v_y : (x, y) a matched pair in [a, b]}. In particular, the extracted weight
Π_{pairs} √(n_{o_in(v_y)}/n_{o_out(v_y)}) equals M_T. (A15's erasure extracts the factor of the later element of each pair,
as the referee checked.)

*Proof.* Show by induction on c − a the auxiliary statement (★): if positions a+1, …, c form a (possibly empty)
concatenation of primitive blocks and c+1 is a path position, then there is a derivation tree witnessing
v_a ∈ supp_h(v_{c+1}), with Nodes = the right elements of all matched pairs in [a+1, c].
- *Empty concatenation* (c = a): v_a ∈ in(v_{a+1}), which is the leaf.
- *Otherwise:* let [α, c] be the last primitive block, so v_c ∈ in(v_{c+1}).
  - Applying (★) inside [α, c], to the interior [α+1, c−1] followed by c, gives a derivation T₁ witnessing
    v_α ∈ supp_h(v_c). Since v_α is an earlier opposite use of v_c's matrix, v_α ∈ O(v_c), hence v_α ∈ S̃^⊥_{v_c}.
  - Applying (★) to [a, α−1] followed by α (fewer blocks) gives T₂ witnessing v_a ∈ supp_h(v_α).
  - The branch rule (s = v_c ∈ in(v_{c+1}), r′ = v_α) gives node(v_c, v_α, T₁, T₂), witnessing v_a ∈ supp_h(v_{c+1}),
    with Nodes = {v_c} ⊔ Nodes(T₁) ⊔ Nodes(T₂). These are the right elements of all pairs in [a+1, c].
Apply (★) to the interior [a+1, b−1] followed by b. Since v_a ∈ O(v_b), v_a ∈ S̃^⊥_{v_b}, and the root pair (v_b, v_a)
completes the refocusing tree, with Right(T) = {v_b} ⊔ Nodes. □

The construction never uses simplicity, so it holds for arbitrary reuse, as A15 requires. With it, A15 and hence
Theorem 2's Δ → 0 rest on a complete chain.

### 2.3 Conjecture 2.3 is false; the downstream converse

**Referee's counterexample (accepted).** Classes α, δ, ε with n_ε = m, n_α = e^m, n_δ = m e^m. Steps: g¹ = B^bwd 1_α
(class δ); a direct return g² = B^fwd g¹ (class α) with γ = √m; g³ = C^bwd g² (class ε, first use). The tree has M = √m
and log(1+√m) = o(log n_α). Yet Var(g³ | past) ≈ m + 1, so Ave_ε((g³)²) fluctuates by (m+1)√(2/m) → ∞. The variance a
tree produces flows into narrower downstream classes, so n_{o_k} is the wrong normaliser.

**Definition (normaliser).** For a refocusing tree T of (k, r) let C(T) be the classes of its chain, and Down(k) the
classes reached from o_k by vector reads after k: c ∈ Down(k) if there are steps k = w_0 < w_1 < … < w_m with
w_{j−1} ∈ in(w_j) and c = o_{w_m}. A path is *clean* if no matrix is used twice on it and no step on it uses a matrix of T.
Put ν_T := min{n_c : c ∈ C(T) ∪ Down(k)}.

**Theorem 2b (downstream converse).** Simple usage graph; T a tree of (k, r); c ∈ Down(k) reached by a clean path
w_1 < … < w_m. Along a schedule with ν → ∞, suppose M_T(n) ≥ n_c^δ infinitely often. Take T's chain program (Theorem 2),
identity gates on the path (φ_{w_j}(z) = z_{w_{j−1}}) and all other gates 0. Then, along that subsequence, either the
linear test u_k on o_k or the test u_{w_m}^{2p} on c with p > 1/(4δ) fails to track. No hypothesis on inner subtrees is
needed.

*Proof.* Theorem 2(1),(2): d*_k = M_T and Ave_{o_k}(g^k) = d̂_k exactly. If u_k tracks, D = d̂_k − M_T → 0 in probability,
so d̂_k ≥ M_T/2 with probability → 1. The path steps are first uses or returns whose first use has gate 0, so
g^{w_j} = √q̂_{w_j} ξ_{w_j} with q̂_{w_1} = Ave_{o_k}((g^k)²) ≥ d̂_k² (Jensen) and q̂_{w_{j+1}} = q̂_{w_j}·χ²/n ≥ q̂_{w_j}/2
with probability → 1 (widths ≥ ν → ∞). So q̂ := q̂_{w_m} ≥ c M_T² with probability → 1. Conditionally on the past,
X := Ave_c((g^{w_m})^{2p}) = q̂^p H with H := Ave_c(ξ^{2p}) an average of n_c iid variables independent of the past; the
centre L = q*^p (2p−1)!! is deterministic. By Berry–Esseen,
P(|X − L| < 1 | past) ≤ sup_{|I| = 2/q̂^p} P(H ∈ I) ≤ C √n_c / q̂^p + C n_c^{-1/2} ≤ C √n_c M_T^{-2p} + C n_c^{-1/2} → 0,
since M_T^{2p} ≥ n_c^{2pδ} ≫ n_c^{1/2}. So X fails to track. □

**Lemma 2c (inner fluctuation floor).** For T's chain program (Theorem 2, simple graph), let (u, s_u) be any matched pair
of T (the root pair included) and c := o_out(u) = o_in(s_u). Then Var(d̂_k) ≥ 2 M_T²/n_c.

*Proof.* Condition on all matrices except the matrix W of the pair, which is used only at u and s_u. Then
d̂_k = Ave_{o_k}(g^k) = c₀ ℓᵀWᵀBWv, where v := x_u (built before u), B is the inner chain operator from u to s_u (class c
to class c), and ℓ comes from the chain after s_u. All of v, B, ℓ are independent of W. Put y := Wv and y′ := Wℓ in ℝ^{n_c}:
jointly Gaussian with y ~ N(0, |v|²I), y′ ~ N(0, |ℓ|²I), Cov(y′_i, y_j) = δ_{ij}⟨ℓ, v⟩. Write
y′ = (ρ|ℓ|/|v|) y + √(1−ρ²)|ℓ| ζ, with ρ := ⟨ℓ,v⟩/(|ℓ||v|) and ζ ⊥ y. Then Q := y′ᵀBy splits into two uncorrelated parts
(ζ enters linearly with mean 0), and Var(yᵀBy) = 2|v|⁴‖B_sym‖_F² ≥ 2|v|⁴(tr B)²/n_c (Cauchy–Schwarz). So
Var(d̂_k | rest) ≥ c₀² ρ²|ℓ|²|v|² · 2(tr B)²/n_c = 2(E[d̂_k | rest])²/n_c. Averaging and Jensen give
Var(d̂_k) ≥ 2(E d̂_k)²/n_c ≥ 2M_T²/n_c, using E d̂_k ≥ M_T (Wick positivity, Thm 7.1-Nec(2) at finite n). □

Every class of C(T) is o_k or o_out(u) for a left element u of some pair: o_out(s_i) = o_in(r_i), which is the output class
of the element preceding r_i. So Lemma 2c covers C(T) ∖ {o_k}.

**Theorem 2c (inner-class converse).** Under Theorem 2's hypotheses with (ii) replaced by M_T ≥ n_c^δ for some
c ∈ C(T) with n_c ≤ n_{o_k}, one of u_k, …, u_k^{p+1} (p = ⌈1/(2δ)⌉ + 2) fails to track.

*Proof.* Paley–Zygmund with Lemma 2c and the 4–2 bound give P(|D| ≥ M_T n_c^{-1/2}/2) ≥ c_ℓ. Theorem 2's elimination gives
|D| ≤ o_P(d*^{-(p−1)}) + O_P(|η|/d*²) with |η| ≲ n_{o_k}^{-1/2} ≤ n_c^{-1/2}. Both terms are o(M_T n_c^{-1/2}): the first
since M_T^p ≥ n_c^{pδ} ≫ n_c^{1/2}, the second since M_T → ∞. □

So the polynomial-witness necessity of {log(1+M_T) = o(log ν_T)} is proved at every class of C(T) (inner subtrees
bounded) and at every class reached by a clean downstream path. The witnesses are linear chains, so this necessity holds
in the Borel, PL and polynomial classes alike.

**Conjecture 2.3′ is false for Borel gates (referee, accepted).** Two-use slice g = A1, y = Aᵀg with γ = c√(log ν),
c > √2; then g′ = C·1{|y| ≤ 1} and g″ = D·sign(g′). The population pivot q*_{g′} = P(|γ + N| ≤ 1) > 0, but no row hits
the window when n·q* → 0, so g′ ≡ 0 and the sign layer fails. The Borel boundary is governed by **rare positive pivots**:
a Borel gate with a bounded window has probability ≈ e^{-M²/(2q)} under a shifted Gaussian row, and a later
scale-invariant Borel gate or test (sign, 1{u ≠ 0}) turns "no sample in the window" into an O(1) error.

**Theorem 4 (Borel tower converse, margin version, round 4).** Simple usage graph; T a tree of (k, r) with inner
subtrees bounded; a clean downstream path w_1 < … < w_L from o_k (L ≥ 1); ν → ∞. Take T's chain program
(Z^k = M_T + √q* N, q* := q*_k bounded) and gates φ_{w_1} = 1{|z| ≤ 1}, φ_{w_j} = 1{|z| ≥ ρ} (j ≥ 2, ρ ≥ 1 fixed), with all
other gates 0.

*Evaluation widths.* E_j := n_{o_in(w_j)} is the width of the class whose rows φ_{w_j} is evaluated on (E_1 = n_{o_k}).
The width of the final class o_{w_L} plays no role.

Fix δ ∈ (0,1) and s, and let K = K(s) be the Chernoff constant below. Put
p_1 := exp(−(M_T − 2)²/(2q*(1+δ))), η_1 := max(e² p_1, K log E_1 / E_1),
p_i := exp(−ρ²/(2η_{i−1})), η_i := max(e² p_i, K log E_i / E_i) for i ≥ 2.
If, along a subsequence, **(W_j)** E_j p_j ≤ E_j^{−δ} holds for some j ≤ L, then either the linear test u_k on o_k or the
Borel test 1{u ≠ 0} on class o_{w_j} fails to track.

*Proof.*
0. *Reduction.* If u_k tracks, D = d̂_k − M_T → 0. By A15 (inner subtrees bounded), q̂_k ≤ q*(1+δ) with probability → 1.
   Work on {|D| ≤ 1, q̂_k ≤ q*(1+δ)}.
1. *Layer 1, one-sided.* By Lemma 0, the rows are g^k_i = d̂_k + √q̂_k √(1−P_ii) T_i, with T as in Lemma II.2. So
   P(|g^k_i| ≤ 1 | F) ≤ exp(−(|d̂_k| − 1)²/(2q̂_k)) ≤ p_1 for every row. For the count C_1 := #{i : |g^k_i| ≤ 1}, the
   Gaussian product inequality of Lemma II.2 applied to h_i = e^{λ 1{·}} ∈ [1, e^λ] gives
   E[e^{λC_1} | F] ≤ Π_i (E e^{2λ1{·}})^{1/2} ≤ exp(½ E_1 p_1 (e^{2λ} − 1)).
   At λ = 1: P(C_1 ≥ t | F) ≤ exp(−t + 3.2 E_1 p_1) ≤ exp(−0.56 t) for t ≥ e² E_1 p_1. Hence
   q̂_{w_1} = C_1/E_1 ≤ η_1 except with probability E_1^{−0.56K} ≤ E_1^{−s}. Under (W_1), E[C_1 | F] ≤ E_1^{−δ} → 0.
2. *Layer i ≥ 2.* The path is clean, so given the past the rows of g^{w_{i−1}} are iid N(0, q̂_{w_{i−1}}), and
   q̂_{w_{i−1}} = C_{i−1}/E_{i−1} because the gate is an indicator. On {q̂_{w_{i−1}} ≤ η_{i−1}}, each row satisfies
   P(|g| ≥ ρ) ≤ p_i. The count C_i is Binomial with success probability ≤ p_i, so the same Chernoff bound gives
   q̂_{w_i} ≤ η_i except with probability E_i^{−s}. Under (W_j), P(C_j ≥ 1) ≤ E_j p_j + o(1) → 0.
3. *Failure.* On {C_j = 0}: x_{w_j} ≡ 0, so g^{w_j} ≡ 0 and Ave 1{u_{w_j} ≠ 0} = 0. In the population Z^{w_j} ~ N(0, q_j)
   with q_j > 0 (every window has positive Gaussian probability), so the centre is 1. □

*Explicit form.* When the floors K log E_i/E_i do not bind:
- (W_1) reads (M_T − 2)² ≥ 2q*(1+δ)² log E_1;
- (W_2) reads (M_T − 2)²/(2q*(1+δ)) ≥ log(2e²(1+δ) log E_2 / ρ²);
- in general (W_j) is M_T² ≳ 2q* log^{(j)} E_j, an iterated logarithm of the **evaluation** width of layer j.

The referee's tracking example (n_b = e^ν, one fresh layer into width ν, M² = log²ν) has E_1 = n_b = e^ν. So (W_1) would
need M² ≳ 2ν and is not met; the example is consistent with Theorem 4.

**Theorem 1′ (quantitative Theorem 1, round 4).** Simple usage graph, moment-free, Borel polynomially bounded gates.
Let Λ_n := 1 + max_T M_T(n) and π_n := min over positive pivots s of min(q*_s(n), D*_s(n)) (population). Along any set of
profiles with ν → ∞, Λ_n = ν^{o(1)} and 1/π_n = ν^{o(1)}, every Borel polynomially bounded test tracks at every order:
P(|Ave_c f − E_μ f| ≥ ε) ≤ K ν^{-s}.

*Proof.* Rerun §1.5 with every constant tracked; Theorem 1 used non-quantitative information only through q_min.
- In Lemma 2(1),(3), the step estimate costs 1/σ = q_u^{-1/2}, the row moments are polynomial in |d|, q_max ≤ poly(Λ),
  and |d_u| ≤ C M̄_u by induction. So every constant is poly(Λ_n, 1/π_n) = ν^{o(1)}, and (2) is replaced by the hypothesis.
- In the induction: K_G derivatives cost σ_min^{-r}; the leverage condition needs n_o ≥ 4J₀², with J₀ = poly(Λ, 1/π) = ν^{o(1)}.
- Replace the fixed tolerance ε of the intermediate claims by ε_n := ν^{-κ}, κ ∈ (0, 1/8). Lemma 3 at η = ε_n ρ_o with
  L = ν^{1/8} fails with probability ≤ C_r(ν^{1/4+2κ−1})^r + C M ε_n^{-2} ν^{-1} L^{-(q−2)}, which is O(ν^{-s}).
- Each of the finitely many induction steps multiplies errors by ν^{o(1)}. So the final error is ν^{-κ+o(1)} → 0, and the
  floors and the identity γ_k ρ_{i_k} = ρ_{o_k} are used exactly as before. □

*Explicit form (round 5, as the referee asks).* There is an exponent c = c(program, f) such that, for every κ ∈ (0, 1/8)
and every s, there is K with
P_n(|Ave_c f − E_{μ^{γ(n)}} f| ≥ ν^{-κ} (Λ_n/π_n)^c) ≤ K ν^{-s} for all profiles n with ν ≥ 2 and
(Λ_n/π_n)^{c₀} ≤ ν^{1/2}/C₀,
where the last condition is J₀ ≤ √ν/2 (round-6 fix).
- Order of quantifiers: c, c₀ and C₀ are fixed by the program first. Under Λ_n, 1/π_n = ν^{o(1)} the restriction holds
  eventually, and (Λ_n/π_n)^c = ν^{o(1)} is then absorbed, which gives the every-order statement above.
- c collects the polynomial degrees of the step estimates, the K_G-derivative orders σ^{-r} and the moment exponents, at
  most K induction steps deep.
- Outside the restriction nothing is claimed. The round-5 phrase "vacuous otherwise" was unjustified: with transposes,
  row moments grow like N^{b₀}, so a K ν^{-s} bound at a large threshold is not automatic.

**Lemma 2(2′) (pivot floors).**
- (a) *Polynomial gates:* π_n ≥ c > 0 independently of n, whatever the coefficients d. Take a nonconstant polynomial gate
  and let z_v be the last positive-pivot coordinate it depends on, with top degree m in z_v and fixed nonzero top
  coefficient polynomial a_m. Conditionally on the past, Z^v ~ N(m(·), q_v), and the top Hermite coefficient is
  shift-invariant, so Var(φ_s | past) ≥ m! a_m(past)² q_v^m (this is the corrected form of the round-3 "E φ(M+N)²"
  claim: Var φ(M+N) ≥ a_m² m!). Then E a_m² > 0 by induction on the number of variables, and the q_v are bounded below by
  induction over steps; shifts never enter.
- (b) *Borel gates:* log(1/q*_s) ≤ C(Λ_n/π_{<s,n})^a for constants C, a depending on the program. Indeed φ_s satisfies
  |φ_s| ≥ η on a set S of positive measure inside a ball; on that ball the row density
  Π_u φ_{q_u}(z_u − d_u x_{t(u)}(z)) is ≥ Π_u (2πq_max)^{-1/2} exp(−C(1+|d_u|)²/q_u). Iterating over the K steps gives
  1/π_n ≤ T_K(Λ_n), with T_0 := 1 and T_{j+1}(x) := exp(C(x T_j(x))^a) (a tower of height K).

**Corollaries.**
- (i) *Polynomial gates, Borel tests:* every program tracks at every order whenever max_T M_T = ν^{o(1)}, by Theorem 1′
  and (2′)(a). Combined with the necessity of Theorems 2, 2b and 2c (normaliser ν_T ≥ ν; inner subtrees bounded, or a clean downstream
  path), this is an iff on schedules where ν_T and ν are polynomially comparable for every tree and those hypotheses hold.
- (ii) *Borel class:* there is b = b(program) > 0 such that Λ_n ≤ (log^{(K)} ν)^b eventually implies tracking, by
  Theorem 1′ and (2′)(b). Theorem 4 shows failure at M_T² ≳ 2q* log^{(j)} E_j. So both sides of the Borel boundary are
  towers of iterated logarithms. They do not yet match: sufficiency uses the full program depth K, the global ν and a
  power b; necessity uses the clean path depth, the evaluation widths and the sharp constant 2q*.
- (iii) *PL gates with PL tests:* PL gates can produce rare pivots (bumps), so π_n is only controlled by (2′)(b); the
  proved sufficiency is that of (ii). Necessity is only the polynomial-witness one (Theorems 2, 2b, 2c), because PL tests
  cannot see an empty window: |f(√qN) − f(0)| ≤ L√q|N|.
  *Obstruction to the PL iff.* When E·q = O(1) for a rare pivot, the empirical Gram D̂ of a Stein input is supported on
  O(1) rows. Then the leverage condition P_ii ≤ ½ of Lemma 3 fails, and the empirical Stein coefficient d̂ = γ b̂/D̂ has
  O(1) relative error on those rows. Showing that PL tests average this out at every later layer is the missing step.
  With PL **Borel** tests the PL class fails at the Borel threshold (referee: the bump creates exact zeros).

**Conjecture 2.3‴ (exact regions, simple graphs).**
- *Polynomial gates:* tracks iff log(1+M_T) = o(log ν_T) for every tree T. Proved:
  - necessity for trees with bounded inner subtrees (Theorems 2, 2c) or on clean downstream paths (Theorem 2b);
  - sufficiency with the global normaliser ν (Corollary (i)).
  The local normaliser in sufficiency needs class-local floors, which is open.
- *PL gates and PL tests:* the same conjecture. Open beyond (iii).
- *Borel gates:* tracks iff (polynomial condition) and, for every tree and every clean downstream path, no window layer
  is critical, i.e. the opposite of (W_j) with margin, built from the evaluation widths E_j. Proved: necessity (Theorem 4)
  and a tower sufficiency (Corollary (ii)); matching them is open.

### Lean plan (Theorems 2, 2b)

`vardim_stein_moving_centre_converse` next to `vardim_stein_monomial_necessity` (Necessity.lean), reusing `Refocusing`,
`chainMean` and the Wick walk. **Correction:** the 4–2 bound exists. `PosPoly.fourth` (GaussianFourth.lean) gives
E f⁴ ≤ 9^d (E f²)² by sign-cube transfer, and `Degree.fourth` (SignCube.lean) handles real constants on the cube. D has a
negative constant, so only a signed-polynomial Gaussian transfer is new (~100–200 lines). Other new work: the
quadratic-form variance identity (~150), the ladder bound (~200), the elimination algebra (~300), the reduced-graph tree
lemma (~150), and for 2b an anti-concentration bound for iid averages. Mathlib has no Berry–Esseen, but a fourth-moment
symmetrisation suffices: if A concentrated on an interval of length 2 with probability 1 − ε, an independent copy would
give P(|A − A′| ≤ 2) ≥ (1 − ε)², contradicting Paley–Zygmund for A − A′ once sd(A) is large (~300 lines). Δ → 0 can be
taken from A15.

---

## 3. T3 — The feedback class

### 3.1 The statement is false

The Borel feedback class with the standing hypotheses (exact reconstruction at zero pivots, H1 after reconstruction,
Borel scalar maps continuous at the centre) is not tracked on D_R:
- **CE 7.6** (refereed): Z₀ = ∅, φ₂ (H1) with D_r ≡ r, Φ continuous at the centre. Its only opposite pair (2, 1) has no
  refocusing tree (1 ∉ supp_h(2)), so D_R imposes nothing and n = (m², m) ∈ D_R for every R. Yet Ave_d(u₂) → +∞.
- **A20 / S18** (refereed): Example Y with a pair-code moment. The only tree has M_T ≡ 1, so the schedule is in D_1, and
  tracking fails at any unbounded n_c/n_d.

So {max_T M_T ≤ R} is necessary for the feedback class (A19) but not sufficient.

### 3.2 The replacement: θ-smooth feedback

**Setting.** Simple usage graph, interleaved scalars in program order. Moments θ_ℓ = Ave_{c_ℓ} ψ_ℓ(u_i; θ_{<ℓ}) read
rows of steps before ℓ; scalar maps θ_ℓ = Φ_ℓ(θ_{<ℓ}); gates φ_k(z; θ_{<k}). The centre θ*(n) is the sequential population
recursion at the ratios of n. L is the number of scalars.

**Hypotheses.**
- (F1) φ_k and ψ_ℓ are jointly Borel and C^{L+1} in θ ∈ ℝ^L. All θ-derivatives of order ≤ L+1 are polynomially bounded
  in z **locally uniformly in θ** (uniformly on each compact set). This removes the round-2 circularity: no set defined
  from the centres is needed to state the bounds.
- (F0) Every Φ_ℓ is locally bounded. *Boundedness of the centres, by joint induction over program positions.* Suppose the
  centres θ*_{<ℓ}(n), n ∈ D_R, lie in a bounded set with compact closure K_{<ℓ}, and the steps before ℓ satisfy
  q_min > 0 (Lemma 3.1 at those steps). By (F1) the gates are polynomially bounded uniformly for θ in a compact
  neighbourhood of K_{<ℓ}. Lemma 2 then bounds the coefficients on D_R, the population moments are bounded, and θ*_ℓ is
  bounded (a moment, or Φ_ℓ of a bounded input). Let Θ̄ := K be the final compact closure and U ⊃ Θ̄ a compact
  neighbourhood.
- (F2) Each Φ_ℓ is continuous on an open set containing U_{<ℓ} := the projection of U onto the inputs of Φ_ℓ. Hence it is
  uniformly continuous on U_{<ℓ}, with modulus ω_ℓ. This fixes the referee's domain point: Φ lives on scalar space, and
  continuity is needed only near the compact set of its limiting inputs.
- (Z) *Exact reconstruction at zero pivots.* Each step s is either in Z := {s : φ_s(·; θ) = 0 Lebesgue-a.e. for every θ
  in a neighbourhood of K_{<s}}, or satisfies (F3′): Leb{z : φ_s(z; θ) ≠ 0} > 0 for every θ ∈ K_{<s}. Both are checked
  inside the same induction, at the step's position. On a simple graph a zero pivot means X_s = 0
  a.e. (there are no same-orientation predecessors), so (Z) is the simple-graph form of the Lean VarDim Borel feedback
  hypothesis "exact relations at zero pivots for all scalars near the limit".

**Theorem 3.** Under (F0)–(F2) and (Z), Theorem 1's conclusion holds on D_R for every test f(u; θ) satisfying (F1), and
θ̂_ℓ − θ*_ℓ(n) → 0 w.h.p. on D_R for every scalar ℓ.

**Lemma 3.1 (nondegeneracy is a gate condition).** Under (F0), (F1) and (Z): inf_{n∈D_R} q*_s(n) > 0 for every s ∉ Z. More
precisely, (F3) "inf_{D_R} q*_s > 0" holds iff (F3′) holds at s.

*Proof.* Take the first s with inf q*_s = 0, and n_j ∈ D_R with q*_s(n_j) → 0. Pass to a subsequence along which
θ*(n_j) → θ^∞ ∈ Θ̄ and (d_u, q_u)_{u<s} converge, with q_u^∞ > 0 by minimality. The class-i_s densities
Π_u φ_{q_u}(z_u − d_u x_{t(u)}(z; θ*)) converge pointwise (by (F1) continuity in θ) to an everywhere positive density p^∞.
By Scheffé and uniform integrability, q*_s(n_j) → E_{p^∞} φ_s(·; θ^∞)², which is > 0 iff φ_s(·; θ^∞) ≠ 0 on a set of
positive Lebesgue measure. Conversely, if φ_s(·; θ^∞) = 0 a.e. for some θ^∞ ∈ Θ̄, the same convergence along n_j with
θ*(n_j) → θ^∞ gives q*_s(n_j) → 0. □

*Proof of Theorem 3.* Delete Z: on {θ̂ ∈ U} and the absolute-continuity event of §1.1, x_{s,i} = 0 for all rows, s ∈ Z.
Run §1.5 with families that also carry θ ∈ U as a parameter. The family definition now requires the (B,p)-weights for
every λ-derivative ∂^α_λ G; this holds for gates (∂_θφ_k reads the same coordinates) and is preserved by K_G. Add to H_k:

- (T_k) for every scalar ℓ computable after step k: |θ̂_ℓ − θ*_ℓ(n)| ≤ ε w.h.p. on D_R.

*Proof of (T_k)*, by induction over the scalars in program order. Fix ε and put ε′ := min(ε/(2C), ω_ℓ^{-1}(ε)), where C
is from (F1) and ω_ℓ^{-1}(ε) := sup{η : ω_ℓ(η) ≤ ε} > 0 by uniform continuity. (Round-3 fix: ε/(2C) alone does not give
ω_ℓ(ε′) ≤ ε.) Work on
E := {|θ̂_{<ℓ} − θ*_{<ℓ}| ≤ ε′} ⊂ {θ̂ ∈ U} (w.h.p. by induction).
- *Moment.* |θ̂_ℓ − θ*_ℓ| ≤ sup_{|λ|≤1} |Ave_c ψ_ℓ(u_i; θ*_{<ℓ}(n) + ε′λ) − E_μ ψ_ℓ(Z; θ*_{<ℓ}(n) + ε′λ)|
  + |E_μ ψ_ℓ(Z; θ̂_{<ℓ}) − E_μ ψ_ℓ(Z; θ*_{<ℓ})|. The first term is ≤ ε/2 by (A_k) for the n-dependent family
  λ ↦ ψ_ℓ(·; θ*_{<ℓ}(n) + ε′λ), whose bounds are uniform by (F1). The second is ≤ C ε′ ≤ ε/2, since ∂_θψ is polynomially
  bounded and μ has bounded moments.
- *Scalar map.* |θ̂_ℓ − θ*_ℓ| ≤ ω_ℓ(ε′). □

*The three additional error terms* (all on E, with θ′ on the segment [θ*, θ̂]):
1. *Gate inputs at θ̂ (Step 1).* b̂_k = Ave(g^t x_k(·; θ̂)). By (R_{k−1}) uniform over the family θ ∈ B(θ*(n), ε′),
   |Ave(g^t X_k(θ̂)) − E[Z^t X_k(θ̂)]| ≤ ε(S_t(in(k)) + ρ_{i_k}). By Lemma 2(3) for ∂_θX_k (same reads),
   |E[Z^t(X_k(θ̂) − X_k(θ*))]| = |(θ̂ − θ*)·∫E[Z^t ∂_θX_k(θ′)]| ≤ εC S_t(in(k)). Multiplying by γ_k and using Lemma 1 gives
   relative accuracy ε(M̄_k + ρ_{o_k}), as before; q̂_k, D̂_k are similar and absolute.
2. *Stein input at θ̂ (Step 2).* m̂_i = d̂_k x_{t′}(u_i; θ̂) and m_i = d_k x_{t′}(u_i; θ*). Put
   H(z; a, b, θ) := K_G(z; a x_{t′}(z; θ), b), so that Coef gains (θ̂ − θ*)·∫Ave[g^t ∂_θH(·; a_τ, b_τ, θ_τ)]dτ. Since
   ∂_θH = a ∂_θx_{t′} ∂_mK_G, w_v(∂_θH) ≤ C|a|(w_v + w_k(1+|a|) 1{v∈in(t′)}) (this includes the |a|w_v term the referee
   noted). With |a| ≤ C(M̄_k + ρ_o) and (1.1), S_t(w(∂_θH)) ≤ C(S_t(w) + ρ_o). (R_{k−1}) and Lemma 2(3) then bound the term
   by Cε(S_t(w) + ρ_o), exactly like the σ-term. In (A_k) it is absolute: ≤ Cε.
3. *Tests and gates evaluated at θ̂.* Statements (A), (R) are proved for the deterministic parameter θ ∈ B(θ*(n), ε′)
   uniformly (Lemma 3 needs C^{p₀} in the parameters, and (F1) provides C^{L+1}), and then θ = θ̂ is substituted on E.
   The population difference at θ̂ versus θ* is (θ̂ − θ*)·E[∂_θ(·)], which is relative in (R) by Lemma 2(3), as in 1.

Lemma 0 holds verbatim with x_k = φ_k(·; θ̂_{<k}), because scalars carry no information about W beyond the G-vars, and
θ̂_{<k} is F_{k−1}-measurable. Lemma 2(1), (3) hold for each θ ∈ U with uniform constants (only polynomial bounds enter).
Lemma 3.1 replaces Lemma 2(2). With these, Steps 1–2 of §1.5 go through line by line with the extra terms above. □

CE 7.6 and A20/S18 violate (F1): sin(g/θ₄) and the decoder S(v; θ₁) are not C¹ in θ near the centre. That is precisely
what lets a data-chosen θ̂ defeat the uniform-in-θ LLN that Lemma 3 supplies for smooth families.

**A17.** I do not supply a proof of the link-tree/head invariant. On simple graphs, polynomial bodies with polynomial
feedback satisfy (F0)–(F2). Under (Z) and (F3′), Theorem 3 gives tracking with bounded centres, hence the tightness A17
claims. A17's general-reuse scope remains a sketch.

### Lean plan (Theorem 3)

Same file as Theorem 1, `vardim_dyck_smooth_feedback_rate`, over `FeedbackPLProgram`-style specs with a C^{L+1}-in-θ
predicate. The parameter-uniform Lemma 3 already covers θ. New work is the (T_k) bookkeeping and the three extra terms
(~600–900 lines on top of Theorem 1).

---

## 4. T4 — Information patterns

An information pattern is: each moment slot ℓ has a class c_ℓ and a read set rd(ℓ) of earlier class-c_ℓ G-vars; each gate
has a scalar read set sc(k); scalar maps read earlier scalars. 𝒦_Borel is the class of all programs with this pattern:
Borel gates (H1) at the centre, bounded Borel moment integrands, Borel scalar maps continuous at the centre, and **zero
pivots allowed if exactly reconstructed** (exact relations for all scalars near the centre, as in CE 7.6 / A20 and the
Lean VarDim Borel feedback theorems). Round-3 fix: the witness below zeroes every other gate. A gate φ ≡ 0 is an exactly
reconstructed zero pivot, which the round-2 phrase "no zero pivots" excluded.

**Proposition 4 (row channel ⇒ necessary edge).** Simple graph; k a return with first use r. Suppose:
(a) some v ∈ in(k), v ≠ r;
(b) a class-i_k moment slot ℓ₁ with {r, v} ⊂ rd(ℓ₁);
(c) a class-i_k moment slot ℓ₂ ≠ ℓ₁ with r ∈ rd(ℓ₂);
(d) ℓ₁, ℓ₂ are ancestors of sc(k) in the scalar DAG.
Then along every schedule with ν → ∞ and γ_k → ∞ there is a program in 𝒦_Borel whose class-o_k average of u_k fails to
track its moving centre (which is 0).

*Proof.* Choose φ_r ≡ 1 and φ_v ≡ 1; if v's matrix has an earlier opposite use, give it input 0, so v is a fresh Gaussian
and its rows are a.s. distinct. Every other gate except φ_k is ≡ 0. ψ_{ℓ₁} is the pair code of (gʳ_i, v_i) and ψ_{ℓ₂} = gʳ,
so m = Ave gʳ ~ N(0, 1/n_{i_k}). Intermediate scalar maps pass values through (identity maps, or moments ψ(u; θ) = θ).
*Subsequence (fix).* Pass to a subsequence along which N := n_{i_k} is strictly increasing, γ_{N_1} ≥ 1 and
γ_{N_{j+1}} ≥ 4γ_{N_j}. Put H(N_j) := γ_{N_j}^{-1/2} ≤ 1 and H := 0 at other integers; then
H(N_{j+1}) ≤ ½H(N_j). (Round-3 fix: γ_{N_j} ≥ 4^j alone does not imply halving.) The amplitude
β := H(N)·1{|m| > 2^{−N}} uses the decoded size N and is continuous at the centre exactly as in CE 7.6 / A20 (split at N₀).
*Shared scalar node (fix).* If the paths from ℓ₁ and ℓ₂ to sc(k) merge, compute β at the first merge node and transmit the
single scalar τ := β(2 + c₁), c₁ := θ_{ℓ₁} ∈ [0, 1] the code. Both components are Borel-recoverable: τ = 0 iff β = 0;
otherwise τ ∈ [2H(N_j), 3H(N_j)] for a unique j, because these intervals are disjoint when H halves. Then β = H(N_j) and
c₁ = τ/β − 2. Since |τ| ≤ 3β, the map is continuous at the centre (value 0). If the paths are disjoint, no encoding is
needed.
Set φ_k(z_v; θ) = z_v + β S(z_v; c₁), S = the sign of the r-entry of the decoded pair whose tag equals z_v. This gate
is (H1) with D_r = r, and k is a positive pivot (q*_k = E V² > 0). At the centre β* = 0 and V ⊥ Zʳ, so d*_k = 0.
At finite width, transposing the sum against x_r = 1 gives exactly Ave_{o_k}(g^k) = d̂_k = γ_k[Ave(gʳ v) + θ_k Ave|gʳ|]
on the decoding event (probability → 1), with θ_k = β. The first term is N(0, ·/n_{o_k}) → 0. The second is ≥ c γ_k^{1/2} → ∞ with
probability → 1. These are the refereed computations of CE 7.6, A20 and S18; zeroing the remaining gates changes none of
them. □

**Corollary 4.2 (dichotomy, simple graphs; scope corrected).** If a program fails to track on a schedule inside D_R,
then by Theorem 3 it violates (F0), (F1), (F2) or (Z)/(F3′). The failure is then caused by θ-non-smooth dependence (a
decoder), by a discontinuity of a scalar map near the limiting inputs, or by a gate that degenerates or switches zero
pattern at a limiting centre. This is not (F1) alone. CE 7.6, A20 and S18 are of the first kind. Hoisting (A21) is the
case in(k) = ∅ (no tag, so no channel).

**Conjecture 4.3 (iff).** On simple graphs, for 𝒦_Borel the exact region is
D_R ∩ {γ_k ≤ R for every return k with a row channel in the sense of (a), (b), (d) up to vector paths}. The broader sense:
some moment slot feeding sc(k) reads a tag v ∈ in(k) together with any w whose limit law is not independent of Zʳ.

Supporting evidence for the "if" direction: if no slot reads the tag jointly with r-information, then conditionally on
the scalars the tags are independent of gʳ. The bracket Ave(gʳ f(v; θ̂)) then has conditional mean Ave(gʳ)·E f(V; θ̂)
and conditional variance O(1/n_{i_k}), whatever the Borel θ̂. γ_k × this is O(n_{o_k}^{-1/2}). Turning this into a proof
for general patterns (tags depending on gʳ through vector paths, several returns) is **OPEN**. Condition (c) only
supplies a continuity gate; whether the code slot alone suffices (code ranges avoiding the centre) is open.

### Lean plan (Proposition 4)

Generalise `vardim_counterexample_76` (`DecoderCounterexample.lean`) to an arbitrary simple pattern satisfying
(a)–(d): reuse the code and decoder; add the zeroing argument and the pattern hypotheses (~400–700 lines).

---

## 5. Most valuable next result

1. **Finite-width block-joint hat kernels (§1.7).** A Gaussian bookkeeping lemma: with interleaved opposite uses, the
   retained outputs of a block, given the past, are jointly Gaussian with covariance D̂_B on the complement of the opposite
   constraints. Add the finite-width hat-derivative invariant. Together they would give the empirical half of Theorem 1
   with reuse (no zero pivots).
2. **Matching the Borel boundary (Conjecture 2.3‴).**
   - Sufficiency with class-local normalisers: errors in a class's averages should depend only on the widths of the
     classes that feed it.
   - A pivot floor driven by the window recursion along evaluation widths, instead of the crude tower of Lemma 2(2′)(b).
3. **PL gates with PL tests.** Show that rare pivots (few rows carrying a Stein input) are averaged out by Lipschitz
   tests. That would give the PL iff.

## Unrefereed dependencies

- Theorem 1 uses only refereed givens: Lemma II.1, II.2 (P449b2-neon); Lemma 1.1, CE 7.7 Step 1, §1.4 trees (P449d2-neon);
  Theorem 7.1's definition of the centre. The referee accepted it with fixes (a)–(d), now applied.
- Theorem 2 now uses A15 (refereed) for Δ → 0, Wick positivity and the 4–2 bound (refereed, 7.1-Nec).
- Theorem 2b uses Theorem 2(1),(2) and Berry–Esseen (classical).
- Theorem 1′, Lemma 2(2′) and the margin form of Theorem 4 (round 4) are not yet refereed. Theorem 1′ rests on the
  refereed proof of Theorem 1, with constants tracked.
- Lemma 2c, Theorem 2c and Theorem 4 (round 3) have been refereed (accepted; Theorem 4 in margin form). They use
  Theorem 2's elimination, A15 and
  Wick positivity.
- Lemma 2* and Corollary 2* use rigidity (Prop 7.1-MF) and the Yang form, which is derived here from the refereed
  regression recursion. Not yet refereed.
- Theorem 3 uses Theorem 1 (refereed with fixes) and Lemma 3.1 (new).
- Proposition 4 uses CE 7.6, A20, S18 (refereed).

## Changelog (round 2, after P479-referee-opus)

1. **Theorem 1 fixes.**
   - (a) Constants depend on the gates through the non-constructive q_min (note after Lemma 2).
   - (b) Quantifier order ∀ε ∀family (n- and ε-dependent) ∀s ∃K, with the weights required for λ-derivatives.
   - (c) Lemma 3 assumes C^{p₀} in λ.
   - (d) Remark 1.6's tautology replaced by Corollary 1.1: ∪_R D_R is the region of uniform tracking with tight centres.
2. **Theorem 2 fixes.** ν → ∞ assumed; the reduced chain graph's trees are exactly the proper subtrees; Δ → 0 from A15.
   The Lean plan now uses the existing `PosPoly.fourth` / `Degree.fourth`.
3. **Conjecture 2.3 refuted** (referee's counterexample, accepted). New normaliser ν_T over C(T) ∪ Down(k).
   Theorem 2b (downstream converse) proved. Conjecture 2.3′ stated with status, including the degeneracy caveat.
4. **Theorem 3 rewritten as a full proof.**
   - (T_k) step written.
   - (F2) placed on a neighbourhood of the limiting inputs.
   - (F3) derived: it is equivalent to the gate condition (F3′) (Lemma 3.1).
   - Zero pivots handled by exact reconstruction (Z).
   - The missing |a|w_v term added.
5. **Proposition 4.** Shared-scalar-node encoding τ = β(2 + c₁) and the subsequence with halving H written.
   **Corollary 4.2:** scope corrected to "(F0) ∨ (F1) ∨ (F2) ∨ (Z/F3′) fails".
6. **Lean plans corrected to repo facts.**
   - Lemma II.2(2) must be added, since the polynomial form cannot give the CLT floor.
   - The compact-cover route does not apply on D_R.
   - `Fintype (Refocusing U k r)` and `Usage.Simple` are needed.
   - No Nelson inequality is needed anywhere.
7. **Dual-hat oscillation lemma proved** (Lemma 2*). The proof uses a single-coordinate Cameron–Martin shift in hat space,
   backward causal hat kernels, and a shift lemma for functions Borel in the row and smooth in the hat, with
   all-order hat regularity carried along. Corollary 2*: bounded coefficients and uniform nondegeneracy on D_R for
   arbitrary reuse without zero pivots.
   Still open: the empirical half (dual-source telescoping), and the matching of zero-pivot re-rooted paths to syntactic
   trees. Zero pivots are where the conditioning risk the referee named actually sits: rigidity handles their
   coefficients, but they can create semantic influence paths that G9's syntactic supports do not list.

## Changelog (round 3, after the round-2 referee report)

1. **Lemma 2*.** Zero-pivot substitution is now in row form, z_u = Σ c_{u,a} z_a. This keeps G smooth in hats; each
   substitution adds w_a += |c| w_u. The lemma is stated for any block prefix B°.
2. **Theorem 3.**
   - Gate and moment bounds are now locally uniform in θ ∈ ℝ^L.
   - (F0), (Z) and (F3′) are checked in one joint induction over program positions against the compact sets K_{<s},
     which removes the circularity.
   - In (T_k), ε′ := min(ε/(2C), ω_ℓ⁻¹(ε)).
3. **Proposition 4.**
   - Subsequence with γ_{N_1} ≥ 1 and γ_{N_{j+1}} ≥ 4γ_{N_j}, so H halves.
   - 𝒦_Borel now allows exactly reconstructed zero pivots; the zeroed gates of the witness are such pivots.
4. **Exact regions.**
   - Conjecture 2.3′ is refuted for Borel gates (referee). The mechanism: rare positive pivots made visible by a
     scale-invariant Borel gate or test.
   - New Lemma 2c: inner fluctuation floor Var(d̂_k) ≥ 2M_T²/n_c, from a quadratic form in the pair's matrix plus
     Cauchy–Schwarz on tr B.
   - New Theorem 2c: inner-class converse. Polynomial-witness necessity of log(1+M_T) = o(log ν_T) now holds at every
     class of C(T) and at every class on a clean downstream path.
   - New Theorem 4 (Borel tower converse): each fresh downstream layer adds one logarithm, so failure occurs once
     M_T² ≥ 2q*(1+δ)λ_L. This is sharper than the referee's √log heuristic whenever L ≥ 2.
   - Conjecture 2.3″ separates polynomial/PL (log(1+M_T) = o(log ν_T)) from Borel (M_T² = o(λ_{L_T}(ν_T)), with the
     fresh downstream depth L_T). Sufficiency is open in all three classes.
5. **Empirical half with reuse.**
   - Attempted. The §1.5 regression-form telescoping fails: (ĉ − c)·E[Y_{t′}Z^{t′}∂K] is O(1)·ν^{-1/2}, not relatively
     small, and D̂^{-1}(D − D̂)d′ mixes components.
   - The mixing cancels exactly at finite width, because block outputs have empirical covariance D̂. The right induction
     uses block-joint hat kernels with empirical Grams.
   - Not written; OPEN.
   - The zero-pivot question is reduced to: are the composed monomials of row-form zero-pivot paths that are
     non-syntactic for u dominated by valid G9 monomials?

## Changelog (round 4, after the round-3 referee report)

1. **Fixes.**
   - Lemma 2*: weight update w_a += w_u·1{c_{u,a} ≠ 0} (round 3's "|c| w_u" was wrong; |c| belongs only to the source
     shift).
   - Theorem 4 is restated as the margin version, with the one-sided window bounds written out. The layer-1 row tail
     bound plus a product-inequality Chernoff bound give q̂ ≤ η; iid Binomial Chernoff bounds handle later layers. The
     unproved general "N_{j−1}q_j → 0" claim is dropped.
   - Status lines corrected: polynomial/PL necessity holds only with bounded inner subtrees or on clean downstream paths;
     PL claims need PL tests; the polynomial pivot bound is Var φ(M+N) ≥ a_m² m! q^m.
   - "Provably does not extend" for reuse replaced by "term-by-term bounds fail".
2. **Borel threshold.**
   - The Borel half of 2.3″ is refuted (referee). Theorem 4 is now stated with the evaluation widths E_j of the window
     layers, and the referee's tracking example is consistent with it.
   - Sufficiency side: new Theorem 1′ (Theorem 1 with all constants polynomial in max M_T and the inverse pivot floor,
     with shrinking tolerances ν^{-κ}) and Lemma 2(2′)(b) (a tower lower bound on Borel pivots) give tracking for
     Λ ≤ (log^{(K)} ν)^b.
   - The Borel boundary is therefore bracketed by iterated logarithms on both sides; matching is open (Conjecture 2.3‴).
3. **PL and polynomial.**
   - Lemma 2(2′)(a): polynomial gates have π ≥ c > 0 regardless of the shifts. With Theorem 1′ this gives sufficiency of
     max M_T = ν^{o(1)} for polynomial gates (any Borel test), hence an iff where ν_T ≍ ν^{Θ(1)}.
   - PL with PL tests: not proved. The obstruction is rare PL pivots (Gram on O(1) rows breaks the leverage condition and
     the accuracy of d̂); see Corollary (iii).
4. **Reuse empirical half:** not attempted this round; unchanged from round 3.

## Changelog (round 5)

1. **Theorem 1′:** explicit form. The error is ≤ ν^{-κ}(Λ_n/π_n)^{c(program)} off probability Kν^{-s}, for κ < 1/8. The
   exponent c is fixed first, then ν^{o(1)} absorbs it.
2. **Lemma A15-fix.** A primitive balanced block on a read path is a valid G9 refocusing tree whose right nodes are the
   later elements of its pairs. The proof is an induction over concatenations of primitive blocks via the branch rule,
   and it holds under any reuse. Theorem 2's Δ → 0 now rests on a complete chain.
3. **Reuse.**
   - New Lemma 0*: the finite-width Yang form is exact. Hats satisfy ĥ^s = Σĉ ĥ^a + projected fresh, the empirical dual
     coefficients are exactly causal, and the Lemma 0 Stein vector equals γ[κ̂(x_s) − Σĉ κ̂_a]. This handles interleaved
     opposite uses and removes the round-1 mixing at finite width.
   - The empirical half is now reduced to one estimate: a finite-width Cameron–Martin coupling for the source block in
     its empirical dual coordinates. κ̂-, q̂- and other-block ĉ-errors are relative; only the source block's own c-links
     need the joint reduction.
   - Zero pivots: the semantic question is settled. Ż^u = Σc Ż^a holds pointwise and κ_u is syntactic, so true influence
     follows G9 supports. What remains is a two-channel shift lemma in the proof technique.

## Changelog (round 6)

1. **Theorem 1′.** The explicit bound is stated only on profiles with J₀ ≤ √ν/2, i.e. (Λ/π)^{c₀} ≤ ν^{1/2}/C₀. "Vacuous
   otherwise" is withdrawn.
2. **Estimate (ii).** The false general two-channel lemma is replaced by Lemma S. Joint translations decomposed through a
   pivot block-mate j* cost only the moved channels. The lemma is sharp when j*'s row is unread; Theorem 1R then extends to
   such zero pivots. The general zero-pivot bound remains open: the coordinate-weight calculus cannot see κ_u = Σcκ_a.
3. **Estimate (i), resolved differently.**
   - New Lemma 0\*\*: Ŷ = L̂^{-T}ε̂ exactly, with F_{s−1}-measurable coefficients (L̂^{-1})_{st}.
   - Telescoping against the hybrid law μ^{(D̂)} (source covariance frozen at the empirical Gram) makes the source block's
     kernels coincide exactly at each step, despite adaptivity. Rank-≤K projections cost O(n_o^{-1}).
   - New Lemma 2*Σ: derivatives of dual influences in the source covariance and in kernel parameters are relatively
     small (a Hermite-2 weight on unshifted hats).
4. **Theorem 1R (empirical half, no zero pivots) proved.** Coef errors at other steps recombine linearly into dual
   brackets, which Lemma 2*Σ bounds. The source block contributes no Coef term. The hybrid-to-population step costs
   C|D̂ − Σ| S°.

## Changelog (round 7)

1. **Hybrid-law fix.** At B° steps only the hat kernels coincide. The members' own κ̂_j errors (interleaved programs)
   enter Coef terms and recombine, since the error is common to all source terms. "No Coef term at B° steps" is
   corrected. Lemma 0\*\* is corrected: (L̂^{-1})_{st} depends on the Gram of all members ≤ s; it is still
   F_{s−1}-measurable.
2. **Induction closed at c-links.** New combined dual objects Φ_j = Ave(Ŷ^{≤j}_t F_j + F⁰_j), where F⁰ collects
   λ_j𝒦_jF_j; population constancy E_hyb[·] ≡ E_hyb[Y_tG]; generalized claim (R^R_gen). Coef errors always multiply
   derivatives of whole combined objects, whose population values are parameter derivatives of complete dual influences
   (Lemma 2*Σ). The O(B) hat channel and λ_j = O(ĉ) enter only Fluct floors. This replaces the pointwise invariant.
3. **Unread members.** Corollary S, under condition (U): integrate the unread hats first, then write zero pivots in Yang
   form, so only syntactic Stein links carry perturbations.
4. **Theorem 1′ with reuse.** π includes min_B λ_min(Σ_B).
5. **Scope.** New Lemma Z. Structural zero pivots (a gate that is a syntactic linear combination of block-mates' gates,
   in particular re-applying a matrix to the same input, as in two-step SGD with a fixed input) are removed by an exact
   rewrite whose Dyck region contains the original. So two-step SGD with a fixed input is covered. Still open:
   non-structural zero pivots failing (U).

## Changelog (round 8, final)

- (a) (R^R_gen) is stated for exactly the objects that arise: the class 𝒪(G) of hybrid reductions plus at most K
  kernel-parameter derivatives, at the scale S°_t(w) of the generating G.
- (b) Lemma 2*Σ is extended to derivatives of every finite order, with proof: products of Hermite and H₂ weights on
  unshifted hats, plus Stein-shift row derivatives for κ.
- A final status section is added at the top.
