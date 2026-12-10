# P452 T2 (onset windows for sums of monomials): independent referee

Read: prompt `P452_p450_gaps.md` §3.2/T2; `P452.md`; `P452/T2a.md`, `T2b.md`, their `_v1`; both author referee reports;
P450 R2-G Thm 1.1 (as quoted in the prompt); spec `results/specs/p450_followups.md` Task 6 (all `origin/pro-answers`).
Nothing was run. Every check below is by hand; numerics in the answers were treated as confirmation only.

## Verdicts

| Result | Verdict |
|---|---|
| T2a Thm A (pair LP, c n^σ* ≤ T_first ≤ C n^σ* ln n, ODE and unit Euler) | **CONFIRMED** (H1 as revised: 0 ≤ c ≤ c₊ on every pair) |
| Dual characterisation σ(Z) = min_{y∈Δ(P_Z)}[y·e + Σ_{j∉Z} d_j w_j⁺] | **CONFIRMED** (minimax of a bilinear form on simplex × box) |
| Explicit constants of Thm A | **CONFIRMED** |
| H1/H2 necessity examples (x² ± x²; ẋ₁ = n⁻²x₂⁻¹, ẋ₂ = n⁻⁵x₂) | **CONFIRMED** (σ* = 2, x₁ = n⁻¹ + n⁴(1 − e^{−n⁻⁵t}), T ≍ n) |
| Cor A.1 (supersolution α, criterion for σ* = min d/α) | **CONFIRMED** |
| Prop A.2 (no log for sums, ODE + discrete blow-up lemma) | **CONFIRMED** |
| Thm B (lim ln T_i/ln n = L_i = max_{Z∌i} σ(Z) in (S)) | **CONFIRMED** at exponent level; needs both halves of (S) |
| E3, E4 | **CONFIRMED** (E4: my heuristic gives T/(n³ ln n) → 2, consistent with 2.33…2.13 decreasing) |
| Thm C (σ(Z)(r) concave, PL, homogeneous; dual-vertex forms) | **CONFIRMED** |
| Refutation of L_i(r) concavity (R4) | **CONFIRMED**: L₂(r) = max(r₁, r₂) |
| Refutation of one-linear-primal-per-chamber | **CONFIRMED** (independent proof below) |
| T2b Lemma 0.1, Lemma 0.2, Lemma 0.3, Thm 2.1 | **CONFIRMED** |
| Thm 2.2 (D)/(G1)/(G0) transfer, σ*_P = σ*_all | **CONFIRMED** (two notational slips, below) |
| Cor 2.2a (log / no-log transfer) | **CONFIRMED** |
| Prop 2.4 (minimax form of (D); 1-D necessity; CE-B) | **CONFIRMED** |
| Prop 2.5, Thm 2.6 (interval [σ_lo, σ_hi]) | **CONFIRMED**; 2.6.1 with F-dominators of unknown sign correctly OPEN |
| CE-A, CE-B, CE-C, CE-D, Example 2.3 | **CONFIRMED** by hand |
| Thm 3.1 (a)(b)(c)(e), Props 3.2–3.4 | **CONFIRMED** |
| Thm 3.1(d) and §3 summary "finite K_S: exponent σ*(𝒫∖pair), changes iff the pair is needed" | **WRONG** (counterexamples below) |
| Thms 4.1, 4.2 (i)–(vi), 4.3 (incl. Ex (c) constant 9), 4.4, 4.5 | **CONFIRMED** (4.5(b′): minor hypothesis gap) |
| Prop 4.6 (i)–(iv), Prop 4.7 (a)–(c), slaving.py T ≍ n | **CONFIRMED**; Prop 4.6(v) is numerics, not PROVED |

## Checks that carry weight

**Thm A.** Bootstrap: with B_j = 2bn^{−δ_j} (δ_j > 0) or ε₀/2, ΠB^A ≤ max(2b,1)^{A_max}n^{−(A^{(m)}δ)_i} needs A ≥ 0
and B_max ≥ 1; each pair's constraint e_p + (A^{(m)}δ)_i ≥ δ_i + σ* then gives ẋ_i ≤ C₁n^{−δ_i−σ*}; closes for
t < min(b, ε₀/4)n^{σ*}/C₁. Upper: Φ = Σ_i y_i ln x_i; y_i ≥ y_im and all terms ≥ 0 give Φ̇ ≥ c₋Σ_p y_p e^{z_p} ≥
c₋e^{Σy_p z_p} (Jensen over pairs; different offsets harmless); w·u ≥ Σw_j⁺(ln a − d_j ln n) needs u_j < 0 (x_j < ε₀ < 1)
and monotone x (c ≥ 0 everywhere). Euler: S_i ≥ c₋e^{z_p} per term, then Jensen for the convex v ↦ ln(1 + c₋e^v). All sound.

**Thm B.** Lower: bootstrap with B_j = K on Z uses only the upper cap. Upper: Picard step with min(ε₀, ·), G_τ monotone
continuous on [0, d], Kleene descent to the gfp; a pre-fixed δ with δ_i > 0 is feasible for σ(Z), Z = zero set of δ,
at level τ, so g_i(τ) > 0 ⇒ τ ≤ L_i. The polylog window of T_i (i not first) is correctly left OPEN.

**Chamber refutation, independently.** Pairs: M = (1,2), e = r₁; M = (1,1), e = r₃; M = (1,−1), e = r₁+r₂+r₃;
M = (1,0), e = r₁+r₂. At the four generators the primal optimum is unique: (⅓,⅓), (½,0), (1,0), (⅓,⅓), all with σ = 1.
6g₁ + g₃ = 4g₂ + 3g₄ = (2,2,3), but 6δ¹ + δ³ = (3,2) ≠ (3,1) = 4δ² + 3δ⁴: no linear Δ. y = e₄ (w = (1,0)) gives the
value r₁+r₂+r₃ on all of 𝒦, so the cone is one chamber. Note: the replacement does **not** need triangulation for the
value: superadditivity σ(Σλ_l g_l) ≥ Σλ_l σ(g_l) holds for any finite generator set, so generator-wise pointwise
certificates plus one dual certify σ = a·r on any finitely generated cone. Simplicial cones matter only for a linear
primal selection.

**Thm 2.2.** Checked: γ_D bound on Q(w) (positive exponents use upper ends, negative ones the lower end (a/2)n^{−d_j},
including j = i); G1/G0 integrals ≤ K n^{−γ} over the horizon c n^{s̄}; variation of constants gives x_i ≥ (1−6η)x_i(0),
so the lower edge of Q(w) is never reached (first-exit argument, ODE and Euler); ŷ is a nondecreasing subsolution with
rate (c₋/4)Σ_Pτ(ŷ); Lemma 0.3 then beats the horizon since s̄ > σ̂. Step 5 (σ*_P ≤ σ*_all via the all-coherent selection
and a P-bootstrap below H) is valid. Slips: (i) in the displayed bound, a′^{Σw⁺} uses the **dual** w, not the envelope w;
(ii) the "LP-only box proof" should read σ*_P where it writes σ̂ (δ is P-optimal). Neither affects the result.

**Thm 4.3 on R2-G Ex (c).** (1): 11/10 + 2(−21/20) = −1 ≤ w₁; (2): ℓ = w₁ = −1 = −σ; s̄ ↓ 1 forces κ ↓ 1, giving
liminf T/(n ln n) ≥ d₂ − 1 = 9. On ẋ₁ = n⁻², ẋ₂ = x₁x₂ (T ≍ n√(2 ln n), checked from the closed form) condition (1)
needs s̄ ≤ 1 = σ, so no false log certificate exists there: consistent.

**Thm 4.2.** Bracket derivative, cases κ < d (coefficient (d − κ⁺)/c), κ = d (q⁻¹ln(1 + c/c₂)), κ > d, Euler e > 0
(f(λx) ≤ λ^p f(x), final run O_ρ(1)) and e = 0 (Σbx_k^q = O(1)): all verified.

## Errors and gaps

1. **WRONG: Thm 3.1(d), Prop 3.4 summary ("Changed: finite K_S … σ*(𝒫∖pair) … iff the pair is needed").** Missed by the
   author's referee (also in v1). The pair can move the deficits while it is on, so the system after sup K starts from
   new deficits d′ ≤ d. Counterexamples: (a) Euler x_{k+1} = x_k + x_k² + c·1[k = 0], c ∈ [c₋, c₊], d = 3: σ* = 0,
   σ*(𝒫∖pair) = 3 (pair needed), yet x₁ ≥ c₋ and T = O(1): exponent unchanged. (b) ODE ẋ = x² + n⁻¹1_{[0,1]}, d = 3:
   σ* = ½, σ*(𝒫∖pair) = 3, but x(1) ≈ n⁻¹ and T ≈ n: exponent 1, neither value. **Fix:** exponent =
   σ*(𝒫∖pair; d′), d′ = the log-deficits at sup K from |K| exact max-plus steps (valid at order level for coherent
   terms; |K| is n-independent); it lies in [σ*, σ*(𝒫∖pair)] (lower end: Thm 2.1). The "iff" holds when d′ = d.
   Engine impact: P450's K_S = {k < 1 + β₀/t} is exactly this case.
2. **GAP (minor), Thm 4.5(b′):** needs F ≥ 0 on [0, t], not only on [t − 1, t], for x(t − 1) ≥ −e^{−κ₋(t−1)}|x₀|.
3. **GAP (minor), Thm 4.3 in (S):** B_j for saturated w_j = 0 coordinates must be K₀, not 1.
4. **GAP (minor), Thm 4.4(b):** S_∞ sums F_l beyond the onset; define F after onset (capped model) or truncate S at T.
5. **Labelling:** Prop 4.6(v) and the slaving constant κ² are numerics; the verdict table's "PROVED" must not cover them.
6. **Spec conflict (serious for Task 6):** the spec's `onset_window(quantity, …)` reports σ* per quantity. σ* is the
   **first** onset only. For quantity i the exponent is L_i ≥ σ* (E3: σ* = 1, L₂ = 3), proved only for positive
   systems in (S), and without a log window.

## What the engine may rely on (corrected statements)

Model data per ray: pairs p = (i, m) with A^{(m)} ≥ 0, e_p ≥ 0, d > 0, all rational; ODE or unit-Euler increments.
- **LP and certificate.** σ(Z) = max{σ : δ ∈ [0,d], δ_Z = 0, e_p + M_pδ ≥ σ ∀p, row(p) ∉ Z}. Checker Cert(Z, δ, y): δ
  rational in the box with δ_Z = 0; y ≥ 0, Σy = 1, supp y ⊆ P_Z; accept iff min_{p∈P_Z}(e_p + M_pδ) = y·e +
  Σ_{j∉Z} d_j w_j⁺. Weak duality alone makes it sound. P_Z = ∅ ⇒ σ(Z) = +∞ (report, do not certify).
- **Lower bound, always (Thm 2.1):** any primal-feasible rational (δ, σ) over **all** pairs with |c| ≤ c₊ gives
  T_first ≥ c n^σ, for any signs, gates and seeds. A primal alone is a sound certificate.
- **Upper bound (Thm A / Remark A.3):** every pair has 0 ≤ c ≤ c₊ (stated: coefficients nonnegative) and a dual y
  supported on pairs with c ≥ c₋ (stated: alignment, k ∈ K_S with uniform density). Then T_first ≤ C n^{σ_Q} ln n with
  σ_Q the LP restricted to those pairs. Exact exponent iff σ_Q = σ*_all.
- **Signed / unsigned pairs (Thm 2.2):** a rational envelope (s̄ > σ̂, w) for all pairs and, per unsigned pair, (D) λ
  with γ_D > 0, or γ_G1 > 0, or γ_G0 > 0 (strict; report each margin, n₀ ≍ exp(C/γ)). Then σ*_P = σ*_all and the
  first-onset window holds. Without certificates: report [σ_lo, ∞) (σ_hi = ∞ is admissible, CE-A).
- **Log factor:** absent (Θ(n^σ*)) if Prop A.2's check passes (rational α > 0, M_pα ≥ 1 ∀p, exact pairs P′ with e = 0,
  M_pα = 1, A entries of P′ in {0} ∪ [1, ∞), every row has a P′ pair, activation closure of argmin d/α = [N]); present
  (Θ(n^σ* ln n)) if a Thm 4.3 certificate at σ = σ* passes (any signs) together with an upper bound. Otherwise report
  the window: T can sit strictly inside it (n√(2 ln n); Euler log log n). Cor 2.2a transfers both tests to the P-system.
- **Per quantity (Thm B):** positive systems, all c ∈ [c₋, c₊], (S) with both halves stated as an assumption (K_S need
  not be a half-line, so de-saturation is possible). Report the exponent L_i = max_{Z∌i} σ(Z) with T_i ≥ c n^{L_i}
  (one primal certifies the lower end); the upper end needs duals for all 2^{N−1} sets Z ∌ i. No polylog window.
- **Gates:** cofinite or periodic K_S (uniform density) → coherent, σ unchanged; finite K → item 1's corrected rule;
  static atoms → per-regime σ*(S(ζ)); zero-density or per-pair irregular gates → lower bound only.
- **e = 0 gain-1 rows:** Euler model only. Rational bounds on m = 1 + c: |m| ≥ ρ₋ > 1 → Θ(log n) growth (Thm 4.4(a));
  ½ ln n/ln r only under Thm 4.4(c)'s hypotheses (atomless CLT seed, forcing o(n^{−½}), drift a_n ln n → 0, threshold
  ε ≤ ε₁); |m| ≤ q < 1 → slaved, bracketed by the forcing (Thm 4.5); an interval for |m| containing 1 → undetermined.
- **Rays:** a pointwise certificate per rational ray. Concavity licenses σ*(Σλ_l r_l) ≥ Σλ_l σ*(r_l) between certified
  rays (a sound lower bound). Monotonicity in (A, e, d) gives exponent intervals from data intervals (two LPs).

## What the engine must not rely on

- σ* as the onset exponent of a given quantity (only of the first onset); the ln n window for later quantities.
- min d/α, the Perron rule, or Cor A.1 without a checked supersolution; Cor A.1 never applies with a forcing pair.
- Thm A's upper bound when any coefficient can be negative, even off the dual support (x² − x²).
- (D) at γ = 0, box-only certificates for per-quantity bounds after a partner saturates (CE-C), and F-dominators of
  unknown sign (Thm 2.6.1, OPEN). Per-quantity upper bounds with signed or gated terms: OPEN, refuse.
- The ODE model for e = 0 gain-1 terms (misses κ > 2 growth), any decision at |m| = 1, the constant κ², Prop 4.6(v).
- Concavity of L_i(r) or max_i L_i(r); a single linear primal per chamber.
- "Finite K_S ⇒ σ*(𝒫∖pair)" without recomputing deficits (item 1).
