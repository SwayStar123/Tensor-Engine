# P478 — G5: general necessity with zero pivots and transposes (answer, Opus)

Setting, limit, pivots, (H1), (a'-red), (H1-comp), (H2)(b), (H-cont) and "rate" are those of P449 §1. "Fast" means
O(n⁻ˢ) for every s at each fixed tolerance. Givens used (refereed or Lean-proved): P446b Thm 1.1B, Cor 1.1A
(= Lean `borel_feedback_constant` under `ConstantHyp`), Thm 2.1; G5a moment-free Borel master (Lean
`netsor_measurable_master_rate`); P449b2 Lemma T2.1, T2.2, T3.4-exp, T3.5-sharp (with the referee's fixes); P454 A1, A2,
A7, A10 (thin-set lemma), A11, A13, S11 (legal (H-cont) code moment). Steps that rest on something else are marked
**[unrefereed: …]**. No numerics were needed. Revised after the referee report `P478-referee-opus.md`; the changes are
listed at the end (§7).

## Verdict table

| # | Claim | Verdict |
|---|---|---|
| T1-E | Execution-level iff: every full-row (H1) test and every scalar at rate ⇔ fast constant-coefficient exactness R*ₙ at every zero pivot + (P-rate) on u_P + scalars at rate. Same in probability. | **PROVED** |
| T1-NG | No program-level iff: two programs with **identical vector instructions** (so identical frozen-register families, jointly as random fields, population and finite n) and identical laws of the full executed scalar vector, all maps (H-cont), identity scalar maps, opposite outcomes; both directions. | **PROVED** (T1 as an iff: **REFUTED**) |
| T1-S | Program-level sufficient condition (S\*): (H1) maps and moments, Φ continuous at θ*, constant-c* exact relation with a common null set for registers in causal Borel sets E_k ∋ θ* with P(θₙ ∉ E_k) fast. Strictly extends Cor 1.1A (example x² = ϑ1{ϑ∈ℚ}g¹). | **PROVED** |
| T1-D | Program-level **iff** on determining classes (Det): success ⇔ P(θₙ ∉ E′_k) fast at every zero pivot, E′_k the frozen reduced-relation set. (Det) holds for finite-rank register dependence with zero-null row features (e.g. analytic features), and for jointly real-analytic maps. In probability too. | **PROVED** (finite-rank case elementary; jointly analytic case uses standard o-minimal dimension theory, cited) |
| T1-G | General program-level necessary condition. The "∃ϑ exact" condition of the first draft is vacuous (ϑ = θ* always works). No informative general necessary condition is known beyond scalar rate; the gap is nonempty from both sides (T1-NG) and empty on (Det). | Gap: **PROVED**; informative necessary condition: **OPEN** |
| T2-U | Universal converse "(a'-red) fails non-degenerately on the frozen family ⇒ some (H1) test fails". | **REFUTED** (Q⁺: frozen relation fails at every register off a null hyperplane, frozen pivot positive, yet everything converges at rate; Φ = identity) |
| T2-D | Converse under (Det), at the **first** failing zero pivot: if k is the first zero pivot with P(θₙ ∉ E′_k) not fast, the bounded test 1{u_k ≠ c*·u_S} fails at rate (in-probability analogue likewise). The per-pivot form is false (referee's x⁴ = m·1{u₂=u₁}). | First-pivot form **PROVED**; per-pivot form **REFUTED** |
| T2-L | Converse for regular *scalar maps* alone (Lipschitz / analytic Φ). | **REFUTED** (Q⁺ uses Φ = identity); with continuous moments as well: **OPEN** |
| T2-PP | Per-program Regime II / III boundary is not program-level, even with affine vector maps (so (Det) holds): T3.5-sharp's failing program and a twin with identical frozen field and scalar law that converges. | **PROVED** (uses a row-varying form of A10, checked by the referee) |
| T2-C | Decoder-class boundary on the C3 family is program-level (law of the register αₙ): all decoders safe if ∀s∃C_s P(0<\|αₙ\|<e^{−C_s n}) fast; some decoder fails if P(0<αₙ≤τₙ) ≥ c n⁻ˢ eventually, τₙ ≥ e^{−6n log log n}. | **PROVED** (necessity part: adaptation of T3.5-sharp to random α, checked by the referee with the fixes now written in); window between the two scales **OPEN** |
| T3-NG | No program-level iff for MomBddFast under A11's other hypotheses. | **PROVED** (MomBddFast iff: **REFUTED**) |
| T3-S | Field form of A11: MomBddFast and the floor replaced by uniform-over-registers bounds on the frozen field on register sets carrying all but fast θₙ-mass. Discharged by A2 (jointly PL) and register splitting (C3 family). | **PROVED** (sufficient only) |
| T4 | VarDim: T1-E, T1-NG, T3-NG verbatim; T1-S, T1-D locally at each ratio and box-uniformly when the hypotheses hold at every ratio (constant zero pattern). Breaks at C5 (unbalanced) and at pattern jumps (C6) unless the hypotheses hold there. | T1-E, T1-NG, T3-NG: **PROVED**. T1-S, T1-D local and box versions: **sketch** |

## 0. Notation

Square class 𝒢 of P449 §1: matrices used in either orientation, Borel φ_k, ψ_ℓ, Borel Φ_ℓ continuous at θ*. "Class" of a
G-var = (matrix, orientation). For a zero pivot k, S_k := S_{X,k} (earlier same-class positive pivots), c*_k its limit
coefficients; q*_k = 0 forces d*_k = 0, so the limit relation is u_k = c*_k·u_{S_k} μ_K-a.s.

- **Success** Rate(𝒫): every jointly Borel test f(u;θ) of the full row u = u^{(K)} that is locally uniformly polynomially
  bounded and satisfies (H1) at (μ_K, θ*), and every scalar θ_{n,ℓ}, converges at rate. Rate_P(𝒫): the same in
  probability.
- **R\*ₙ** := {x_k(θₙ) = Σ_{a∈S_k} c*_{k,a} x_a(θₙ) as vectors in ℝⁿ, for every zero pivot k} (executed inputs).
- **(P-rate)**: every parameter-free Borel polynomially bounded g(u_P) converges at rate to E_{μ_P} g.
- **Frozen field**: P(ϑ)(W), the program with scalar instructions deleted and registers ϑ fed in, on the matrix draw W.
  The execution is P(θₙ)(W).
- ι*: the limit embedding u_P ↦ u (zero coordinates = c*-combinations, recursively). μ_K = ι*_# μ_P, and μ_P is
  equivalent to Lebesgue measure (P449 §1).
- **E′_k** := {ϑ ∈ B̄(θ*, r₀) : x_k(ι*u_P; ϑ) = Σ_{a∈S_k} c*_{k,a} x_a(ι*u_P; ϑ) for μ_{P_{k−1}}-a.e. u_P}. Borel by
  Tonelli (the integral of |difference| ∧ 1 is Borel in ϑ).

### Lemma 0.1 (fresh Gaussian count)

At any step k, on {L̂_kk > 0}, for every past-measurable b ∈ ℝⁿ, a.s. #{i : g^k_i = b_i} ≤ k.

*Proof.* By exact Gaussian resampling (P449b2 T2.1 step 1; A10, "exact resampling kernel"), conditionally on the past,
g^k = M + L̂_kk(I − P_U)E with M past-measurable, P_U the projection on the earlier opposite-class inputs, E ~ N(0, Iₙ)
independent. For i with (I − P_U)_ii > 0, g^k_i has a non-degenerate conditional Gaussian law, so P(g^k_i = b_i | past)
= 0. (I − P_U)_ii = 0 iff e_i ∈ range P_U; such e_i are linearly independent, so there are at most rank P_U ≤ k − 1. ∎

## 1. T1

### 1.1 Theorem T1-E (execution-level characterisation) — PROVED

For 𝒫 ∈ 𝒢 (no (H1) on the maps needed): Rate(𝒫) ⇔ (i) P((R\*ₙ)ᶜ) fast, (ii) (P-rate), (iii) every scalar at rate.
The same holds with "fast" replaced by "→ 0" and rate by convergence in probability.

*Proof (⇒).* (ii), (iii) are part of Rate(𝒫). For (i), induct over zero pivots k in program order, assuming exactness
fast at earlier ones. Let f_k(u) := 1{u_k ≠ c*_k·u_{S_k}}: bounded, Borel, parameter-free, E_{μ_K} f_k = 0. So P(avg f_k ≥
ε) is fast for every ε.

- On {L̂_kk > 0}, Lemma 0.1 with b = c*_k·u_{S_k} gives avg f_k ≥ 1 − k/n a.s. Hence for n ≥ 2k,
  P(L̂_kk > 0) ≤ P(avg f_k ≥ ½), fast.
- On {L̂_kk = 0} ∩ (earlier exactness), x_k lies in the span of earlier same-class inputs; earlier same-class zero-pivot
  inputs are c*-combinations of positive ones with S_m ⊂ S_k, so x_k = Σ_{a∈S_k} ĉ_a x_a and g^k = ĉ·g^{S_k}. Put
  v = ĉ − c*_k. The violating rows are exactly {i : v·u_{S_k,i} ≠ 0}. With Ĝ = avg u_S u_Sᵀ and M₄ = avg ‖u_S‖⁴,
  λ_min(Ĝ)‖v‖² ≤ vᵀĜv = n⁻¹Σ_{viol}(v·u_{S,i})² ≤ ‖v‖²(avg f_k)^{1/2} M₄^{1/2}.
  By success on the finitely many products u_a u_b and on ‖u_S‖⁴, outside a fast event Ĝ ⪰ (λ/2)I with
  λ = λ_min(E_{μ_P}u_S u_Sᵀ) > 0 (μ_P is equivalent to Lebesgue), and M₄ ≤ M. On {avg f_k < λ²/(16M)} this forces v = 0,
  i.e. g^k = c*_k·g^{S_k} = A^τ(c*_k·x_{S_k}). Since A is invertible a.s., x_k = c*_k·x_{S_k}. (S_k = ∅: g^k = 0 and
  x_k = 0.)

*(⇐).* On R\*ₙ, by induction g^k = c*_k·g^{S_k} for every zero pivot, so u_i = ι*u_{P,i} on every row. Let f be (H1) at
(μ_K, θ*) with envelope D_r and null set N. Pulling back by ι* gives envelope D_r∘ι* and the μ_P-null set ι*⁻¹N. On
R\*ₙ ∩ {‖θₙ − θ*‖ ≤ r} (fast by (i), (iii)):
|avg f(u_i;θₙ) − E_{μ_K}f(·;θ*)| ≤ |avg f(ι*u_{P,i};θ*) − E f| + avg D_r(ι*u_{P,i}) + C(avg 1_{ι*⁻¹N}(u_{P,i}))^{1/2}(avg(1+‖ι*u_{P,i}‖)^{2p})^{1/2}.
Each average converges at rate by (P-rate): the first to 0, the second to E D_r < ε/3 for small r, the third to 0. ∎

*Remarks.* (a) Success thus factors into exactness (a property of the coupling of θₙ with W), (P-rate) and scalars.
(b) R\*ₙ fast is the precise sense in which rank stability is necessary at **every** zero pivot for the full-row class;
in particular every inexact zero pivot (C3, T3.4-exp, T3.5-sharp, C2a with its θ-dependent coefficient) fails the T1
class through the test f_k, independently of any Regime II/III question.

### 1.2 Theorem T1-NG (no program-level iff) — PROVED

**Code.** Let χ : ℝ → K ⊂ [1,2] be the bounded, injective, monotone Borel code of P454 S11 (K compact, ℚ-linearly
independent). Then (1/N)Σ_j χ(y_j) over N distinct reals determines N and the set {y_j} (S11: the sets of N-point
averages are Borel and pairwise disjoint; Lusin–Souslin gives a Borel inverse). Write S(t) ⊂ ℝ for the decoded finite
set (∅ if t decodes nothing). {(u, t) : u ∈ S(t)} = ∪_N ∪_{j≤N} {t ∈ D_N, χ(u) = π_j dec_N(t)} is a countable union of
Borel sets (D_N the N-point averages, dec_N their Borel inverse), so (u, t) ↦ 1{u ∈ S(t)} is jointly Borel. The moment
avg χ(·) is (H-cont) (S11: monotone, countably many jumps). For Lean, use the existing code instead of χ:
`independentMoment` (= `dyadicCode ∘ squash`) with its oscillation envelope `CodeOscillation`, and decoding by
`code_decoding` (as `sampleCode` in `C3Decoder.lean`).

**Programs Q⁺, Q⁻.** Independent matrices A, B, C. Vector instructions, identical in both:
g¹ = A1, b¹ = B1, x³_i = φ(g¹_i; θ) := θ₁·1{g¹_i ∉ S(θ₂)}, g³ = C x³.
Scalar instructions: Q⁺: θ₁ = avg g¹, θ₂ = avg χ(g¹). Q⁻: θ₁ = avg b¹, θ₂ = avg χ(b¹).

1. *Same program-level data.* The vector instructions coincide, so the frozen field ϑ ↦ P(ϑ)(W) is the same random field
   (hence also the same per-ϑ laws and population laws). The full scalar vectors are (avg g¹, avg χ(g¹)) and
   (avg b¹, avg χ(b¹)), equal in law since g¹ =ᵈ b¹.
2. *Same population.* θ* = (0, Eχ(Z)); φ(·;θ*) = 0, so x³* = 0, q*₃ = 0: g³ is a zero pivot with S₃ = ∅ and relation
   x₃ = 0. Limit: N(0, I₂) ⊗ δ₀ on (g¹, b¹, g³).
3. *Hypotheses.* |φ(u′;θ) − φ(u;θ*)| ≤ |θ₁| ≤ r on B̄(θ*, r): φ is (H-cont) of degree 0 (hence (H1)); the moments are
   (H-cont); Φ = identity.
4. *Q⁺ succeeds.* θ₂ decodes {g¹_i} (rows distinct a.s.), so x³ = 0, g³ = 0. The rows (g¹_i, b¹_i, 0) are exactly iid
   N(0, I₂) ⊗ δ₀. Every (H1) test converges at rate (iid moment method plus the envelope), and so do the scalars
   (Gaussian mean; Hoeffding for the bounded code).
5. *Q⁻ fails.* θ₂ decodes {b¹_j}; a.s. no g¹_i lies in it, so x³ = θ₁1 with θ₁ = avg b¹ ≠ 0 a.s. Then g³ = θ₁C1 and
   avg 1{u₃ ≠ 0} = 1 a.s. against limit 0: not even in probability.
6. *Frozen (a'-red).* For ϑ₁ ≠ 0, x̂₃(·;ϑ) = ϑ₁ off the finite set S(ϑ₂): the reduced relation fails, the frozen pivot
   is ϑ₁² > 0, and P_W(frozen draw exact) = 0. Law(θₙ) gives {ϑ₁ = 0} mass 0. Both programs share this.

**Reverse direction (R⁺, R⁻).** Replace φ by θ₁·1{u ∈ S(θ₂)}. Now the frozen relation x̂₃ = 0 holds for **every** ϑ
off the ϑ-dependent finite set S(ϑ₂) (pointwise-in-ϑ (a'-red); the given (a'-red) needs a common null set and fails).
R⁻ (code of g¹) has x³ = θ₁1 and fails; R⁺ (code of b¹) has x³ = 0 and succeeds. Same frozen field, same scalar law.

**A pair failing an (H-cont) test.** The pair P^± of §3.1 (A7's spike gated by the same code) has the same structure:
P⁺ succeeds, P⁻ fails MomBddFast, so even the (H-cont) power test u⁴ separates programs with identical program-level
data.

*Conclusion.* No condition on (frozen-register family as a random field, law of θₙ) is necessary and sufficient for
Rate(𝒫), even within (H-cont) maps of degree 0, identity scalar maps and (H-cont) moments. This differs from A8 (whose
frozen maps differ off ϑ = θ*): here the frozen maps are literally equal. ∎

### 1.3 Theorem T1-S (program-level sufficient condition S\*) — PROVED

Assume P449 §1's standing conditions, every φ_k and ψ_ℓ (H1) at the full-row law (μ_{k−1}, θ*) (resp. (μ_{k_ℓ}, θ*)),
Φ_ℓ continuous at θ*. For each zero pivot k let E_k be a Borel set of register vectors that reads only the registers
available before column k (causal) and contains θ*, and let N_k be a μ_{k−1}-null Borel set with
x_k(u;ϑ) = Σ_{a∈S_k} c*_{k,a} x_a(u;ϑ) for all u ∉ N_k and all ϑ ∈ E_k ∩ B̄(θ*, r₀),
and P(θₙ ∉ E_k) fast. Then Rate(𝒫). If only P(θₙ ∉ E_k) → 0, then Rate_P(𝒫).

*Proof.* (θ* ∈ E_k costs nothing: the population relation at θ* holds μ_{k−1}-a.e. since q*_k = 0, so adding θ* to E_k
and the null set of that relation to N_k keeps the hypotheses.) Causality makes the patched map a legal gate. Patch the program: P̃ has φ̃_k(u;ϑ) := φ_k(u;ϑ) if ϑ ∈ E_k or ‖ϑ − θ*‖ > r₀, and
φ̃_k(u;ϑ) := Σ_a c*_{k,a}φ_a(u;ϑ) otherwise; all else unchanged.
- P̃ satisfies `ConstantHyp` (Cor 1.1A): the relation holds for u ∉ N_k and all ‖ϑ − θ*‖ ≤ r₀. φ̃_k is Borel (E_k
  Borel). It is (H1): off E_k, |φ̃_k(u;ϑ) − φ̃_k(u;θ*)| ≤ Σ|c*_a| D^a_r(u) + |c*·φ_a(u;θ*) − φ_k(u;θ*)|, and the last
  term vanishes for u ∉ N_k. Its population equals P's, since θ* ∈ E_k.
- `borel_feedback_constant` gives every (H1) full-row test and every scalar of P̃ at rate.
- Coupling on the same W: by induction over instructions, on Ωₙ := ∩_k{θₙ^P ∈ E_k} every column and scalar of P̃ equals
  P's. So P(P-deviation ≥ ε) ≤ P(P̃-deviation ≥ ε) + P(Ωₙᶜ). ∎

S\* strictly extends Cor 1.1A (E_k = ball). Example: g¹ = A1, ϑ = m = avg g¹, x² = ϑ·1{ϑ∈ℚ}·g¹, g² = Ax². Here
θ* = 0, x²* = 0, g² is a zero pivot with S₂ = {1} (the G-var g¹, input 1) and c* = 0, and x² is (H1) (|x²| ≤ r|u|). The relation
x² = 0 holds exactly for ϑ ∈ E = ℚᶜ ∪ {0}, with P(m ∈ ℚ) = 0, so S\* applies. `ConstantHyp` fails, because the relation
fails at rational ϑ → 0. The common null set cannot be dropped (R⁻). S\* is not necessary (Q⁺).

### 1.4 Theorem T1-D (program-level iff on determining classes) — PROVED

**Definition (Det).** For stage j ≤ K and class o, let 𝔉_{j,o} := {u_P ↦ Σ_{a≤j, cls(a)=o} β_a x_a(ι*u_P;ϑ) : β real,
ϑ ∈ B̄(θ*, r₀)} on ℝ^{|P_{j−1}|}. (Det) holds if every 𝔉_{j,o} has
- (Det-a) a determining number N₀ ≥ K: there is a Lebesgue-null **Borel** set 𝔑 ⊂ (ℝ^{|P_{j−1}|})^{N₀} such that for
  every (u¹, …, u^{N₀}) ∉ 𝔑, every member vanishing at all u^i vanishes a.e.;
- (Det-b) a common null set: the union over members vanishing a.e. of their nonzero sets lies in a Lebesgue-null Borel set.

**Lemma D1 (finite-rank, zero-null features).** Suppose x_a(u;ϑ) = Σ_l α_{al}(ϑ)h_{al}(u) with finitely many Borel h
and Borel α, and every function in span{h_{al}∘ι*} is either 0 a.e. or nonzero a.e. (ZN). Then (Det) holds with
N₀ = J, the number of features. ZN holds when the h_{al} are real-analytic on ℝ^{k−1} (h∘ι* is analytic, and a
nonzero analytic function on connected ℝ^d has a null zero set).

*Proof.* Members are ⟨w, H(u)⟩ with H = (h_{al}∘ι*) ∈ ℝ^J. Let V := {w : ⟨w,H⟩ = 0 a.e.} and
W_i(u¹..uⁱ) := {w : ⟨w,H(u^m)⟩ = 0, m ≤ i}. The set {W_{i−1} ≠ V, H(uⁱ) ⊥ W_{i−1}} is Borel (rank conditions). For fixed
u^{<i} with W_{i−1} ≠ V, pick w ∈ W_{i−1} ∖ V; its uⁱ-section lies in {⟨w,H⟩ = 0}, null by ZN. By Fubini it is
Lebesgue-null, so off a null set dim W_i < dim W_{i−1} until W = V, and W_J = V. The exceptional set, the union over i
of these Borel sets, is a Borel null set; this is (Det-a) with N₀ = max(J, K) (extra points only help). For (Det-b), take a
basis w¹..w^q of V and N = ∪_m{⟨w^m,H⟩ ≠ 0}. ∎

**Lemma D2 (jointly analytic).** If every φ_k is real-analytic on ℝ^{k−1} × B(θ*, r₀′) and r₀ < r₀′ (so registers
range over the closed sub-ball B̄(θ*, r₀) inside the analyticity domain), then (Det) holds with
N₀ = dim ϑ + (number of inputs) + 1, and (Det-b) holds with the empty set.

*Proof.* Members f_p, p = (ϑ, β), are analytic in (p, u). If f_p = 0 a.e. then f_p ≡ 0, which gives (Det-b). Let
Z_∞ = {p : f_p ≡ 0}, a closed set definable in ℝ_an on compact boxes (ϑ ∈ B̄(θ*, r₀), where f is analytic on a
neighbourhood). Fix compact boxes: K_m := {p : |p| ≤ m,
dist(p, Z_∞) ≥ 1/m}, and B_R. Let S := {(p, u¹..u^N) : p ∈ K_m, uⁱ ∈ B_R, f_p(uⁱ) = 0 ∀i}, which is ℝ_an-definable.
For p ∈ K_m, f_p ≢ 0 on connected ℝ^d, so its zero set in B_R has dimension ≤ d − 1, and the fibres of S have dimension
≤ N(d − 1). Hence dim S ≤ D + N(d − 1) < Nd for N > D (van den Dries, *Tame Topology*, Ch. 4, fibre and image dimension
bounds; ℝ_an is o-minimal, Gabrielov / van den Dries). The projection of S to u-space is definable, hence Borel, and has
dimension < Nd, so it is Lebesgue-null. The union over m and R is the Borel null set 𝔑. ∎ **[standard theory, not refereed here; not in Mathlib]**

**Lemma AC (absolute continuity of executed rows).** Assume (Det) and (H1) for the φ_k. Choose r₁ ≤ r₀ so that for
‖ϑ − θ*‖ ≤ r₁ the population Grams E_{μ_P}[x̂_a x̂_b(·;ϑ)] of the positive inputs of each class (up to each stage) are
positive definite. They are at θ*, and continuous in ϑ because (H1) plus polynomial bounds give x̂(·;ϑ) → x̂(·;θ*) in
L²(μ_P). Let n ≥ 2N₀ and G := R\*ₙ ∩ {‖θₙ − θ*‖ ≤ r₁}. Then for every fixed I ⊂ [n] with |I| ≤ N₀, the measure
B ↦ P(G ∩ {(u_{P,i})_{i∈I} ∈ B}) is absolutely continuous with respect to Lebesgue measure.

*Proof.* Induct over columns with prefix events G′_j := (exactness at zero pivots < j) ∩ {registers read up to
column j within r₁}. G′_j is measurable for the past ℱ_j⁺ at the time column j is formed, and G ⊂ G′_{j+1} ⊂ G′_j. A
zero pivot j adds no positive coordinate (g^j = c*·g^{S_j} on G′_{j+1}). At a positive pivot j:
1. L̂_jj > 0 a.s. on G′_j: otherwise x_j = ĉ·(earlier same-class positive inputs) on all rows, so a member of
   𝔉_{j,cls(j)} with coefficient 1 at j vanishes at the reduced rows of a fixed N₀-set I′. By the induction hypothesis
   and (Det-a) it vanishes a.e. a.s., so the population Gram at θₙ is singular, which contradicts ‖θₙ − θ*‖ ≤ r₁.
2. (I − P_U)_{II} ≻ 0 a.s. on G′_j: otherwise some v = Σ_t β_t x_t ≠ 0 (positive opposite inputs; opposite zero pivots
   are exact, hence in their span) is supported on I and vanishes on an N₀-set I″ ⊂ [n] ∖ I. By (Det-a) and AC on I″
   rows, the member vanishes a.e., so the opposite Gram is singular, a contradiction.
3. Conditionally on ℱ_j⁺, on G′_j ∩ {1, 2}, (g^j)_I ~ N(m_I, L̂²_jj(I − P_U)_{II}) is non-degenerate (Lemma 0.1's
   representation). The product of the past density and this conditional density gives AC on the I-rows up to j. ∎

**Theorem T1-D.** Assume P449 §1's standing conditions, (H1) for every φ_k and ψ_ℓ, Φ continuous at θ*, and (Det).
Then
Rate(𝒫) ⇔ for every zero pivot k, P(θₙ ∉ E′_k) is fast,
and Rate_P(𝒫) ⇔ P(θₙ ∉ E′_k) → 0 for every zero pivot k.

*Proof.* (⇐) Apply S\* with E_k = E′_k ∩ B̄(θ*, r₀). On E′_k the relation holds a.e., and by (Det-b) off one null set
N_k for all ϑ ∈ E′_k simultaneously. In full-row coordinates use Row(k−1) ∖ ι*(ℝ^{|P|} ∖ N_k): Borel (injective linear
image) and μ_{k−1}-null, since μ_{k−1} = ι*_#μ_P. (⇒) T1-E gives R\*ₙ fast, and scalar convergence puts θₙ in B̄(θ*, r₁) outside a
fast event. On G (Lemma AC), the executed relation x_k(θₙ) − c*·x_{S_k}(θₙ) = 0 holds on all rows, in particular on a
fixed N₀-set of reduced rows. A Lebesgue-null set of tuples has P(G ∩ ·)-measure 0, so a.s. on G the relation function
at (θₙ, c*) vanishes a.e., i.e. θₙ ∈ E′_k. Hence P(θₙ ∉ E′_k) ≤ P(Gᶜ), which is fast (→ 0 in the probability
version). ∎

*Scope.* The scalar instructions are arbitrary: Borel code moments and continuous-at-θ* decoders are allowed. (Det)
excludes exactly the mechanism of T1-NG, in which a register steers the rows onto a ϑ-dependent exceptional set. Any
finite-rank analytic dictionary qualifies, e.g. φ = Σ_l a_l(θ)h_l(u) with polynomial or tanh/GELU/exp features and
coefficients continuous at θ*. So do jointly analytic maps such as tanh(θu) or u·σ(θ₁u + θ₂), given local polynomial
bounds on φ and ∇_θφ (which give (H1)). ReLU-type features violate ZN (relu(u) − u vanishes on a half-line), and that
is where 3.2-type zero-pivot leakage lives.

### 1.5 Program-level necessary conditions and the gap

- **The first draft's N_field is vacuous.** It asked for some register ϑ near θ* at which the frozen draw P(ϑ)(W) is
  c*-exact. The witness ϑ = θ* always works: P(θ*) is moment-free Borel, so by Thm 2.1 its exact limit relations hold on
  every row at every rate. The condition carries no information and is withdrawn.
- **What is known to be necessary in general.** The scalars must converge at rate (a condition on Law(θₙ)), and the
  data at θ* (frozen population, zero pattern) must be well defined, which the standing hypotheses already make
  automatic. Beyond that, the only general program-level necessary condition I can state is tautological: the
  program-level data are realised by *some* succeeding coupling of θₙ with W. Q⁺ shows that nothing about E′_k, and no
  frozen exactness of any kind, is necessary outside (Det). **No informative general necessary condition is known
  (OPEN).**
- **Gap.** Q⁺ (succeeds, violates S\*) and Q⁻ (fails) have identical program-level data, so the gap between S\* and any
  program-level necessary condition is nonempty from both sides and cannot be closed by a program-level criterion. On
  (Det) classes N_law := {P(θₙ ∉ E′_k) fast ∀k} satisfies N_law = S\* = success (T1-D): the gap is empty.
- **Source of the gap.** The execution's own registers hit a ϑ-dependent exceptional set of the frozen maps. This needs a
  register carrying row-level information (a Borel code moment) and non-determining frozen maps.

## 2. T2: necessity of reconstruction at a zero pivot

### 2.1 Universal converse — REFUTED

Q⁺ (§1.2) has a zero pivot at which the frozen family fails (a'-red) in the strongest frozen sense: for every
register with ϑ₁ ≠ 0 the frozen pivot is ϑ₁² > 0 and the frozen draw is inexact with probability 1, and θₙ lies in
that region with probability 1. Yet every full-row (H1) test, moment and scalar converges at rate. Its scalar map is
the identity (Lipschitz, analytic) and its moments are (H-cont). So no regularity of Φ alone yields a converse; the
obstruction sits in the joint (u, ϑ) behaviour of the vector map plus a code moment.

### 2.2 Strongest true converse — PROVED at the first failing pivot

**The per-pivot form is false** (referee). Take g¹ = A1, m = avg g¹, g² = A(1 + m g¹), b¹ = B1, x⁴ = m·1{u₂ = u₁},
g⁴ = Bx⁴. All maps are (H-cont) (|x⁴| ≤ |m|). (Det) holds by D1, since the feature 1{u₂=u₁}∘ι* ≡ 1. Here E′₄ = {0} and
P(m = 0) = 0, but u₂ ≠ u₁ on every row, so x⁴ = 0 and f₄ passes. The failing test is f₂.

**Theorem T2-D.** Under T1-D's hypotheses, let k be the **first** zero pivot with P(θₙ ∉ E′_k) not fast. Then
f_k = 1{u_k ≠ c*_k·u_{S_k}} does not converge at rate. If instead k is the first zero pivot with
limsup P(θₙ ∉ E′_k) > 0, then f_k does not converge in probability. Consequently, for every zero pivot k with
P(θₙ ∉ E′_k) not fast, some f_m with m ≤ k fails.

*Proof.* Let 𝒫_{<k} be the prefix up to, but excluding, column k, with the scalar instructions before column k. Its
zero pivots m < k have P(θₙ ∉ E′_m) fast, so 𝒫_{<k} succeeds by T1-D (⇐). By T1-E (⇒), exactness at every m < k holds
outside a fast event, and so do the registers read by φ_k and φ_{S_k} lying within r₁ of θ*. Call this event G′_k. By
Lemma AC on the prefix, the reduced rows up to column k − 1 are AC on every fixed set of ≤ N₀ rows, restricted to G′_k.
On G′_k ∩ {θₙ ∉ E′_k}, a.s.:
- if L̂_kk > 0, Lemma 0.1 gives avg f_k ≥ 1 − k/n;
- if L̂_kk = 0, then x_k = ĉ·x_{S_k} on all rows. By AC on a fixed N₀-set and (Det-a), the relation with (θₙ, ĉ) holds
  a.e. The population Gram of x̂_{S_k}(·;θₙ) is positive definite, so ĉ = c_k(θₙ). Since θₙ ∉ E′_k, ĉ ≠ c*_k. Then
  g^k = ĉ·g^{S_k}, and the rows satisfying u_k = c*·u_S are those with v·u_{S,i} = 0, v = ĉ − c* ≠ 0. A fixed
  |S_k|-set of rows (|S_k| ≤ K ≤ N₀) lies on a common hyperplane only on the null set {det = 0}, so at most |S_k| − 1
  rows comply and avg f_k ≥ 1 − K/n.

Hence P(θₙ ∉ E′_k) ≤ P(G′_kᶜ) + P(avg f_k ≥ ½) for n ≥ 2K. The first term is fast, so if f_k converged at rate,
P(θₙ ∉ E′_k) would be fast, a contradiction. The in-probability case is the same with "fast" replaced by "→ 0", using
T1-D (⇐) in probability for the prefix. The last sentence follows by taking the first failing pivot m ≤ k. ∎

The converse is sharp: the matching sufficiency is T1-D, whose iff over all zero pivots is unaffected by the referee's
example. In the C3 prefix and its transposed variants (g¹ = A1, optional
h = Aᵀ1, g² = A(1 + m g¹)) the maps are analytic, E′₂ = {ϑ = 0} and P(mₙ = 0) = 0, so the full-row class fails surely.

Without (Det), the true converse is execution-level: T1-E(i). Open: whether continuous moments and continuous Φ (no
codes) give a converse for arbitrary Borel φ. A coarea argument on the fibres {avg ψ = t} suggests yes, but it needs
row AC without (Det), which is circular at positive pivots with zero innovation.

### 2.3 The per-program Regime II / III boundary is not program-level — PROVED

Let P_III be T3.5-sharp's program for a super-exponential αₙ (dyadic-block version, Part 3), with the referee's fixes.
Add an independent copy b¹ = B1, b² = B(1 + ϑ_α b¹) to its vector instructions, with b² reading the same register ϑ_α
as g² = A(1 + ϑ_α g¹). In P_III the scalars (m, θ₁, α̃, θ₂, θ₄) are computed from (g¹, g²) as in T3.5-sharp. The twin T
computes the same scalar instructions from (b¹, b²). The vector instructions are identical, and the scalar vectors are
equal in law by the A ↔ B symmetry. P_III fails (1_U(u₃)). **T succeeds:**

1. α̃ = αₙ outside a fast event, θ₄ is σ(B)-measurable, and g² = g¹ + αₙy, g³ = c(y + αₙz) with y = Ag¹, z = Ay and
   c = 1 + θ₄ independent of A. The joint program (g¹, y, z, b¹, Bb¹) is moment-free with pivots → 1 fast, so G5a gives
   (P-rate) and MomBddFast for it.
2. (H1)+(H2)(b) tests reduce, by the envelope argument of A11 (rms gaps ‖g² − g¹‖, ‖b² − b¹‖ → 0 fast, moments bounded),
   to Borel F₀(g¹, g³, b¹) evaluated at the actual rows.
3. Compare avg F₀(g¹, c(y + αₙz), b¹) with avg F₀(g¹, y, b¹). By Lusin, take compact K ⊂ [−R,R]³ with F₀|_K continuous
   and Leb(complement) ≤ v. Rows outside the box: few, by moments. Rows with (g¹, y, b¹) ∉ K: few, by (P-rate). For the
   rest, condition on B. The bad set for row i is H_i = {(x,y,z) : (x, c(y + αₙz)) ∈ S_i}, where S_i is the section
   of Kᶜ at b¹_i, and vol H_i ≤ 2R·Leb(S_i)/c. Rows with Leb(S_i) > √v have b¹_i in a set of Lebesgue measure ≤ √v
   (Markov), so they are few by (P-rate) of b¹. The others have vol H_i ≤ 4R√v. A10, applied to the A-program (g¹, y, z)
   (its G-event is fast) with **row-varying** deterministic sets H_i given B, makes their hit frequency small outside an
   O(e^{−cn}) event **[unrefereed: A10's proof bounds each row's comparison hit probability by D₀|H_i| and multiplies
   over the chosen rows; nothing uses H_i = H]**. On the remaining rows the two evaluations differ by at most
   ω_K(|c − 1||y_i| + c|αₙ||z_i|), which is small.
4. avg F₀(g¹, y, b¹) → E F₀ at rate by G5a. Scalars: |θ₂| ≤ |m|, and |θ₄| is below any fixed tolerance at rate.

So a fixed program with super-exponential innovation can succeed or fail depending only on the coupling. The vector maps
here are affine, so (Det) holds: for the (H2)(b) class, even (Det) does not make the per-program boundary
program-level, unlike the full-row class (T1-D). A12/S12 showed
floors are not necessary; this shows no program-level datum decides the per-program Regime III. ∎

### 2.4 Decoder-class boundary on the C3 family — PROVED, with a window

Family: g¹ = A1, a register αₙ ∈ σ(g¹) → 0 at rate, g² = A(1 + αₙg¹), a register θ₄ ∈ σ(g¹, g²) → 0 at rate,
g³ = (1 + θ₄)Ag², with (H1)+(H2)(b) maps, moments and tests.

(i) If ∀s ∃C_s: P(0 < |αₙ| < e^{−C_s n}) = O(n⁻ˢ), then every member, i.e. every decoder, satisfies the (H1)+(H2)(b)
rate.
*Proof.* MomBddFast holds directly (T3.4-exp step 1). When αₙ ≠ 0, L̂₃₃ ≥ |αₙ|/8 outside a fast event (T3.4-exp); when
αₙ = 0, L̂₃₃ = ‖P_{1⊥}g¹‖_{2,n} → 1. So the ∀s∃C_s floor holds, and A11 (with A13's quantifier order) applies. ∎

(ii) Let τₙ := δ_j/(64n²L_j) for n ∈ [2^j, 2^{j+1}), with T3.5-sharp Part 3's constants, so τₙ ≥ e^{−6n log log n}
eventually. If P(0 < αₙ ≤ τₙ) ≥ c n⁻ˢ for all large n, then some legal decoder (continuous at the limit, (H1), (H2)(b))
gives P(avg 1_U(g³) = 1) ≥ (c/2)n⁻ˢ eventually, with γ(U) < 1/100.
*Proof.* Use T3.5-sharp's U from Part 3 (dyadic blocks: δ_j, L_j fixed per block [2^j, 2^{j+1})), so U does not depend
on n. Take the decoder Φ_dec(m, θ₂, α) with α as an explicit scalar argument (scalar maps may read any earlier scalar).
It has a **branch for every n ≥ 100**: if e^{−n} < |m| ≤ log n/√n, θ₂/m decodes an n-point code (n is recovered from
the disjoint decoding sets) and 0 < α ≤ τₙ, decode the rows (u_{1,i}, u_{2,i}), set v_i = (u_{2,i} − u_{1,i})/α, and
output the rational selector θ̂ with block constants (L_j, δ_j), max-distance form per the referee. Otherwise output 0.
Continuity at the limit holds because |m| → 0 forces the active branch n → ∞, and every branch output is below 1/n.
On the active branch v = Ag¹ exactly.

The success event is the intersection of:
- Z_tent(Ag¹) > 0: by the referee's conditional fix of step 2, P(Z_tent(Ag¹) > 0 | g¹) ≥ 1 − 3/(2n) − o(1) on good g¹;
- ‖A‖_op ≤ 3 and ‖Ag¹‖₂ ≤ 2√n: handled conditionally on g¹. Write A = Ã + (g¹ − Ã1)1ᵀ/n with
  Ã := A(I − 11ᵀ/n) independent of g¹. Then P(‖A‖ > 3 | g¹) ≤ P(‖Ã‖ > 2.5) ≤ e^{−cn} whenever ‖g¹‖/√n ≤ 1.2, and
  likewise for ‖Ag¹‖₂;
- the m-range, distinctness and ‖g¹‖ events, which are fast.

Step 4's inclusion uses only α ≤ τₙ and these bounds. Since αₙ is σ(g¹)-measurable, the indicator factors out:
P(avg 1_U(g³) = 1) ≥ E[1{0<αₙ≤τₙ}·(1 − 3/(2n) − o(1) − e^{−cn})] − O(n^{−s−1}) ≥ (c/2)n⁻ˢ. ∎

So the class boundary depends only on Law(αₙ), a program-level datum. Open window: mass on (τₙ, e^{−Cn}) for every C.

## 3. T3: program-level discharge of MomBddFast

### 3.1 Theorem T3-NG — PROVED

Take A7's program: seed columns V = C_V1, U = C_U1, m = avg V, w_i = (m² − |U_i|)₊, g = Aw, h = Aᵀ(sgn(g)|g|^{1/8}).
A7's mask 1{d_i ≠ 0} equals 1 a.s., so this agrees a.s. with A7, for which mom₄(h) ≥ c n^{1/4} with probability bounded
below. Add a column U′ = C_{U′}1 and gate: w_i = (θ₁² − |U_i|)₊·1{U_i ∉ S(θ₂)}. P⁺: θ₁ = avg V, θ₂ = avg χ(U).
P⁻: θ₁ = avg V, θ₂ = avg χ(U′).

- Identical vector instructions. The scalar laws (avg V, code U) and (avg V, code U′) are equal (V ⫫ U, U′).
- A11's other hypotheses hold in both. Positive pivots are the seeds with pivot exactly 1; g, h are zero pivots. The
  gate satisfies |w| ≤ θ₁² (H1)/(H-cont). sgn·|·|^{1/8} has oscillation envelope r^{1/8} in the zero coordinate,
  hence (H2)(b). The moments are (H-cont).
- P⁺: w ≡ 0, so g = h = 0. The rows (V, U, U′, g, h) are iid N(0, I₃) ⊗ δ₀ ⊗ δ₀, and MomBddFast and the full conclusion hold.
- P⁻: the gate is 1 a.s., which is A7's program: MomBddFast fails, even in probability.

So MomBddFast (and A11's conclusion) is not a function of program-level data under A11's other hypotheses. The pair is
also a T1 pair separating an (H-cont) power test. ∎

### 3.2 Theorem T3-S (field form of A11) — PROVED

Under A11's hypotheses except MomBddFast and the floor, suppose there are Borel register sets Θₙ with
P(θₙ ∉ Θₙ) fast and, with outer probability P*:
- (FieldMom) ∀k, r ∃M: P*(∃ϑ ∈ Θₙ ∩ B̄(θ*, ρ) : mom_{2r}(g^k(ϑ)(W)) > M) fast;
- (FieldFloor) ∀ positive pivot j, ∀s ∃C_s: P*(∃ϑ ∈ Θₙ ∩ B̄ : L̂_jj(ϑ)(W) < e^{−C_s n}) = O(n⁻ˢ).

Then every (H2)(b) test, moment and scalar converges at rate.
*Proof.* The executed column is g^k(θₙ)(W), so on {θₙ ∈ Θₙ ∩ B̄} (fast) the executed moments and pivots obey the
bounds. That is MomBddFast plus A11's floor; apply A11. ∎

Discharges:
- (FieldMom) with Θₙ = ball: A2 (jointly PL, any degree, compact registers) and A3 (Hölder in θ). (For PL maps, A1
  already gives MomBddFast directly; the field form adds nothing there.) Hence:
  **locally jointly PL φ (any degree, any transposes) + (H-cont) ψ + continuous Φ + the floor ⇒ A11's conclusion for
  all (H2)(b) Borel tests.**
- (FieldFloor) by register splitting. In the C3 family take Θₙ = {|ϑ_α| ≥ e^{−Cn}}. There
  L̂₃₃(ϑ) = |1 + ϑ₄||ϑ_α|·s₂‖Pa₂‖_{2,n}, and the W-factors do not depend on ϑ.

Not necessary (sketch): the field sup can see future matrices. A register read by g² = Bφ(g¹;ϑ) with φ decoding any vector lets
sup_ϑ mom(Bx(ϑ)) blow up, while every adapted execution is safe. T3-NG shows nothing program-level is necessary for
non-PL Borel maps. Open: whether (Det) programs with zero-null but non-PL features (e.g. sgn·|u|^γ) have MomBddFast
decided by Law(θₙ) and the frozen pivots q_j(θₙ).

## 4. T4: VarDim (balanced boxes, source normalisation)

- **T1-E.** Same proof. Lemma 0.1 holds per output class: a new class-c column is M + L̂(I − P_U)E with a class-c
  Gaussian E of variance σ²/n_d, and at most rank P_U rows have zero conditional variance. The Gram argument runs on
  class windows. Local tails along ratioFilter, uniform on 𝓑_R when the local statement holds at every ratio (finite
  cover, as in A4).
- **T1-NG, T3-NG.** Immediate: one-class instances.
- **T1-S (sketch).** Locally at a ratio ρ: the same patch, with P446b Thm 3.1 (Lean `vardim_feedback_local`, exact
  reconstruction hypothesis) in place of Cor 1.1A. Box-uniformly: P446b Thm 3.2–3.3 (`vardim_feedback_box`). Not
  completed: the patch at ratio ρ uses B̄(θ*(ρ), r₀). One ρ-independent patch needs E_k and the patch region over the
  union of these balls, and needs Thm 3.3's constancy of the zero pattern and c* to be re-proved for the patched
  program.
- **T1-D (sketch).** Lemma AC carries over per class with the class-window Gaussian kernel, and (Det) is ρ-independent
  (the μ_P(ρ) are equivalent), so the local iff should hold at each ratio, and the box iff under a constant zero
  pattern. Its sufficiency half inherits the T1-S gap above.
- **Where it breaks.** (a) Unbalanced widths: C5 already defeats the sufficiency side, although Lemma 0.1 and T1-E's (⇒)
  survive. (b) At a ratio where the zero pattern jumps (C6, C7: q*₃(ρ) = (ρ − 3/2)²ρ), E′_k(ρ) and c*(ρ) change, so the
  box statement needs the local hypothesis at the jump ratio itself; it cannot be inferred from neighbours. Lean: needs a
  VarDim `ConstantHyp` patch lemma.

## 5. Lean plans (PROVED items)

Vocabulary: `Proofs/BorelFeedback/` (`Pivots.lean`: `ConstantHyp`, `HybridHyp`, `Program.exact`, `TestRate`; `Master.lean`:
`borel_feedback_master`, `borel_feedback_constant`; `CodeDecode.lean`, `DyadicCode.lean`, `GaussianColumn.lean`).

- **T1-E** `borel_feedback_exec_iff (h : Standing P K) : ((∀ F, Measurable F → H1 (P.pop K).law (P.pop K).θ F → TestRate P (fun _ => univ) F) ∧ ScalarRate (k := K) P (fun _ => univ)) ↔ (P.badRate K (fun n => {G | ¬ P.execExact G}) ∧ P.PRate K ∧ ScalarRate (k := K) P (fun _ => univ))`
  (`execExact`, `PRate` are new definitions, per the referee's §2).
  Missing: Lemma 0.1 (from the resampling kernel in `ProgramResampling` / StableDegree `resampleGen_joint`, plus a rank
  count of leverage-one rows), the subset-Gram lemma, and transfer along `frozenEmbed`. About 700 lines.
- **T1-NG** `borel_feedback_no_program_iff : ∃ Q⁺ Q⁻, Q⁺.mat = Q⁻.mat ∧ Q⁺.tr = Q⁻.tr ∧ Q⁺.φ = Q⁻.φ ∧ law(Q⁺.scalars) = law(Q⁻.scalars) ∧ Success Q⁺ ∧ ¬Success Q⁻` (and R^±).
  Reuses `code_decoding`, `independentMoment`, `CodeOscillation`, `gaussianColumn_injective_ae`, `gaussianColumn_mean_ne_zero`.
  Missing: the decoded-set membership map is Borel (a countable union). Q⁺ agrees a.s. with the program φ₃ ≡ 0, which
  satisfies `ConstantHyp`. About 400 lines.
- **T1-S** `SupportHyp` (= `ConstantHyp` with `t ∈ E k`, `MeasurableSet (E k)`, causal `E k`, θ* ∈ `E k`, plus `P.badRate {θ ∉ E}`), `Program.patch`, `ConstantHyp (P.patch E)`,
  and a run-agreement lemma, then `borel_feedback_constant`. About 450 lines.
- **T1-D** (finite-rank route) Lemma D1 (dimension drop by Fubini), Lemma AC (non-degenerate Gaussian on row subsets:
  density of N(m, Σ) with Σ ≻ 0, plus the induction), assembly. Missing in Mathlib: null zero sets of nonzero
  real-analytic or polynomial functions on ℝ^d (about 250 lines by induction on d with 1-D isolated zeros). About
  1,300 lines. The jointly analytic route (D2) needs o-minimal dimension theory: not recommended.
- **T2-PP** Needs T3.5-sharp, A10 with row-varying sets, and G5a in Lean. A10 is the critical item (P454 referee: state
  the killed-kernel domination first). About 1,500 lines after A10.
- **T2-D** (first-pivot form) on top of T1-D: about 200 lines.
- **T2-C (i)** An instance of A11, once A11 is in Lean (about 150 lines). **(ii)** with T3.5-sharp: about 400 lines.
- **T3-NG** A7's one-spike estimate (Gaussian counting, "safe to formalise now") plus the gate: about 650 lines.
- **T3-S** A reduction lemma over A11, with A2 from `vardim_initial_scalars_balanced_rate_identity_holds` for the PL
  discharge: about 120 lines plus A11.

## 6. Most valuable next result

1. **A program-level Regime II theorem on (Det) classes.** For analytic or finite-rank zero-null programs, show that
   A11's floor and MomBddFast follow from Law(θₙ) and the frozen population pivots q_j(θₙ) (e.g. ∀s∃C_s
   P(q_j(θₙ) < e^{−C_s n}) fast). This would make A11 a program-level theorem exactly where T1-D already gives the iff
   for the full-row class. The crux is a uniform lower bound L̂_jj(ϑ)(W) ≳ q_j(ϑ)^{1/2} on a fast event, near the
   analytic zero set of q_j: a Łojasiewicz inequality for random analytic families.
2. Formalise T1-E and T1-S. Together with `borel_feedback_constant` they give Lean the full-row characterisation modulo
   exactness, and S\* covers the practical case where registers stay in an exactness set (e.g. a gated update whose
   gate is exactly 0 on the register support).

## 7. Changes after the referee report

- T2-D: the per-pivot converse was false (referee's x⁴ = m·1{u₂=u₁}). It is restated at the first failing zero pivot,
  with the referee's proof checked and written out. T1-D's iff is unaffected.
- T1-G: N_field withdrawn as vacuous (ϑ = θ* is always a witness). I now say plainly that no informative general
  necessary condition is known.
- T1-NG: the decoded-set graph is a countable union. The Lean route uses `independentMoment`, `code_decoding` and
  `CodeOscillation`.
- T1-S: E_k must be causal and contain θ*. Added the strictness example x² = ϑ1{ϑ∈ℚ}g¹.
- T1-D: the (Det-a) exceptional tuples lie in a Borel null set; D2 restricts ϑ to a closed sub-ball; N₀ ≥ K; n ≥ 2N₀.
- T2-C (ii): the decoder takes α as an argument and has a branch at every n; ‖A‖ is handled conditionally on g¹.
- T2-PP: noted that (Det) holds there. T3-S: noted that the PL discharge is A1 itself. T3-NG: P⁺ limit corrected.
- T4: VarDim T1-S/T1-D downgraded to sketches, with the missing step named.
- Lean: T1-E now carries `Standing P K`; SupportHyp names causality and θ* ∈ E_k.
