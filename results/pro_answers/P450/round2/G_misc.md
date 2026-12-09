# P450 round 2 — R2-G: smaller open items of round 1

> **Status note.** Some verdicts here are superseded by later P450 parts; `../../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

Scripts: `P450/scripts/round2/g/` (`onset_lp.py`, `built_share.py`, `muon_mp.py`, `lion_dead_vector.py`; the training
run log is `train_out.txt`). Every number below was computed by these scripts, except those marked "referee", which come
from `P450/scripts/round2/ref_g/` (`P450/referee/G_misc_referee.md`). Revised after the referee pass (see the end).

## Verdicts

| # | Item | Verdict |
|---|---|---|
| 1 | T3 Conj 5.4 (T = Θ(n^{min d_i/α_i})) | **REFUTED** (irreducible A, α > 0; examples 1.4). **Replacement PROVED** (Thm 1.1): c·n^{σ*} ≤ T ≤ C·n^{σ*} log n for every A ≥ 0, where σ* is an explicit LP value. Both bounds are attained. The conjecture's exponent is right iff an LP dual certificate exists (Cor 1.2); a Θ(n^{σ*}) criterion is Prop 1.3. Prop 5.2 checked: correct. The d = (1,2) slopes reach 0.5038 and 0.5012 at n = 10⁵, 10⁶, and T/n^{½} → U* = 2^{1/4}Γ(¼)²/(4√π) = 2.204879 |
| 2 | W₀·Δx_built liveness, fan_in = κ·fan_out | **PROVED: live** (Thm 2.1). Exact decomposition at finite width. ρ_op → √(β² + 1/κ)/(1 + κ^{−½}), with β = 1 (SGD, Muon B = 1) and √(2/π) (sign, Adam step 1, Lion step 1). With g independent of W₀: exact limits, bounded below uniformly in κ ≥ 1. With forward coupling: lower bounds (SGD for all κ, sign for κ ≥ κ₀). ρ_op (equivalently gain/√κ) is the right statistic, since §2.3's Frobenius ρ → 0 for every b. The engine's built share 0 is attained in exponent in this scope, not just a worst case |
| 3 | Muon τ* = 0 from a dead whole vector | **PROVED** (Thm 3.1). At fixed batch the momentum has rank ≤ r, not a Gaussian matrix: the reduction is exact with the fields' Gram matrix. The own-update descent cosine is ≤ −c_{K,r} < 0 deterministically. **Multilinear** reads of ΔW have limits in law if finitely many field moments converge jointly ("if" only). **Nonlinear** continuations of ΔW·x need the joint row law of the field with the program (vector-level CLT): **OPEN**. MP version (stable rank → ∞): Frobenius-normalised NS_K → a^K·identity (normalised SGD), cosine → 1 |
| 4 | T1a.6: training realisation of classes (iii)/(iv) | **Class (iv) PROVED: realised** (Thm 4.1). **Class (iii): not exhibited (OPEN).** Two-layer net with a skip connection and a zero-init hidden matrix, leaky relu, trained by Lion at batch 1. At step 2 the hidden preactivation is a zero-limit vector with an infinite-rank Gaussian-process fluctuation, read by the activation kink. The step-2 gradient norm converges in law to a non-degenerate random variable (referee's exact sd 0.1512). Scope: the data subvariety ξ₃ ⊥ ξ₁, ξ₂ (generic inputs restore NA); minibatch 1 cycling through 3 fixed inputs; only the gradient-norm read is random (the loss f³ looks deterministic, sd ∝ n^{−½}) |
| 5 | T1b Prop 2.4(b) realisable by a program? | **OPEN.** As-phrased theorem **PROVED for one scalar with an exactly linear degenerate argument** (Prop 5.1). AEC excludes the bump (T1b Thm 2.3); that a realisation needs an AEC failure is a heuristic, not proved. Item 4's random limit is a *vector-level* degeneracy, outside the statement's hypotheses |
| 6 | T1b.5(i) attention total with the input-change term | **Unconditional under (D), (Z):** P(Φ(ξ^ℓ) + c(ξ^{<ℓ}) = 0) = 0 for every measurable c (Thm 6.1(i)). (D): conditional Gaussian law of the layer's ξ given the earlier layers' ξ with rank ≥ 2. (Z): Z^x with full-support density and Γ_K ≻ 0. **Total nonzero as t → 0: PROVED conditional on (T)** (Thm 6.1(ii)). (T): S_t/t → Φ + Ψ₁ with Ψ₁ σ(ξ^{<ℓ})-measurable. **(T) for sign-type programs: OPEN** (T3 Thm 1.1 does not apply). At fixed t: for a.e. t, conditional on (T) and analyticity in t |
| 7 | T1b.5(ii) mixed Adam case | **Reduced** (Prop 7.1). Structural zeros: covered (T1b Thm 2.1/4.2). Finitely many scalar fluctuations: needs the trained CLT (OPEN as before). Vector-level fluctuation: class (iii)/(iv); item 4 realises (iv) under Lion, so a random limit is possible in principle. No Adam instance of the mixed case exhibited (OPEN) |

---

## 1. T3 Conjecture 5.4

Model (T3 §T3.5): ẋ_i = c_i(t,x)·Π_j x_j^{A_ij}, A ≥ 0, c_i ∈ [c₋, c₊] ⊂ (0,∞) (any absolutely continuous solution; the proofs use only these bounds), x_i(0) ∈ [a,b]·n^{−d_i} with
d_i > 0, onset T = first time max_i x_i ≥ ε₀ (ε₀ < 1 fixed).

**Prop 5.2 check.** The proof is correct. At an index attaining L = max x_i^{1/α_i}: x_j ≤ L^{α_j} and A ≥ 0 give
ẋ_i ≤ c₊L^{(Aα)_i} = c₊L^{α_i+1}, so d/dt x_i^{1/α_i} ≤ (c₊/α_i)L². Danskin for D⁺ of a finite max is valid, and the
min-argument is symmetric. No irreducibility is used. Every row has a positive entry because (Aα)_i = α_i + 1 > 0.

### Definition (onset LP)
σ*(A,d) := max{σ : (A − I)δ ≥ σ1, 0 ≤ δ ≤ d} = min_{y ∈ Δ} Σ_i d_i [((Aᵀ − I)y)_i]_+ ,
where Δ is the probability simplex. The primal is feasible (δ = 0, σ = 0) and bounded (δ is bounded), so LP strong
duality gives the equality. Weak duality is direct: σ = σ·yᵀ1 ≤ yᵀ(A−I)δ = wᵀδ ≤ Σ w_i⁺δ_i ≤ Σ w_i⁺d_i, with
w = (Aᵀ−I)y. Hence σ* ≥ 0.

### Theorem 1.1 (onset exponent) — PROVED
For every A ≥ 0 (no irreducibility, no condition on α), with c, C depending on (A, d, a, b, c±, ε₀) only:
**c·n^{σ*} ≤ T ≤ C·n^{σ*}·log n.**
More precisely, T ≤ (Σ_i y_i d_i + o(1))·n^{σ*} log n/(c₋a^{Σw⁺}) for any dual optimum y.

*Lower bound.* Take an optimal (δ*, σ*). Set B_i := 2b n^{−δ*_i} if δ*_i > 0, and B_i := η := ε₀/2 if δ*_i = 0.
While x_j ≤ B_j for all j:
ẋ_i ≤ c₊Π_jB_j^{A_ij} ≤ c₊C_B n^{−(Aδ*)_i} ≤ c₊C_B n^{−δ*_i−σ*},
with C_B = max(2b,1)^{ΣA_ij}. So x_i(t) ≤ b n^{−d_i} + c₊C_B t n^{−δ*_i−σ*}. This is < 2b n^{−δ*_i} when δ*_i > 0, and
< η when δ*_i = 0 (then b n^{−d_i} < η/2 for large n), as long as t < c n^{σ*} with c := min(b, η/2)/(c₊C_B). By
continuity the bootstrap closes on [0, c n^{σ*}). There max_i x_i < max(2b·max_{δ*_i>0} n^{−δ*_i}, η) < ε₀ for large
n. ∎

*Upper bound.* Let u_i = log x_i, so u̇_i = c_i exp(((A−I)u)_i). Let y be dual-optimal, w = (Aᵀ−I)y, and Φ := Σ_i y_iu_i.
Jensen (exp convex, y a probability vector) gives
Φ̇ ≥ c₋Σ_i y_i e^{((A−I)u)_i} ≥ c₋ e^{yᵀ(A−I)u} = c₋e^{wᵀu}.
Before onset, u_i < log ε₀ < 0, and u_i is nondecreasing (ẋ ≥ 0), so u_i ≥ log a − d_i log n. Hence
wᵀu ≥ Σ w_i⁺u_i ≥ Σ w_i⁺(log a − d_i log n) = −σ* log n + (Σw⁺) log a.
So Φ̇ ≥ c′n^{−σ*} with c′ = c₋a^{Σw⁺}. Since Φ(0) ≥ log a − (Σ y_i d_i) log n and Φ < log ε₀ before onset,
T ≤ ((Σ y_i d_i) log n + log(ε₀/a))·n^{σ*}/c′. ∎

*Euler steps* x_{k+1} = x_k + ηc_iΠx^{A}. The lower bound is the same bootstrap. For the upper bound, use the convexity of
v ↦ log(1 + ηc₋e^v): Φ_{k+1} − Φ_k ≥ log(1 + ηc′n^{−σ*}). The number of steps is then ≤ C n^{σ*} log n/η.

*Consistency with T3.* For α > 0: δ = sα with s := min d_i/α_i is feasible with σ = s (Prop 5.2's lower bound), and
δ = d is feasible with σ = κ₁ (Prop 5.1). So σ* ≥ max(s, κ₁). Every feasible (δ, σ) has σ ≤ max_i δ_i/α_i ≤ max d_i/α_i:
take i attaining max δ_i/α_i =: t; then ((A−I)δ)_i ≤ t((Aα)_i − α_i) = t. This is Prop 5.2's upper exponent.

### Corollary 1.2 (when the conjecture's exponent is right) — PROVED
Let α > 0 and I* := argmin_i d_i/α_i. Then **σ* = s iff there is y ≥ 0, y ≠ 0, with w = (Aᵀ − I)y ≥ 0 and supp w ⊆ I*.**
Equivalently, some nonnegative combination of the rows i ∈ I* of (A − I)⁻¹ is ≥ 0. For a single minimiser i*: row i* of
(A − I)⁻¹ is ≥ 0. If (A − I)⁻¹ ≥ 0 entrywise, the exponent is right for every d.
*Proof.* αᵀw = yᵀ(A−I)α = yᵀ1 = 1. Then
Σd_iw_i⁺ ≥ sΣα_iw_i⁺ = s(Σα_iw_i + Σα_iw_i⁻) ≥ s.
Equality holds iff w⁻ = 0 and w⁺ vanishes off I* (where d_i > sα_i). Since A − I is invertible, y = ((A−I)⁻¹)ᵀw. ∎
Instances where the conjecture is true:
- every 2×2 zero-diagonal A with a₁₂a₂₁ > 1, since (A−I)⁻¹ = [[1, a₁₂],[a₂₁, 1]]/(a₁₂a₂₁ − 1) ≥ 0;
- every weighted single cycle, since (A−I)⁻¹ = (I + A + … + A^{m−1})/(Π − 1) ≥ 0.

### Proposition 1.3 (no log factor) — PROVED
Assume:
- α > 0 (used by the rescaling τ^α and by Prop 5.2's min-argument);
- constant c_i, or c_i ≥ c₋ (compare with c₋);
- every A_ij ∈ {0} ∪ [1, ∞), *for convenience*: it makes the right-hand side locally Lipschitz on ℝ^N_{≥0};
- the *activation closure* of I* is all of [N]. The closure is obtained by repeatedly adding j with A_jj = 0 and
  {k ≠ j : A_jk > 0} already in the set.

Then T ≤ C n^{s}, so T = Θ(n^s). In particular σ* = s: Thm 1.1 gives c n^{σ*} ≤ T ≤ Cn^s, and σ* ≥ s always. So the
certificate of Cor 1.2 is implied, not assumed.
*Proof.* Let τ = n^s and y(u) := τ^{α}x(τu). Since (Aα)_i = α_i + 1, y solves the same ODE, with y(0) ≥ a·1_{I*} =: z(0)
because τ^{α_i}a n^{−d_i} = a on I*. Kamke comparison (cooperative, locally Lipschitz) gives y ≥ z, where z solves
ż_i = c₋Πz^{A_i·}. Along the closure order, z_j(u) = ∫₀^u c₋Π_k z_k^{A_jk} > 0 for u > 0. So z(1) > 0, and Prop 5.2's
min-argument makes z blow up by a finite U_z. Then x blows up, and the onset happens, before τU_z. ∎
The closure hypothesis is not superfluous: Ex 1.4(c) fails it (A₂₂ = 1) and has T ≍ n log n.

### 1.4 Counterexamples and the d = (1,2) check (`onset_lp.py`, c_i = 1, x(0) = n^{−d} exactly, ε₀ = ½)

| A | d | α | min d/α (conj.) | σ* (LP) | computed T |
|---|---|---|---|---|---|
| [[0,3],[1,2]] | (1,10) | (½,½) | 2 | 11 (= κ₁) | T/n^{11} = 1.000 (n = 10, 10², 10³); exact closed form below |
| [[0,0,2],[1,0,2],[0,1,0]] | (1,10,10) | (1,2,1) | 1 | 11/3 | T/n^{11/3} = 3.2059, 3.2102, 3.2102, 3.2102 (n = 10¹…10⁴); slopes 3.6673, 3.6667, 3.6667; limit 3.210196 (closed form below) |
| [[0,2],[1,1]] | (1,10) | (1,1) | 1 | 1 | T/(n ln n) = 9.146, 9.100, 9.075, 9.060, 9.050 (n = 10²…10⁶): Θ(n log n) |
| [[0,3],[1,0]] | (1,2) | (2,1) | ½ | ½ | slopes 0.5418, 0.5124, 0.5038, 0.5012; T/n^{½} = 1.921, 2.115, 2.177, 2.196, 2.202 (n = 10²…10⁶); limit 2.204879 |

- (a) **A = [[0,3],[1,2]]**, d = (1,10). Irreducible, α = (½,½) > 0. The conjecture says n²; Prop 5.1 alone gives
  T ≥ c n^{κ₁} = c n^{11}. Row 1 of (A − I)⁻¹ = (−¼, ¾).
  - Rational LP certificate: primal δ = d gives (A−I)d = (29, 11), so σ* ≥ 11; dual y = e₂ gives w = (1,1) and
    Σd_iw_i⁺ = 11. So σ* = 11 exactly.
  - Exact solution (referee): x₁² − x₂² is conserved (both derivatives are 2x₁x₂³), which gives
    T = x₁(0)/(c²x₂(0)) − ½/(c²√(¼ − c²)) with c² = n⁻² − n⁻²⁰, i.e. T = n¹¹(1 − n⁻¹⁸)⁻¹ − n²(1 + O(n⁻²)).
- (b) **Zero diagonal**, A = [[0,0,2],[1,0,2],[0,1,0]], d = (1,10,10). Irreducible, α = (1,2,1). κ₁ = 0, so Prop 5.1 says
  nothing. Row 1 of (A−I)⁻¹ = (−⅓,⅔,⅔).
  - Rational LP certificate: primal δ = (1,10,19/3) gives (A−I)δ = (35/3, 11/3, 11/3); dual y = (0,⅓,⅔) gives
    w = (⅓,⅓,0) and Σd_iw_i⁺ = 11/3. So σ* = 11/3 exactly.
  - Constant (referee): T/n^{11/3} → the blow-up time of X₂′ = X₃², X₃′ = X₂ from (1,0), which is
    ∫₀^∞(1 + ⅔x³)^{−½}dx = (3/2)^{1/3}Γ(⅓)Γ(⅙)/(3√π) = 3.210196. This matches the computed 3.2102.
  Mechanism: x₁ ≈ n⁻¹ is the fastest by d/α, but x₂ needs x₃² (ẋ₂ = x₁x₃²) and x₃ needs x₂. That sub-loop is
  superlinear and seeded at n^{−10}, so it takes n^{11/3}.
- (c) **A = [[0,2],[1,1]]**, d = (1,10). The exponent is right ((A−I)⁻¹ = [[0,1],[½,½]] ≥ 0), but Θ fails by a log:
  ẋ₂ = x₁x₂ with x₁ ≈ n⁻¹ grows like e^{t/n} from n^{−10} to n^{−1}, which takes ≈ 9n ln n. Thm 1.1's bound is
  T ≤ 10 n ln n(1 + o(1)) (Σy_id_i = 10, y = e₂). Exact (referee, same conservation idea):
  T = (asinh(c/x₂(0)) − asinh(c/X))/c, giving T/(n ln n) = 9 + ln 2/ln n + o(1), which matches the table.
- (d) **The evidence case** [[0,3],[1,0]], d = (1,2): (A−I)⁻¹ = [[½,3/2],[½,½]] > 0, and the activation closure of
  I* = {1} is {1,2}. So Prop 1.3 gives T = Θ(n^{½}).
  - T/n^{½} → U*, the blow-up time of ẏ = (y₂³, y₁) from (1,0). The conserved y₁² − y₂⁴/2 = 1 gives
    U* = ∫₀^∞(1 + y⁴/2)^{−½}dy = 2^{1/4}Γ(¼)²/(4√π) = 2.204879. (My earlier 2.20476 stopped the integration at y₁ = 10⁸.)
  - d = (2,2) gives the same limit system, and T/n = 2.2045.
  - With the exact U*, the referee's integrator gives T − U*n^{½} = −2.8375, −2.8294, −2.8285, −2.8284, −2.8284 at
    n = 10²…10⁶. The offset is a constant ≈ −2.8284 (numerically −2√2; not proved). My earlier −2.74 at 10⁶ was an
    artefact of the truncated U*.
  - So the excess slopes 0.5418, 0.5124 are the O(n^{−½}) effect of this offset. They are not a different exponent.

**Engine reading.** Report the onset window as n^{σ*} … n^{σ*}log n, with σ* from the LP. It is computable from the graph's
slope matrix and deficits; neither n^{min d/α} nor the Perron rule is right in general.

---

## 2. W₀·Δx_built liveness

The engine (`tensor_engine/assumptions.py`, `Propagation`) reads the part of dx built through W₀ᵀ with the coherent
(operator-norm) gain and the rest with the CLT gain; only fan_in > fan_out is sensitive. Setting: W₀ ∈ ℝ^{n_out×n_in}
with iid N(0, 1/n_in) entries; n_in → ∞, n_out ≥ 2 arbitrary (fixed or growing), κ := lim n_in/n_out ∈ [1, ∞]. The
upstream step (batch 1) produces the change b := Δx (lr scale dropped) from the backward vector g ∈ ℝ^{n_out} passed
through this use's transpose:
- SGD and Muon (rank one ⇒ normalisation): b ∝ a := W₀ᵀĝ, ĝ = g/‖g‖.
- sign, Adam at step 1, Lion at step 1: b = sign(W₀ᵀg)·(scalar).
- In general b_j = ψ(√n_in·a_j, ζ_j), with ζ an independent side variable, e.g. 1[h_j > 0] for relu between, or the
  upstream input u for x = Vu.

Coherence ratio: ρ_op := ‖W₀b‖/(‖W₀‖_op‖b‖) ∈ [0,1]. Built share: β := ⟨a, b⟩/(‖a‖‖b‖).

*Why ρ_op and not the problem's §2.3 statistic.* For S = W₀b, §2.3 gives ρ = ‖W₀b‖/(√n_out‖b‖) ≈ ρ_op(1 + κ^{−½})/√n_out.
That → 0 for *every* b as n_out → ∞ (T1c C3's vacuity), so it cannot detect liveness. The engine's quantity is the gain
exponent: `rules.propagation_gain` reads the built part with the coherent gain ‖W‖_op·√(fan_in/fan_out), i.e. √κ in rms
units. "Coherent gain attained up to a constant" means gain/√κ ≍ 1, i.e. ρ_op bounded below.

### Theorem 2.1 — PROVED
(a) *Exact decomposition, any n.* W₀ = ĝaᵀ + W_⊥ with W_⊥ := (I − ĝĝᵀ)W₀, so
‖W₀b‖² = ⟨a,b⟩² + ‖W_⊥b‖².
If g and ζ are independent of W₀: a ~ N(0, I/n_in), W_⊥ is independent of a (orthogonal Gaussian projections), and
‖W_⊥b‖²/‖b‖² = χ²_{n_out−1}/n_in given (a, ζ).

(b) *Limits.* By the SLLN over the iid rows (√n_in a_j, ζ_j), and Bai–Yin (‖W₀‖_op → 1 + κ^{−½}):
β → β_ψ := E[Zψ(Z,ζ)]/(Eψ²)^{½},  **ρ_op → √(β_ψ² + 1/κ)/(1 + κ^{−½})**,
rms(W₀b)/rms(b) → √(κβ_ψ² + 1), against the CLT gain 1 and the coherent gain 1 + √κ.
- SGD / Muon: β = 1, ρ_op → √(1 + 1/κ)/(1 + κ^{−½}), which is 0.7071 at κ = 1 and → 1 as κ → ∞.
- sign / Adam / Lion (step 1): β_ψ = √(2/π) = 0.7979, ρ_op → √(2/π + 1/κ)/(1 + κ^{−½}), which is 0.6397 at κ = 1 and
  → 0.7979.
- relu-gated sign: β_ψ = √(P(h>0))·√(2/π) = 0.5642.

The built share is live **iff E[Zψ(Z,ζ)] ≠ 0**, i.e. by Stein iff E ∂_zψ ≠ 0. For an even ψ in z it is dead; no
optimizer update is even.

(c) *Forward coupling.* Let g = g(W₀x₀, ζ′) with x₀, ζ′ independent of W₀, i.e. downstream sees W₀ only through
y₀ = W₀x₀. Then a = a′ + r x̂₀, with a′ := (I − x̂₀x̂₀ᵀ)W₀ᵀĝ conditionally N(0, (I − x̂₀x̂₀ᵀ)/n_in) given ĝ, and
|r| ≤ ‖y₀‖/‖x₀‖ = O(κ^{−½}). The bound ‖W₀b‖ ≥ |ĝᵀW₀b| = |⟨a,b⟩| needs no independence, and gives
- SGD: ρ_op ≥ ‖a′‖/‖W₀‖_op → 1/(1 + κ^{−½});
- sign: ρ_op ≥ (‖a′‖₁ − |r|√n_in)/(√n_in‖W₀‖_op) → (√(2/π) − O(κ^{−½}))/(1 + κ^{−½}).

So under coupling, liveness holds for all κ for SGD, and for sign only for κ ≥ κ₀(rms y₀/rms x₀). Under coupling only
these lower bounds are claimed, not the independent-case limits. ∎

Computed (`built_share.py`, n_out = 256; measured vs predicted):

| κ | SGD ρ_op | sign ρ_op | sign gain/CLT |
|---|---|---|---|
| 1 | 0.7410 / 0.7071 | 0.6568 / 0.6397 | 1.2949 / 1.2793 |
| 16 | 0.8200 / 0.8246 | 0.6668 / 0.6689 | 3.3272 / 3.3445 |
| 64 | 0.8936 / 0.8958 | 0.7191 / 0.7179 | 6.4477 / 6.4609 |

My coupled runs (g = tanh(W₀x₀) + noise) stay within 0.05 of the independent-case predictions. Under the referee's
stronger coupling (g = tanh(3W₀x₀) + 0.3·noise), ρ_op deviates by up to 0.08 at κ = 1 (0.7865 vs 0.7071), while the lower
bounds still hold.

**Decision.** The built share is live, and the coherent gain is reached up to the factor β_ψ.
- With g independent of W₀, ρ_op is bounded away from 0 uniformly in κ ≥ 1.
- With coupling, the bounds of (c) hold: all κ for SGD, κ ≥ κ₀ for sign.

The engine's default share 0 (whole change built) is attained in exponent for a use whose input change comes from one
upstream update through its own transpose. *Remark (elementary, not proved here):* with m independent consumers of the
gradient, the share through one of them is ≍ m^{−½}, which is the engine's negative-exponent case. Scope: first upstream update. Later steps mix
several backward vectors a_t = W₀ᵀĝ_t. The same bound ‖W₀b‖ ≥ max_t|⟨a_t,b⟩| applies, but the joint law of trained
backward vectors with W₀ is a TP question (fixed κ) not settled here.

---

## 3. Muon with τ* = 0 from a dead whole vector

The momentum at a fixed batch after finitely many steps is M = ACBᵀ/n of rank ≤ r (A: backward vectors, B: inputs,
r = ΣB_l). The premise "the momentum is a Gaussian random matrix" therefore does not hold at fixed batch. Two cases:
- Some live column has a nonzero core coefficient. Then τ̊ > 0 and dead columns are coefficients → 0 inside T1a's
  kernel class (T1a §1(e)), with no new content.
- τ* = 0 from dead vectors means all of M's mass sits in columns with Z = 0: M = n^{−½}M̃, M̃ = ÃCBᵀ/n, with Ã := √n·A
  the fluctuation fields.

### Theorem 3.1 — PROVED
(i) *Exact reduction.* Muon's update is ΔW = −λ NS_K(M/‖M‖_F) = −λ NS_K(M̃/‖M̃‖_F) = −λÃQ′Bᵀ/n exactly, with
Q′ = Q′_K(C/τ̃; G̃, G_B), G̃ := ÃᵀÃ/n, τ̃ := ‖M̃‖_F. This is the identity of P448 / T1a §1(e) applied to Ã; it needs no
property of Ã.

(ii) *Own-update descent, deterministic.* At the step where G = M (first Muon step),
⟨G, ΔW⟩/(‖G‖_F‖ΔW‖_F) = −Σσ_ip_K(σ_i)/‖p_K(σ)‖ ≤ −c_{K,r} < 0 for every n, with σ the normalised singular values.
Bounds:
- c_{K,r} ≥ min_{(0,1]}(p_K(x)/x)/max_{(0,1]}(p_K(x)/x) > 0, uniform in r. This ratio is 0.2035 for K = 1 and 0.001436
  for K = 5.
- Values for K = 5:
  - c_{5,1} = 1, c_{5,2} = 0.50476 (2·10⁶-point grid), c_{5,3} = 0.38437 (confirmed by the referee).
  - c_{5,4} ≤ 0.32386 and c_{5,8} ≤ 0.22435 (referee). These are attained by one large and r − 1 equal small singular
    values; global minimality is not proved. My earlier 0.3436 and 0.2681 were Nelder–Mead failures.
  - c_{K,r} is nonincreasing in r, since padding with tiny singular values approximates any lower-rank spectrum.

The direction is a descent direction whatever the fields are.

(iii) *Limits of later reads.*
- *Multilinear reads* (Moments polynomial in ΔW contracted with program vectors V) are continuous functions of the
  finitely many quantities G̃, ÃᵀV/n, C, G_B, BᵀV/n, on {τ̃ > 0}. So they converge in law **if** these converge jointly in
  law with τ̃ > 0 a.s. (continuous mapping; NS_K is a polynomial). Only "if" is proved: a continuous image can converge
  without its arguments converging.
- *Nonlinear reads are not covered.* ΔW·x = −λÃQ′Bᵀx/n is an O(1)-entry vector equal to the field Ã times a finite
  coefficient vector. A later Nonlin read of it, e.g. φ(h + ΔW·x) or a kink at the next step, depends on the joint
  empirical row law of (Ã_α, program rows_α). That is an infinite-dimensional object, not finitely many moments. For the
  Ex 6.4 field it converges to the *random* law of (R, G(R)) given G; item 4 is a case where such a read has a random
  limit. Nonlinear continuations: **OPEN** (vector-level CLT).
- Example (T1a Ex 6.4 field ã_α = G_n(r_α), G_n ⇒ G Donsker): G̃ ⇒ ∫G²dΦ > 0 and ÃᵀV/n ⇒ ∫G(r)E[V|r]dΦ, by the
  leave-two-out argument of Thm 4.1 step 2 below.
- For r = 1, ΔW·x ≠ 0 a.s. iff ⟨Z^b, Z^x⟩ ≠ 0. The direction is the random field ã; the limit is in law, not
  deterministic.

(iv) *The Marchenko–Pastur picture.* Suppose instead the stable rank ‖M‖_F²/‖M‖_op² → ∞, e.g. B ∝ n or a full-rank noise
matrix. With Muon's Frobenius pre-normalisation, every σ_i ≤ ‖M‖_op/‖M‖_F → 0. Since p_K(x) = a^Kx + R_K(x) with
|R_K(x)| ≤ C_Kx³ on [0,1]:
‖NS_K(M̂) − a^KM̂‖_F ≤ C_K(‖M‖_op/‖M‖_F)².
So Muon is asymptotically normalised SGD (a^K = 484.88 for K = 5), and the cosine → 1. For an n×n Gaussian (MP
quarter-circle) the cosine, computed from MP quantiles, is 0.8465, 0.8263, 0.9600, 0.9995 at n = 10³, 10⁴, 10⁵, 10⁶, with
relative distance to the linear map 0.95, 0.857, 0.455, 0.0644. The linear regime needs n ≫ a^{2K} ≈ 2.4·10⁵. With
spectral normalisation the output spectrum is p_K pushed forward from MP and the cosine → 0.8469. ∎

**Decision.** Alignment of the own update holds: it descends deterministically. Multilinear downstream reads have limits
in law once finitely many field moments converge jointly. Nonlinear continuations of ΔW·x need the vector-level CLT: the
joint row law of the fluctuation field with the program, T1b's open statement. That stays OPEN, and it is not a Muon
question. Note that B ∝ n in (iv) lies outside the fixed-batch scope; (iv) is a remark on the MP reading of the task, not
part of the dead-vector answer.

---

## 4. T1a.6: a training program realising class (iv); class (iii) not exhibited

**Program 𝒫.**
- Width n. Inputs ξ₁, ξ₂, ξ₃ with ⟨ξ₁,ξ₂⟩ = γ > 0 and ξ₃ ⊥ ξ₁, ξ₂, through a frozen Gaussian embedding. So the rows
  (x₁,x₂,x₃)_α are iid N(0,S) with S = [[1,γ,0],[γ,1,0],[0,0,1]].
- Model f(x) = (1/n)Σ_α v_α(x_α + ψ(g_α)), g = Vx (a skip connection plus one hidden matrix). ψ is leaky relu with slope
  λ ∈ (0,½), and ψ′(0) = λ (torch).
- V = 0 at init, with lr η_V/n (μP hidden). v has iid N(0,1) init and lr η_v. Loss ½(f − y)², y > 0.
- Lion (β₁, β₂ ∈ (0,1), m₀ = 0), minibatch 1 cycling through the fixed set {x₁, x₂, x₃}: step t on x_{t+1} (t = 0, 1, 2).
  This is not "k steps on one fixed batch" as in the problem's §2.1, but it is a TP program of the same kind (a fixed
  finite input set, one input per step).
- Assume f¹ < y, where f¹ := γ√(2/π)(η_v + η_V(1+λ)/√(2π)).

Instance: γ = ½, λ = 0.2, η_V = 1, η_v = ½, y = 1, β = (0.9, 0.99); then f¹ = 0.39046.

### Theorem 4.1 — PROVED
Let g² := V₂x₃ (the step-2 hidden preactivation) and θ_n := (1/n)Σ_α(v₂,α ψ′(g²_α))², so that
‖∇_Vℓ₂‖_F² = χ₂²·rms(x₃)²·θ_n exactly. Then:
(a) √n·g²_α = −η_V s_α H_n(ρ_{n,α}) exactly, where s_α = sign(χ⁰v₀,α) and
H_n(ρ) := n^{−½}Σ_β[sgn x₁β + sgn(x₁β + ρx₂β)]x₃β. So g² → 0 as a vector; it is read alone by the kink ψ′.
(b) θ_n ⇒ Θ(H) := E_R[v₂²(λ² + (1−λ²)1[s·H(ρ) < 0])], with H the centred Gaussian process of covariance
C(ρ,ρ′) = E[(sgnX₁ + sgn(X₁+ρX₂))(sgnX₁ + sgn(X₁+ρ′X₂))].
(c) Var Θ(H) > 0, so θ_n has no deterministic limit; neither does the gradient norm, since χ₂ → −y and rms x₃ → 1.
(d) The fluctuation is infinite-rank: C contains the kernel 1 − 2|ϑ−ϑ′|/π in the S-angle ϑ of (1,ρ), whose second
derivative is a δ (referee: 1164 eigenvalues > 10⁻³ on a 3000-point grid). So (I) of T1a Thm 6.1 fails: a zero-limit
vector read by a kink, class (iv). Whether Θ(H) is nevertheless a function of finitely many functionals of H (a finite
regime variable) is not decided. It is concentrated near sgn(Z₀ ± Z₂), see the numbers.

*Proof.*
0. *Exact algebra, finite n.*
   - V₀ = 0 gives g⁰ = 0 and ∇_V⁰ = (χ⁰λ/n)v₀x₁ᵀ, so V₁ = −(η_V/n)sign(χ⁰v₀)sign(x₁)ᵀ.
   - v₁ = v₀ − η_v sign(χ⁰)sign(x₁), because ψ(0) = 0 and the skip term gives ∇_v⁰ = χ⁰x₁/n.
   - g¹ = −η_V sign(χ⁰v₀)ĉ_n with ĉ_n = (1/n)Σ sgn(x₁)x₂ → γ√(2/π) > 0, so ψ′(g¹_α) is a function of sign(v₀,α) once ĉ_n > 0.
   - The Lion argument at t = 1 is β₁(1−β₂)∇_V⁰ + (1−β₁)∇_V¹, whose (α,β) entry has sign
     sign(dg⁰_α)·sign(x₁β + ρ_{n,α}x₂β), with ρ_{n,α} = (1−β₁)χ¹v₁,αψ′(g¹_α)/(β₁(1−β₂)χ⁰λv₀,α).
   - Hence V₂x₃ = (V₁ + ΔV¹)x₃ is (a).

   χ⁰ = f⁰ − y → −y < 0 (f⁰ = (1/n)v₀ᵀx₁ → 0), and χ¹ = f¹_n − y → f¹ − y < 0. Here f¹ = E[v₁X₂] + E[v₁ψ(g¹)] =
   η_vγ√(2/π) + η_Vγ√(2/π)(1+λ)/√(2π), and the simulation gives 0.3907. So ρ_{n,α} = κ_n k(R_α) with κ_n → κ > 0, where
   R_α = (v₀, x₁, x₂)_α. Also v₂ = v₁ − η_v sign(β₁(1−β₂)χ⁰x₁ + (1−β₁)χ¹(x₂ + ψ(g¹))) is a row function of R_α.
1. *Donsker.* The class {[sgn x₁ + sgn(cos ϑ x₁ + sin ϑ x₂)]x₃ : ϑ ∈ [−π/2, π/2]} has L²-brackets of size
   O(|ϑ−ϑ′|^{½}), as in T1a Prop 6.6 step 1. So H_n ⇒ H in ℓ^∞, and H_n is asymptotically equicontinuous in ϑ.
   Var H(ρ) = σ(ρ)² ≥ 4/3 (computed minimum, attained at ρ → −∞: 2 − (4/π)arcsin γ).
2. *Rows vs process (leave-two-out).* Let H^{(α)} omit row α; |H_n − H^{(α)}| ≤ 2n^{−½}|x₃α|.
   - Equicontinuity gives sup_α|H_n(ρ_{n,α}) − H_n(ρ_α)| → 0 in probability, since the angle gap is ≤ |log(κ_n/κ)|.
   - An indicator flips only on rows with |H^{(α)}(ρ_α)| ≤ ε_n. That fraction has mean ≤ Cε_n/σ_min, so it → 0: given
     (x₁, x₂), H^{(α)}(ρ) is exactly Gaussian in x₃ and independent of R_α.
   - v₂'s sign argument is near 0 only on a vanishing fraction of rows, and v₂² is uniformly integrable.

   So θ_n = (1/n)Σ_α F(R_α, H^{(α)}) + o_P(1), with F(R,h) := v₂(R)²(λ² + (1−λ²)1[s(R)h(ρ(R)) < 0]). For α ≠ α′,
   replace both by H^{(αα′)}, independent of the iid pair (R_α, R_α′). Then E[(F(R_α,H′) − Θ(H′))(F(R_α′,H′) − Θ(H′))] = 0,
   since Θ(h) = E_R F(R,h) exactly (same row law). The replacement errors vanish by the same small-ball bound. So
   E(θ_n − Θ(H_n))² → 0. Θ is continuous at every h with P_R(h(ρ(R)) = 0) = 0, which holds for H a.s., so
   Θ(H_n) ⇒ Θ(H).
3. *Variance (arcsin bound, as T1a Prop 6.6 step 4).* Write 1[sH < 0] = (1 − s·sgn H)/2, w := v₂²s/σ(ρ) and
   q(X₁,X₂) := E_R[w(sgnX₁ + sgn(X₁+ρX₂))]. Then
   Var Θ(H) ≥ ((1−λ²)²/4)(2/π)·E[q(X₁,X₂)²].
   Restrict q to the angle φ of (X₁,X₂). On φ ∈ (0,π/2), q = 2E w̃ − 2E[w̃; ρ < −cot φ]. On φ ∈ (−π/2,0),
   q = 2E[w̃; ρ < −cot φ]. So q ≡ 0 forces E[w̃ | ρ] = 0 a.e. But as ρ → +∞ only two row types remain:
   - v₀ ↓ 0, x₁ > 0: v₁ ≈ +η_v, ψ′(g¹) = 1, v₀ ≈ κη_v/(λρ);
   - v₀ ↑ 0, x₁ < 0: v₁ ≈ −η_v, ψ′(g¹) = λ, |v₀| ≈ κη_v/ρ.

   Their densities are in ratio 1/λ : 1. In both, v₂² ∈ {0, 4η_v²}, so
   E[w̃; ρ > M] ~ (const/M)(−P₁/λ + P₂), with:
   - P₁ = P(β₁(1−β₂)|χ⁰|X₁ + (1−β₁)|χ¹|(X₂ + η_Vγ√(2/π)) > 0 | X₁ > 0) > ½. Given X₁ > 0 the argument is
     (a + bγ)X₁ + bc + b√(1−γ²)Z with a, b, c, γ > 0 and Z ~ N(0,1) independent and symmetric. It is > 0 whenever
     Z ≥ 0, so P₁ ≥ ½ + P(Z < 0, argument > 0) > ½;
   - P₂ ≤ 1.

   Since λ < ½, P₁/λ > 1 ≥ P₂, so E[w̃ | ρ] ≠ 0 on a set of positive measure, and Var Θ(H) > 0. ∎

Numbers (`lion_dead_vector.py`; referee where marked):
- *Unbiased split Monte Carlo of the bound:* Var Θ(H) ≥ 0.00371 ± 0.00009 (sd ≥ 0.061; referee's first arcsin term 0.0611).
- *Limit law.*
  - Exact sd **0.1512** (referee: the arcsin identity on a 3000-point angle grid, no Monte Carlo over H).
  - Referee mean 0.9530. My Monte Carlo (300 draws, m = 2·10⁴ columns, 10⁵ rows) gave mean 0.9560, sd 0.1497.
  - The law has a sharply bimodal core: near-atoms in [0.90, 0.92) and [0.98, 1.00) with mass 0.40 and 0.36, set by
    sgn(Z₀ ± Z₂). The heavy tails (8.7% of the mass outside [0.8, 1.1]) carry the sd.
  - Referee quantiles 5/25/50/75/95% = 0.846, 0.911, 0.949, 0.995, 1.087.
- *Finite-n training.* My runs used 24 seeds; a 24-seed sd is a poor statistic under these tails:

| n | θ_n sd | √n·rms(g²) | sd of the fraction {g² > 0} |
|---|---|---|---|
| 500 | 0.222 | 1.217 | 0.081 |
| 1000 | 0.156 | 1.794 | 0.045 |
| 2000 | 0.128 | 1.257 | 0.043 |
| 4000 | 0.156 | 1.690 | 0.064 |

  The referee's larger runs (tail fraction = mass outside [0.8, 1.1], limit 0.087):

  | n | seeds | sd | tail fraction | quantiles 5/25/50/75/95% |
  |---|---|---|---|---|
  | 1000 | 1000 | 0.170 | 0.124 | 0.800, 0.894, 0.948, 1.007, 1.148 |
  | 4000 | 400 | 0.168 | 0.083 | 0.834, 0.909, 0.952, 1.002, 1.094 |
  | 16000 | 200 | 0.122 | 0.060 | 0.865, 0.907, 0.940, 0.999, 1.038 |

  The quantiles approach the limit's, and the bimodal core emerges by n = 8000.

**Scope.**
1. *Non-generic data.* The instance sits on the data subvariety ξ₃ ⊥ span(ξ₁, ξ₂). For ⟨ξ₁, ξ₃⟩ ≠ 0, V₁x₃ has the nonzero
   limit −η_V sign(χ⁰v₀)E[sgn X₁X₃]: g² is live and NA holds. Orthogonality is natural for distinct tokens through a
   frozen Gaussian embedding, but it is a proper subvariety.
2. *What is random.* The random limit is that of a *read*, the step-2 gradient norm, which Lion's trajectory never uses.
   - ψ′(g²) ∈ {λ, 1} does enter the step-2 V update, as the weight of ∇² against the momentum.
   - But the loss f³ = f(x₁) after three steps has sd 0.136, 0.085, 0.047, 0.043 (mine, n = 500…4000, 24 seeds), and the
     referee's 0.090, 0.062, 0.051, 0.036, 0.020 at n = 1000…16000 fall like n^{−½}. So f³ is consistent with a
     deterministic limit.
   - *Remark, not proved:* under SGD with global-norm clipping, or an optimizer reading ‖∇‖, the random θ would enter the
     trajectory at Θ(1).
3. *Class (iii)* (a non-structural atom of a *live* vector, T1a Ex 6.5) is not exhibited. Adding a live part on a row
   subset, as in Ex 6.5, is the obvious route but is not done: **OPEN**.

**Scope of the answer to T1a.6.** Class (iv) is realised by a genuine training program: a skip connection, a
zero-init hidden matrix (the zero-init input side of a block), Lion at batch 1, three steps. The mechanism has three
parts:
1. Non-collinear backward vectors across steps, from the trained readout.
2. A zero forward base on an input orthogonal to the earlier ones.
3. A kink reading that zero-base vector.

The earlier T1a heuristic (zero-init W₂ at a single step) collapses to rank one, and so to class (i). The Adam version
replaces sign by Q₀ in step 1's history. Same structure; not separately proved.

The instance is in scope for the problem's hypotheses:
- Lion (no ε, so H_ε is vacuous);
- μP scalings (V lr η_V/n at zero init, readout lr Θ(1));
- H-scale and H_sym;
- all scalar arguments with nonzero limits: χ⁰ → −y, χ¹ → f¹ − y = −0.6095, χ² → −y.

So NA fails in a training program with every scalar argument nonzero.

---

## 5. T1b Prop 2.4(b): can a program realise the 1/n bump? — OPEN

**Prop 5.1 (one scalar, exactly linear argument) — PROVED.** If every degenerate read has the form Q(a_n·M(x)) or
Q(ℓ′(a_n)M(x)) with one scalar a_n → 0 (sign germ for ℓ′), Q positively 0-homogeneous, and both regime programs (u = ±1)
satisfy (BB) (i.e. ±1 ∈ G), then the in-law theorem as phrased holds: a stable
(even marginal) √n-limit ξ plus no atom of ξ at 0 implies Θ_n ⇒ F(ξ).
*Proof.* Θ_n(u) is constant in u on each half-line (exact homogeneity), so F(u) = F(sign u). This is Thm 2.1 with
E_n = sign ξ_n, and P(E_n = ±1) → P(±ξ > 0) by the no-atom hypothesis (portmanteau). ∎ It is a corollary of T1b Thm 2.1.

**Obstruction (heuristic).** A program realisation needs Θ_n(u) to have a Θ(1) feature that moves with ξ_n at a vanishing
scale, while (BB) holds at each fixed u ∈ G.
- In the continuation, u enters only through the 0-homogeneous read kernels, which carry no magnitude of u.
- The executed ξ_n enters only through (1) the same reads, which coincide at u = ξ_n, (2) continuous uses of a_n, which
  are O(n^{−½}) perturbations, and (3) the rows themselves.
- At a fixed u ∈ G every later read has a limit argument with no atom on its discontinuity set. Amplifying (2) or (3) to
  Θ(1) therefore needs a row fraction near a discontinuity that does not vanish *uniformly* over u near ξ.

AEC excludes the bump (T1b Thm 2.3). That a realisation *needs* an AEC failure is the heuristic above; the converse (an
AEC failure yields a realising program) is not shown. AEC is proved for the Lemma-UP class and open for multi-layer continuations with an outer kernel discontinuous in
an inner average (T1b §2.3 (i)) or with polynomial growth ((ii)). Item 4 does give a random limit from a training program,
but through a *vector-level* degeneracy, for which there is no finite ξ and the statement's hypotheses cannot be posed.
It is therefore not a realisation of Prop 2.4(b).

---

## 6. Attention total including the input-change term

Setting: T1b Thm 5.1 at layer ℓ, step 1, sign-type optimizer with lr t·η̂.
- Total score change: S_t(ξ) = Φ_t(ξ^ℓ) + Ψ_t(ξ), in law (T1b Thm 2.2).
- ξ = (ξ^{<ℓ}, ξ^ℓ) is jointly Gaussian (H_sym).
- Φ(ξ^ℓ) = −η̂E[κH(ξ^ℓκ)] + (transpose part) is the first-order own-update coefficient.

### Theorem 6.1 — (i) PROVED under (D), (Z); (ii) PROVED conditional on (T)
**Hypotheses.**
- (D) The conditional law of ξ^ℓ given ξ^{<ℓ} is Gaussian with covariance of rank ≥ 2.
  - Abstract example showing the rank condition matters (not a program): rank 1 with m = 0, ξ^ℓ = Ze. Then Φ ∈ {Φ(e), Φ(−e)}
    by 0-homogeneity, so c with an atom at −Φ(e) gives P(Φ + c = 0) > 0.
  - A program realising this is not shown.
- (Z) Z^x has a density of full support on ℝ^P (e.g. the pre-norm Gaussian stream), and Γ_K ≻ 0 (or Γ_Q ≻ 0).
- (T) For a.e. ξ, t ↦ S_t(ξ) is differentiable at 0, with S_t/t → Φ(ξ^ℓ) + Ψ₁, where the first-order input change Ψ₁
  is σ(ξ^{<ℓ})-measurable.
  - The measurability is part of the hypothesis. The earlier layers' backward vectors pass through layer ℓ's score path
    at O(n^{−½}), so it is plausible but not proved.
  - **(T) for sign-type step-1 programs is OPEN.** T3 Thm 1.1 does not give it: it assumes SGD-type (H-smooth) updates,
    and states that sign / Adam at ε = 0 lie outside. After a sign step the limit functions contain sign(Ẑ) factors whose
    joint covariance with the t-dependent Gaussians moves with t.

**Conclusion.**
- (i) Under (D), (Z) alone: P(Φ(ξ^ℓ) + c(ξ^{<ℓ}) = 0) = 0 for every measurable c.
- (ii) Under (T) in addition: P(Φ + Ψ₁ = 0) = 0, hence P(S_t = 0) → 0 as t → 0. If also t ↦ S_t(ξ) is real-analytic on
  [0,t₀) for a.e. ξ (RA in t), then P(S_t = 0) = 0 for a.e. t ∈ (0,t₀): zeros in t are isolated, and Fubini.

*Proof.* Condition on ξ^{<ℓ}, so c (in (ii), c := Ψ₁) is fixed and ξ^ℓ has a density on an affine space m + E′ with dim E′ ≥ 2.
1. The descent identity ⟨ξ,Φ(ξ)⟩ = −η̂N(ξ), N(ξ) = E|⟨ξκ,Z⟩| + E|⟨ξᵀq,Z⟩| (T1b Thm 5.1, any input law), gives
   {Φ = c} ⊆ {f_c = 0} with f_c(ξ) := ⟨ξ,c⟩ + η̂N(ξ), which is convex.
2. Zero sets of convex functions. If {f_c < 0} ≠ ∅, then {f_c = 0} lies in the boundary of the convex set {f_c ≤ 0}:
   past an interior zero, the ray from a negative point gives f_c > 0. That boundary is null. Otherwise
   {f_c = 0} = {f_c ≤ 0} is convex: either null, or it contains an open set U on which N is affine.
3. N is not affine on any open U ⊆ m + E′. A sum or expectation of convex functions that is affine on U is affine in each
   term for a.e. ω. |⟨ξκ, z⟩| is affine on U iff the linear form ξ ↦ zᵀξκ, restricted to E′, is 0 or has no zero in U.
   - The set of (z,κ) whose form is nonzero on E′ and vanishes somewhere in U is open.
   - It is nonempty: pick ξ₀ ∈ U. The rank-one matrices zκᵀ with zᵀξ₀κ = 0 span the hyperplane ξ₀^⊥ when P ≥ 2 (SVD
     basis: e_ie_jᵀ off the diagonal, and (e_i + e_j)(σ_je_i − σ_ie_j)ᵀ on it). If none of them were outside E′^⊥, then
     E′ ⊆ span ξ₀, contradicting dim E′ ≥ 2.
   - By (Z), (Z^x, κ) gives this open set positive mass, so N is not affine on U.

So {Φ(ξ^ℓ) = −c} is null in m + E′ for every c, and Fubini over ξ^{<ℓ} gives (i). For S_t:
P(S_t = 0) ≤ P(|S_t/t − (Φ+Ψ₁)| ≥ ε) + P(|Φ + Ψ₁| < ε), and both terms are small. ∎

*Remaining gap.* At a fixed t without (RA), cancellation on a positive-probability set is not excluded. The higher-order
terms Ψ_t − tΨ₁ depend on ξ^ℓ too, through ΔW_Q·Δx.

---

## 7. Mixed Adam case (T1b Prop 5.2) — reduced

**Prop 7.1.** Let γ̊₁ vanish on a row set D of positive mass while g₀ = n^{−½}γ₀ (CLT scale). On D the step-2 Adam read is
Q₀(n^{−½}γ₀, g₁). Three cases:
- (a) *Structural zeros* (g₁ ≡ 0 on D at every n, e.g. dead relu at step 2). The read is (a₀/√b₀)sign γ₀ exactly: a
  step-1-type scalar germ, covered by T1b Thm 2.1/4.2. **PROVED.**
- (b1) *g₁ = n^{−½}Σ_{k≤K}ζ_k m_k on D, with (I).* The read is Q₀(γ₀, Σζ_km_k), a finite-dimensional germ. The limit in law
  follows from T1b Thm 4.2/2.3 given the joint law of (ξ⁰, ζ). The ζ are trained-step fluctuations, so this needs the
  trained CLT with centring (T1b §3.1(f)): **OPEN**, as stated in T1b.
- (b2) *A vector-level field on D* (classes iii/iv). Q₀ is two-sided, so this is a (K2)-failure with an infinite-rank
  fluctuation. Item 4 shows class-(iv) fields arise in training (Lion, a single kink, not Adam's two-sided Q₀), so the
  limit can be random. Whether an *Adam* program reaches
  the mixed case (b2) is not exhibited: **OPEN.**

*Proof of (a).* g₁ = 0 on D at every n, and Q₀(x,0) = (a₀/√b₀)sign x by 0-homogeneity (β₂ > 0). ∎

---

## Changes after referee

All referee points are accepted; I disagree with none.
- **MUST-FIX 1 (item 3(iii)).**
  - "iff" is now "if".
  - Multilinear reads PROVED; nonlinear continuations of ΔW·x need the vector-level CLT: OPEN.
  - The Decision sentence is rewritten.
  - c_{5,4} ≤ 0.32386 and c_{5,8} ≤ 0.22435 replace the wrong "exact minima", with monotonicity in r noted.
- **MUST-FIX 2 (item 4).**
  - Only class (iv) is claimed; class (iii) is marked not exhibited (OPEN).
  - Scope added: the subvariety ξ₃ ⊥ ξ₁, ξ₂; minibatch 1 cycling through 3 fixed inputs; only the gradient-norm read is
    random (f³ sd ∝ n^{−½}); the clipping remark labelled unproved.
  - "No finite regime variable exists" replaced by "(I) fails; infinite-rank fluctuation".
  - Exact limit sd 0.1512, the referee's quantiles and tail fractions added. The P₁ > ½ reason is corrected, and the
    Berry–Esseen step replaced by exact conditional Gaussianity.
- **MUST-FIX 3 (item 6).**
  - (T) is in the verdict table and includes σ(ξ^{<ℓ})-measurability of Ψ₁.
  - The T3 Thm 1.1 justification is withdrawn; (T) for sign-type programs is OPEN.
  - Part (i), "Φ + c ≠ 0 a.s. for every measurable c", is stated as unconditional under (D), (Z).
  - The (D) rank remark now has an abstract example, and the missing program example is stated.
- **SHOULD-FIX.**
  - Prop 1.3: σ* = s removed (implied); α > 0 listed.
  - Exact constants: U* = 2^{1/4}Γ(¼)²/(4√π) = 2.204879 and offset −2.8284 constant. The rational LP certificates and
    closed forms for Ex 1.4(a)–(c) are added (T/n^{11/3} → 3.210196).
  - c_i: "any absolutely continuous solution".
  - Item 2: why ρ_op (§2.3's Frobenius ρ → 0 for every b); the sign-coupled bound only for κ ≥ κ₀; the m-consumers
    sentence labelled a remark.
  - Item 5: "equivalent to AEC" downgraded to a heuristic; Prop 5.1 noted as a corollary of T1b Thm 2.1.
  - Item 7: item 4 is Lion with a kink, not Adam.

## Summary
1. T3 Conj 5.4 REFUTED ([[0,3],[1,2]], d = (1,10): n^{11} vs n², exact closed form; 3×3: n^{11/3} vs n, limit 3.210196).
2. PROVED: c·n^{σ*} ≤ T ≤ C·n^{σ*}log n (σ* an LP value, rational certificates), both ends attained; Cor 1.2, Prop 1.3.
3. Prop 5.2 correct: T/n^{½} → U* = 2^{1/4}Γ(¼)²/(4√π) = 2.204879 with constant offset −2.8284; slopes → 0.5.
4. W₀·Δx_built PROVED live; ρ_op is the right statistic (Frobenius ρ → 0 always); coupled sign only for κ ≥ κ₀.
5. Muon dead vector: exact reduction and deterministic descent PROVED (c_{5,4} ≤ 0.32386, c_{5,8} ≤ 0.22435).
6. Muon reads: multilinear reads in law PROVED ("if" only); nonlinear continuations need the vector-level CLT: OPEN.
7. T1a.6: class (iv) PROVED realised (Lion, ξ₃ ⊥ ξ₁, ξ₂; gradient-norm read random, sd 0.1512); class (iii) OPEN.
8. Prop 2.4(b) realisation OPEN; the AEC-failure requirement is a heuristic; the one-scalar exact case PROVED.
9. Attention: Φ + c ≠ 0 a.s. PROVED under (D), (Z); total ≠ 0 as t → 0 PROVED given (T); (T) for sign-type OPEN.
10. Mixed Adam: reduced; structural part PROVED, trained-CLT part OPEN, no Adam instance of a random vector-level limit.
