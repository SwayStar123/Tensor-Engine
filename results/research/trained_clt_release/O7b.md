# O7b — matrix–vector sums after sign / Lion / H_ε levels: exact exponents, ε-regimes, nesting

Worker O7b. Read: CLAUDE.md; `P452_referee_T4.md` (all, §2 first); `P452/T4b.md` §2, §4, §5.1–5.4, §6; `P452/T4a.md` §4.4,
§5; spec `p450_followups_v2.md` §0, §C (O7), Task 5 "Release models". Not used: `F_rates.md`, `B_CLT.md` beyond headings.
No code run. Constants hand-computed. ε := n^{-1/2}; P_n := (1/n)Σ_j; "exponent" e means rms ≍ n^{e+o(1)}.
Status: PROVED / CONDITIONAL / OPEN / REFUTED. Hypotheses H1.. are listed per theorem; each theorem names the engine
computation it supports in "Engine:".

## 0. One-paragraph result

For a hidden matrix updated by sign / Lion / Adam at ε̃ = n^{-γ} (step 1, Gaussian frozen columns) and a zero-limit
read, y_i = −η·F(ρ_i) + O_P(n^{-1/2}√log n) *uniformly in i*, with the exact radial law (Lemma 1)
F(ρ) = ⟨c, ρ̂⟩ m(|ρ|/ε̃). So rms(y) is the rms of an angular function of the row vector ρ_i and nothing else. With α the
small-ball exponent of the live part ρ̊_L of the row (P(|ρ̊_L| ≤ t) = t^{α+o(1)}): e(γ, α) = −½ + ½·min(γ,½)·(2 − min(α,2))
(Thm 2). α ≥ 2 (equivalently E|ρ̊_L|^{-2} < ∞ up to log) restores −½ and is necessary (Thm 1). CE1 is α = 1. Nesting: with
row-wise coupling the worst case is governed by the product of singular weights; with scalar coupling (the real
training dynamics of CE1-type models) exponents are unchanged and only (log n)^k accumulates (Thm 3, 4); an explicit
program-level coincident composition has exponent −1/8 (CE-N), so the nested premise is a real premise.

## 1. Setting (class 𝒢)

Hidden matrix W (n×n), entrywise update ΔW = −(η/n)·Q(G), G_ij = ⟨ρ_i, σ_j⟩, ρ_i ∈ ℝ^B the row vector over B distinct
input columns, σ_j ∈ ℝ^B the column vector (j-th coordinates of the B frozen input vectors). A read y_i = (ΔW x)_i =
−η P_j[Q(G_ij) x_j] with x = a vector of the program (limit zero: "zero-limit sum"). Q = sign (Q₀), Lion step 1, or
Q_τ(g) = g/(|g| + τ) (bias-corrected Adam step 1, τ = ε̃ relative to the training-scale gradient; sign = τ = 0).

- H1 (rows) Given the columns, rows ω_i iid with all moments. ρ_{u,i} = χ_u r_{u,i}, r_u ϑ-free init rows (step-1
  gradients are init quantities, T4b §4 "Scope"), χ_u = χ̊_u + ε ζ_u, ζ tight. Live L = {u: χ̊_u ≠ 0}, dead Z = {u: χ̊_u = 0}.
- H2 (columns) (σ_j, x_j) iid, σ ~ N(0, I_B) (init Gram → I), x_j = ⟨c, σ_j⟩ + ξ_j, ξ independent centred.
- H3 (zero limit) c_L = 0: the read is uncorrelated with every live column (the zero-limit condition; c_Z ≠ 0 is the
  "non-factorising" pattern). Write κ_i := ⟨c, ρ_i⟩ (CLT-scale: κ_i = ε⟨c_Z, ζ∘r_Z,i⟩).
- H4 (uniform LLN) E_n := sup_{r∈ℝ^B} |P_j[Q_1(⟨r,σ_j⟩)x_j] − E[·]| = O_P(n^{-1/2}√log n), sup over all r simultaneously
  (so over data-dependent rows). B = 2: T4b §5.1 step 2 (DKW, with the √log n truncation; refereed CONFIRMED). General
  B: the class {Q_1(⟨r,·⟩)x} is VC-subgraph, so a standard empirical-process bound (not fetched; hypothesis).
- H5 (small ball) P(|ρ̊_L| ≤ t | w) ≍ t^{α} up to polylog, uniformly for w in compacts, where w := κ/ε (an O(1) row
  variable, E w² ∈ (0,∞)); α ∈ [0,∞] (α = 0: L = ∅; α = ∞: |ρ̊_L| ≥ c or superpolynomially small tails). Common exact
  scalar row factors are removed from ρ for τ = 0 (sign is 0-homogeneous: they cancel in direction).

## 2. CE1 rebuilt by hand (explicit ψ), and what makes ρ̊ live on a line

Model T4b §5.1: s₁,s₂ ~ N(0,I_n), R frozen N(0,1), h_u = W s_u, f_u = P_i[Rψ(h_{u,i})], loss ½(f₁−1)² + ½f₂²,
χ̊ = (−1, 0), χ₂ = f₂⁽⁰⁾ = ε ζ_n. One step; read y = ΔW s₂ (limit 0).
Hand-checkable choice ψ(x) = x²/2 (ψ' = x, simple zero, ψ'' = 1; the proofs of T4b §5.1 need only the zero structure and
moments). Then A_i = χ₁h_{1i} ≈ −h_{1i}, B_i = ε ζ h_{2i}; ρ_i = R_i(A_i, B_i).

Row identity (T4b step 1; referee-checked): y_i = −η sign(R_i) Φ_n(θ_i), Φ(θ) = E[sign(cosθ s₁ + sinθ s₂) s₂] = √(2/π) sinθ
(E[X sign Y] = √(2/π) Cov(X,Y)/sd Y with Y = cosθ s₁ + sinθ s₂, Cov(s₂,Y) = sinθ). Hence
y_i² ≈ (2η²/π) B_i²/(A_i² + B_i²). Conditional on h₂ (independent of h₁ at the limit), with b = |B|,
E_{h₁}[b²/(h₁²+b²)] = b² E[1/(Z²+b²)] = b √(π/2) e^{b²/2} erfc(b/√2)   (∫e^{-z²/2}/(z²+b²)dz = (π/b)e^{b²/2}erfc(b/√2);
check b→∞: LHS ≈ √(2π)/b², RHS ≈ (π/b)·e^{b²/2}·e^{-b²/2}√2/(b√π) = √(2π)/b² ✓) = √(π/2)·b·(1 + O(b)).
Therefore P_n y² = (2η²/π)√(π/2) ε|ζ|E|h₂| (1+o(1)) = (2η²/π) |ζ| ε (1+o(1)), using E|h₂| = √(2/π).
rms(y) = η√(2|ζ|/π) n^{-1/4}: e.g. η = 1, |ζ| = 1: 0.798·n^{-1/4}. This is the referee's formula
P_n y² = 2η² p₀ E|ψ'(Z)||ζ| n^{-1/2} with p₀ = φ(0)/ψ''(0) = 0.3989 and E|Z| = 0.7979 (2·0.3989·0.7979 = 0.6366 = 2/π ✓).
(For SiLU: referee p₀ = 0.809.) Mechanism: rows with |h₁| ≲ ε|ζh₂| (fraction ≍ ε) have y = O(1).

Diagnosis (which feature, by what I checked in the formula):
1. Needed: a dead position (χ̊_u = 0), so a component of ρ is *pure perturbation* (B ∝ ε, additive, not ∝ ρ̊). If all
   positions are live, ρ_i(ϑ) = M(ϑ)ρ̊_i with M → I at rate ε, a 0-homogeneous F satisfies |F(Mρ̊) − F(ρ̊)| ≤ K|M−I|
   uniformly in i (segment stays at |ρ_s| ≥ (1−|M−I|)|ρ̊|, |∇F| ≤ K/|ρ|), no premise on ρ̊. B = 1 cannot have this
   failure (a single live component has only a sign). So B ≥ 2 with a dead position.
2. Needed: ρ̊_L has small-ball exponent α < 2 (CE1: one live coordinate, α = 1 with a bounded density at 0).
3. Needed: the read correlated with the dead column (c_Z ≠ 0). If c = 0, F ≡ 0 and y = O_P(n^{-1/2}√log n) uniformly
   (Prop 1.3 below). Not needed: one position / B = 1, a single head (the factor R_i is common and cancels).

Prop 1.3 (PROVED under H1–H4; Engine: reads uncorrelated with all columns). If c = 0 (any ρ_i, any perturbation, any
nesting depth, columns frozen) then max_i |y_i| ≤ η E_n = O_P(n^{-1/2}√log n). Proof: y_i = −η P_j[Q(⟨ρ_i,σ_j⟩)x_j] and
E[Q(⟨ρ,σ⟩)x] = 0 for all ρ (x ⟂ σ, centred), so |y_i| ≤ η sup_r|(P_j − E)[...]| = ηE_n by H4 (sup over all r, incl. ρ_i). ∎

## 3. Exact row law and two-sided bound (Gaussian columns)

Lemma 1 (PROVED, H2). F_τ(ρ) := E[Q_τ(⟨ρ,σ⟩)x] = ⟨c, ρ̂⟩ m(|ρ|/τ), m(s) := E[Q_1(sz)z] = s·g(s), g(s) = E[z²/(1+s|z|)],
z ~ N(0,1); τ = 0: F_0(ρ) = √(2/π)⟨c,ρ̂⟩.
Proof: σ = zρ̂ + σ_⊥, ⟨ρ,σ⟩ = |ρ|z, x = ⟨c,ρ̂⟩z + ⟨c,σ_⊥⟩ + ξ, Q_τ(|ρ|z) = Q_1(|ρ|z/τ); the σ_⊥, ξ terms vanish by
independence and centring. ∎

Lemma 2 (PROVED). 0.385·min(s,1) ≤ m(s) ≤ min(s, √(2/π)).
Proof: g ≤ 1, and g ≤ E|z|/s = √(2/π)/s. Cauchy–Schwarz: 1 = (E z²)² ≤ E[z²/(1+s|z|)]·E[z²(1+s|z|)], so
g ≥ 1/(1 + sE|z|³) = 1/(1 + 1.596s) (E|z|³ = 2√(2/π)); s/(1+1.596s) ≥ min(s,1)/2.596. ∎

Cor 3 (PROVED, H2–H4, H3). With d_i := max(|ρ_i|, τ):  0.148·η²κ_i²/d_i² ≤ F_τ(ρ_i)²η² ≤ η²κ_i²/d_i², and
y_i = −ηF_τ(ρ_i) + e_i, |e_i| ≤ ηE_n.
(ρ_Z²/|ρ|²)·m(|ρ|/τ)² ≥ (ρ_Z²/|ρ|²)(0.385)²min(|ρ|/τ,1)² = 0.148 ρ_Z²/d²; upper bound from m ≤ min(s,1).) ∎
This is the central object: P_n y² ≍ P_n[κ²/max(|ρ|,τ)²] (+E_n²).

## 4. Theorem 1 (exponent classification and the premise restoring −½), τ = 0 or τ ≪ ε

J(ε) := E[κ²/(|ρ̊_L|² + κ²)] (so ≍ P_n y² by Cor 3 with |ρ|² = |ρ̊_L|² + |κ-part|², dead part ≍ κ).

Theorem 1 (PROVED under H1–H5). Let τ ≤ ε. (a) P_n y² = O_P(J(ε) + log n/n) and J(ε) ≤ E min(1, κ²/|ρ̊_L|²).
(b) J(ε) = ε^{min(α,2)+o(1)}; hence rms(y) = n^{-min(α,2)/4+o(1)}; exponent −½ iff α ≥ 2.
(c) If α < 2, P_n y² ≥ c J(ε) w.h.p. (lower bound), so (b) is the exact exponent.
(d) Exactness without small-ball regularity: J(ε)/ε² ↑ E[w²/|ρ̊_L|²] as ε ↓ 0 (monotone convergence); so
    P_n y² = O(ε²) with no log ⟺ E[w²|ρ̊_L|^{-2}] < ∞ (the referee's heuristic weighted-L² premise, here exact).
Proof. (a) Cor 3. (b) Upper: for a' ∈ [0,2], x²/(1+x²) ≤ x^{a'}, so J ≤ ε^{a'}E[w^{a'}|ρ̊_L|^{-a'}] < ∞ for a' < min(α,2) (layer
cake with H5). Lower: if |ρ̊_L| ≤ ε and w ∈ [½,2] then κ²/(|ρ|²+κ²) ≥ 1/17, so J ≥ P(|ρ̊_L| ≤ ε, w∈[½,2])/17 = ε^{α+o(1)}
(α < 2); for α ≥ 2, J ≥ ε²E[w²1{|ρ̊_L|≤1}/(1+ε²w²)]/2 ≥ cε². (c) the summands s_i ∈ [0,1], Var(P_n s) ≤ E s/n, Chebyshev with
nJ → ∞ for α < 2. (d) monotone convergence on w²ε²/(ρ²+ε²w²)/ε² = w²/(ρ²+ε²w²) ↑ w²/ρ². ∎
Boundary counterexample (necessity): CE1 / §2 (α = 1): exponent −¼ exactly; ℓ = 2 (two independent live coordinates):
J ≍ ε²·p₂(0)·2π·log(1/ε)/… (log divergence of ∫d²ρ/|ρ|² in two live dimensions): exponent −½ with √log n (α = 2 is the boundary, −½ kept).
Fractional: a zero of order m of ψ' gives α = 1/m, exponent −1/(4m) (consistent with T4b CE1-power, which only claimed the
scalar n^{-1/(2m)} and an upper bound; Theorem 1(b) gives the vector rate for the planted-zero model rigorously when the
H5 regularity holds).
Engine: the engine may read a zero-limit vector sum at exponent −½ iff α ≥ 2 (premise "(W2)": E|ρ̊_L|^{-2} < ∞ up to
polylog), at −α/4 for α ∈ [1,2) (so −¼ is an upper bound for every α ≥ 1), and as an O(1) / stated quantity for α = 0.

Prop 1.4 (Z = ∅; PROVED under H1, H2). All positions live and the read is correlated with a live column: not a zero-limit
sum (engine reads the aligned size); ρ_i = Mρ̊_i gives sup_i|y_i − ŷ_i| ≤ K|M−I| + E_n = O_P(ε√log n): sup-norm rate −½
with no premise on ρ̊. (Shows dead positions, not live ones, cause the loss.)

## 5. Release-like rows (α of the live, direction-relevant row ρ̊_L)

Per-component small-ball exponent α_u of a live component r_u (common exact factors removed; independent components add:
α_L = Σ_{u∈L} α_u for jointly nondegenerate Gaussian pre-activations / innovations, polylog aside).

| live row component | α_u | E|ρ̊|^{-2} (one live position) | note |
|---|---|---|---|
| tanh backward ψ'(h) = sech²h (common R removed) | ∞ | E cosh⁴h = (2e⁸ + 8e² + 6)/16 = 376.7, finite | exponent −½, no log; prefactor 377 means n ≫ 377 for the asymptotics |
| SiLU / GELU backward ψ'(h), simple zero (T4b Prop 4.2 / §5.1 g* = −1.2785) | 1 | ∫φ/(ψ''²(x−g)²) = ∞ | α = 1 (CE1) |
| backward innovation b = (W_nextᵀg)_i (Gaussian), RMSNorm-fed W_Q/K/V/up/gate (ψ = id case, Lemma 4.3) | 1 | ∞ | bounded density at 0 |
| ψ(a)·b products (SwiGLU down/gate columns; referee T4b gap: P(|SiLU(a)b| ≤ t) ≍ t log(1/t)) | 1⁻ | ∞ | J ≍ ε·log(1/ε): −¼ with √log |
| m live positions, independent components | Σα_u (≥ m) | finite for m ≥ 3 | m = 2: log divergence, −½·√log |

Hand check of the product row: P(|bψ'(a)| ≤ t) = E_a min(1, 2φ(0)t/|ψ'(a)|) ≈ 2φ(0)t·(2p/|ψ''|)·log(1/t) (simple zero); so J(ε) =
E ε²/(r²+ε²) with density ∝ log(1/r) near 0 gives ε·(π/2)·C log(1/ε).
Which release backward rows satisfy −½: tanh-type (always); SiLU/GELU/SwiGLU/RMSNorm-fed (each live position gives α_u = 1):
iff the matrix has ≥ 2 independent live positions (LM cross entropy at uniform init logits: χ̊_u = 1/V − e_label ≠ 0 at every
position, T4b §4 "Reading for networks"), −½·√log at exactly 2, finite at ≥ 3. They fail iff the live part has a single
independent component *and* a dead position carries a column correlated with the read.

## 6. Theorem 2 (Adam at ε̃ = τ = n^{-γ}; crossover)

Theorem 2 (PROVED under H1–H5 with ρ the full row including common factors; polylog aside). One step, zero-limit read:
y_i² ≍ η²κ_i²/max(|ρ_i|,τ)² (Cor 3), and with M := max(τ, ε):
P_n y² ≍ ε²·M^{min(α,2)−2} (log at α = 2), hence

   e(γ, α) = −½ + ½·min(γ,½)·(2 − min(α,2)): rms = n^{-½}·ε̃^{-(2−α)/2} for α < 2 and ε̃ ≥ ε; n^{-α/4} for ε̃ ≤ ε; n^{-½} (log) for α ≥ 2.

Proof. Upper: Cor 3 and E[κ²/max(|ρ̊_L|,M)²]-type bound: E[ε²w²/max(|ρ̊_L|, M)²] = ε²(M^{-2}P(|ρ̊_L|≤M) + ∫_{M}^∞ r^{-2}dP) =
ε²M^{α-2} (α < 2), ε² log(1/M) (α = 2), O(ε²) (α > 2), using |ρ|² = |ρ̊_L|² + O(κ²) ≤ ... and κ ≍ ε w. Lower: Cor 3's 0.148 constant and
the same integral (for α<2 via Chebyshev as in Thm 1(c); the max(|ρ̊_L|, κ) ≥ ... differs by ≤ 2 on the relevant set). ∎
Closed form at α = 1 (bounded density p at 0, w ≡ 1), with the max-form: ∫ ε²/(max(|r|,τ)² + ε²)p dr ≈ p(0)[2τε²/(τ²+ε²) +
2ε(π/2 − arctan(τ/ε))] → 4p(0)ε²/τ (τ ≫ ε), πp(0)ε (τ ≪ ε): crossover exactly τ ≍ ε = n^{-1/2} (γ = ½), as the referee said
for CE1. Linearisation check (τ ≫ ε): y_i ≈ −ηκ_i/max(…) with ∂F_τ/∂ρ_Z = κ_τ(r) = (1/τ)k(r/τ), k(x) = 2∫₀^∞φ(s)/(1+xs)²ds,
k(0) = 1, k(x) ≤ 2φ(0)/x, so ∫₀^∞k² ≤ 1 + 4φ(0)² = 1 + 2/π < 1.64 (finite), giving P_n y² ≈ 2p(0)(∫k²)E[κ²]/(τ)... ≍ ε²/τ.
Table (rms exponent): rows α; columns γ.
| α \ γ | 0 (fixed ε̃, Thm B) | ¼ | ½ (regime (b), ε ≍ σ) | > ½ (regime (a)) |
|---|---|---|---|---|
| ≥ 2 | −½ | −½ | −½ | −½ |
| 1 | −½ | −3/8 | −¼ | −¼ |
| 0 (all dead) | −½ | −¼ | 0 | 0 |
(α = 0, γ = ¼: −½ + ¼ = −¼. α = 0 means y_i ≍ κ_i/τ: rms = n^{-1/2}/ε̃ = n^{-1/2+γ} = (s/ε)·CLT size, the T5 regime-(c)
bound, now attained.) For α = 0 and γ ≥ ½ the sum is O(1): the engine must not read CLT size.
Regime map (spec §0): γ = 0 fixed ε̃ (Thm B/T4a Thm A: smooth, −½ for every α, no premise); 0 < γ < ½: σ ≪ ε ≪ s (regime (c));
γ = ½: regime (b); γ > ½: regime (a), Adam ≈ sign (Thm 1). So the release models' regime-(b)/(a) groups with a single live
independent row component and a dead position read: −¼; with ≥ 2 live components: −½ (√log).
Engine: `Assumptions.unaligned_sums` scale for a zero-limit vector sum under TRAINED_CLT-vector: size n^{e(γ,α)} with γ from
ord ε − ord s (the engine's ε rule) and α from the graph (§9). At γ = 0 the existing D0 (ii) (C2) reading is unchanged.

## 7. Positions, batch, heads, history (answers to the suggested questions)

- *More positions / batch B ≥ 2.* Live positions raise α by α_u each (distinct input columns with independent row
  components). Dead positions add nothing: they only enlarge κ. So B ≥ 2 helps iff at least two positions are live and
  independent; ℓ = #independent live column groups.
- *A second head.* Heads on the same position share the column σ_u, so ρ_{u,i} = Σ_h R^{(h)}_i χ_{u,h} ψ'(h_{u,i}) is one
  scalar per column: no new dimension. A second head helps only if it feeds a different input column. (Model M2H of §8
  has one head per position: independent R^{(1)}, R^{(2)}: that is B = 2 distinct columns.)
- *Common factor (single head, ψ = id).* ρ_i = R_i(χ₁,χ₂): direction constant, α = ∞: y = −η sign(R_i)√(2/π)χ₂/|χ| uniformly,
  exponent −½. The CE1 effect needs a ψ' with a zero (α = 1) or independent per-position innovations.
- *Adam history m = 2 (β₂ > 0), step 2.* Prop 7.1 (PROVED for B = 2 Gaussian columns, fixed m = 2, ε = 0 / H_ε): let
  Ã ∈ ℝ² be the live history row (Ã_k = step-k live entry coefficient) and B⃗ ∈ ℝ² the dead history coefficients;
  with Q₀(g₁,g₂) = (a₁g₁+a₂g₂)/√(b₁g₁²+b₂g₂²) (T4b §5.3), g_k = Ã_kσ₁ + B_kσ₂, and a dead read x = σ₂:
  |F^{hist}(Ã,B⃗)| ≤ C(|B⃗|/|Ã|)(1 + log₊(|Ã|/|B⃗|)).
  Proof: Q₀ odd and 0-homogeneous: Q₀(σ₁Ã + σ₂B⃗) = sign(σ₁)Q₀(Ã + tB⃗), t = σ₂/σ₁; F^{hist}(Ã,0) = E[sign(σ₁)σ₂]Q₀(Ã) = 0.
  On |σ₁| ≥ η := 2|B⃗|/|Ã|·(1+…) expand Q₀(Ã+tB⃗) = Q₀(Ã) + t∇Q₀(Ã)·B⃗ + O(t²|B⃗|²/|Ã|²) (|∇Q₀| ≤ C/|g|,
  |∇²Q₀| ≤ C/|g|²); the linear term gives E[σ₂²]E[1/|σ₁|; |σ₁| > η]∇Q₀·B⃗ = 2φ(0)log(1/η)(C/|Ã|)|B⃗|, the quadratic term
  E[σ₂²σ₁^{-2}; |σ₁|>η]|B⃗|²/|Ã|² ≲ (1/η)|B⃗|²/|Ã|² ≍ |B⃗|/|Ã|, the region |σ₁| ≤ η has probability ≍ η and |Q₀σ₂| = O(1). ∎
  (This is the CE2 log of T4b §5.3, derived directly.) Consequence: the singular weight is 1/|Ã| with |Ã| the *history* norm
  (common exact factors removed), so the small-ball exponent α_H is that of |Ã|: if the live rows of the two steps do not
  vanish simultaneously (disjoint zero sets, as ψ'(h₁) and ψ'(h₁ + y₁) in CE1: zeros g* and g* ± a) then |Ã| ≥ c, α_H = ∞,
  and the step-2 *increment* is −½ with a log. Does not help the cumulative sum: the step-1 increment (history length 1,
  sign) keeps exponent −¼ in every later θ_k (the read at θ_k contains ΔW^{(1)}x). So history does not restore −½ for
  matrix–vector sums unless the step-1 term is itself in class α ≥ 2.
- Net: CE1's n^{-¼} is not an artefact of one position or one step; it is the α = 1 (single live row component) pattern, and
  it needs a dead position read.

## 8. Nesting

### 8.1 Exactly solvable model M2H (two heads on two positions, ψ = id): sign at steps 1..k
f_u = P_i[R^{(u)}_i h_{u,i}], u = 1,2, R^{(1)}, R^{(2)} independent frozen N(0,1), loss ½(f₁−1)² + ½f₂², sign descent.
Because ψ' ≡ 1 the gradient is exactly G_ij = R^{(1)}_iχ₁σ_{1j} + R^{(2)}_iχ₂σ_{2j} and the state is the pair
χ^t = (χ₁^t, χ₂^t); every step is the exact scalar map (no remainder: f_u is linear in W):
χ_u^{t+1} = χ_u^t − η P_i[R^{(u)}_i Φ_{n,u}(ρ_i^t)],  ρ_i^t = (R^{(1)}_iχ₁^t, R^{(2)}_iχ₂^t),  Φ_n → √(2/π)ρ_u/|ρ| (up to E_n).
Population one-step maps (hand computation, E_{R₁}[1/√(c²R₁²+τ²)] = (2φ(0)/c)(log(1/τ)·1 + O(1))):
  χ₁ ↦ χ₁ − η√(2/π)E|R₁| sign χ₁ (live, O(1) move),
  χ₂ ↦ χ₂·[1 − c_t L_t],  c_t = 2η/(π|χ₁^t|) (= √(2/π)·2φ(0)·η/|χ₁|; matches κ = 2η/π of T4b §5.1 at |χ₁| = 1, E R₂² = 1),
  L_t = log(1/|χ₂^t|) + O(1).
Vector after step t: P_n(y₂^t)² = (2η²/π)E[R₂²χ₂²/(R₁²χ₁²+R₂²χ₂²)] = (2η²/π)·πφ(0)E|R₂||χ₂|/|χ₁| = (2η²/π)|χ₂^t|/|χ₁^t|·(1+o(1))
(∫b²/(u²+b²)du = π|b|; φ(0)E|R₂| = 1/π; so the constant is 2η²/π ✓).

Theorem 3 (PROVED for fixed k by induction, using T4b §5.1 steps 4–5 [Log lemma and the monotone sandwich in (c₁,c₂)],
valid when χ̊₁^t ≠ 0 for t < k and E_n ≪ the main term). In M2H: |χ₂^t| = ε|ζ₀|(½c log n)^t (1+o_P(1)), c = Π-type constants
with alternating signs; scalar zero-limit f₂ is O_P(ε (log n)^t); each vector y₂^t has exponent −¼ with rms ≍ n^{-1/4}(log n)^{t/2}.
Not uniform in k: iterating χ ↦ −c χ log(1/|χ|), the dead loss factor leaves CLT size when c log(1/|χ|) ≈ 1, at
k* ≍ log n/log log n steps. Verdict: nested sign with scalar coupling: exponent unchanged (scalars −½, vectors −¼), (log n)^k growth.
Engine: a CLT read after k sign steps must carry a (log n)^k factor, and is void for k ≳ log n/log log n (duration transfer).

### 8.2 General propagation: row-wise coupling (one-sided class)
Class 𝒪: the frozen columns σ_j are init quantities (first hidden matrix fed by frozen features); step m's row vector is
ρ^{(m)}_i = ρ̊^{(m)}(ω_i) + δ^{(m)}_i with (H6) |δ^{(m)}_i| ≤ C E_i(ε + E_n + Σ_{l<m}|y^{(l)}_i − ŷ^{(l)}_i|), ŷ^{(l)} the limit row
output (coupling through the row's own earlier outputs, Lipschitz; finitely many scalars enter through ε).
Let d_m := max(|ρ̊^{(m)}_L|, τ), D_m := |y^{(m)}_i − ŷ^{(m)}_i|.

Lemma 5 (PROVED, H1–H4, H6; deterministic): D_m ≤ K_m·[E_n + min(1, (ε+E_n)W_m)], W_m := 1 + Σ_{j≤m}Π_{l=j}^m d_l^{-1}.
Proof: |F(ρ+δ) − F(ρ)| ≤ K min(1, |δ|/d) for 0-homogeneous F with |∇F| ≤ K/max(|ρ|,τ) (Cor 3 / Lemma 1: |∇F_τ| ≤ K/max(|ρ|,τ):
F_τ(ρ) = F_1(ρ/τ), ∇F_1 bounded, |∇F_1(r)| ≤ K/|r|; if |δ| ≥ d/2 use boundedness). Induct on m: D_m ≤ K(E_n + min(1, C(ε + E_n +
Σ_{l<m}D_l)/d_m)), and Σ_{l<m}D_l ≤ Σ_l K_l min(1,(ε+E_n)W_l) + ...; unrolling gives the block products. ∎

Theorem 4 (PROVED under H1–H4, H6 and (W2*)). If E[W_m²] < ∞ for m ≤ k then P_n D_m² = O_P(ε² log n + E_n²), exponent −½ at depth k.
More generally P_n D_m² = O_P(E min(1, ε²W_m²)) = n^{-min(α_Π,2)/2+o(1)}, α_Π := small-ball exponent of the *block products*
Π_{l=j}^m d_l. (W2*) ⟸ all levels α_l ≥ 2 independent, or tanh-type rows (E Π cosh⁴ < ∞).
Independent simple zeros per level (each P(d_l ≤ t) ≍ t) give P(Π ≤ t) ≍ t log^{k-1}(1/t): α_Π = 1, so even without coincidence the
*bound* is only −¼ (consistent with CE1-type nesting). Coincident simple zeros (same coordinate at k levels) give α_Π = 1/k: bound −1/(4k).
Engine: the nested upper reading is −min(α_Π,2)/4; −½ at depth k needs (W2*) = T4b (X*) with the L² weights.

### 8.3 Program-level counterexample CE-N (coincident composition; REFUTES "nesting costs only logs" at program level)
Level 1: dead argument ε, live a ~ N(0,1): u(a) = ε/√(a²+ε²) (the row-map y₂ of §2 up to the constant √(2/π); E[u² ·(2/π)] = 2φ(0)ε·(1+o(1))
by ∫ε²/(a²+ε²)da = πε). Level 2 (a P-program: Outer kernel sign(a σ₁ + B₂ σ₂)σ₂ whose dead argument contains the level-1 output):
B₂ := u(a) (constant κ = √(π/2) absorbed), live argument the same a (unchanged zero set), output v = √(2/π)B₂/√(a² + B₂²).
Exact: B₂² = ε²/(a²+ε²), a² + B₂² = (a²(a²+ε²) + ε²)/(a²+ε²), so
  v² = (2/π)·ε²/(a⁴ + ε²a² + ε²).
Substitute a = √ε x: a⁴ = ε²x⁴, ε²a² = ε³x², so v² = (2/π)/(x⁴ + εx² + 1), da = √ε dx:
  E v² = (2/π)·φ(0)√ε ∫ dx/(1 + x⁴ + εx²)·(1+O(√ε)) = (2/π)φ(0)(π/√2)√ε = √ε/√π = 0.5642·n^{-1/4}
using ∫_{-∞}^∞dx/(1+x⁴) = π/√2 and φ(0)π/√2 = √π/2 (0.3989·2.2214 = 0.8862 ✓). So rms(v) = 0.751 n^{-1/8}, versus rms(u) = 0.893 n^{-1/4}
(E u²·(2/π)... = 0.798ε). Exponent −1/8 < −¼: worse than one level. (Numerical sanity: ε = 10⁻⁴, n = 10⁸: E v² ≈ 5.6·10⁻³, rms 0.075.)
Mechanism: the level-1 deviation u ≈ ε/|a| (heavy tail, Pareto-1) enters level 2 additively at coefficient O(1) with the same
zero a = 0; the relative error u/|a| ≈ ε/a² is O(1) at |a| ≈ √ε, mass √ε. This is W₂ = 1/(|a||a|), E W₂² = ∞, α_Π = ½.
Scope (honest): a P-program, not a training trajectory. In M2H (§8.1) the coupling is through scalar averages (H6 fails), and the
exponent stays −¼; in CE1 with SiLU the level-2 live row ψ'(h₁ + y₁^{lim}) has zeros g* ± a ≠ g* (disjoint, noncoincident), so
the −1/8 mechanism is not realised for a ≠ 0. Whether an engine-reachable training trajectory realises coincident zeros with
row-wise O(1) coupling is OPEN (O7b-3 below). For k levels the same chain predicts −1/(4k) (heuristic, not claimed).

### 8.4 CE1 at step 2/3 (hand computation, sketch → CONDITIONAL on Theorem 3's machinery in the SiLU network)
Step 1 gives y₁⁽¹⁾ = −η sign(R)√(2/π)cosθ ≈ −a sign(RA) (a = η√(2/π)): the live pre-activation moves by ±a, a step function of h₁
with a jump at g*. Step-2 live row A⁽²⁾ = χ₁⁽¹⁾ψ'(h₁ + y₁⁽¹⁾): zeros at h₁ = g* ± a (rows with R_iχ̊₁ > 0), so α = 1, density p⁽²⁾(0) > 0.
Dead row B⁽²⁾ = χ₂⁽¹⁾ψ'(h₂ + y₂⁽¹⁾), χ₂⁽¹⁾ = f₂⁽¹⁾ = ε log n·(−κ ζ₀)(1+o(1)) (T4b CE1), so
P_n(y₂⁽²⁾)² ≈ 2η²p⁽²⁾(0)E|ψ'|·|χ₂⁽¹⁾|/|χ̊₁⁽¹⁾| ≍ ε log n. The boundary rows of steps 1 and 2 are disjoint sets (h₁ ≈ g* vs g* ± a), so by
the Theorem-4 bound the cross terms do not compound: exponent −¼ with √log n per step; f₂⁽²⁾ ≍ ε log² n. The row-wise
O(1) spikes of y₂⁽¹⁾ (rows |A| ≲ ε) enter step 2 only multiplied by χ₂⁽¹⁾ ≍ ε log n (negligible). Statement
CONDITIONAL because the SiLU network has non-scalar coupling through ψ'(h₁ + y₁⁽¹⁾) (O(1) row-wise shift, a step function, whose
ε-deviations are heavy-tailed): the argument needs Lemma 5 with the transversality that zeros g*, g* ± a are disjoint (true for a ≠ 0).

## 9. What the engine may read, and Lean statements

Engine reads (sums after a sign / Lion / H_ε step; AdamW at fixed ε̃: unchanged, D0 (ii)):
1. Scalar sums, k = 2: −½ with log (T4b Thm C, refereed). Not changed here.
2. Zero-limit vector sums, step 1, frozen columns, c = 0 (reads uncorrelated with every column): −½ at any depth (Prop 1.3).
3. Zero-limit vector sums with a dead-column read: exponent e(γ, α) of Thm 2, α := small-ball exponent of the live,
   direction-relevant row (derived per primitive: tanh-type ∞, simple zero of ψ' 1, Gaussian innovation 1, product of
   independent components Σ; common exact scalar factors removed). −½ iff α ≥ 2; −¼ as an upper bound for every α ≥ 1; α = 0 and
   γ ≥ ½: O(1), "CLT size" must not be assumed.
4. Nested (k ≥ 2): scalar coupling only: exponents of level 1, with (log n)^k and a depth cap k ≲ log n/log log n;
   row-wise coupling: −min(α_Π,2)/4 as an upper bound, −½ only under (W2*); not certified otherwise ("CLT size assumed" is false in general: CE-N).
5. Cumulative reads after later AdamW steps: min over steps of the exponents (step 1 is sign-like and stays).
Engine computations supported: the D0 licence for vector sums (spec §0 "Not licensed: steps under sign/Lion/H_ε" can be
refined to the table above); `Assumptions.unaligned_sums` scale; checker `trainedCltClass` fault "sign on a hidden matrix"
(planted: CE1 B = 2, SiLU, χ̊₂ = 0, read s₂, exponent −¼; clean: LM CE with m ≥ 3 live independent positions, exponent −½);
the (RS) retained Gram rank supplies the count of independent live components.

Lean-formalisable statements (pure real analysis / measure theory; each ties to a row of the engine table):
- L1 `radial_law`: for z ~ N(0,1), m(s) := E[sz²/(1+s|z|)] satisfies 0.385·min(s,1) ≤ m(s) ≤ min(s,√(2/π)); and
  E[Q_τ(⟨ρ,σ⟩)⟨c,σ⟩] = ⟨c,ρ̂⟩m(|ρ|/τ) for σ ~ N(0,I_B). (Cor 3; supports e(γ,α).)
- L2 `layer_cake`: for X ≥ 0 with P(X ≤ t) ≤ Ct^α (t ≤ 1), E[ε²/(X²+ε²)] ≤ C_α ε^{min(α,2)}·(1+log(1/ε) if α = 2). (Thm 1(b).)
- L3 `mono_conv`: J(ε)/ε² = E[w²/(X²+ε²w²)] ↑ E[w²/X²] as ε ↓ 0 (Thm 1(d)); `integral_B2`: ∫_ℝ b²/(a²+b²)da = π|b|.
- L4 `nested_bound`: the recursion D_m ≤ K(E + min(1, C(ε + ΣD_l)/d_m)) implies D_m ≤ K_m(E + min(1,(ε+E)W_m)) (Lemma 5).
- L5 `ceN_integral`: ∫_ℝ dx/(1+x⁴) = π/√2 and the substitution identity E v² = (2/π)φ(0)(π/√2)√ε(1+O(√ε)) (CE-N).
- L6 `exponent_table`: e(γ,α) = −½ + ½·min(γ,½)(2 − min(α,2)) is monotone nondecreasing in γ on [0,∞), equals −½ at γ = 0 or α ≥ 2,
  −α/4 for γ ≥ ½ (definition used by the engine reader; proved equal to the exponent from L1–L3).

## 10. Verdicts, counterexamples, open problems

Verdicts
| # | claim | status |
|---|---|---|
| 1a | zero-limit vector sum, step 1, Gaussian columns: rms = n^{-min(α,2)/4+o(1)} | PROVED (H1–H5; H4 general-B = standard VC fact, hypothesis; B = 2 proved by T4b step 2) |
| 1b | −½ without log ⟺ E[w²|ρ̊_L|^{-2}] < ∞ (exact) | PROVED (monotone convergence) |
| 1c | −¼ attained (α = 1, dead position, c_Z ≠ 0) | PROVED (explicit §2 hand computation; T4b CE1) |
| 1d | all positions live, or c = 0: −½ sup-norm / uniform | PROVED (Prop 1.3, 1.4) |
| 1e | tanh −½; SiLU/GELU/SwiGLU/RMSNorm-fed: −½ iff ≥ 2 live independent components | PROVED given H5 per row (table §5) |
| 2 | Adam ε̃ = n^{-γ}: e(γ,α) = −½ + ½min(γ,½)(2−min(α,2)); crossover at γ = ½ | PROVED (same hypotheses; Cor 3 two-sided) |
| 2h | history m = 2 raises exponent to −½ for the step-2 increment iff live history rows do not vanish jointly; not for cumulative | PROVED for the stated B = 2, m = 2 computation; general m OPEN |
| 3a | nested, scalar coupling: exponents of level 1, (log n)^k, cap k ≲ log n/log log n | PROVED for M2H; CONDITIONAL (H6′ scalar coupling) in general |
| 3b | nested, row coupling: bound −min(α_Π,2)/4; −½ under (W2*) | PROVED (Lemma 5, Thm 4) |
| 3c | coincident composition exponent −1/8 at program level | REFUTED (nested "−¼ preserved" false for programs): CE-N, hand-checked |
| 3d | a training trajectory realising 3c | OPEN |

Hand-checked counterexamples: (i) §2, CE1 with ψ' = x: P_n y² = (2η²/π)|ζ|ε, rms = 0.798η√|ζ|·n^{-1/4} (E[b²/(Z²+b²)] closed form, erfc check at b → ∞);
(ii) §5 tanh: E cosh⁴h = 376.7 (finite) so no n^{-¼}; (iii) §8.3 CE-N: E v² = √ε/√π, exponent −1/8; (iv) §8.1 M2H recursion χ₂^{t+1} = χ₂^t(1 − (2η/π|χ₁|)L_t), P_n(y₂)² = (2η²/π)|χ₂|/|χ₁|.

Open problems (crisp)
- O7b-1: general-B H4 (uniform bound sup_r over {Q_1(⟨r,σ⟩)x}) with explicit √(log n/n) in the engine's non-Gaussian columns
  (SiLU/tanh features, RMSNorm-fed): proved only for B = 2 (T4b step 2); Gaussian columns assumed for the exact law (Lemma 1).
  For non-Gaussian columns F loses its radial form; the exponent classification should persist if |∇F| ≤ K/|ρ| holds (P3 of T4a Prop B.2).
- O7b-2: prove H5 (small-ball regularity of live rows) from graph structure for products ψ(a)b with correlated Gaussians
  (the T4b (Col′) bucket), and decide ℓ for attention-mixed columns.
- O7b-3: an engine-reachable training trajectory with coincident singular sets and row-wise O(1) coupling (would realise CE-N), or a
  proof that dynamical structure (the live update shifts the zero set, ψ' evaluated at h + y) always makes them disjoint for a ≠ 0.
- O7b-4: Theorem 3 in general (SiLU network, any k): the heavy-tailed (Pareto-1) row deviations enter via ψ'(h + y_1^{lim}); prove (W2*)-type
  transversality there and the (log n)^k accumulation without M2H's scalar closure. Also the depth cap k* uniformity (duration transfer).
- O7b-5: Adam history m ≥ 3 and long β₂ memory: F^{hist} gradient bound |∇F^{hist}| ≤ K/|Ã| with history norm.
- O7b-6: the damped-source case α = 0 at γ = ½ (all-dead, regime (b)): the sums are O(1) in rows, but in the rescaled variable
  √n·g they are smooth of fixed relative ε̃' (Thm B scope): reconcile with D0 (C2) and O4.
