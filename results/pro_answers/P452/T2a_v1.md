# P452 T2a: onset window for sums of monomials with positive coefficients (items 1 and 5)

Scripts: `P452/scripts/t2a/` (`onsetlib.py`, `euler.c`, `examples.py`, `random_check.py`, `rays.py`, `cor12_check.py`; their
outputs `outputs_*.txt`). Seeds: `random_check.py` 20260101, `rays.py` 7, `cor12_check.py` 11; `examples.py` is deterministic.
Numerics confirm, they prove nothing.

## 0. Verdicts

| Claim | Verdict |
|---|---|
| Unrefereed LP over (row, term) pairs is the first-onset exponent: `c n^σ* ≤ T ≤ C n^σ* ln n`, ODE and unit Euler | **PROVED** (Thm A). The unrefereed route is correct as stated. Per-row Jensen is valid, and so is Jensen over pairs (§2.3); different offsets e_im cause no trouble. |
| Euler with η = 1 (not small) | **PROVED**: same bounds, steps `≤ 1 + C n^σ* ln n`. Convexity of softplus gives it exactly. Overshoot changes constants only (it is bounded by `Σ c₊`). |
| Cor 1.2 for sums | **PROVED** in the form Cor A.1 (α is a supersolution `M_p α ≥ 1`, not an equation). |
| Prop 1.3 (no log) for sums | **PROVED** (Prop A.2, ODE and Euler). Hypothesis is on a sub-system of exact pairs. |
| Exponent of each T_i (quantities saturate and become constants) | **PROVED** at exponent level (Thm B): `lim ln T_i / ln n = L_i := max_{Z∌i} σ(Z)`, in the capped model (S). `T_i ≥ c n^{L_i}` has no log loss. Polylog window for T_i, i not first: **OPEN**. |
| `T = max_i T_i` is not described by the LP's value | **PROVED** (example E3: `σ* = 1`, `L = (1, 3)`). Exponent of T is `max_{Z≠[N]} σ(Z)`. |
| σ*(r) concave, piecewise linear, positively homogeneous along rays | **PROVED** (Thm C). Per-quantity `L_i(r)` and `T_max` exponent are PL and homogeneous but **not concave** (R4, REFUTED if one assumed it). |
| Exact rational certificate | primal δ, dual y, plus (for the whole ray function) a finite family with Farkas multipliers; checker in §6. |

## 1. Setting and notation

Pairs p = (i, m), P := all pairs, M_i := terms of row i. For p: `M_p := A^{(m)}_{i·} − e_i ∈ ℝ^N` (row vector; `M_p δ = ((A^{(m)} − I)δ)_i`), offset e_p ≥ 0.
Model: `ẋ_i = Σ_{m∈M_i} c_p n^{−e_p} Π_j x_j^{A^{(m)}_{ij}}`, `x_i(0) ∈ [a, b] n^{−d_i}`, `d_i > 0`, `0 < ε₀ < 1`, `x^0 := 1`; Euler: `x_i(k+1) = x_i(k) + RHS(x(k))`. `|M_i|`, N, A, e, d, a, b, c±, ε₀ are fixed as n → ∞.

For Z ⊊ [N] define the **LP with saturated set Z**:
`σ(Z) := max{σ : ∃δ ∈ [0,d]^N, δ_Z = 0, e_p + M_p δ ≥ σ for every pair p with row(p) ∉ Z}`.
`σ* := σ(∅)` (the proposed LP). `σ(Z) ≥ min_{p∉Z} e_p ≥ 0` (δ = 0).
Dual (von Neumann minimax on the bilinear form, no LP theory needed; compact convex sets):
`σ(Z) = min_{y ∈ Δ(P_Z)} [ Σ_p y_p e_p + Σ_{j∉Z} d_j (w_j)⁺ ]`, `w = Σ_p y_p M_p`, `P_Z := pairs with row ∉ Z`.
Weak duality, directly: `σ = Σ y_p σ ≤ Σ y_p (e_p + M_pδ) = y·e + w·δ ≤ y·e + Σ d_j w_j⁺`. Data rational ⇒ optimal vertices rational.
For y write `y_i := Σ_m y_{im}` (row weights, `Σ_i y_i = 1`).

## 2. Theorem A (first onset, sums): PROVED

**Hypotheses.** (H1) c_p measurable (or constants) with `c_p ≤ c₊` for all p, and `c_p ≥ c₋ > 0` for every p in the support of some dual optimum y (for convenience one takes all p; this refinement is free, see Remark A.3). (H2) `A ≥ 0`, `e ≥ 0`, `d > 0`: *necessary* for monotonicity; with A of mixed sign the Jensen step and nondecreasing u fail. (H3) `x_i(0) ≤ b n^{−d_i}` for the lower bound, `x_i(0) ≥ a n^{−d_i}` for the upper bound. ODE: x absolutely continuous, equation a.e.
**Conclusion.** `T := first time max_i x_i ≥ ε₀`. For n ≥ n₀: `c n^{σ*} ≤ T ≤ C n^{σ*} ln n`, with
`T ≤ [ (Σ_i y_i d_i) ln n + ln(ε₀/a) ] n^{σ*} / (c₋ a^{Σ w⁺}) ` for any dual optimum y (ODE), and `c = min(b, ε₀/4)/(c₊ |M|_max max(2b,1)^{A_max})`. Euler: same `c`, and the number of steps is `≤ 1 + [ (Σ y_i d_i) ln n + ln(ε₀/a) ] / ln(1 + c₋ a^{Σw⁺} n^{−σ*})`, so `≤ C n^{σ*} ln n` (and `≤ C ln n` if σ* = 0).

**Lower bound (bootstrap with every pair's constraint).** Let (δ, σ*) be primal optimal. `B_j := 2b n^{−δ_j}` if δ_j > 0, `B_j := ε₀/2` if δ_j = 0. Suppose `x_j ≤ B_j ∀j` on [0, t). With `B_max := max(2b,1)`:
`Π_j B_j^{A_ij} ≤ B_max^{ΣA} n^{−(A^{(m)}δ)_i}` (factors with δ_j = 0 are ≤ 1), so by the pair constraint `e_p + (A^{(m)}δ)_i ≥ δ_i + σ*`:
`ẋ_i ≤ c₊ Σ_m n^{−e_p − (A^{(m)}δ)_i} B_max^{ΣA} ≤ C₁ n^{−δ_i − σ*}`, C₁ := c₊|M|_max B_max^{A_max}.
Hence `x_i(t) ≤ b n^{−d_i} + C₁ t n^{−δ_i−σ*}` (ODE; Euler: t = k, induction on k, since each increment is bounded by the same quantity). This is `< 2b n^{−δ_i}` for δ_i > 0 when `t < b n^{σ*}/C₁`, and `< ε₀/2` for δ_i = 0 when `t < (ε₀/4) n^{σ*}/C₁` (using `b n^{−d_i} < ε₀/4`, n large). Continuity (first exit time) closes the bootstrap. Then max_i x_i < ε₀ (n large, `2b n^{−δ_j} < ε₀` for δ_j > 0). All pairs enter because the bound for each row needs each of its terms small. ∎

**Upper bound, ODE.** `u_i = ln x_i` is absolutely continuous (x_i ≥ x_i(0) > 0), `u̇_i = Σ_m c_p exp(z_p)`, `z_p := −e_p ln n + M_p u`. Let y be a dual optimum on pairs, `Φ := Σ_i y_i u_i`. Then
`Φ̇ = Σ_i y_i Σ_m c_p e^{z_p} ≥ c₋ Σ_i Σ_m y_{im} e^{z_p}` (because `y_i = Σ_m y_{im} ≥ y_{im}` and all terms ≥ 0; this is exactly the per-row inequality `u̇_i ≥ Σ_m (y_{im}/y_i) c_p e^{z_p}`, valid since the fractions are ≤ 1)
`≥ c₋ exp(Σ_p y_p z_p)` (Jensen over the pairs, weights `y_p`, `Σ y_p = 1`; exp convex; **no per-row normalisation and no equality of offsets is needed**)
`= c₋ exp(−(Σ y_p e_p) ln n + w·u)`.
Before onset `u_j < ln ε₀ < 0` and u_j nondecreasing, so `u_j ≥ ln a − d_j ln n`. For w_j < 0 the term `w_j u_j ≥ 0`; for w_j > 0 use the lower bound. So `w·u ≥ Σ w_j⁺(ln a − d_j ln n)`, whence `Φ̇ ≥ c₋ a^{Σw⁺} n^{−(Σ y e + Σ d w⁺)} = c′ n^{−σ*}`. Also `Φ(0) ≥ ln a − (Σ y_i d_i) ln n` and `Φ < ln ε₀` before onset (weighted average of u_i < ln ε₀). So onset happens before `[(Σ y_i d_i) ln n + ln(ε₀/a)] n^{σ*}/c′`. ∎

**Upper bound, unit Euler (η = 1).** `x_i(k+1) = x_i(k)(1 + S_i)`, `S_i = Σ_m c_p e^{z_p}` with `z_p` evaluated at `u = ln x(k)`. Then
`Φ_{k+1} − Φ_k = Σ_i y_i ln(1+S_i) = Σ_{i,m} y_{im} ln(1+S_i) ≥ Σ_p y_p f(z_p)`, `f(v) := ln(1 + c₋e^v)` (monotonicity of ln(1+·) and `S_i ≥ c₋ e^{z_p}` for each term of the row) `≥ f(Σ_p y_p z_p)` (f is convex: softplus; Jensen) `≥ ln(1 + c′ n^{−σ*})`
(f increasing, same bound on `w·u` as above because x_j(k) ≤ ε₀ before onset and x(k) is nondecreasing). Before the first step with `max x ≥ ε₀`, `Φ_K < ln ε₀`, so the number of steps is bounded as stated. ∎
Note the convexity needed is of `v ↦ ln(1+c₋e^v)`, not of `ln(1+·)` (which is concave); the proof applies Jensen after the row sum has been split into terms.

**Overshoot (η = 1).** The first Euler step with `max x ≥ ε₀` has `x_i ≤ ε₀ + Σ_m c₊ =: K₀` (each product ≤ 1 before onset). It does not affect either bound (the lower bound is about the last step with all x < ε₀; the upper bound stops at the first crossing). It changes the constants in the exact limit (E1: Euler `T/n^{1/2}` = 1.600, 1.590, 1.575 vs ODE π/2 = 1.5708) and the constant after saturation (E3: Euler `T_2/n³` = 0.81, 0.84, 0.90 for n = 10, 30, 100 vs ODE 1.0). It matters for T_i of later quantities only through the constant `K` in the cap (§4).

**Necessity.** (a) `A ≥ 0`: needed for monotone u and the min-argument. (b) `c_p ≥ c₋` on the dual support: if the only dual-optimal pairs have c = 0, T = ∞ (e.g. N = 1, `ẋ = 0·x² + 0`). (c) `|c_p| ≤ c₊` for all pairs is needed for the lower bound; signs are not (the bootstrap only uses `|c|`), which item 2 will use. (d) The `ln n` is real: P450's `A = [[0,2],[1,1]]`, d = (1, 10) has `T/(n ln n) → 9`; with a sum term, E4 (`A` the P450 loop plus the term `n^{−2}x_1x_3` on row 3) has σ* = 3 and `T/(n³ ln n)` = 2.33, 2.22, 2.17, 2.13 (n = 10²…10⁵), against σ* = 11/3 without that term (`T/n^{11/3} = 3.2102` exactly).

**Remark A.3 (what the next items can use).** Let Q ⊆ P be pairs with `c_p ≥ c₋ > 0` and all other pairs `c_p ≥ 0` (not necessarily bounded below), and let all `|c_p| ≤ c₊`. Then `c n^{σ(∅)} ≤ T` and `T ≤ C n^{σ_Q} ln n` where `σ_Q := min_{y∈Δ(Q)} [y·e + Σ d w⁺] ≥ σ*` (dual restricted to Q; the other terms are dropped, which is sound because they are nonnegative). The lower bound survives signed c with |c| ≤ c₊ (the bootstrap uses magnitudes). Both are the same proofs.

**Monotonicity (intervals).** σ(Z) is nondecreasing in each A_ij, each e_p and each d_j (A ≥ 0, δ ≥ 0, box grows). So if the engine knows only `A ∈ [A_lo, A_hi]`, `e`, `d` in intervals, `σ(Z)(lo) ≤ σ(Z) ≤ σ(Z)(hi)`: a sound exponent interval from two LPs. This is the answer to "when do the data determine only an interval". Coefficients c affect constants only.

## 3. Extensions of Cor 1.2 and Prop 1.3 to sums

**Cor A.1.** Let `α ∈ ℝ^N_{>0}` satisfy `M_p α ≥ 1` for every pair (supersolution; for one monomial per row `α = (A − I)^{−1}1` gives equality). Put `s := min_i d_i/α_i`, `I* := argmin`. Then (i) `σ* ≥ s`; (ii) `σ* = s` iff there is `y ∈ Δ(P)` with `supp y ⊆ {p : e_p = 0, M_pα = 1}` and `w = Σ y_pM_p ≥ 0`, `supp w ⊆ I*`.
*Proof.* (i) `δ = sα ≤ d` gives `e_p + M_p δ ≥ s`. (ii) For any y ∈ Δ: `y·e + Σ d_jw_j⁺ ≥ y·e + sΣα_jw_j⁺ ≥ y·e + s α·w = y·e + s Σ_p y_p M_pα ≥ y·e + s ≥ s`. Equality in all four steps iff `e_p = 0` and `M_pα = 1` on supp y, `w ≥ 0` (α > 0), `d_j = sα_j` where `w_j > 0`. If σ* = s a dual optimum exists with value s, so equality holds; conversely such a y has value s, so σ* ≤ s. ∎
Numerics (`cor12_check.py`): 212 random N ∈ {2,3} sum systems with random supersolutions α: σ* ≥ s in 212/212, criterion agrees with σ* = s in 212/212 (17 equalities).
*Failure of the α-rule with offsets:* E1 `ẋ = x² + n^{−1}`: the forcing pair has `M α = −α < 1`, no supersolution exists, and σ* = 1/2 < min d/α = 3 (for α = 1).

**Prop A.2 (no log factor, sums).** Assume `A_ij ∈ {0} ∪ [1,∞)` (for convenience: local Lipschitz). Suppose `α > 0` with `M_pα ≥ 1` for all pairs, and a set `P' ⊆ P` of pairs with `e_p = 0`, `M_pα = 1`, such that the system `ż_i = c₋ Σ_{p∈P', row i} Π z^A` has every row i with at least one pair in P' and the activation closure of I* (add j when `A^{(m)}_{jj} = 0` for the retained pairs and all other inputs are in the set) is [N]. Then `T = Θ(n^{s})` and `σ* = s` (ODE and Euler).
*Proof.* Lower bound: Thm A with Cor A.1(i): `T ≥ c n^{σ*} ≥ c n^s`. Upper: `τ = n^s`, `y(u) := τ^α x(τu)`. Because `(A^{(m)}α)_i = α_i + 1` on P', each retained term scales as `τ^{α_i+1−(A^{(m)}α)_i} = 1`, so y satisfies `ẏ ≥ F(y)` where `F` is the retained reduced field (dropping the other nonnegative terms, and `c_p ≥ c₋`); `y_i(0) ≥ a` on I* (`d_i = sα_i`). `F` is cooperative and locally Lipschitz ⇒ Kamke–Müller comparison (classical; quoted from memory, unchecked) gives `y ≥ z`, `ż = F(z)`, `z(0) = a1_{I*}`. Closure ⇒ `z_j(u_0) > 0 ∀j` for every `u_0 > 0`. Blow-up: `L := min_j z_j^{1/α_j}`; at a minimiser `z_k ≥ L^{α_k}`, `A ≥ 0` gives `ż_i ≥ c₋L^{(Aα)_i} = c₋L^{α_i+1}`, hence `D⁺L ≥ κL²`, `κ = c₋min_i α_i^{−1}` (lower Dini derivative of a finite min; every row has a retained pair with a positive entry since `(Aα)_i = α_i + 1 > 0`). So z reaches ε₀-scale by `u_0 + 1/(κL(u_0)) + O(1)`: `T ≤ C n^s`. Euler: the map `x ↦ x + F(x)` is monotone, so comparison with the Euler iterate of the retained field is by induction; rescaled, this is Euler with step `h = 1/τ → 0` for `ż = F(z)`, which converges uniformly on compacts (F locally Lipschitz), so the same blow-up time bounds the Euler time by `(U_z + 1)τ` for large n. ∎
Necessity of closure: P450's Ex 1.4(c) (`T ≍ n ln n`). Necessity of the exact pairs: E1 has no retained pair satisfying `Mα = 1` together with a supersolution; there `T/n^{1/2} → π/2` anyway (this particular case is covered directly: `ẋ = x² + ε` is `√ε tan(√ε t)`, `T = ε^{−1/2} arctan(ε₀ε^{−1/2})`), so Prop A.2 is sufficient, not necessary.

## 4. Per-quantity onset exponents: Thm B (capped model)

**Why a cap is needed.** `T_i` for i not first is defined after other quantities have reached ε₀. In the uncapped ODE they keep growing (blow up), which changes the problem (E3 uncapped: `ẋ_1 = x_1²` blows up and drives x_2 to ε₀ at `T_2 ≈ T_1`). The engine's rule "a quantity at its steady order is a constant" is the model:

**(S) Saturation.** x_i nondecreasing; the equation holds for `t < T_i`; for `t ≥ T_i`, `ε₀ ≤ x_i(t) ≤ K` (K ≥ ε₀ fixed, independent of n; in Euler K covers the overshoot `K₀`). Nothing else about the evolution after T_i is used.

**Theorem B (PROVED, ODE and Euler, (S), H1–H3 with all `c_p ∈ [c₋,c₊]`).** For every i,
`L_i := max_{Z ⊆ [N]∖{i}} σ(Z)`, `T_i ≥ c n^{L_i}` (n ≥ n₀), and `lim_{n→∞} ln T_i / ln n = L_i`.
Consequences: first onset `min_i L_i = σ*` (consistent with Thm A, which does not need (S)); all quantities at steady: exponent `max_i L_i = max_{Z≠[N]} σ(Z)`.

*Lower bound.* Fix Z ∌ i and (δ, σ) feasible for σ(Z). Run the bootstrap of Thm A with `B_j = K` for j ∈ Z (these are bounded by (S) at all times, whatever their onset) and `B_j` as before for j ∉ Z; only the rows j ∉ Z need the pair constraints (rows in Z are bounded by the cap, not by dynamics). Then `x_i < ε₀` for `t < c n^σ`. Maximise over Z. (The cap enters only here.) ∎

*Upper bound (exponent).* Let `ρ_i(β) := min_{m∈M_i}(e_{im} + (A^{(m)}β)_i)` and `G_τ(β)_i := max{0, min{d_i, ρ_i(β) − τ}}` on [0,d]; G_τ is monotone and continuous. **Picard step.** If `x_j(s) ≥ c n^{−β_j}` for all j, then for `t ≥ 2s`: `x_i(t) ≥ (t/2) c₋ c^{|A|} n^{−ρ_i(β)}` (x nondecreasing, terms ≥ 0, max term of the row) and `x_i(t) ≥ a n^{−d_i}`; if β_j = 0 because x_j reached ε₀ use (S). Iterate k times at times `2^l t_0`, all of exponent τ: `x_i(n^τ) ≥ c_k n^{−β^{(k)}_i}`, `β^{(0)} = d`, `β^{(l+1)} = G_τ(β^{(l)})`, with `c_k > 0` independent of n. By Kleene, `β^{(k)} ↓ g(τ)`, the greatest fixed point of G_τ (all pre-fixed points `δ ≤ G_τ(δ)` stay below the iterates; the limit is a fixed point by continuity).
Now let `τ_i := inf{τ : g_i(τ) = 0}` (g is nonincreasing in τ). For `τ' ∈ (τ_i, τ)` and `ε < min(τ − τ', d_i)` pick k with `β^{(k+1)}_i(τ') ≤ ε`; this forces `ρ_i(β^{(k)}) ≤ τ' + ε`, and one more Picard step gives `x_i(n^τ) ≥ c n^{τ−τ'−ε} ≥ ε₀`. So `T_i ≤ n^τ` for large n: `limsup ln T_i/ln n ≤ τ_i`.
*Identification.* `g_i(τ) > 0` iff some pre-fixed δ has δ_i > 0 iff (Z := zero set of δ, i ∉ Z) δ is feasible for σ(Z) at level τ [for j ∉ Z: δ_j > 0 and δ_j ≤ min(d_j, ρ_j(δ) − τ) is `e_p + M_pδ ≥ τ ∀ pairs of row j`]. Hence `g_i(τ) > 0 ⇒ τ ≤ L_i`, so `τ_i ≤ L_i`; with the lower bound `L_i ≤ liminf`, all agree. ∎

**The system after partial onset.** Once Z has saturated, rows i ∉ Z read x_j (j ∈ Z) only through factors in `[ε₀^{A}, K^{A}]`: the residual system is of the same class on [N]∖Z with the columns Z absorbed into the coefficients (still in a compact subset of (0,∞)), offsets e unchanged, A restricted to columns ∉ Z. It is NOT started from `n^{−d}`: its initial values are the grown ones `n^{−g_j(τ)}`. Thm B accounts for this implicitly (g is the grown-deficit profile). Restarting the clock at `T_Z` and applying Thm A with the *initial* d gives only the sound but not sharp bound `min_{i∉Z} T_i ≤ T_Z + C n^{σ(Z)} ln n`.

**Example E3 (slowest quantity not described by the LP value).** `ẋ_1 = x_1²`, `ẋ_2 = n^{−3}x_1`, `d = (1,2)`. `σ* = 1` (δ = (1,0), y = (1,0): primal value 1 = dual value d_1w_1⁺ = 1). `σ({x_1}) = 3` (rows ∉ Z = row 2, δ_1 = 0, δ_2 = 0: `e = 3`; certificate y = (0,1), w = (1,−1), `d_1·0 + 3`). `L = (1, 3)`; `σ({x_2}) = 1`. Exact numbers (`examples.py`): capped ODE `T_1/n` = 0.980, 0.998, 0.9998, 1.0 and `T_2/n³` = 0.9999, 1.0, 1.0, 1.0 (n = 10²…10⁵); capped Euler `T_1/n` = 1.00, 1.03, 1.02 and `T_2/n³` = 0.81, 0.84, 0.90 (n = 10, 30, 100). gfp bisection returns τ = (1.0, 3.0).

**Randomised check of Thm B** (`random_check.py`, 250 draws, N = 3, 206 kept with `max L ≤ 7`; random A ∈ {0,0,1,2,3}, e ∈ {0,0,1,2}, d ∈ {1,…,4}, 1–2 terms/row, c ∈ {0.5,1,2}). Capped-ODE slopes of `ln T_i` between n = 10⁶ and 10¹² against `L_i = max_Z σ(Z)` (float LPs): 618 quantities, `max |slope − L_i| = 0.127`, mean 0.012, 0 outliers above 0.2. First onset (uncapped): max |slope − σ*| = 0.067. In 109 of 206 systems `max L_i > min L_i + 0.1`, i.e. the slowest quantity differs from the LP value. Deviations are the expected `ln n` factors (`k ln 2/ln 10⁶ ≈ 0.05 k`).

**Open: polylog window for T_i, i not first.** Thm B gives `n^{L_i} ≲ T_i ≤ n^{L_i + o(1)}`. The Picard iteration at τ = L_i exactly needs unboundedly many steps in general, so the loss is not bounded by a power of ln n; the staged Jensen restart has the sound-but-loose initial d. A sharp `Θ(n^{L_i} (ln n)^{k})` needs Jensen from the grown profile g (not done). Observed in E3: `T_2 = n^3` exactly (forcing-dominated last stage).

**Algorithm for the engine.** `L_i = max_{Z∌i}σ(Z)`: 2^{N−1} exact LPs per i (or 2^N total, `σ(Z)` does not depend on i); cross-check by Kleene on `G_τ` (`tau_from_gfp`). Exact certificate for each σ(Z) via §6.

## 5. Item 5, rays: Thm C

Ray: `d = D r`, `e_p = E_p r` (E_p a row of E), r in the cone `𝒦 := {r : Dr ≥ 0}` (the model needs `Dr > 0`, `Er ≥ 0`; the LP is defined on all 𝒦).

**Theorem C (PROVED).** (a) `σ(Z)(r)` is concave, piecewise linear, positively homogeneous of degree 1 on 𝒦; in particular `σ*(r)`. (b) Let `V` be the (finite) set of vertices (y, μ) of `P := {y ∈ Δ(P), μ ≥ 0, μ ≥ Σ_p y_pM_p}` (with `μ_j := 0` for j ∈ Z in σ(Z)). Then `σ(r) = min_{v∈V} ⟨a_v, r⟩`, `a_v := Eᵀy_v + Dᵀμ_v` (here the dual objective `y·e + Σ d_jμ_j` is linear in r *for fixed (y, μ)*), and for each v the dual feasibility is r-independent. (c) The linear regions are the polyhedral cones `C_v = {r ∈ 𝒦 : a_v·r ≤ a_u·r ∀u}`. (d) `L_i(r)` and the exponent `max_i L_i(r)` are PL and homogeneous but in general **not concave**.
*Proof.* (a) The set `{(r,δ,σ) : Dr ≥ 0, 0 ≤ δ ≤ Dr, δ_Z = 0, E_pr + M_pδ ≥ σ}` is a convex cone; if (δ¹,σ¹), (δ²,σ²) are feasible at r¹, r², the convex combination is feasible at the combination of the r's, giving concavity; scaling (r,δ,σ) ↦ (λr,λδ,λσ) gives homogeneity. (b) On 𝒦, `μ·Dr ≥ 0`, so a linear functional on the pointed polyhedron P (bounded below on it) attains its minimum at a vertex; the minimax identity of §1 gives `σ(r) = min_P ⟨a(y,μ), r⟩`. A min of finitely many linear forms is concave, PL and homogeneous. (c) is the definition. (d) is R4: `ẋ_1 = x_1²`, `ẋ_2 = n^{−r_2}x_1`, `d = (r_1, r_1 + r_2)`: `L_2(r) = max(σ*(r), r_2) = max(r_1, r_2)` (σ*(r) = r_1; Z = {x_1}: row 2 only, δ_2 = 0). Exact (`rays.py`): r = (1, 1/10): L_2 = 1; r = (1/10, 1): L_2 = 1; midpoint (11/20, 11/20): L_2 = 0.55 < 1. ∎
*Why the failure.* `L_i = max_Z σ(Z)` is a max of concave functions.

**Exact certificates along rays (what a checker verifies).** For a rational r: primal δ ∈ ℚ^N, dual y ∈ ℚ^P with `0 ≤ δ ≤ d`, `y ≥ 0`, `Σy = 1`; compute `σ_pr := min_p (e_p + M_pδ)` and `σ_du := y·e + Σ d_jw_j⁺`; accept iff `σ_pr = σ_du` (then both are optimal, by weak duality). `exact_certificate` produces these by rationalising the float optimum with growing denominators and checking in `Fraction` (never failed in the tests: R1–R3 each 40/40 rays).
For the whole function: a family {k}: dual `y_k ∈ Δ` (global upper bound: `σ(r) ≤ a_k·r` on 𝒦, by weak duality alone), and a linear map `δ_k(r) = Δ_k r` (primal); the checker verifies (1) `y_k ∈ Δ`; (2) every inequality `ℓ(r) ≥ 0` of the primal feasibility of `δ_k(r)` at value `a_k·r` is a nonnegative rational combination of `{(a_u − a_k)·r ≥ 0}_u ∪ {(Dr)_j ≥ 0}`, i.e. holds on the chamber `C_k`: Farkas multipliers λ ≥ 0 are the certificate, checking them is exact linear algebra. Since `∪ C_k = 𝒦` (a min is always attained), `σ(r) = min_k a_k·r` on all of 𝒦.
**R1** (`ẋ = x² + n^{−r_2}`, `d = 3r_1`): `σ*(r) = min(r_2/2, 3r_1)`. Chamber `r_2 ≤ 6r_1`: δ = r_2/2, y = (1/2,1/2), w = 0, `a = (0, 1/2)`. Chamber `r_2 ≥ 6r_1`: δ = 3r_1, y = (1,0), w = 1, `a = (3, 0)`. The pair constraint `r_2 − 3r_1 ≥ 3r_1` is 2 times the chamber inequality `r_2 − 6r_1 ≥ 0` (the Farkas multiplier). ODE (`rays.py`): r = (1,1): σ* = 1/2, slopes 0.5002, 0.5000, `T/n^{1/2} = 1.5708`; r = (1/10, 4): σ* = 3/10, slopes 0.3041, 0.3005; r = (1,8): σ* = 3, slopes 3.0.
**R2** (`ẋ_1 = x_2²`, `ẋ_2 = x_1 + n^{−r_3}`, `d = (r_1, r_2)`): forms `a ∈ {(1/3,0,0), (0,1/2,0), (0,0,1/3)}`: `σ*(r) = min(r_1/3, r_2/2, r_3/3)`. **R3** (P450 loop + sum term `n^{−(r_1+r_3)}x_1x_3`, `d = (r_1,r_2,r_2)`): forms `(0,1/2,0), (1/3,1/3,0), (2,0,1)`. For all three: exact homogeneity 40/40, midpoint concavity 40/40, `σ* = min_k a_k·r` 40/40 on random rational rays.

## 6. Lean-ready lemma list (statements are finite and over ℚ or ℝ)

Data: finite types `Idx` (quantities), `Pair`, `row : Pair → Idx`, `A : Pair → Idx → ℚ≥0`, `e : Pair → ℚ≥0`, `d : Idx → ℚ>0`, `M p j := A p j − [j = row p]`.
1. **weak_duality.** `δ ∈ [0,d]`, `y ∈ Δ(Pair)`: `min_p (e_p + M_p·δ) ≤ y·e + Σ_j d_j (Σ_p y_p M_pj)⁺`. (`Finset.inf'_le`, weighted average.)
2. **cert_sound.** The decidable `Cert(Z, δ, y, σ)`: `δ ∈ [0,d]`, `δ_Z = 0`, `∀p∉Z: σ ≤ e_p + M_pδ`, `y ∈ Δ(P_Z)`, `σ = y·e + Σ d w⁺` ⇒ `σ = σ(Z)` where `σ(Z)` is defined as `sSup` of feasible σ. (From 1; first target.)
3. **bootstrap_ode / bootstrap_euler.** For `B ∈ ℝ^N_{>0}` and bounds `C₁ n^{−δ_i−σ}` on the rate: `x_j(0) ≤ B_j/2` and `t < c n^σ` ⇒ `x_j(t) < B_j` (first exit time; Euler: induction on k). (Product estimate `Π B^A ≤ B_max^{ΣA} n^{−Aδ}`.)
4. **jensen_pairs.** `Σ_p y_p e^{z_p} ≥ e^{Σ y_p z_p}`: `convexOn_exp.map_sum_le`. **softplus_convex.** `v ↦ log(1 + c e^v)` convex (c > 0): not in Mathlib in this form (second derivative or log-sum-exp); small lemma.
5. **phi_ode / phi_euler.** The inequalities `Φ̇ ≥ c₋e^{w·u − (Σye) ln n}` and `Φ_{k+1} − Φ_k ≥ Σ y_p f(z_p)`, then the arithmetic yielding `T ≤ …`.
6. **kleene_gfp.** `G_τ : [0,d] → [0,d]` monotone continuous; iterates from d decrease to the greatest fixed point `= sSup {pre-fixed}` (`OrderHom.gfp` for the lattice side; monotone convergence plus continuity for the limit).
7. **prefixed_iff_feasible.** `g_i(τ) > 0 ⇔ ∃Z ∌ i, δ feasible for σ(Z) at τ` (finite case analysis).
8. **picard_step.** The lower bound `x_i(t) ≥ (t/2)c₋c^{|A|}n^{−ρ_i(β)}` from monotonicity and nonnegative terms.
9. **ray_min.** For finitely many `a_k`: `σ(r) = min_k a_k·r` is concave and homogeneous (trivial); **farkas_check:** a list of rational multipliers certifies `ℓ ≥ 0` on a cone (exact linear algebra; Farkas' lemma itself is not needed for soundness).
10. **blowup_lemma** (Prop A.2): lower Dini derivative of a finite min; needs `D⁺` of a min of C¹ functions (Mathlib has no ready Danskin; alternative: prove `L(u) ≥ 1/(1/L_0 − κu)` by contradiction at the first meeting time with the barrier).
Not needed in Lean: strong duality / rationality of optima (existence of a certificate), only that a given certificate is sound (lemma 2).

## 7. Decisions for the engine

**Computes from (graph, rules, deficits):** the pairs (i, m) with `A^{(m)}`, e_{im}, d_i, hence `σ(Z)` for all Z, `L_i`, `σ* = min L_i` (first onset), `max_i L_i` (all steady), each with an exact certificate, for every ray; and the monotone interval from intervals of (A, d, e).
**Must state as assumptions:** (i) coefficients `c_p ∈ [c₋, c₊]` on the dual support (alignment / `K_S` membership for the sums the terms read, item 3's domain); (ii) saturation (S) with an n-independent cap K; (iii) the ODE/Euler model of the increments, i.e. the link to the network (§5 of the problem).
**Stays undetermined:** constants (`n^{L_i}` is Θ only up to constants; first onset also up to `ln n`, Prop A.2 removes it under a sufficient condition); the polylog window of later T_i (OPEN); for rays, `T` at breakpoints where two chambers meet (both exponents equal; ln factors can differ).
**Practical rule:** report onset exponents `L_i`, and in the first onset a window `n^{σ*} … n^{σ*} ln n` unless Prop A.2's check passes; flag any pair with `e_p > 0` in a dual optimum (forcing term sets the onset, E1/E2/E4); never use `min d/α` or the Perron rule (Cor A.1 gives the exact condition for when they are right).

## 8. Summary

1. Thm A PROVED: σ* (pair LP) is the first-onset exponent, window `n^{σ*} … n^{σ*} ln n`, ODE and unit Euler; per-row Jensen and Jensen over pairs are both valid; softplus convexity gives Euler; overshoot affects constants only.
2. Cor A.1 PROVED (α supersolution; criterion for σ* = min d/α); numerics 212/212.
3. Prop A.2 PROVED (no log under an exact-pair closure sub-system; Euler by monotone comparison and scaling); sufficient, not necessary.
4. Thm B PROVED at exponent level in the capped model: `lim ln T_i/ln n = L_i = max_{Z∌i} σ(Z)`; lower bound `T_i ≥ c n^{L_i}` clean; polylog window of later T_i OPEN.
5. E3: the slowest quantity (`L_2 = 3`) is not described by `σ* = 1`; 109/206 random systems have this gap; slopes match `L_i` (max deviation 0.127, mean 0.012).
6. Thm C PROVED: σ*(r) = min of finitely many rational linear forms (dual vertices): concave, PL, homogeneous; chambers `C_v`.
7. `L_i(r)` and `max_i L_i(r)` are PL, homogeneous, NOT concave (R4 exact numbers).
8. Exact certificates: pointwise (δ, y) with equality of values; function-wide family with Farkas multipliers; R1–R3 worked, exact checks 40/40.
9. Lean-ready: weak duality + decidable certificate first (lemma 2); bootstrap, Jensen, softplus convexity, Kleene gfp, ray min.
10. Next: sharp polylog window of T_i from the grown profile g; positive-coefficient theorem for items 2–4 is Remark A.3 (lower bound with |c| ≤ c₊, upper bound with dual supported on pairs with c ≥ c₋).
