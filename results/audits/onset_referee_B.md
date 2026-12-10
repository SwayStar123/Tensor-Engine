# Onset referee B: O10, O11, O12, O9 (RESULT.md of `results/research/onset_open_problems/`)

Read-only, nothing run, every check by hand. Code: `origin/cl-p448-interval-upper` @ ae61eb248a (PR #670). Givens: spec v2,
P452 T4b/T5 and `results/audits/P452_referee_T4.md` (wins over P452). Line numbers are on that branch.

## Verdicts

| Item | Verdict |
|---|---|
| O10 Thm O10.1 (i), (ii), sharp constant C_m·K(d,p), Kronecker op-norm form | **CONFIRMED** (re-derived below) |
| O10 numbers C_∞ = 1.165 (0.9, 0.95), 4.47 (0, 0.95) | **CONFIRMED** (k → ∞, bias-corrected filters) |
| #670 (a) matched memory never tested | **CONFIRMED**, UNSOUND (also β₂ = 0 < β₁, not only `every`) |
| #670 (b) `every = 10` breaks the cap | **CONFIRMED**, UNSOUND: under-reads an order, can hide an Overstep |
| #670 (c) cap constant is C_m = 1 | **CONFIRMED**; loose at fixed onset step; **GAP** in FALLING_STEP's run-long claim (hybrid memory: √H) |
| #670 (d) cap-produced gradients are upper readings | **CONFIRMED**; sound for Overstep, UNSOUND for ε sizing and attainment |
| "CE1's rate is n^{-½} log n, not n^{-¼}; spec misattributes" | **WRONG**: the spec is right for matrix–vector sums |
| O12.1 lower bound from (U) only | **CONFIRMED**; GAP (scope of "(U) necessary") |
| O12.2 one-ln-n window | **CONFIRMED** |
| O12.4 k̄ = 1 + max K full steps, deciding example ½ | **CONFIRMED**; nit on notation and "matters" |
| O12.3 box certificates (D^Z) | **CONFIRMED** |
| O12.6 refutation of T_i ≍ T_F by F = min(ls, 1.5ε₀) | **CONFIRMED** |
| O11 Model F: no atom for sign / Adam at k = 2, 3 except β₁ = 0, ĝ₂ = −ĝ₁; Lion atoms | **CONFIRMED** |
| O9 MM claims, t² log(1/t) terms | **CONFIRMED** |
| O9 Z_A null hypersurface | **GAP** (atomic label ratio at μ₀ = β₂/β₁) |

## O10 by hand

Q = N(W+ε)^{-q}, N = Σa_l h_l, W = Σb_l|h_l|^p, q = (1−d)/p, d ≤ 0, ε constant (`damped.consumed` returns ε unchanged outside a
recording, so ε is a constant of the executed transform). (i) |N| ≤ max|h|, W+ε ≥ ε. (ii) Hölder: |N| ≤ C W^{1/p},
C = (Σ a^{p'} b^{-p'/p})^{1/p'} (p = 1: max a/b). (W+ε)^q = (W+ε)^{1/p}(W+ε)^{-d/p} ≥ W^{1/p}ε^{-d/p}, so |Q| ≤ Cε^{d/p}.
Sharp: f(s) = s(s^p+ε)^{-q} peaks at s^p = ε/(−d) with value ε^{d/p}(−d)^{-d/p}(1−d)^{-(1−d)/p} = Kε^{d/p} (K(−1,2) = ½); Hölder
equality at h_l ∝ (a_l/b_l)^{1/(p−1)} gives N = C W^{1/p}, so sup_h |Q| = C·K·ε^{d/p}. C ≥ 1 by Hölder with Σa = Σb = 1, = 1 iff a = b.
Numbers (p = 2, C² = Σa²/b, m → ∞): (1−β₁)²/((1−β₂)(1−β₁²/β₂)) = 0.2/0.14737 = 1.3571 → C = 1.1650; β₁ = 0: C² = 1/(1−β₂) = 20 → 4.472.
Finite m (bias-corrected): b_l ≥ β₂^{m−1}/m, so C_m² ≤ m·β₂^{1−m}: O(1) at a fixed step whenever β₂ is bounded away from 0.

**(a) Matched memory is never tested.** `onset.py:911-912` returns `mu + (eps_at - sized_by) * degree` for every degree < 0
step; `calculus.py:258-264` (`assumptions_for`) only appends `FALLING_STEP`. The executed Kronecker (`calculus.py:2710-2732`)
satisfies (W) at step t iff the root is refreshed at t and (β₁ = 0 or β₂ > 0): `every` (`calculus.py:2575`, default 10) and
β₂ = 0 < β₁ (L = G_tG_tᵀ, momentum carries G_{<t}) both break it. UNSOUND (see (b) for the size of the miss).

**(b) `every = 10`.** Refresh only when `(t - 1) % self.every == 0` (`calculus.py:2724`), else `reused` (2730-2731): steps 2..10
use PL, PR from step 1 while `state["m"]` (2719) carries G_2..G_t. Then only (i) holds: in orders the step is
lr + G_max + (d−1)·g_ε = cap + (G_max − eps_at), G_max the window max. The engine reads the cap, so it under-reads by
ord G_max − ord max(eps_at, refresh-step gradient) whenever a gradient inside a refresh window exceeds both. UNSOUND.
Concrete config (by reading; confirm with a plant run): `SHAMPOO2` (`calculus.py:3512`, Kronecker(½,½), d = −1, every = 10) on
`attention_graph(scale_heads=False)`, parameter W_q, whose init gradient n^{-3/2} is below its training gradient n^{-1}
(`tests/test_damping.py:287-302`), derived at `gradient_scale=GradientScale.INIT`. `solve.eps_readings` (`solve.py:3796-3800`)
sizes a falling step's ε at `r.eps_gradient or r.grad` = n^{-3/2} (every reading ≥ it). Steps 2..10: L_1 ≈ ε, so
Q ≈ ε^{-1}·g_train = n^{3}·n^{-1} = n² per unit lr; the engine reads ε^{-½} = n^{3/2}: under-read n^{½}, enough to hide an
Overstep. With every = 1 the same run is ≤ n^{3/2} (Thm O10.1(ii)). At the default TRAINING scale this W_q only attains the
cap (ε at n^{-1}, no reading above it); the miss there needs a transient reading above eps_at inside a refresh window.

**(c) C_m = 1.** `falling_step_cap` (`calculus.py:1043-1051`) is the m = 1 peak ratio; nothing in the engine calls it (only the
plant `tests/plants/refusals_4.py:221`); `FALLING_STEP` (`calculus.py:1054-1061`) asserts it is "the largest step over the
training-scale one". With history the supremum is C_m times it (and >1 even where `falling_step_cap` returns 1: β₁ = 0, quiet
past, gives ((1+k)/(b_m+k))^q). For #670's onset recurrence (fixed step indices, β₂ bounded below) this is a constant only:
LOOSE, not unsound. New GAP (not in RESULT): along the horizon H the constant is not O(1) for **hybrid** memory
(`MemoryClocks.default(HYBRID)` = (ONE, H), allowed for Kronecker): β₁ fixed, 1−β₂ = c/H gives
C_∞² = (1−β₁)/((1+β₁)(1−β₂)) ∝ H, so the run-long "exponents hold" claim misses H^{½} (attained by a spike after a quiet
stretch, h_l ∝ a_l/b_l). Slow memory (both clocks on H) keeps C = O(1) (c₁²/(c₂(2c₁−c₂)), or bounded by e^{c₂−2c₁} for m ≤ H).

**(d) Upper readings.** The cap is attained only if a window gradient sits within constants of g_ε; otherwise it over-reads the
update (e.g. a step-1 gradient above eps_at). `_eps_at` (`onset.py:922-930`) feeds the cap to both brackets, and
`labelled_eps_readings` (`solve.py:3764-3769`) takes every step's gradient of both brackets of `orders(d, optimizer,
damping=False)` as a sizing reading; `eps_readings` sizes a non-falling step's ε at their minimum (`solve.py:3801-3802`).
A downstream gradient driven by an over-read capped update is an upper reading; if it is a parameter's smallest reading its ε
is sized too high and damps that step with no `EPS_DAMPED_ONSET` stated. Every map downstream is nondecreasing in its gradient
(all `below_damping_degree` are 1 or None), so upper readings keep upper bounds: **no Overstep is hidden**, but the derived ε
exponent and any attainment claim (`Orders.first`, `fixed_point`) resting on those readings are unsound. Config: any
Shampoo2 parameter whose step-1 gradient exceeds its eps_at, upstream of an Adam vector whose minimum reading is at step 2.

**Required #670 fix.**
1. A transform-level predicate "matched memory at step t" (every momentum entry in the damped statistic, statistic refreshed
   every step): Kronecker true iff `every == 1` and (β₁ = 0 or β₂ > 0); one rule on the transform, no optimizer special case.
2. In `_step_order`, when it fails, read Thm O10.1(i): `mu + (eps_at - sized_by) * degree + (G - eps_at)` with
   G = `g.max(history)` (the max over all earlier steps: momentum is unbounded memory); or refuse. Say so in `FALLING_STEP`.
3. Mark a cap read as upper-only unless the current reading is attained and equals eps_at in order; propagate the flag so its
   downstream gradients join the unattained set: `eps_readings` must not size ε at them (state `EPS_DAMPED_ONSET`), and
   attainment claims must not rest on them.
4. `FALLING_STEP` text: "≤ C_m·falling_step_cap, C_m² = Σ a_l²/b_l over the bias-corrected filters (1 iff a = b)"; under hybrid
   memory refuse or state the H^{½} factor.
5. Plants and a conformance test: Kronecker(½,½, every = 10) with a gradient growing inside the refresh window exceeds the cap
   (fault), every = 1 stays under C_m·K·ε^{d/p} (clean); β = (0.9, 0) every = 1 with a falling gradient (fault).

**CE1 rate: n^{-½} log n vs n^{-¼}.** Both are right, for different objects, so RESULT §7 (Thm O10.2, last sentence) and §9 item 8
are WRONG. T4b CE1 proves rate √n/log n for the **scalar** f₂ (T4b table row 3). The T4 referee (winning) derives from T4b step 6,
for the **vector** y = ΔW₁s₂ (a matrix–vector sum): P_n[y²] = (2η²/π)P_n[B²/(A²+B²)], A ∝ ψ′(h₁) with density p₀ > 0 at 0 (simple
zeros), B = O(n^{-½}); ∫B²/(a²+B²)da = π|B| gives P_n[y²] ≍ n^{-½}, rms ≍ n^{-¼} (rows with |ψ′| ≲ n^{-½}, a fraction n^{-½},
move O(1)). I re-derived this. The spec's sentence is literally "matrix–vector sums can be n^{-¼} (P452 T4b CE1)": correct.
CE1-power's n^{-¼} is the scalar at double zeros (m = 2), a third object. W10 Prop M2's E[min(1, τ²/ψ′²)] ≍ τ^{1/m} is a mean
square (the vector's), not the scalar's size. Replacing n^{-¼} by n^{-½}log n for vector sums would under-read them.
Fix: keep the spec sentence; add "scalar sums: n^{-½}log n (CE1, simple zeros); vector rms after one discontinuous level:
n^{-¼} at simple zeros (T4 referee), n^{-1/(4m)} heuristic at order m (not derived)".

## O12

- **O12.1.** Bootstrap re-derived: boxes 2bn^{-δ_j} (j ∉ Z), ε₀/2 (δ_j = 0), K₀ (j ∈ Z, from (U) after T_j, < ε₀ before);
  e_p + (Aδ)_j ≥ σ + δ_j gives |RHS_j| ≤ Cn^{-δ_j-σ}; |c| ≤ c₊ and A ≥ 0 only, signs and gates never used. CONFIRMED.
  GAP: (U) is necessary only for Z ≠ ∅; Z = ∅ needs no cap, so T_i ≥ cn^{σ(∅;d)} holds unconditionally. CX1 re-checked
  (x₂ = n^{-2} + n^{-3}ln(n/(n−t)) crosses ε₀ before t = n, not at n³). Report [n^{σ(∅)}, ∞) without (U), [n^{L^all}, ∞) with it.
- **O12.2.** Stage potential Φ = Σy_r ln x_r, Jensen, Φ(start) ≥ initial profile by monotonicity, ≤ N stages each
  ≤ Cn^{σ(Z_s)}ln n with σ(Z_s) ≤ L_i; bounds add, no compounding. CX3 attains the log (x₂ = n^{-1}e^{n^{-3}κ(t−T₁)}). CONFIRMED.
- **O12.4.** Deciding example by hand: x₁ ≈ c₁/n, x₅ ≈ c₁/n, x₆ ≈ c₂n^{-½}, then x + x² reaches O(1) after ≈ n^{½}/c₂ steps:
  exponent ½ = σ(sq; d′ = ½). Two steps give d′ = 1 (exponent 1); no steps give 3. CONFIRMED. Nits: write e_p + A^{(p)}·d′(k)
  (not "(A^{(p)}d′(k))_i"); "pair p matters" should compare σ̄, not the trace (d′ can move on a coordinate σ does not read).
- **O12.3.** Ratio τ′/Πτ_m^{λ_m} = n^{-(e′−ē)}Πx_j^{(A′−Ā)_j}: negative powers by x_j ≥ x_j(0) (forward-invariant by the
  certificate itself, first-violation argument), positive powers by K₀, Z rows by [κ₀, K₀]; γ_Z > 0 gives the c₋/2 margin.
  CONFIRMED with R3/R7's folded hypotheses (P_k ≠ ∅ for every row with a U-pair is needed for Δ(P_k)).
- **O12.6.** x_{k+1} = −x_k + F_k, F = min(ls, 1.5ε₀), x₀ = 0: x_{2m} = x_{2m+1} = ms; on the plateau a 2-cycle {u, 1.5ε₀−u}
  with |u − 0.75ε₀| ≤ s, so |x| < ε₀ for s < ε₀/4: T_i = ∞ while F crosses ε₀ at ε₀/s. CONFIRMED; bracket upper end ∞ correct.

## O11 (Model F)

Sign k = 3: h(x) = x/(|x|+ε̃) odd, strictly increasing, so Φ = 0 iff ĝ₁+ĝ₂ = 0, variance (a−b)² + 2ab(1+r̂) > 0 unless r̂ = −1,
a = b. Adam k = 3, fibre in y = ĝ₂: (a₁ĝ₁ + a₂y)/(√(b₁ĝ₁²+b₂y²)+ε̃) analytic for β₂ > 0, limits ±a₂/√b₂ = ±√(1+β₂)/(1+β₁):
countable zeros, null under (INN). Rank-one ĝ₂ = λĝ₁: a positive-mass zero needs N₂ = −1 and R₂ = 1, so λ² = 1, λ = −1,
a₁ = a₂ − 1, i.e. β₁ = 0 (then Q₂ = −Q₁, mass 1). Lion: u₂ = sign(β₁(1−β₂)ĝ₁ + (1−β₁)ĝ₂), atom arccos(ρ_L)/π > 0 for |r̂| < 1
(0.4714 at (0.9, 0.99), r̂ = 0, re-computed). **CONFIRMED** as scoped (Model F, (INN) a Stated premise, not derived).

## O9 (MM model)

Re-derived: q′(ρ) = (β₂ − β₁ρ)√(1+β₂)/((1+β₁)(β₂+ρ²)^{3/2}), D = ρq′ (zero at ρ = β₂/β₁, < 0 for ρ < 0); Θ_A = E[1{X₁X₂>0}X*D(μX₂/X₁)];
Lemma 1 (∫_{2tb}^∞φ(v)2tb/v dv = 2tbφ(0)log(1/t) + O(t)) gives L_A = 2γbφ(0)P₁₂Θ_A, present at a fixed batch (D(1) ∝ β₂ − β₁).
Lion μ < 0: Θ_L = −2|μ|E[X₂X*δ(κX₁ − |μ|X₂)] < 0 (positive density on the ray), L_L = 4γbφ(0)P₁₂|μ|E[·]; at a fixed batch
X₂/X₁ ≡ 1, Ψ is a step, Θ = 0: the log exists only under FB. Sign closed form and Z_A = ∅ at β₁ = 0 (D > 0 on ρ > 0) re-checked.
**GAP (Z_A).** Nullity is proved in the joint (Σ_X, μ) space; the all-ones witness gives D(μ)/√(2π), which vanishes at
μ = β₂/β₁. Token / ±1 labels make μ atomic, so the relevant statement is the slice {μ = μ₀}; at μ₀ = β₂/β₁ (e.g. μ₀ = 1 with
β₁ = β₂) no witness shows Θ_A(·, μ₀) ≢ 0. Fix: a second witness on that slice, or state `MEAN_K3_DATA` per label-ratio atom.
