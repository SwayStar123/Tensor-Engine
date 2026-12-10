# P452 T2, items 2–4: onset with signed terms, gated terms, unit Euler steps and gain-1 rows

Scripts (every number below; seeds fixed where random): `P452/scripts/t2b/` — `certs.py` (exact rational checks of every
certificate in this file), `cancel_examples.py`, `gain1_superlinear.py`, `slaving.py`, `gating.py`, `sublinear.py`.
Item 1 (positive coefficients) is T2a's; I use its LP and re-prove the one step I extend (Lemma 0.3). Revised after the
referee report (`referee/T2b_referee.md`); the first version is `T2b_v1.md`, the changes are listed at the end.
**T below is the first onset T_first := min_i T_i** (the problem's T is max_i T_i; for positive systems its exponent is
T2a's max_{Z≠[N]} σ(Z)). With signed or gated terms, the per-quantity results here are lower bounds (Lemma 0.1, Thm 2.1,
Thm 4.3), Thm 2.2's statement for the rows of the dual support under the two-sided capped model, and the per-row
statements of Thms 4.4–4.5 given the row's forcing; other per-quantity upper bounds with signed or gated terms are OPEN.

## Verdicts

| Item | Verdict | Statement |
|---|---|---|
| 2(a) dominance | **PROVED** (sufficiency), **PROVED** exact for one-quantity rows (ODE); weakest condition in general **OPEN** | Thm 2.2: if every unsigned term carries a certificate D (dominated on the envelope region by a weighted geometric mean of its row's coherent terms), G1 (relative Gronwall budget → 0) or G0 (absolute budget ≪ seed), then σ* is unchanged and c n^{σ*} ≤ T_first ≤ C n^{σ*} log n, ODE and unit Euler; Cor 2.2a: the coherent system's log / no-log type transfers by two-sided comparison. Prop 2.4: D on the box is, by minimax, exactly "dominated at every point of the box", and for a one-quantity row its strict failure lets an admissible system have T = ∞. In several dimensions no certificate is necessary (CE-B): the exact condition is a viability property of the path |
| 2(b) interval | **PROVED** | σ_lo = σ*(all pairs, \|c\|) always (Thm 2.1), attained within log by the all-coherent selection. σ_hi = σ_lo under Thm 2.2's certificates against P-terms; with F-terms of unknown sign as the dominators only a sketch (Thm 2.6.1, **OPEN**). Otherwise σ_hi = ∞ is admissible (U-only rows; Prop 2.4; CE-A with fixed signs and constant coefficients). With magnitudes only, growth is certified sign-free by a dominant fixed-sign forcing term (Prop 2.5, ODE and Euler) and, in Euler only, by an overshooting gain-1 term \|1 + c\| > 1 (Thm 4.4). Whether these are the only sign-free mechanisms: OPEN |
| 2(c) counterexamples | **PROVED**, exact | CE-A x′ = ζx² + n⁻³, x(0) = n⁻¹: ζ = 1: T = n − (1/ε₀ + 1/3) + O(1/n); ζ = 0: T = (ε₀ − n⁻¹)n³; ζ = −1: T = ∞ (x ↓ n^{−3/2}). Exponents 1, 3, ∞; Euler the same. CE-C (path): a term negligible at init decides Θ(log n) vs ∞ after a partner saturates. CE-D: an unstable gain-1 loop with constant forcing stops forever iff x₀ = −F/(m − 1) exactly (probability 0 under a seed law without atoms) |
| 3 gated coefficients | **PROVED** for: uniform positive density (σ* unchanged, constant ×1/θ); common gating with N_K(t) ≍ t^β (exponent σ*/β, exact time change); finite K (term dropped); iid per-step atoms (unchanged w.p. → 1); static atoms (random exponent, law = regime law); log-monomial cones (region gating). Sign-unknown CLT-size residual off K: PROVED when certified against always-on terms, else **OPEN** | Thm 3.1, Prop 3.2–3.4 |
| 4 discrete / gain-1 | **PROVED** (one constant, κ², numerics only; the elimination corollary is a sketch) | Thm 4.1: scalar gain-1 exact; for the *isolated* row ODE and Euler agree on finite vs infinite onset iff c > 0 or −2 ≤ c ≤ 0 (inside a system |m| = 1 is not covered: Prop 4.6(v)). Thm 4.2: one row a x + b x^p exactly: log present iff e < e₂ + (p−1)d (this one-row model only; in general Thm 4.3 and Prop 1.3 are sufficient conditions with a gap between them), lim T/(n^e ln n) = (d − κ⁺)/c; Euler e > 0: T_E/T_ODE → 1; e = 0: T_E/ln n → d/ln(1+c). Thm 4.3: a rational log certificate (Ex (c) of R2-G: lower bound (9 − o(1)) n ln n, the exact constant). Thm 4.4: a gain-1 row with \|m\| = r > 1 inside a system: T = ln(ε/\|S_∞\|)/ln r + O(1) with an explicit effective seed S_∞; ½ ln n/ln r if the CLT seed dominates the forcing (sufficient, not necessary). Thm 4.5: \|m\| ≤ q < 1 (0 < κ < 2) slaves the row: onset no later than one step after \|F\| ≥ (1+q)ε₀ and not before max\|F\| ≥ (1−q)ε₀ (up to the seed), sign-free in Euler. Prop 4.6: κ* = 2 is undetermined (n^β log n for any β, n^f, or ∞; inside a system with constant m = −1 Euler and ODE exponents differ). Prop 4.7: T_ODE ≤ T_E; Prop 1.3 (no log) holds for unit Euler steps; T can sit strictly inside the window (Euler log log n; and n√(ln n) for ODE and Euler with exponents in {0, 1}) |

## 0. Model, notation and three lemmas used throughout

**Model.** Rows i ≤ N, terms m ∈ M_i, pairs 𝒫 = {(i, m)}. τ_im(x) := n^{−e_im}Π_j|x_j|^{A^{(m)}_ij} (0⁰ := 1),
A^{(m)} ≥ 0, e_im ≥ 0. RHS_i(t, x) := Σ_m c_im(t, x)τ_im(x), c jointly measurable, **|c_im| ≤ c₊ always**.
- ODE: any absolutely continuous x with ẋ = RHS(t, x) a.e. Unit Euler: x_{k+1} = x_k + RHS(k, x_k), time t = k.
- x_i(0) ∈ [a, b]n^{−d_i}, d_i > 0 (positive w.l.o.g.: flip x_i and c_{i·}). ε₀ ∈ (0, 1).
- Onset T_i := inf{t : |x_i(t)| ≥ ε₀}; **T := T_first := min_i T_i** (first onset; the LP value describes it; the
  problem's max_i T_i is not described by it, T2a E3). Per-quantity statements use the **capped model (S)**, as in
  T2a: after T_j row j is not imposed and x_j is any measurable function with
  (upper half) |x_j| ≤ K, and (lower half) |x_j| ≥ κ₀ with the sign it had at T_j, for a fixed κ₀ ∈ (0, ε₀]
  (T2a takes κ₀ = ε₀). **Lower bounds use only the upper half; upper bounds need the lower half, and it is
  necessary** (Thm 2.2, last paragraph; T2a E3). Lower-bound proofs run verbatim in (S) with 1 replaced by
  K₀ := max(1, K) in the a-priori bound of saturated coordinates.
- Term classes of row i. **P (coherent):** sgn(x_i)c_im ≥ c₋ > 0 whenever x_i ≠ 0. **U (unsigned):** only |c_im| ≤ c₊.
  **F (fixed-sign forcing):** A^{(m)}_ii = 0, c_im = s_im·κ_im(t, x) with s_im ∈ {±1} fixed (unknown) and
  κ_im ∈ [c₋, c₊]. Item 1's setting is "all pairs P".
- **LP.** For 𝒮 ⊆ 𝒫: σ*(𝒮) := max{σ : ((A^{(m)} − I)δ)_i + e_im ≥ σ ∀(i, m) ∈ 𝒮, 0 ≤ δ ≤ d}
  = min_{y ∈ Δ(𝒮)} [Σ_j d_j w_j⁺ + Σ y_im e_im], w := Σ_{(i,m)∈𝒮} y_im (A^{(m)} − I)_{i·}ᵀ.
  Weak duality (all I use; strong duality is LP theory): σ = Σyσ ≤ Σ y_im[((A^{(m)}−I)δ)_i + e_im] = wᵀδ + Σye ≤
  Σ_j d_jw_j⁺ + Σye. σ*(𝒮) is nonincreasing in 𝒮. Write σ*_all := σ*(𝒫), σ*_P := σ*(P-pairs).
- **Log coordinates.** v_j := log_n|x_j|. The *region* of a vector w ∈ Π_j[−d_j, 0] is
  Q(w) := {x : (a/2)n^{−d_j} ≤ |x_j| ≤ B_j n^{w_j} ∀j}, B_j := (1+θ)b if w_j < 0, B_j := 1 if w_j = 0 (θ ∈ (0, 1) fixed).

**Definition (envelope).** (s, w), s ≥ 0, w ∈ Π[−d_j, 0], is an *envelope* if for every i with w_i < 0 and every m ∈ M_i:
s + A^{(m)}_i·w − e_im ≤ w_i. Z(s, w) := {i : w_i = 0 and s + A^{(m)}_i·w − e_im > 0 for some m}. (A rational (s, w)
is checked by finitely many rational inequalities.)

**Lemma 0.1 (envelope; ODE and Euler; any signs).** Let (s, w) be an envelope. There are c, n₀ such that for n ≥ n₀,
every solution satisfies, for all t ≤ min(c n^s, T) (in (S): all t ≤ c n^s): |x_i(t)| ≤ (1+θ)b n^{w_i} if w_i < 0, and
|x_i(t)| ≤ ε₀/2 if w_i = 0, i ∉ Z(s, w). In particular **T ≥ c n^s if Z(s, w) = ∅**, and in (S) T_i ≥ c n^s for each
i ∉ Z(s, w).
*Proof.* Put B′_j := (1+θ)b n^{w_j} (w_j < 0), ε₀/2 (w_j = 0, j ∉ Z), 1 (j ∈ Z; |x_j| < ε₀ before T). While
|x_j| ≤ B′_j ∀j: |RHS_i| ≤ Σ_m c₊ n^{−e_im}Π_j B′_j^{A^{(m)}_ij} ≤ C n^{max_m(A^{(m)}_i·w − e_im)} ≤ C n^{w_i − s} for
i ∉ Z (C := c₊|M_i| max(1, 2b)^{max ΣA}). Hence |x_i(t)| ≤ b n^{−d_i} + C t n^{w_i − s} ≤ (b + Cc)n^{w_i}, which is
< (1+θ)b n^{w_i} if c < θb/C; for w_i = 0, ≤ b n^{−d_i} + Cc < ε₀/2 if c < ε₀/(4C) and n ≥ n₀. The bounds are strict,
so by continuity the first exit time cannot precede min(c n^s, T). Euler: the same estimate by induction on k, using
|x_{i,k+1}| ≤ |x_{i,0}| + Σ_{l≤k}|RHS_i(l, x_l)|. ∎

With w = −δ*, s = σ*(𝒮) from a primal optimum this is R2-G's bootstrap (δ*_i = 0 rows are the w_i = 0, i ∉ Z rows).

**Lemma 0.2 (geometric-mean domination).** For λ ∈ Δ(P_i): Π_{m∈P_i}τ_im^{λ_m} ≤ Σ_m λ_mτ_im (weighted AM–GM), and
Π_mτ_im^{λ_m} = n^{−ē}Π_j|x_j|^{Ā_j} with Ā := Σλ_mA^{(m)}_{i·}, ē := Σλ_m e_im.

**Lemma 0.3 (potential bound over pairs; extends item 1's upper bound to non-solutions).** Let 𝒮 be a set of pairs,
y ∈ Δ(𝒮) with value σ̂ := Σ_jd_jw_j⁺ + Σye, y_i := Σ_m y_im. Let ŷ : [0, H] → (0, ∞)^N be nondecreasing, absolutely
continuous, with ŷ_i(0) ≥ a′n^{−d_i} and dŷ_i/dt ≥ c′Σ_{m:(i,m)∈𝒮}τ_im(ŷ) a.e. If ŷ_i < ε₀ for all i on [0, H], then
H ≤ ((Σ_iy_id_i) ln n + ln(ε₀/a′)) n^{σ̂}/(c′a′^{Σw⁺}). Euler (ŷ_{k+1} − ŷ_k ≥ c′Σ_mτ_im(ŷ_k)): the number of steps is
≤ ((Σy_id_i) ln n + ln(ε₀/a′))/ln(1 + c′a′^{Σw⁺}n^{−σ̂}).
*Proof.* u := log ŷ, Φ := Σ_iy_iu_i, z_im := ln c′ − e_im ln n + ((A^{(m)} − I)u)_i. Then
Φ̇ ≥ Σ_iy_iΣ_m e^{z_im} ≥ Σ_{(i,m)}y_im e^{z_im} (y_im ≤ y_i, terms ≥ 0) ≥ exp(Σy_imz_im) (Jensen, exp convex)
= c′exp(wᵀu − (Σye) ln n) ≥ c′a′^{Σw⁺}n^{−σ̂}, since u_j < 0 and u_j ≥ ln a′ − d_j ln n give
wᵀu ≥ Σ_jw_j⁺u_j ≥ Σw⁺ ln a′ − (Σd_jw_j⁺) ln n. Φ(0) ≥ ln a′ − (Σy_id_i) ln n and Φ < ln ε₀ on [0, H]. Euler: the
increment of u_i is ln(1 + Σ_m e^{z_im}) ≥ ln(1 + e^{z_im}) for each m; y_i ln(1 + Σ) ≥ Σ_m y_im ln(1 + e^{z_im}); and
v ↦ ln(1 + e^v) is convex and increasing (derivative = logistic), so Jensen applies. ∎
*Scope.* The proof uses the differential inequality and ŷ_i < ε₀ only for rows with y_i > 0, and for the other rows only
a′n^{−d_j} ≤ ŷ_j ≤ 1 (for wᵀu); ε₀ may be replaced by any κ ∈ (0, 1].

Applied to ŷ = x for a positive system (T2a Thm A's H1: 0 ≤ c ≤ c₊ on every pair, c ≥ c₋ on the support of y) this is
item 1's bound T ≤ C n^{σ*} log n (both forms checked here).

## 2. Item 2 — signed coefficients

### Theorem 2.1 (lower bound survives every sign) — PROVED
For every system of §0 (any signs, only |c| ≤ c₊), ODE or unit Euler: **T_first ≥ c n^{σ*_all}** for n ≥ n₀, with the exact
certificate a rational primal (δ, σ) of the all-pairs LP. In (S), T_i ≥ c n^s for every envelope (s, w) with i ∉ Z(s, w).
*Proof.* Lemma 0.1 with w = −δ, s = σ: (s, w) is an envelope with Z = ∅ because every pair's inequality holds. ∎
Sharp: the all-coherent selection (every c := c₋, coherent) is a positive system on all pairs, so T ≤ C n^{σ*_all} log n.

### Theorem 2.2 (transfer under certificates) — PROVED
Let P/U partition the pairs (P coherent in [c₋, c₊], U only |c| ≤ c₊). Let y be a dual-feasible point of the P-LP with
value σ̂ (σ̂ = σ*_P for an optimal y). Let (s̄, w) be an envelope for **all** pairs with s̄ > σ̂. Assume every U-pair
(i, m′) (write A′ := A^{(m′)}_{i·}, e′ := e_im′) carries one of the following rational certificates:
- **(D)** λ ∈ Δ(P_i) with γ_D := e′ − ē − Σ_j(A′ − Ā)_j⁺w_j − Σ_j(Ā − A′)_j⁺d_j > 0 (Ā, ē of Lemma 0.2);
- **(G1)** A′_i ≥ 1 and γ_G1 := e′ − s̄ − Σ_j(A′ − e_i)_jw_j > 0 (all (A′ − e_i)_j ≥ 0);
- **(G0)** γ_G0 := e′ − s̄ − d_i − Σ_jA′_jw_j > 0.

Then for n ≥ n₀, every solution (ODE or unit Euler) has
**c n^{σ*_all} ≤ T_first ≤ (Σ_iy_id_i + o(1)) n^{σ̂} ln n /(c′a′^{Σw⁺})**, c′ = c₋/4, a′ = a/2;
x_i > 0 on [0, T_first]; rows whose U-terms all carry (D) are nondecreasing; and **σ*_P = σ*_all**. In (S) with both
halves, the first time some i with y_i > 0 reaches κ₀ is ≤ C n^{σ̂} ln n (last paragraph of the proof).

*Proof.* Horizon H := c n^{s̄} (Lemma 0.1). Let t₁ ≤ min(H, T) be the first time some x_j leaves
[(a/2)n^{−d_j}, ∞). On [0, t₁], x ∈ Q(w) (upper bounds: Lemma 0.1; lower: definition of t₁).
1. *(D) terms.* On Q(w), by Lemma 0.2, τ_im′/Π_mτ_im^{λ_m} = n^{−e′+ē}Π_j x_j^{(A′−Ā)_j} ≤ K₁n^{−γ_D}: a positive
   exponent (A′ − Ā)_j is bounded by the upper end B_jn^{w_j}, a negative one by the lower end (a/2)n^{−d_j}. So
   Σ_{U_D}|c τ| ≤ c₊K₁|U_i|n^{−γ}Σ_{P_i}λ_mτ_im ≤ ½c₋Σ_{P_i}τ_im for n ≥ n₀, and on {x_i > 0}
   RHS_i = Σ_{P_i}c̃_imτ_im + R_i with c̃_im := c_im(1 + ρ_i) ∈ [c₋/2, 3c₊/2], ρ_i := U_D-sum/Σ_Pcτ ∈ [−½, ½], and R_i
   the G-terms.
2. *(G1) terms.* |cτ_im′| ≤ |g_i(t)|·x_i with |g_i| ≤ c₊n^{−e′}Π_j x_j^{(A′−e_i)_j} ≤ K₂n^{−e′+Σ(A′−e_i)_jw_j}, so
   ∫_0^H|g_i| ≤ K₂c n^{−γ_G1} =: η_n → 0. *(G0) terms:* |cτ_im′| ≤ |f_i(t)| with ∫_0^H|f_i| ≤ K₃n^{−d_i−γ_G0} ≤ η_n x_i(0).
3. Variation of constants (x_i > 0): x_i(t) ≥ e^{−2η}(x_i(0) + ∫_0^t P̃_i) − e^{2η}∫|f_i| ≥ ŷ_i(t), where
   P̃_i := Σ_Pc̃τ(x) ≥ 0 and ŷ_i(t) := e^{−2η}(1 − 3η)x_i(0) + e^{−2η}∫_0^tP̃_i (ŷ_i := x_i for rows with no G-term).
   Euler: x_{i,k} = Π_{l<k}(1+g_l)x_{i,0} + Σ_lΠ_{l<j<k}(1+g_j)(P̃_{i,l} + f_l) with Π(1+g) ∈ [e^{−2η}, e^η] for
   Σ|g| ≤ η ≤ ½; same conclusion. Hence x_i ≥ ŷ_i ≥ (1 − 6η)x_i(0) > (a/2)n^{−d_i}: the lower bound never fails, so
   t₁ = min(H, T), and x_i > 0 (so P-coherence reads c ≥ c₋).
4. ŷ is nondecreasing, ŷ ≤ x, ŷ(0) ≥ (a/2)n^{−d}, and dŷ_i/dt ≥ e^{−2η}(c₋/2)Σ_Pτ(x) ≥ (c₋/4)Σ_Pτ(ŷ) (τ is
   nondecreasing in each |x_j|). Lemma 0.3 (𝒮 = P, the given y) bounds the time during which all ŷ_i < ε₀ by
   C n^{σ̂} ln n < H; since x ≥ ŷ, T ≤ C n^{σ̂} ln n. Lower bound: Theorem 2.1.
5. *σ*_P = σ*_all.* σ*_all ≤ σ*_P (fewer constraints). Conversely take the admissible selection c := c₋ (coherent) on
   every U-pair. It is a positive system on all pairs, so T_sel ≤ C n^{σ*_all} ln n. Steps 1–3 apply to it, and they
   give the P-bootstrap: with δ̂ a P-LP primal optimum, x_i ≤ e^{η}(x_i(0) + ∫(3c₊/2)Σ_Pτ + ∫|f_i|) closes at
   2bn^{−δ̂_i} (or ε₀/2) up to c n^{σ*_P} exactly as in Lemma 0.1, so T_sel ≥ c n^{σ*_P}. Hence σ*_P ≤ σ*_all. ∎

*Per-quantity form in (S).* Assume both halves of (S) (w.l.o.g. κ₀ ≥ (a/2)n^{−d_j} for n ≥ n₀). Steps 1–3 run for the
unsaturated rows, saturated coordinates lying in [κ₀, K₀] (in Q(w) they have w_j = 0, since Lemma 0.1 in (S) keeps
every j ∉ Z below ε₀/2 up to the horizon). Put ŷ_j(t) := min(ŷ_j(t ∧ T_j), κ₀) for every j: nondecreasing,
≥ (a/2)n^{−d_j}, and ≤ x_j (before T_j by step 3, after it because x_j ≥ κ₀). Let H′ be the first time some i with
y_i > 0 has x_i ≥ κ₀. On [0, H′) those rows are unsaturated, ŷ_i ≤ x_i < κ₀ (the cap is inactive) and
dŷ_i/dt ≥ (c₋/4)Σ_Pτ(x) ≥ (c₋/4)Σ_Pτ(ŷ). Lemma 0.3 with threshold κ₀ (its Scope remark) gives H′ ≤ C n^{σ̂} ln n. ∎
*The lower half is necessary* (referee `ref_S_F.py` (a), exact): ẋ₁ = x₂, ẋ₂ = 1, both P, d = (1, 1), x(0) = (1/n, 1/n);
y = e₁ is P-dual-feasible with value 1. x₂ saturates at t₂ = ε₀ − 1/n with x₁(t₂) = 1/n + t₂/n + t₂²/2 → 1/8 < ε₀; with
only the upper half, x₂ :≡ 0 afterwards is admissible and T₁ = ∞.

*Box version and an LP-only proof.* w = 0 is always an envelope with Z ⊆ all rows (Q(0) is the box). With (D) at w = 0
for every U-pair, σ*_P = σ*_all also follows from the LP alone: for a P-optimal δ and λ as in (D), summing λ_m×(row
constraint) gives (Āδ)_i − δ_i + ē ≥ σ̂, and then ((A′ − I)δ)_i + e′ ≥ σ̂ + e′ − ē − Σ_j(Ā − A′)_j⁺δ_j ≥ σ̂ + γ_D ≥ σ̂
(δ ≤ d), so δ is all-pairs feasible at σ̂. Here γ_D ≥ 0 suffices; the dynamics need γ_D > 0 (see the γ = 0 remark).

**Hypothesis status.** P_i ≠ ∅ for rows carrying a (D) term: *necessary* (a row of U-terms only is frozen by c ≡ 0).
γ > 0 strictly: *necessary* for an order-only certificate — at γ_D = 0 the ratio U/P is a constant on part of the region
and the engine's constants are undetermined; e.g. x′ = c₁x² − c₂x² (same monomial) cancels iff c₁ = c₂. Same-monomial
terms are merged first: c₁ ∈ [α₁, β₁] coherent, c₂ ∈ [α₂, β₂] opposite: the merged term is P iff α₁ > β₂. s̄ > σ̂:
*for convenience* (any horizon beyond C n^{σ̂} log n works). Certificates are *alternatives*: CE-B needs (G1) (no (D)
exists); Example 2.3 needs an envelope with w ≠ 0 (there both (D), γ_D = 9, and (G1), γ_G1 = 8, hold; neither at w = 0).
*Size of n₀.* Every step absorbs a factor K n^{−γ}, so n₀ ≍ exp(C/γ) with γ the smallest margin: the engine reports
each certificate's margin with it. (Referee `ref_thm22_case14.py`: a G0 margin 1/8 with the adversarial sign collapses
x₁ at n = 10³ and 10⁷ and is clean at n = 10¹⁰, 10¹⁵.)

### Corollary 2.2a (the log / no-log type transfers) — PROVED
Under Theorem 2.2, with every exponent A^{(m)}_ij ∈ {0} ∪ [1, ∞) (local Lipschitz; for convenience), let P_c be the
positive system of the P-pairs alone with constant coefficient c and seed x̃(0).
(i) *No log.* T_first ≤ T_first(P_{c₋/4}, x̃(0) = (a/2)n^{−d}). So if that system meets the no-log criterion (Prop 1.3 /
T2a Prop A.2; Prop 4.7(b) for Euler), T_first = Θ(n^{σ*}).
(ii) *Log.* T_first ≥ T_first(P_{2c₊}, x̃(0) = (1+3η)x(0)) for n ≥ n₀. So a Theorem 4.3 log certificate for that system
gives T_first = Θ(n^{σ*} log n).
*Proof.* Comparison for a cooperative field F (F_i nondecreasing in every x_j, L-Lipschitz on the bounded set swept): if
u̇ ≥ F(u), ż = F(z), z(0) ≤ u(0), then v := z − u has F_i(z) − F_i(u) ≤ F_i(max(z, u)) − F_i(u) ≤ LΣ_jv_j⁺, so
d/dt Σv_i⁺ ≤ NLΣv_j⁺ a.e. and v ≤ 0 (T2a Prop A.2's argument); Euler: z ↦ z + F(z) is nondecreasing, induction.
(i) Step 4 gives x ≥ ŷ and dŷ ≥ (c₋/4)Σ_Pτ(ŷ) on [0, min(T, H)], ŷ(0) ≥ (a/2)n^{−d}: ŷ ≥ z, the P_{c₋/4} solution.
(ii) On {x_i > 0} (step 3), ẋ_i ≤ (3c₊/2)Σ_Pτ(x) + |g_i|x_i + |f_i| with ∫|g_i| ≤ η, ∫|f_i| ≤ ηx_i(0). Variation of
constants: x_i ≤ X_i := e^η((1+η)x_i(0) + ∫_0^t(3c₊/2)Σ_Pτ(x)); X is nondecreasing, X ≥ x, so
Ẋ_i ≤ e^η(3c₊/2)Σ_Pτ(X) ≤ 2c₊Σ_Pτ(X) (η small) and X(0) ≤ (1+3η)x(0): X ≤ z̄, the P_{2c₊} solution (Euler: the same
with sums). Both comparison systems are positive P-systems with onset ≤ C n^{σ*} ln n < H. ∎
Theorem 4.3 cannot be applied to the full system directly: a G0-certified forcing term in row i has A′_ii = 0 and
violates its condition (2).

### Proposition 2.4 (what (D) means, and exactness for one quantity) — PROVED
(i) *Minimax.* For a U-pair (i, m′) and w: max_{λ∈Δ(P_i)} γ_D(λ) = min_{v∈Π[−d_j,w_j]} max_{m∈P_i}[(A^{(m)}_{i·} − A′)·v
− e_im + e′]. So a (D) certificate exists iff at every point of the log-region the unsigned monomial is smaller than the
largest coherent monomial by a power of n. *Proof:* f(λ, v) = Σλ_m[(A^{(m)} − A′)·v − e_m + e′] is bilinear on the
product of a simplex and a box; von Neumann's minimax theorem (finite-dimensional, compact convex sets, bilinear f) gives
max_λ min_v = min_v max_λ; min_v f(λ, ·) = γ_D(λ) coordinatewise, max_λ f(·, v) = max_m. ∎
(ii) *One quantity (ODE).* Let N = 1 (every monomial is a power of x₁, constants included). If for some U-pair the
value in (i) at w = 0 is −γ* < 0, then for n ≥ n₀ an admissible system (P coefficients c₋, the U coefficient a
continuous function of x, others 0) has **T = ∞**. *Proof.* Let v̄ be a minimiser; x̄ := n^{v̄} if −d < v̄ < 0, 2bn^{−d}
if v̄ = −d, ε₀/2 if v̄ = 0, so x(0) < x̄ < ε₀ for n large. For x ∈ [x̄, 2x̄], c₊Σ_Pτ_m(x) ≤ Kn^{−γ*}τ′(x) < c₊τ′(x).
Take c_U(x) := −c₊χ(x), χ continuous, 0 on [0, x̄/2], 1 on [x̄, ∞). Then RHS > 0 on (0, x̄/2] (P_i ≠ ∅; if P_i = ∅,
c ≡ 0 already freezes x) and RHS < 0 on [x̄, 2x̄]. If x(t₁) > x̄, let t₀ := sup{t < t₁ : x(t) ≤ x̄}; just after t₀, x ∈ (x̄, 2x̄] and ẋ < 0 a.e., contradicting
x > x(t₀) = x̄. Likewise x never falls below min(x(0), x̄/2) > 0. So 0 < x ≤ x̄ < ε₀ forever. ∎
So in one dimension (D) on the box is necessary and sufficient; no certificate of any kind exists when it fails.
Euler: the same holds when the coherent increments stay below x̄/2 on (0, x̄] (no jump over the barrier); without that,
a unit step can jump over v̄ (one-dimensional jump rows), and (ii) is not claimed.
(iii) *Several quantities: (D) is not necessary.* CE-B (§2.7) has a U-term that dominates at a corner of the region, no
(D) certificate, and T = Θ(n^{½}) for every admissible system ((G1) certifies it). Example 2.3 has a (D)
certificate only for w ≠ 0. **The exact condition** ("no admissible selection holds the path below ε₀ for a polynomial
factor longer") is a viability property of the differential inclusion along the tropical path; its checkable form is
**OPEN**. Obstruction: a lower envelope (a time-dependent region bounded below by the path, not by x(0)) is needed, and
the path's last phase at s = σ* (where the log is made) is not described by any envelope.

**Example 2.3 ((D) needs the envelope).** Row 1: P n⁻¹, U c x₁x₂²; row 2: P n⁻¹⁰; d = (2, 5). σ*_P = σ*_all = 1
(certs.py). At w = 0 (box), γ_D = −1 (the U-term wins at v = 0). The envelope (s̄, w) = (2, (0, −5)) gives γ_D = 9 > 0:
x₂ cannot leave n^{−5} by time n². (G1) holds on the same envelope: A′ − e₁ = (0, 2), γ_G1 = 0 − 2 + 10 = 8 > 0
(`certs.py`). So T = Θ(n) whatever the sign of c.

### Proposition 2.5 (fixed-sign dominant forcing is sign-free) — PROVED
Let m₀ ∈ F_i (A^{(m₀)}_ii = 0, fixed sign s, κ ∈ [c₋, c₊]) and suppose that on a set 𝒳 the rest of row i satisfies
|Σ_{m≠m₀}c_imτ_im(x)| ≤ θc₋τ_im₀(x), θ < 1. Then while x(t) ∈ 𝒳, **s(x_i(t) − x_i(0)) ≥ (1−θ)c₋∫_0^tτ_im₀(x(u))du**,
hence |x_i(t)| ≥ (1−θ)c₋∫_0^tτ_im₀ − |x_i(0)|, whatever s. Euler: the same with the sum over steps. Checkable 𝒳: a (D)
certificate with λ = e_{m₀} computed with no lower bound on |x_i| (legitimate since Ā_i = 0, so x_i only needs its upper
bound); the other coordinates still need their lower bounds, i.e. 𝒳 includes them.
*Proof.* s·RHS_i = κτ_im₀ + s·(rest) ≥ (1−θ)c₋τ_im₀; integrate. ∎
An unsigned *self*-term (A′_ii > 0) has no such property: CE-A (ζ = −1) and Prop 2.4(ii).

### Theorem 2.6 (the sound interval when only magnitudes are known) — PROVED
Let every term be F or U with known magnitudes. Then for every admissible system
**c n^{σ_lo} ≤ T**, σ_lo := σ*_all (Thm 2.1), attained within a log by the all-coherent selection, and:
1. If every unsigned pair carries a Theorem 2.2 certificate against P-pairs (F-terms whose sign is known to agree with
   the seed are P), σ_hi = σ_lo and T ≤ C n^{σ_lo} log n. With F-terms of unknown sign as the dominators: **OPEN**
   (sketch below).
2. Otherwise σ_hi = ∞ can occur, in each of three ways: (a) a U-only row with c ≡ 0 is frozen; (b) a one-quantity row with
   (D) failing on the box (Prop 2.4(ii)); (c) **fixed signs and constant coefficients** (no adversarial feedback):
   CE-A with ζ = −1 has a stable equilibrium n^{−3/2} < x(0).
3. σ_hi can be finite with no sign information at all, through: (ODE and Euler) a dominant fixed-sign forcing term
   (Prop 2.5); (Euler only) an e = 0 gain-1 term whose multiplier satisfies |1 + c| ≥ 1 + g, g > 0, for both signs,
   i.e. |c| ≥ c₋ > 2 (Thm 4.4: growth by overshoot), and a forcing term that dominates its row and exceeds 2|x_i| (one step
   lands at |x_i + F| ≥ |F| − |x_i| ≥ |F|/2 whatever the sign). In the ODE, an unsigned self-term never certifies growth (its −c₊ choice
   makes |x_i| nonincreasing when it dominates).
*Proof.* 1: Theorem 2.2. 2(c): CE-A below. 3: Prop 2.5, Thm 4.4, and |x + F| ≥ |F| − |x|. ∎
Whether item 3 lists every sign-free mechanism is OPEN.
*Sketch, F-dominators of unknown sign (not a proof).* Theorem 2.2's proof uses x_i > 0, the lower bound
x_i ≥ (1 − 6η)x_i(0) and a nondecreasing ŷ_i; an F-term of sign opposite to x_i(0) drives x_i through 0 first and breaks
all three. Example (referee `ref_S_F.py` (b)): ẋ₁ = s n⁻² (F), ẋ₂ = |x₁|x₂ (P), d = (1, 1); for s = −1, x₁ crosses 0 at
t = n and |x₁| ≥ (a/2)n⁻¹ fails on a window of length ≍ n; still T₂(s = −1)/T₂(s = +1) = 1.64, 1.48, 1.39, 1.34 at
n = 10³, 10⁵, 10⁷, 10⁹, both ≍ n√(2 ln n). Missing argument: restart at the first time after the crossing at which
|x_i| ≥ (a/2)n^{−d_i}, bound the window's length, and bound the (D)-terms that lose their dominator during it as G-type
terms.

### 2.7 Counterexamples (exact; `cancel_examples.py`, `certs.py`)

**CE-A (cancellation moves the exponent 1 → 3 → ∞).** x′ = ζx² + n⁻³, x(0) = n⁻¹, ε₀ = ½, ζ constant.
Pairs: (U) x², e = 0; (P) n⁻³, e = 3. σ*_all = 1 (primal δ = 1; dual y = e_U, value 1); σ*_P = 3 (δ = 0; dual on P, value
3); box (D): γ_D = 0 − 3 − (0 − 2)⁺·1 = −3 < 0.
- ζ = 1: x(t) = n^{−3/2}tan(n^{−3/2}t + atan(n^{½})), so T = n^{3/2}[atan(ε₀n^{3/2}) − atan(n^{½})]
  = **n − (1/ε₀ + 1/3) + O(1/n)** (expand atan z = π/2 − 1/z + 1/(3z³) − …). Computed T − n = −2.33134, −2.33313,
  −2.33331, −2.33333 at n = 10², 10³, 10⁴, 10⁶ (prediction −7/3).
- ζ = 0: T = (ε₀ − n⁻¹)n³ exactly.
- ζ = −1: x(t) = n^{−3/2}coth(n^{−3/2}t + arcoth(n^{½})) ↓ n^{−3/2}: **T = ∞**.
- Unit Euler: ζ = 1: T_E = 102, 1004, 10006 at n = 10², 10³, 10⁴ (T_E/n → 1; T_E − T_ODE = 4.33, 6.33, 8.33). The lag
  is ln n + O(1): 1/x_{k+1} = 1/x_k − 1 + x_k/(1 + x_k) + O(n⁻³/x_k²), and Σx_k/(1 + x_k) ≈ Σ_{j ≤ n}1/j (referee
  `ref_ceA.py` checks this form). ζ = 0: T_E = ⌈(ε₀ − n⁻¹)n³⌉ (exact arithmetic: 400, 3600 at n = 10, 20). ζ = −1: g(x) = x − x² + n⁻³ is
  increasing on [0, ½] with g(x) < x for x > n^{−3/2} and g(n^{−3/2}) = n^{−3/2}, so x_k ↓ n^{−3/2}: T_E = ∞ (computed
  x·n^{3/2} = 1.000000 after 5·10⁶ steps).
With ζ random (an in-law cell), the exponent is 1, 3, ∞ with probabilities P(ζ > 0), P(ζ = 0), P(ζ < 0) (Prop 3.4).

**CE-B ((D) fails everywhere, yet σ is unchanged: (G1)).** Row 1: P x₂ (e = 0), U u(t)n^{−3/2}x₁; row 2: P constant 1/n
(c ∈ [c₋, c₊]); d = (1, 3). The U-term beats x₂ at the corner v = (−1, −3) (−5/2 > −3) for every w, so no (D) exists.
(G1): A′ − e₁ = 0, γ_G1 = 3/2 − s̄ > 0 for s̄ ∈ (½, 3/2). Directly: x₂ ∈ [n⁻³ + c₋t/n, bn⁻³ + c₊t/n], and by Gronwall
x₁(t) = (x₁(0) + ∫c₁x₂)(1 + O(n^{−3/2}t)), so T = T₁ ≍ n^{½} for every admissible u (σ*_all = ½).

**CE-C (the path decides; capped model).** Row 1: P n⁻¹, U c x₁x₂² (c constant, |c| ≤ c₊); row 2: P constant 1
(e = 0); d = (2, 5). x₂ = n⁻⁵ + t saturates at t₂ = ε₀ − n⁻⁵; before t₂, ∫|c|x₂² ≤ c₊ε₀³/3, so x₁(t₂) ≍ n⁻¹. In (S),
x₂ ≡ κ₂ ∈ [ε₀, K] afterwards and row 1 is x₁′ = n⁻¹ + cκ₂²x₁, solved exactly: c > 0 gives
T₁ = t₂ + (cκ₂²)⁻¹ln((ε₀ + (ncκ₂²)⁻¹)/(x₁(t₂) + (ncκ₂²)⁻¹)) = ln n/(cκ₂²) + O(1); c < 0 gives
x₁ → (n|c|κ₂²)⁻¹ < ε₀, **T₁ = ∞**; c = 0 gives T₁ = t₂ + (ε₀ − x₁(t₂))n. Exponents 0 (log), ∞, 1. After t₂ the system is
one quantity (x₂ a constant): its P-LP value is 1 and the box value of (D) is γ_D = 0 − 1 − 0 = −1 (κ₂²x₁ beats n⁻¹ once
x₁ ≫ n⁻¹), so Prop 2.4(ii) predicts T₁ = ∞ for some admissible system, as found. Before t₂ the U-term is harmless; a
certificate computed from the initial box alone would miss that the danger comes after a partner saturates.

**CE-D (an unstable loop stopped by exact cancellation).** Euler x_{k+1} = mx_k + F, |m| = r > 1, F constant:
x_k = m^k(x₀ + F/(m−1)) − F/(m−1) exactly. If x₀ = −F/(m−1) then x_k ≡ x₀ and T = ∞; otherwise
T = ln(ε₀/|x₀ + F/(m−1)|)/ln r + O(1). With x₀ = n^{−½}ζ, ζ atomless and independent of F, the stop has probability 0;
an atom of ζ at −(m−1)⁻¹n^{½}F would make it positive. This is the only way a gain-1 loop with r > 1 stops (Thm 4.4(b)).

## 3. Item 3 — coefficients not bounded below

Setting: as item 1 (all pairs coherent), except that a pair's lower bound c₋ holds only on a set: c_im(t, x) ∈ [0, c₊]
always and c_im ≥ c₋ for t ∈ K_im (ODE: K_im ⊆ [0, ∞) measurable; Euler: K_im ⊆ ℕ, the steps whose sum is aligned).
Since c ≥ 0, x stays nondecreasing and positive. σ* := σ*_all.

### Theorem 3.1 (gated coefficients; ODE and Euler) — PROVED
(a) T ≥ c n^{σ*} always (Thm 2.1).
(b) *Uniform density.* If there are L ≥ 1, θ ∈ (0, 1], t₀ ≥ 0 with |K_im ∩ [t, t + L)| ≥ θL for all t ≥ t₀ and all pairs
(Euler: counting measure, θL ≥ 1), then T ≤ t₀ + L(1 + J), J := ((Σy_id_i) ln n + ln(ε₀/a))/ln(1 + c₋θL a^{Σw⁺}n^{−σ*})
for any optimal dual y. So **σ* is unchanged**: T ≤ C n^{σ*} ln n/θ for σ* > 0 (L cancels), T ≤ C L ln n for σ* = 0.
*Proof.* x is nondecreasing, so τ_im(x(u)) ≥ τ_im(x(t)) for u ≥ t and
x_i(t + L) − x_i(t) ≥ Σ_m c₋|K_im ∩ [t, t+L)|τ_im(x(t)) ≥ c₋θLΣ_mτ_im(x(t)) (Euler: the same sum over steps). Apply
Lemma 0.3 (Euler form) to ŷ_j := x(t₀ + jL) with c′ = c₋θL. For σ* > 0, ln(1 + u) ≥ u/2 on [0, 1] gives
JL ≤ 2((Σyd) ln n + C)n^{σ*}/(c₋θa^{Σw⁺}). ∎
(c) *Common gating (exact time change).* If c_im(t, x) = 1_K(t)c̃_im(t, x) with one K for all pairs and c̃ ∈ [c₋, c₊],
let N(t) := |K ∩ [0, t]|. Then x = y∘N with y a solution of a positive system with coefficients in [c₋, c₊], so
**T = N^←(T_y)**, T_y ∈ [c n^{σ*}, C n^{σ*} ln n]. If c₁t^β ≤ N(t) ≤ c₂t^β (t ≥ 1, β ∈ (0, 1]), then
T ∈ [(c n^{σ*}/c₂)^{1/β}, (C n^{σ*} ln n/c₁)^{1/β}] for σ* > 0 and n ≥ n₀ (for σ* = 0 the lower end reads T ≥ N^←(c),
since the bound on N is assumed only for t ≥ 1): **the exponent becomes σ*/β**. Euler: x_k = y_{N(k)} exactly,
N(k) := |K ∩ {0, …, k−1}|, y the ungated Euler scheme.
*Proof.* ẋ = 0 a.e. off K, so x is constant where N is; y(s) := x(N^←(s)) (N^←(s) := inf{t : N(t) ≥ s}) is well
defined and x = y∘N. For each term, the pushforward under N of the measure 1_K(t)c̃_im(t, x(t))τ_im(x(t))dt has
density ĉ_im(s)τ_im(y(s)) with ĉ_im ∈ [c₋, c₊]: τ_im(x(t)) = τ_im(y(N(t))) is a function of N(t) and factors out, and
the pushforward of 1_K dt is Lebesgue measure on [0, N(∞)) (N is absolutely continuous with N′ = 1_K). So
y_i(s₂) − y_i(s₁) = ∫_{s₁}^{s₂}Σ_mĉ_imτ_im(y). ∎
Computed (`gating.py`, ẋ = 1_K x², x₀ = 1/n, so T_y ≈ n): K = squares (β = ½): T/n² = 1.0202, 1.0080, 1.0012 and
log_n T = 2.0043, 2.0012, 2.0001 at n = 10², 10³, 10⁴; K = 3ℕ: T/(3n) = 1.0133, 1.0043, 1.0006.
(d) *Finite K_im* (e.g. P450's K_S = {k < 1 + β₀/t} from training-created disjoint supports): after sup K_im the pair
is absent; T is the onset of the system without it, started from x(sup K_im) (finitely many Euler steps from x(0)).
The exponent changes iff the pair is needed: σ*(𝒫 ∖ pair) > σ*. Example: K = {0, …, 99}, n = 10³: x rises from 10⁻³ to
1.110981·10⁻³ and then freezes, T = ∞.
(e) *iid atoms per step (Euler).* If for each pair the activity indicators 1_{K_im}(k) are iid Bernoulli(p), p > 0,
then with probability → 1, T ≤ C n^{σ*} ln n/p (σ* > 0) and T ≤ C(ln n)² (σ* = 0).
*Proof.* L := ⌈C₀ ln n⌉, horizon H := n^{σ*+1}. Hoeffding: P(|K_im ∩ W| < pL/2) ≤ e^{−p²L/2} for a window W of L steps;
a union bound over the |𝒫|H/L disjoint windows gives failure probability ≤ |𝒫|n^{σ*+1−C₀p²/2} → 0 for
C₀ > 2(σ*+1)/p². Off that event every sliding window of 2L steps contains a full disjoint window, so (b) with window 2L
and θ = p/4 applies up to H, and its bound is < H. ∎
Computed: Bernoulli(0.3): T·0.3/n = 0.912, 0.974, 1.010 at n = 10², 10³, 10⁴ (seed 452).
*Hypothesis status.* Uniformity in (b) is *necessary* in the form stated: zero-density K with long gaps (c) changes the
exponent. Per-pair sets that each have uniform density are covered by (b) (take the largest L and smallest θ). For
per-pair zero-density sets with different gaps only the lower bound (a) is proved; the exponent is **OPEN** (remark: one
expects T between the ungated and the sparsest common-gate cases, not proved).

### Proposition 3.2 (unaligned steps read at CLT size, sign unknown) — PROVED when certified; OPEN otherwise
Model: on K the pair (i, m₀) is coherent with offset e; off K its coefficient is only |c| ≤ c₊n^{−½} (the sum is read at
CLT size: offset e + ½, sign unknown). Assume K has uniform density (θ, L).
(i) If the off-K residual, regarded as a U-pair with offset e + ½ present at all times, carries a Theorem 2.2
certificate against the always-on coherent pairs of its row ((G1) and (G0) need none), then σ* (with the gated pair
counted as coherent) is unchanged and T ≤ C n^{σ*} ln n/θ. *Proof.* Steps 1–3 of Theorem 2.2 give
x ≥ ŷ, ŷ nondecreasing, dŷ_i/dt ≥ (c₋/4)[Σ_{always-on}τ + 1_Kτ_im₀](ŷ); the window inequality of Thm 3.1(b) holds for ŷ;
Lemma 0.3 (Euler form). ∎ Example: a gated gain-1 term c n^{−e}x_i with residual n^{−e−½}x_i is (G1)-certified whenever
s̄ ∈ (σ*, e + ½) is available, e.g. when the gain-1 pair is binding (σ* = e).
(ii) One separable row x′ = c(t)x^p, p > 1: (x^{1−p})′ = −(p−1)c(t), so x^{1−p}(t) ≤ x₀^{1−p} − (p−1)(c₋N_K(t) − c₊n^{−½}t)
and T ≤ (x₀^{1−p}/(p−1) + C)/(c₋θ − c₊n^{−½}): unchanged.
(iii) Otherwise OPEN. Obstruction: with no always-on dominator the row is not monotone, and weighing on-K gains against
off-K losses inside a window needs τ to change by O(1) within the window, i.e. bounded relative rates
(−e_im + A^{(m)}_i·v − v_i ≤ 0 on the region), which fails in jump rows (increment ≫ quantity, e.g. a forcing term
n^{−e} acting on x_i ≍ n^{−d_i} with e < d_i).

### Proposition 3.3 (coherent only on a cone of directions) — PROVED
Let the pair be coherent on 𝒞_h := {x : Π_j|x_j|^{h_j} ≥ κ_h} with Σ_jh_j = 0 (a cone: invariant under x ↦ λx; ratio
cones x_j ≥ κx_l are h = e_j − e_l) and only in [0, c₊] (or |c| ≤ c₊) off it. In log coordinates 𝒞_h is the half-space
h·v ≥ log_n κ_h, so along the anisotropic path x ≈ n^v the direction test is an exponent test.
(i) If g := min_{v∈Π[−d_j,w_j]} h·v = −Σ_jh_j⁺d_j + Σ_jh_j⁻|w_j| > 0 for the region of a Theorem 2.2 / Lemma 0.1
envelope, x stays in 𝒞_h up to T (n ≥ n₀): the pair is coherent and σ* is unchanged.
(ii) If max_v h·v < 0, the pair is never coherent: drop it (or keep it as U).
(iii) If the region straddles h·v = 0, the pair is U on the sub-polytope {h·v ≤ 0}; Theorem 2.2's certificates computed on
that sub-polytope decide, else it is undetermined from orders. At h·v ≡ 0 along the path the constants decide.
Exact example: x₁′ = c₀1[x₁ ≥ x₂]x₁, x₂′ = n⁻⁵ (σ* = 0). x(0) = (n⁻², n⁻³): (x₁ − x₂)′ ≥ c₀n⁻² − n⁻⁵ > 0, so the
gate is always open and T = ln(ε₀n²)/c₀ (g = −2 + 3 = 1 > 0 with the envelope w = (0, −3) at any s̄ ∈ (0, 2]).
x(0) = (n⁻³, n⁻²): x₁ ≡ n⁻³ < x₂(t) forever, so T₁ = ∞ and T = T₂ = (ε₀ − n⁻²)n⁵, against ln(ε₀n³)/c₀ ungated: the
exponent jumps 0 → 5 (the region straddles: v₁ − v₂ ranges over [−1, 2]).
*Remark (unproved):* if coherence holds only for x_i > 0 and an Euler overshoot (Thm 4.4, m < −1) flips the sign every
step, the gate is open on alternate steps. Thm 3.1(b) does not apply (it needs c ∈ [0, c₊] and a nondecreasing positive
x, which a sign-flipping row has neither of); one expects density ½ behaviour.

### Proposition 3.4 (random coefficients with an atom at 0; in-law cells) — PROVED
(i) *Static draw.* c_im = ζ_imκ_im, κ ∈ [c₋, c₊], ζ a random vector independent of the dynamics with values in
{0} ∪ ±[ζ₋, ζ₊]. Conditionally on ζ the system is deterministic, with pairs S(ζ) := {ζ_im ≠ 0} and signs sgn ζ. So the
onset exponent is the random variable σ(S(ζ), sgn ζ), and its law is the push-forward of the regime law. For
all-coherent patterns σ = σ*(S(ζ)) with the window of item 1; patterns with negative signs follow §2 (certified or
undetermined). The exponent changes on the atom {ζ_im = 0} iff σ*(𝒫 ∖ (i, m)) > σ*. CE-A with random ζ: exponent 1,
3, ∞ with probabilities P(ζ > 0), P(ζ = 0), P(ζ < 0).
(ii) *No atom, but mass near 0* (ζ > 0 a.s., P(ζ < δ) > 0 ∀δ): the exponent is a.s. unchanged; T ≤ C n^{σ*} ln n/min ζ,
so T/(n^{σ*} ln n) is tight (O_P(1)) but not bounded uniformly in the law.
(iii) *Fresh draw per step:* Thm 3.1(e) (iid), or Thm 3.1(b) with the density the regime law guarantees.

**Which of these change σ*.** Unchanged: uniform positive density (periodic, cofinite K_S, finitely many failing steps,
iid atoms with p₀ < 1 w.p. → 1); a law reaching 0 without an atom; a cone containing the region.
Changed: zero-density common gating (σ*/β, exact); finite K_S and static atoms (σ*(𝒫 ∖ pair), on the atom event,
iff the pair is needed); a cone missing the region (pair dropped). Undetermined from orders: a cone straddling the path.

## 4. Item 4 — unit Euler steps and gain-1 rows

A gain-1 term is A^{(m)}_{i·} = e_i; "gain-1 at unit rate" means e_im = 0 (Δx_i ≍ x_i per step, as in R2-F's loop
f_{t+1} = (1 − κ)f_t, i.e. c = −κ, multiplier m = 1 + c, r := |m|).

### Theorem 4.1 (one gain-1 quantity, exact) — PROVED
Euler x_{k+1} = (1 + c)x_k, 0 < |x₀| < ε₀: T = ⌈ln(ε₀/|x₀|)/ln|1 + c|⌉ if |1 + c| > 1, T = ∞ if |1 + c| ≤ 1. ODE
ẋ = cx: T = ln(ε₀/|x₀|)/c if c > 0, ∞ if c ≤ 0. **For this isolated row they agree on finite vs infinite onset iff c > 0
or −2 ≤ c ≤ 0** (for c > 0 the constants differ by c/ln(1 + c)); for c < −2 (κ > 2) the Euler step overshoots and |x|
grows by r = κ − 1 while the ODE decays. Inside a system |m| = 1 (c = −2) is not covered: there Euler and ODE can
differ in exponent (Prop 4.6(v)). With x₀ = n^{−d}ζ_n, ζ_n ⇒ ζ, P(ζ = 0) = 0:
T = d ln n/ln r − ln|ζ_n|/ln r + O(1) = d ln n/ln r + O_P(1); d = ½ is R2-F's ½ ln n/ln r. *Proof:* |x_k| = r^k|x₀|. ∎
**Consequence for the engine:** a sign-unknown e = 0 gain-1 term must be read in the Euler model; the ODE model
misses the edge-of-stability growth (κ > 2).

### Theorem 4.2 (gain-1 mixed with a superlinear term: when the log is present) — PROVED
ODE ẋ = ax + bx^p, a = cn^{−e}, b = c₂n^{−e₂}, c, c₂ > 0, p > 1, q := p − 1, x(0) = n^{−d}; κ := (e − e₂)/q. LP:
σ* = min(e, e₂ + qd).
(i) Exactly T = a⁻¹[ln(ε₀/x₀) − q⁻¹ln((1 + (b/a)ε₀^q)/(1 + (b/a)x₀^q))] (d/dx of the bracket is a/(ax + bx^p)).
(ii) κ < d, i.e. e < e₂ + qd (the gain-1 pair is the unique binding pair): **T = (d − κ⁺)n^e ln n/c + O(n^e)** — log
present, exact coefficient.
(iii) κ = d: T = (n^e/(cq))ln(1 + c/c₂) + o(n^e). (iv) κ > d: T = n^{e₂+qd}/(c₂q)·(1 + o(1)). No log in (iii)–(iv).
(v) Unit Euler, e > 0: T_ODE ≤ T_E ≤ (1+ρ)^pT_ODE + O_ρ(1) for every ρ > 0, so **T_E/T_ODE → 1** and (ii)–(iv) hold
to leading order (the O(n^e) remainder of (ii) is not transferred). (vi) Unit Euler, e = 0 (so κ ≤ 0): **T_E = (d ln n + O(1))/ln(1 + c)**, against T_ODE = (d ln n + O(1))/c.
*Proof.* (ii)–(iv): (b/a)x^q = (c₂/c)n^{qκ}x^q; insert x₀ = n^{−d}, x = ε₀ and expand ln(1 + ·) (case (iv): ln(1 + u) ~ u
with u = (a/b)x₀^{−q} = (c/c₂)n^{q(d−κ)} → 0 after rewriting the bracket as q⁻¹[ln(1 + (a/b)x₀^{−q}) −
ln(1 + (a/b)ε₀^{−q})]). (v) Lower: Prop 4.7(a). Upper: f(x) := ax + bx^p satisfies f(λx) ≤ λ^pf(x) for λ ≥ 1; with
r_k := f(x_k)/x_k, one Euler step covers ODE time ∫_{x_k}^{x_{k+1}}dx/f ≥ f(x_k)/f(x_{k+1}) ≥ (1 + r_k)^{−p}. Steps with
r_k ≤ ρ number ≤ (1+ρ)^pT_ODE + 1. r is increasing, so the steps with r_k > ρ form a final run; each multiplies x by
≥ 1 + ρ, starting above x_ρ ≥ (ρ/(2c₂))^{1/q} (once a ≤ ρ/2): ≤ ln(ε₀/x_ρ)/ln(1+ρ) + 1 steps. T_ODE → ∞ since
σ* > 0. (vi) ln x_{k+1} − ln x_k = ln(1 + c) + ln(1 + bx_k^q/(1+c)); x_k grows at least geometrically, so
Σ_{k<T}bx_k^q ≤ bε₀^q/(1 − (1+c)^{−q}) = O(1). ∎
Computed (`gain1_superlinear.py`; e = 1, e₂ = 0, p = 2, c = c₂ = 1, κ = 1): d = 3: T/(n ln n) = 1.99572, 1.99998,
2.00000 at n = 10², 10⁴, 10⁸ (pred 2); d = 1: T/n = 0.673345, 0.692947, 0.693147 (pred ln 2); d = ½: T/n^{½} = 0.755076,
0.975035, 0.999750 (pred 1). Euler e = 0, c = ½, d = 1: T_E − ln n/ln 1.5 = −2.715, −2.431, −2.862 at n = 10⁴, 10⁸, 10¹⁶
(bounded); ODE: T − ln n/0.5 = −2.7726 = 2(ln ε₀ − ln(1 + ε₀·2)) each time.

### Theorem 4.3 (a rational certificate for the log factor; ODE and Euler; any signs) — PROVED
Data: a row i, σ ≥ 0, κ ∈ [0, d_i), s̄ > σ, w ∈ Π[−d_j, 0] with w_i = −κ, such that
(1) for every j ≠ i with w_j < 0 and every m ∈ M_j: s̄ + A^{(m)}_j·w − e_jm ≤ w_j;
(2) for every m ∈ M_i: A^{(m)}_ii ≥ 1 and ℓ_m := −e_im + Σ_{j≠i}A^{(m)}_ijw_j − (A^{(m)}_ii − 1)κ ≤ −σ.
Let C_i := c₊Σ_{m: ℓ_m = −σ}Π_{j≠i}B_j^{A^{(m)}_ij} (B_j = (1+θ)b if w_j < 0, 1 if w_j = 0). Then for n ≥ n₀ the first time
τ_κ at which |x_i| reaches n^{−κ} satisfies **τ_κ ≥ (1 − o(1))(d_i − κ)n^σ ln n/C_i** (ODE) and
τ_κ ≥ ln(n^{d_i−κ}/b)/ln(1 + (C_i + o(1))n^{−σ}) (Euler). So T_i ≥ τ_κ, and T ≥ τ_κ if no j ≠ i has w_j = 0 with a failing
inequality (1). With an upper bound O(n^{σ*} log n) at σ = σ* (T2a Thm A, which needs 0 ≤ c ≤ c₊ on every pair, or
Theorem 2.2): **T = Θ(n^{σ*} log n)**.
*Proof.* Up to min(τ_κ, c n^{s̄}, T), |x_i| ≤ n^{−κ} by definition, and the rows j ≠ i obey Lemma 0.1's bootstrap with
that bound on x_i (their inequalities (1) use w_i = −κ). Then, using |x_i|^{A_ii−1} ≤ n^{−κ(A_ii−1)} (A_ii ≥ 1),
|RHS_i| ≤ (C_i + o(1))n^{−σ}|x_i|, so |x_i(t)| ≤ |x_i(0)|exp((C_i + o(1))n^{−σ}t) (Euler: the product). Reaching n^{−κ}
needs the stated time, which is < c n^{s̄}. ∎
Instances (`certs.py`): Theorem 4.2(ii) with κ_cert ↓ κ⁺ gives the exact coefficient (d − κ⁺)/c (only the gain-1 term
has ℓ = −σ). R2-G Ex (c) (A = [[0,2],[1,1]], d = (1, 10), c = 1, x(0) = n^{−d}): i = 2, σ = 1, s̄ = 11/10, κ = 21/20,
w = (−1, −21/20): (1) 11/10 + 2(−21/20) = −1 ≤ −1; (2) A₂₂ = 1, ℓ = −1. With b = c₊ = 1, C₂ = 1 + θ, so
T ≥ (179/20)(1 + θ)⁻¹n ln n for n ≥ n₀(θ), and letting s̄ ↓ 1, θ ↓ 0: liminf T/(n ln n) ≥ 9, which is R2-G's exact
limit. Prop 1.3 (no log) and Theorem 4.3 are the two sides: activation closure vs a self-linear row
(A_ii ≥ 1 on every term) that must cross a polynomial range at rate n^{−σ*}.

### Theorem 4.4 (a gain-1 row with |m| > 1 inside a system; Euler) — PROVED
Row i reads x_{k+1} = m_kx_k + F_k (x := x_i; F_k := the row's other terms along the path; the gain-1 coefficient and
any self-terms are in m_k).
(a) If 1 < ρ₋ ≤ |m_k| ≤ ρ₊ for k < K: ρ₋^k(|x₀| − Σ_{l<k}ρ₋^{−l−1}|F_l|) ≤ |x_k| ≤ ρ₊^k(|x₀| + Σ_{l<k}ρ₊^{−l−1}|F_l|).
(b) If m_k ≡ m, |m| = r > 1, and |F_k| ≤ φ: x_k = m^kS_k, S_k := x₀ + Σ_{l<k}m^{−l−1}F_l, and
|x_k − m^kS_∞| ≤ φ/(r − 1). Hence, for φ/(r−1) < ε₀/2: **T_i = ln(ε₀/|S_∞|)/ln r + O(1)** with the *effective seed*
S_∞ := x₀ + Σ_{l≥0}m^{−l−1}F_l; T_i = ∞ iff |S_∞| = 0 (CE-D) when φ/(r−1) < ε₀.
(c) (**½ ln n/ln r**.) Suppose ||m_k| − r| ≤ a_n + b|x_k|^q (q > 0, a_n ln n → 0), |F_k| ≤ φ_n with φ_nn^{½} → 0, and
x₀ = n^{−½}ζ_n, ζ_n ⇒ ζ, P(ζ = 0) = 0. Then for every ε ∈ (0, ε₁], ε₁ := ((r−1)/(4b))^{1/q}:
T_i(ε) = ½ ln n/ln r + O_P(1). The same holds with the cumulative drift ||m_k| − r| ≤ a_n + bΣ_{l≤k}|x_l| (R2-F Lemma E's
form, which carries the NTK drift) for ε ≤ ε₁′ := (r − 1)(1 − ρ₀⁻¹)/(8b).
*Proof.* (a) |x_{k+1}| ≥ ρ₋|x_k| − |F_k|; divide by ρ₋^{k+1} and sum (upper bound alike). (b) Direct; m^kS_∞ − x_k =
Σ_{l≥k}m^{k−l−1}F_l. (c) While |x_k| < ε ≤ ε₁: |m_k| ≥ ρ₀ := (3r + 1)/4 − a_n > 1. On {|ζ_n| ≥ δ} (probability
≥ 1 − δ′), (a) gives |x_k| ≥ ½ρ₀^k|x₀|, so T ≤ C ln n and Σ_l|F_l|/|x_l| ≤ 2φ_nρ₀/((ρ₀ − 1)|x₀|) → 0. Then
ln|x_{l+1}| − ln|x_l| = ln r + O(a_n + b|x_l|^q + |F_l|/|x_l|); the geometric growth gives Σ_{l<T}b|x_l|^q = O(1). So
ln|x_k| = ln|x₀| + k ln r + O(1) up to T, i.e. T = ln(ε/|x₀|)/ln r + O(1) = ½ ln n/ln r − ln|ζ_n|/ln r + O(1).
Cumulative drift: by induction on k, while |m_l| ≥ ρ₀ for l < k the growth (with Σ|F_l|/|x_l| ≤ ½) gives
|x_l| ≤ 2ρ₀^{l−k}|x_k| (l ≤ k), so Σ_{l≤k}|x_l| ≤ 2|x_k|/(1 − ρ₀⁻¹) ≤ 2ε/(1 − ρ₀⁻¹) and |m_k| ≥ ρ₀ again for ε ≤ ε₁′;
the drift sum Σ_{l<T}bΣ_{j≤l}|x_j| is again O(1). ∎
(c) has R2-F Thm 2.1's conclusion with forcing added; its drift hypothesis covers Lemma E's cumulative form.
**When the gain-1 loop gives ½ ln n/ln r (sufficient conditions):** unit Euler steps, r > 1 (κ* > 2 for m = 1 − κ, or
c > 0 with r = 1 + c), a CLT seed without atom at 0, and forcing below the seed (φ_n = o(n^{−½})). None can simply be
dropped: for m < −1 the ODE decays (Thm 4.1; for c > 0 the ODE gives ½ ln n/c instead); r < 1 gives no growth
(Thm 4.5); an atom at 0 makes x₀ = 0 with positive probability; forcing above the seed generally replaces n^{−½} by
the effective seed S_∞ (e.g. F ≡ n^{−f}, f < ½: T = f ln n/ln r + O(1)). They are not necessary: forcing above the
seed whose S_∞ cancels down to ≍ n^{−½} also gives ½ ln n/ln r. a_n ln n → 0 is *for convenience* (else
r_n := |m(θ₀)|).
Computed (`slaving.py`, Δx₁ = −κx₁ + x₂, Δx₂ = x₁² (x_{k+1} = x_k + Δx), x(0) = (n⁻², n⁻¹), Euler): κ = 2.5: T − ln n/ln 1.5 = 0.963,
0.927, 0.854; κ = 3: T − ln n/ln 2 = 1.034, 1.068, 1.137 at n = 10³, 10⁶, 10¹² (effective seed x₂(0)/κ ≍ n⁻¹).

### Theorem 4.5 (|m| < 1, i.e. 0 < κ < 2: the row is slaved to its forcing) — PROVED
Euler, x_{k+1} = m_kx_k + F_k with |m_k| ≤ q < 1 (any signs, any dependence on the state):
(a) |x_k| ≤ q^k|x₀| + Σ_{l<k}q^{k−1−l}|F_l| ≤ q^k|x₀| + max_{l<k}|F_l|/(1 − q);
(b) **max(|x_k|, |x_{k+1}|) ≥ |F_k|/(1 + q)** (if |x_k| < |F_k|/(1+q) then |x_{k+1}| ≥ |F_k| − q|x_k| ≥ |F_k|/(1+q)).
So **T_i ≤ 1 + inf{k : |F_k| ≥ (1+q)ε₀} and T_i ≥ inf{k : q^k|x₀| + max_{l<k}|F_l|/(1−q) ≥ ε₀}**: once its seed is
forgotten (O(ln n) steps), row i's onset is bracketed by its forcing crossing (1−q)ε₀ and (1+q)ε₀, and |x_i| ≍ |F_i|
(upper bound at every step, lower bound at one of every two consecutive steps), whatever the signs. A forcing of order 1
need not cause onset: F_k ≡ ε₀ (a saturated partner), m = −½ gives x_k → ε₀/1.5, T_i = ∞.
ODE, ẋ = −κ(t)x + F, κ ∈ [κ₋, κ₊] ⊂ (0, ∞): (a′) |x(t)| ≤ e^{−κ₋t}|x₀| + sup_{u≤t}|F(u)|/κ₋; (b′) if F ≥ 0 and
nondecreasing on [t − 1, t]: x(t) ≥ F(t−1)(1 − e^{−κ₊})/κ₊ − e^{−κ₋t}|x₀|. Sign coherence of F is *necessary* in the ODE
(F = A cos ωt gives |x| ≤ A/ω + e^{−κt}|x₀|, small for large ω) and not needed in Euler (b).
*Proof.* (a), (a′): variation of constants. (b′): x(t) = e^{−∫_{t−1}^tκ}x(t−1) + ∫_{t−1}^te^{−∫_u^tκ}F(u)du with
x(t−1) ≥ −e^{−κ₋(t−1)}|x₀| (F ≥ 0) and F(u) ≥ F(t−1). ∎
**Corollary (elimination) — sketch.** In exponent terms a slaved row satisfies v_i = R_i^F(v) (its forcing's exponent) after its
seed decays; substitute x_i ≍ |F_i| into the rows that read it. The substitution is an upper bound at every step, so
Theorem 2.1's lower bound applies to the reduced system; it is a lower bound on alternate steps (Euler), i.e. a gate of
density ½, so Theorem 3.1(b) gives the reduced system's upper bound when F_i's magnitude is certified (one dominant term
or coherent signs). Not a proof: the reduced system contains max_{l<k}|F_l| and an alternate-step lower bound, so it is
not of §0 form, and Thm 3.1(b) needs c ≥ 0 and monotone x in every row that reads x_i.
*The slaving.py system* (Δx₁ = −κx₁ + x₂, Δx₂ = x₁², x(0) = (n⁻², n⁻¹), 0 < κ < 2, q := |1 − κ|): **T ≍ n, PROVED**. x₂ is
nondecreasing. Upper bound on x₂: (a) gives x₁,k² ≤ 2q^{2k}n⁻⁴ + 2x₂,k²/(1 − q)², so x₂ ≤ z with z_{k+1} = z_k + 2z_k²/(1 − q)²,
z₀ = n⁻¹ + O(n⁻⁴): T ≥ cn. Lower bound on x₂: (b) gives x₁² ≥ x₂,k²/(1 + q)² at one of steps k, k + 1, so over two steps
x₂ gains ≥ x₂,k²/(1 + q)²: T ≤ Cn. (Upper bound precisely: X_k := x₂,k + Σ_{l≥k}2q^{2l}n⁻⁴ satisfies
X_{k+1} ≤ X_k + 2X_k²/(1 − q)², and |x₁| ≤ n⁻² + X/(1 − q) bounds T₁ too.)
Computed (`slaving.py`): T/n = 0.2505, 1.0003, 2.2502, 3.6101 for κ = 0.5, 1, 1.5, 1.9 at n = 10⁵ (κ² = 0.25, 1, 2.25,
3.61); the ODE gives 0.2504, 1.0002, 2.2501, 3.6100 and stays slaved for κ = 2.5, 3 (T/n = 6.2495, 8.9988 at n = 10⁴),
where Euler is at Θ(log n). The constant κ² (x₂ ≈ x₂²/κ² per step) is numerics only (a Tikhonov reduction, not written).

### Proposition 4.6 (κ* = 2 is undetermined) — PROVED (exact examples)
At |m| → 1 the onset depends on o(1) data the limit κ* does not carry. Euler, x₀ = n^{−d}:
(i) m = −(1 + n^{−β}), F ≡ 0: T = ⌈ln(ε₀n^d)/ln(1 + n^{−β})⌉ ~ d n^β ln n, for any β > 0;
(ii) m = −(1 − n^{−β}), F ≡ 0: T = ∞;
(iii) m = −1, F_k = (−1)^kn^{−f}: x_k = (−1)^k(x₀ − kn^{−f}), T = ⌈(ε₀ + x₀)n^f⌉ (resonance);
(iv) m = −1, F_k ≡ n^{−f}: x_k = (−1)^k(x₀ − n^{−f}/2) + n^{−f}/2, |x_k| ≤ x₀ + n^{−f}: T = ∞.
Inside the system of `slaving.py`: κ_n = 2 + n^{−½} gives T/(n^{½} ln n) = 0.684, 0.646, 0.620 and κ_n = 2 − n^{−½} gives
T/n = 3.956, 3.986, 3.996 (→ 4 = κ²) at n = 10⁴, 10⁵, 10⁶. The ODE has nothing special at κ = 2 (slaved).
(v) *Constant m = −1 inside a system* (no n-dependent multiplier, no tailored forcing; numerics, `slaving.py` and referee
`ref_kappa2.py`): κ = 2 exactly, x(0) = (n^{−g}, n⁻¹); two-point slopes of ln T over n = 10³…10⁵:

| g | Euler | ODE |
|---|---|---|
| 2 | 0.999 (T/n → 2) | 1.000 (T/n → 4) |
| ½ | 0.496 | 1.002 |
| ¼ | 0.272 | 0.529 |

So at |m| = 1 Euler and ODE differ in exponent depending on the seed. Mechanism (heuristic, not proved): at |m| = 1 the
alternating component of x₁ is not forgotten and grows at relative rate ≈ x₂/2 per step (parametric resonance), so x₁'s
seed is never slaved away.

### Proposition 4.7 (Euler against the ODE for coherent systems) — PROVED
(a) For an autonomous coherent system (constant c_im > 0), every ODE solution y and the Euler sequence x from the same
x(0) satisfy y(k) ≥ x_k, so T_ODE ≤ T_E. *Proof:* F(x) := RHS is nondecreasing in x and y is nondecreasing, so
y(k+1) − y(k) = ∫_k^{k+1}F(y) ≥ F(y(k)); induction with x_{k+1} = x_k + F(x_k) ≤ y(k) + F(y(k)). ∎
(b) **Prop 1.3 (no log) holds for unit Euler steps:** under its hypotheses (one monomial per row, c_i ≥ c₋, α > 0,
A_ij ∈ {0} ∪ [1, ∞), activation closure of I* = [N]), T_E ≤ C n^s, s = min_i d_i/α_i.
*Proof.* (1) The Euler map z ↦ z + c₋z^A is nondecreasing, so x_k ≥ z_k (Euler with c₋). (2) Z_k := τ^αz_k, τ := n^s,
solves Z_{k+1} = Z_k + hc₋Z_k^A, h := 1/τ ((Aα)_i = α_i + 1), and Z₀ ≥ a1_{I*}, so Z_k ≥ W_k, the step-h scheme from
a1_{I*}. (3) The ODE ẇ = c₋w^A, w(0) = a1_{I*}, is positive at a time U₁ before its blow-up (Prop 1.3's closure
argument); put 2L₀ := min_iw_i(U₁)^{1/α_i}. (4) Euler converges on [0, U₁]: f(w) := c₋w^A is Λ-Lipschitz on the
1-neighbourhood 𝒩 of the orbit (exponents in {0} ∪ [1, ∞)); with ω the modulus of continuity of u ↦ f(w(u)),
e_k := W_k − w(kh) obeys |e_{k+1}| ≤ (1 + hΛ)|e_k| + hω(h) while W_k ∈ 𝒩, so |e_k| ≤ ω(h)(e^{ΛU₁} − 1)/Λ → 0 and W stays
in 𝒩. Hence L_k := min_iW_{k,i}^{1/α_i} ≥ L₀ at k₁ := ⌊U₁τ⌋ for n ≥ n₀. (5) Discrete min-argument: W_{j,k} ≥ L_k^{α_j}
gives Π_jW_j^{A_ij} ≥ L_k^{α_i+1}, so L_{k+1} ≥ L_k(1 + hc₋L_k)^{1/ᾱ}, ᾱ := max α_i. While hc₋L_k ≤ 1 this gives
L_{k+1} ≥ L_k + hc₋L_k²/(2ᾱ′) (ᾱ′ := max(ᾱ, 1)), hence 1/L drops by ≥ hc₋/(4ᾱ′) per step: ≤ 4ᾱ′τ/(c₋L₀) steps. Then
L grows by 2^{1/ᾱ} per step and reaches τ·max_iε₀^{1/α_i} (where every z_i ≥ ε₀) in O(1) steps. Total ≤ C n^s. ∎
(T2a Prop A.2 proves the same with its own discrete blow-up lemma.)
(c) *Euler can sit strictly inside the window.* x_{k+1} = x_k + √x_k (σ* = 0; window [c, C log n]) from x₀ = n⁻²:
T_E = log₂ ln n + O(1) (x_{k+1} ≥ √x_k gives x_k ≥ x₀^{2^{−k}}; x_{k+1} ≤ 2√x_k gives ln(1/x_k) ≥ 2^{−k}ln(1/x₀) − 2 ln 2),
while the ODE has T = 2(√ε₀ − n⁻¹) → 2√ε₀. Computed (`sublinear.py`): T_E − log₂ ln n = 1.475, 1.153, 1.831, 1.509,
1.865 at n = 10^{10}, 10^{100}, 10^{1000}, 10^{10⁴}, 10^{10⁶}.
Sublinear terms are not needed to land inside the window (referee `ref_sqrtlog.py`): x₁′ = n⁻², x₂′ = x₁x₂,
x(0) = (1/n, 1/n), exponents in {0, 1}, σ* = 1. The ODE is explicit, x₂ = n⁻¹exp(t/n + t²/(2n²)), so
**T = n(√(1 + 2 ln(ε₀n)) − 1) ≍ n√(2 ln n)** exactly (x₁ reaches ε₀ only at ≍ n²), strictly inside [n, n ln n]. Euler:
T_E/T_ODE = 1.0013, 1.0001, 1.0000, 1.0000 at n = 10³…10⁶ (`sublinear.py`). This also bears on item 1's polylog window.

**κ* ≤ 2 inside a larger system (summary).** κ* < 2 (|m| ≤ q < 1): the row is slaved (Thm 4.5); its onset is bracketed
by its forcing crossing (1 ∓ q)ε₀, and its own seed is irrelevant after O(log n) steps. κ* = 2: undetermined
(Prop 4.6, including constant m = −1); the engine must not decide it from κ*. κ* > 2: overshoot growth from the effective seed (Thm 4.4). In the
ODE model every negative gain-1 term slaves (no threshold), so the ODE is right for κ* < 2 and wrong for κ* > 2.

## 5. What the engine can decide

Inputs per quantity i: its deficit d_i; per term the order data (A^{(m)}_{i·}, e_im) of the max-plus increment; its class
— P (aligned at the steps of a certified K_S and sign certified relative to the quantity), F (aligned, fixed but
undetermined sign), U (size bound only: unaligned / CLT-size / sign may vary) —; its gate K_S (cofinite, periodic, finite,
in law with atoms); and, for e = 0 gain-1 terms, rational bounds on the multiplier m = 1 + c.
- **Computes (exact rational LPs, verified certificates):** σ_lo = σ*_all with a primal certificate (always sound: T ≥ c n^{σ_lo},
  any signs, ODE and Euler). The P-dual y, an envelope (s̄, w) and per unsigned term a (D) λ or a (G1)/(G0) margin
  (Thm 2.2), each reported with its margin γ (n₀ ≍ exp(C/γ)); if all exist: first-onset window [n^{σ*}, n^{σ*} log n]
  with σ* = σ_lo. Log certificates (Thm 4.3, or Cor 2.2a(ii) on the P-system) give Θ(n^{σ*} log n); item 1's closure
  test (on the P-system, Cor 2.2a(i)) gives Θ(n^{σ*}). Gates: uniform density → coherent; finite → drop after sup K; static atoms →
  a finite law over exponents σ*(S) (from the regime law); cones → the exponent test of Prop 3.3.
- **Must use the Euler model** for e = 0 gain-1 terms: |m| > 1 → exponential row, T_i = ln(1/|S_∞|)/ln r + O(1) with the
  effective seed (Thm 4.4(b), constant m); when m depends on the state, only for thresholds ε ≤ ε₁ (Thm 4.4(c): the
  multiplier may fall to 1 before ε₀); |m| ≤ q < 1 → slaved, bracketed by its forcing (Thm 4.5; elimination is a
  sketch); |m| = 1 → undetermined (Prop 4.6). Otherwise, for coherent systems, ODE and Euler share the first-onset
  window (T2a Thm A, Prop 4.7, Thm 4.2(v)).
- **States as assumptions:** the ODE / Euler model's link to the network (P452 §5); the capped model for per-quantity
  onsets, with its lower half (κ₀ after onset, constant sign) for any per-quantity upper bound; existence of the
  constants c₋, c₊, a, b (never their values); "no atom at 0" of seeds and effective seeds.
- **Undetermined (reported, never filled):** ties γ = 0 between opposite-sign terms of equal order; uncertified unsigned
  terms (then the window is [n^{σ_lo}, ∞)); F-dominators of unknown sign (Thm 2.6.1 sketch); κ* = 2 (|m| → 1);
  cones straddling the path; per-quantity upper bounds with signed or gated terms; constants such as κ².

## 6. Formalisation (Lean 4 + Mathlib)

Cleanly formalisable as stated, Euler forms first (finite induction, no measure theory):
1. Certificate checkers over ℚ: primal feasibility, dual value and weak duality (§0), envelope inequalities, γ_D / γ_G1 /
   γ_G0, Theorem 4.3's conditions — decidable rational arithmetic; `certs.py` is the reference.
2. Lemma 0.1, Lemma 0.3, Theorem 2.2, Theorem 3.1(b), Theorems 4.1, 4.4(a)(b), 4.5(a)(b), Prop 4.6, Prop 4.7(a)(c) in Euler
   form. Lemmas: weighted AM–GM `Real.geom_mean_le_arith_mean_weighted` and Jensen `ConvexOn.map_sum_le` with
   `convexOn_exp` (both already used in this repository: `Proofs/Programs/OuterRate/Sampling.lean`,
   `Proofs/Compression.lean`); convexity of v ↦ log(1 + e^v) (to prove: second derivative e^v/(1 + e^v)² ≥ 0, e.g. via
   a lemma like `convexOn_of_deriv2_nonneg`: name unchecked, Mathlib is not checked out here); `Real.rpow`
   monotonicity; geometric sums.
3. ODE forms need an absolutely continuous FTC and variation of constants; for locally Lipschitz right-hand sides
   (exponents in {0} ∪ [1, ∞)) solutions are C¹ and Mathlib's Gronwall (path `Mathlib/Analysis/ODE/Gronwall.lean`
   quoted from memory, unchecked) should suffice.
   Theorem 3.1(c) needs the push-forward of 1_K dt under N; Prop 2.4(i) needs a finite-dimensional minimax / LP duality
   (only for the necessity direction; whether Mathlib has it: unchecked).
4. Prop 4.7(b) needs explicit-Euler convergence on compacts (proved in 3 lines above; not in Mathlib to my knowledge,
   unchecked).

## 7. Most valuable next result, and further findings

- **Next: the tropical path theorem.** For coherent systems, log_n x(n^s) → v(s), the least fixed point of
  v = min(0, max(−d, s + R(v))), R_i(v) := max_m(A^{(m)}_i·v − e_im), uniformly on compact s-sets away from the jumps.
  It would give a lower envelope, hence the exact (path) form of item 2(a)'s weakest condition (Prop 2.4(iii)), item 1's
  per-quantity exponents, and the log-time analogue for coupled gain-1 rows (exponents moving at rates ln r_i/ln n).
  Lemma 0.1 already proves the upper half (every envelope bounds the path).
- Found on the way: (i) the ODE model is wrong for e = 0 gain-1 terms with κ > 2 (Thm 4.1), right for κ < 2, and can
  be wrong in exponent at κ = 2 inside a system (Prop 4.6(v)); (ii) Theorem 4.3 makes the log factor certifiable and
  recovers R2-G Ex (c)'s exact constant 9; (iii) T can land strictly inside the window (Euler log log n; n√(2 ln n) with
  exponents in {0, 1}, Prop 4.7(c)); (iv) slaving is sign-free in Euler but needs coherent
  forcing in the ODE (Thm 4.5); (v) an unsigned self-term can never certify growth in the ODE, a fixed-sign forcing term
  always can (Prop 2.5).

## 8. Numerics index (all in `scripts/t2b/`, deterministic or seed 452)

| Script | Checks |
|---|---|
| `certs.py` | every rational certificate: CE-A (σ*_all = 1, σ*_P = 3, γ_D = −3), Example 2.3 (γ_D = −1 box, 9 envelope; γ_G1 = 8), Ex (c) log certificate, slaved reduction |
| `cancel_examples.py` | CE-A, ODE closed forms and Euler |
| `gain1_superlinear.py` | Theorem 4.2 (ii)–(iv), (vi) |
| `slaving.py` | Theorems 4.4, 4.5, Prop 4.6 (incl. (v), κ = 2 exactly) in the coupled system |
| `gating.py` | Theorem 3.1 (b), (c), (d), (e) |
| `sublinear.py` | Prop 4.7(c), both examples |

## Changes after the referee report (v1 kept as `T2b_v1.md`)
- §0, header: T is the first onset T_first (problem's T is the max); (S) gets T2a's two halves, lower half κ₀ with
  constant sign; per-quantity signed / gated upper bounds stated as OPEN. Lemma 0.3: scope remark (threshold κ ≤ 1,
  inequality only on the dual support).
- MUST-FIX 1: Thm 2.2's (S) sentence now assumes the lower half and is proved (capped ŷ); the referee's ẋ₁ = x₂,
  ẋ₂ = 1 example shows the lower half is necessary.
- MUST-FIX 2: Thm 2.6.1 restricted to P-dominators; F-dominators of unknown sign: OPEN, with a labelled sketch and
  the referee's crossing example.
- New Cor 2.2a: log / no-log type transfers by two-sided cooperative comparison (ODE and Euler).
- Thm 2.2: (1 − 6η); Example 2.3 also (G1)-certified (γ_G1 = 8, added to `certs.py`); n₀ ≍ exp(C/γ), margins reported
  by the engine (§5).
- §3: Thm 3.1(c) σ* = 0 lower end; (e) sliding windows of 2L, θ = p/4; per-pair zero-density sets and Prop 3.3's
  signed-state gate are unproved remarks.
- §4: Thm 4.1 scoped to the isolated row; Prop 4.6(v) adds κ = 2 with constant m inside a system (`slaving.py`);
  Thm 4.2(v) leading order only; Thm 4.3 cites T2a Thm A's hypothesis; Thm 4.4(c) covers Lemma E's cumulative drift,
  "iff" → sufficient conditions; Thm 4.5 gloss replaced by the two-sided bracket and the F ≡ ε₀, m = −½ example,
  elimination corollary labelled a sketch, the slaving.py exponent proved directly; Prop 4.7(c): "only sublinear
  self-terms" deleted, n√(2 ln n) example added (`sublinear.py`); Δ notation for the Euler system.
- CE-A Euler lag sharpened to ln n + O(1); Prop 2.5 notes the other coordinates' lower bounds; Lean names flagged
  unchecked; §5, verdict table and summary updated to match.

## Summary
1. First onset T_first ≥ c n^{σ*_all} for every sign pattern, ODE and unit Euler (Thm 2.1): σ_lo is exact.
2. PROVED: (D)/(G1)/(G0)-certified unsigned terms leave σ*, the first-onset window and its log/no-log type unchanged (Thm 2.2, Cor 2.2a).
3. (D) on the box is exactly pointwise dominance (minimax) and is necessary for one quantity; in several it is not (CE-B).
4. Without certificates σ_hi = ∞ is admissible (frozen U rows, 1-D barrier, CE-A); weakest condition and F-dominators of unknown sign OPEN.
5. Sign-free growth: dominant fixed-sign forcing (ODE, Euler); overshooting gain-1 |1 + c| > 1 (Euler only). Per-quantity bounds need (S) with a lower cap.
6. CE-A exact: T = n − (1/ε₀ + 1/3) + O(1/n), (ε₀ − 1/n)n³, ∞ for ζ = 1, 0, −1; CE-C, CE-D: path and seed cancellation.
7. Gates: uniform density, iid atoms, no-atom laws keep σ*; common gate N ≍ t^β gives σ*/β; finite K or static atoms drop the term.
8. Isolated gain-1 row: ODE, Euler agree on finite onset iff c > 0 or −2 ≤ c ≤ 0; one row ax + bx^p: log iff the gain-1 pair alone binds.
9. ½ ln n/ln r if Euler, r > 1, atomless CLT seed above the forcing (sufficient); else ln(ε/|S_∞|)/ln r, ε ≤ ε₁ when m varies.
10. κ* < 2 slaves the row (sign-free in Euler); κ* = 2 undetermined, even with constant m inside a system; Euler no-log holds.
