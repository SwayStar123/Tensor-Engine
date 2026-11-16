# P78 referee: cross-member correlation ρ of the routed product dw·dv

Inputs: `origin/pro-answers` `pro_prompts/P78_routed_product_cross_member_correlation.md`, `pro_answers/p78.txt`.
Scripts: `referee/p78/` on `cl-referee-p78`. `sim.py` is the prompt's exact model: torch float64, held selection, one
sign step on every parameter. η → 0 is computed exactly by `jvp` (X/η² → ṡ·v̇). ρ is a ratio of expectations
pooled over seeds, never a mean of per-seed ratios. `c30.py` is a Monte Carlo of the answer's eq. (30).

All the answer's checkable formulas hold, and its two qualitative many-expert claims match simulation. It never
evaluates c, so it gives no number to set against the fitted 1/16. It also dodges two of the questions asked: the (A)
classification and B3.

The referee's evaluation of (30) adds three findings:
- **c comes entirely from the loss Hessian.** Source 2 is the only one.
- **c is linear in the expert width F.** c ≈ c₁F.
- **The fitted 1/16 is outside the derivation's regime.** It was fitted at D = 2 < V, where the stream carries ρ.

## Table

| claim | label given | verdict | evidence |
|---|---|---|---|
| §1 φ = exp(exp z) breaks finiteness of the moments | proved | CORRECT | Gaussian integral of exp(2e^{r x}) diverges. Not an engine primitive. |
| §1 (1): 0 < φ' ≤ ½, \|φ''\| ≤ ¾, \|φ'''\| ≤ 13/8, \|φ⁗\| ≤ 87/16; silu bounds | proved | CORRECT (loose) | Grid maxima: φ' 0.319, φ'' 0.075, φ''' 0.048, φ⁗ 0.040; silu' 1.100, silu'' 0.5, silu''' 0.31, silu⁗ 0.5 (`check_misc.py`). |
| §2 (2)–(7) gradients; (8)–(11) Taylor coefficients; (12) ρ₀ = N₀/M₀, ρ₁ | proved | CORRECT | Re-derived. jvp (η → 0) and η = 10⁻⁴ agree on identical seeds (`sim.py`). |
| §2.2 (13)–(14) the explicit remainder constant H_* | proved | UNVERIFIED | Constants (7R⁷, 33R⁹, 332R¹⁵, 137873) not re-derived. Cosmetic: no engine use. |
| §3 (15) exact conditional formula: signs depend on B only via WB; cross = dw_e dw_f⟨m_e, m_f⟩ | proved | CORRECT (one wording slip) | Resampling B's off-row-space part leaves every sign entering X unchanged, 4000/4000 (raw and normalised). W's own sign does change (∇_W reads out_p), but W never enters X: "every relevant sign" must exclude W. Conditional cross mean −38396 ± 1035 vs (15) −38493 (raw); −18362 ± 386 vs −18596 (norm) (`check_15.py`). |
| §4.1 (16) stream / parameter split is not additive | proved | CORRECT | Algebra. |
| §4.2 (17) E_B⟨g_p, v_pe⟩ = s τ² E tr H_p ≥ 0 | proved | CORRECT | Stein identity re-derived (∂g_p/∂v_pe = s H_p, Cov v = τ²I). |
| §4.2 (18) bound VDσ_W²/(2P), ‖Cov‖ ≤ ½ | proved | CORRECT | W is independent of s and τ. |
| §4.2 (19) P = 1, V = 2, E frozen ⇒ ρ₀ = 0 at every finite size | proved | CORRECT | Reflection re-derived. Used as the calibrated null: 20 replications of 500 seeds, z ∈ [−1.6, 2.6] (raw), [−1.2, 2.1] (RB) (`check_b1.py null`). |
| §4.3 (20)–(21) E[r_e \| e ∈ S_p, x] = σ_r m_{N,k} x/\|x\| | proved | CORRECT | Quadrature vs MC: 0.4642/0.4635, 0.7965/0.7956, 0.5321/0.5324; off-axis ≤ 0.003 (`check_topk.py`). |
| §4.4 (22) arcsine law; "no universal classification" of sources (A) | proved / — | **GAP** | (22) is standard. The classification is answerable in B1 (R1 below): the answer refused it. |
| §5 (29)–(30) ρ₀ = c/D + o(1/D), c the Gaussian integral (30) (D → ∞, V, F, P, k fixed) | proved | CORRECT | V = 4, P = 4, k = 2, κ = ½, F = 4: (30) gives c = 0.075 ± 0.005. Simulated D·ρ₀ (RB estimator) = 0.095 ± 0.056 / 0.067 ± 0.042 at D = 16 / 64 (raw); frozen 0.070 / 0.064; normalised 0.081 / 0.103. D = 256: 0.099 ± 0.036 (raw), 0.098 ± 0.036 (frozen), 0.071 ± 0.034 (normalised). All within 1σ of c, so a ≳ 50% discrepancy would be visible. |
| §5.1 (34) uniform sign-projection LLN, M_D halfspace count | proved | CORRECT | Cover's count, symmetrisation, Jensen re-derived. |
| §5.1 (35) Gram errors V(V+1)/D, V(V−1)/D | proved | CORRECT | Re-derived. |
| §5.1 (36) moment envelopes | proved | UNVERIFIED | Not re-derived. Only uniform integrability rests on them. |
| §5.2 frozen and normalised: the same c | proved | CORRECT | Stream terms are O(D^{-1/2}) relative. The simulation agrees within error (row above). |
| §5.2 (38) E(√D/\|e\|)^{2m} ≤ 2^m for D ≥ 4m | proved | CORRECT | Inverse χ² moments. |
| §5.3 (39) P = 1, F = 1 ⇒ c = 0 | proved | CORRECT | (30) MC: 0.002 ± 0.003 (V = 2), 0.005 ± 0.005 (V = 4). |
| §5.3 "c is neither universal nor necessarily nonzero" | proved | CORRECT | (30) varies with V, P, F, k (R2). |
| §6.1 (40)–(42) aggregate is exactly Gaussian given R, G, U; Σ_X limit | proved | CORRECT (sketch for the mask LLN) | Linear in B. |
| §6.2–6.3 hard / correctly-predicted token rule, interpolation ⇒ Σ_X ≻ 0, analytic-zero signs; (47) ρ_∞ ∈ [0, 1] | proved | UNVERIFIED | Plausible: the tanh odd coefficients are nonzero, and so are the even coefficients of ψ − z/2. Not checked line by line. The qualitative content is confirmed next row. |
| §6 / §8 trained raw stream: ρ_∞ ≥ 0, can be > 0; frozen: ρ₀ → 0 | proved | CORRECT (numerically) | D = 2, P = 4, V = 4, F = 2, κ = ½ (`check_b2.py`). Raw: ρ₀ = 0.047 ± 0.006 / 0.045 ± 0.003 / 0.036 ± 0.001 at k = 8 / 32 / 128, so ρ(k−1) = 0.33 / 1.40 / 4.54. Frozen: −0.006 ± 0.008 / 0.002 ± 0.002 / 0.0000 ± 0.0004, so ρ(k−1) ≈ 0. |
| §6.4 (48)–(53) rate via sign-stability modulus β_N | proved | UNVERIFIED | Not a rate: β_N is undetermined, as the answer itself says. |
| §7 (54)–(57) D = P = F = 1, V = 2, κ = 1: ρ₀ → r* = 𝒜/ℬ ∈ (0, 1) | proved | CORRECT | Q = 𝒪 + j𝒞 and the b-reflection re-derived. r* = 0.0221 ± 0.0002 by MC of (56). Simulation: ρ₀ = 0.0405 / 0.0296 / 0.0277 / 0.0259 / 0.0242 (± 0.0006) at k = 8 / 32 / 128 / 512 / 2048. A k^{-1/2} extrapolation gives 0.0225 (`check_s7.py`). |
| §7.1 (58), E\|ψ(gx)\| = \|x\|/√(2π), φ'(z) > φ'(−z) for z > 0 | proved | CORRECT | Re-derived. t² log(1 + 1/t) − log(1 + t) has derivative 2t log(1 + 1/t) − 1 > 0. |
| §7.2 (59)–(61) explicit k^{-1/2} bound | proved | UNVERIFIED | Constants not re-derived. Its event probability p is right. |
| §7 ρ₁ = 0 (evenness in η) | proved | CORRECT | The fair label sign flips every H, mapping η ↦ −η. |
| Divergence: ρ₀(k − 1) → ∞ | proved | CORRECT | Above: 49 at k = 2048. It also occurs at D = 2, P = 4, V = 4 (4.5 at k = 128). |
| §8 (62)–(65) frozen-E bound O((PDκ/k)^{1/4}) via leverage/TV | proved | UNVERIFIED (as a bound) | It is an upper bound only. Measured frozen ρ₀ is already ~0 at k = 32 (row above). The real leading order is not given (Q4). |
| §9 (66) the normalised embedding's signs are radius-free; (70) A(r) = A₀ + A₁/r + A₂/r² exactly | proved | CORRECT | Signs identical over λ = 1 … 1/16. Quadratic fit in 1/r has residual 1.4·10⁻¹⁴ at scale 57 (`check_misc.py`). |
| §9 (72) E‖A‖² = ∞ for D = 2, 3, 4 (exact normalisation, no ε) | proved | CORRECT | ∫ r^{D−5} dr diverges at 0. Engine-irrelevant: the executed RMS norm has an ε. |
| §9.3–9.4 (73)–(90) the η², η³, η⁴log orders and the constants | proved | UNVERIFIED (orders CORRECT) | The orders follow from (68) + (70). The 10⁹ constants were not checked. |
| §9.5 (92) normalised D = 2, 3, 4: ρ₀ → 0 in k | proved | CORRECT (logic) | The leading angular term is linear in B_e, hence odd. |
| §10 B3 "no k → ∞ limit, a finite family" | — | **GAP** | True but evasive. The intended question, the law over admissible k, has an answer in the B1 regime (R3). |
| §10 (96)–(97) 1 + (k−1)ρ = E\|ΣX\|²/EΣ\|X\|² ∈ [0, k] | proved | CORRECT | Algebra. |
| §11 the table is outside B1 (D ≤ 32 < V = 64); η = 0.1 not small; mean-of-ratios ≠ ratio of means | argued | CORRECT | The prompt's own model re-run (`check_table.py`, 64 seeds, RMS stream) shows η = 0.1 and η → 0 differ by up to 60×, e.g. D = 32, k = 8: 0.0003 ± 0.002 vs 0.0188 ± 0.0016. The engine test (`tests/test_routing.py::_product_counts`) averages per-seed log-counts. The prompt's model also differs from the executed one: uniform η vs the engine's per-group μP lrs, Adam ε, a trained norm gain. So the table checks neither this answer nor its own question. |
| Overall: no numerical value of c, no comparison with 1/16 | — | **GAP** | Filled by the referee (below). |

No WRONG items.

## GAP repairs (referee-derived, numerically checked)

**R1. Sources (A) in the wide stream (B1).** The answer refused to classify the sources. They do classify in B1:
- **Source 2 (the loss Hessian) carries all of c: O(1/D).** If δ_p is independent of the M's, M_e ↦ −M_e flips m_e,
  τ_e, C^r_e, C^G_e and C^U_e. Hence d_e and β_e both flip, and d_e M_e β_e is odd in M_e while d_f M_f β_f is
  unchanged, so the cross term of (30) is 0. This is the same reflection as (19). Numerically, (30) with the experts'
  term dropped from the logits gives 0.003 ± 0.004, against 0.075 ± 0.005 with it.
- **Source 4 (signs summed over shared positions) vanishes by symmetry without source 2.** It changes c's value
  only through 2.
- **Source 3 (top-k) is a modulation, not a separate O(1/D) term.** κ = 1 gives 0.069 ± 0.007 against
  0.075 ± 0.005 at κ = ½.
- **Source 1 (the shared stream) is O(D^{-3/2}) in B1** (§5.2). It is the dominant source at fixed D with many
  members (B2: ρ_∞ > 0 only with a trained stream).
- **None of the sources is O(1/P).** P cancels from every sign, and c grows with P: 0.021 / 0.054 / 0.075 / 0.114 /
  0.157 at P = 1 / 2 / 4 / 8 / 16.
- **None is O(1/F).** c grows linearly with F (R2).

**R2. c's structure.** By (30) Monte Carlo at V = 4, P = 4, k = 2, κ = ½, c = 0.010 / 0.031 / 0.075 / 0.171 / 0.33 /
0.74 / 1.40 at F = 1 / 2 / 4 / 8 / 16 / 32 / 64, so c ≈ c₁F with c₁ ≈ 0.022.
- **Mechanism.** Σ_h M_{aeh}β_{eh} is coherent along δ_p, of size √F. By (17), the Hessian makes sign τ_e biased
  positive for every member, so c ≈ F × (sign bias)².
- **c in V.** c = 0.003 / 0.077 / 0.13 / 0.20 / 0.23 at V = 2 / 4 / 8 / 16 / 32. It is near zero at V = 2: δ's
  direction is then fixed and only its magnitude couples. Unproven.
- **c in k.** c = 0.075 / 0.063 / 0.042 at k = 2 / 4 / 8.
- **F ∝ D leaves B1.** The simulation with F = D gives ρ₀ = 0.045 / 0.043 / 0.036 / 0.035 / 0.029 at
  D = 8 / 16 / 32 / 64 / 128, so D·ρ₀ rises (0.36 to 3.6). Under μP's F ∝ D, ρ is not c/D. Its law is open (Q2).

**R3. B3 (F = F₀k₀/k) in the B1 regime.** From R2, ρ(k−1) ≈ c(k, F₀k₀/k)(k−1)/D. With F₀k₀ = 32 (V = 4, P = 4,
κ = ½), c(k−1) = 0.33 / 0.42 / 0.31 / 0.18 / 0.056 at k = 2 / 4 / 8 / 16 / 32. Along granularity the count stays
1 + O(1/D) and tends to 1: the uncorrelated (√k) reading is right, and the aligned gain k over-reads.

## The value of c

The engine's law is count = 1 + c k/D, i.e. ρ ≈ c/D, with c ≈ 1/16 fitted at D = 2. The derivation replaces it as
follows:
- **Wide stream, D ≫ V, F and k fixed.** ρ₀ = c(k, P, F, V, κ, φ)/D + O(D^{-3/2}), with c given by eq. (30).
  c ≈ c₁(k, P, V, κ, φ)·F; it is 0 at P = F = 1 and ≈ 0 at V = 2. At the referee's operating point (V = 4, P = 4,
  k = 2, κ = ½, F = 4), (30) gives c = 0.075 ± 0.005 and the simulation gives 0.099 ± 0.036 (raw, D = 256) and 0.067 ± 0.042
  (D = 64). 1/16 = 0.0625 is in range, but only by coincidence: c changes
  20-fold over F = 1–16 alone.
- **Fixed D, many members.** With a trained stream ρ₀ → ρ_∞ > 0, so the count is Θ(k): 0.036 at D = 2, P = V = 4,
  F = 2, and r* = 0.022 in §7. With the stream frozen, ρ₀ → 0 and the count stays 1.
- **The executed table (D ≤ 32 < V = 64, η = 0.1)** is in neither regime. There the stream term dominates (frozen:
  ρ ≈ 0, findings 2026-11-15), and η = 0.1 is far from η → 0.

So no single c exists. The fitted 1/16 has no derivation; it was a slope at D = 2 in the stream-dominated, finite-η
regime.

## Engine change

No rule reads c (`route.PRODUCT = Sum(DA_DB, GAIN)` keeps gain k), so the change is to the statement, the docs and a
test. No coefficient moves.
1. **`tensor_engine/primitives/route.py` `ALIGNED_ROUTED_PRODUCT`, l. 258–264.** Delete "The count's law 1 + c k / D
   … c ~ 1/16 fitted, pending derivation …". State instead:
   - ρ is derived (P78);
   - wide stream: ρ = c/D, with c the Gaussian integral of P78 (30) (∝ F, from the loss Hessian alone, 0 at
     P = F = 1);
   - fixed width, many members: ρ → ρ_∞, positive with a trained stream upstream of both scores and values (the
     aligned gain k is attained in exponent), 0 with that stream frozen;
   - along granularity (F k fixed) the count stays 1 + O(1/D);
   - with F ∝ D the law is open.

   The gain k stays: it is attained where a trained stream feeds both scores and values (B2), and an upper bound
   elsewhere.
2. **`tests/test_routing.py::test_aligned_routed_product_is_stated_where_the_product_is_read`.** Replace
   `assert "fitted, pending derivation" in …statement` with `assert "fitted" not in …statement`.
3. **A slow regression test.** Port `referee/p78/check_s7.py`: the §7 example's ρ₀(k) → r* = 𝒜/ℬ, with r* computed by
   quadrature of (56) (two 1-D integrals per x; replace the MC). It witnesses that gain k is attainable and pins
   divergence. Also port `check_b2.py` frozen vs trained (ρ_∞ > 0 vs ≈ 0) as the structural condition.
4. **Docs.** Rewrite the ρ bullet in `docs/findings.md` l. 344–346. Add a findings_log entry: c is Hessian-driven
   and ∝ F, not c/D for F ∝ D, the 1/16 is retracted. Update `docs/todo.md` l. 233–236 ("ρ is not derived").
5. **The #252 row.** findings 2026-11-15, the training-reading routed change along g (−0.46 vs recorded −0.32,
   "weights' term below its aligned reading, alignment unattained on random labels"). (17) shows the init alignment is
   not zero: E⟨g, v_e⟩ = s τ² E tr H ≥ 0, the same Hessian source as c. Its size relative to the fluctuation is
   O(1), not growing with D or k, so "aligned" is unattained in level but not absent. The measured
   ⟨ĝ, v_e⟩²/(\|v_e\|²/D) = 1.0 is consistent with a small (17) mean. No change to the row's explanation.

## Lean candidates (each tied to shipped code)

1. `routed_count_bounds` (96)–(97): 1 + (k−1)ρ = E‖Σ_e X_e‖²/EΣ‖X_e‖² ∈ [0, k]. It is the theorem behind "gain k is an
   upper bound" in `ALIGNED_ROUTED_PRODUCT` / `route.PRODUCT`.
2. `reflection_odd_cross_zero`: if a law is invariant under an involution with X_e odd and X_f even, then
   E⟨X_e, X_f⟩ = 0. This gives (19), (39), the frozen-stream ρ → 0 mechanism, and R1's "c only from the Hessian". A
   finite-dimensional measure lemma.
3. `sqrt_softplus_deriv_asymm`: φ'(z) > φ'(−z) for z > 0, φ = √softplus (the executed score). It makes r* > 0 in the
   attainment witness. Elementary real analysis.
4. `stein_alignment_mean` (17): v ~ N(0, τ²I), g C¹ with polynomial growth ⇒ E⟨g(v), v⟩ = τ² E tr Dg(v). It is the
   source of c and of the #252 row's init alignment. Needs Gaussian IBP in Mathlib (moderate).

## Follow-up prompts for gpt-6-pro (send in this order; no overlap)

Each prompt below is self-contained.

**Q1 (c's reduction).**

> **Setting.** Positions p = 1..P carry i.i.d. uniform tokens t_p ∈ {1..V} and i.i.d. uniform labels c_p. For
> members e = 1..N (N = k/κ), take independent arrays:
> - z_{ev}, q_{ehv}, u_{ehv} ~ N(0, 1), h = 1..F;
> - b_{av} ~ N(0, 1);
> - M_{aeh} ~ N(0, 1/F).
>
> Let I_pe be the top-k indicator of z_{e,t_p} over e. Let a_peh = silu(q_{eh t_p}) u_{eh t_p} and
> s_pe = φ(z_{e t_p}), with φ = √softplus. The logits are ℓ_p = b_{:,t_p} + Σ_e I_pe s_pe M_e a_pe, and
> δ_p = softmax(ℓ_p) − e_{c_p}. Put m_pe = M_eᵀδ_p and τ_pe = ⟨a_pe, m_pe⟩, and group by token:
> - C^r_{ev} = Σ_{p: t_p = v} I φ'(z) τ;
> - C^G_{ehv} = Σ_{p: t_p = v} I s m silu'(q) u;
> - C^U_{ehv} = Σ_{p: t_p = v} I s m silu(q).
>
> For C ∈ R^V put T_p(C) = √(2/π) C_{t_p}/‖C‖. Then d_pe = −φ'(z)T_p(C^r_e) and
> β_peh = −silu'(q)u T_p(C^G_eh) − silu(q)T_p(C^U_eh). Define
> c = F·E Σ_p Σ_{e≠f∈S_p} d_pe d_pf ⟨M_eβ_pe, M_fβ_pf⟩ / ((k − 1)·E Σ_p Σ_{e∈S_p} d_pe²‖β_pe‖²).
>
> **Prove or refute, with explicit constants:**
> 1. c = 0 if ℓ_p omits the members' term.
> 2. c ≥ 0.
> 3. c = c₁F + O(1) as F → ∞, with c₁ a finite-dimensional (≤ V + O(P)) Gaussian integral computable by
>    quadrature. Give it.
> 4. c = 0 (or its leading order) at V = 2.
>
> Monte Carlo values for the check: c ≈ 0.010 / 0.031 / 0.075 / 0.17 / 0.33 / 0.74 / 1.40 at F = 1 / 2 / 4 / 8 / 16 /
> 32 / 64 (V = 4, P = 4, k = 2, κ = ½). c = 0.003 at V = 2.

**Q2 (joint width limit; depends on Q1's reduction).**

> **Setting.** The same one-step model in its original form:
> - stream x_p = E[:, t_p], E ∈ R^{D×V} with N(0, 1) entries; router rows N(0, 1/D); G_e, U_e ∈ R^{F×D} with
>   N(0, 1/D) entries; B_e ∈ R^{D×F} with N(0, 1/F) entries; readout W ∈ R^{V×D} with N(0, 1/D) entries;
> - y_p = Σ_{e ∈ top-k} φ(⟨r_e, x_p⟩) B_e(silu(G_e x_p) ⊙ U_e x_p);
> - loss (1/P)Σ_p CE(W(x_p + y_p), c_p);
> - one step θ ← θ − η sign ∇L on all parameters, selection held, η → 0;
> - ρ the ratio of expectations of cross to (k − 1)× diagonal inner products of X_pe = Δφ_pe·Δv_pe.
>
> **Derive lim ρ** as D, F → ∞ with F/D = γ fixed:
> - (i) at V fixed;
> - (ii) at V/D = ν fixed, including ν ≥ 1, where W's row space is all of R^D.
>
> Simulated values for the check (V = 4, P = 4, k = 2, κ = ½, F = D): ρ = 0.045 / 0.043 / 0.036 / 0.035 / 0.029 at
> D = 8 / 16 / 32 / 64 / 128.

**Q3 (per-group learning rates; depends on Q2).**

> Repeat Q2's model, but give each parameter group its own step η_θ = η·D^{a_θ}F^{b_θ}, μP's exponents for Adam's first
> step:
> - embedding 1;
> - router, G and U 1/D;
> - B 1/F;
> - readout 1/D.
>
> Give lim ρ in the joint limit and its first correction in η. Is ρ still a ratio independent of η as η → 0? Which
> group's update carries the cross term?

**Q4 (frozen-stream many-member rate; independent).**

> In Q2's model at fixed D, F, P, V, with E frozen and N = k/κ → ∞, the reflection B_e ↦ −B_e makes each member's
> first-order product odd given the loss gradients, so ρ₀(k) → 0.
>
> **Give the exact leading order of ρ₀(k) and of ρ₀(k)(k − 1).** The logits grow like √k, so the softmax saturates.
> Say whether near-tie tokens dominate.
>
> Simulated values for the check (D = 2, P = V = 4, F = 2, κ = ½): ρ₀ = −0.006 ± 0.008 / 0.002 ± 0.002 /
> 0.0000 ± 0.0004 at k = 8 / 32 / 128.
