# Generic dichotomy, round 2: plan (lead)

Inputs: `../generic_dichotomy/` (RESULT, FRAMEWORK, W1–W10) and `results/audits/dichotomy_referee.md` (wins where it
differs). Premise texts: `git show origin/master:tensor_engine/assumptions.py` (and `onset.py` for TRAINED_ALIGNMENT).

## 0. Lead's reading

Two tools exist and neither covers the release models (SwiGLU + softmax attention + CE + AdamW on every parameter):
- **Carriers (Thm A/B):** any Borel φ, nested outer kernels; needs linear-growth shifts and one fresh coordinate per
  c-scale. Fails at O2 (product-growth shifts: the gate's Ż term γ·SiLU(a)·b) and O1 (one coordinate, two c-scales).
- **D4 (Cluckers–Miller, W7):** any structure, moving directions included; needs a globally subanalytic integrand and
  a single Gaussian integral. Fails at exp-type φ (SiLU, GELU, softmax, CE) and at nested outer kernels.

Lead's leads, to be proved or refuted by workers (not claims):
1. **O2 by exact integration of the hidden chaos.** At θ₁ (SGD, B = 1) the gate argument is
   a − κ̃M(a)b(pζ + γS(a)b) with (b, ζ) hidden: given a it is a + X, X a variance-gamma variable (U = b² ~ χ²₁,
   X | U ~ N(μU, σ²U)), density (1/(π|σ|))e^{μx/σ²}K₀(|x|√(μ²+σ²)/σ²), σ = κ̃pM, μ = −κ̃γMS. Its continuation in
   (λ, r) = (κ̃p, γ/p) seems dominated uniformly in a for r₀ ≠ 0, using Re(w/(√(1+z²)+z)) > 0 (z = rS, w = 1/(λM)),
   where the crude sector bound loses −(Im ε₁ − Im ε₂)²z²w². For B ≥ 2 the c-dependence may factor as y-independent
   analytic matrices around a c-free core (a "congruence" structure).
2. **Adam kernels are not moving directions by themselves.** Q₀ is homogeneous of degree 0, so a frozen v₀ factors out
   of the top matrix's history (sign(v₀) only); Re(Σ b_l χ_l² F_l²) > 0 for χ near real nonzero keeps Q₀ holomorphic and
   bounded. Moving directions survive for sign / Lion kinks, B ≥ 2 sums inside a slot, and SGD-trained v.
3. **D4 + induction covers every single-level semialgebraic program** (SGD / Muon; Adam / sign / Lion on vector
   parameters and input layers; relu, ReGLU, norms) at any k, B: the coefficients are restricted-analytic on compact
   boxes of the previous good set. This already closes the relu-family O1 cells; needs the CM11 verbatim checks.
4. **Countable unions:** "for a.e. c, N_k,B ≠ 0 for every k and B" is free from the fixed-(k, B) dichotomy; the B → ∞
   limit is what uniformity needs.
5. **Separate analyticity suffices for one scalar's dichotomy** (Fubini on boxes), but does not propagate through the
   recursion; analyticity does.

## 1. Work split (10 Sonnet workers)

| W | Target | Route | File |
|---|---|---|---|
| A1 | O2 (priority 1) | exact integration of hidden quadratic chaos (lead 1); B ≥ 2; θ₂; trained gains | A1_o2_exact.md |
| A2 | O2, independent | generalised Lemma A (non-Gaussian chains), model problem K(α,β) proof or counterexample, slicing | A2_o2_independent.md |
| B1 | O1 (priority 2) | homogeneity + carriers for outer kernels: top matrix, readout / vector Adam, input layer k ≥ 2, (η_U, η_b), transformer Adam L2 | B1_o1_kernels.md |
| B2 | O1, independent | D4 + induction for single-level semialgebraic programs; nested kernels; hybrid with carriers | B2_o1_tame.md |
| L | target 4 + literature | CM11 five items verbatim; Cor A constant; separate analyticity (Siciak, Jarnicki–Pflug, Bochnak–Siciak); Pfaffian / ℝ_an,exp integration | L_literature.md |
| E1 | 3(a) | carrier-declaration rule (c-free Borel slope), re-derive M1(e), M3a; backward-pivot ND | E1_typing.md |
| E2 | 3(b) + 3(d) draft | certification at c₀; premise table | E2_certificate.md |
| E3 | 3(c) | uniformity in B, P, uses; depth / batch sums; countable unions | E3_axes.md |
| R1 | adversarial referee | break every PROVED claim of wave 1 | R1_referee.md |
| R2 | cold referee | RESULT.md only, no reasoning seen | R2_cold.md |

Hard targets O2 and O1 have two independent attempts (A1/A2, B1/B2); A2 and B2 do not see the lead's leads 1–2.

## 2. Status log
- 2026-12-10: wave 1 (A1, A2, B1, B2, L, E1, E2, E3) dispatched.
- Wave 1 returned (A1, A2, B1, B2, L, E1, E2, E3). R1 adversarial referee: X1 (release gate = P ≥ 2 positions, tilt,
  joint reads: neither O2 proof covers it), X4 (B1 AdamW headline overclaims), X5 (E1 checker rejects B1 cells), X6 (B2
  softmax claim needs d_head ∝ n). Send-backs: A1, A2 (must-fix + joint-read crux, independent), B1 (must-fix + token-sum
  slots a2), E1 (NA-K, add K0/ROT/Q rules). Label-only fixes for B2, L, E2, E3 folded by the lead into RESULT.md.
- Round 2b returned (A1 J1/J2/J3, A2 Ex 4 + sector-strip sketch, B1 Rule HOM + a2 reduction, E1 S6). R1 pass 2: J1, J3, J2,
  Ex 4 CORRECT; HOM transposed, B1 3.8, A2 sector-strip rule CONDITIONAL; lead deleted E1 S6 ROT's homogeneity clause and an A1 duplicate.
- R2 cold referee (R2_cold.md): 16 must-fix, applied in RESULT.md except item 8 (rejected: Adam on n×n top matrix is outside D4) and
  item 15 (answered: Thm S rests on proved round-1 Thm A/Cor A′; Γ is identification-only, stated in §1). RESULT.md final.
