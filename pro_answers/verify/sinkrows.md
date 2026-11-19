# Referee: `sinkrows-fable.txt` (`SINKHORN_ROW_SENSITIVITY`, executed Sinkhorn)

This was read-only on master 9ca8e43e5. No pytest, lake, lean, builds or derivations were run.

The scripts are in `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_sinkrows/`:
- `core.py` is my own mpmath port of `torch_ops.sinkhorn`, with an exact forward-mode Jacobian (checked against a finite difference to 15 digits) and the answer's S2 constants.
- `n2.py` re-runs the n = 2 counterexample.
- `stress.py` runs the stress tests.
- `misc.py` checks the λ identities, Z = 0, the potentials and the readout.

## Re-derivation

**Lemma N is correct.** For the row step, u′ˣ = Quʸ + θ(uˣ − Quʸ) with θ ≤ η.
- Hopf gives osc(Quʸ) ≤ κ o.
- |uˣ_i − (Quʸ)_i| ≤ γ.
- So o′ ≤ κo + 2ηγ and γ′ ≤ o + ηγ.

**The constants are correct.** With N = [[κ, 2η], [1, η]]:
- The left Perron vector is (1, c′), with c′ = λ − κ and λc′ = η(2 + c′).
- λ < 1 ⇔ d₀ > 0.
- (I − N)⁻¹(2b, b) = (2b, (3 − κ)b)/d₀.
- η ≤ c′ and χ ≤ c′.
- λ² ≤ κ² + 4η + 2η².

These were also checked on a 350-point (κ, η) grid: 0 failures.

**The rest of the chain is correct:** Lemma V (segment average), Lemma U, Lemma G (mixture covariance with an atom of weight ≤ η, Popoviciu), the readout dr_i = (r_i + ε)eˣ, (I1), (I2), Lemma W, and the T4 projection inequality. The exact form of the last is ‖(I−P)D‖² = (‖ρ‖² + ‖c‖²)/n − S²/n².

**The ε = 0 closed form is correct.** It is the algebra of S2 at η = 0, b = 2, D₀ ≤ 2κω. The premise has slack: measured osc(x₁) ≤ 0.09·2κω.

**One hypothesis is not checked:** the answer's self-contained floor h on the segments. The trajectory floor was never violated. The repo's `executed_interval` + `interval_convex` cover the segments for ε > 0, so the formal route should use `sinkFloor`.

## Numerics (exact forward mode, 400 digits)

**The n = 2 counterexample is confirmed, with a correction.**
- At Z = [[.7, −.4], [−.1, .5]], ε = 0 (Δ = 1.7), the increments of ‖∂r₁/∂Z‖ / κ^(2(K−1)) are 0.1751071, 0.17510746, 0.175107476, … and reach 0.175107476823936.
- They are constant to 13–15 digits only from K ≈ 9. At K = 4..8 they vary at 1e-7 relative, so "constant to 13 digits for K = 4..12" is overstated.
- The conclusion stands: the shape is a + bK, and the rate κ² is attained.
- R0's bound/true ratio settles at 133.

**Stress tests, 545 draws.** The grid was n = 2..8; logit std 0.0057 (V4.1 init), 0.05, 0.3, 1, 2; ε ∈ {0, 5e-8 = 1e-6/20 (V4.1), 1e-6, 1e-4, 1e-2}; K = 1..20.
- 30 draws were skipped because λ ≥ 1 or the floor premise failed.
- There were no violations of R, R0, C or M, and no trajectory-floor violation.
- Worst true/bound ratios: R 0.23, R0 0.23, C 0.086, M 0.250.
- A first M "violation" at 200 digits was the precision floor: the true value is 1e-217, and the ratio is 7e-4 at 400 and 600 digits.
- V_m(Δ_m) ≤ 𝔇_m and osc log(r + ε) ≤ 𝔇_(2K−2) both held. They are tight at n = 2 (1 − 2e-13).
- At V4.1 init, λ² ≈ κ² (1e-5..8e-5). The true per-round rate is κ²/3..κ²/8 for n ≥ 3, so the bound is sharp only at n = 2, as the answer says.

**New finding: the answer cites the wrong evidence for "rate tanh² is false for ε > 0".**
- At Z = 0 the row-sum gradient is **identically 0** for every ε and K. The zero-row-sum subspace is invariant under both linearised steps at a constant matrix.
- So the referee's "rate ε at Z = 0" datum is the column channel (T2), not T3.
- The claim itself is still true. At logit std 0.0057, n = 2, the measured rate is 1.3e-4 against κ² = 5e-6 (ε = 1e-4), and 1.05e-2 against κ² = 3e-7 (ε = 1e-2).
- The row rate is ≈ κ² + ε, not +2ε. "At κ = 0 the true rate is ε" is vacuous for rows.

## Lean

All 25 cited declarations exist with the stated meaning; none of the 6 proposed new names exists. The answer's diagnosis of the vacuous rate is right in direction but incomplete, and it misattributes the ^5.

**The square is lost.** `sweep_contract` (Contraction:46) contracts the combined `OscLe` over x ⊕ y once per round, at q = 1 − (h/(h+ε))²(1−τ). That is ≈ τ = tanh H per round, not τ².

**The interpolation costs a further square root and the shift to H + 1.** The Taylor/Landau step (`column_sensitivity_taylor`) gives √q, which `Main` relaxes to 1 − δ(ε, H+1)/2. The H + 1 comes from the segment Z + tE.

**The ^5 is not from the interpolation.** It is `sinkGap_ge`'s ε-uniform bound for ε ≤ 1/2:
- floor ≥ 1/(2R(R+2)), so floor/(floor+ε) ≥ (R+1)⁻²;
- that ratio is squared;
- the result is multiplied by 1 − τ = 2/(R+1).

**`halfstep_two_var` is plausible as the next lemma.** `sweep_hasDerivAt` already exposes the row/col block form with weights α, β, and `BlockOsc.block_jacobian_osc` is its one-variable sibling. Lemma G needs a covariance (bilinear) bound; `LogSumExp` has only `variance_le_osc_sq`, so add one Cauchy–Schwarz step.

**The size estimate is optimistic.** 1500–2200 lines is likely an under-estimate by about 1.5×: the existing column route is 5547 lines. ε = 0 alone at about 600 lines is plausible, because `sinkhorn_eq_scaled` and `pot_hasDerivAt` hold at ε ≥ 0 and no floor is needed.

## Statement quality

**The proposed claim does not state what the shipped engine reads.**
- `Sinkhorn.copy_backward` today has no row-sum term. Its source-constant term goes through the column sums (copies X_j = x give out_k = c_k x).
- The T3 term exists only in the referee's four-term design. That design needs a position-keyed copy-axis reading, which is not representable today (`copies.py:226`).
- `HYPER_COTANGENT_DEVIATION` does not exist.
- So `used_by` is prospective. Under "formal work verifies the engine", the claim would be orphaned unless it lands in the same change as its consumer.
- Even then, at fixed K the term keeps its exponent. The claim matters only under a declared `sinkhorn_defect_decay`, whose Stated text must change from C ρ^(K−1) to (E + (K−1)F/λ) λ^(2(K−1)).

**Smaller problems:**
- `_ROW_VALUE` and `_MASS` are written as "…", so they cannot be reviewed.
- The (r_i + ε) factor is data-dependent; bound it by the value fact.
- `sinkLam ε H < 1` is a fine (ε, H)-only hypothesis.
- n enters only through (n+2)ε in D̄₀.

**ω ≤ 0.05 is a hidden heuristic input.**
- It is used only in the corollary "L* ≥ 1e59". It is the CLT-typical logit size, not a bound.
- The structural worst case at V4.1's init is |Z| ≤ α√(nd) (since ‖w_row‖ ≤ 1 and ‖rmsnorm x‖ = √(nd)). That is ≥ 1.28 for d ≥ 4096, and there λ^38 is not negligible.
- Any engine text quoting L* must make it a Stated input-law assumption. It is not a theorem, and it is outside "coefficients".
- The constant 24 also uses the ε = 0 bound D₀ ≤ 2κω. With ε > 0 and the claim's D̄₀ it is about 600 (about 1e-58): an immaterial difference.

## Verdicts

| claim | verdict |
|---|---|
| Lemma N, λ, Theorem R | **correct** (re-derived; 0 violations, worst ratio 0.23) |
| R0 (ε = 0 closed form) | **correct**; loose about 130× at n = 2 |
| "K-free C at tanh²" false; true shape (a+bK)ρ^(K−1) | **correct**; the "13 digits from K = 4" is overstated (from K ≈ 9) |
| "rate tanh²" false for ε > 0 | **true, wrong evidence**: the row gradient is ≡ 0 at Z = 0; measured ≈ κ² + ε |
| Theorem M | **correct** (worst 0.25); the ε = 0 identity is trivial |
| Theorem C | **correct** (worst 0.086); the lag is a full round (ηX_(K−1) ~ λ^(2K−4)), not half |
| value corollary | **correct**; tight at n = 2 |
| T4 | **correct but thin**: it rests on S4 (paper, ε = 0) with σ_J ≥ f/4n², far below the measured value |
| vacuous-rate diagnosis | **partly right**: the square is lost (`sweep_contract`) plus √ and H+1 (Taylor); the ^5 is `sinkGap_ge`'s ε-uniform floor, not the interpolation |
| Lean route / size | plausible, cited lemmas exist; expect about 1.5× the estimate |
| claim shape | **not ready**: no shipped consumer; two facts elided |

## Recommendation

Do not formalise now. It ranks low for Lean effort, because no exponent the engine derives today changes.

1. Do the engine work first. Of the referee's build steps, step 1 (unsum `DEPTH_DELTA`) uses only existing claims. Step 3 (positional copy-axis reading, four-term `copy_backward`) creates the consumer.
2. Then formalise R0 (ε = 0, about 600–900 lines, `halfstep_two_var` first) in the same PR as the T3 term.
3. Theorem C is the cheapest real gain. It replaces the vacuous third fact of a claim that ships, and it makes a declared decay meet realistic K. Do it next, reusing `executed_interval` for the floor.
4. Leave M and T4 last: their consumers are a "numerical only" row and an unformalised S4.
