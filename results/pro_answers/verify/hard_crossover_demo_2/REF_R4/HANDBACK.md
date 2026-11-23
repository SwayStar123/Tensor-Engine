## Referee report on R4 (joint first-step logits row)

My scripts and logs are in `<scratch>/work2/REF_R4/`: `toy_j2.py`/`toy_j2.out`, `kappa.py`/`kappa.out`, `demo_check.py`/`demo_check.out`. I used numpy and scipy only, on 1 thread. I spot-checked R4's logs (`agg_dense.out`, `kda_exec_w64_s1.out`, `demo_B256.out`, `demo_tables.out`) against the hand-back, and the numbers match.

### Verdict table

| Claim | Verdict | My number / correction |
|---|---|---|
| J0 (exact first-order identity) | CONFIRMED | Trivial. |
| J1 (erf mean; c·asin ρ; linearising loses up to π/2) | CONFIRMED | |
| J2 algebra under Premise A | CONFIRMED | Toy with a non-centred input and two families (one has 2 groups sharing an input), 400 draws, kernels from the population (μ, S, fixed 𝒥), not from the realised gradient. log(executed/formula) = **−0.017 ± 0.015 (n=8), +0.008 ± 0.006 (n=64)**. Dropping the input mean gives +0.62 / +0.73. Families in quadrature give +0.18 / +0.28. |
| J2 "[proved]" applied to the Llama | CORRECTED → [heuristic] | Premise A cannot hold in the network: 𝔉 contains backward Jacobians and cotangents that are functions of the columns (e = softmax(UH) − y; w1's Jacobian contains w2's columns; w3's contains silu(a)). Toy with e depending on the inputs (A violated): **+0.070 ± 0.020 at n=8** (3.5σ bias), +0.014 ± 0.016 at n=64. J2 is a theorem conditional on A. For the Llama it is a mean-field (gradient-independence-type) premise with an O(1/n)-type error. |
| "Kernels that suffice [proved]" | CORRECTED | This only restates J2's inputs, so it is tautological given A. Its object, a P×P backward cross Gram per row pair, is effectively the realised network. Label it "corollary of J2 under A", not a separate result. |
| "Mean cross terms never vanish exactly" | REFUTED | R4's own counterexample refutes it: ⟨m,m'⟩ = ‖e‖² − β‖w‖² is zero at β = ‖e‖²/‖w‖². True replacement: in Frobenius the e-projection part is positive, and the total has no sign. Also a sign slip: with f = 𝒥[sign G], ⟨f_g, e⟩ = +‖G_g‖₁. |
| Fluctuation cross-family terms vanish in expectation | CONFIRMED under A | |
| Centred inputs "[proved]" | CORRECTED | See "Centred inputs" below. |
| (★) agrees with the executed step within 1–4% | CONFIRMED as a number, CORRECTED as to meaning | See "What (★) predicts" below. |
| Round 1's 1.4–3.3× failure fixed by the mean term | CORRECTED (scope) | The fix applies to the referee's relu toy, where the input is non-centred. On the Llama μ≈0, so the erf term is ≈ 0. What changes there is that cross-group Grams are now included. |
| κ_w2 = 0.4001, κ_w1 = 0.2468, κ_w3 = 0.2413 | CONFIRMED | scipy `quad`, a ~ N(0, 1/3) (rendered stds 0.0722 = 1/√(3·64) and 0.0435 = 1/√(3·176) checked in `groups_dense.out`): **0.40014 / 0.24679 / 0.24130**, block 0.88823, ×4 = 3.5529. I re-derived the three κ forms by the Bussgang/LLN route and they agree at leading order. |
| K bracket "K_mlp to 1.85 K_mlp" | CORRECTED | See "The K bracket" below. |
| Demo slopes, Frobenius −0.37…−0.46 and H −0.034…−0.037 | CORRECTED (provenance) | Recoded from the DETAILS §2 closed forms, not from their `row()`. **Theory-only** (K_mlp, h_J = 3.17): F secant **−0.367**, H **−0.0345**, ‖δZ‖²_H **−0.069**, stream share F 0.87→0.51, H 0.906→0.896. At 1.85 K_mlp with h_J = 17: −0.455 / −0.0374 / −0.075. The arithmetic matches. |
| n₂^H = 48.3 ± 0.4 | CORRECTED | 48.3 uses P_s from a ratio of expectations (35.9). With the exact P_s (38.9) it is **44.5**. The ±0.4 is batch spread only; the premise uncertainty (L5) is about 8%. The statement "48, not 132" survives. [heuristic] |
| "One-step quadratic optimum +0.07 oct/doubling, just under τ" | REFUTED as an inference | See "The one-step optimum" below. |
| ρ_R(l) = σ0²·rms(δz_l)²/η² "[proved]" | CORRECTED → [heuristic] | It is a second moment over f_down's init, given independence. δz_l comes from gradients that pass through block l's gate, so f_down is not independent. The CPU check (±0.1–0.19 se) neither confirms nor refutes it sharply. |
| n_gate bounds | CORRECTED | See "n_gate bounds" below. |
| "Hybrids' first-order rows are not executed rows" | CONFIRMED (log check) | `kda_exec_w64_s1.out`: ×1.18 at 2^-18, 0.447 at 2^-14, 0.250 at 2^-12, 0.074 at 2^-8; 70% of first-order ‖δz₃‖² at positions < 4. |
| Dense second-order table (first order valid only for η ≤ 2^-10) | CONFIRMED (log check) | Measured at CPU shape (P = 512, widths ≤ 256). The validity bound is not shown at the demo shape. |
| Cross terms carry 72–89% of the joint row; quadrature low 3.6–9× | CONFIRMED (numerical) | This is a measurement from realised Grams, not a prediction. |

### Centred inputs
- **What is proved:** the unconditional per-column mean is zero.
  - w2's input: E[silu(a)·b] = E silu(a)·E b = 0.0773 × 0 = 0.
  - RMSNorm gains (init 1) are equivariant under coordinate sign flips.
  - Value-channel flips handle the attention output.
- **What is not proved:** the flip argument does not give μ = 0 conditional on 𝔉, which is what A uses. Flipping (w3 row j, w2 column j) changes the sign of w3's backward Jacobian row (∝ silu(a_j)·W2[:,j]), so 𝔉 is not invariant.
- **Realised row means:** these are O(1/√n), not zero.
- **Scope:** "every matrix input" must exclude the embedding's one-hot input and the gains.
- **The real problem with w2's input is its shape, not its mean.** Its kurtosis is **18.3** against 3 for a Gaussian (quadrature). This explains the row gain of 0.78 against 0.798 and the w2 own-step failure.

### What (★) predicts
- Û and the virtual columns use the **realised** gradient G: row mean, row sd, and the G·w terms.
- The "t only" term, one JVP of the realised gradient's Bussgang surrogate, already gives −0.003 to −0.033 (`agg_dense.out`). So 97–99.7% of the row is plugged in from the executed gradient.
- What is actually predicted is (a) one Bussgang gain √(2/π) per row, and (b) the 𝒱−𝒱̂ correction, which is 0.3–3% of the row.
- The cross-group content (72–89%) is measured, not predicted. The "gain-exact" variant plugs in even more.
- The only population-kernel prediction on the Llama is the closed form. At CPU shape it is **low by 1.6–2.2× in energy** (MLP groups only).

### The K bracket
- **The 1.85 has no traceable source.** No log contains it. The measured implied K/K_mlp in `closedform.out` is 1.40–1.68.
- **h_J = 17 also comes from measurement:** G_eff = 3.6, measured on the CPU models.
- **Demo numbers that depend on these:** every upper endpoint (F −0.455, H −0.037, ‖δZ‖²_H −0.075, the 1.75e5→1.50e5 row, stream gain 254, η* 2^-9.4…-9.2, stream share 0.96/0.78, and the K = 1.5 rows) depends on measured inputs. They are not theory-only.
- **Theory-only statement:** with the attention groups' amplitude undetermined, K ≥ K_mlp gives F −0.367, H −0.0345, ‖δZ‖²_H −0.069, aligned gain ≥ 137.3 + 77.7 head.
- **The bracket is not a bound.** That K ≥ K_mlp makes the slopes steeper is shown only for K_mlp ≤ K ≤ 1.85 K_mlp. It is not established that the real K lies in that range.

### The one-step optimum
- **The arithmetic is right:** 2^-8.60 → 2^-8.40, +0.069 per doubling (+0.075 at 1.85 K).
- **The optimum lies outside the stated validity range.** η* ≈ 2^-8.5 is above the stated validity limit η ≤ 2^-10.
- **The second-order corrections there are large and depend on width.** At 2^-8 on CPU, executed/first-order ‖δZ‖²_H = 0.593 / 0.571 / 0.709 and the aligned gain ratio is 0.83 / 0.81 / 0.84 across widths 64/128/256. That is a log2 change of about 0.13 per doubling, the same size as or larger than the claimed drift.
- **The model mixes two states.** It uses init kernels with the unigram curvature. At the true init softmax R4 itself reports +0.7 to +0.9 per doubling.
- **It is not the gate quantity.** The gate concerns a base-lr optimum over a 512-step schedule. A single step is not comparable to τ.

### n_gate bounds
- **Arithmetic and missing term.** I reproduced 207 / 652 and 551 / 1,796. But n_gate(0) leaves out the 3n/ν² term that DETAILS itself states, and that term is the dominant part of ρ_R(0): 0.0117 at n = 256, 0.094 at n = 2048, against 0.0026. Corrected **n_gate(0) = 93–98 (P_d 38.9) and 273–289 (P_d 129.3)**, depending on width.
- **The "≥" uses P_s from a ratio of expectations.** With the exact P_s the lower bounds fall to **≥ 198–622 (l=1)** and **≥ 515–1,676 (l=2)**.
- **Why the lower bound is plausible:** Cauchy–Schwarz on the aligned projection makes ‖δz_l‖² ≥ (Σ_upstream η‖G‖₁)²/‖d‖². All aligned gains are positive, so dropping groups only lowers the bound.
- **Why it is still heuristic:**
  - The bound is first order, but the hybrids' first order is not the executed step.
  - It is leading order (zero branch share).
  - The upper end of the P_d range, 1/π₂ = 129.3, is round 1's value. P_d at the demo is undetermined.
  - Label: [heuristic].

### Statements that must not appear in the final answer
1. "J2 [proved]" applied to the Llama without "under Premise A, which the network violates at finite width".
2. "The kernels that suffice [proved]" as a separate result.
3. "Mean cross terms never vanish exactly."
4. "Every matrix input of the dense Llama has μ = 0 [proved]" in the conditional-on-𝔉 sense, or including the embedding and the gains.
5. "(★) predicts the joint row within 1–4%" without saying it is built from the realised gradient. The real prediction is one Bussgang gain per row plus a correction of a few percent.
6. "The mean term fixes round 1's failure" stated for the Llama (μ ≈ 0 there).
7. Any demo number that uses 1.85 K_mlp, K = 1.5 K_mlp or h_J = 17 presented as theory (F −0.46, H −0.037, 1.75e5, 254, 2^-9.4).
8. "One-step optimum drifts +0.07 octaves per doubling, just under τ" as evidence about the gate, or any other use of it.
9. "n₂^H = 48.3 ± 0.4" without "(ratio of expectations; 44.5 with exact P_s)".
10. "n_gate(0) = 92–270", and "n_gate(1) ≥ 207, n_gate(2) ≥ 551" as bounds labelled anything stronger than heuristic.
11. "ρ_R(l) = σ0² rms(δz_l)²/η² [proved]" without the independence premise and a heuristic label.
12. "First order is valid for η ≤ 2^-10" presented as established at the demo shape (it was measured at CPU shape only).

### Statements that can stay
- J0, J1, and J2 as a conditional theorem.
- The κ values.
- The theory-only slopes: F −0.367 and H −0.0345, both [heuristic, leading order, K = K_mlp lower scenario].
- The 72–89% cross-term share, labelled [numerical, CPU shape].
- The w2 failure and its cause (kurtosis 18.3).
- "The hybrids' first-order rows are not executed rows."
