# Referee: `backward-fable.txt` (backward chaos series through attention, chaos-5, resummation, remainder), 2026-11-20

My own scripts and logs (none of the answer's `h4bw/*.py` reused; I read only `run_scalar.py`'s instance construction):
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_backward/`
(`core.py`: my order-0/2/4 Stein arrays, direct pair Monte Carlo, endpoint moments; `t1_algebra.py`, `t2_T2.py`,
`run.py`, `post.py`, `table.py`; logs `t1.log`, `t2.log`, `r_*.log`, `quick.log`, tables `tab3.md`, `tab6.md`).

## Verdicts

| Claim | Verdict |
|---|---|
| Th. C5 (chaos-5 for O(d)-invariant score maps) | **Correct.** Re-derived: the Wick trace W, the pairing inversion, the 3d² + 6d contraction, and the backward as the slot derivative. Exact check on a degree-4 invariant polynomial: reconstruction 6e-14, contraction equal to 1e-15 relative, Monte Carlo E[pW] against the exact trace max \|z\| = 1.8 (81 entries). |
| T = 2: "leading chaos-5 coefficient vanishes" | **Correct only read as "leading order in 1/d".** H̄ = 0, and every chaos-4 entry with an even number of query slots is 0 within noise. Chaos 5 itself is not zero: a₅ = 5.5e-3 at d = 16 and 1.6e-3 at d = 64, the O(1/d) (1,3) + (3,1) part. Leading-order form at T = 3: −8% (d = 16) and −3% (d = 64) of exact (answer: −9%, −3.4%). |
| "Chaos-5 brings the backward error below 1%" is false | **Correct.** After the exact order-4 term: 3.7–5.3% (X = Ĉ) and 4.4–11.7% (random X) at c = 0.9; 4.8–6.9% and 6.0–14.3% at c = 0.95; T = 3 and 6, d = 16 and 64. Below 1% at c = 0.6 except for a cancelling X. |
| Spectrum not geometric | **Correct.** The forward tail after chaos 5 is 0.24–0.63 × a₅, with mean order 7.8–9.2. A geometric spectrum with ratio a₅/a₃ = 0.06–0.11 would give 0.06–0.12 × a₅. |
| Th. G (positivity, endpoint sum rules, X = Σ̄ ⇒ dY/dc, sandwich) | **Correct.** Re-derived from Mehler/OU, Gram matrices, and the number operator = Dirichlet form. (e) needs no telescoping: 0 ⪯ T gives σ_minⁿ ⪯ T^{⊗n} ⪯ σ_maxⁿ. The positive measure exists only on product pairs (same law, cross operator cI), and those are a test family, not an arm (d) pair. |
| Φ_X(1), Φ_X'(1) formulas | Φ_X(1) re-derived term by term. Φ_X'(1): not checked term by term. My independent estimator (finite differences of analytic gradients along u ~ N(0, Σ̄)) gives the same Padé behaviour. |
| Two-point Padé ≤ 0.3% (T = 3) / ≤ 0.55% (T = 6), heuristic | **Reproduced for positive and non-cancelling kernels:** ≤ 0.6% everywhere, at MC 0.1–0.3%. **It fails for a signed X whose correction cancels:** 1.0–1.5% at c = 0.9–0.95, d = 16 (MC 0.5–0.6%). Applying Padé to X₊ and X₋ separately does not fix it. |
| "Slope Padé predicts τ₄/τ₂ to 4% (d = 16), 0.07% (d = 64)" | **The d = 64 figure is not reproduced.** My error is 0.4–10% at d = 16 and 3–12% at d = 64. The 0.07% is one instance's coincidence, not a 1/d effect. |
| Th. R (two-moment and three-moment bracket) | **Correct as an inequality.** Jensen; c^m ≤ c^{m₀}; and the Hermite remainder (ln c)³c^ξ t(t−τ)²/6 ≤ 0 on t ≥ 0, with the two-atom measure matching three moments. |
| "Certified" half-widths | **Not certified:** every input is sampled (§2). |
| Cor. R1 (signed X as X₊ − X₋) | **Correct, but it blows up under cancellation:** ±6–7% at c = 0.9 for my cancelling X, against ±0.4–0.8% otherwise. |
| Cor. R2 (general pairs) | **Correct** (Cauchy–Schwarz over n, whitened ξ_X). It is a magnitude bound, loose (the answer's 1.1–30×). Not re-run. |
| Copy-like kernels, equivalent-correlation closure | **Not re-run on general pairs; heuristic, as labelled.** "Exact on product pairs" holds for the forward and for X ∝ Σ̄ only. For a general X it assumes X's tail is proportional to Σ̄'s. On my product pairs it errs by −1.6% to +2.1% at c = 0.9–0.95, and by −5.5% for the cancelling X. |
| tok.weight κ, dense side, "stated estimate, not certified" | **Agree it is not certified. "Usable" is moot** (§3). |
| `HEAD_CHAOS_CLOSURE` | **Do not ship.** It is a disguised approximation of the `DELTA_KERNEL_LARGE_DK` kind (§3). |
| Lean plan | Theorem R is small and correct, but it ties to no shipped computation (§4). |

## 1. Backward error, re-run (`run.py`)

**Setup.**
- Softmax, θ = 1, no RoPE, query at the last of T positions, A a random correlation matrix.
- Product pair C = [[1, c], [c, 1]] ⊗ A.
- Kernels: X = Ĉ, and a random X (the cross block U of a 2T × 2T PSD matrix, signed).
- Coefficients: my Stein arrays, from two independent halves (2–8·10⁶ draws).
- Truth: direct pair Monte Carlo (1–4·10⁶ draws per c). The values are integrated out, and order 0 is removed with an independent copy.
- Φ(1), Φ'(1) by single-row Monte Carlo.
- Errors are in % of the correction, with sign = approximation − truth.

**Backward error at c = 0.6 / 0.9 / 0.95.**

| T, d, instance | kernel | orders ≤ 2 | + order 4 (C5) | 2-pt Padé ≤ 4 | 2-pt Padé ≤ 2 + slope | bracket ≤ 4 at c = 0.9 | MC at 0.9 |
|---|---|---|---|---|---|---|---|
| 3, 16, s1 | X | −2.9 / −9.8 / −11.9 | −0.3 / −4.4 / −6.0 | +0.3 / 0.0 / −0.1 | +0.6 / +0.3 / +0.1 | +0.6 ± 0.5 | 0.10 |
| 3, 16, s3 | X | −5.5 / −14.3 / −16.5 | −1.0 / −5.1 / −6.5 | −0.1 / +0.1 / +0.2 | −0.1 / +0.2 / +0.2 | +0.4 ± 0.7 | 0.14 |
| 3, 16, s2 (cancelling) | X | −7.9 / −24.2 / −27.7 | −1.1 / −11.7 / −14.3 | +0.6 / −1.5 / −1.0 | +0.8 / −1.3 / −0.9 | −0.5 ± 6.9 | 0.59 |
| 3, 64, s2 (cancelling) | X | −11.0 / −22.5 / −26.3 | −4.6 / −10.0 / −13.1 | −3.1 / 0.0 / −0.1 | −2.5 / +0.7 / +0.4 | +1.0 ± 6.1 | 0.82 |
| 3, 16, s1 / s2 / s3 | Ĉ | −12.0 … −15.0 at 0.9 | −0.9 / −5.3 / −6.9 (worst) | ≤ 0.16 | ≤ 0.14 | ± 0.50–0.56 | 0.02–0.05 |
| 3, 64, s2 | Ĉ | −5.4 / −14.6 / −17.0 | −0.8 / −5.2 / −6.7 | ≤ 0.11 | ≤ 0.07 | +0.3 ± 0.5 | 0.03 |
| 6, 16, s2 | X | −6.6 / −16.5 / −18.8 | −0.8 / −4.9 / −6.3 | ≤ 0.11 | ≤ 0.03 | +0.3 ± 0.8 | 0.08 |
| 6, 16, s2 | Ĉ | −6.8 / −16.5 / −18.7 | −0.7 / −4.2 / −5.4 | ≤ 0.20 | ≤ 0.18 | +0.2 ± 0.4 | 0.03 |
| 6, 64, s2 | X | −6.1 / −16.1 / −18.5 | −0.4 / −4.7 / −6.1 | ≤ 0.50 | ≤ 0.33 | +0.2 ± 0.8 | 0.11 |
| 6, 64, s2 | Ĉ | −6.7 / −16.1 / −18.3 | −0.6 / −3.7 / −4.8 | ≤ 0.32 | ≤ 0.20 | +0.3 ± 0.4 | 0.03 |

**Forward (all runs).**
- Chaos ≤ 5 leaves 1.4–2.2% at c = 0.9 and 1.9–2.8% at c = 0.95.
- The Padé is within 0.3%, except T = 6, d = 64, c = 0.6, where the slope form is off by 0.5% (MC 0.3%).
- The chaos ≤ 5 bracket has half-width 0.08–0.17% at c = 0.9.

**Checks.**
- 𝒯 computed with U and with its symmetric part agree within noise.
- τ_m[Σ̄] = (m+1)a_{m+1} holds to rounding.

**Seed 2's X shows what a single X hides.**
- When the X₊ and X₋ measures nearly cancel (τ₂ = 0.015 against τ₀ = 0.18), every relative figure degrades: Padé is off by about 1.5%, the bracket is ±6–7%, and the truth's own MC error is 0.5–2%.
- A backward cross kernel is the cross block of a PSD kernel, so it is signed in general. This case is not exotic.

## 2. Is Theorem R's bracket certified?

**No. The inequality is proved, but every input is Monte Carlo:**
- e₀ = Φ(1) − Σ_known and e₁ = Φ'(1) − Σ m·coef.
- Φ(1) and Φ'(1) are single-row sample means. The known coefficients come from sampled Stein arrays.
- After order 4, e₀ is 4–8% of Φ(1) (X = Ĉ), and m̄ = e₁/e₀ divides by it.
- **No error budget enters the half-widths.** In my d = 64, T = 6 run at c = 0.4 (X = Ĉ), the orders ≤ 4 bracket (+0.57 ± 0.08%) misses the truth by 2.2 s.e. of the truth alone. That is coefficient noise the bracket does not carry. The answer's "truth inside every bracket within 2 s.e." tests the inequality, not a certificate.
- **No cheap budget exists.** The integrands are unbounded: Gram polynomials W, and softmax derivatives times Gaussian polynomials. So the empirical-Bernstein bound in `HEAD_CHAOS_CLOSURE`'s text does not apply.
- **The positivity of μ that Theorem R needs holds only on product pairs** (forward), or for X with a PSD symmetric part. Arm (d)'s pairs are general: their rows have different laws and a non-symmetric whitened cross operator. There only Cor. R2 applies, and it is loose.

A certified version needs exact or interval-bounded Φ(1), Φ'(1) and coefficients. The answer has none of these.

## 3. `HEAD_CHAOS_CLOSURE`

It is a disguised approximation, for the same reasons that sank `DELTA_KERNEL_LARGE_DK` (`verify/delta2.md`):
- **Its value is heuristic** (two-point Padé, or the equivalent-correlation closure). On the pairs arm (d) would read (general pairs, token-like at block 0), the only proved remainder is Cor. R2, at 1.1–30× the residual. Theorem R covers only the product-pair test family, and even there its inputs are sampled (§2).
- **It degrades where it would be used:**
  - signed cross kernels (§1);
  - token-like pairs, where the closure over-corrects by 2% (the answer's own table);
  - RoPE, where the only bracket is from orders ≤ 2 (±1–3.5%).
- **It would displace a bounded route.** The `tp.kappa` particle program already samples fixed-d attention and executes its backward, unbiased, under `KAPPA_PARTICLE_BIAS`'s bound (`verify/deltakernel.md` §4). The answer concedes (§7) that this route "remains the one that yields a bounded κ".
- **It unblocks nothing.**
  - Arm (d) is blocked first by the readout's K/N = 6.14 particle bias (`verify/deltakernel.md` §4; the remedy is todo R2's analytic readout, P86 (10)–(11)).
  - The hybrid side's tok.weight stays refused: row 0 per #289, rows 1–3 without theory.
  - A dense-side tok.weight value therefore completes no ratio.
- **No fitted inputs**, so it does not break "theory-only". It would still be shipping a coefficient-bearing number whose stated bound is not a certificate.

**What to keep:**
- Theorems G, R and C5 as correct mathematics.
- The truncated series as a control variate inside the particle program: pointwise chaos projections have a known mean.
- The Padé value as an independent cross-check of the sampled κ.

## 4. Lean plan

- Theorem R (Jensen plus the Hermite remainder) and the T = 2 parity lemma are small and correct.
- They verify no shipped computation: master has no attention-kernel path (`contract.py:385` and `softmax.py:237` refuse).
- Under CLAUDE.md, do not formalise them before something in the engine consumes them.

## Recommendation

- **Record as correct:** C5, G, R, R1, R2 and the T = 2 parity result.
- **Record "chaos-5 < 1%" as false** (confirmed on independent instances).
- **Corrections to the answer:**
  - T = 2 is a leading-order statement: exact a₅ ≠ 0, it is O(1/d).
  - The Padé's ≤ 0.3% holds for positive or non-cancelling kernels, not for cancelling signed X.
  - The τ₄/τ₂ prediction at d = 64 is 3–12%, not 0.07%.
  - The "certified" half-widths are sampled estimates with no MC budget.
  - The backward closure is exact on product pairs only for X ∝ Σ̄.
- **No `HEAD_CHAOS_CLOSURE`.** Priority stays with the readout K/N remedy (todo R2) and the #289 Angle-law fix.
