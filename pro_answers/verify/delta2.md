# Referee: `delta2-fable.txt` (delta-rule kernel at fixed d_k, second attempt), 2026-11-20

My own scripts and logs (none of the answer's reused):
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_delta2/`
(`common.py`: a port of `torch_ops.delta_rule`, decay then erase then write; `t1_thmM.py`, `t2_thmE.py` (`indep` for
Prop. I), `t3_thmZ.py`, `*.log`). The instance is the answer's: n = 10, Ĉ = 0.3 + 0.7·0.5^|s−s'|, α = 0.914, β = ½,
d_v = 64, rows 9 and 7.

## Verdicts

| Claim | Verdict |
|---|---|
| Th. M (metric form) | **Correct.** Re-derived: k_t = Z̃ᵀℓ̂_t, and given Z the law depends on Z only through N. The identity S_t = Z̃ᵀΞ_tVᵀ against the executed scan: 4.6e-16. Law at d = 16: the direct E cos = 0.34867 ± 0.00072, the Wishart form 0.34870 ± 0.00070. h_64 matches sampled cosines (0.19850 vs 0.19862 ± 0.00019). The count m(m+1)/2 + 3 holds only for m ≤ d_k. At m > d_k, N is a singular Wishart with d·m − d(d−1)/2 coordinates, and the demos have P = 1024 > 64. |
| Th. Z (d_k → ∞ law) | **Correct.** At d = 1024 the executed covariance of √d C differs from the formula by at most 0.9%, against an MC se of 0.7%. The 2-D integral gives E ρ = 0.359338, against an MC value of 0.35921 ± 0.00031. a_0 from Th. Z's Gaussian is 0.35788 ± 0.00031 and from the metric form 0.35847 ± 0.00031. It holds at ε = 0. Since \|o\|² ~ 1/d_k, it is the limit only if ε shrinks at least that fast. "This is the law of the placeholder" is true under (R), and the placeholder does not need it (§1). |
| Th. E (1/d_k expansion) | **Correct as an asymptotic statement.** The covariance (δδ+δδ)/d, a_1 = Σ_ab D²G[Ê_ab, Ê_ab] and the hypercontractivity constants re-derive. For pre-norm, my a_1 is −0.99833 / −0.50396, against the answer's −0.9984 / −0.5040, and d(EF − a_0) matches at 16 / 32 / 64 / 256. a_2 ≈ −1.2 (variance). For the normalised kernel, d(EG − a_0) = −0.170 ± 0.007 / −0.172 ± 0.014 / −0.154 ± 0.028 at d = 16 / 64 / 256, consistent with a_1 = −0.1546. The answer's a_0 = 0.35738 is about 1e-3 off: its fifth digit is MC noise (my pooled value is 0.3582 ± 0.0002). The "Ĉ^v-rank ≥ 5" heuristic is unnecessary. G depends on N only through the Gaussian covariance Ξᵀ N Ξ, so it is smooth wherever that covariance keeps its rank. §4.3 (the remainder bound is vacuous at the demo size) is right. |
| Prop. I | **Correct, narrow.** a_0 and a_1 equal the closed forms to 1e-10. The finite-d polynomial β²Σ(α²(1−x/d))^j matches the Wishart MC at d = 16–256 (within 2.2σ). The radius d > α²x/(1−α²) = 3.8 applies only to the t → ∞ pre-norm variance with independent keys. At finite t the kernel is a polynomial, and for the normalised kernel the radius is open, as the answer says. The α = 1 non-uniformity (hockey stick) is right. |
| Prop. T | **Algebra correct** (walker p_{s−1} = A_s p_s; the innovation is independent of the span). The dimension labels disagree: the table says "10 for independent keys", §6 says 6, and "≥ 13 for p ≥ 1" counts the innovation too. It holds only for Gaussian AR(p) keys, which the shipped keys are not. |
| Free probability | Heuristic remarks; nothing derived. Harmless, unused. |
| "0.1–0.2 is the query's fluctuation" | **Misattributed.** The givens (§2.5) put O(horizon/d) ≈ 0.1–0.2 on the *keys*, and an O(1) effect separately on Q. What the answer's numbers show, under (R), is that the givens' key estimate is too large: hx/d ≈ 0.06 rather than horizon/d ≈ 0.17. The effect is 1–4% pre-norm and 0.7% on the normalised kernel in this instance. Under the shipped head (mean cosine 0.12) the instance does not transfer. |
| Engine spec | **Don't build items 1–2. Item 4 only under (R). Item 2's text fix is fine** (§2). |
| §7.1 caveat (shipped head outside (R)) | **Correct, and decisive for the spec.** |

## 1. Th. Z against `_KernelRead` (`origin/cl-kappa-exact-a-2:tensor_engine/primitives/delta_rule.py:1034`)

The placeholder branch (`self.c is None`, `kernel` l. 805–812) is C's CLT part when E[q k] = 0. Under (R) with
deterministic gates, which `_gate` already requires, Th. Z is exactly its leading law. Filling the branch with Th. Z
nonetheless buys nothing, for five reasons:
- **The placeholder is read only by its order.** `cross_arch_conversion.md` §2, *Placeholders*: below r^0 a → 0, and
  otherwise it is refused. Under μP the delta part sits below r^0, so its law is never consumed.
- **Where the law would be read, the norm over d_v reading o/\|o\|, the doc already refuses** ("a fixed eps dominates
  every row"). o ~ r^{−1/2} at OUTPUT_NORM_EPS = 1e-6, so the ε = 0 limit of Th. Z is not the limit of the shipped
  norm.
- **A random direction per head is not a term.** After W_o the law is Gaussian with Th. Z's averaged kernel only if
  heads grow too. At a fixed head count it is a finite mixture, which the IR cannot carry. Wiring it needs a mixture
  law type in `tp`, not "objects `_KernelRead` already has".
- **The backward placeholders are untouched.** These are q, k, β and decay reading X = g_o·v. They are the ones the
  branch head's commit refuses under Adam.
- **The shipped head does not reach the branch.** For normalize(silu(conv)), E[q k] ≠ 0, so `self.c` is set.

## 2. The spec and the demos

The demos use d_k = d_v = 64 with heads growing (fixed d_k: the l. 1048 refusal), P = 1024, random β (sigmoid(b_proj
z)) and GDN decay. The previous referee showed their blocker is the readout's K/N = 6.14 particle bias. Nothing here
unblocks them.

**`DELTA_KERNEL_LARGE_DK` is a disguised approximation; do not ship it.**
- **It rests on (R).** The shipped head violates it, and by the answer's own §7.1 the error is then O(d^{−1/2}), not
  O(d^{−2}).
- **Its remainder is provably uncertifiable at d = 64** (§4.3). The a_2 estimate comes from one instance.
- **Fixed m is the wrong regime for the demos.** At P = 1024, m ≫ d_k, the Wishart is singular, and E‖N−I‖² =
  m(m+1)/d ≫ 1.
- **"No particles" is false for the normalised kernel.** G(N) itself needs the ξ-integral (2m-dimensional MC, or the
  3-D inversion, which was not written).
- **Random gates need sampling anyway** (item 3).
- **It would displace a bounded route.** `tp.kappa` already samples fixed-d_k heads of the *actual* law, unbiased and
  with a stated bound. Replacing that with an uncertified truncation is a regression, whatever its label.

**Item 4 (control variate).**
- It is unbiased only when E[CV] = a_0 is known, which means under (R) and with a_0 by quadrature. The 2-D integral
  works (checked above) for d_v → ∞; at fixed d_v the 3-D inversion is unbuilt.
- The gain is confirmed: paired sd 0.139 against 0.44 at d = 64 (≈ 10×), but only 2.5× at d = 16.
- For the shipped head no CV with a known mean is given.

**Item 2's text fix.** Dropping "dimension ≥ 2 d_k P" is right (already flagged in `verify/deltakernel.md`). Don't
replace it with m(m+1)/2 + 3: that count is (R)-only and m ≤ d_k-only.

## Recommendation

- **Record** Th. M, Th. Z (with its 2-D integral), Th. E, Prop. I and Prop. T as correct (R)-class mathematics. Correct
  the 0.1–0.2 attribution and Prop. T's labels.
- **Engine:**
  - No `DELTA_KERNEL_LARGE_DK`.
  - No Th. Z wiring until a mixture law, ε-scaling and the backward placeholders exist. Under μP it would change no
    coefficient.
  - Fix the fixed-d_k refusal text.
- **Priority** stays with the readout K/N remedy (todo R2) and the #289 Angle-law fix (`verify/deltakernel.md` §3–4).
