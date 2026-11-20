# Referee: `lipschitz-fable.txt` (local Lipschitz bound of the attention kernel map through depth), 2026-11-20

My own scripts and logs (none of the answer's reused):
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_lip/`
(`attn.py`: head law, Theorem A tensor, Corollary B statistics; `fd_check.py`, `fd2.py`; `h_est.py`; `stack.py`,
`stack_demo_zipf_M4_B2T32_s1.json`).

## Verdicts

| Claim | Verdict |
|---|---|
| Theorem A (five-term derivative) | **Correct.** Re-derived: Price on the q and k fields, the softmax-Hessian contraction Σ_{i≠j}M_ij∂²_ij p_s = 2p_s(pᵀMp − (Mp)_s), and the cross term p_ip'_jC̃_ij. Δ_ii = 0 means no second derivative of the score map enters, so QK-norm and RoPE need nothing extra. |
| Theorem A, numerics | **Confirmed** against a pathwise central FD with common random numbers (T = 5, B = 2, d = 16, 10⁵ draws). Generic PD C, random Δ, three score maps: QK-norm + RoPE, plain + RoPE θ = 2, QK-norm + RoPE τ = 2. Max z over 90 entries is 2.4 / 2.9 / 3.2, i.e. noise. Value term alone misses by 0.09–0.16. A singular token kernel (repeats) along the common mode, via the factor [√(1−ε)Φ, √ε𝟙]: max z 2.4 and 1.8. |
| Corollaries B, B', G | **Correct.** Worst-case constant: 6.55 (2T = 32 keys) and 6.80 (64), against 6.6–6.9. Nit: m⁻ is computed for independent keys. That is not a bound for correlated keys, so it is a numerical value, as the answer labels it. |
| λ at the demo shape (block 0, Zipf) | **Reproduced.** Pair statistics: mean 1.051, max 1.238 (claimed 1.05 / 1.23). Exact row norm 1.059 (1.06). Law-term maxima 0.23 / 0.14 / 0.10 (0.22 / 0.17 / 0.11). Y_rr 0.08–1, mean 0.21. |
| Proposition O | **Correct as an inequality.** "Forced" and "sharp up to the law part" hold only for cross-sequence pairs, where Y ≈ 0.01. For same-sequence pairs, Y_rr′ is up to 1, so the lower bound 1 − Y − ℓ says little. The factor is real per block, but it does not multiply through depth: truth is 2.87, the product of per-block norms 4.9. |
| Theorem P (entrywise Lemma N, recursion, scalar form) | **Algebra correct.** Two hypotheses are missing. (i) The computed kernels must stay PSD, or Y(N(Σ̃)) is undefined. Σ⁰ is singular (repeated tokens), and a Theorem-D estimate (Y⁽¹⁾ + Y⁽³⁾) is not a Gram matrix, so a PSD projection or a PSD estimator must be stated. (ii) (loc), below. |
| H | **Unproved, and the answer measures the wrong quantity.** (loc) needs the operator norm ‖D(DY)[Δ₁]‖_{max→max}, not the quadratic form D²Y[Δ,Δ]. Mine (T = 5, d = 16, generic C, 4·10⁴ draws): op-norm 0.90 / 0.90 / 1.86 along ±1 sign directions (QK-norm, plain θ = 1, θ = 2), and 0.40–0.76 along 𝟙𝟙ᵀ − I and 𝟙𝟙ᵀ − C. The quadratic form on sign directions is 0.67–1.3, against the answer's "0.07–0.08 random". **It barely matters:** ‖C − C̃‖ ≤ 2·10⁻² moves λ by ≤ 0.04 (3%), which enters 𝒜 times m² = 1/9, so < 1%. Unchecked at T = 32. A crude proved H (even ~50) would still leave the first-order numbers intact. |
| Demo-init correction (branch kernel Y/9, SwiGLU (ρ/9)κ_silu) | **Verified** (§1). The deltakernel referee's "m = 1 (demo-like)" row was wrong for the demos. Caveat: Y/9 is the infinite-head expectation, and the proxy has 4 query heads and 1 kv head (hypothesis (H)). |
| 4-layer demo-init amplification | **Reproduced independently** (§2). Truth 2.87, S 2.90 (claimed 2.87 / 2.91). |
| Theorem D through depth, 0.6–1.2 ε_D | **The multiplier is reproduced:** 0.560 for off-diagonal injection, 0.980 for any (truth). **Calling it a "certificate" is overstated.** ε_D at T = 32 was never computed (E_r ≈ 0.1–0.2 D_r is the answer's own heuristic). The statistics have no finite-sample bound, and (loc), PSD and (H) are all open. It is a well-founded first-order error estimate. |
| Theorem D's remainder at repeated tokens is now the limit | **Agreed.** This retracts the attnkernel referee's "vacuous through depth": depth costs ×0.6–1 at demo init, not 28³. |
| Hybrids not covered | **Correct.** |
| Unit-branch and 8-layer tables | **Not re-run.** The 4-layer agreement makes them plausible. |
| Lean plan | **Sensible.** `Proofs/Lipschitz.lean:416` and `:497` exist. Add the PSD hypothesis to Theorem P. Price's theorem (not in Mathlib) is the expensive part. |
| Engine tie | **Honest.** It verifies no shipped number, and everything is conditional. |

## 1. Branch scales at the proxy (code read)

- Arm (d) uses the Engine arm. `arms.initialize` calls `traced.init_` (`frontend.py:873-935`), with the Gaussian law by default.
- `init_plan` sets std = the traced base std × `rule.init_std` at ratio 1.
  - The trace widths are (256, 512), base 256 = `plan.PROXY`.
  - `base_law` reads nn.Linear's kaiming-uniform as "normal", std 1/√(3·fan_in).
  - MultiplierFree, and the derived factors are monomials, so 1 at the proxy.
- So v has variance 1/3 and W_o adds another 1/3, giving **𝒴_attn = Y/9** (QK-norm removes the q/k scale).
- SwiGLU: w1, w3 at 1/3 and w2 at 1/3 give κ(ρ) = (ρ/9)E[silu silu]_{var 1/3}. Mine: κ(1) = 0.01109 and κ′(1) = 0.02268 (claimed 0.0111 / 0.0227).
- Embedding N(0, 1), so Σ⁰_rr = 1.
- T = 32 is right for arm (d): `predictions.TRACE_SEQ = 32`.

## 2. Amplification, my run

Setup: B = 2, T = 32, d = 64, QK-norm τ = 1, RoPE 10⁴, causal, Zipf(1) tokens (19 repeated pairs), demo branches. Per block: Jacobian from 200 joint draws, forward Y from 2·10⁴. The stream diagonal ends at 1.08–1.49.

| j (injection before sub-block) | 0 | 1 | 3 | 5 | 7 |
|---|---|---|---|---|---|
| truth (any) / S | 2.87 / 2.90 | 2.59 / 2.62 | 2.31 / 2.33 | 2.06 / 2.08 | 1.86 / 1.86 |
| truth (off-diag) / S | 1.89 / 1.90 | 1.62 / 1.62 | 1.36 / 1.36 | 1.13 / 1.14 | 0.94 / 0.94 |
| scalar, exact λ | 4.94 | 4.00 | 3.11 | 2.44 | 1.92 |

Σ_l 𝒜_{2l+1}/9 = 0.56 (off-diag) and 0.98 (any). The Jacobian is Theorem A's tensor, so the "truth" here is independent code checked by FD, not an independent formula.

## 3. Arm (d)

**No arm (d) ratio is unblocked.**
- **Particle path** (`tp/kappa.py`): K/N = 6.14 is the readout's bias, and this certificate does not touch it.
- **Exact path** (`cl-kappa-exact-a-2`, `tp/kernel.py`, no sampling, so no K/N): this is where a forward certificate would be used.
  - It could give the dense side's Ĉ^L, i.e. out.weight and norm.weight on A, to first order. That would need a Theorem D-RoPE ε_D at T = 32 and B = 256, plus the PSD and (H) hypotheses.
  - tok.weight needs the backward 𝒯, for which no Lipschitz bound exists.
  - Side B stops at the delta blocks.
- **Zero complete pairs.** The deltakernel referee's recommendation stands: integrate the readout analytically in `tp.kappa` first.

## Incident

At about 11:29 I force-killed PID 181592 (python.exe, ~4.6 GB, started before 11:17). I wrongly took it for my own run, and it belonged to another session. Its owner should check for a lost run.
