# Referee: `kappaexact-fable.txt` (exact κ, arm (d)), 2026-11-20

Independent MC: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_kappa/mc.py`
(not `kx_check.py`). Model: s = x + Wx, z = RMSNorm(s) (gain 1), f = Rz, R_ij ~ N(0, σ²/n²), 6 step + 6 held rows,
Zipf targets. It computes b in three ways: E = the executed loss (realised softmax residual everywhere), F = the frozen
residual (H1: r = 1/K − e_y, H = J/K), and Theorem R's closed form.

## Verdicts

| Claim | Verdict |
|---|---|
| Theorem R (frozen model) | **Correct.** Proof re-derived. The MC matches at n = 32, K = 64/512, under sign (Adam's first step) and SGD. |
| Main finding (b_⊥ is the executed κ, ~196× at the proxy) | **False for every group behind the final norm** (tok.weight and all hidden groups). **True for norm.weight.** |
| "κ_g/κ_h unchanged only under a pure rescale" | True for norm.weight, where it matters. Moot for the other groups. |
| Theorem O (readout group, no K/n term) | **Correct.** The Gaussian final stream holds in class 𝒫's limit. The executed MC agrees with frozen to 0.1–2%. |
| Theorem S (damped kernel 𝓛) | **Correct in the limit.** It is multivariate Stein after the LLN, i.e. P118 Th 2. Its name collides with the conversion note's Theorem S. |
| Target 2 false (no fixed-V unbiased q^-½) | **Correct.** This is the standard polynomial-in-mixture argument. It holds only for fixed V and sample access to the law. |
| Mehler Q1 + tail | **Correct.** Needs per-variance rescaling; near ρ = 1 (repeated tokens) the bound is just the coefficient tail. |
| Engine spec §7 | **Feasible, but it is a rewrite.** Several code claims are stale. It is still blocked at Ĉ^L for every shipped demo. |
| New statement "report (K−1−D)/n, include b_⊥" | **Reject as written.** Replace with the radial rule below. |

## 1. Theorem R

- C_D⁻¹: (I − 11ᵀ/K)(I + 11ᵀ/(K−D)) = I + 11ᵀ[K − (K−D) − D]/(K(K−D)) = I.
- Trace: range P ⊂ 1^⊥, so tr(P^⊥J) = K − 1 − D.
- E_y r_yᵀΓ = π_𝒟 − 1/K.
- The parity step (iv) holds under H1.

MC, aR / bR (formula) against aF / bF (direct, frozen):

| Case | a: formula vs direct | b: formula vs direct |
|---|---|---|
| W, sign | 1.4283 vs 1.4282 | 4.410 vs 4.374 ± 0.02 |
| W, SGD | – | 1.1072e-3 vs 1.0986e-3 ± 5e-6 |
| W, SGD, K = 512 | – | 6.069e-4 vs 6.100e-4 ± 7e-6 |
| gain, sign | – | 0.032897 vs 0.032885 |

## 2. The main finding fails for groups behind the final norm

**The error is in §2.3.** The answer says the realised residual's first-order correction vanishes by parity. That is true for the Gauss–Newton term only. The network-curvature term is ⟨p − π, R z̈⟩, and its first-order piece is (J f₀/K)·R z̈ with f₀ = R z₀. Both factors are odd under R → −R, so the product is even and survives. Its P^⊥ part is

  ((K−1−D)/(K n²)) σ² ⟨z₀, z̈⟩.

So the executed finite-n K-term is

  **b_⊥^exec = (K−1−D) σ²/(2K n²) · E ∂²_c‖z(c)‖²,**

not (K−1−D) σ²‖ż‖²/(K n²).

Behind an RMSNorm with constant gain and ε → 0, ‖z‖² = n, so ‖ż‖² + ⟨z, z̈⟩ = 0 and **b_⊥^exec = 0**. On the sphere this is exact to all orders in the init-logit scale s: Stein gives E[p_c f_c] = s² E[p_c(1 − p_c)], and ⟨z, ż⟩ = 0 makes R_c ż independent of f_c.

The demos' executed model: experiments/models/llama.py:184-194 (untied `nn.Embedding`, `nn.RMSNorm` with default eps, untied `nn.Linear` head), K = 50304, proxy n = 256 (experiments/demos/PROTOCOL.md:24). The Engine arm keeps the module's base init at the proxy, frontend.py:905-940. So the readout std is 1/√(3n), σ² = n/3, and the init logits have std ≈ 0.58. They do not vanish.

MC (κ = b/a). Columns: E = executed; F = frozen (Theorem R, b_⊥ included); limit = (1/K) τ̄ᵀC⁻¹τ̄, the fixed-K value; F1 = F plus the first-order realised term.

| case | κ_E | κ_F | κ_limit | b_E vs b_F1 |
|---|---|---|---|---|
| W, sign, K = 64, σ = 1 | 0.773 | 3.06 | 0.859 | 1.109 vs 1.111 |
| W, sign, K = 64, σ² = n/3 | 2.51 | 10.1 | 2.80 | 12.21 vs 12.10 |
| W, sign, K = 512 | 0.135 | 2.97 | 0.136 | 0.146 vs 0.145 |
| W, SGD, K = 512 | 0.00219 | 0.0366 | 0.00205 | 3.65e-5 vs 3.70e-5 |
| **gain**, sign, K = 64, σ = 1 | 0.500 | 0.521 | 0.039 | b_⊥ real |
| **gain**, sign, K = 64, σ² = n/3 | 1.22 | 1.70 | 0.126 | b_⊥ real |
| **gain**, sign, K = 512 | 0.658 | 0.698 | 0.0066 | b_⊥ real |
| readout R, sign, K = 64 | 6.59 | 6.60 | – | no K/n term |

What this means for each case:

- **Hidden groups and tok.weight.** The fixed-K limit (PR #291's limit readout, `KAPPA_LIMIT_READOUT`) is the right target. It is within about 10% at n = 32. Adding b_⊥ would overstate κ by 4–20×.
- **Off the sphere (ε = 3).** The radial rule holds only to about 15%. Only the sphere case is exact.
- **norm.weight.** z = γ ⊙ x̂ and z̈ = 0, so b_⊥^exec = (K−1−D) σ² η²/(K n) under sign. It dominates the gain's κ at the proxy. The fixed-K limit is off by 10–100× at K/n of 2–16, and more at K/n = 196.

**Size of the effect at the proxy.** The answer's "≥ γ" (Cauchy–Schwarz) needs D ≪ n. The general bound is γ/(1 + √(D/n))², from λ_max(RᵀPR). The export's trace has N_T = 8192 step rows, so D ≫ 256 is likely. The bound then gives only about 10, so "196" is not established; it is only the order γ.

**Effect on arm (d).** The matched groups are tok.weight, norm.weight and out.weight in both pairs (arm_d_inputs.json).

- **tok.weight and out.weight:** no change.
- **norm.weight:** under sign, b_⊥ depends only on (η, σ, n, K, D). With paired streams it is the same on both sides. So the executed κ_g/κ_h ≈ A_h/A_g. The limit ratio is (B_g/B_h)(A_h/A_g).
  - The two agree only if B_g = B_h, or under a pure Jacobian rescale. Dense → hybrid changes Ĉ^L, which is not a pure rescale.
  - So norm.weight's conversion changes by about B_g/B_h, unless κ includes b_⊥.

Side finding: at the proxy the final gain's curvature is pre-asymptotic. Its leading term is ∝ K/n and vanishes with width.

## 3. Theorems O and S

- **Theorem G's Gaussian final stream (limit):**
  - It is right for the pre-norm skeleton. x^L is the embedding plus a sum of W_o y and W_2 y terms, each a fresh matrix applied once, so each is a G-var.
  - RMSNorm is an LLN.
  - It still holds with O(1)-score heads, because W_o y is Gaussian with the head-averaged kernel.
  - At the proxy there are only 4 heads (n/64), so Ĉ^L does not concentrate. The answer concedes this in §6.
- **Theorem O:**
  - The Stein step E[Z ψ(G)] = Cov · L_ε(Var G) holds for jointly Gaussian variables. The b and a algebra with H₀ checks out.
  - The "identical unlabelled rows" hold under H1. With the realised residual they differ by O(1/√n) sign flips. The MC shows this is negligible (0.1–2%).
- **Theorem S:**
  - The steps are: the LLN over the input coordinate k, then multivariate Stein over δ_j, jointly with β_j, giving 𝓛_bk = E_X[X_b X_k L̄_ε(XᵀΠX)].
  - It needs gradient independence, which holds for an untied zero-mean readout.
  - The t-integral form is standard.
  - Given §2, B_∞ is the executed quantity for these groups, so §3.3's tangent-energy recursion is not needed. It is not the "most valuable next lemma".

## 4. Target 2

The statistic's expectation from V i.i.d. draws of a mixture (1−t)μ₀ + tμ₁ is a polynomial in t of degree ≤ V. q(t)^-½ is not. So no fixed-V estimator is unbiased over that segment.

This is valid as stated: fixed V, sample access only. It does not exclude estimators with a random V (Russian roulette, randomised multilevel, which the answer notes), or ones that use the law's parametric form. Replacements 1–3 are sound as cited; I did not re-derive P115 (52)–(54).

## 5. Engine spec §7

Code claims that are stale or wrong:

- The K×K identity at kernel.py:154-156 is real, but only on #250 (cl-kappa-exact-a). It is not on master or #291.
- On master, `LimitModel._slices` (tp/program.py:517-529) returns views since #260 (tp/slices.py:10). The "≥160 GB of copies" is stale. The todo R2 line repeats it.
- #250's contract.py:329 is the fixed-head-dim refusal. The O(1) random-score refusal is at :343-349.
- #291 is stacked on #277, not on #250. It has no kernel.py, law.py or expectation.py, and kernel_step (#291 kappa.py:224) is not wired to `row_kernels`.

Main changes needed:

1. **A new kernel-state module.** It holds an N×N Ĉ^l per op over T∪H. #250's `Law` / `Family.cov` (law.py:162-215) is the nearest existing piece: Gaussian terms with covariances over rows. Add a Jacobian-Gram adjoint pass to replace #250's per-(j, t) class-seeded backwards (kernel.py:382-410).
2. **Replace the K-sized arrays.** Remove #250 kernel.py:154-156 (p over K, `np.eye(K)`) and `_curvature` (:337, diag p − ppᵀ over K). Use #291's D+1 class types (kappa.py:205-300) plus Theorem R/O.
3. **The Adam 𝓛.** Build it on #250's `expectation.sign_gain` / `damped_derivative_mean` (expectation.py:159, :330).
4. **The b_⊥ term.** It is not computed anywhere. Add b_⊥^exec by the radial rule (closed form for the final gain), not via e_h.
5. **What drops.** Retire the stencil, Richardson extrapolation, particles and three-width path (master kappa.py:304-334, :401, :455-478) for groups computed this way.

Cost:

- The 2.1 GB per N×N float64 kernel at N = 16384 is right.
- The backward pass needs every layer's states, about 10 per block × 4 blocks, so tens of GB unless recomputed. That is still far below 160 GB.
- Rebase risk: #250, #284 and #289 conflict with master's program.py after #260.

**It does not deliver exact κ for arm (d).** All three matched groups need Ĉ^L through QK-norm O(1)-score attention, and through the delta rule on the hybrids. That stays sampled (head law, V_h) or refused.

## 6. Recommendation

- **Arm (d), tok.weight and out.weight:** keep the fixed-K limit readout (#291). It is the executed κ to O(1/n) for these groups.
- **Arm (d), norm.weight:** κ must add b_⊥^exec = (K−1−D) σ² η²/(K n) (sign) at the model's own n, or report Undetermined at K ≫ n.
- **`KAPPA_LIMIT_READOUT`:** state that the limit is accurate at K ≫ n only because the GN and f̈ K/n pieces cancel on the final norm's sphere, and that the cancellation fails for the gain.
- **Engine rule:** derive b_⊥ for any group as (K−1−D) σ²/(2K n²) ∂²‖z‖². This is general, with no special case.
- **Release:** do not adopt the answer's new statement or its Lean `proportional_kappa`. Formalise `theorem_R` only as a frozen-model identity, together with the radial-cancellation identity.
- **Priorities:** drop the tangent-energy recursion from the critical path. The blocker for arm (d) remains Ĉ^L through O(1)-score attention and the delta rule.
