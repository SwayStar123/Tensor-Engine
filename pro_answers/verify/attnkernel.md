# Referee: `attnkernel-fable.txt` (attention / QK-norm / delta-rule kernel, arm (d)), 2026-11-20

My own scripts: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_attnkernel/`
(`chaos.py`, `sweep.py`, `hd.py`). I did not reuse the answer's `hard2_check*.py`.

## Verdicts

| Claim | Verdict |
|---|---|
| T1: pair moment is 2T+1-dimensional (T for a single row) | **Correct.** Given the query Gram G (3 numbers), the scores are Gaussian with covariance G ⊗ Ĉ, and softmax shift invariance removes one dimension per row. Trivial, but right. |
| "Pair moments aren't needed at all" | **Overstated.** They are not needed for a *bounded-error closure*. The remainder R is still a pair quantity, so exact values still need them. The answer concedes this in §3. |
| T2 Price, T3 Cameron–Martin and its envelope | **Correct.** Re-derived: ∂Ψ/∂G₁₂ = Σ Ĉ_{ss'} E[∂_sΦ ∂_{s'}Φ'], with Jensen for the lower bound and AM–GM for the upper. |
| Theorem D: form | **Correct.** Proof gap: oddness in v alone does not kill the even chaoses (v·q is chaos 2). It also needs p to be even under (q, k) → −(q, k). Then deg_v is odd and deg_{qk} is even, so m is odd. The 1 : ½ : ½ ordering weights, the factor d (O(d) invariance gives δ_ab), the Stein forms of t, x, w, and the size-bias identity for t all check out. ρ* as stated is a valid upper bound on the true canonical correlation (max over the q, k, v families). |
| Theorem D: remainder ≤ ρ*⁵√(E_rE_r') | **Correct** given Gebelein/Mehler (standard). It held in all 15 of my cases. |
| Theorem D: "1e-4 at score scale 1" | **Kernel-specific; false in general** (table below). It holds for weakly cross-correlated or token-like kernels: 1e-5 to 3e-4. On near-copy sequences (many canonical correlations ≈ 0.9) the residual is 6–7e-3, 3% of Y, at both d = 16 and d = 64. |
| N1: zero radius in θ | **Correct.** tanh²'s coefficients satisfy \|c_k\|^{1/2k} → 2/π, while (2k−1)!! grows factorially. Differentiation under the integral is valid because tanh² has bounded derivatives. |
| QK-norm: analytic for \|τ\| < π/(2√d) | **Correct as a lower bound on the radius.** The partition sum stays in a half-plane. For T = 2 the endpoint singularity makes it sharp, so "only" is plausible but not proved. The τ-region is really a strip; the Taylor disc is what fails at τ = 1. h_d checks: MC 0.29779 ± 2e-4 vs 0.29787 (d = 64, ρ = 0.3), and 0.77134 vs 0.77135 (d = 6, ρ = 0.8). |
| Delta rule has no exact forward kernel | **"Not found", not proved impossible.** D1 (gate factorisation) and D4 (λ = 1 − E[β(2−β)]/d) are correct. This agrees with the refusals at `delta_rule.py:1048` and `:1094` on `cl-kappa-exact-a-2`. |
| **D5: KDA's limit kernel is random; "exact κ" is a random variable** | **Mechanism right, conclusion wrong for the engine's κ** (§1). |
| Cheapest certified estimator | **Sound per layer, vacuous through depth.** T6's own constant is ≈ 28 per attention layer. Over the demos' 4 layers that compounds to ≳ 28³ ≈ 2e4. A useful bound on Ĉ^L then needs per-layer errors ≲ 5e-7, three to four orders below the chaos-5 bound (1e-3 to 2e-2). It is a good *estimator*, not a certificate. |
| Engine spec | **Feasible in principle, but unblocks no arm (d) quantity as written** (§3). |

## 1. D5 against the code

- **The sharing is real.** `experiments/models/llama.py:76`: `f_down = Linear(width, head_dim)` is one matrix per layer. `f_up = Linear(head_dim, heads·head_dim)`. Every head's per-channel decay reads the same ζ = f_down z.
  - At fixed d = 64, the heads average over f_up's rows given ζ, but not over ζ.
  - The decay kernel is σ_U² ζζᵀ, a rank-d Wishart. Its diagonal has relative spread √(2/d) = 0.18 whenever ζ is Θ(1). This is correct.
- **In the Engine's own parameterization, ζ vanishes at init.** The engine derives `f_down` as output-like with init_std n⁻¹ (`experiments/demos/PROTOCOL.md:62` and `:322`). So ζ = O(r^{-1/2}), and in the limit the init decay is the constant bias. In the limit at init, KDA therefore has the same decay as GDN with a constant gate.
  - The branch handles this explicitly (`cl-kappa-exact-a-2:tensor_engine/primitives/linear.py:712-737`). A fixed-output readout is zero at r⁰ when its CLT order is below r⁰, and *refused* at order 0 ("a fixed tensor random at init"), which is exactly D5's case.
  - So the kernel path neither treats the decay as deterministic-random nor ignores D5. In the Engine limit at init, there is nothing random to treat.
- **Where D5 does hold in the Engine limit (my derivation, not in the answer):** after `f_down`'s own step.
  - g_ζ = f_upᵀ g_u is a CLT readout onto d coordinates, with U independent of g_u at init because ζ → 0. It is a random Gaussian d-vector, so Δζ, and with it the decay change, has a rank-d random Gram.
  - The branch refuses this backward (`linear.py:760`, "a gradient into a fixed tensor … Z-dot not derived").
  - Master's particle path samples it per replica. `tp/kappa.py` then averages b and a over replicas, so it estimates E_Γ[b]/E_Γ[a]. That is the init-averaged κ, a well-defined number. "Ill-posed as a number" is too strong: the per-seed κ is random, the init-averaged one is not.
  - Master's 1/V particle-bias analysis (`KAPPA_PARTICLE_BIAS`) silently assumes a deterministic limit. Here the replica spread does not shrink with V. That should be stated.
- **Effect on arm (d)'s κ ratios: none at leading order.**
  - The matched groups (tok, norm, out) are stepped per group, and none moves ζ at leading order. tok's step reaches ζ only through f_down's n⁻¹ rows: a CLT term O(r^{-1/2}), and its alignment part is subleading.
  - f_down and f_up are "unmatched" in `arm_d_inputs.json` (left at zero-shot), so their random κ never enters a ratio.
  - Every arm (d) κ is currently undetermined anyway (`KAPPA_PARTICLE_BIAS`, K/N = 6.14).
- **At the proxy (r = 1) the effect is large, as a finite-width gap.**
  - With the module's base init (uniform, std 1/√(3·fan_in)), ζ_j has std 0.58 and the decay logit has std 0.33 about −4. The per-channel decay then spans ≈ 0.88–0.94, and lag-16 retention spans 0.14–0.35 (0.24 at the bias).
  - The TP limit drops this as r^{-1/2}. It belongs with the 1/heads gap the answer already concedes.
- **Engine KDA coefficients more broadly:** the exponents are unaffected. The random Gram is Θ(1) almost surely, and the n⁻¹ readout exponent is exactly what removes it at init. `POOLED_GATE_ENERGY` (`delta_rule.py:118`) already states the bottleneck's persistent, unequal channel laws for the init RMS constant. What is missing is a statement that the KDA limit after a step is random, plus a replica-spread rule in `tp/kappa.py`.

## 2. Theorem D, re-run (T = 6, θ = 1, softmax; Y − Y1 direct by MC with 3e5 draws, coefficients from 3e5 independent draws per row)

| kernel | d | ρ* | Y | Y − Y1 | Y3 | residual | bound |
|---|---|---|---|---|---|---|---|
| copy-like, mix 0.3 | 16 / 64 | 0.70 | 0.0617 | 1.09e-2 ± 6e-5 | 1.07e-2 / 1.10e-2 | 1.2e-4 / 1.3e-4 | 2.9e-3 |
| copy-like, mix 0.6 | 16 / 64 | 0.96 | 0.198 | 3.29e-2 / 3.33e-2 | 3.16e-2 / 3.21e-2 | 1.3e-3 / 1.2e-3 | 1.3e-2 |
| copy-like, mix 0.9 | 16 / 64 | 0.97 | 0.220 | 6.90e-2 / 6.99e-2 | 6.23e-2 / 6.37e-2 | **6.6e-3 / 6.2e-3** | 1.8e-2 |
| tokens, c = 0.3, V = 50 (repeats) | 16 / 64 | 1 | 0.364 | 6.17e-3 ± 4e-5 | 6.07e-3 / 6.01e-3 | 1e-4 / 1.6e-4 | 8.3e-3 |
| tokens, c = 0.3, V = 8 | 16 / 64 | 1 | 0.346 | 3.5e-3 | 3.46e-3 / 3.50e-3 | 1e-5 / 4e-5 | 6e-3 |
| tokens, c = 0.6, V = 8 | 16 / 64 | 1 | 0.690 | 1.15e-2 | 1.12e-2 / 1.14e-2 | 3e-4 / 2e-4 | 1.3e-3 |

- **QK-norm** (copy-like, mix 0.9, 2e4 draws): residual 1.7e-2 at d = 16 and 6.7e-3 at d = 64, both under the bound. x ≈ 0, as claimed.
- **θ = 2** (d = 16): residual 3e-2 against a bound of 8e-2.
- **O(1/d) terms:** the qq and kk terms fall roughly as 1/d (kk 6e-4 → 1.5e-4).
- **Repeated tokens are the generic case** at block 0, and they make Ĉ_𝒦 singular. The pseudo-inverse is required: a 1e-9 ridge gave garbage and negative E_r. With ρ* = 1 the bound is just √(E_rE_r') and does not decay.
- **The certified bound can exceed the whole correction:** for tokens with c = 0.3, the bound (8e-3) is larger than Y − Y1 (6e-3).

## 3. Engine spec

- **Line references are right** on `cl-kappa-exact-a-2`:
  - `contract.py:373` (kernel) and `:385` (fixed-axis refusal).
  - `softmax.py:225` and `:237-238`.
  - `delta_rule.py:1048` and `:1094`.
- **Plumbing is feasible.** `Recursion.image` (`law.py:681`) reads only `gram(x, x, over)` of its input. A moment-only law for an attention output consumed by a fresh W_o would therefore serve the forward.
  - But it is not "a backend beside `Quadrature`". The randomness starts at the per-head contraction (`contract.py:385`) and runs through rms_norm, rotary and softmax to `attend`. It needs a new head-particle law, carried op by op, of which this is the attention instance.
- **It unblocks nothing on the demos as written:**
  - Every demo attention applies RoPE unconditionally (`llama.py:53`; PROTOCOL:30), and the spec excludes RoPE.
  - Even with RoPE's plane-block coefficients, it gives only the *dense side's* Ĉ^L, hence out.weight and norm.weight on side A.
  - tok.weight needs the backward 𝒯, which is not derived.
  - Both hybrid sides stop at the delta rule.
  - Result: **zero complete arm (d) ratios** in either pair, and nothing certified through depth (the T6 compounding above).
- **Cost** (B·V·T³ + 3B²T⁴ ≈ 2.5e12 + 2e11 per layer) is fine. The full w-term at N·T³ is 4.3 GB, so bound it as the answer suggests.

## Recommendation

- **Do not adopt D5 as stated.** Adopt instead: "a fixed-size readout shared across particles has a random limit when its output is Θ(1). The engine's n⁻¹ readout removes it at init (`linear.kernel` refuses the Θ(1) case). After the readout's own step, the bottleneck's Gram is a random rank-d Wishart. κ for such groups is the init-averaged E[b]/E[a], with replica spread that does not vanish with V."
  - Add that to `tp/kappa.py`'s particle-bias statement.
  - Record the proxy-vs-limit decay spread (logit std 0.33) as a finite-width gap.
- **Keep Theorem D as an uncertified estimator and control variate**, with the chaos-1 Lean statement (§9) as the first formal target. Do not ship it as a certified bound until T6's depth compounding is sharpened.
  - The most valuable next lemma: a Lipschitz constant for the residual block's kernel map that does not compound by ≈ 28 per layer (for example, after removing the shift direction).
- **Arm (d)'s real blockers are unchanged:** RoPE coefficients, the backward 𝒯 through random-score attention, and the GDN/KDA forward kernel at fixed d_k. Prioritise the delta rule: without it neither pair has a ratio.
