F200-T06 | DONE | Fixed-beta response of any degree-0 step is a function of the SNR alone: lr ∝ B^1/2 noise-dominated, B^1 signal-dominated, crossover at φ× = T̄(u)/χ; numpy check passes, engine not changed

# Fixed-beta stationary response of degree-0 transforms

Base: master bbf02df. No engine, test or doc edits. Check: `python3 fleet/T06/check_fixed_beta_response.py`
(numpy only, ~2.5 min, exit 0; its output is `check_output.txt`). The engine itself was not run (bare VM), so no
golden cell was re-derived or recounted.

## Setting

Frozen parameter. Gradients g_t = A u + s ξ_t, ξ iid N(0, I), s = σ/√B, entries of u Θ(1). The step is
−lr · T(g_≤t) with betas fixed, T of degree 0 in the gradient history: T(c g) = T(g), c > 0 (sign, Adam with eps zero
or co-scaled, exact polar, the executed quintic (it normalises by ‖G‖_F first), any norm ball's LMO).

- φ = A√B/σ: per-entry, per-step SNR. θ = φ S1/√S2: the filtered state's SNR (S_p = Σ|h_k|^p; an EMA has
  S1/√S2 = √((1+β1)/(1−β1))).
- T̄(v): T on the constant history v (the static direction map), degree 0 on the parameter's space.
- J = E T (stationary mean response), Γ = Σ_j Cov(T_0, T_j) (integrated covariance).

## Derivation

1. **Collapse.** By degree 0, T(A u + s ξ) = T(φ u + ξ): J and Γ depend on (A, σ, B) through φ alone.
2. **Noise-dominated (θ ≪ 1).** J = φ χ u + O(φ³) for odd T, Γ = Γ0 + O(φ²), Γ0 = Γ at φ = 0, Θ(1).
   For T a function of the filter state R ~ N(θ-mean, S2 I), Stein gives χ = (S1/√S2) E[T(Z) Zᵀ].
   If T is equivariant under a group acting irreducibly (signed permutations for entrywise steps, O(m)×O(n) for
   spectral ones), Schur gives E[T(Z) Zᵀ] = c·I, c = E⟨T(Z), Z⟩/n. So χ > 0 whenever ⟨T(z), z⟩ > 0 a.s.
   Monotonicity is not needed: the quintic qualifies (its singular-value map is positive).
3. **Signal-dominated (θ ≫ 1).** J → T̄(u). Linearising, T ≈ T̄(u) + φ⁻¹ Σ_k L_k ξ_{t−k}; the long-run covariance of a
   linear filter is its DC gain squared and Σ_k L_k = DT̄(u), so Γ = φ⁻² DT̄(u) DT̄(u)ᵀ + o(φ⁻²). Euler: DT̄(u) u = 0,
   so only noise transverse to u survives. Entrywise steps have T̄ = sign, DT̄ = 0: Γ = o(φ⁻²) (sign: exponentially
   small; Adam: the filter h − h2 has zero DC gain).
4. **lr.** N = D/B steps; drift lr·N·J, diffusion lr²·N·Γ. Drift matching: lr ∝ B / (D J(φ)), so along batch at fixed
   A, σ, D the local exponent is e(φ) = 1 − ½ dlog J/dlog φ.

| regime | J | Γ | lr (drift) | diffusion at that lr |
|---|---|---|---|---|
| θ ≪ 1 | φ χ | Γ0 | B^1/2 D^-1 σ/A | Γ0 σ²/(χ² A² D): no B |
| θ ≫ 1 | T̄(u) | φ⁻² ‖DT̄(u)‖² | B D^-1 | ‖DT̄‖² σ²/(T̄² A² D): no B |

   In both regimes the drift-matched lr also holds the diffusion fixed along batch. Along duration it does only on the
   iso-horizon family A ∝ σ D^-1/2 (noise-dominated; then lr ∝ (B/D)^1/2, the engine's existing rule); the
   signal-dominated regime has no joint limit along D at fixed A (drift only, diffusion ∝ 1/D).
5. **Crossover.** The asymptotes meet at φ× = |T̄(u)| / (χ|u|), i.e. B× = B_simple · (T̄/χ)² with B_simple = σ²/A².
   A fixed filter lowers it by S2/S1² = (1−β1)/(1+β1). Sign: J = erf(θ/√2) exactly, B× = (π/2) B_simple (1−β1)/(1+β1).
   The engine's dominance premise compares B with B_simple; for a fixed-memory degree-0 step the comparison is θ.

Reductions: exact-polar and quintic Muon give B^1/2 then B^1 (the known Muon result); Adam (eps = 0) gives the
engine's slope-1 response at small φ (lr ∝ (B/D)^1/2 under weak force) and sign's plateau at large φ.

## Check (β1 = 1/2, β2 = 4/5; 6,000 chains × 256 steps per SNR, 13 SNRs from 0.025 to 512)

| transform | exponent, lowest / highest SNR | c | φ× predicted / exponent ¾ measured | φ²Γ at 512 / ‖DT̄(u)‖² |
|---|---|---|---|---|
| sign | 0.503 / 1.000 | 0.798 (√(2/π)) | 0.72 / 0.80 | 0 / 0 |
| ℓ2 LMO | 0.501 / 1.000 | 0.4705 (closed form) | 0.61 / 0.61 | 0.734 / 0.750 |
| exact polar 3×4 | 0.502 / 1.000 | 0.433 | 0.60 / 0.58 | 3.829 / 3.832 |
| quintic 3×4 (executed) | 0.501 / 1.000 | 0.400 | 0.61 / 0.59 | 17.29 / 18.20 |
| Adam, eps 0 | 0.501 / 1.000 | n/a | n/a | boundary term only |

All 52 checks pass at tolerances fixed before the first run. Also checked: collapse (A, s scaled by 7, same seed);
J ∥ u; sign's erf on the whole grid and its arcsine Γ0; Adam's φ²Γ equals the finite-window boundary term of a
zero-DC-gain filter.

Negative controls, each failing as planted: heavy ball (degree 1) gives exponent 1, not ½, and breaks collapse; Adam
with a fixed eps breaks collapse; sign under Rademacher noise has J = 0 (the Gaussian premise is needed).

Two script bugs were fixed after the first run (a missing |u| in sign's closed form; the batch sweep now varies s at
fixed A so the degree-1 control is tested). The grid was extended from 32 to 512 because the quintic's φ²Γ had not
converged (15.3 at 32); tolerances were not changed.

## Caveats

- The quintic's saturated covariance sets in near φ ≈ 100 (polar: ≈ 4) and is 5% under its Jacobian value at 512
  (tolerance 6%); its plateau T̄(u) is not the polar factor.
- χ = c·I needs isotropic Gaussian innovations. For anisotropic Σ its positivity is not derived; the 2026-10-31
  finding (a pointwise sign change of the quintic's Jacobian on a bad-spectrum ray) is untouched.
- Frozen parameter only: the moving-parameter corrector drift stays assumed (`FIXED_MEMORY_RESPONSE`).
- One full-rank 3×4 mean was run; a low-rank mean's crossover (spectral, not per-entry) was not examined.
- Adam's c has no closed form here (T is not a function of the first-moment state alone); only its exponents, collapse
  and zero DC gain are checked. `muon_rms`, `balanced` and `shampoo` were not executed.

## Claim statement (proposed, not added)

`degree_zero_fixed_memory_response`: let T be measurable, degree 0 and odd in the gradient history, with fixed
summable filters, and ξ iid N(0, I). Then (a) J and Γ are functions of φ = A√B/σ; (b) if T reads a filter state and is
equivariant under a group acting irreducibly with ⟨T(z), z⟩ > 0 a.s., J = φ (S1/√S2) c u + O(φ³) with
c = E⟨T(Z), Z⟩/n > 0 and Γ → Γ0; (c) if T̄ is C¹ at u, J → T̄(u), φ²Γ → DT̄(u) DT̄(u)ᵀ and DT̄(u) u = 0. Hence the
drift-matched lr batch exponent is ½ as φ → 0 and 1 as φ → ∞, with diffusion batch-free in both.

## Code location and the refusal replaced

- Decision: `formal/TensorEngine/Core/TimeProgram.lean:268` (`gate`); line 274 refuses `.underived` when
  `g.1 == 1 || v.isNone || i.monotone != some true`. Rendered at `tensor_engine/sde.py:874-877`
  ("transform {name} fixed-beta stationary response and integrated covariance are underived").
- Replace, for grade (0, 0) under Gaussian innovations:
  - `i.monotone != some true` by a declared premise "equivariant, aligned readout" (b). This is quintic Muon's cause
    (todo O10); whether it is also `dual`'s, `muon_rms`'s or `balanced`'s was not traced.
  - `v.isNone` off the weak-force mode (`prepare`, line 486) by a signal-dominated reading: mean response exponent 0,
    covariance exponent that of φ⁻² (absent for entrywise readouts), lr ∝ B/D stated as a drift-only rule.
  - New forms beside `Forms.fixed_mean_response` / `Forms.fixed_integrated_covariance`; `two-moment dominance`
    compares θ, not B with B_simple, for fixed memory.
- Stays refused: degree-1 fixed-memory steps (`g.1 == 1`), anisotropic covariance, the band around θ = 1.
