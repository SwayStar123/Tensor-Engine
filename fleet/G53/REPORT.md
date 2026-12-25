# F200-G53: LAMB and LARS batch rules

Verdict: **NEGATIVE** on the claims as stated. Both optimizers have the same batch law; which exponent applies is set
by the regime, not by the inner optimizer.

| claim | verdict | condition |
|---|---|---|
| LAMB lr ~ B | holds only signal-dominated (B ‖μ‖² ≫ c d σ², per entry B μᵢ² ≫ σ²); noise-dominated it is √B | drift-only matching at fixed tokens, below the O(1) relative-step cap |
| LARS lr ~ √B | holds noise-dominated (B ‖μ‖² ≪ c d σ²); signal-dominated it is B | drift and diffusion both matched |

## Engine's current values (master bbf02df, verified core built)

`tests.references.at_matched_horizon(X.transform, SCALE)` on `tests/test_optimizer_references.py`'s iso-horizon family:

- LAMB (`adam_trust`): `lr`, `eps`, `weight_decay` = `Undetermined("transform adam_trust fixed-beta stationary response
  and integrated covariance are underived")`; `one_minus_beta1 = one_minus_beta2 = B^0`.
- LARS (`sgd_trust`): `lr`, `weight_decay` undetermined with the same reason; `eps` None; betas `B^0`.
- (Adam, for scale: `lr = B^(1/2) D^(-1/2)`.)

So the engine claims neither `B` nor `√B`: it states the factor is underived (`relative.py:40`,
`POST_FILTER_NORMALISATION_MEMORY`, `sde._REASONS["incomplete"]`). No file in `tensor_engine/`, `tests/` or `docs/`
holds the two claimed exponents; `docs/papers/lamb.md` records LAMB's √B lr as prose/table only (§4.5, 9a-16), and
`docs/papers/lars.md` §4.4 says LARS states no rule.

## Derivation (fixed state)

Per tensor of d entries, weight W, batch gradient g_t = μ + σ ξ_t/√B. Shipped step (`Relative.execute`):
u = ‖W‖ q/‖q‖, q the inner's filtered step, fixed β₁ (β₂); c = (1−β₁)/(1+β₁).

- Size: ‖u‖ = ‖W‖ at every B (degree 0). Exact.
- LARS, q = m = μ + σ√(c/B) ζ.
  - noise-dominated: ‖m‖ → σ√(cd/B), so J = ∂E u/∂μ = ‖W‖ √B/(σ√(cd)) (1 − O(1/d)): mean step ∝ **B^(1/2)**.
  - signal-dominated: u = ‖W‖ μ̂: **B^0**, no fluctuation.
- LAMB, q = m/√v, v → μ² + σ²/B.
  - noise-dominated: q = μ√B/σ + √c ζ, ‖q‖ → √(cd): the same J as LARS, **B^(1/2)**. The Adam division only whitens σ.
  - signal-dominated: q = sign(μ), E⟨u, μ̂⟩ = ‖W‖ ‖μ‖₁/(√d ‖μ‖₂): **B^0**.
- Integrated covariance, noise-dominated: u is a unit-norm AR(1) direction, Γ = ‖W‖²/(c d) per entry, **B^0**.

lr at fixed tokens D (T = D/B steps), per unit ‖W‖:

- noise-dominated: drift η J T ∝ η D/√B, diffusion η² Γ T ∝ η² D/B. Both fixed give η ∝ **√(B/D)** (Adam's law in
  the engine), consistently; betas B^0. This is what the engine's missing J and Γ would return.
- signal-dominated: drift η D/B, no diffusion: η ∝ **B**, until η reaches the O(1) relative-step stability cap, past
  which no lr compensates the lost steps (LAMB's own "no speedup 64K→128K", LARS's 32K).
- The crossover B* = c d σ²/‖μ‖² moves with the state, so one run crosses regimes; that is a statement to make, not
  an exponent.

Premises: independent per-sample noise, isotropic σ (LARS; LAMB needs only per-entry σᵢ), large d (‖q‖ concentrates),
ε negligible against √v, W frozen over the memory 1/(1−β) (`RELATIVE_WEIGHT_SCALE`), zero decay (as shipped).
`FIXED_MEMORY_RESPONSE`'s corrector drift for weight-relative steps (B(w) ≠ 0) is not addressed here.

## Experiment

`python -m fleet.G53.check` (log: `check.log`, exit 0). Shipped `LAMB.transform.execute` / `LARS.transform.execute`,
torch float64, 32×32 tensor, β = (0.9, 0.999), W and μ fixed, B ∈ {16 … 4096}, 3000 burn-in + 3000 read steps, 3
seeds, drift read against the same noise at μ = 0 (control variate). Gradient noise is Gaussian at the batch-mean
level (no per-sample draws, no network).

| | drift slope vs B (3 seeds) | drift / closed form | ‖u‖/‖W‖ |
|---|---|---|---|
| LAMB noise (snr ≤ 1e-2) | +0.500, +0.499, +0.499 | 0.995–1.001 | 1.000000 |
| LARS noise | +0.500, +0.500, +0.499 | 0.996–1.001 | 1.000000 |
| LAMB signal (snr ≥ 1e6) | −0.001, 0.000, 0.000 | 0.998–1.006 | 1.000000 |
| LARS signal | 0.000, 0.000, 0.000 | 0.997–1.003 | 1.000000 |

Crossover (snr 1e-2 → 1e2, per decade of B): local slopes 0.48, 0.36, 0.12, ≈0 for both.

Not measured: Γ, the lr rule itself (derived from J, Γ; no training run), non-Gaussian or anisotropic noise, the
original LARS (ratio before momentum, not shipped).

## Follow-up (not done here: no engine edits)

Both steps' J and Γ are closed-form under Gaussian innovations (above), the same shape as the sign / norm-gradient
susceptibility certificates in `sde.py`; supplying them would turn the two `Undetermined` lrs into B^(1/2) D^(-1/2)
with the noise-dominance premise stated. Needs the corrector-drift question settled first.
