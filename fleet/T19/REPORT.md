# F200-T19: deterministic equivalents for a drawn step's spectrum

Status: **DONE**, with one negative: SOAP's 1.05 / 1.30 / 2.05 are not random-matrix constants.
Check: `python fleet/T19/check_spectrum.py` (numpy only, 9 s, seed 19; output in `check_output.txt`): 45 checks
pass, 9 of them negative controls that must miss. Nothing in the engine, tests or docs is edited.

## Model

G = Σᵢ θᵢ uᵢ vᵢᵀ + τ Z, Z an n × m iid N(0, 1) matrix, n = fan_out ≤ m = fan_in, c = n / m, τ = σ / √B,
tᵢ = θᵢ / (τ √m) = θᵢ √B / (σ √m). It is a full-rank batch (`FULL_RANK_GRADIENT`); a rank-capped batch (B below
the fans) is a product (1/B) Δᵀ X, not this model, and none of the results below cover it.

## Claims (each checked numerically; none is formalised)

1. **Spectrum.** The singular values of G / (τ √m) fill the Marchenko–Pastur bulk [1 − √c, 1 + √c]; a spike with
   t > c^¼ gives an outlier ρ = √((1 + t²)(c + t²)) / t with squared alignments 1 − c(1 + t²) / (t²(t² + c)) (left)
   and 1 − (c + t²) / (t²(t² + 1)) (right); below c^¼ it is buried. In batch terms the signal emerges at
   B* = σ² √(nm) / θ². (Benaych-Georges–Nadakuditi 2012, quoted from memory, confirmed here to 1–2%.)
2. **Row-space share** (n < m). For the spike's input direction v, ‖P_row(G) v‖² = (c + t²) / (1 + t²): c with no
   signal, 1 as t → ∞. Derived here: Woodbury on the Hermitian dilation gives vᵀ z (z² − GᵀG)⁻¹ v =
   φ̃ / (1 − t² φ φ̃), φ φ̃ → −1 at z = 0, so the null space holds (1 − c) / (1 + t²). Matches to 0.006.
3. **Kept signal.** uᵀ polar(G) v = ∫ dν, ν = Σᵢ ⟨u, ûᵢ⟩⟨v̂ᵢ, v⟩ δ_{sᵢ}, with ∫ s / (z² − s²) dν =
   t φ φ̃ / (1 − t² φ φ̃): the outlier's a_u a_v plus a bulk integral (the bulk carries 10–40% of it at t ≤ 2). Sanity
   ∫ s dν = t holds to 1e-4; the measured share matches to 0.006 at t = 0.5 … 4.
4. **Muon's quintic.** ‖NS₅(G)‖_F² / n = ∫ p₅(x / √(n + Σt²))² dμ_MP(x) + outliers / n. It is 0.82 at a square
   n = 256 (the hard edge leaves singular values the quintic does not lift), 0.91 at c = ¼, and falls with a strong
   spike (0.84 at t = 40, 0.75 at n = 1024, t = 60), since ‖G‖_F normalisation pushes the bulk down the quintic.
   Matches to 0.002.
5. **SOAP, step one.** In exact arithmetic the step is U diag(s / (s + ε)) Vᵀ, ‖·‖_op ≤ 1 for *any* spectrum, MP
   included: the spectrum cannot produce an excess. **Negative:** 1.05 / 1.30 / 2.05 are not derivable from RMT. In
   numpy the SVD basis gives 1.0000; a float64 `eigh` basis gives 1.0000 at ε = 1e-8 s_typ and an excess only at
   ε ≤ 1e-12 s_typ, with C = excess · ε / (u n s_max) between 0.15 and 2.7 (not a constant, not reproduced as
   1.05 / 1.30 / 2.05); float32 `eigh` saturates (16 at n = 128, 30 at 512). This agrees with findings 2026-11-19
   (eigh roundoff); `docs/todo.md:2162` still says "cause open" and is stale against it.
6. **SOAP, noisy regime, step two.** A fresh Gaussian draw rotated by step one's basis is iid Gaussian, so the
   step is ±√(1 + β₂) / (1 + β₁) entrywise with iid signs and ‖·‖_op → (√n + √m) √(1 + β₂) / (1 + β₁) (Bai–Yin):
   0.96 and 0.98 of it at n = 128, 512. This is `EIGENBASIS_DIAGONAL_GRADIENT`'s "√r above U Vᵀ" with its
   constant, for pure noise only.
7. **AdaMuon.** For a delocalised spike, Sign(G) is again a spiked model: mean kernel erf(α ξ η), α = t / √(2n),
   effective spike √n E[2α ξ² / √(π(1 + 2α² ξ²))] over a noise scale √(1 − E erf²); as α → 0 the spike is √(2/π) t,
   so sign costs π/2 in batch at the threshold. Matches to 0.02. Flat window in this model: Sign(G) is bulk-dominated
   (stable rank n / (1 + √c)²) while t ≪ √n, i.e. θ √B / σ ≪ √(nm), and collapses to Sign(S) (stable rank Θ(1),
   measured 0.0018 n) once the signal dominates entrywise.

Negative control: a flat-spectrum gradient (Haar U Vᵀ) misses every MP prediction (s_min / s_max 1 vs 0.33, E s⁴ 1
vs 1.25, row-space share c vs 0.85, quintic energy 1.146 = p₅(n^-½)² vs 0.84), and in a degenerate `eigh` basis
SOAP's step on it is dense (‖·‖_op 30 at n = 256).

## Premises and code locations

| premise | location | result in this model |
|---|---|---|
| `orthogonal_flat_spectrum` | `assumptions.py:3422`, `newton_schulz.py:238` | Not discharged. The exact polar is flat for any spectrum; the quintic's energy is the integral in claim 4, off 1 by 9–25% at the sizes tried, and the "energy 1 ± 0.1" control fails at the square hard edge. |
| `row-space share` | `assumptions.py:1784` | Discharged for the signal direction: (c + t²) / (1 + t²) ≥ c = r / s, the stated "r / s or more" with its lift. Width-uniform iff c or t stays Θ(1). |
| `flat_gradient_spectrum`, `spectrum_sized_eps` | `assumptions.py:3431`, `:3438` | Refined, not discharged: s_typ = τ √m is exact for the bulk, but the spread is (1 + √c) / (1 − √c), unbounded at c = 1. |
| `eigenbasis_diagonal_gradient` | `assumptions.py:3452` | Its excluded noisy regime gets a constant at step two (claim 6); later steps and signal + noise are not derived. |
| `damping_above_roundoff` | `calculus.py:2332` | Untouched: its C is numerical, not spectral (claim 5). |
| `sign_term_count` | `update_norms.py:434` | The full-rank end is quantified (claim 7). The fixed-count window j*_K(k) with geometric lags is a noise-free kernel problem this model does not reach: still open. |
| `own-frame gap`, `dictionary frame gap`, `depth cone geometry` | `assumptions.py:3406`–`3420` | Not addressed: they constrain input Grams and block maps, not a step's spectrum. |

## Limits

- Gaussian iid noise at a full-rank batch; real gradient noise is a product of backward signals and inputs.
- One seed per configuration (4–6 draws averaged where stated); tolerances are fixed in the script, not calibrated
  against a null.
- Claims 2, 3 and 7 are derived here and unrefereed.
