# F200-X08 blind derivation (written before reading `tensor_engine/sde.py` or any engine output)

## Conventions

- `B` = batch size, `D` = training duration in samples seen (epochs); steps `T ∝ D/B`.
  If the engine's `D` is steps at fixed `B`, the D-exponents are unchanged; if its B-axis holds steps fixed
  (not epochs), substitute `D → D·B` in every formula below.
- Per-step gradient `g + ξ/√B`, noise covariance `Σ/B`. "Noise-dominated": `|g| ≪ σ/√B` per coordinate.
- Target: the same continuous-time SDE when `B` changes (drift time and temperature both fixed), the same drift
  time when `D` changes (temperature then falls like `1/D`: a longer run is a finer, colder discretisation).
- Memory classes for `β`: *fixed* (`β` constant in steps), *slow* (memory constant in continuous time, i.e.
  `1-β ∝` time per step).
- Exponents are the same for every parameter group of the 2-layer MLP and of the transformer: batch and duration
  act on the optimizer's noise model, not on width/depth structure. The only structural exception I expect is a
  group whose data exposure differs from `B` (sparse rows: embeddings, MoE experts), which replaces `B` by its
  own effective batch but keeps the exponents.

## Derivation

**SGD.** `Δθ = -η(g + ξ/√B)`. Time `t = ηk`: drift `-g dt`, diffusion `η/B`. Fixed SDE: `η/B` const and `ηT`
const, so `η ∝ B`, `T ∝ 1/B` (fixed epochs: consistent). Duration: `ηT` const gives `η ∝ 1/D`.
Coupled weight decay is a drift coefficient: `λ ∝ B⁰D⁰` (`ηλT` const).

**SGD + momentum** (`v ← βv + g`, `θ ← θ - ηv`, effective lr `η/(1-β)`). Fixed `β`: as SGD. Slow `β`:
`1-β ∝ B/D` and `η_eff ∝ B/D`, so raw `η ∝ (B/D)²` (EMA-form momentum `v ← βv + (1-β)g`: `η ∝ B/D`).

**Adam** (noise-dominated). `√v ≈ σ/√B`, update `≈ η√B g/σ + η ξ/σ`. Time `t = η√B k`: diffusion `η/√B`.
Fixed SDE: `η ∝ √B`, `T ∝ 1/B` (consistent). The momentum average does not change the noise integral (linear),
so this holds for every `β1` class. `ε` is added to `√v ~ σ/√B`: `ε ∝ B^{-1/2}`, and `v` does not depend on
duration: `ε ∝ D⁰`. Slow memory: `1-β1, 1-β2 ∝ B/D`. Decoupled decay (`θ ← θ - ηλθ`): `ηλT` const, so
`λ ∝ B^{1/2} D⁰`; independent decay (`θ ← θ - λθ`): `λ ∝ B/D`; coupled L2 (through the normaliser, a drift
term like `g`): `λ ∝ B⁰D⁰`. Signal-dominated Adam: `η, ε ∝ B⁰`.

**Lion** (`sign` of an EMA with memory `n = 1/(1-β)` steps). Noise-dominated: `E sign(m) ≈ c·g√(Bn)/σ`, the
sign noise is `O(1)` per step and correlated over `n` steps (the sign saturates, unlike Adam's ratio).
Time `t = η√(Bn) k`, diffusion `η√(n/B)`.
- fixed `β`: `η ∝ B^{1/2} D^{-1}`, decoupled `λ ∝ B^{1/2} D⁰`.
- slow `β` (`n ∝ D/B`): temperature `η√(n/B) ∝ η√D/B`; batch at fixed SDE gives `η ∝ B¹`; duration at fixed
  drift time `η√(Bn)T ∝ η D^{3/2}` gives `η ∝ D^{-3/2}`; decoupled `λ ∝ 1/(ηT)`: `λ ∝ B⁰ D^{1/2}`.
- no `ε`. Signal-dominated: `η ∝ B⁰`.

**Muon** (matrix sign of the momentum). Scale-invariant with a saturating nonlinearity, so the Lion analysis
applies entrywise in the singular basis: fixed `β`: `η ∝ B^{1/2} D^{-1}`, `λ ∝ B^{1/2}`; slow `β`: `η ∝ B¹ D^{-3/2}`,
`λ ∝ B⁰D^{1/2}`. Any `ε` in the normalisation tracks `‖M‖ ~ σ/√(Bn)`. Signal-dominated (low-rank signal above the
noise bulk, common for Muon): `η ∝ B⁰`.

## Predicted table (noise-dominated; `x^a` entries are exponents of `B`, `D`)

| optimizer | β class | lr | ε | weight decay | 1-β1 | 1-β2 |
|---|---|---|---|---|---|---|
| SGD | – | B¹ D⁻¹ | – | coupled: B⁰D⁰ | – | – |
| SGD+mom | fixed | B¹ D⁻¹ | – | B⁰D⁰ | B⁰D⁰ | – |
| SGD+mom | slow | B² D⁻² (EMA form B¹D⁻¹) | – | B⁰D⁰ | B¹D⁻¹ | – |
| Adam(W) | fixed | B^½ D⁻¹ | B^-½ D⁰ | decoupled B^½ D⁰ | B⁰D⁰ | B⁰D⁰ |
| Adam(W) | slow | B^½ D⁻¹ | B^-½ D⁰ | decoupled B^½ D⁰ | B¹D⁻¹ | B¹D⁻¹ |
| Lion | fixed | B^½ D⁻¹ | – | decoupled B^½ D⁰ | B⁰D⁰ | B⁰D⁰ |
| Lion | slow | B¹ D^-3/2 | – | decoupled B⁰ D^½ | B¹D⁻¹ | B¹D⁻¹ |
| Muon | fixed | B^½ D⁻¹ | (B^-½) | decoupled B^½ D⁰ | B⁰D⁰ | – |
| Muon | slow | B¹ D^-3/2 | (B⁰D^-½) | decoupled B⁰ D^½ | B¹D⁻¹ | – |

Least certain: the Lion/Muon slow-memory rows (sign saturation argument), and Adam `ε` in `D`.
