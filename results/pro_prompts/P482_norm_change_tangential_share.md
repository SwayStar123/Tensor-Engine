# P482 A norm's input change keeps a tangential share

Lean 4 + Mathlib statements against the shipped engine (`formal/TensorEngine/`). Goal: certify the norm's change rows
`('norm', 'delta', 'rms_norm_output', 0, role)` (roles `dx0-x0`, `dx0+sigma-x0`, `dx0`, `dx0+sigma`, `1`, `sigma`;
`tensor_engine/claims/positivity.py`), today `upper_only` because the norm removes a radial change `dx = c x`.
In the what-if they block 164 coefficients of `deep_transformer` (86 exponents, 39 lr, 39 wd). With the rows attained,
those 164 chains move to the next blocker (`call 87: divisor rests on attained divisors at attn`).

## Already proved (`Proofs/Core/NormEntries.lean`)

    perp x d i := d i - (Σ j, d j * x j) / (Σ j, x j ^ 2) * x i        -- d's part orthogonal to x

    rmsnorm_change_perp : 0 < ms(x+d) + eps →
      ms(perp x d) / (ms(x+d) + eps) ≤ ms(rmsnorm eps (x+d) - rmsnorm eps x)         -- every eps
    rmsnorm_change_share : 0 < ms(x+d) + eps → c * ms d ≤ ms(perp x d) →
      c * ms d / (2 ms x + 2 ms d + eps) ≤ ms(rmsnorm eps (x+d) - rmsnorm eps x)
    rmsnormGain_change : (∀ i, γ ≤ |G i|) → 0 ≤ γ → γ² · ms(Δ rmsnorm) ≤ ms(Δ rmsnormGain)
    layernorm_change : Δ layernorm = Δ rmsnorm at (centre x, centre d)
    flat_change_share : 0 < n → (∀ i, |s i| = ρ) → ρ² (1 - (Σ|x_i|)² / (n Σ x_i²)) ≤ ms(perp x s)

So each row is attained (two-sided, saturating at 1 above the floor, `ms d / eps` on it) once the **tangential share**
holds at that norm and change channel, with `ms x` (above) and `ms dx` (below) at their exponents with high probability
and the gain bounded below (`γ ≤ |G_i|`: exact for a constant init gain, a premise for a grown one; the gain's own
update is the separate `passthrough mu` row).

**Share-free floor case (to prove, R1):** on the floor no share is needed. With `ms x ≤ C eps` and
`ms(x+dx) ≤ C eps`, the map `v ↦ v / sqrt(ms v + eps)` has a symmetric Jacobian with smallest eigenvalue
`eps / ((C+1) eps)^{3/2}` on that convex ball, so `ms Δ ≥ ms dx / ((C+1)^3 eps)` for a radial `dx` too. State and prove
this against `Ops.rmsnorm` (via `⟨f b - f a, b - a⟩ ≥ m |b - a|²`).

## Needed (S): the tangential share

For each norm op with input `x` (its init value at one position, `n` entries over its statistic group) and the change
`dx` the certificate replays on a channel (step 1; Adam read as the sign update `dW = -ρ sign(G)`, `Core/Attained.lean`'s
`oneHotUpdate` note), there is `c ∈ (0, 1]` free of every scaling axis (width, depth, batch, duration) such that

    P( ms(perp x dx) ≥ c · ms(dx) ) → 1        (rms statistic)
    P( ms(perp (centre x) (centre dx)) ≥ c · ms(dx) ) → 1        (layer statistic: also bounds the mean part)

as `n → ∞`, uniformly in depth, batch and duration. A statement in expectation needs a matching control of `ms(x + dx)` (the proved bound divides
by it): prove either the in-probability form, or `E[ms(perp x dx) / (ms(x+dx) + eps)] ≥ c' E[ms dx] / (E ms x + E ms dx
+ eps)`.

S is false without structure (a learned scalar on the stream makes `dx = dα · x`, radial; the row must stay upper-only
there), so the proof has to be a per-row decision on the graph that the verified core can make.

## Routes

1. **Flat changes, rms statistic only (done up to the init law).** For a layer statistic `centre(s)` is not flat and
   `s = (ρ, …, ρ)` is removed entirely, so there the share of the centred input and change is a separate question. A
   norm reading a lookup's change directly (e.g. `embed_norm` in the
   normalized stream): `dx` is flat (`|dx_i| = ρ`, wherever every `G_i ≠ 0`), so by `flat_change_share` S follows from
   the **init dispersion** of a Gaussian lookup row: for `x` with iid `N(0, σ²)` entries,
   `P((Σ|x_i|)² / (n Σ x_i²) ≤ 1 - c) → 1` for each `c < 1 - 2/π` (LLN, `E|z| = σ √(2/π)`). Prove this. The decider is
   then `Lookup.selects` plus a sign update, as `oneHotUpdate`.
2. **The residual stream (the 164).** In `deep_transformer` the norms `ln_attn` / `ln_mlp` / `ln_f` read the
   depth-scaled stream: `dx` = the embedding's flat change plus the depth-summed block-output changes
   `Σ_k (dW_out^k h^k + W_out^k dh^k)`, comparable in size at the maximal update. In the Tensor Programs limit
   (`Core/NetsorLimit.lean`, `NetsorTrain.lean` for the existing SGD tape) the share converges to
   `1 - E[Z^x Z^dx]² / (E[(Z^x)²] E[(Z^dx)²])`, so S is the statement that `Z^dx` keeps an `L²` distance ≥ √c ‖Z^dx‖
   from `span(Z^x)`. A sufficient condition to prove: `Z^dx = Ẑ^{W u} + R`, with `W` a Gaussian initial matrix, `u ⊥ span{Z^y : W y
   computes part of x}` in L², the Gaussian `Ẑ^{W u}` independent of `(R, Z^x)`, and `σ_W² ‖Z^u‖² ≥ c ‖Z^dx‖²`
   uniformly in the scaling axes (the distance alone, `σ_W ‖Z^u‖`, is not enough: `R = K Z^x` with `K` growing in depth
   sends the share to 0). The obstruction to check: later blocks read the change (their `dh` depends on `Ẑ^{W u}`), so `R` is not
   independent. Either prove the bound through the first-order (linear in `Ẑ^{W u}`) structure, or show where it fails.
3. **Non-cancellation of the parts.** If the flat part's share is proved (route 1) and the block part's share is too, a
   sufficient condition for S on the sum is `⟨perp f, perp D⟩ ≥ 0`. This is NOT implied by the stated `change terms not anticorrelated`
   (`⟨f, D⟩ ≥ 0`), since `⟨perp f, perp D⟩ = ⟨f, D⟩ - (x·f)(x·D)/|x|²`. Say which form a proof can give.

Deliverable: a Lean statement and proof of route 1, and for route 2 either a proof of the sufficient condition at the
engine's stream (state precisely the Netsor class it needs) or a counterexample showing the share can approach 0 under
the engine's derivation.
