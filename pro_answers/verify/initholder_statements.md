# Statement review: PNInitHolder at Gaussian init (origin/cl-initholder-verify, ea7997e55)

Scope: statements and definitions only (proofs assumed to compile). Reviewed: `gauss_shift_even`, `dyadicHolder_of_moments`,
`pnInitHolder_of_blockLaw`, `prenorm_trained_half_gauss`, `blocks_hasLaw`, `Witness.witness_half_gauss`, and upstream
`PNInitHolder`, `InitHolder`, `DyadicHolder`, `Sewing.flow`, `Fpad`, `Fcan`, `blocks`, `BlkIdx`, `PNIsGauss`, `PNEvent`, `PNBase0`,
`PNBase`, `PNHDepth`, `UB`, `Upper`, `ChangeR`, `PNNet`, `wnet`, `histNetH`, `Hist.adamHalf`, plus the claims / assumptions text.

## Verdict: HOLDS WITH FIXES

The mathematical claim holds as stated. `pnInitHolder_of_blockLaw` discharges `PNInitHolder` from a block-only iid Gaussian law with a
width- and depth-free constant. `witness_half_gauss` instantiates every hypothesis of `prenorm_trained_half_gauss` with a real product
Gaussian init, growing width and depth, eps = 1 and kres = N^-1/2 = Θ(L^-1/2). No premise is false or contradictory, and no `True`
placeholder or trivially definitional def is used. The two must-fixes are about what the statements export and how they are tied to the
engine, not about the mathematics.

Checks that passed:
- Nondegeneracy (item 1). The witness (`Witness1.lean:26-30, 70-93, 165-183`) uses n = m = ⌈N⌉+1 and L = ⌈N⌉+1, both growing like N on
  every real N ≥ 1. Ω_N is `gaussPi (Idx N)`, the product of N(0,1) over all 2L+2 matrices. Blocks are sd = N^-1/2, kf = 1, W_e = Z,
  W_out = N^-1 Z, eps = 1 and kres = N^-1/2. The constants are Bc = sup kres²L ≤ 3 and B ≤ 3 (m = n, n sd² = (⌈N⌉+1)/N ≤ 3); neither
  depends on N. E in `pnInitHolder_of_blockLaw` is arbitrary, and the result holds for every E: K does not depend on E and is Hölder
  at every draw.
- Satisfiability by the engine's init (item 2). Fan-in normalisation matches: W_a has fan-in n with sd² = O(1/width), and W_b has
  fan-in m with sd² = O(1/width). `kap` correctly uses m for W_b's fan-in. `hsc`'s n (kf sd_B)² ≤ B together with m ≤ B n is the
  bounded aspect ratio both directions require, and the `34 n b` term in `kap` is intrinsic at moment order 17n. The multiplier sits
  on the branch, x + k B relu(A N(x)), which matches `prenorm_mlp_stack`'s `g.residual(h, b, scale=L^-1/2)`. Blocks are independent.
  The embedding and readout laws are not used by K, which is correct. The Adam scales match the engine's α = ½ golden pattern
  (`deep_alpha_half`: blocks μ = L^-1/2 n^-1, unembed σ = n^-1, μ = n^-1).
- Vacuity (item 3). `UB q 0` is `∃ C ≥ 0, ∀ N ≥ 1, q N ≤ C`, so no constant can depend on N. `PNInitHolder` asks for integrability
  separately from `UB ∫(1+K)^12 0`, which excludes the Bochner-integral-equals-0 loophole. `DyadicHolder` is not trivially false. It
  is trivially true for large constant K, which is why the moment bound carries the content, and that bound is genuine: at L^{34n},
  dimension-free. A numerical check of `gauss_shift_even` (exact noncentral χ² moments, n ∈ {1,2,5,20}, k ≤ 30) gives a maximum
  lhs/rhs of 0.9955: true, and nearly tight.
- Bar items (item 5). K reads only the block coordinates: K N ω = Kc N h (blocks Za Zb (Lb N) N ω) (`InitHolderGauss.lean:543`).
  `hlaw` concerns `blocks` alone (`:520`). `DyadicHolder` holds at every ω (`hex`, `:535-538`, from `dyadicHolder_of_moments`'
  ∀ ω). The UB constant (1 + 300 C)^12, with C = √(2 Bc κ0) · max 2 (√(4/ε) e^{4 Bc κ0/ε}) and κ0 = 140 B (B² + 34 B), is free of N,
  width and depth.
- The init maps are the executed ops. `Fcan` and `Fi` are built from `Ops.linear`, `Ops.rmsnorm` and `reluV`, and `Fpad_eq_Fcan`
  holds at every draw.

## Must-fix

1. **The new result has no single-sourced claim, so the engine still reports HDEPTH as assumed.**
   - `tensor_engine/claims/trained_deep.py:58-62` lists `pnInitHolder_of_blockLaw`, `prenorm_trained_half_gauss` and
     `witness_half_gauss` only as `EXTRA_THEOREMS`, which are axiom prints.
   - `PRENORM_ADAM_TRAINED_ALPHA_HALF` (`:216-219`) is still `conditional_on=(DEPTH_SUM,)` and its `lean_identity` assumes `PNHalf0`,
     which includes HDEPTH.
   - `DEPTH_COHERENCE` (`tensor_engine/assumptions.py:853-862`) names `pnInitHolder_of_blockLaw` in prose but not in `special_cases`.
   - As a result, no generated statement in `Generated/` is checked for staleness against Python. The new theorem also lacks the
     `Rules.EvaluatesTo 1 PreNorm.opsHalf PreNorm.valsHalf` conjunct, which is what ties `valsHalf` to the engine's derivation
     (differential test `prenorm_stack_half_adam`); it currently inherits that tie only by name.
   - Corrected statement: a new `Claim` (e.g. `prenorm_adam_trained_alpha_half_gauss`, witness `History.DRAW_INDEPENDENT`, bounds
     UPPER), conditional on HORTH only. Split `DEPTH_SUM` = "HDEPTH and HORTH" (`claims/core.py:286`) so HORTH can be named alone.
     Proposed `lean_identity`:
     `PNBase0 M Lb A r muHalf (depth (-1/2)) → PNIsGauss M Lb Ze Za Zb Zo → (∀ N ≥ 1, HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume) → PNMeas M → HORTH on PNEvent → measurability of Z's → (EvaluatesTo 1 opsHalf valsHalf ∧ ∀ i, ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) valsHalf[i]) ∧ <_UNION>`.
     Prove it from `prenorm_trained_half_gauss` with `pnHop_of_gauss`, and add the claim to `DEPTH_COHERENCE.special_cases`.

2. **`witness_half_gauss` does not show that its event is non-trivial, and the conclusion is vacuous for a trivial event**
   (`formal/TensorEngine/Proofs/TrainedDeep/InitHolderGauss.lean:636`).
   - `ChangeR` is upper-bound only (`Upper`/`OptScale`) on E-truncated quantities.
   - E = ∅ satisfies every E-dependent hypothesis of `prenorm_trained_half_gauss` (`PNHop`, `horth`, `hEm`) and makes the conclusion
     trivial.
   - The witness uses `PNEvent`, but its statement does not carry the complement bound, although `witness_half_hist` (`Witness6.lean`)
     does.
   - Corrected statement: conjoin the union bound, as `witness_half_hist` does:
     `(∀ i hi, ChangeR A r ((histNetH b1 b2 ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) valsHalf[i]) ∧ ∀ N, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ofReal((9e^-8)^(d0+n)) + Lb N · 2 ofReal((9e^-8)^(n+m)) + ofReal((9e^-8)^(n+d3))`
     (from `measure_pnEvent_compl`). The same applies to the new claim in must-fix 1, via `_HALF_CONCL`.

## Should-fix

1. **The witness does not exercise the added generality.**
   - `Hist.adamHalf` (`Witness6.lean:30-40`) is the frozen-gradient history: it does not depend on the draw, every entry is equal,
     and it is the same history as `witness_half_hist`. That history was already covered by the sign-symmetry route
     (`prenorm_trained_half_sym_natural`).
   - What `prenorm_trained_half_gauss` adds is draw-dependent Adam histories (`AdamStep`'s g : ∀ N, Ω N → …), and no instance
     exhibits one.
   - HORTH only reads base-point quantities (`xs`, `b` use W0 only), so `wnet_horth` carries over unchanged.
   - Fix: generalise `Hist` to ω-measurable fields, e.g. g a fixed measurable function of the readout's Z, and add a
     `witness_half_gauss_draw` whose history is not invariant under `flipE`.
2. **HORTH is an init-only hypothesis that looks reachable at Gaussian init.**
   - `horth` (`InitHolderGauss.lean:590`) involves only the base-point stream and branch, which are independent of history.
   - The flip Zb_l ↦ -Zb_l fixes xs_l and `PNEvent` and negates b_l. That needs only Zb_l independent and symmetric jointly with
     (X0, Ze, other blocks, Zo), not `BSym`'s fixed steps.
   - Proving `horth_of_gauss` from a full product law would make the α = ½ trained theorem hypothesis-free beyond PNBase0, the
     Gaussian law and measurability. The bar's "prove the stronger one if reachable" applies before HDEPTH and HORTH are presented
     as derived for any history.
3. **Stale prose now contradicts the branch.**
   - `Flow.lean:3`: the Gaussian-init proof is described as "open".
   - `Flow.lean:406`: the `PNInitHolder` docstring calls it "The open hypothesis".
   - `Flow.lean:531-536`: "NOT proved here, so this theorem has no nondegenerate instance yet".
   - `docs/formalization.md:1740-1741`: "`PNInitHolder`, open … with no nondegenerate instance yet".
   - `docs/formalization.md:2641-2644`: the "Open from T1" item "P137 (7) at Gaussian init" is still listed as open.
   - `docs/findings_log.md:11`: "that moment bound at Gaussian init is open". This log is append-only, so add a dated follow-up entry
     and an index line in `docs/findings.md`.
4. **The constant is quantitatively vacuous, and the claim text should say so with the witness's numbers.**
   - At the witness, B = Bc = 3 gives κ0 = 46620, C ≈ e^{559440} and E(1+K)^12 ≤ (1 + 300 C)^12 ≈ e^{6.7·10^6}. For a realistic norm
     ε ≪ 1 it grows like e^{O(1/ε)}, because `ms_rmsnorm_diff_le` uses the worst-case 4/ε Lipschitz constant.
   - The result certifies exponents only. `trained_deep.py:256-258` says "constant exp(O(Bc B^3/eps))". Add that it is ≈ e^{5.6·10^5}
     at the witness and has no quantitative content.
5. **Ambiguous "not covered" wording** (`trained_deep.py:256-257`): "HDEPTH outside jointly iid Gaussian blocks (there
   `prenorm_trained_half_gauss` derives it …)" reads as though the derivation applies outside iid Gaussian blocks. Suggested
   rewording: "Not covered: HDEPTH outside jointly iid Gaussian blocks (inside them `prenorm_trained_half_gauss` derives it for any
   history; HORTH still assumed)".
6. **Gauge restriction inherited from `PNBase0`, not new.**
   - `pnInitHolder_of_blockLaw` needs only the products n (kf sd)².
   - `prenorm_trained_half_gauss` goes through `PNBase0.sA`/`sB` (sd² = O(width^-1)) and `kA`/`kB` (kf² = O(1)) separately, so a
     gauge with σ = 1 and a 1/√n multiplier is excluded although the init maps are identical.
   - The engine's golden puts the scale in σ (μP gauge), so this is not a mismatch today; worth stating in the claim's scope.

## What the theorem does and does not establish

For the gain-free pre-norm ReLU MLP:
- At α = ½, `prenorm_trained_half_gauss` proves that the engine's α = ½ exponents (`valsHalf`) are upper bounds, uniform in width and
  depth, for the Lean model's E-truncated expected mean squares of every tensor and channel change.
- The setting is: blocks initialised jointly iid Gaussian (law of the block matrices only); ε > 0; k²L, m/n and n(kf sd)² = O(1); and
  any Adam history with the engine's α = ½ rate scales, including draw-dependent ones.
- HDEPTH (`PNHDepth`, additive form κ = 0) is no longer a hypothesis. It is derived from `PNInitHolder`, which is now proved from the
  block law with an N-free (but astronomically large) constant.
- The Hölder constant K reads only the block init matrices, is Hölder at every draw, and its bound does not depend on the event.
- So the formal object verifies the content of `depth_coherence(PROP, tied=False)` at α = ½: the prop changes of untied blocks sum
  incoherently over depth, giving the depth^0 stream change rather than depth^1/2. The init maps it rests on are the executed Ops.

It does not establish:
- Lower bounds (Θ).
- Anything about the executed activations of the trained network. The trained side is the model's channel decomposition at the hybrid
  base point, as the scope text already says, and the stream's own prop entry is zero in that model, so its prop exponent is not
  certified.
- HORTH, which is still assumed for general E. It is discharged only on the witness, via the flip.
- Any history beyond the frozen-gradient one: the only instance has a draw-independent history already covered by the symmetry route.
- That the event is large: this is not part of `witness_half_gauss`' statement.
- Any quantitative constant.
- Gauges outside the μP σ-placement.

Finally, the result is not yet a single-sourced engine claim, so the engine's α = ½ claim remains marked conditional on HDEPTH.
