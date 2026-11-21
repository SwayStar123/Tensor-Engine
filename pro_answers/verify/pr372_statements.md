# PR #372 statement review (origin/cl-initholder-verify @ cc45468ea, base origin/cl-hdepth-gauss)

Scope: statements and definitions only, proofs assumed to compile. Read: Witness7.lean, InitHolderGauss.lean (headline
theorems), Flow.lean (`PNInitHolder`, `InitHolder`, `hdepth_of_flow`), Sewing.lean (`DyadicHolder`), Sym.lean (`BSymAt`,
`E_ms_Sw`), ThmHalf.lean (`PNHDepth`), Generated/TrainedDeep.lean, claims/trained_deep.py, claims/core.py,
assumptions.py, tools/formalization_map.py (`conditions`), rules.py (`depth_coherence`).

## Verdict: HOLDS WITH FIXES

The headline theorem `prenorm_trained_half_gauss_natural` and its generated identity hold up. The hypotheses read the
history only through `PNAdam`: `PNBase0`'s other fields, HORTH, `hindO` and `hfm` read only the base point. The block law
is init-only, the `ChangeR`/`UB` constants are free of width and depth, and the union bound is conjoined. That bound is
about 5.5e-8 at N = 1 on the witness (n = m = L = 2, d0 = d3 = 1) and goes to 0 as N grows, so E = ∅ is ruled out. There
are no `True` placeholders, no sorry and no axioms in the new files. The witness satisfies every hypothesis at once on a
real ray: n = m = L = ⌈N⌉ + 1, r = 1 on width and depth, k = N^-1/2, ε_norm = 1, nonzero scales. The generated identity
matches the theorem: the same binders and order, `EvaluatesTo 1 opsHalf valsHalf`, and the union bound.

There are two must-fixes. The witness does not get past the symmetry route in substance. And the engine citation names a
claim whose statement does not conclude the assumption it is cited for.

## Must-fix

**M1. The witness is covered in substance by the sign-symmetry route.** Files: `Witness7.lean:34` (`gDraw`),
`Witness7.lean:150` (`drawNet_not_bsym`), and `trained_deep.py:577,586`, whose prose says "where the sign-symmetry route
does not apply".

- `gDraw` reads only `Zb 0 [0][0]`, so for every 1 ≤ l < L the coordinate flip of `Zb l` is a `BSymAt` for `drawNet`. The
  history is fixed and `Wb l` is negated, so `BSym N l` holds for every block except block 0.
- Block 0's symmetry is never needed. In `E_ms_Sw` the induction step j uses only `hsym j`, the symmetry of the later
  block of each pair (the cross term ⟨Σ_{l<j} dbW_l, dbW_j⟩). At j = 0 the sum is empty.
- HORTH reads only the base point, and the base point is `netH`'s (`drawNet_xs`), so HORTH follows from `netH`'s flip.
- So `PNHalfS` with `∀ l, 0 < l → l < Lb N → BSym …`, which is a one-line weakening, together with the init-only HORTH,
  already gives `drawNet`'s conclusion.
- `drawNet_not_bsym` therefore refutes only the literal hypothesis of `prenorm_adam_trained_alpha_half_sym`. It does not
  show the new theorem going beyond the symmetry argument.

A stronger witness is within reach, and the quality bar asks for it. Let every layer read every block's second matrix,
which is the dependence pattern of backpropagation:

```lean
noncomputable def gDraw (N : ℝ) (ω : Om N) : ℝ := ∑ l ∈ Finset.range (Lb N), Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω
-- (optionally scaled by (Lb N)^(-1/2) so γ ~ N(0,1))
theorem drawNet_not_bsym … (hc : c ≠ 0) {N : ℝ} (hN : 0 < N) (E : ∀ N, Set (Om N)) :
    ∀ l < Lb N, ¬ BSym (drawNet b1 b2 ε t c) E N l
```

Proof sketch:
1. `LayFix (Wb j)` for j ≠ l, with sd = N^-1/2 ≠ 0, gives `Zb j (τ ω) = Zb j ω`.
2. `LayFlip (Wb l)` gives `Zb l (τ ω) = -Zb l ω`.
3. At ω the indicator of `Zb l [0][0]`, γ(ω) = 1 and γ(τ ω) = -1.
4. Adam's frozen direction is odd and nonzero, which contradicts `fe`'s ΔW.

Measurability is a finite sum of coordinates. With this witness the earlier blocks' histories read the later blocks'
`W0_B`, so `BSymAt.ss` fails for every block, and the generated statement should quantify `∀ l < Lb N`.

If the witness is not strengthened, the docstrings must say only that the literal `_sym` hypothesis fails at block 0. The
`DRAW_DEPENDENT` label also needs care: `conditions()` treats it as nondegenerate, like `GRADIENT`, which overstates the
current witness.

**M2. `DEPTH_COHERENCE.special_cases` cites a claim that does not state HDEPTH.** File: `assumptions.py:862`, against
`trained_deep.py:538`.

- `special_cases` means "claims proving the assumption itself in a narrower setting". The existing entry
  `prenorm_hdepth_from_symmetry` concludes HORTH, the exact orthogonality and `PNHalf`.
- `prenorm_adam_trained_alpha_half_gauss` concludes only the `valsHalf` bounds. In those bounds the stream's prop entry
  and its norms' prop entries are identically 0 in the Lean model (the stream's whole change sits in prop_grown), so they
  are met trivially.
- The HDEPTH bound itself, which is what `depth_coherence(PROP, tied=False)` reads at α = ½, is proved internally
  (`pnInitHolder_of_blockLaw` + `hdepth_of_flow`, κ = 0) but is not exported. That bound is the prop prefix sum
  k² E[1_E ms Σ_{l<j} db_{l,P}] = O(depth^0); the coherent reading would give depth^{1/2}.

Fix: add the conjunct to `prenorm_trained_half_gauss_natural` and to the identity, in the additive κ = 0 form:

```lean
(∃ R : ℝ → ℝ, UB R 0 ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
   M.kres N ^ 2 * ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator
     (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω ≤ R N)
```

`PNHDepth M Lb (PNEvent …)` would also do. Alternatively, put it in a separate claim `prenorm_hdepth_from_gauss` and cite
that instead.

## Should-fix

- **S1. Discharge HORTH; it is reachable.** HORTH reads only the base point: x_l depends on blocks below l, b_l is odd in
  `W0_B,l`, and `PNEvent` is invariant under the sign flip. Replace the per-matrix laws, the block law and HORTH with one
  premise: the joint law of all init coordinates (Ze, blocks, Zo) is `gaussPi`, and X0 is deterministic or independent of
  them. HORTH then follows by the flip (`horth_of_gauss`, already listed in docs/formalization.md), and
  `conditional_on = ()`. This is the single largest gain available.
- **S2. `conditional_on`.** `(BRANCH_ORTHOGONALITY,)` is honest under the repo convention. `alpha_one` and `alpha_half` do
  not list their `PNBase0` or `PNMeas` premises either, and those premises hold at engine-scaled init: ε > 0, bounded
  input, Adam step form, and the readout's independence at the base point. `BRANCH_ORTHOGONALITY` is a free string, not a
  `Stated`. HORTH alone has no `Stated`, so the reported assumption is still the whole `DEPTH_COHERENCE`, which is
  conservative. The change adds a citation and a new "conditional" bridge for this claim. It does not discharge
  `DEPTH_COHERENCE` (`special_cases` never discharges). Whether any engine root's verification level changes is decided in
  `docs/formalization_map.md` (train-only) and cannot be seen on this branch.
- **S3. The witness claim has no explicit nonzero-history conjunct.** The `_half` witness carries `stE ≠ 0 …`. Here the
  only nonzero evidence is ¬BSym. Add, for example, `c ≠ 0 → ∀ N > 0, ∀ ω, gDraw N ω ≠ 0 → (drawNet …).We.ΔW N ω ≠ 0`.
- **S4. Prose.**
  - `trained_deep.py:591`, "it does not show that backpropagated histories satisfy HORTH (an init-only hypothesis, which
    they do not change)", is confused. Say: "HORTH is init-only and assumed, not derived from the init law."
  - The findings_log and formalization.md line "HORTH the one remaining hypothesis" should read "beyond `PNBase0`, the init
    laws and measurability".
- **S5. Upper only.** `Bounds.UPPER` is declared correctly. The engine's INDEPENDENT reading is a Θ reading, and nothing
  lower-bounds the prop sum. The constant is about e^(5.6·10^5) and grows like e^(O(1/ε)), which is meaningless at
  ε ~ 1e-6. This is disclosed and the claim certifies exponents only.

## What the engine can now claim proven, and under which assumptions

This covers the gain-free pre-norm ReLU MLP stack with untied blocks at α = ½, trained by the shipped Adam for any t ≥ 1
steps on any gradient sequences, at the engine's α = ½ learning-rate scales. Draw-dependent and backpropagated
histories are included. The assumptions are:
- `PNBase0`: Θ sizes on a ray; the engine's init and multiplier scales; norm ε > 0; bounded input; the readout's
  orthogonality and independence at the base point.
- Standard Gaussian init matrices with the blocks jointly iid.
- Measurability.
- HORTH on the operator-norm event.

Under these, every tensor's and channel change's truncated expected mean square in the Lean model's channel
decomposition is O(N^(2e)) for the engine's evaluated exponent e (`valsHalf`), and the event fails with probability at
most the explicit union bound. In particular, the stream's total change is depth^0 for any Adam history: that is the
observable consequence of the incoherent `depth_coherence(PROP, tied=False)` reading at α = ½, which a coherent reading
would make depth^{1/2}.

Internally, HDEPTH (κ = 0) is derived from the init law alone. Until M2 lands, though, that bound is not part of any
claim's statement, so the engine may cite the trained exponents but not "HDEPTH proven". These are upper bounds with a
constant of no quantitative content. They are not about the executed activations, nor the dropped second-order terms,
nor the stream's prop channel taken separately (zero in the model). HORTH stays assumed until S1.
