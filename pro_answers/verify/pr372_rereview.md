# PR #372 re-review (8127e30b8..87c431283, origin/cl-initholder-verify), read-only, no build

Verdict: APPROVE (two nits; merge needs the cloud Lean build + claims-staleness tests, which I could not run).

1. findings_log append-only: FIXED. `diff` of `git show b65d0da81:docs/findings_log.md` against the branch head shows one hunk
   (5a6,14): the new 2026-11-21 entry. The 2026-11-20 "HDEPTH holds for any Adam history" entry and all below are
   byte-identical. The fix commit restores the old paragraph (e^(5.6e5) included).
2. PNHDepthAdd (ThmHalf.lean:71): FIXED. Statement is exactly `∃ R, (∀N, 0≤R N) ∧ UB R 0 ∧ ∀ N≥1, ∀ j≤Lb N,
   kres² * ∫ indicator_E ms(Σ_{l<j} db l 2) ≤ R N`, i.e. kappa = 0 additive, honest. `toHDepth` instantiates kappa = 0 and
   closes with `simpa [zero_mul, zero_add]`: a genuine weakening. `hdepth_of_flow` and `hdepth_of_initHolder` now return
   PNHDepthAdd (the `refine ⟨R,…⟩` drops kappa and the old `simp only`), `prenorm_half_flow` uses `.toHDepth`. The natural
   theorem, `witness_half_gauss`, and the generated `_gauss_identity` / `_nonvacuous_..._gauss_identity` all conclude
   PNHDepthAdd, matching `_GAUSS_CONCL`. Other identities (`..._sym`, `hdepth_from_symmetry`, alpha_one) keep PNHDepth and their
   prose does not claim kappa = 0. Prose "(2) in additive form (`PNHDepthAdd`, kappa = 0)" now matches. `toHDepth` is added to
   EXTRA_THEOREMS and Axioms/TrainedDeep.lean.
3. `_HYPS` units: FIXED. Now "kf and sd at most the engine's scales", eta_max (not eta_max²) blocks width^-1 (alpha 1) or
   depth^-1/2 width^-1 (alpha 1/2), readout width^-1, embedding 1; branch multiplier depth^-1 / depth^-1/2; init sd in rms
   units. All amplitude units, consistent with Lean muHalf (η_max ≤ L^-1/2 n^-1). The parenthetical "(x <= C N^e with
   x^2 <= C N^(2e))" is redundant (second clause implies the first); drop it (nit).
4. Should-fix list:
   - S1 (derive hWo2/horthO/hsdO/hindO/hfm from the Gaussian laws): NOT done and NOT recorded as a follow-up anywhere
     (no todo/docs change in the 11 files). The claim still says "only PNBase0 premises remain", which is true but those premises
     include the redundant readout ones. Add a todo line, or reword. (nit, process)
   - S2: done (fixed t, constants grow with t, eps = 1e-6 leaves nothing quantitative).
   - S3: done in DEPTH_COHERENCE (bounded input, fixed steps, P(E)->1 only where L(9e^-8)^(n+m)->0, exponents only). Claim prose
     repeats it ("any growing width").
   - S4: done (DEPTH_COHERENCE and claim: "exponents only", e^(O(1/eps)) growing with steps).
   - S5: done ("at jointly iid Gaussian init ... derives both").
   - Code should-fix 1: `integral_comp_eq_zero_of_odd_law` deleted; `Sym.integral_ind_odd` generalised to any measure ν and used
     by `horth_of_flipLaw`: duplication gone, nothing added. 2: Witness7 now calls `hasLaw_gaussPi_restrict`. 3: Sym header
     updated and points to `hdepth_of_initHolder`/`horth_of_gauss`. Nits: file-wide `open scoped Classical` narrowed to per-decl
     `Classical in`; docstrings added to flipZ and private lemmas; findings.md line reflowed; claim prose lines reflowed.
5. New problems / residue:
   - docs/formalization.md:1744 still says "HDEPTH (`PNHDepth`, κ = 0)"; should name `PNHDepthAdd` (stale, nit).
   - Not compiled: the `integral_ind_odd` call in `horth_of_flipLaw` (argument order, `fun v _ => …`), the `Classical in`
     narrowing (flipZ/flipV_apply/measurePreserving_flipV/natural theorem), and regenerated Generated/Axioms files are checked by
     reading only. A build and `tests/test_claims*.py` staleness run on the pushed head are required before merge.
   - No new duplication; the claim prose grew slightly longer (S2/S3/S4 sentences) but is within the claim's existing scope text.
