Break-it referee for PR #372 (`cl-initholder-verify`, head 2d0e057d3, base master 3e44c256d). Engine status read on `cl-train-v43` 1d72aaf54 (#368). Cloud VM, Lean 4.34.1. Controls: `PR372_controls.py` (numpy, next to this file).

**Verdict: HOLDS WITH FIXES.** The Lean theorem is not broken: it builds, uses only the three standard axioms, its hypotheses are met by the engine's default Gaussian init, its witness is nondegenerate, and every negative control fails a hypothesis and (where tested) the conclusion. What breaks is the headline. `prenorm_adam_trained_alpha_half_gauss` is **not** an engine coefficient with no stated premise: on the same graph the engine reports 28 of 28 coefficients `stated`, each resting on 27 stated assumptions, `depth coherence policy` among them, and the PR changes none of that.

## 1. Build and check

```
Build completed successfully (3592 jobs).   # python tools/lean_cache.py build TensorEngine.Proofs.TrainedDeep
Build completed successfully (6352 jobs).   # python tools/lean_cache.py build   (default targets; importers incl. TrainedStack)
lean cache: 2821 modules fetched, 0 objects uploaded        # both runs: nothing was elaborated locally
21 / 21 changed .lean files: rc=0, 0 errors, 0 sorry        # `lake env lean <file>` on every Lean file of the PR diff
6 passed in 7.08s ; lean skips: 0                           # TE_REQUIRE_LEAN=1 pytest tests/test_claims_trained_deep.py -n 2
python -m tensor_engine.claims --write: no diff
```

- The cache build proves nothing by itself (all 2821 modules fetched). I therefore re-elaborated each of the 21 Lean files the PR touches against the cached imports: all pass. A `--no-cache` build of the whole closure was not run.
- Axioms, by a meta-program walking proof terms (not only the generated `#print axioms` list):
  - `prenorm_adam_trained_alpha_half_gauss_identity_holds`: 1546 `TensorEngine` declarations in its closure, 570 theorems; union of axioms `[propext, Classical.choice, Quot.sound]`; none with another axiom; no `axiom` or `opaque` declaration in the closure.
  - `prenorm_trained_nonvacuous_history_half_gauss_identity_holds`: 1679 declarations, 645 theorems, same result.
- `grep`: no `axiom` declaration anywhere under `formal/`; no `sorry`, `native_decide`, `unsafe`, `implemented_by` in the PR's files (`sorry` appears only in header comments of older files).

## 2. Statement review

Statement read from `Generated/TrainedDeep.lean:229` and the definitions (`Hyp.lean`, `Net.lean`, `Gauss.lean`, `HorthGauss.lean`, `ThmHalf.lean`, `Flow.lean`).

| Question | Finding |
|---|---|
| Hypotheses met by the executed Gaussian init? | Yes for the default. `solve.derive_for(prenorm_mlp_stack(depth^-1/2), ADAM, init_independent_of=("depth",))` gives init_std 1 / n^-1/2 / n^-1/2 / n^-1, multipliers 1, lr 1 / L^-1/2 n^-1 / L^-1/2 n^-1 / n^-1: exactly `PNStruct`'s and `PNAdam`'s upper scales (`muHalf`). `codegen` draws `p.normal_(0, std)` per parameter, so all 2L + 2 matrices are jointly iid and independent of the data (`PNJointInitLaw`). `codegen`'s other init kinds (orthogonal, uniform, rescaled) do not satisfy it. |
| Witness nondegenerate? | Yes. `drawNet`: n = m = L = ⌈N⌉ + 1, product Gaussian space, every layer's step nonzero wherever γ(ω) ≠ 0, no block sign-symmetric. Weak points: the history is a frozen scalar, not a backpropagated gradient (declared: `History.DRAW_DEPENDENT`), and the input is the constant 1, so "independent of the input" is exercised only at a Dirac law. |
| Quantifiers faithful? | Yes. ∀ ray, ∀ net, ∀ Z; hypotheses ∀ N; conclusions ∃ C ∀ N ≥ 1. All scale hypotheses are one-sided (`Upper`), which is right for an upper-bound theorem (the zero net satisfies them; the witness shows a nonzero one does). |
| Trivially true anywhere? | (a) Conclusion (1) at the stream tensors' shared / local / prop entries is trivial (the model's `q 2`, `q 7` are 0 there); the claim says so. The content is conclusion (2). (b) (2) is not implied by (1): W_b's prop entry is depth^0, so Cauchy–Schwarz gives only k² L² = L. (c) (2) is not a zero quantity: measured 0.17–0.25 (below). (d) The event is not small: 9e^-8 ≈ 0.003, so P(Eᶜ) ≤ 2L · 10^-5 already at n = m = 1. |
| **Constant** | E(1 + K)^12 ≤ (1 + 300 C)^12 with ln C = 5.6·10^5 at the witness, 1.9·10^5 at the best realistic case (m = n, k² L = 1, ε = 1), 1.9·10^10 at ε = 10^-5; the moment bound itself is e^(6.7·10^6) at the witness (the prose's "about e^(5.6 10^5)" is C, not the bound). So HDEPTH's R exceeds the trivial coherent bound C′L for every L below about e^(10^5): by the quality bar this is a bound "nontrivial only at astronomical" size. It certifies the exponent (sup over N is finite) and nothing else. The claim says so; the headline must too. Measured truth is benign (0.2, flat in L). |
| `initZ` measurability binder | Not a hidden premise. `PNJointInitLaw` already gives a.e.-measurability; everywhere-measurability holds for any coordinate-function init and is proved for the witness (`measurable_initZ_w`). It is needed only for `MeasurableSet (PNEvent …)`. It cannot be dropped via `PNMeas` (that constrains sd·Z, which says nothing at sd = 0). |
| Hypotheses that fail in real use | Input bounded at every draw (Gaussian inputs excluded); a FIXED number of steps (the constant grows with t; duration is an engine axis); fixed norm ε > 0; plain Adam steps (decoupled weight decay is not of `AdamStep`'s form, yet the engine emits a weight-decay coefficient: not said in the prose); multiplier-free gauge. |
| Scope | The bounded quantities are the Lean model's channel decomposition at the hybrid base point, not executed activations (claim `_SCOPE`); upper bounds only; truncated to E. |

## 3. Engine tie

Executed on `cl-train-v43` (`te.parameterize(d, ADAM)`, `verification.summary`):

```
0 proved, 0 derived, 28 stated, 0 conformance-failed, 0 undetermined
stated: W_e, W_a, W_b, W_out
every coefficient: stated=27 uncredited=17 depth_coherence_stated=True
BRIDGES['prenorm_adam_trained_alpha_half_gauss'] = None
```

- `verification.verified` charges every `Derivation.stated` name; `Stated.special_cases` is never read by it, and the claim has no credit bridge (a research-area claim). On the engine side #372 edits only the `Stated` text and `special_cases`, so after merge the status of this graph is unchanged: 28 stated. On the PR head the derivation states 24 assumptions; `depth coherence policy` is one.
- No release graph is the gain-free pre-norm ReLU MLP (P303 row 19), so no released coefficient is touched either.
- What the theorem does verify: for this one graph at α = ½, the INDEPENDENT forward reading of the untied prop channel (`residual.py` delta, `valsHalf[7]` prop = depth^0; a coherent sum would allow depth^1/2) is a valid upper-bound exponent in the engine's channel model, for any Adam history, with HDEPTH and HORTH derived instead of assumed. It is one special case of one of the 27 assumptions.
- Not verified: the second reader of `depth_coherence(PROP, tied=False)`, the depth sum of gradients (`primitives/base.py:1397`); lower bounds (so not maximality of any coefficient); eps / weight-decay / beta coefficients.
- The formal link from conclusion (2) to the engine's number is prose: `PNHDepthAdd` hard-codes `UB R 0`, while the entry it stands for (`valsHalf[7]` prop = `some one`) is met trivially in conclusion (1). The differential test pins `valsHalf` to `solve`, but nothing pins (2) to `valsHalf`.
- Prose: the claim text is honest about model scope, bounds, α, optimizer, horizon and constant. The user-visible `DEPTH_COHERENCE` statement and the `findings.md` line are not: both omit that HDEPTH is a statement about the channel model, and read as "proved for gradient-based training".

## 4. Negative controls (executed)

Exact `PNNet` recursion (`linChg`, `normChg`, `reluChg`, `state`), n = m = 48, ε = 1, α = ½, 12 draws. Legal `PNAdam` histories chosen from the draw: H1 = embedding step along the sign of the top singular direction of the summed init Jacobians; H2 = H1 plus each block's grown `G_a = η sign(B_lᵀu) sign(du)ᵀ`. Q = max_j k² ms(Σ_{l<j} db_l,P) (HDEPTH's left side); H = mean_l crossN(x_l, b_l) (HORTH's integrand).

| Variant | Premise broken | L = 16 / 64 / 256 / 1024 | Result |
|---|---|---|---|
| Baseline Gaussian, H1 | none | Q = 0.199 / 0.184 / 0.182 / 0.170; H = 0 within 1.2 se; P(Eᶜ) = 0 | consistent with the theorem |
| Baseline Gaussian, H2 | none | Q = 0.252 / 0.234 / 0.237 / 0.219 | consistent |
| Tied blocks (Z_l = Z_0) | `PNJointInitLaw` (coordinates equal) | Q = 4.6 / 16 / 42 / 74; H = 0.78 / 1.27 / 3.0 / 6.3 (6 to 10 se) | HDEPTH and HORTH both genuinely fail |
| Student-t3 init (unit variance) | `PNJointInitLaw` (not Gaussian) | Q = 0.26 / 0.22 / 0.25 / 0.18; P(Eᶜ) = 0.17 / 0.17 / 0.75 / 1.00 | conclusion (3) fails (the theorem's bound is < 10^-200); (2) not seen to fail, so Gaussianity is sufficient, not shown necessary, for (2) |
| Cauchy init | `PNJointInitLaw` | Q ≈ 10^6; P(Eᶜ) = 1 | everything fails |
| Readout row = embedding column (Zo = Zeᵀ) | `PNJointInitLaw` | n·ms(y) = 6.2 / 11.9 / 25.3 / 46.4 at n = 32 / 64 / 128 / 256, against 0.5–0.9 independent | the readout's forward claim (`hindO`) and W_out's width^-1/2 exponent genuinely fail (growth ∝ n) |
| Gain in the norm | structure: `PNNet`'s norm is `Ops.rmsnorm` with shared = local = prop change 0 | a trained gain step δg = L^-1/2 adds a shared change δg·u of ms 0.013 ≠ 0 | not expressible as a `PNNet`: the theorem cannot be instantiated. A fixed untrained gain γ is `kf_A·γ`, covered iff γ = O(1). Whether (2) fails with trained gains was not tested. |

## 5. Against P303

- Rows 1–7 (the five readout fields derivable from `PNIsGauss` + `PNJointInitLaw`; the reduced theorem keeps all three conclusions; the witness goes through): implemented as refereed. I re-read `pnReadout_of_joint` field by field: same quantifiers, measure `volume`, sd = 0 allowed, joint law used for `hindO`.
- L1: done, and cleaner than proposed (`PNStruct` without `adam`, `PNReadout` separate, `PNBase0`/`PNCore0` extend both).
- L2: done (`hasLaw_initZ` without `hmeas`, public `measurable_coordX`, the split via `measurePreserving_splitV`, `toBase0_of_gauss` generic in `mu`, `kexp`).
- L3: binder rebound to `PNStruct` + `PNAdam`. Deviation: `Witness7.drawNet_base0` still hand-carries the readout fields through `drawNet_f` instead of `toBase0_of_gauss`, and the nonvacuity identity still states `PNBase0` (stronger than needed, not wrong). P303 asked to delete `drawNet_f`.
- P303's statement-level control (Zo := Ze) is executed above and confirms `hindO` fails.
- Out of this PR, still open: item 2 (the α = 1 counterexample finding; the generated scope text still hedges "may add coherently"), item 3, L4–L7.
- P303 row 19 ("no release graph has the gain-free ReLU stack") is the fact that settles section 3. Nothing in the PR contradicts P303.

## Must-fix before merge

1. **Drop the "no stated premise coefficient" framing everywhere it is used for #372** (release notes, blog, todo/done entries). The engine's own status says 28 stated / 27 assumptions for this graph, and no release graph is in the class. Either wire a discharge (a structural predicate plus a credit bridge, which is a separate PR with its own review) or describe the result as in "Blog claim" below.
2. **Model scope in the user-visible text.** `assumptions.DEPTH_COHERENCE` and the `docs/findings.md` line must say the bound is on the engine's channel model at the hybrid base point, not on executed activations, as the claim already does.

## Should-fix

1. State conclusion (2) against the engine's entry (`Upper A r (…) e` with `e` the prop entry of `valsHalf[7]`) so a rule change breaks the proof.
2. `Witness7`: build the readout fields with `toBase0_of_gauss`, delete `drawNet_f` (P303 L3).
3. Constant prose: e^(5.6·10^5) is C; the moment bound is (1 + 300 C)^12 ≈ e^(6.7·10^6). Say that R is above the trivial bound for every L below e^(10^5).
4. Name decoupled weight decay among the exclusions.
5. Optional: a witness with a nondegenerate bounded random input.

## Blog claim

Allowed, verbatim:

> For the gain-free pre-norm ReLU MLP with untied blocks at α = ½ (Depth-μP), jointly iid Gaussian init independent of a bounded input, and any fixed number of Adam steps on arbitrary gradient sequences at the engine's learning-rate scales, we proved in Lean 4 (standard axioms only) that the engine's depth exponents are upper bounds on the changes of the engine's channel model, including the depth^0 bound on the summed propagated change that the engine reads incoherently over depth. The depth-sum and orthogonality hypotheses of the earlier theorem (HDEPTH, HORTH) are now derived from the init law, so the theorem's only hypotheses are the architecture and its scales, the init law and the optimizer. The bound is asymptotic: its constant is astronomically large (e^(O(1/ε)), growing with the step count), so only the exponent is certified, and it holds on an operator-norm event of the init whose probability tends to 1 with width.

Not allowed: "first engine coefficient with no stated premise"; "proved for the trained network" (it is the channel model); "proved for gradient-based training" without "any Adam history, upper bound, exponent only"; any quantitative, lower-bound, transformer, learned-gain, tied-block, non-Gaussian, growing-horizon or release-model reading.
