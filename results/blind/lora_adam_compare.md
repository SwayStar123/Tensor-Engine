# Blind differential — transformer LoRA with Adam

**No coefficient bug found under the stated assumptions.** The default solve keeps the B updates large by reducing the initial random part of A where its input can learn. My simultaneous calculation fixed that random part at fan-in scale and reduced the earlier B steps instead. Pinning the hand constraints reproduces the latter tradeoff, including its cost: some wide hidden changes vanish. The remaining ε difference is startup versus active-gradient damping.

## What ran

Checkout `c75872cfbf3b8e52011a9d0abf264aab9b899aae`. The hand note was written first (SHA-256 `ad13d11173653dfb26de070e8f1b4f986242bc5dea8dba938d8d50c55a4bd168`). No golden or training data used. No dedicated public LoRA op or matching transformer builder found: I used the shipped composition from `tests/tp_models.py:152–182` (linear A, zero-init linear B, add to frozen linear) on the six projections of a Graph patterned on `tensor_engine/model_zoo/models.py:41,77`. One ordinary layer, then a depth-scaled representative layer with two untied residual writes, each explicitly scaled by 1/L. Fixed rank, fixed head size, number of heads and FF width proportional to n, gain-free norms, GELU, cross-entropy, multiple visible tokens, no bias. The unmasked runs avoid a causal first row with only one visible key.

Run from the checkout, **one command at a time**:

```sh
cd /home/user/Tensor-Engine
. /home/user/venv/bin/activate
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B ~/blind/lora_adam_run.py pretrained
python -B ~/blind/lora_adam_run.py pretrained deep
python -B ~/blind/lora_adam_run.py pretrained pinned constant
```

These correspond to `~/blind/lora_adam_full_{fixed,deep,pinned}.log`, respectively. The script calls `g.freeze(..., pretrained=te.ADAM)` on all eight base parameters, `derive_for(g, te.ADAM)`, then `parameterize(d, te.ADAM)`. Pretrained means the engine infers an additional grown part from re-deriving with those weights trainable, not that it loads a checkpoint (`graph.py:595`, `solve.py:6116`). The init column describes the initial draw, not the trained checkpoint distribution. The stated “pretrained weights as sources” assumes no extra correlations from that grown part. Fresh-frozen, causal versions (`causal`, `causal deep`, `causal pinned constant`) gave the same three coefficient tables. The causal check concerns the aggregate over tokens with live attention, not nonzero score gradients on the first token.

Both unpinned runs: `unsettled=()`, `issues=[]`, `unmet()={}`, no refused groups; the free score multiplier came out 1. The pin control has a genuine unmet desideratum, discussed below.

## Fixed depth: width powers

Entries are **(init std, forward multiplier, LR, ε, decay)** as signed powers of n; Z = identically zero, — = not optimized. The hand column uses the simultaneous, not isolated, table. Q/K/V share a row only when identical. All base weights frozen, all 12 adapter factors stepped. No norm parameters. The residual and attention-score multipliers have width power 0.

| Group | Hand | Engine | Verdict and reason |
|---|---|---|---|
| Embedding | (0,0,—,—,—) | (0,0,—,—,—) | Match: one-hot lookup. |
| Q/K/V/O/up/down bases | (−½,0,—,—,—) | (−½,0,—,—,—) | Match: centered wide contraction. |
| Unembedding | (0,−1,—,—,—) | (−1,0,—,—,—) | Gauge only: identical effective std n⁻¹. |
| Q/K/V A | (−½,0,−1,0,+1) | (−½,0,−1,0,+1) | Match: frozen input, no learned return into this read. |
| Q/K/V B | (Z,0,−½,−½,+½) | (Z,0,0,−1,0) | Different init constraint downstream. Engine permits full steps; gradients stay n⁻¹. |
| O/up/down A | (−½,0,−1,0,+1) | (−1,0,−1,0,+1) | Different objective. Coherent input change bounds std by n⁻¹ if earlier B moves at unit scale. |
| O/up B | (Z,0,−½,−½,+½) | (Z,0,0,−3/2,0) | Full steps possible as above; smaller initial rank feature also lowers onset ε. |
| Down B | (Z,0,0,−1,0) | (Z,0,0,−3/2,0) | Same maximal terminal step. Initial z shrinks; ε follows the first gradient, not the trained one. |

### Why these are not conflicting arithmetic

1. **Maximality and the random read.** `solve.py:1–48` requires O(1), not Θ(1), at initialization and maximizes upstream first subject to stability and the requested desiderata. `parameterization.py:57` uses the multiplier-free gauge. For a width-n row of entry std σ, the fresh product has RMS √n σ, but the action on a change of RMS D built through the row's transpose can be n σ D. This is the “readout coherence, generic constants” premise in `d.stated`, specifically O-A, up-A, down-A and unembedding in the one-layer run. The split in `assumptions.py:53–68` is an upper bound; equality needs nonvanishing overlap. Q/K/V read the same fixed normalized embedding, so D = 0 there, not at O. A's own aligned Adam update always has scale nη_A when applied to a unit input.
2. **Smallest explanation of the tradeoff:** two adapted wide linears in series suffice. After B₂ moves, B₂ᵀg₂ can be order one, so the first map sees a term A₂ᵀ(B₂ᵀg₂). The B₁ step can then move the input to A₂ along its own row's sign. At rank one, the return contains η_B₁ Σ|A₂ⱼ|, of order n η_B₁ σ_A₂. Holding σ_A₂ = n⁻¹ᐟ² requires η_B₁ ≤ order n⁻¹ᐟ²; requiring η_B₁ of order one instead forces σ_A₂ ≤ order n⁻¹. The engine attains the latter corner. This is **not** a gauge change: the initial z actually differs. With σ_A₂ = n⁻¹ the returned adjoint coordinates are only n⁻¹ and cease to amplify the base adjoint. This argument extends through the pre-norm and fixed-dimensional attention Jacobians under the stated mixing/noncancellation assumptions. It would be my error to apply the local LoRA+ table unchanged to all sites; its G:44 in `docs/papers/lora_plus.md` holds other adapters fixed. My simultaneous solution is conditional on keeping unit random z; it is not the unconstrained maximal non-lazy solution.
3. **Gradient and damping.** The unpinned training gradient readouts in the logs are 1 for every A and n⁻¹ for every B. At onset, B = 0 ⇒ G_A = 0 exactly. For B, G_B = g zᵀ: frozen-input A gives z of order one, but σ_A = n⁻¹ gives initial z of order n⁻¹ᐟ². Hence B's smallest gradient is n⁻¹ or n⁻³ᐟ², respectively. Matching that first nonzero scale keeps a full-sized normalized B step. With ε = n⁻¹ instead, an n⁻³ᐟ² gradient would lose n⁻¹ᐟ² in step size. Once B is aligned, Bᵀg can be order one; A can then make z order one. `solve.size_eps` (line 4210) sizes to the smallest applicable reading, not necessarily the training gradient. The affected B rules explicitly state “eps below the trained gradient”; they do not claim invariant late damping.
4. **Assumption audit.** Each adapter rule states “attained step magnitude” and “backward alignment”; the derivation also uses tested-input coherence, fixed effective positions, head-averaged scores, spread attention, nonradial normalization gradients and noncancellation of consumer sums. These are not guarantees for every dataset. All A rules state “one-sided gradient coefficients” and “eps-damped onset”: their ε is conditional because B starts at zero and the later aligned contraction is not witnessed by an attained path. The global “attainment step undetermined” warns against claiming the alignment must occur by a particular step. “Decay step stationarity” and “decay equilibrium” qualify the default update-radius reading (`calculus.py:308–328`); the coefficient multiplies LR in the shrinkage, not a gradient L2 term. Consequently λ's power is minus LR's here, explaining every decay difference.

## Depth-scaled check

Hand here means the explicitly conditional *local depth extension* in the note, not a prediction that the one-layer terminal/nonterminal classification survives repetition. Same tuple order; n and L columns give independent powers. Free score factor (0,0) in (n,L); branch factors (0,−1) **specified**, not inferred.

| Group | Hand n ; L | Engine n ; L | Verdict and reason |
|---|---|---|---|
| Embedding | (0,0,—,—,—) ; (0,0,—,—,—) | same | Match. |
| Six frozen projections | (−½,0,—,—,—) ; (0,0,—,—,—) | same | Match; scaling outside branch. |
| Unembedding | (0,−1,—,—,—) ; (0,0,—,—,—) | (−1,0,—,—,—) ; (0,0,—,—,—) | Gauge only. |
| All six A | (−½,0,−1,0,+1) ; (0,0,0,−1,0) | (−1,0,−1,0,+1) ; (0,0,0,−1,0) | Depth matches; local width assumption fails for every typical block input. |
| All six B | (Z,0,0,−1,0) ; (Z,0,0,−1,0) | (Z,0,0,−3/2,0) ; (Z,0,0,−1,0) | Depth matches; smaller initial z changes B onset as above. |

A typical block now reads a stream changed by earlier blocks, including at Q/K/V. The engine lists **all six A** in “readout coherence, generic constants”. Its propagation shares for Q/K/V/up A are L⁻¹ (O/down use the default 1): this still permits coherent width gain at fixed L. One rule across copies need not maximize a separately parameterized first layer's init. At fixed n the residual factor supplies L⁻¹ once to the branch gradient; it is not repeated for each projection. Training gradients are L⁻¹ for A and n⁻¹L⁻¹ for B. “Depth coherence policy”, “trained depth coherence” and “grown-map attainment” assume controlled initial transport and noncancelling learned writes adding as L. Under these assumptions no LR or decay depth correction is needed. This is not a proof of uniform attainment along arbitrary joint rays.

## Matched-assumption control and verdict

`pretrained pinned constant` fixes all A std to n⁻¹ᐟ² via `derive_for(init=...)` and the score multiplier to a constant as in the hand model. The observed **training** gradients now agree exactly with the simultaneous note.

| Group | Hand width | Control width | Verdict |
|---|---|---|---|
| All A | (−½,0,−1,0,+1) | identical | Match, ε conditional as above. |
| Q/K/V/O/up B | (Z,0,−½,−½,+½) | (Z,0,−½,−1,+½) | LR and WD match; first gradient n⁻¹ versus trained n⁻¹ᐟ². Different ε target. |
| Down B | (Z,0,0,−1,0) | identical | Match. |
| Frozen groups | as in fixed-depth table | as in fixed-depth table | Unchanged head gauge. |

The control is stable but **not** a solution to all the engine's desiderata. Although `issues=[]`, `d.unmet()` reports a width conflict: order-one Q change propagated to pinned O-A is incompatible with bounded O-A change. Q/K/V sums, scores, probabilities, merged attention, O sum, attention residual, MLP norm and up sum have only n⁻¹ᐟ² changes. This is precisely the cost the hand calculation allowed. With pins but a *free* score multiplier (auxiliary `causal pinned` run), the upstream-first fallback instead keeps Q/K B LR constant and attenuates scores by n⁻¹ᐟ². It reports degenerate softmax and unmet non-laziness; Q/K B ε then falls to n⁻³ᐟ² from the extra score factor. This is the documented fallback when requirements conflict (`assumptions.py:2737–45`), not a successful alternative with the same temperature.

**Bottom line:** no engine bug reproduced. The differences reduce to head gauge, whether fan-in A init is fixed or traded for non-lazy upstream learning, and whether ε protects onset or matches the later gradient. The two-map return above is the minimal mechanism for the surprising discrepancy, not a counterexample to the engine.
