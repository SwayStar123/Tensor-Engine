# The library path: open work (todo P0.10)

**A library for arbitrary architectures** (2026-10-06; the current focus). The user's path is: trace a model,
get its coefficients, tune the O(1) base constants on a small model themselves, transfer. The engine's job ends
at correct coefficients plus a statement of what they assume; tuning is the user's. Today the path works for
fx-traceable models built from supported ops, but the two ends of the chain are unchecked: the trace (does the
graph equal the model?) and the application (do `init_` / `param_groups` / `apply_multipliers` realise the rules
on the user's module?). `validate.conformance` measures the engine's own `GraphModel`, not the user's module, and
the coordinate checks on traced models are scripts (`experiments/coord_check_frontend.py`), not library code.
Structural role keys and trainable multiplicative factor groups are exported (done); shared-output
groups, MLA's one-to-many conversion policy and numeric path constants remain open; role keys do not tell heads
from experts axes of equal exponent, and `s` vs `o` axes follow the user's declared base-size scalings.
`derive_for` raises `KeyError` in `solve._at_returned_rules` when every path from a trainable parameter to the loss
is cut (a `stop_gradient` before a routed graph's experts; on master too): reject with a reason or report it dead.
A traced nonzero constant init on a parameter with a growing fan-in is scaled with the zero-mean init exponent,
like the kept inits `init_plan` refuses (GA-1): refuse it too, or derive the coherent rule.

## P0.10.1 Graph equals model

The default trace-time differential check, ordinary feature slices, indexed parameter
views, and axis-preserving parameter layouts are supported. Open: structural lineage through parameter
reshapes/flattening that merge or split non-singleton axes; these views currently reject at matrix use. Also
open: HDiT's sliced-feature physical reshape, frontier
hyper-connection gradients, and stateful buffer mutation remain non-executable. Unsupported physical
operations must reject regardless of `check`; these supported cases still require documented `check=False`: HDiT's sliced-feature physical reshape
(`tests/test_hdit.py`, `tests/test_frontend.py` mask test, `tools/behaviour_dump.py`), frontier hyper-connections
(`tests/propagation_cases.py`), stateful buffer mutation (`tests/test_frontend.py`).
Derive covariance constants for correlated permutations and table multipliers.
Fixed-table (`table_value`) moment, first-step and TP statistics reject
explicitly; `buffer` scale statistics ignore the table values (open). Operands read as independent that share a
source entry (`Primitive.dependence`; `provenance.correlated_operands`) are found on every graph: exponents state
a non-cancellation, constants reject, averages over a growing count read coherent (constants refuse), a scalar
function of a Gaussian tensor gets its init moment (`scalar_maps`, `GAUSSIAN_SOURCE`). Contractions, routes,
attention, pools and delta rules over a fixed count read operands given their shared input (`GIVEN_INPUT`,
stated: a self-score is off by E|x|⁴ / E[|x|²]², 1.40 executed at k = 5); a contraction's coordinates along a
fixed `over` are stated uncorrelated where lineage repeats a source (`UNCORRELATED_COORDINATES`: lineage cannot
tell a copy from a rotation, every RoPE model; needs coordinate covariances). Open:
- a lookup's cross-position correlation read at ρ = 1/V, exact ρ + (1 − ρ) E[F]² / E[F²] (needs a pair-identity
  law);
- random biases are no lineage / parity source; Wᵀ feeds are not carried across a stream's layers;
- two fixed-size readouts meeting only through a shared norm refuse their init moment;
- correlated operands through a non-elementwise op (`x * rms_norm(x)`, K = V attention), a kink after a
  non-affine map, first-step constants and update lineage of correlated ops (a query read from an attention over
  the key it contracts with refuses: lineage counts a read through softmax weights of scores summed over the
  growing width, a relative n^-½ effect, as a same-coordinate meeting; `test_frontend` pins it);
- exact cancellation (`proj(h) - proj(h)`, undetected); random-query tied depth reads (`Primitive.stated` cannot
  see the found records);
- first-step constants of a tied head (refused: its weight's two-use gradient law; its init moment is derived,
  `own_rows`); an own-row readout through ops with no exact `own_gains` (refused).
Remove opt-outs after exact execution is supported.
Open rejections of norms over executed axes: their TP limit (physical-axis l2, BatchNorm), the init prediction
and first-step coefficients of BatchNorm (rms / layer over executed axes), the TP limit of a clamped l2 whose
clamp may bind, `F.normalize` over a position axis without runtime lineage (unknown count), and first-step
coefficients of any l2 norm.
Selection first-step coefficients reject: the sparse gradient moments (a selection's gradient is zero off its
support) are not derived for index-table multiplicity (duplicate indices) or for a selection overlapping another
consumer of its source. Backward is derived (injective selections, from the logical size ratio).
Moment propagation (means / covariances) through primitives is open; see `docs/research/moment_calculus.md` (unverified; its 2026-10-16 section: sufficient conditions C0–C7 for the iid exponent calculus and counterexamples); consecutive LayerNorms and nonzero-mean inputs violate the stated iid-coordinate assumption.
Joint rules use verified regional atlases for encoded fixed-support component families and compose exact and
sampled components. Certificate dimensions and split-tree values are validated before solving. Open: support-stratified
pinning, DeepSeek-scale exploration, and Lean regional coverage (design source: `docs/research/pl_scales_parametric_lp.md`, unverified).
(b) the frozen-row fixed point is not
shown to be the lexicographic maximum or start-independent (narrowed: a negative read of a forward scale with an
exact affine form takes it, so only reads without one freeze); (c) closed by the exact norm minimum, which works
with envelope constants because each LP solve is along one ray, where `const.at` is exact; (d) closed by generated
pruning replays checked against separately supplied base rows; accepted indexed rewrites Lean proves preserve the feasible union; (e) the router's joint-ray degeneracy under scale-invariant updates is
derived (findings 2026-10-14); the shipped-path finite-width score-gradient sum is consistent with its
shuffled-alignment null for Adam and, at the joint-ray router init, Muon (findings 2026-11-04). (f) A built share whose fixed point jumps inside the cone is read per axis
(findings 2026-10-14 'Built shares can jump inside the cone'): represent the jump (a share on each side of
n = L) instead. (g) Runtime: DeepSeek-V4 `derive_for` 104-134 s per optimizer (task 36; was 297-376 s); what remains is item 12.
**Regime reads:** enforce norm init reads; represent composite residual and `depth_read` gains; improve
attained-change provenance; certify non-vanishing verdicts against C0-C7 (unverified external note
external/2026-10-16b). The four mHC Sinkhorn reads stay `unknown`: their copied-stream gradient is the defect
eps C rho^(K-1) (exact zero only at eps = 0; findings 2026-10-23; C, rho < 1 proved, C n-free in ℓ1
over the logits: claims.SINKHORN_COLUMN_SENSITIVITY).

## P0.10.2 Conformance on the user's module

Done parts in `docs/done.md`; SDPA dropout's and `nn.MultiheadAttention`'s
internals stay unobservable. Gate 1a.1 fails on DeepSeek (findings 2026-10-30). Open:
- re-measured at train 10 (`coord.conformance_failures`, 3 seeds): Llama 0, DeepSeek 273 beyond 0.4 (width grad
  133, delta 41, param 38; depth grad 37, param 18; experts param 6), #49's clusters; one of the two reasons
  DeepSeek is not release-ready (task 38 fixes them at their roots);
- the gate compares step-0 gradients with the training reading (153 misses pass under the init reading):
  whether 1a.1 should check gradients at the init reading is the user's decision;
- mHC: copy backprop keeps the raw Sinkhorn gradient as a bound for ε > 0 while the measured one is second order
  in the copy deviations (≈ L^-2, n^-1.5); the init reading's stream-gradient independence fails for a stream read
  only through norms (its radial gradient is a depth sum of later write terms); declare RMSNorm's `SCALE`
  invariance so onset predicts the first block's zeros;
- routed changes (findings 2026-10-31). Open:
  - a flat (Muon) update has no derived coherent / own split: a member's is summed aligned (`unsplit routed
    update`, an upper bound); a router's makes the weights' split unbounded (`unsplit router update`: −0.40 to
    −0.32 for −1/2 at 8-32 positions per step). Its part along g_p needs E⟨g_p, polar(Σ_q g_q x_qᵀ) x_p⟩;
  - a shared input's fluctuations correlate Θ(k / N) per pair (exponent max(top/2, top + (top − over)/2)); the
    engine reads top, an over-estimate where k grows while k / N shrinks. Needs the k / N correlation in the
    shared channel and a pair-moment claim;
  - claims.ROUTE_WEIGHTS_SPLIT's unit constants are proved for one per-position descent step on Gaussian values
    (raw u = 0 with per-member rates; centred at uniform weights); a toy layer measures the along part far
    below them (findings 2026-10-31), so the engine reads no constants and a summed update's along part is
    stated as a bound (`summed router update`). Needs the split's moments under an update summed over positions
    (sign / Adam, SGD) and at non-uniform normalised weights;
  - inherited (prop) changes stay aligned at the route; `member_private` is conservative; the joint rules of
    `moe_block(normalize=False)` have no CPU-sized check;
- provenance reads a contraction's propagated change W₀·Δx as built (n^0) where DeepSeek measures it CLT-size
  (Δx's share in W₀'s row space ≈ random): a bound reported as attained (not what fails those checks);
- 3 seeds do not resolve scalar gates (`Check.se` reports it; ~24 seeds would: a protocol decision);
- a quantity zero in exact arithmetic in every measured block is fitted at float roundoff: no dtype-aware floor.

## P0.10.3 Frontend reach

The corpus (`tests/test_community_model_corpus.py`) pins each model's outcome and, for the
newest traces, its `lint` kinds (Llama RoPE `unchecked` + `vanishing`; Mixtral / Qwen3-MoE `batched_mm` clean;
T5 `dead` buckets and tied aliases, `vanishing`; Whisper `unchecked` position table, `dead` tied proj_out,
`vanishing`). Open (done items: `docs/done.md`):
- SD3's head split of tokens whose positions come from a conv and flatten (a redistribution rule);
- train-mode Whisper's LayerDrop (a random branch rejects even at layerdrop 0); its frozen position table is a
  fresh draw `init_` redraws (keeping it needs `pretrained`);
- transformers' grouped_mm top-k dispatch (library grouped matmul, histogram segments: no semantics on slot rows,
  no float64 kernel);
- `topk_dispatch` rejects per-member biases, experts stored (members, in, out), weights gathered from unbiased
  scores under a biased selection, capacity masks, eps-guarded normalisation and the eager per-expert loop (a
  data-dependent size does not export);
- masks: runtime padding masks reject up front, naming the input (the visible-key law is a data statistic);
  masks computed from activations need a visible-count law or a score-bias rule; a mask applied after the softmax
  or to a projected q / k / v traces as a generic product; rectangular causal with queries > keys needs
  min(t+1, K) rows; irregular fixed masks and finite additive biases lack a visible-count / score rule;
  MultiheadAttention's appended key / value positions need rectangular semantics; eager attention's additive
  lowest-value masks reject (T5 eager's decoder);
- key restrictions: an op without a `hidden_after` rule refuses a restriction where it is read; masked logits are
  not carried through gain, mul, dropout or a negative scale;
- `score_bias` (T5): per-row pair counts hold at the traced length only (far buckets collect Θ(T) to Θ(T²)
  pairs: a growing position axis rejects until the row-exposure law is stated); first-step constants and TP
  limit open;
- a runtime gate folded into a projected key traces as a dense data input, into a raw key rejects (the mask
  pre-pass reads parameter-dependent ancestors as the attention's);
- random draws under `use_export=True` reject with Dynamo's message; an exported
  `F.pad(mode=reflect / replicate / circular)` before a convolution rejects (FX folds it in); the FX-to-Dynamo
  draw guard watches the global torch CPU, `random` and numpy generators only;
- a fixed table computed from batch rows bakes the traced batch; a runtime-selected multiplier's zero /
  finiteness checks read the whole source table; after `h.view(-1, F)` the flattened axis has no runtime extent
  (`flat * flat.shape[0]` fails at the graph check);
- Θ(1) guards of width-dependent tables: an input feature map is compared on one draw of its data and accepted
  where `exponents` reads exponent 0 (|e| < 1/32; a random per-build table such as `sin(t * B)`, or a sin-only
  map whose RMS only converges, can reject); a loaded buffer's RMS ratio is accepted within
  `LOADED_SAMPLING_SDS` sampling sds of Gaussian entries (a factor-2 step passes width^-1 below 14 base entries
  and width^-1/2 below 56; a one-hot table is refused only above ~60); a table the engine cannot tell is
  deterministic gets the same Gaussian band; neither law is derivable from two builds;
- `lint` liveness cannot execute the GPT-2, Whisper, ViT and UNet traces, nor a graph loading module buffers
  (growing rope frequencies, added tables, eval BatchNorm): an explicit `[unchecked]` finding (record
  `position_extents`, or execute at the example shapes);
- DUAL on the traced GPT-2 / Gemma / Gemma3 (tied embeddings, now the max-norm step) is not re-run;
- Lean: rope's frequency-vector form has no executable op or differential case (`Ops.rope` takes a base);
- rope frequencies computed in forward from a literal pow base are checked at the traced head sizes only;
- Lean: `gelu_tanh` and sin have no forward claim (output ~ input; attainment: ACT_GELU_TANH_LOWER, ACT_SIN_LOWER);
- GroupNorm (a grouped `Reduction`), like BatchNorm, has no init prediction, first-step constants, TP limit,
  unit-scaling constants or Lipschitz bound (all refuse). Batch statistics: the batch / duration rules are
  stated at leading order in B (`batch-coupled statistics`); `LayerNorm uncorrelated coordinates` over-states
  BatchNorm (its readers refuse); an l2 over the batch composes its derived batch exponents with the SDE
  factors additively (not derived); B·T = 2 centred entries (zero gradient) is undetected; `lint`
  liveness cannot execute BatchNorm1d over (B, F) (`[unchecked]`).
- Rule suspects (task 68) open:
  - Muon / Shampoo over fused slices of unequal gradients: reported with the bracket [g_i/g_D, own step]; the
    share needs a lower bound on the dominant slice's gradient rank and conditioning (ranks are only upper
    bounds). SOAP, Dual, Grafted, blocked Shampoo, Shampoo2 and most wrappers declare no `RowBlocks` (refused
    when unequal), and so does unit-row Muon (fixed-K Newton-Schulz: mHC's coefficient projection).
  - Dual and HyperP's per-matrix sphere declare no row-block share (mHC's coefficient projection reports
    under both): Dual could read Orthogonal's entry (SPANNED); a per-matrix sphere rescales every slice by one
    scalar, so the inner step's share may hold (measure first).
  - A sliced shared parameter (packed MHA in_proj) is stated unchecked, not split per use.
  - The erasure is read factor-wise (β and ‖k‖ each Θ(1), stated in `effective memory`), not as β‖k‖².
  - Saturations and trained-scale negative reads still read the previous solve (exact costs a case split per
    stream tensor); `canonical_ops` ties with equal regime reads and reads fall back to operand order (a gauge
    where tested, not proved).
  - Placements leave returned extra outputs unconstrained (named only); lint re-derives once per held tied use.
  - Conflicts are computed per infeasible ray (stacked fused qkv without o: 25 filters, ~33 s, 2 distinct).
  - `liveness.executed` gives a BF input's position slot seq extent (probe 12b `[unchecked]`).
  - The previous-solve fixed point is stated per result (`previous solve fixed point`); show it maximal and
    start-independent to drop the statement.
  - Exchange ties are split at their midpoint by probing every depth level (derive_for on hdit 3.0 → 6.5 s):
    detect them from the main solve's duals instead. Exchanges are checked only at the final coupled solves,
    resting on an exchange moving no stream (asserted). Automorphic ties take the
    symmetric point; only pairwise parameter swaps are searched (mirrored branches are stated selections), and
    tie groups past 4 members (24 orders) are stated unchecked.
    Exchangeability is a per-primitive declaration checked against the rules by a test (lerp is read alike
    only at an O(1) weight).
  - RoPE's rotate-half slices make Llama's wq / wk sliced, unsplittable parameters ('row-block step unchecked'
    under Adam): decide whether a slice read only by a rotation is a row slice.
Value ops on float-cast integer ids (`torch.tanh(ids.float())`, `ids.float() + 1`) crash or reject imprecisely;
only layout ops reject them exactly: classify them once, which needs the list of ops that take ids.
FX folds a float table computed in `forward` from Python values to a float32 constant, which the float64 check
rejects (Dynamo keeps the computation).
The TP limit calculator rejects masked scores through a scale or reshape (`limit_masked`), which pair counts and
predictions pass (`Primitive.keeps_support`).
Keyword tuple inputs, canonical ID reshapes/views, encoded integer-input and block-pooled extent lineage through
reshapes, recorded reduction-layout guards, fixed-map and layout-preserving TP physical-layout propagation,
finite appended-attention position metadata, and SDPA grouped-query key/value broadcasting are done
(P0.10.3; `docs/done.md`). Open: masked first-step constants reject as listed under "O(1) constants from the
limit" item 5; a static key axis of unknown size against a position-varying query. Single-part fixed masks share the
square attention law and its gaps (findings 2026-10-24, 2026-10-31, 2026-11-02, 2026-11-03; numbers in the log,
pins in `test_attention_mask_signals.OPEN_KERNELS` / `OPEN_RMS` and the square cases' `OPEN_RMS`): the query side on
correlated operands needs the law of the realised position correlations the keys and the values' shared part have
with the score gradient (E[R o (Pi R Pi)]); not modelled: W_q's between-sequence part at a skewed law (a 1/width
term) and the parts predicted exactly zero but measured nonzero (W_k's at a skewed law, W_v's at i.i.d. targets;
measure across widths; candidate: the shared loss gradient's mean through fixed weights); T = 16's W_v and W_q
within-sequence kernels are over the budget, the missing term not identified (candidates, unmeasured: the
self-attended score's non-exchangeability, the Gaussian score law at sharper rows); W_v's covariance is off on
correlated operands (an independent review's split, not re-measured: the executed dO covariance through the
transport, score-scale mixing, score kurtosis 7 against the Gaussian 3; most unexplained); W_q's RMS is low and
W_v's falls with T; cells within ~1-1.5 SE of the 0.20 RMS budget (two_layer / lookup W_k pinned at 1.21,
W_q at 0.83-0.85 dense and under a key bias, pinned) are not resolved at 1,800 seeds; unequal powers from an
upstream attention are read at their mean; plain forward `predict` reads zero positions as Gaussian keys and does
not centre the score RMS (no per-position energies; position concat weights its parts alike), and `attend_out`
reads the rows' correlation as their mean cosine, not the covariance ratio its consumers read (causal T = 63,
independent values 0.300 / 0.232; the sink case at value rho 1 is an xfail in
`test_score_row_law.py`; switch it in a train that regenerates the Windows golden);
`use_kernels.coherence`'s formula is checked only on executed covariances, not against measured first-step gains
of these projections; Muon's single-draw step constants are noise-dominated at small K (mlp, T = 3, skewed law:
W_h1's gain 2.42 or 3.55 with another fixed-seed stream of `use_kernels.draw`), so they need several draws or a
larger K;
position and feature maxima (a growing-count maximum depends on the input tail law, none is stated;
fixed-count winner-dependent backward and TP rules are missing), growing-count scaling rules
outside feature and position sum/mean reductions, growing-position parameter-gradient lineage (until tracked,
reductions with reachable trainable parameters on either side reject),
exact tied-leading max-pool TP expansions, position-reduction, spatial-pool and spatial-transform covariance-aware
TP fluctuation transforms/moment/first-step statistics;
unfold moment, first-step and TP covariance statistics remain unavailable;
transposed convolution rejects: needs rule-model encoding plus differential witnesses for the effective input
and output tap-count fans (attrs); depends on PR #15/#16 (formal/TensorEngine/Rules/, rule language), do after
they merge;
cross-build pool configurations, dtype-changing reductions, and unequal-rank virtual broadcasts reject.
Other rejected frontend items: width-dependent tables other than rope's cos/sin and an added buffer (a
multiplied one has no entry-scale rule; one not read from a module buffer has no values at other scales),
noncanonical position selection,
runtime-ID comparison execution,
runtime-variable execution after splitting a position axis or merging it with a non-position axis
(need executable redistribution rules),
uses of a runtime-selected fixed table other than views, selections, + and * (e.g. a scalar multiple of it),
selection arguments that scale with the width other than as a feature size, and multiplying by a growing
runtime-selected buffer,
runtime-derived functional pool configurations, scalar constants and parameter maps reject rather than freezing,
growing position-axis selection and duplicate index tables (need selected-use covariance rules), reordered feature axes,
a softmax over a feature axis not executed last (needs a layout step) or over a dim growing with its logits'
dims (`feature_softmax.joint_growth`: weights' change -0.83 Adam / -0.54 Muon for -1, findings),
reciprocal table division, nonsequential or unequal repeated blocks, varying spatial options or position selectors, non-feature trailing norms,
embedding `max_norm` where the ball binds or, at p = inf, may bind (the clipped table's scale law is not derived;
Θ(1) table entries (μP init or Adam updates) bind any fixed radius at a growing width) and in the Tensor
Programs limit, and MultiheadAttention averaged returned weights.
Open in the frontend: nested stacks and stacks traced with more than one block (refused); input gradients of a
fixed projection of a float input (`x @ B`) fail the check; a stack buffer fetched before the stream input
(refused); `autowrap_functions` primitives called as a module attribute (bypassed) or under Dynamo export
(inlined); structured user inits (eye, sinusoid, orthogonal) are redrawn as Gaussians by `init_`; rules carry no
optimizer identity (ADAM rules under a Muon descriptor are not refused); `parameterize` renders a derivation
with `issues`. Setup's per-dim size check refuses stored dims that merge a scaling dim with others (a stored
reshape), as it cannot tell their sizes apart.

## P0.10.4 Rules as data, per-parameter exposure and single-toggle provenance: done

See `docs/done.md`.

## P0.10.5 Library hygiene

Public API, lazy imports, README examples, inline API docs, and the non-uploading package
check are done (`docs/done.md`). Open: an authorized versioned PyPI release, which needs a license and absolute
README links.

## P0.10.6 Two-moment batch / duration rule (partial)

The general transform rule derives coefficients and assumptions
from each group's moment scales, response law, gradient-coupled L2 and user-declared
memory clocks (response/covariance laws for sub- or longer-than-horizon clocks are declared, not derived from
the clocks). Open: derive the response law from a clock (Adam's centred fixed-filter response under Gaussian
innovations and a frozen parameter is proved, P0.11), and prospectively validate vector/matrix convergence
with held-out null/power and a preregistered GPU run. See `docs/research/adam_clock_rule.md` (external response
laws remain unverified). Prove the ordinary-exposure product limit under a vanishing-maximum hypothesis (the
exact-log identity alone is trivial and not claimed).

## P0.10.7 Public transfer evidence

CPU evidence on HF Llama and timm ViT is in (findings 2026-10-31); on ViT the
width-512 gap is per-role base constants (task 42, findings 2026-11-01). Open:
- one GPT run at ≥ 2k width transferred from a small proxy, base constants tuned on the proxy;
- μP across the full sweeps has one seed (pre-registered budget drop; 3 seeds only at the width target);
- batch and duration transfer are the weakest axes (P1.7: mup Adam's γ ≈ 0.33 against the weak-force ½, not excluded;
  the earlier 0.36 was HyperP, which the engine leaves undetermined): state them as such until validated;
- from task 42, derivation first, then a coordinate check, before calling anything a bug:
  - Llama's RMSNorm-gain lr (lr 1; 1-D, undecayed here) gains at d 512 and not at d 128, also with out at its
    optimum (registered): re-derive its width exponent.
  - ViT out (`head.weight`: lr n^-1, wd n; shift +0.71; Llama's head, same rule, +0.12) and hidden (`qkv`, `fc1`:
    lr n^-1, wd n; shift +0.93, gain not above null): null-fired, noise-limited leads.
  - ViT vector (norm gains, `qkv` / `fc1` biases: lr 1; `proj` / `fc2` biases: lr L^-1) and other (`head.bias`:
    lr 1): null-fired, gains not above the null role's; vector's same-sign seeds are by construction: leads.
  - ViT write (`proj`, `fc2`: lr L^-1 n^-1, wd L n): optima flat at both widths (registered); the registration is
    silent on flat optima, and not re-deriving it is a decision. Recheck it, best near frozen (post hoc), at a
    longer horizon and at zero init.
  - Document per-group constants: editing `group["lr"]` after `Traced.param_groups` sets one, and under torch
    AdamW also scales lr·wd, while the engine's decay rule is derived at its own lr. The engine's structural role
    is `Rule.role`; task 42's six labels are experiment code (`experiments.release.arms.engine_roles`).
- depth-axis discovery on HF blocks: `repeated_blocks` traces a standalone decoder layer without inputs (FX and
  export both reject it), so HF models need `stacks=`; capture each block's call inputs instead.

## P0.10.8 Muon width rule under a fixed-depth quintic (partial)

The fixed-K per-direction criterion and joint
evaluated-input capture are stated; MP and weighted-covariance behavior is tested around the bulk crossover.
`Derivation.capture` (`capture.py`, exported in `Rule.capture`) derives or states own-input, population,
persistence and depth obligations per parameter; rule A and descent are proved for the executed
`Ops.orthogonalise`, the ledger, key-null algebra and Kantorovich abstractly (`Proofs/Capture.lean`); a diffuse
obstruction is only a conditional alternative and does not change the lr or its capture contract. Open:
(a) rule B derives the input mean-energy bound from a `MEAN` law and, for one non-transposed,
non-embedding, non-convolutional linear use, the centred single-use VJP decomposition; cotangent-share,
centred-remainder dominance, other matrix-operation decompositions, and a decomposition and bound for sums of
shared-parameter use-site VJPs remain open. The depth cone still needs the executed
residual/Jacobian pairing, projection sign,
depth-uniform residual share, conditioning, comparable size, transport, and momentum preservation;
(b) feedback reachability selects DeepSeek's in-block mHC `hc.fn` projections, but no primitive/VJP theorem
connects it to their measured rule-B failure. The current model-zoo graph propagates the same `FRAME` law and
dictionary-gap premise through these projections, the kv / gate value paths, and terminal `collapse.fn`;
derive the missing primitive/VJP distinction before making a rule-B separation.
Kimi K3's fixed fan-out weights drift (median slope -0.18 over n <= 256): Θ(1) or slow decay is
unresolved; (c) the KDA output projection's input (a gated delta-rule read) measures near-diffuse when
rank-capped (fresh slope -0.89); deriving the stated joint score/value-independence premise for trained reads
remains open; (c) is otherwise complete;
(d) is complete; (e) the step constants' `action_ratio`
credits a shared component a position-null use cannot capture: no measurable effect on one ReLU-mean block
(8 seeds), unchanged; (f) the key null's VJP form and the depth cone's PSD-kernel model are not derived from
the executed ops; (g) depth tying gives shared storage and an accumulated update, but not value/Jacobian
transport: derive whether the executed repeated-block dynamics at the derived alpha imply a depth-uniform
cone, bounded variation, or Holder field for the use-site gradients; until that missing transport lemma,
per-use capture is undetermined; (h) derive
joint sign symmetry and the width-uniform lower sample-energy bound used to preserve diffuse capture through
normalised-residual RMS rescaling from supported input and primitive laws.

## P0.10.9 Fixed-filter and asymmetric-noise validation

Conditional outputs are in `docs/done.md`; Adam's centred
response under Gaussian innovations is proved in Lean for the fixed class and a frozen parameter (P0.11;
D3 and C5-C6 paper-only). Open: the same for non-Gaussian laws and for Muon, Lion and sign; measure the skew statistic
E[d²(m − m′)]/s_B³; on GPU test the B^0.64 / B^0.28
signatures required by a true 0.36 batch exponent.

## P0.10.10 CompleteP α = ½ comparison (partial)

Checked concrete-shape traces compare the paper's α = ½ and α = 1
coefficients with fixed $d_\text{head}=64$, growing head count, FFN width $4N$, and executable
$L^{-\alpha}$ residual factors. Open: lower and execute the paper's width-varying per-head ALiBi table through
`frontend.trace(check=True)`; that lowering is not implemented.

## Architecture lint (release item, 2026-10-23)

Done: `docs/done.md`. Open:

- a precision-range check;
- nGPT's residual derives no init depth sum (claims.NORMALIZED_RESIDUAL_FORWARD: the unit RMS only): lint reports it
  unchecked;
- a tied weight's gradient sum is coherent only when every update of its block is depth-tied
  (`solve._tied_gradient_gains`): per parameter needs a stated stream-gradient coherence assumption; a per-layer
  buffer counts as differing across blocks (stated);
- the demo on SD3 (rejected: a feature split after its patch conv) and the frontier replicas; an embedding's
  `padding_idx` row is modelled unread, so lint reports it dead (OLMoE) although a checkpoint's nonzero row is read;
- per-entry liveness has no invariance kind for a per-position shift along a feature dim (`feature_softmax`'s
  logits, a centred norm's input): a parameter whose every change is one is not found dead;

## Index-level liveness (the dead-parameter check, generalised)

Each primitive states, per axis (position,
feature, head, group, expert), which input indices each output index depends on: identity, all-to-all,
mask-shaped, or a shifted / restricted range for concat, slice and reshape. A backward pass from the loss then
gives the demanded index set of every tensor; a parameter (or the rows / columns / heads of one) feeding only
undemanded indices is dead by structure.
- Validation is general, not fitted to any example:
  - every rule gets a conformance test against autograd: predicted-dead entries have exactly zero gradient, and
    predicted-live ones are nonzero at a generic point;
  - a randomised test over generated graphs made from all primitives.
- Real architectures are held-out checks, run unchanged after the analysis is built: MMDiT's last joint block
  (text queries dead, text keys and values live), CLS / pooled readouts, causal last-position readouts, register
  tokens, unrouted experts.
- Done for every primitive (part 1, `liveness.py`, `linting.py`). Open: gathers' index maps are evaluated by
  running the op on integer labels (exact for a copy and checked by a permuted relabelling, but not a declared
  rule; a declared map would duplicate each op's executor); deadness is checked at one executed size; a
  hand-built graph needs `sizes=` consistent with its reshapes (the graph holds growth, not base sizes);
  cancellations beyond the primitives' invariance kinds (`Primitive.invariance`, carried per entry) and
  identical operands are not seen (e.g. a doubly stochastic mixing of identical streams); the frontend refuses
  runtime position extents (`x[:, t.shape[1]:]`) and constant-zero padding (`torch.zeros`, `F.pad` on features).

## Gauge directions (`rescaling.gauges`)

Open: shift gauges (a bias's feature mean before a LayerNorm, a softmax
logit bias); pinned: delta_rule, depth stack ops, keymask, sink_softmax, offset, route's scores; the rules'
conformance test skips norm clamp, BatchNorm, GroupNorm, constant_gain, crop / zero padding, the identity
activation, a table scale and a position sum; the dense elimination (~3 s on gpt(12)) runs in every lint (task 36).

## Prior-art follow-ups from Modula (2026-10-23)

Sources: `references/modula`, `docs/papers/modular_norm.md`.

- a normalised-update default: rejected as a global default (findings 2026-10-23 "A normalised-update default
  buys maximality, not safety"); open as a per-transform step (normalised SGD, declared non-worst-case update
  structures) with the duality-based optimizer below;
- per-slice orthogonal init of a fused matrix (one stored QKV is drawn as one orthogonal matrix, `init_law`);
- the cost of the tangent step, orders of magnitude over a raw step, most for rectangular matrices and the ℓ∞ ball
  (see `tangent`); the multiplier's warm start saves little;
- tangent steps for directions that are LMOs of balls `UnitBall` cannot hold: a shape-function radius
  (update-RMS matching by shape: Muon's sqrt(max(rows, cols))) or a weight-relative one (LARS's Frobenius ball at
  the weight's scale); both are refused now (`Transform.unit_ball`);

## Superset of Modula (2026-10-23)

Missing today:

- *Automatic duality-based optimizer: open parts* (`dual.DUAL` landed, done.md):
  - a tied or packed parameter's `max_norm` step is within a factor C of steepest descent only for an exact own
    step; the executed Newton-Schulz one is not exact;
  - `Dual(solve=True)` (ADMM where C > 1, one SVD per operator use per iteration) is too slow as a default: a base
    proxy with d < sqrt(vocab) (d = 128, vocab 32000: C = 1.4) runs the within-C step, so its tuned base constants
    carry an O(1) proxy-vs-target factor of at most C;
  - a max no use's norm bounds along the scaling axes is refused; the uses' derived multipliers are not in their
    norms (findings 2026-10-30);
  - a tied lookup's change grows like n^(1/2) at 128 positions, d <= 128 (hypothesis: d below its gradient's
    rank): `Dual(rank="auto")` is not validated on it;
  - width transfer of one base lr under DUAL is validated only by CPU conformance; a GPU lr sweep is not packaged;
  - grouped W_o's 4-16 head crossover is unexplained, steeper under DUAL through the lookup's column step
    (findings 2026-10-23);
- *Lipschitz certificates* (`lipschitz`, done). Open:
  - the heads' spread premise (`lipschitz.spread`) covers attention's scores and average, not the delta rule's
    heads; it is measured at one shape, not derived from the rules, and training can concentrate a head;
  - Sinkhorn's 4^iters (a contraction argument needs more than the bound algebra's sums, products, min and max);
  - no rule: grouped convolution and unsplit spatial unfold (two dims in one executed axis), batch-statistics
    norms, position sums (the constant is the reduced count, which the certificate's context does not carry);
    no finite bound: top-k routing and key masks;
  - growth (`lipschitz_growth.exponents`) along depth only for blocks affine in their stream input's magnitude with
    a Lipschitz constant free of it (pre-norm streams); unit scaling's op constants, fixed tables and dim-read
    key counts have none. Theta(1) along depth at alpha = 1 hides exp(sum c) (findings 2026-10-30).
- Already covered or exceeded: width / depth transfer (plus batch, duration, heads, experts, ε, wd), numerical
  soundness (unit-scaling gauge; precision analyses in `precision/`, reported by `lint`).

## Reach roadmap (2026-11-04 review plus the architecture probe)

The probe (`cl-arch-probe`, `results/arch_probe/REPORT.md`): 40 cases in 14 families, 13 trace and derive, 27 rejected
loudly at trace time. Its suspect rules went to task 68 (#110). Status per gap:
- **Data masks** (runtime padding, packed per-document masks): the largest practical gap. Needs a visible-count law
  from the data, stated as an input, not fitted. Not started.
- **MoE as libraries write it:** HF grouped_mm dispatch, DeepSeek-style per-expert routing biases, capacity limits,
  expert weights stored as one (members, in, out) tensor. Not started.
- **Norms over batch / group axes:** #110 settles BatchNorm's width exponents and states its batch / duration rules as
  leading order in B. Still open: BatchNorm's init prediction, first-step constants, TP limit and unit-scaling
  constants, and all of these for GroupNorm.
- **R1, ops and layouts** (task 80): done for exp, abs, leaky_relu, sqrt on a derived floor, integer powers, roll,
  fixed-extent cumsum / cumprod, NHWC / NCHW layer scale, stack, zeros_like, size-1 feature broadcasts,
  feature pads by a fixed fraction, einsum as one matmul, runtime-extent pads and slices. Traces, conformance open
  (findings 2026-11-07): in-batch scores, Swin window partition and patch merging, fixed-index maps (nodes as
  positions; GAT's edge softmax over fixed groups). ConvNeXt (custom, timm) passes
  module conformance; CLIP's logits at a fixed temperature. Open:
  - refused: sqrt off a derived positive floor, fractional powers; scans over a growing extent (findings 2026-11-06);
    fixed pads of a growing axis; one coordinate of a width-scaling axis; maps over the batch axis; einsum beyond one
    matmul;
  - entry tails only for linear, bias, add, mul, act, gain, feature sums and views (exp of a norm, concat or crop is
    refused); the sub-Gaussian branch's rules are stated, not proved;
  - exp's M = O(1) is stated (`bounded_input_range`), including that the range persists through training (only caps
    hold at every step; a trained producer's range is derived at init only); the Lipschitz certificate evaluates M at a
    shape and certifies its growth only where caps bound it;
  - AbsInt: init obligations for sqrt and leaky_relu (`Rules.actOp` has no entry), step obligations for exp and sqrt;
    the act_range witness uses a constant input (should be a bounded random one);
  - scan has no Lean statement (its exact rows rest on the prefix-sum map's singular values in [1/2, K], unproved);
  - leaky_relu's closed-form second moment (ACT_LEAKY_RELU_FORWARD) is proved but its constant comes from quadrature
    (no `second_moment_claim`);
  - a fixed additive score table before softmax (Swin's shifted mask), on any layout;
  - F-12 (classifying unknown elementwise maps by probe: no proved claim would back them); a parameterised
    `Rules.actOp` for activation families;
  - GAT: a hidden-parameter dot product read as a constant-init gain; the max-shifted edge softmax; batch rules under
    in-batch scores; a scan Lipschitz rule;
  - measured misses (GCN readout, CLIP `logit_scale`, GAT, Swin score paths): findings 2026-11-07 (open).
  - smaller: a literal constant fused into a mean or sum fails the graph check (`x.sum(-1) * 0.5`); `pretrained` is
    known only after the build (a frozen gain's tail is refused at derive, not trace); `primitives.act._capped`
    reads only the immediate producer; sqrt's `strictly_positive` holds only on its floored domain; scan / position
    tables overwrite a producer's layout (the IR does not mark a default layout from a verified one).
- **R2, recurrences:** Python-loop scans lowered to a scan primitive (cumsum of log-gates → exp → kernel contraction,
  per p12's compositional framing; delta_rule or a diagonal scan for Mamba-1); module-attribute `torch_ops`
  recognition; nn.LSTM / GRU (crash → lowering or a clean refusal). Unblocks Mamba, RWKV, GLA, DeltaNet loops, LSTM /
  GRU.
- **R3:** growing + fixed fused outputs (MLA) and strided rope slices; Perceiver latents; token mixing (MLP-Mixer);
  U-ViT depth stacks; loss inside the module (int targets, label smoothing, in-batch contrastive); randomness in
  forward (`randn_like` as a named draw: VAEs).
- **Smaller:** SD3 MMDiT's feature reshape after conv-and-flatten positions; train-mode LayerDrop (a random branch);
  reshapes that merge or split parameter axes.
