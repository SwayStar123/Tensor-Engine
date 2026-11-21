GPT-6 · exact serving model ID unavailable

## P200(a) — `tensor_engine/primitives/`

**The recorded release coefficient refusal is the unsplit router update in DeepSeek-V4.1’s default optimizer.** P156 lists 14 parameter names at the encoder route and 33 at the decoder route, with 33 distinct names across both. The numeric rows are still printed and marked `*`. P156’s Adam section has four grown-map certification issues from outside this directory. Its default-optimizer section also has two degeneracy diagnostics and four `RowBlocks` issues from outside this directory. The P157 dense Llama, GDN, and KDA tables have empty `unresolved:` lists for Adam and Moonlight. [P156 rendering](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P156-engine-9ca8e43e5.txt:176>), [dense](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P157-llama-engine.txt:21>), [GDN](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P157-gdn-engine.txt:69>), [KDA](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P157-kda-engine.txt:72>)

The demo arm passes Adam and `TrainingScale.weak_force` to `parameterize`. P156 is a separate four-axis snapshot without a training schedule. P157 traces width for GDN and KDA, and width and depth for dense Llama. I use those snapshots for what they record and mark optional analyses or changed graphs as variations. Where an earlier refusal can stop the same request, the row describes the local trigger. [Demo arm](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/experiments/release/arms.py:382>), [P156 renderer](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P156-engine-script.py:23>)

**Reading the inventory.** Paths are relative to `tensor_engine/primitives/`. **L/G/K/D** are dense Llama, GDN, KDA, and DeepSeek-V4.1. **V** means *on a realistic variation*, followed by the variation. **FS** is `FirstStepRefused`, **UFS** its `UnsupportedFirstStepError` subclass, **DE** `DerivationError`, **LR** `LimitRefusal`, **FE** `FrontendError`, and **UM** `UnsupportedMeasurementError`. “Step” means first-step constants. “Derivation” means the coefficient result can fail as a whole at that site. Cluster numbers identify the missing theory. Shared emitters and explicit exclusions are listed at their own lines, with duplicate effects counted once.

I checked the shared classes in `errors.py` and the primitive-local subclasses. `BoundedCopySum`, `ScaleTooComplex`, `CaseSplitLimitError`, `CertificateValidationError`, and `SearchExhausted` have no emitting site here. There is no local `Undetermined(...)` construction or literal `undetermined (` formatter. The local clamp uses the imported TP `UNDETERMINED` reason, and the mHC rule emits its own undetermined-depth message. The golden grep found **6,171 cells**: 4,664 Muon fixed-beta, 232 Adam fixed-beta, one Lion fixed-beta, 1,272 fixed-memory compatibility failures, and two no-iso-horizon failures. Those five reasons originate in `sde.py`. Declaring batch or tokens axes and fixing betas can therefore add schedule refusals without reaching a new Part (a) site. [Shared errors](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tensor_engine/errors.py>), [golden example](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tests/golden/derivation/transformer.txt:4610>), [schedule sources](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tensor_engine/sde.py:1114>)

## Sites

| File:line | Kind | Trigger | Refuses | Root cause | Reach |
|---|---|---|---|---|---|
| act.py:221 | ValueError | Activation absent from registry | Graph and coefficients | 16 · activation rule | No, release activations registered |
| act.py:225 | DE | Ranged activation lacks positive floor, bounded range, or admissible tail, as applicable | Graph and coefficients | 16 · input-law premise | V, activation such as unfloored square root or exponential on a heavy-tailed input |
| act.py:255 | DE | Graph rewrite invalidates the same range premise | Derivation | 16 · input-law premise | V, free or rewrite the multiplier that supplied the premise |
| act.py:376 | `no_rule` | Square-root input has no certified positive floor | Lipschitz bound | 16 · input floor | V, unfloored square root |
| act.py:385 | `no_rule` | Certified input range reaches executed activation’s overflow threshold | Lipschitz bound | 16 · finite-format activation range | V, exponential activation and smaller-range dtype |
| act.py:402 | `Outside` | Activation claim supplies no constant Lipschitz value | Init min width | 2 · NETSOR nonlinearity | Unknown for an individual release activation |
| attend.py:262 | UFS | A visible query row reads exclusively zero values | Step | 19 · zero-energy row | V, all-zero visible values |
| attend.py:274 | UFS | Score-gradient transport receives no loss kernel | Step | 9 · attention loss kernel | Unknown, D first-step request |
| attend.py:284 | UFS | Transported value cotangent has zero mean energy | Step | 19 · zero-energy covariance | V, degenerate attention cotangent |
| attend.py:397 | DE | Every query row has zero output variance | Predicted attention correlation | 19 · zero-energy covariance | V, all-zero visible values |
| base.py:55 | DE | Mapped initial values or directional derivatives are nonuniform or nonfinite | Mapped init and gradient coefficient | 16 · parameter-map init law | V, heterogeneously mapped parameter |
| base.py:190 | DE | Raw orthogonal matrix map is grouped or has axes other than identity/transpose | Orthogonal init | 16 · mapped orthogonal law | V, orthogonal init in a packed/grouped storage layout |
| base.py:1115 | `undeclared` | Primitive declares its sums as a reason string | Accumulation precision | 4 · sum gain | V, D accumulator precision request, via Sinkhorn |
| base.py:1167 | LR | Op inherits the default TP implementation | TP limit | 22 · missing limit instruction | Unknown for release paths, shared fallback |
| base.py:1186 | UFS | Default first-step hook has an explicit exclusion | Step | 5 · declared first-step exclusion | V, G/K/D first-step request, via the declarations below |
| base.py:1225 | `Outside` | Op has no NETSOR instruction override | Init min width | 2 · NETSOR instruction | V, min-width request on all four, e.g. upstream normalization |
| base.py:1295 | `UndeclaredSums` | An accumulation caller supplies an undeclared-sum reason | Accumulation precision | 4 · sum gain | V, D accumulator precision request |
| base.py:1536 | FS | Gain’s init value is a draw, an unknown traced law, or pretrained | Step through gain | 10 · random gain mixture | V, random or pretrained gain on L/G/K/D |
| base.py:1798 | DE | A consumer needs counts from an underived key restriction | Attention counts and coefficients | 17 · visible-pair count | V, compose unsupported restrictions before attention |
| base.py:1881 | DE | Union of readers’ visible counts is direction-dependent | Pair-exposure coefficients | 17 · monomial union of counts | V, different growing key counts across attention readers |
| base.py:1895 | DE | Reader and contraction counts cross by ray, without a caller-declared count | Pair-exposure coefficients | 17 · monomial count cap | V, independently growing key sets and cap |
| base.py:1908 | DE | Nested mask counts have no monomial minimum | Pair-exposure coefficients | 17 · monomial intersection of counts | V, nested masks with independent growth axes |
| base.py:1928 | UFS | Key-side statistical extent differs from key count | Step | 9 · key extent transport | Unknown, D asymmetric attention first-step request |
| base.py:1960 | DE | Attribute dimension lacks a linked axis on the required side | Axis-dependent analysis | 18 · coordinate correspondence | Unknown for release layouts |
| base.py:1994 | DE | Physical axis cannot be identified with a symbolic feature axis | Axis-dependent analysis | 18 · coordinate correspondence | V, ambiguous packed layout |
| bias.py:213 | DE | A nonleading stored bias axis has no corresponding output axis | Bias provenance and coefficients | 18 · gathered-axis correspondence | V, nonleading gathered bias |
| bias.py:242 | `no_rule` | Layout fails to identify feature axes to which the bias is added | Lipschitz bound | 24 · layout-aware bound | No, release biases use declared layouts |
| bias.py:248 | `Outside` | Bias has a random init | Init min width | 2 · random-bias instruction | V, randomly initialized bias |
| concat.py:151 | DE | Symbolic dimensions identify zero or multiple possible feature join axes | Graph and coefficients | 18 · symbolic join axis | V, ambiguous feature concatenation |
| concat.py:283 | `no_rule` | Trailing join axes and recorded feature axes disagree | Lipschitz bound | 24 · layout-aware bound | Unknown, D layout-dependent analysis |
| concat.py:321 | UFS | A position-joined part has no known position extent | Step | 9 · key extent transport | Unknown, D first-step request |
| concat.py:325 | UFS | More than one position-joined part carries signal | Step | 9 · cross-part positional covariance | V, D first-step request with live near and far parts |
| concat.py:356 | UFS | Feature parts have unequal mean squares | Step | 11 · coordinate heteroscedasticity | V, unequal-scale feature join |
| concat.py:360 | UFS | Feature parts have unequal position extents or score classes | Step | 11 · joint feature/position statistics | V, feature join of score parts |
| concat.py:383 | UFS | Score-row cotangent must be split over feature parts | Step | 11 · score-profile transport | V, feature-joined attention scores |
| concat.py:396 | LR | TP concat is along features | TP limit | 22 · feature concat instruction | V, feature concat, e.g. replace a projection with joined projections |
| contract.py:324 | UFS | Score cotangent has energy but transports zero covariance to an operand | Step | 19 · zero-energy covariance | Unknown, degenerate score cotangent |
| contract.py:344 | UFS | Softmax row statistics were built from different score classes | Step | 9 · positional class transport | V, intervening op drops classes before softmax |
| contract.py:368 | UFS | No softmax row law and input positions have zero or unequal scales | Step | 9 · heterogeneous score rows | V, soft-capped or otherwise transformed heterogeneous scores |
| contract.py:374 | UFS | Independent-row fallback sees unequal query/key counts | Step | 9 · rectangular score cotangent | V, D asymmetric indexer path with first-step request, subject to earlier gates |
| delta_rule.py:349 | DE | Per-channel gate law needs a Gaussian map under a different init law | Predicted init moments | 13 · non-Gaussian gate law | V, G/K with dense gate-law provenance and non-Gaussian init |
| delta_rule.py:356 | DE | Gate’s nonlinear law needs activation input moments absent from context | Predicted init moments | 13 · gate-law moment provenance | Unknown, G/K pooled gate reading in the demos |
| delta_rule.py:436 | First-step exclusion | Causal matrix-state recurrence needs data-dependent transition products | Step | 5 · recurrent cotangent moments | V, G/K first-step request, after earlier gates |
| delta_rule.py:569 | DE | Erasing state has a growing effective memory | Graph and coefficients | 13 · growing erasure-memory law | V, G/K with growing memory or decay removed and a growing horizon |
| delta_rule.py:571 | DE | Effective memory is an envelope and the rule needs a monomial | Graph and coefficients | 13 · piecewise memory law | V, G/K with a declared memory crossover |
| delta_rule.py:816 | FS | At multiple positions a gate has negative `rho`, or positive RMS and zero `rho` | Predicted init moments and step | 13 · gate law outside nonnegative i.i.d. reading | V, G/K with signed or nonconforming gates |
| delta_rule.py:827 | FS | State-energy transition has spectral radius above one | Predicted init moments and step | 13 · noncontractive recurrence | V, G/K with destabilizing gate gain |
| delta_rule.py:862 | FE | A recurrence operand lacks `(B, P, *features)` layout | Trace | 26 · FX lowering | No, release recurrence inputs have this layout |
| depth_push.py:40 | First-step exclusion | Write targets a depth-stack coordinate | Step | 21 · depth-indexed moments | No, release models have no depth stack |
| depth_read.py:141 | First-step exclusion | Pseudo-query softmax reads depth-stack entries | Step | 21 · depth-indexed moments | No, release models have no AttnRes read |
| depth_read.py:337 | FE | Query is not a direct parameter | Trace | 26 · FX lowering | No, no AttnRes read |
| depth_read.py:339 | FE | Query parameter is used twice | Trace | 26 · shared-query lowering | No, no AttnRes read |
| depth_stack.py:64 | First-step exclusion | Statistics would need the block-entry axis and its use count | Step | 21 · depth-indexed moments | No, no depth stack |
| depth_stack.py:159 | FE | Stacked tensor lacks `(B, P, *features)` layout | Trace | 26 · FX lowering | No, no depth stack |
| dropout.py:176 | FS | Training-time prediction reads dropped attention weights | Predicted init moments | 20 · dropped attention row law | V, L/G/K with attention dropout |
| dropout.py:196 | FS | Active dropout shares one mask per example | Step | 20 · jointly masked cotangent | V, stochastic depth |
| dropout.py:199 | FS | Attention prediction metadata contains undropped softmax weights | Step | 20 · dropped attention row law | V, attention dropout, ordinarily masked by line 176 |
| dropout.py:229 | LR | Fading per-example variance correction lies beyond retained TP orders | TP limit | 20 · fluctuation series window | V, sufficiently fast fading stochastic depth |
| dropout.py:239 | LR | Other nonconstant-width noise ratio, including coordinate rare events | TP limit | 20 · width-varying mask process | V, width-scaled coordinate dropout |
| dropout.py:273 | FE | Drop path omits inverse keep-probability scaling | Trace | 26 · non-inverted mask lowering | V, non-inverted stochastic depth |
| dropout.py:278 | FE | Stochastic depth shares one mask across the batch | Trace | 26 · batch-shared mask lowering | V, batch-mode stochastic depth |
| dropout.py:288 | FE | Training flag differs across builds | Trace | 26 · consistent trace family | No, release trace keeps the mode fixed |
| dropout.py:292 | FE | Rates mix zero and nonzero, or a rate is outside the allowed interval | Trace | 26 · consistent mask family | V, schedule turns dropout on across traced sizes |
| expand.py:187 | UFS | Fixed-axis copies have unknown cotangent correlation | Step | 11 · copy cotangent covariance | Unknown, D copied-stream backward |
| expand.py:249 | UFS | Growing-copy orthogonality, correlation, or copied direction is missing | Step | 11 · copy radial covariance | V, expand a growing copy axis before a normalizer |
| feature_reduce.py:111 | ValueError | Reduction absent from supported operation set | Graph and coefficients | 25 · reduction rule | No, no such release reduction |
| feature_reduce.py:244 | FS | Feature reduction requests first-step moments | Step | 21 · coordinate covariance | V, add explicit feature reduction |
| feature_softmax.py:50 | First-step exclusion | Softmax groups a position axis | Step | 21 · grouped positional moments | V, grouped position softmax, ordinarily masked by line 199 |
| feature_softmax.py:87 | DE | Declared softmax axis is physically nontrailing | Graph and coefficients | 18 · executed feature-axis map | V, nontrailing feature softmax |
| feature_softmax.py:90 | DE | Softmax axis and its logit-source axis grow jointly | Softmax change and coefficients | 25 · joint-growth softmax | V, grow expert/feature count with the logits’ source axis |
| feature_softmax.py:199 | FS | Prediction reaches position-grouped softmax | Predicted init moments and step | 21 · grouped positional moments | V, grouped position softmax |
| feature_softmax.py:233 | LR | A masked group has no visible entry | TP limit | 19 · undefined empty normalization | V, fully masked group |
| gain.py:160 | Gain refusal call | Gain has unknown init value | Step | 10 · random gain mixture | V, random or pretrained gain |
| grouped.py:137 | FE | Grouped weight is not a direct parameter | Trace | 26 · grouped-weight lowering | No, D uses direct expert weights |
| grouped.py:141 | FE | Weight lacks three axes `(G, out, in)` | Trace | 26 · grouped-weight lowering | No, D expert weights have three axes |
| grouped.py:146 | FE | Batched operand’s pre-feature axis is not the group | Trace | 26 · grouped-input lowering | No, D uses the matched group axis |
| grouped.py:148 | FE | Trailing input feature is not weight fan-in | Trace | 26 · grouped-input lowering | No, D matches fan-in |
| grouped.py:154 | FE | Input feature prefix differs from required prefix | Trace | 26 · grouped-input lowering | No, D matches the prefix |
| hyper_residual.py:118 | DSL `Fail` → DE | Column deficit times depth grows | Depth transfer and derivation | 15 · accumulated mixing leakage | V, D with a mixing defect that accumulates along depth |
| hyper_residual.py:161 | DE | Stream count grows and product estimate is one-sided | Forward scale and coefficients | 15 · growing-stream lower bound | V, D with growing mHC stream count |
| hyper_residual.py:176 | DE | Mixing producer supplies no executed matrix bound | Depth transfer and derivation | 15 · stable mixing products | V, D with unconstrained mixing |
| hyper_residual.py:186 | DE | Start is not copy-constant and writes lack structural noncancellation | Forward scale and coefficients | 15 · stream noncancellation | V, D with unequal starting streams and unconstrained writes |
| hyper_residual.py:385 | UFS | An operand lacks stream-axis second moments or mean | Step | 11 · stream joint moments | V, D first-step request with underived stream moments |
| keymask.py:60 | DE | Declared count and its cap cross across rays | Visible counts and coefficients | 17 · monomial count cap | V, independently grow window and key extent |
| keymask.py:140 | DE | Derived key/query counts are nonmonomial | Visible counts and coefficients | 17 · monomial mask counts | V, independently growing mask dimensions |
| keymask.py:189 | `no_rule` | Top-k mask has a jump at selector ties | Lipschitz bound | 7 · selection discontinuity | V, D Lipschitz request on indexer mask |
| keymask.py:225 | FS | First-step pass reaches a top-k key mask | Step | 6 · selector covariance | V, D first-step request, conditional on reaching the mask |
| keymask.py:246 | `refuse_untracked` | Selector carries untracked noise | TP key selection | 12 · selector fluctuation law | V, D TP after a step with untracked selector noise |
| keymask.py:249 | `refuse` | Key-selection boundary ties to rounding at every retained order | TP key selection | 12 · resolved ordering | V, D TP with tied indexer scores |
| keymask.py:284 | FE | Query and key axes are not the final position axes | Trace | 26 · pairwise layout lowering | No, D supplies the expected axes |
| linear.py:163 | UM | Convolution’s spatial attrs were not captured | Execution/measurement | 23 · recorded execution metadata | No, hybrid shortconv uses a separate primitive |
| linear.py:543 | `no_rule` | Grouped convolution’s grouped output lacks a supported layout | Lipschitz bound | 24 · layout-aware bound | No, no grouped spatial convolution |
| linear.py:547 | `no_rule` | Layout does not place channels on the convolution axis | Lipschitz bound | 24 · layout-aware bound | No, no spatial convolution |
| linear.py:549 | `no_rule` | Nonconvolutional map lacks trailing feature axes | Lipschitz bound | 24 · layout-aware bound | Unknown for a release subgraph |
| linear.py:602 | `Outside` | Transposed, convolutional, lookup, grouped, non-Gaussian, or engine-scaled map | Init min width | 2 · fresh Gaussian map hypothesis | V, L/G/K/D min width, embedding lookup alone suffices for an affected path |
| linear.py:621 | FS | Weight use is transposed, convolutional, or grouped | Step | 6 · parameter-use gradient law | V, D grouped experts or L/G/K with tied head |
| linear.py:651 | UFS | Cotangent couples to a tensor other than this map’s input | Step | 11 · cross-input gradient law | Unknown, D first-step backward |
| linear.py:685 | UFS | Gradient profile varies across coordinates summed by the shared weight | Step | 11 · shared-use coordinate profile | V, shared map after unequal coordinate profiles |
| linear.py:736 | DE | A routed lookup needs dependence of selection on the looked-up ID | Lookup-gradient exposure and coefficients | 14 · conditional routing exposure | V, D route-local embedding or expert lookup |
| mix.py:103 | UFS | Correlated stream mixture has no fixed-axis cotangent correlation | Step | 11 · stream cotangent covariance | V, D first-step backward |
| mix.py:122 | UFS | Cotangent’s orthogonality to the weighted sum is unknown | Step | 11 · mixture radial share | V, D first-step backward through a normalizer |
| mix.py:126 | UFS | Cotangent loses a direction oblique to the weighted sum | Step | 11 · oblique gradient share | V, D first-step with normalized multistream reads |
| mix.py:305 | DE | Target axes and pairwise values appear together | Graph and coefficients | 18 · target/pair joint layout | No, D’s indexer mix has no extra target axis |
| mix.py:478 | FS | Pairwise mix weights are shared over keys | Step | 6 · shared-key weight statistics | V, D first-step request on indexer mix |
| mix.py:484 | UFS | Target stream mix lacks a bound on weights’ source sums | Step | 11 · varying stream-weight covariance | V, D with a target-axis stream mix and unbounded weights |
| mix.py:496 | FS | General target-axis mix sends every value to every target | Step | 6 · joint cross-target moments | V, D with a non-streamed target-axis mix |
| mix.py:542 | FE | Weight’s last axis is not a feature axis | Trace | 26 · mix lowering | No, D weights have the feature axis |
| mix.py:547 | FE | Values and weights have incompatible source axes | Trace | 26 · mix lowering | No, D sources match |
| mix.py:554 | FE | Weights broadcast across a value feature axis | Trace | 26 · broadcast lowering | No, D broadcast pattern traces |
| norm.py:450 | `no_rule` | Statistic couples batch or position slots | Lipschitz bound | 24 · slot-coupled bound | V, BatchNorm or position-group normalization |
| norm.py:453 | `no_rule` | Normalized trailing axes lack the required feature layout | Lipschitz bound | 24 · layout-aware bound | V, nontrailing feature layout |
| norm.py:488 | DE | RMS/LayerNorm statistic is not one trailing-feature group | Predicted init moments | 21 · grouped/slot moments | V, GroupNorm or batch/position statistic |
| norm.py:514 | Gain refusal call | Affine normalization gain has unknown init | Step | 10 · random gain mixture | V, random/pretrained norm gain |
| norm.py:517 | FS | First-step normalization is L2 | Step | 5 · L2 backward moments | V, G/K first-step Q/K request |
| norm.py:519 | FS | Normalizer needs a grouped or nontrailing statistic | Step | 21 · grouped/slot moments | V, GroupNorm or nontrailing statistic, often masked by line 488 |
| norm.py:563 | UFS | Small Gaussian statistic has unbounded or epsilon-dominated inverse moment | Step | 10 · inverse chi-square tail | V, at most two effective Gaussian coordinates and small epsilon |
| norm.py:614 | `GatedStatistic` | Per-use latent factors make divisor statistic nonconcentrating | Step | 10 · divisor/backward joint law | V, D first-step request through gated mHC statistics |
| norm.py:621 | UFS | Coordinate atom has a floor below mean square minus epsilon | Step | 10 · coordinate-atom inverse moment | V, small-epsilon norm after atom-producing activation |
| norm.py:628 | UFS | Positive-mass row atom contributes beyond the at-mean Jensen error | Step | 10 · row-atom inverse moment | V, normalize a row-gated or sometimes-zero residual branch |
| norm.py:632 | UFS | Underived statistic is over a fixed-size feature group | Step | 10 · nonconcentrating finite-group law | V, fixed-head norm after non-Gaussian features with missing row law |
| norm.py:639 | UFS | Cotangent lacks the required per-group radial share | Step | 11 · groupwise radial share | V, D first-step backward through a grouped stream read |
| norm.py:649 | UFS | Profiled cotangent passes through a norm of less than all features | Step | 11 · groupwise profile transport | V, profiled head/group norm |
| norm.py:666 | LR | TP particle width is indivisible by normalization group count | TP limit | 22 · grouped particle layout | V, GroupNorm at incompatible particle width |
| norm.py:684 | `refuse` | Base init is epsilon-controlled but the growing statistic outruns epsilon in the limit | TP forward limit | 3 · base-to-limit epsilon crossover | Unknown on the release inputs |
| norm.py:860 | `refuse_gradient` | Vanishing order is unknown or at/below threshold, with no radial inputs to save | TP gradient | 3 · inverse-normalizer tail | V, batch/position statistic or nonradial near-zero producer |
| norm.py:866 | `refuse_gradient_of` | Same tail failure with radial and nonradial producer inputs | TP gradient of each nonradial input | 3 · inverse-normalizer tail | V, G/K arm (d) TP, documented in todo |
| norm.py:907 | `refuse` relay | Clamp supplies a selection refusal reason | TP L2 branch | 12 · clamp branch decision | V, G/K with an unresolved clamp |
| norm.py:908 | `refuse_untracked` | Clamped L2 input carries untracked noise | TP L2 branch | 12 · selector fluctuation law | Unknown, G/K TP |
| norm.py:912 | `refuse` | Norm ties at epsilon or divisor is zero with nonpositive epsilon | TP L2 branch | 12 · unresolved threshold tie | V, G/K with threshold equality or zero input |
| norm.py:915 | `refuse` | Retained orders cannot determine clamp side | TP L2 branch | 12 · unresolved threshold order | V, G/K with pruned deciding order |
| offset.py:147 | `no_rule` | No scalar, table, or buffer records the fixed offset | Lipschitz bound | 23 · fixed data declaration | No, release offsets have recorded values |
| offset.py:209 | LR | A masked score offset is nonfinite | TP limit | 22 · extended-real offset | V, masked score table with nonfinite offsets |
| offset.py:296 | ValueError | Runtime-selected table lacks runtime extents | Table execution | 23 · runtime extent declaration | V, runtime-selected table with missing extents |
| offset.py:313 | FS / UM | Scalar prediction is asked to read a table, or execution cannot obtain its buffer | Predicted moments, step, or measurement | 23 · fixed-table law/data | V, table-valued bias or unavailable buffer |
| pool.py:275 | UFS | Random positional bias is shared across blocks | Step | 8 · shared-bias block law | No for D as rendered, CSA2 has no positional bias. V, add the V4-style bias |
| pool.py:280 | UFS | No complete pooling block | Step | 19 · empty output extent | V, D encoder with sequence shorter than its block |
| pool.py:284 | UFS | Positions have unequal logit variances | Step | 8 · nonexchangeable block logits | V, D with heterogeneous pooling logit variances |
| pool.py:291 | UFS | A complete block reads only zero values | Step | 19 · zero-energy block | V, D with a zero-value block |
| pool.py:320 | UFS | Pool cotangent lacks a loss kernel | Step | 8 · cross-block loss kernel | Unknown, D first-step backward |
| pool.py:416 | FE | Pool input lacks batch/position/channel layout | Trace | 26 · pool lowering | No, D layout traces |
| pool.py:429 | FE | Pool bias is not a direct parameter | Trace | 26 · pool-bias lowering | No, D has no pool bias |
| pool.py:434 | FE | Pool bias is not shaped as ratio by channels | Trace | 26 · pool-bias lowering | No, D has no pool bias |
| pool.py:524 | ValueError | Pool kurtosis helper receives constant keys mixed with Gaussian keys | Pool moments and step | 8 · mixed block-slot law | No, current `Pool.first_step` builds this law without constant keys |
| pool.py:549 | UFS relay | Shared-input pool helper supplies a failing premise | Step | 8 · joint values/logits law | V, D first-step request |
| pool.py:551 | `refuse` | Shared-input values meet nonzero-RMS random logits | Step | 8 · joint values/logits law | V, D encoder pool, if reached |
| pool.py:555 | `refuse` | Value/logit maps fail the supported independent Gaussian/linear shared-input pattern | Step | 8 · joint map law | V, D with uniformized logits but unsupported producer pair |
| pool.py:579 | `refuse` callback | Shared covariance recursion reaches input without i.i.d. Gaussian statistics | Step | 8 · input covariance law | V, D with uniformized logits and token/non-Gaussian source |
| pool.py:583 | `refuse` callback | Shared covariance recursion reaches an unsupported, zero, or non-independent map | Step | 8 · source covariance propagation | V, D with uniformized logits and a normed shared source |
| position_reduce.py:45 | First-step exclusion | Position reduction requests backward statistics | Step | 21 · position covariance | V, explicit position reduction, usually masked by line 213 |
| position_reduce.py:98 | ValueError | Operation is outside supported reductions | Graph and coefficients | 25 · reduction rule | No, no such release op |
| position_reduce.py:105 | DE | Position reduction also removes a feature axis | Graph and coefficients | 18 · output coordinate map | V, mixed position/feature reduction |
| position_reduce.py:115 | DE | A growing position reduction has reachable trainable upstream parameters | Parameter-gradient counts and derivation | 25 · reduced-use exposure | V, growing position pooling above trainable layers |
| position_reduce.py:185 | `no_rule` | Sum bound needs a reduced count not retained by the op | Lipschitz bound | 24 · count-dependent bound | V, unrecorded sum extent |
| position_reduce.py:203 | UM | Runtime output rows no longer match fixed table rows | Execution/measurement | 23 · runtime table extent | V, vary a table-driven pooling extent |
| position_reduce.py:213 | FS | Position reduction requests predicted moments | Predicted init moments and step | 21 · position covariance | V, explicit position reduction |
| position_reduce.py:219 | LR | Position reduction requests fluctuation coefficient | TP fluctuation | 21 · position covariance | V, TP position reduction |
| position_reduce.py:233 | DE | Signed table row can cancel coherent change | Graph and coefficients | 25 · signed reduction noncancellation | V, signed resampling/reduction table |
| position_reduce.py:277 | DE | A fixed-count pooling path sees a growing reduced axis | Graph and coefficients | 25 · growing pooled-count law | V, growing-extent pooling |
| reshape.py:74 | DE | Corresponding executed axes are packed on only one side | Axis-dependent analysis | 18 · packed-axis correspondence | V, one-sided packed view |
| reshape.py:83 | DE | Axis pair changes feature identity or crosses feature/position roles | Axis-dependent analysis | 18 · coordinate correspondence | V, repacking features with positions |
| reshape.py:94 | DE | Physical order of features differs from symbolic order | Axis-dependent analysis | 18 · feature order | V, inconsistent traced view layout |
| reshape.py:138 | DE | Canonical regroup sees features on nontrailing axes | Axis-dependent analysis | 18 · feature order | V, noncanonical feature regroup |
| reshape.py:146 | DE | Missing physical layout leaves repeated dims ambiguous | Axis-dependent analysis | 18 · repeated-dim provenance | V, unrecorded layout with repeated dims |
| reshape.py:150 | DE | Canonical inference contradicts the executed view | Axis-dependent analysis | 18 · canonical-layout premise | V, unrecorded noncanonical view |
| reshape.py:152 | DE | Canonical inference would lose an input feature | Axis-dependent analysis | 18 · feature correspondence | V, convolutional or packed view without recorded layout |
| reshape.py:161 | DE | Permutation arity differs from physical layout rank | Axis-dependent analysis | 18 · permutation correspondence | No, rendered layouts are valid |
| reshape.py:240 | DSL `Fail` → DE | Scatter is assumed injective but output grows larger than input | Backward exponents and derivation | 18 · injective scatter | V, use a growing replication as a slice |
| reshape.py:463 | ValueError | Runtime physical shape contains an unrecognized extent expression | Execution/measurement | 23 · runtime extent declaration | No, release traces have resolved extents |
| reshape.py:504 | UM | Slice changes feature cardinality without recording which features it keeps | Execution/measurement | 23 · selection metadata | V, abstract slice without executed indices |
| reshape.py:513 | UFS constructor | A reshape first-step rejection needs an exception | Step | 11 · reshape moment transport | Shared constructor for the reshape sites below |
| reshape.py:530 | UFS | Profiled cotangent crosses a moved/repacked layout with unknown feature map | Step | 11 · profile transport | Unknown, D first-step through mHC slices/views |
| reshape.py:534 | UFS | Score-row cotangent crosses feature selection | Step | 11 · score-profile transport | V, select score features before a loss |
| reshape.py:549 | UFS | Indexed axis is outside the supported position axis | Step | 27 · selection transport | V, index another position axis |
| reshape.py:551 | UFS | Position selector is Boolean | Step | 27 · Boolean selection transport | V, Boolean position mask |
| reshape.py:553 | UFS | Position selector lacks a concrete source extent | Step | 27 · selection extent | V, symbolic position indexing |
| reshape.py:561 | UFS | Selected positions have zero variance | Step | 19 · zero-energy selection | V, select only padded/zero positions |
| reshape.py:579 | UFS | Physical index cannot be matched to a feature | Step | 27 · feature selection transport | V, index a non-feature physical axis |
| reshape.py:586 | UFS | Feature slice assumes trailing features but layout differs | Step | 27 · feature selection transport | V, slice nontrailing features |
| reshape.py:592 | UFS | Output cardinality changes with no selection recorded | Step | 27 · selection metadata | V, abstract slice without executed selection |
| reshape.py:597 | UFS | Recorded kept-feature count differs from output count | Step | 27 · selection cardinality | V, scale a slice so integer rounding changes the count |
| reshape.py:608 | LR | A masked value crosses a packed physical layout | TP limit | 22 · structural mask transport | V, pack D score axes while retaining their mask |
| reshape.py:615 | LR | Pairwise physical index lacks a physical layout | TP limit | 22 · pairwise axis map | V, pairwise index without recorded layout |
| reshape.py:617 | LR | Moving pairwise axes lacks a physical layout | TP limit | 22 · pairwise axis map | V, pairwise permutation without recorded layout |
| reshape.py:625 | LR | Physical reshape does not preserve leading `(B,P,K)` | TP limit | 22 · pairwise axis map | V, fold a D score position axis into features |
| residual.py:142 | `undeclared` call | Normalized transport has no monomial horizon or no comparable-term sum gain | Accumulation precision | 4 · normalized-stream sum gain | V, Llama sphere geometry and accumulator analysis if the horizon/gain test fails |
| residual.py:155 | `Outside` | Residual renormalizes its stream | Init min width | 2 · normalized residual instruction | V, P157 Llama sphere geometry plus min width |
| residual.py:157 | `Outside` | Residual branch factor is engine-derived without a stated width law | Init min width | 2 · nonlinearity/coefficient width law | V, a derived residual factor plus min width |
| residual.py:293 | UM | Executed normalized residual needs an unrecorded step | Execution/measurement | 23 · normalized-step metadata | V, normalized residual without the step input |
| residual.py:405 | FS | Residual is normalized | Step | 21 · normalized residual moments | V, P157 sphere geometry plus first-step request |
| rope.py:67 | DE | No unique verified position axis for rotary | Graph and coefficients | 18 · rotary position map | V, rotary on an ambiguous pairwise layout |
| rope.py:99 | FE | Rotary input roles do not match batch/position/features | Trace | 26 · rotary lowering | No, Llama rotary uses the supported layout |
| rope.py:107 | FE | Rotary configuration changes across builds | Trace | 26 · consistent rotary family | V, vary rotary configuration across the traced sizes |
| rope.py:205 | UFS | Rotary pair coordinates have unequal cotangent scales | Step | 11 · within-pair profile transport | V, L/G/K with asymmetric pair profile |
| route.py:235 | `NotDerived` | Selection count regime can vary, scores matter, and upstream update has no coherent/own split | Route-weight change and affected trained coefficients | 1 · unsplit router response | **Yes, D default, P156:176** |
| route.py:257 | `NotDerived` | A selected member takes a whole-step-rescaled split update with nonfixed selection regime | Member-step coefficients | 14 · selected vs whole-step scale | V, D with fractional whole-step rescaling on expert groups |
| route.py:368 | First-step exclusion | Experts have data-dependent exposure and weights depend on selected scores | Step | 6 · selected exposure and gradient law | V, D first-step request, if route is reached |
| route.py:417 | Failed `Decided` | Same unsplit condition as line 235 | Router derivation certification | 1 · unsplit router response | **Yes, D default, same predicate as P156:176** |
| route.py:419 | Failed `Decided` | Same member-rescaling condition as line 257 | Member derivation certification | 14 · selected vs whole-step scale | V, same as line 257 |
| route.py:440 | Failed `Decided` | Unbiased re-selection needs vanishing margins to resolve ties, with the row-preservation premises met | Boundary-avoidance certification | 14 · two-scale selection proof | V, D without balancing bias and with a vanishing margin |
| route.py:574 | `no_rule` | Top-k selects a strict subset and jumps at biased-score ties | Lipschitz bound | 7 · selection discontinuity | V, D Lipschitz request at a shape with `k < N` |
| route.py:576 | `no_rule` | All-member normalized route has no bound at zero score sum | Lipschitz bound | 7 · selection denominator floor | V, D all-experts routing with normalization |
| route.py:615 | LR | Width-varying `Mono` top count has no `Dim` backing it | TP limit | 22 · growing-member quantile | V, D-like graph with width-scaled `Mono` top-k |
| route.py:617 | `refuse_untracked` | Router-score noise is untracked | TP expert selection | 12 · selector fluctuation law | V, D TP after a step producing untracked score noise |
| route.py:620 | `refuse` | Routing boundary ties to rounding through retained orders | TP expert selection | 12 · resolved ordering | V, D TP with tied expert scores |
| route.py:642 | FE | Route receives a configuration object with selection or state transitions | Trace | 26 · stateful route lowering | V, D with stateful configured routing rather than its traced bias buffer |
| route.py:647 | FE | Scores do not end with the expert/group axis | Trace | 26 · route layout lowering | No, D score layout matches |
| route.py:650 | FE | Values lack corresponding penultimate expert axis | Trace | 26 · route layout lowering | No, D value layout matches |
| route.py:655 | FE | Normalization flag changes across builds | Trace | 26 · consistent route family | No, D uses the same flag |
| route.py:727 | DE | A parameter gradient carries selections on two group axes | Exposure and derivation | 14 · nested routing law | V, hierarchical expert routing |
| route.py:845 | DE | An intermediate op cannot say if it preserves selection support | Exposure and derivation | 14 · selection support transport | V, batch/position norm inside an expert path |
| route.py:850 | DE | Multiple sparse routes reach a tensor and no dense path resolves support | Union exposure and derivation | 14 · selection overlap law | V, share experts between two routing calls |
| scale.py:105 | `Outside` | Effective factor is engine-derived without a stated width law | Init min width | 2 · coefficient width law | V, derived internal scale plus min width |
| scale.py:174 | FS | Fixed multiplicative table needs forward statistics | Predicted init moments and step | 23 · fixed-table moment law | V, positional or channel scaling table |
| scale.py:180 | FS | Fixed multiplicative table needs first-step statistics | Step | 23 · fixed-table moment law | V, same variation, ordinarily masked by line 174 |
| scale.py:201 | LR | A masked score table contains nonfinite or nonpositive multipliers | TP limit | 22 · extended-real scaling | V, signed or singular masked score scaling |
| scale.py:213 | LR | TP fluctuation is summarized by a scalar RMS but is weighted by a table/buffer | TP fluctuation | 22 · fluctuation/table joint law | V, position-dependent scaling of a TP fluctuation |
| scan.py:42 | First-step exclusion | Scan needs along-axis cotangent statistics | Step | 21 · prefix covariance | No, release delta rule is a separate primitive. V, explicit cumsum/cumprod |
| scan.py:77 | DE | Prefix scan mixes examples along batch | Graph and coefficients | 25 · cross-example scan law | No, release batch is not scanned |
| scan.py:83 | DE | Grow the scan axis, triggering product, feature-prefix, or position-prefix exclusion | Graph and coefficients | 25 · growing-prefix law | V, explicit scan over a growing axis |
| scan.py:153 | FS | Scan requests predicted moments | Predicted init moments and step | 21 · prefix covariance | V, explicit scan |
| scan.py:157 | `no_rule` | Scan bound needs a fixed extent or prefix-product scale absent from the bound rule | Lipschitz bound | 24 · prefix bound | V, explicit scan |
| score_bias.py:30 | First-step exclusion | Fixed index-table rows have unequal use counts and a random table correlates scores | Step | 21 · score-table row law | No, Llama uses RoPE and D has no indexed score-bias table. V, add relative score bias |
| score_bias.py:48 | DE | Fixed index table is reused over growing query/key positions | Graph and coefficients | 17 · score-table exposure | V, relative score bias with a sequence axis |
| score_bias.py:51 | DE | Score bias has a noncanonical physical score layout | Graph and coefficients | 18 · score-table layout | V, relative score bias after a physical score view |
| score_bias.py:53 | DE | Trainable table row count grows | Graph and coefficients | 17 · growing table exposure | V, grow relative-bias bins |
| score_bias.py:117 | LR | TP score-bias input does not start with `(B,P,K)` | TP limit | 22 · pairwise score-table map | V, relative score bias on noncanonical TP axes |
| shortconv.py:240 | FE | Shortconv weight is not a direct parameter | Trace | 26 · shortconv lowering | No, G/K use direct tap parameters |
| shortconv.py:242 | FE | Shortconv input lacks `(B,P,*features)` axes | Trace | 26 · shortconv lowering | No, G/K layouts match |
| shortconv.py:246 | FE | Tap weight layout differs from `(*features,kernel)` | Trace | 26 · shortconv lowering | No, G/K tap layouts match |
| sink_softmax.py:190 | UFS | Sink logit is randomly drawn rather than zero-initialized | Step | 9 · random sink row law | No, D initializes sink to zero. V, drawn sink |
| sink_softmax.py:194 | UFS | Correlated key positions shift logits jointly against the sink | Step | 9 · common score mode against sink | Unknown, D first-step, contingent on upstream score statistics |
| sink_softmax.py:250 | FE | Query/key positions are not last | Trace | 26 · sink-attention lowering | No, D layout matches |
| sink_softmax.py:253 | FE | Sink is not a direct parameter | Trace | 26 · sink-attention lowering | No, D supplies a direct sink |
| sink_softmax.py:257 | FE | Sink shape differs from score feature axes | Trace | 26 · sink-attention lowering | No, D uses per-head sinks |
| sink_softmax.py:288 | UFS | Attention values have cross-position covariance that survives the sink | Step | 9 · common value mode against sink | Unknown, D first-step backward |
| sinkhorn.py:49 | DE | Column-sensitivity claim lacks the required fact | Copy/depth rule and derivation | 15 · column sensitivity certificate | No, shipped claim supplies the fact |
| sinkhorn.py:95 | Undeclared sums | Backward normalization lacks a structural summation gain | Accumulation precision | 4 · Sinkhorn backward sum gain | V, D with accumulator precision enabled |
| sinkhorn.py:160 | DE | Consumers demand conflicting composed-depth requirements | Mixing-depth coefficients | 15 · composed mixing sensitivity | V, share one Sinkhorn mixing across streams with different depth laws |
| sinkhorn.py:297 | UFS | Additional fixed matrix-indexing axes need joint moments | Step | 11 · matrix-family joint moments | V, D with several fixed mixing matrices per position |
| sinkhorn.py:300 | UFS | Matrix logits correlate, or covariance or mean is unrecorded | Step | 11 · correlated matrix-logit law | V, D first-step with correlated logits |
| sinkhorn.py:305 | UFS | Quadrature cost `4096 × n^8` exceeds `2^31` | Step | 29 · scalable Jacobian quadrature | V, D with at least six mHC streams. Release uses four |
| sinkhorn.py:321 | UFS | Matrix-entry cotangent covariance is absent | Step | 11 · structured matrix cotangent | Unknown, D first-step backward |
| sinkhorn.py:380 | FE | Final two axes are not both matrix feature axes | Trace | 26 · matrix layout lowering | No, D matrix axes match |
| softmax.py:204 | LR | Every key in a softmax row is masked | TP limit | 19 · undefined empty normalization | V, L/G/K with an empty mask row |
| softmax.py:266 | DE | Masked logits with `-inf` are consumed as already-zeroed weights | Pair counts and derivation | 17 · hidden-pair semantics | V, skip softmax between mask and `attend` |
| softmax.py:279 | ValueError | Restricted upstream keys have no noted visibility | Predicted row moments | 17 · mask visibility metadata | Unknown, requires loss of visibility metadata |
| softmax.py:304 | ValueError | An inline mask would be applied to already-restricted keys | Graph and coefficients | 17 · mask composition | V, combine a key restriction with an inline softmax mask |
| softmax.py:653 | UFS | Nonzero key variances differ across positions | Step | 9 · heterogeneous score rows | V, heterogeneous keys, including a D attention variation |
| softmax.py:662 | UFS | A row mixes zero keys and correlated nonzero keys | Step | 9 · common score mode against zero keys | V, padded keys plus shared nonzero component |
| softmax.py:674 | UFS | A joint key mask needs distinct score laws for joined parts | Step | 9 · cross-part score law | V, D near/far first-step request if position concat passes |
| softmax.py:677 | UFS | Query extent differs from loss length used by the forward-moment rule | Step | 9 · query/loss extent transport | V, compress query positions relative to loss positions |
| softmax.py:683 | UFS | A first-step visibility row has no key | Step | 19 · undefined empty normalization | V, empty-attention-row mask |
| softmax.py:692 | DE | Forward visibility contains an empty row with no sink | Predicted init moments | 19 · undefined empty normalization | V, empty ordinary attention row. D supplies a sink |
| spatial_pool.py:77 | LR | Max-pool window contains only padding | TP limit | 19 · empty-window structural mask | No, no release spatial max pool |
| spatial_pool.py:84 | LR | Valid max-pool candidate is nonfinite | TP limit | 19 · nonfinite selection domain | No, no release spatial max pool |
| spatial_pool.py:121 | First-step exclusion | Spatial pool requires gradient statistics over windows | Step | 21 · window covariance | No, D’s learned pool is a different primitive |
| spatial_pool.py:155 | DE | Spatial pooling removes a feature axis | Graph and coefficients | 18 · output coordinate map | No, no release spatial pool |
| spatial_pool.py:187 | `no_rule` | Layout fails to place channels on the axis the bound reads | Lipschitz bound | 24 · spatial layout-aware bound | No, no release spatial pool |
| spatial_pool.py:212 | FS | Prediction reaches spatial pool | Predicted init moments and step | 21 · window covariance | No, no release spatial pool |
| spatial_pool.py:223 | `refuse_untracked` | Max-pool selector noise is untracked | TP max selection | 12 · selector fluctuation law | No, no release spatial max pool |
| spatial_pool.py:227 | `refuse` | Window maximum ties through retained orders | TP max selection | 12 · resolved ordering | No, no release spatial max pool |
| spatial_pool.py:239 | LR | Spatial pool needs a fluctuation coefficient | TP fluctuation | 21 · window covariance | No, no release spatial pool |
| spatial_transform.py:24 | First-step exclusion | Spatial map needs gradient covariance statistics | Step | 21 · spatial covariance | No, no release spatial map |
| spatial_transform.py:124 | `no_rule` | Input channels are not recorded before spatial axes | Lipschitz bound | 24 · spatial layout-aware bound | No, no release spatial map |
| spatial_transform.py:126 | `no_rule` | Padding changes channel axis | Lipschitz bound | 24 · channel-padding bound | No, no release spatial map |
| spatial_transform.py:144 | UM | Runtime crop exceeds extent or its endpoints cross | Execution/measurement | 23 · runtime crop semantics | No, no release spatial crop |
| spatial_transform.py:156 | FS | Prediction reaches a spatial transform | Predicted init moments and step | 21 · spatial covariance | No, no release spatial map |
| spatial_transform.py:175 | LR | Spatial transform needs a fluctuation coefficient | TP fluctuation | 21 · spatial covariance | No, no release spatial map |
| unfold.py:18 | DE / LR | Executed input or output layout is absent, in axis analysis or TP | Axis analysis or TP limit | 18 · window coordinate layout | No, shortconv uses its own primitive |
| unfold.py:25 | First-step exclusion | Unfold requires gradient statistics for overlapping windows | Step | 21 · sliding-window covariance | No, no release unfold |
| unfold.py:63 | DE | Tensor unfold targets a feature or batch axis | Graph and coefficients | 18 · window coordinate layout | No, no release unfold |
| unfold.py:101 | `no_rule` | Layout fails to locate window feature/tap axes | Lipschitz bound | 24 · window layout-aware bound | No, no release unfold |
| unfold.py:124 | FS | Prediction reaches unfold | Predicted init moments and step | 21 · sliding-window covariance | No, no release unfold |
| unfold.py:134 | LR | Unfold needs a fluctuation coefficient | TP fluctuation | 21 · sliding-window covariance | No, no release unfold |

The remaining `NotImplementedError` raises are base interface guards. The first-step hook explicitly distinguishes the missing implementation at line 1185 from the declared refusal at line 1186.

| File:line | Kind | Trigger | Refuses | Root cause | Reach |
|---|---|---|---|---|---|
| base.py:655 | `NotImplementedError` | Default theory method has no rule set | Derivation operation | 28 · missing rule implementation | No, no evidence of an unimplemented release op |
| base.py:720 | `NotImplementedError` | Parameter roles requested where hook is absent | Parameter geometry | 28 · missing role hook | No, parameterless or misregistered op |
| base.py:785 | `NotImplementedError` | Stream depth requested without start hook | Stream depth | 28 · missing stream hook | No, release stream starts implement it |
| base.py:790 | `NotImplementedError` | Stream depth share requested without write-sum hook | Depth share | 28 · missing stream hook | No, release stream updates implement it |
| base.py:808 | `NotImplementedError` | Primitive did not declare axis links | Axis analysis | 28 · missing axis hook | No known release reach |
| base.py:869 | `NotImplementedError` | Primitive did not declare coordinate carriers | Role analysis | 28 · missing role hook | No known release reach |
| base.py:875 | `NotImplementedError` | Primitive did not declare dependence | Provenance and moments | 28 · missing dependence hook | No known release reach |
| base.py:954 | `NotImplementedError` | No forward-zero hook | Onset analysis | 28 · missing zero rule | No known release reach |
| base.py:1079 | `NotImplementedError` | No backward-zero hook | Onset analysis | 28 · missing zero rule | No known release reach |
| base.py:1084 | `NotImplementedError` | No change hook | Onset analysis | 28 · missing change rule | No known release reach |
| base.py:1109 | `NotImplementedError` | No parity hook | Provenance | 28 · missing parity rule | No known release reach |
| base.py:1142 | `NotImplementedError` | Base executor called for an unexecuted primitive | Execution | 28 · missing executor hook | No, release executors exist |
| base.py:1148 | `NotImplementedError` | Base predictor called with no moment method | Predicted init moments | 28 · missing prediction hook | No known release reach |
| base.py:1185 | `NotImplementedError` | First-step hook has neither rule nor stated exclusion | Step | 28 · missing first-step hook | No known release reach |
| base.py:1199 | `NotImplementedError` | No Lipschitz hook | Lipschitz bound | 28 · missing bound hook | Unknown for optional release analysis |
| base.py:1210 | `NotImplementedError` | Measured RMS requested from an op without a normalizer hook | Measured floor | 28 · missing floor hook | No, requires incompatible hook use |
| base.py:1238 | `NotImplementedError` | Default trace hook is called | Trace | 28 · missing lowering hook | No, release traces succeed |

## Ranked root-cause clusters

For counts, the P157/P156 snapshots have **12/60/63/84 named parameter rows** for L/G/K/D. An early first-step exception can withhold the entire report, so those are report-size estimates in parameter-use rows, with no inferred count of individual fields within each `ParamStep`. Min-width counts are upper bounds of one result per named row. I count local TP gradients and unchecked precision outputs separately from ordinary scaling coefficients. Estimates from different clusters can overlap.

The table ranks recorded release impact first, then optional release analyses by estimated breadth. Conditional graph changes with no observed coefficient loss follow. Reference paths starting with `verify/` are under `results/pro_answers/`. A dash in the last column means the grep found no specific work item for that cluster.

| Cluster | Sites | Release reach and refused outputs | Existing work |
|---|---|---|---|
| **1 · Router response without a coherent/own update split** | **2** · `route.py:235,417` | **D default, recorded.** 33 distinct parameter rows. The direct missing quantity is their routed trained response. As a column-level exposure estimate, those rows have 33 lr, 33 wd, and 16 populated eps cells, **82 step-related cells**. The row-level flag covers 181 populated init/lr/eps/wd/beta cells in total. The diagnostic gives no per-cell mask, so 181 is row exposure, and the 82 are candidate impact rather than blank cells. | Todo P0.10.2 and line 468. Findings 2026-10-31, 11-09, 11-10, 11-11. `verify/P163.md`, `verify/P169.md`, `verify/p63.md`. |
| **2 · Init programs outside the finite-width NETSOR certificate** | **7** · `act.py:402`, `base.py:1225`, `bias.py:248`, `linear.py:602`, `residual.py:155,157`, `scale.py:105` | **L/G/K/D, min-width request.** Up to **12/60/63/84** init-width results respectively. Embeddings and unsupported ancestors can block downstream rows. The nearest blocker controls each reason, and exact-zero shortcuts can reduce the count. | Findings line 124 and 2026-11-01 usable-width entry. Todo line 677. |
| **5 · First-step moments of delta recurrence or L2 normalization** | **3** · `base.py:1186`, `delta_rule.py:436`, `norm.py:517` | **G/K, first-step request.** **27/30** local recurrence-input parameter groups, counted as 9/10 per mixer across three delta blocks. An uncaught exclusion stops **60/63** report rows. `base.py:1186` also emits other declared exclusions, including D’s route. | Todo lines 40–45, 118–122 and O0. `verify/deltakernel.md`, `verify/delta2.md`, `verify/p77.md`. |
| **6 · First-step gradients under selected exposure or nonstandard parameter uses** | **5** · `keymask.py:225`, `linear.py:621`, `mix.py:478,496`, `route.py:368` | **D, first-step request.** Up to **84** report rows withheld. Local anchors are the two MoE routes, six expert matrices, and two indexers in the P156 proxy. The anchor counts overlap through the graph. L/G/K tied-head variation can reach the linear gate. | Todo lines 54–58 and P0.10.2. Findings on selected exposure and the 2026-11-12 score/first-step entries. `verify/p63.md`. |
| **8 · Joint learned-pooling moments** | **9** · `pool.py:275,284,320,524,549,551,555,579,583` | **D, encoder pool on first-step request.** Two immediate projection groups, `wkv_c` and `wgate_c`, by P156 names. Up to **84** report rows withheld if the shared-input refusal is encountered. The random positional-bias branch needs a V4-style modification. | Todo lines 270–277 and 297–300. Findings lines 199 and 706, task 134. |
| **9 · Attention row laws across positions, masks, and a sink** | **14** · `attend.py:274`, `base.py:1928`, `concat.py:321,325`, `contract.py:344,368,374`, `sink_softmax.py:190,194,288`, `softmax.py:653,662,674,677` | **D most exposed on first-step request**, from near/far joins, asymmetric scores, and sink attention. Up to **84** report rows per abort, shared with clusters 6 and 8. L/G/K asymmetric or heterogeneous attention variations can also hit these sites. Individual sink-covariance branches are conditional. | Todo lines 54–58, 76–83, 459. Findings line 705, task 134. `verify/attnkernel.md`. |
| **10 · First-step inverse-divisor law and latent gain mixtures** | **8** · `base.py:1536`, `gain.py:160`, `norm.py:514,563,614,621,628,632` | **D gated mHC**, or L/G/K/D random gains and atom-producing or small-statistic variants. Up to **84** report rows on D if an active gate aborts. No observed per-group breakdown for the proxy. | Todo lines 49–67 and 72–80. Findings line 586 and 2026-11-18 mHC results. `verify/normstat.md`. |
| **11 · First-step transport of structured covariance and radial/coordinate profiles** | **21** · `concat.py:356,360,383`, `expand.py:187,249`, `hyper_residual.py:385`, `linear.py:651,685`, `mix.py:103,122,126,484`, `norm.py:639,649`, `reshape.py:513,530,534`, `rope.py:205`, `sinkhorn.py:297,300,321` | **D mHC or L/G/K profile variations**, first-step request. Up to **84** rows for a D abort. Which backward guard executes in D after the forward gates is unknown. | Todo lines 54–67 and O16. Findings lines 586–589. `verify/normstat.md`, `verify/p134d.md`. |
| **3 · TP inverse-normalizer tail and epsilon crossover** | **3** · `norm.py:684,860,866` | **G/K arm (d)** has documented gradient refusals. About **15 G / 24 K** immediate groups across three delta blocks: Q/K projections and taps plus beta in both, and the two decay maps and decay bias in K. Upstream paths can add groups. This estimate counts groups touched by the refusal and allows for the position-0 remedy described in todo. | Todo lines 40–45 and 201–205, P79/P85. `verify/deltakernel.md`, `verify/delta2.md`, `verify/attnkernel.md`. |
| **4 · Undeclared accumulation gains** | **4** · `base.py:1115,1295`, `residual.py:142`, `sinkhorn.py:95` | **D accumulator-precision request**, e.g. bf16. About **4 unchecked accumulation outputs**, one per Sinkhorn in the one-encoder/one-decoder P156 proxy, from attention and MoE mHC in each. The conditional Llama sphere path adds one output per offending normalized residual. | Todo Precision tasks 16–17, line 631. Findings on Sinkhorn sensitivity, 2026-11-06. `verify/sinkhorn.md` addresses the related backward sensitivity. |
| **7 · Global Lipschitz law at selection jumps or a zero denominator** | **3** · `keymask.py:189`, `route.py:574,576` | **D Lipschitz request.** Two indexer masks and up to two strict-subset routes, **up to 4 local bounds** in the P156 proxy. The zero-denominator branch is an all-member counterfactual. | Todo p34 at lines 614 and 653. `verify/lipschitz.md` covers local bounds. `verify/P163.md`, `verify/P169.md` cover routing response. |
| **12 · TP selection order with ties, untracked noise, or pruned orders** | **10** · `keymask.py:246,249`, `norm.py:907,908,912,915`, `route.py:617,620`, `spatial_pool.py:223,227` | **D or G/K TP variation.** Up to four D selection nodes or six G/K Q/K clamps per proxy graph are candidates. Counts of actual refusals are unknown. No exponent-table cells are identified by P156/P157. | Todo TP leftovers lines 336–346 and selection work lines 409–417. Findings on selection changes and the p34 todo. |
| **13 · Delta gate and erasure-memory law** | **6** · `delta_rule.py:349,356,569,571,816,827` | **G/K with changed gate law, memory, or init.** Three recurrence outputs per proxy. A builder or prediction abort can withhold the whole result. **0 observed** exponent cells from these sites. | Todo lines 20–24, 118–122 and 309. Findings 2026-11-15. `verify/deltakernel.md`, `verify/delta2.md`. |
| **14 · Routing support, exposure, and rescaled selected steps** | **7** · `linear.py:736`, `route.py:257,419,440,727,845,850` | **D variants** with whole-step-rescaled experts, altered balancing, nested routes, or shared expert calls. Rescaling all six P156 expert matrices would expose **six parameter rows** to line 257, conditional on the update classification. **0 observed** for these sites. | Todo lines 609–616, 653–656 and P0.10.2. Findings on route flips. `verify/p63.md`, `verify/P163.md`, `verify/P169.md` for related routing-read hypotheses. |
| **15 · Stability and noncancellation of composed mHC mixing** | **6** · `hyper_residual.py:118,161,176,186`, `sinkhorn.py:49,160` | **D with changed mixing, growing streams, unequal initial streams, or incompatible depth laws.** Four mHC sublayers are local candidates. **0 observed**. A triggered DE can abort the derivation. | Findings lines 181–191, 590–591 and 2026-11-06. Todo depth/copy work, lines 559 and 601. `verify/sinkhorn.md`, `verify/mhc_eps.md`, `verify/p134d.md`. |
| **22 · Limit instructions, masks, and fluctuation regimes outside the particle representation** | **12** · `base.py:1167`, `concat.py:396`, `norm.py:666`, `offset.py:209`, `reshape.py:608,615,617,625`, `route.py:615`, `scale.py:201,213`, `score_bias.py:117` | **D masked/layout and width-varying-top variants**, and feature concat or grouped norm variants. A reached `LimitRefusal` can withhold **one whole TP request**. **0 observed** ordinary coefficient cells. | Todo lines 336–347, 409–417 and P0.5, including G4 feature concat. |
| **26 · Missing FX lowering or consistent traced family** | **33** · `delta_rule.py:862`, `depth_read.py:337,339`, `depth_stack.py:159`, `dropout.py:273,278,288,292`, `grouped.py:137,141,146,148,154`, `keymask.py:284`, `mix.py:542,547,554`, `pool.py:416,429,434`, `rope.py:99,107`, `route.py:642,647,650,655`, `shortconv.py:240,242,246`, `sink_softmax.py:250,253,257`, `sinkhorn.py:380` | **0 observed** on accepted release traces. Configured/stateful D routing or changed lowering variants can withhold **one whole trace**. | Todo P0.10.1 and Generality audit 2. Findings on executed key masking and tracing, lines 169–170. |
| **16 · Missing input range, tail, or mapped initialization premise** | **7** · `act.py:221,225,255,376,385`, `base.py:55,190` | **0 observed**. Variants include unfloored/range-sensitive activations, lower-range formats, and nonuniform or packed init maps. Affected output is one op bound/init or a whole build/derivation. | Findings line 15 and executed activation threshold entry at line 821. `verify/lipschitz.md` for local bound work. |
| **17 · Mask visibility and monomial pair exposure** | **11** · `base.py:1798,1881,1895,1908`, `keymask.py:60,140`, `score_bias.py:48,53`, `softmax.py:266,279,304` | **0 observed**. Attention with independent context/window growth, nested masks, or relative-position bias can refuse a pair-exposure law and stop derivation. | Todo lines 208–211, 397–399, 413–417 and 621–624. |
| **18 · Missing coordinate correspondence or injective scatter law** | **21** · `base.py:1960,1994`, `bias.py:213`, `concat.py:151`, `feature_softmax.py:87`, `mix.py:305`, `position_reduce.py:105`, `reshape.py:74,83,94,138,146,150,152,161,240`, `rope.py:67`, `score_bias.py:51`, `spatial_pool.py:155`, `unfold.py:18,63` | **0 observed**. Packed or unrecorded layouts and non-injective selections can stop one axis analysis or derivation. | Todo lines 206–207, 336–347 and O16. |
| **19 · Empty or zero-energy statistics and selection domains** | **13** · `attend.py:262,284,397`, `contract.py:324`, `feature_softmax.py:233`, `pool.py:280,291`, `reshape.py:561`, `softmax.py:204,683,692`, `spatial_pool.py:77,84` | **0 observed**. Empty masks, short pool inputs, or zero-only rows can block predicted moments, step, or TP. | Todo lines 336–337 and 413–417. |
| **20 · Dropout joint law and width-varying mask limit** | **5** · `dropout.py:176,196,199,229,239` | **0 observed**. Attention dropout or stochastic-depth variants can stop one moments, step, or TP request. | Todo P0.5 for limit breadth. No specific dropout closure item located. |
| **21 · Moments over unsupported axes, windows, or normalized residuals** | **24** · `depth_push.py:40`, `depth_read.py:141`, `depth_stack.py:64`, `feature_reduce.py:244`, `feature_softmax.py:50,199`, `norm.py:488,519`, `position_reduce.py:45,213,219`, `residual.py:405`, `scan.py:42,153`, `score_bias.py:30`, `spatial_pool.py:121,212,239`, `spatial_transform.py:24,156,175`, `unfold.py:25,124,134` | **0 observed**. P157 sphere geometry plus first-step request can withhold **up to 12 L rows**. AttnRes, slot norms, reductions, and spatial variants can each stop one corresponding request. | Todo lines 285–286, 336–347 and P0.5 scan. `verify/p134.md`, `verify/p134b.md`, `verify/P162.md` cover related depth/normalization structure. |
| **23 · Missing fixed-table, runtime extent, or execution metadata** | **11** · `linear.py:163`, `offset.py:147,296,313`, `position_reduce.py:203`, `reshape.py:463,504`, `residual.py:293`, `scale.py:174,180`, `spatial_transform.py:144` | **0 observed**. Table-valued or runtime-layout variations can lose one op bound/measurement or stop a step request. | Todo P0.10, items 10.6–10.10, and layout leftovers lines 336–347. |
| **24 · Bounds requiring a slot count or layout-aware map** | **13** · `bias.py:242`, `concat.py:283`, `linear.py:543,547,549`, `norm.py:450,453`, `position_reduce.py:185`, `scan.py:157`, `spatial_pool.py:187`, `spatial_transform.py:124,126`, `unfold.py:101` | **0 observed**. Optional Lipschitz analysis with noncanonical layouts, slot norms, or spatial maps loses one local bound per hit. | Todo lines 285–286 and 461. Findings 2026-10-24 Lipschitz entry. `verify/lipschitz.md`. |
| **25 · Scaling law for growing or signed reductions and prefixes** | **8** · `feature_reduce.py:111`, `feature_softmax.py:90`, `position_reduce.py:98,115,233,277`, `scan.py:77,83` | **0 observed**. Joint softmax growth, growing pooling, or scan variants can stop one derivation. | Todo O18, P0.5 scan, Generality audit 2, and line 397. |
| **27 · First-step selection map and cardinality** | **7** · `reshape.py:549,551,553,579,586,592,597` | **0 observed**. Boolean, symbolic, or irregular selection can stop an optional first-step report. | Todo line 621 on slice/regroup across copy axes, and P0.10 layout work. |
| **29 · Sinkhorn Jacobian quadrature cost** | **1** · `sinkhorn.py:305` | **0 at four streams**. D with six or more streams can stop a first-step report, with up to **84** rows as the unchanged-proxy baseline. | Todo lines 59–64 on mHC quadrature cost/variance. Findings lines 586–589. |
| **28 · Unimplemented base interface hooks** | **17** · `base.py:655,720,785,790,808,869,875,954,1079,1084,1109,1142,1148,1185,1199,1210,1238` | **0 observed**. A missing hook stops its caller. | Todo lines 206–207 for axis-link failures and P0.2 for rule coverage. |

The inventory is static. Site reach beyond the frozen renderings comes from the release graph and call paths or the cited findings. The coefficient estimates use the rendered proxies and count shared emitters, overlapping routes, and repeated effects only once per stated output.