OpenAI GPT-6.2 Sol (`gpt-6.2-sol`)

# P200 part b

I read `CLAUDE.md` first and inspected the checkout at `9ca8e43e5f5c249171d7c4cbd9775e0041f74783`. The inventory uses source line numbers relative to `tensor_engine/`. I used only file reads and text searches.

**Reach evidence.** The saved P157 tables have 12 dense Llama, 60 GDN, and 63 KDA parameter rows. Each has empty `unresolved:` lists under AdamW and Moonlight. P156 has 83 V4.1 rows per optimizer. The default optimizer reports two unsplit-route issues, two degenerate router reads, and four fused row-block issues. Its AdamW run reports four grown-map operator failures. All those rows still have rendered coefficients. P156's script calls `parameterize` without `training=`. `arms.engine_training` supplies `TrainingScale.weak_force` for the demo path. I use **variation** for the separate analyses and changed inputs described below. [P157 dense](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P157-llama-engine.txt:21>), [P157 GDN](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P157-gdn-engine.txt:69>), [P157 KDA](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P157-kda-engine.txt:72>), [P156](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P156-engine-9ca8e43e5.txt:176>), [demo training](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/experiments/release/arms.py:390>).

**Notation.** `D` = `DerivationError`, `F` = `FrontendError`, `M` = `UnsupportedMeasurementError`, `S` = `FirstStepRefused`, `SF` = `UnsupportedFirstStepError`, `L` = `LimitRefusal`, `U` = `Undetermined`, `ND` = `NotDerived`, `CV` = `CertificateValidationError`. `G` means graph acceptance and consequently all coefficients. `B` means batch/duration lr, wd, and eps where damping exists, plus the associated update/diffusion outputs. `N` means no on the cited path for the reason given in the section or row. `?` means unknown. `V(…)` means on a realistic variation. Rows marked *relay* reuse an existing reason. Exception declarations, imports, catches that only select an existing result, ordinary argument checks, and abstract-method sentinels are distinguished from original theory gaps in the counts.

## Release diagnostics, schedules, and optimizer calculus

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| parts.py:72 | ND | Split evaluation raises during the slice maximality check | slice init/update maximality | fused-slice verification | ? |
| parts.py:173 | ND | Fused rows have unequal gradient orders and the transform supplies no valid allocation | per-slice update and damping justification | coupled optimizer across heterogeneous rows | yes (P156 default, four `hc.fn.weight` rows) |
| parts.py:273 | D | Split graph's onset bracket is refused or cut early | slice gradient and step scales | fused-slice transient response | ? |
| desiderata.py:146 | reason | A required read vanishes on a tested ray | nondegeneracy of the read | router score floor on expert/width rays | yes (P156 default, two `sqrt_softplus` reads) |
| solve.py:3399 | failed decision | Tested action gain lies below the update operator floor | grown operator certificate | normalized update operator vs tested action | yes (P156 AdamW, same failure reported at 6980) |
| solve.py:6980 | issue | `_grown_maps` marks the tested gain refuted as an operator scale | grown-map near-identity and forced response | normalized update operator vs tested action | yes (P156 AdamW, four expert gate/up uses) |
| solve.py:4016 | ND | Held per-axis init exceeds the joint stable fan envelope | init stability | coupled crossed fans | ? |
| solve.py:4019 | ND | Returned rules violate requirements a held init enters | init and affected rules | coupled crossed fans | ? |
| solve.py:7711 | string | Own-row component exceeds input scale through uncertified paths | coherent own-row reading | shared-parameter self-correlation | V(tie Llama embedding and head) |
| overdrive.py:68 | ND | Step in the governing use's norm overdrives another use | update/lr for the shared parameter | common step over several use norms | V(tied weights with norm-dual steps) |
| norm_ball.py:91 | ND | The norm ball binds stored rows along a ray | constrained init/update | active norm-ball dynamics | V(embedding `max_norm`) |
| norm_ball.py:94 | ND | Unit-order entries under Gaussian init or the selected update lack a base-radius guard | constrained init/update | finite radius vs entry law | V(embedding `max_norm`) |
| norm_ball.py:115 | ND | A parameter has both a norm ball and a weight manifold | constrained init/update | intersection of constraints | V(embedding `max_norm` plus sphere) |
| sde.py:68 | D | A shared parameter's uses see different data exposures | batch/tokens schedules | joint exposure of tied uses | V(tie a routed use to a dense use) |
| sde.py:79 | D | Scores couple examples in the batch | all schedule outputs | correlated-example dynamics | V(in-batch loss) |
| sde.py:92 | D | A counted-rank transform has slow or hybrid memory | all schedule outputs | memory-dependent lag rank | V(counted-rank Muon with moving betas) |
| sde.py:99 | relay | A group schedule raises | that group's schedule | originating schedule reason | V(any hard schedule refusal) |
| sde.py:353 | reason | Mean and noise exponents differ and base \(A/\sigma\) is absent | B | declared forcing law | V(custom forcing with no base ratio) |
| sde.py:358 | reason | A mean/noise exponent-difference axis lacks a range | B | declared forcing window | V(custom forcing with incomplete axis ranges) |
| sde.py:364 | reason | Mean and noise meet on a range boundary | B | uniform two-moment scaling across a tie | V(expand batch/tokens window) |
| sde.py:366 | reason | Mean and noise exchange dominance inside the window | B | regime-crossing schedule | V(expand batch/tokens window) |
| sde.py:392 | string | An `Undetermined` value is rendered | originating field | relay | yes in goldens, V in release families |
| sde.py:402 | U | A nonlookup gradient lacks full support | entrywise batch law | sparse gradient support and occupancy | V(structurally masked parameter) |
| sde.py:404 | U | Lookup gradient is confined to IDs sampled in the batch | entrywise batch law | sparse lookup occupancy and conditional gradient | V(batch-scaled precision analysis of token embeddings) |
| sde.py:467 | reason | A moving clock needs an undeclared executed filter | B | optimizer filter law | V(custom optimizer descriptor) |
| sde.py:469 | reason | Executed filter cannot be evaluated at symbolic betas | B | optimizer filter law | V(nonlinear beta-dependent filter) |
| sde.py:473 | reason relay | A tail's moving or fixed status cannot be certified | B | symbolic tail asymptotics | V(mixed clocks) |
| sde.py:476 | reason | Tail order differs from the declared first-moment class | B | executed EMA vs declared clock | V(mixed-clock Lion) |
| sde.py:597 | reason | EMA clock cannot be compared with the run clock | update RMS via 1223 | finite-run EMA averaging | V(nonstandard EMA clocks) |
| sde.py:607 | reason | Declared base betas are outside their domain | B or filter diagnostics | admissible filter base | N(valid betas) |
| sde.py:627 | reason | Moving first moment has no executed filter | B | optimizer filter law | V(custom optimizer) |
| sde.py:629 | reason | First-moment filter has no symbolic-beta evaluation | B | symbolic filter law | V(custom optimizer) |
| sde.py:632 | reason relay | Tail or tap leading parts cannot be composed | B | filter asymptotics | V(mixed clocks) |
| sde.py:639 | reason relay | Leading DC gain cannot be decided | B | filter cancellation | V(signed cancelling filter) |
| sde.py:661 | reason | Clock is outside nonnegative powers of \(B/D\) | B | comparable clock orders | V(nonstandard EMA clocks) |
| sde.py:678 | reason | Near the moving-beta limit a tail ratio lies outside \((0,1)\) | B | stable geometric tail | V(custom filter) |
| sde.py:696 | reason relay | Exact tail/tap leading-part evaluation fails | B | symbolic filter asymptotics | V(mixed clocks) |
| sde.py:703 | reason | Candidate filter sum is identically zero | B | nonzero leading filter gain | V(zero-DC filter) |
| sde.py:707 | reason | Same-order leading terms have incompatible signs | B | leading-order cancellation | V(signed filter) |
| sde.py:728 | reason | Filter needed for squared-weight ratio is absent | B | optimizer filter law | V(custom optimizer) |
| sde.py:730 | reason | Squared-weight ratio cannot read symbolic beta taps | B | symbolic filter law | V(custom optimizer) |
| sde.py:733 | reason | Executed filter departs from the declared first-moment clock | B | clock consistency | V(mixed clocks) |
| sde.py:737 | reason relay | Base gaps are invalid | B | admissible filter base | N(valid betas) |
| sde.py:740 | reason relay | Head/tail leading parts are unresolved | B | filter asymptotics | V(mixed clocks) |
| sde.py:759 | reason relay | Leading sum or leading square sum is unresolved | B | filter cancellation | V(signed filter) |
| sde.py:761 | reason | Only a lower bound on the leading square-sum order is known | B | exact integrated filter energy | V(mixed clocks) |
| sde.py:766 | reason | Squared-weight ratio grows with the run | B | finite-run filter normalization | V(cancelling DC gain) |
| sde.py:784 | reason | Run-length tail carries DC gain on a faster variance clock | B | two-clock mixed readout | V(mixed-clock Lion) |
| sde.py:816 | reason | Susceptibility certificate has non-Gaussian or unspecified innovations | B | readout law under general innovations | V(sign-symmetric innovations) |
| sde.py:818 | reason | Fast nonlinear readout has nonzero grade | B | unbounded nonlinear susceptibility | V(nonzero-degree fast readout) |
| sde.py:825 | reason | Monotone readout lacks a unit-ball LMO | B | positive-definite susceptibility | V(monotone custom readout) |
| sde.py:833 | reason | Intermediate clock has a negative or sign-unknown tap | B | lower bound on integrated covariance | V(signed intermediate filter) |
| sde.py:865 | U | A shared eps damps quantities whose scales cross | eps | one damping across regimes | V(shared eps in a multi-statistic transform) |
| sde.py:876 | U | Displacement scales and zero-init status is unspecified | wd | trained radius from displacement and init | V(custom displacement with unspecified init) |
| sde.py:881 | U | Displacement and nonzero init scales cross | wd | global trained-radius law | V(custom displacement) |
| sde.py:1008 | reason | Epsilon response class explicitly leaves \(J/\sqrt{\Gamma}\) open | B | damping-dependent stationary response | V(unknown epsilon response) |
| sde.py:1014 | reason | Uncorrected second-moment clock outlasts run | B | zero-state-dominated moments | V(longer-than-run EMA) |
| sde.py:1021 | reason | Custom clocks off weak force lack declared response/covariance | B | nonstandard-clock stationary response | V(custom clocks and forcing) |
| sde.py:1031 | reason | Fixed stationary response explicitly left undetermined | B | fixed-memory stationary response | V(fixed-beta schedule declaration) |
| sde.py:1036 | reason | Skewed fixed-beta response with \(B\ll\sqrt D\) | B | skew-induced drift | V(skewed innovations) |
| sde.py:1048 | reason | Step has no homogeneous output grade | B | nonhomogeneous transform response | V(nonhomogeneous wrapper) |
| sde.py:1050 | U | A preceding moment/clock/grade guard supplies a reason | B | relay, beta clocks still returned | V(schedule cases above) |
| sde.py:1064 | D | A required moment scale is absent after the guards | schedule | unresolved required moment | ? |
| sde.py:1071 | reason relay | Executed first-moment gain is unresolved | B | symbolic filter gain | V(mixed clocks) |
| sde.py:1085 | reason relay | Readout filter ratio or carrier is unresolved | B | symbolic filter readout | V(mixed clocks) |
| sde.py:1114 | reason | Slow/hybrid mean and noise fail joint iso-horizon matching | B | no common drift/diffusion scaling | V(off-weak-force schedule) |
| sde.py:1121 | U | Slow/hybrid readout is nonlinear in its filtered first moment | step diffusion | nonlinear long-run fluctuation law | V(nonlinear momentum readout) |
| sde.py:1132 | reason | A declared stationary-response pair is incomplete | B | missing mean response or integrated covariance | V(partial response declaration) |
| sde.py:1175 | reason relay | Fast/fixed nonlinear readout fails susceptibility proof | B | readout certificate above | V(fast nonlinear readout) |
| sde.py:1183 | reason | No centered law or applicable monotone readout certificate | B | fixed/fast stationary response and integrated covariance | V(Moonlight/fixed-memory Adam with batch/tokens axes), golden |
| sde.py:1193 | reason | \(2m-\Gamma\) differs from the \(B/D\) order | B | incompatible joint drift/diffusion orders | V(fixed beta off the matching family), golden |
| sde.py:1195 | reason | Weight-relative update reads init scale but displacement can outgrow it | B | weight-relative step after scale change | V(relative optimizer on growing displacement) |
| sde.py:1200 | U | A surviving response-stage reason exists | B | relay, beta clocks still returned | V(schedule cases above), all three golden reasons |
| sde.py:1213 | U | Gradient-coupled L2 is requested under fixed/fast/declared joint response | coupled wd | stationary L2 force balance | V(fixed-beta coupled L2) |
| sde.py:1223 | U | Filtered first-moment RMS order is unresolved | update RMS | EMA averaging and moment dominance | V(nonstandard EMA) |
| sde.py:1238 | U | A step cap binds or its inactivity is unprovable | B | clipped-step stationary law | V(step clipping) |
| calculus.py:255 | D | Undamped gradient-dependent step grows and invalidates its small-step read | lr | growing undamped step | V(growing undamped transform) |
| calculus.py:1829 | D | Auto rank has unresolved concrete fans/use counts | rank-dependent optimizer rules | declared base counts | V(Muon auto rank without counts) |
| calculus.py:1837 | D | Dominant base counts tie without agreeing as exponents | rank-dependent optimizer rules | changing rank bottleneck | V(Muon auto on fan/use crossover) |
| calculus.py:1861 | D | Proven use-count cap is below a fan at base | full-rank step coefficients | insufficient gradient rank | V(full-rank request at low exposure) |
| calculus.py:1968 | D | Lag response is nonsummable | lag count and lifted rank | stationary lag law | V(nonsummable optimizer filter) |
| calculus.py:1980 | D | Uses route to different member shares | auto rank | heterogeneous routed exposure | V(shared expert weight across routes) |
| calculus.py:1983 | D | Member exposure \(k/N\) was unrecorded | auto rank | undeclared route exposure | V(custom router without exposure) |
| calculus.py:2601 | D | Two-sided SOAP spread or decay requested at unsupported rank | SOAP update/decay | rank-dependent rotation law | V(two-sided SOAP) |
| calculus.py:2604 | D | Explicit rank of one-sided SOAP exceeds rank-one model | SOAP update/decay | rank-dependent rotation law | V(one-sided SOAP with higher rank) |
| calculus.py:2644 | D | Auto rank of one-sided SOAP reads above rank one | SOAP update/decay | rank-dependent rotation law | V(one-sided SOAP auto) |
| calculus.py:2913 | D | Grafted transforms impose incompatible input laws | grafted update scaling | joint input-law requirements | V(grafted optimizers) |
| calculus.py:3066 | U | Relative step at zero init lacks absolute floor | lr and step scale | zero reference radius | V(relative optimizer on V4.1 zero-init group) |
| calculus.py:3069 | U | Trained change outgrows init scale | lr and step scale | trained reference radius | V(relative optimizer with growing weights) |
| calculus.py:3191 | D | Step clipping binds at the computed update order | lr | active clipping law | V(step clipping) |
| calculus.py:3346 | D | Matrix constrained to an init sphere starts at zero | manifold step/lr | zero radius | V(sphere on zero-initialized weight) |
| calculus.py:3396 | D | Update spectral norm outgrows spectral constraint | projected step/lr | active spectral projection | V(spectral-ball optimizer) |
| calculus.py:3448 | D | Tangent step lacks a unit-ball oracle for its transform | tangent update | tangent LMO | V(custom tangent optimizer) |
| calculus.py:3450 | ValueError | Assignment cannot select a transform | optimizer rules | undeclared optimizer branch | V(partial assignment) |
| calculus.py:3470 | ValueError | Assignment cannot select an update plan | optimizer rules | undeclared optimizer branch | V(partial assignment) |
| update_norms.py:206 | D | Shape-normalized wrapper lacks full-rank RMS of its inner step | normalized update scaling | shape-dependent RMS law | V(custom shape-normalized transform) |
| update_norms.py:623 | D | Shared beta would read more than one geometric tail | second-moment scale | multi-tail RMS with shared clock | V(post-second-moment wrapper) |
| update_norms.py:627 | D | Post-second moment reads a rank-capped flat inner step entrywise | second-moment/eps | rank-capped entry law | V(AdaMuon with counted rank) |
| update_norms.py:707 | D | Inner step has no single below-damping degree | below-damping step | damping homogeneity | V(nested damping) |
| update_norms.py:773 | D | Wrapper's shared beta reads several geometric tails | second-moment scale | multi-tail RMS with shared clock | V(multi-tail inner filter) |
| capture.py:280 | open obligation | Update leaves the Newton–Schulz row space | capture certificate | row-space persistence | V(rank-capped optimizer audit) |
| capture.py:302 | open obligation | Diffuse input frame exceeds update rank | capture and lr correction certificate | diffuse-frame overlap | V(rank-capped optimizer audit) |
| capture.py:307 | open obligation | Mean-law certificate is applied beyond one plain linear use | population capture | mean VJP of several or nonplain uses | V(tied or convolutional use) |
| capture.py:318 | open obligation | Position-constant direction is annihilated | population capture | key-contrast law | V(position-constant input) |
| capture.py:321 | open obligation | Input frame/mean/diffuse law is unresolved | capture and lr correction certificate | missing input law | V(rank-capped optimizer audit) |
| capture.py:334 | open obligation | Optimizer filter has zero DC gain | capture persistence | zero-gain momentum normalization | V(zero-DC filter) |
| capture.py:388 | D | Transform requires a law the graph does not establish | transform-dependent coefficients | missing input law | V(diffuse-law optimizer on unclassified stream) |
| capture.py:420 | open obligation | A transposed or nonmatrix use reads another side | own/population/persistence capture | mixed orientations | V(tied embedding and head) |
| capture.py:423 | open obligation | Fans and rank are unordered or rank exceeds a fan | capture | coupled rank regime | V(joint fan/rank axes) |
| capture.py:442 | open obligation | Executed update does not preserve Newton–Schulz row space | depth capture | descent through changed row space | V(rank-capped optimizer audit) |
| capture.py:446 | open obligation | Depth sharing gives only summed descent | per-use depth capture | depth-dependent tied cotangents | V(depth-tied Llama) |

## First-step and TP limits

`step` covers the affected first-step moments, gain, action ratio, or κ. A global composition error can lose the whole first-step result at that entry point. The P156/P157 coefficient tables do not measure this reach. `V(step)` denotes a first-step request on the stated graph or model variation, with the trigger still required.

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| calculus.py:744 | L | Transform has no limit override | TP update limit | unsupported transform in TP | V(TP request, V4.1 Balanced) |
| calculus.py:1499 | L | Elementwise transform is outside the entrywise Adam limit case | TP update limit | optimizer limit beyond Adam | V(TP request, non-Adam entrywise transform) |
| update_norms.py:525 | L | Newton–Schulz acts on signed matrix entries | TP update limit | sign then matrix orthogonalization | V(SignOrthogonal) |
| physical_layout.py:41 | L | Noncanonical tensor layout was not recorded | per-op TP limit | physical axis lineage | V(TP on custom/noncanonical graph) |
| physical_layout.py:94 | L | Runtime position extents cannot be verified | per-op TP limit | runtime position lineage | V(TP on varying physical positions) |
| calculus.py:763 | S | Transform supplies no first-step rule | step | transform moment composition | V(step, custom transform) |
| calculus.py:2282 | S | Muon receives a vector gradient | step | matrix spectrum requirement | N(Moonlight gives vector groups Adam) |
| calculus.py:2526 | S | Shampoo is blocked | step | per-block gradient spectra | V(step, blocked Shampoo) |
| calculus.py:2765 | S | SOAP is one-sided or blocked | step | execution and block spectrum law | V(step, one-sided/blocked SOAP) |
| update_norms.py:534 | S | Sign plus Newton–Schulz receives a vector | step | matrix spectrum requirement | V(step, direct vector assignment) |
| relative.py:122 | S | Relative transform has no init scale in step context | step | missing reference RMS | V(step, weight-relative optimizer) |
| along.py:153 | S | Squared cosine of summand and sum exceeds one past tolerance | step | inconsistent fixed-axis second moments | ? |
| step_constants.py:377 | S | Mixed use correlation exceeds one beyond roundoff | step | incompatible joint use law | ? |
| step_constants.py:499 | S | Relevant Gaussian mean square has at most two degrees of freedom | inverse-moment step gain | divergent inverse chi-square moment | V(step, tiny normalized axis with negligible eps) |
| step_constants.py:626 | S | Signal-profile extent mismatches gradient rows | step | row-profile law | V(step with sliced/profiled gradient) |
| step_constants.py:629 | S | Population signal has a nonuniform coordinate profile | step | rowwise population mean | V(step with masked or sliced signal) |
| step_constants.py:866 | SF | Loss kernel does not propagate to the op's positions | step | cross-position loss kernel | V(step with auxiliary or contracted positions) |
| step_constants.py:950 | S | Spectral probe sees a coordinate-profiled signal | step | profile-dependent covariance spectrum | V(spectral first-step probe) |
| step_constants.py:1133 | S | Drawn gradient exceeds `DRAWN_ENTRIES` | sampled step | finite draw work cap | V(drawn step at release width) |
| step_constants.py:1156 | S | Executed step is nonfinite away from certified zero rows/columns | step | singular update off modeled support | V(step, singular nonlinear transform), ? for stock assignments |
| step_constants.py:1213 | S | Gradient draw retains no per-use inputs | action ratio | joint input/update law | V(step with a non-retaining draw) |
| step_constants.py:1218 | S | First step or tested inputs have zero energy | action ratio | undefined normalization | V(step with exactly gated branch) |
| step_constants.py:1259 | S | Two steps use different latent draw arrays | joint step overlap | common latent conditioning | V(compare independently drawn steps) |
| step_constants.py:1265 | S | No common draw has both gradients | joint step overlap | empty shared gradient support | V(mutually exclusive gates) |
| step_constants.py:1314 | S | Compared uses have unequal position counts | joint step overlap | cross-position matching law | V(compare compressed and full positions) |
| step_constants.py:1493 | S | Parameter is tied across depth | global step constants | shared-use joint gradient law | V(depth-tied Llama) |
| step_constants.py:1512 | S | The graph has multiple loss inputs | global step constants | joint loss-gradient law | V(V4.1 with auxiliary indexer loss) |
| step_constants.py:1515 | S | Cross-entropy loss reads a query/key tensor | global step constants | pairwise loss gradient law | V(indexer-score loss in isolation) |
| step_constants.py:1518 | S | Loss has one class | global step constants | identically zero loss gradient | N(release vocabularies have multiple classes) |
| step_constants.py:1619 | S | A tied use reads its own trained parameter rows | step | joint backward through reused rows | V(tied Llama head) |
| step_constants.py:1625 | S | A correlated operand axis is undeclared in the op's first-step reader | step | correlated contraction law | V(step through correlated attention or pooling) |
| step_constants.py:1684 | S | Multiple active op uses contribute to one parameter/layer | step | tied-use gradient sum | V(tied shared weights) |
| step_constants.py:1691 | S | Parameter executes a tangent step | step | projected transform law | V(tangent Llama) |
| step_constants.py:1696 | S | Input-coupled gradient goes through a nonentrywise transform | step | coherent component spectrum | V(Moonlight on a coupled-gradient use) |
| step_constants.py:1714 | S | Nonunit executed output scale has no composition rule for the op | step | scaled primitive moments | V(unit gauge or scaled op) |
| step_constants.py:1751 | SF | Op lacks a gradient-profile map | step | profile backward propagation | V(sliced gradient) |
| step_constants.py:1757 | SF | Carry-only profile crosses different feature axes | step | feature-changing profile map | V(sliced gradient) |
| step_constants.py:1761 | SF | Mapped gradient profile is not over the operand features | step | profile coordinate lineage | V(sliced gradient) |
| step_constants.py:1826 | SF | Input or signal entries can correlate on fixed axes of a matrix-gradient law | step | correlated fixed-axis gradient law | V(step through copied streams) |
| step_constants.py:1835 | SF | Fixed-axis entries fail the required uniform mean-square form | step | heterogeneous fixed-axis gradient law | V(step through copied streams) |
| step_constants.py:1872 | S | An input-coupled gradient merges with other nonzero paths | step | joint coupled backward law | V(step through coupled residual paths) |
| step_constants.py:1947 | S | Graph input has several physical position axes | step | multiaxis position kernel | N(the listed releases feed one token axis) |
| latent.py:85 | SF | Per-use factor is not shown to stay away from cancellation | step | gated normalizer lower tail | V(step on a gated stream) |
| latent.py:95 | SF | Fixed-size latent's conditional source law is unavailable | step | conditional source distribution | V(step on a gated stream) |
| latent.py:108 | SF | Source has nonzero cross-sequence use correlation | step | shared latent across sequences | V(correlated input batches) |
| latent.py:117 | SF | Latent fluctuation covariance is inadmissible beyond tolerance | step | consistent conditional covariance | ? |
| latent.py:135 | SF | A nonzero-init parameter acts on latent values in the backward path | step | learned latent Jacobian | V(step through learned mixing) |
| latent.py:160 | SF | Latent cotangent covariance is outside the supported form | step | correlated conditional cotangents | V(step on a gated stream) |
| latent.py:198 | SF | Summands' latent fluctuations have distinct use correlations | step | joint latent-use covariance | V(merged gated streams) |
| latent.py:226 | SF | Jacobian at zero eps is nonfinite | step | singular normalizer/eps limit | V(step on a gated norm near zero) |
| latent.py:230 | SF | Backward is annihilated at zero eps and carried by eps alone | step | leading damped gradient | V(step on a gated norm near zero) |
| latent.py:297 | S | Latent source reads several growing inputs | step | joint growing-source law | V(step on a multi-input gate) |
| latent.py:312 | SF | Per-use factors do not come from the supported latent functions | step | unmodeled latent source map | V(step on a gated stream) |
| latent.py:317 | relay | Conditioning found no eligible gated statistic to resolve | step | original gated-statistic reason | V(step on a gated stream) |
| latent.py:351 | S | Nonentrywise transform acts on a conditionally gated gradient | step | latent-conditioned matrix spectrum | V(Muon on gated gradients) |
| latent.py:371 | S | Latent quadrature error exceeds acceptance tolerance | step | certified numerical integration | V(step on gated model) |
| latent.py:406 | S | A parameter gradient vanishes on only some latent draws | step | mixed atom and nonzero gradient law | V(step through a data-dependent gate) |
| latent.py:426 | S | Pooled step gain is nonfinite | step | integrability of conditional gain | V(singular gated step) |
| latent.py:451 | S | Draw groups carry different gradient structures or profiles | step | mixture of gradient laws | V(gate switches gradient support) |
| latent.py:518 | S | Use structure appears on only some groups of draws | step | mixture of use kernels | V(gate switches uses) |
| latent.py:575 | S | Row second moments differ in structure across draw groups | step | mixture of row covariance laws | V(gate switches row statistics) |
| latent.py:580 | S | Conditional signal fixed-axis extent disagrees with gradient rows | step | row-axis alignment | ? |
| latent.py:583 | S | Reconstructed row mean square is negative past rounding | step | consistent conditional second moments | ? |
| cross_arch.py:131 | ValueError | Loaded/rendered rules carry no optimizer identity | cross-architecture comparison | missing optimizer declaration | V(import old or incomplete rules) |
| cross_arch.py:381 | U | A group has no step at init | κ for that group | structurally absent initial movement | V(held or delayed-onset group) |
| cross_arch.py:390 | U relay | Either side has an ordinary undetermined κ | κ ratio/interval | upstream first-step or TP refusal | V(cross-architecture κ request) |
| constants.py:36 | D | Activation floors its input at a positive constant outside the Gaussian-input rule | unit/init constant | Gaussian moment of floored activation | V(unit gauge with floored activation) |
| constants.py:169 | D | The input RMS of a correlation map is zero | correlation constant | undefined normalization | V(exact-zero branch) |
| constants.py:174 | D | The output second moment is zero | correlation constant | undefined normalization | V(exact-zero branch) |
| constants.py:279 | D | Activation correlation input RMS is zero | correlation constant | undefined normalization | V(exact-zero branch) |
| constants.py:284 | D | Activation's output second moment is zero | correlation constant | undefined normalization | V(exact-zero branch) |
| activations.py:387 | D | Activation setting falls outside claim's supported option interval | activation scale rule | theorem domain | V(out-of-domain activation setting) |

## Min width and precision

`W` below means an init min-width certificate unless the row specifies optimizer fields. `V(width)` and `V(bf16)` denote a min-width or low-precision analysis of a release model or the indicated variation.

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| min_width.py:91 | U | Optimizer field is present | min width for lr, eps, wd, 1−β1, 1−β2 | finite-width training and optimizer-state rates | V(width), all four families |
| min_width.py:118 | U | Weight is used by several ops | W | concentration with reused random matrices | V(tied head) |
| min_width.py:129 | U relay | An upstream program instruction is outside supported classes | W | no supported finite-width forward program | V(width), attention/recurrent/routed paths |
| min_width.py:132 | U | Graph has an op blocking all `predicted_rms` evaluation | W | missing init-RMS bridge | V(width) if graph has such op, otherwise ? |
| min_width.py:198 | U | Exact limit is zero while predicted RMS is positive | W | inconsistent zero-limit model | ? |
| min_width.py:216 | U | Input encoding has no stated law | W | missing input law | V(custom input encoding) |
| min_width.py:218 | U | Dense fixed input lacks declared positional mean squares | W | missing input law | N(token lookup inputs), V(dense input) |
| min_width.py:330 | U | One of limit enclosure and prediction reaches zero | W | relative concentration at zero | V(width on a zero-limit disagreement) |
| min_width.py:337 | U | Requested factor cannot absorb numerical margin | W | certified tolerance floor | V(near-unit tolerance) |
| min_width.py:341 | U | No width below configured cap satisfies bound | W | finite-width bound/search range | V(width, stringent error probability) |
| min_width.py:366 | U | Bias instruction has nonunit executed scale | W | scaled bias in chain law | V(unit or custom gauge) |
| min_width.py:368 | U | Chain candidate contains a residual sum | W for chain candidate | branched concentration | V(width), residual Llamas/V4.1 |
| min_width.py:370 | U | Matrix instruction has nonunit scale | W for chain candidate | scaled matrix bridge | V(unit gauge) |
| min_width.py:375 | U | Adjacent matrix instructions lack an activation | W | consecutive random matrix concentration | V(width on adjacent projections) |
| min_width.py:379 | U | Nonlinearity does not immediately read matrix output | W | nonlinear forward program class | V(width on gated/residual graphs) |
| min_width.py:398 | U | No random matrix is upstream | W | fixed-input output outside random-width bound | V(width for an input-only path) |
| min_width.py:402 | U | Chain mixes activations | W | heterogeneous activation concentration | V(width, mixed activations) |
| min_width.py:405 | U | Growing output dims and common square width hypotheses fail | W | fixed output or heterogeneous widths | V(width, fixed-vocab head/rectangular branches where reached) |
| min_width.py:409 | U | Post-first-layer matrices have unequal effective sigmas | W | homogeneous chain restriction | V(width with mixed init scales) |
| min_width.py:413 | U | An upstream instruction or effective scale varies outside the width family | W | fixed program and coefficient premises | V(width with scaling init factors) |
| min_width.py:422 | U | Effective final sigma is outside representable positive floats | W | numerical enclosure domain | V(extreme base constants) |
| min_width.py:427 | U | Homogeneous moment evaluation raises | W | Gaussian moments cannot be enclosed/evaluated | ? |
| min_width.py:488 | U | Predicted RMS evaluation raises at the supplied scale | W | predictor bridge/evaluation | ? |
| min_width.py:491 | U | Limit mean-square enclosure reaches zero | W | Gaussian moment Lipschitz radius at zero | V(near-zero signal) |
| min_width.py:499 | U | Nonzero predicted limit mean square is outside usable float range | W | numerical enclosure domain | V(extreme base constants) |
| min_width.py:545 | U | Used-once bias has nonunit output scale | W | scaled bias bridge | V(unit/custom gauge) |
| min_width.py:547 | U | Used-once matrix has a scaled output | W | scaled matrix bridge | V(unit gauge) |
| min_width.py:555 | U | Nonlinearity reads something beyond a linear combination of matrix outputs | W | nonlinear forward program class | V(width on gated/residual graphs) |
| min_width.py:563 | U | Residual sum includes nonmatrix outputs or an unsupported scale | W | residual-program bridge | V(width on residual graphs) |
| min_width.py:566 | U | Used-once candidate has no random matrix | W | fixed-input output outside random-width bound | V(width for an input-only path) |
| min_width.py:636 | U | Used-once envelope and prediction disagree on zero | W | relative concentration at zero | V(width on a zero-limit disagreement) |
| min_width.py:643 | U | Used-once bound lacks slack after enclosure margin | W | certified tolerance floor | V(near-unit tolerance) |
| min_width.py:662 | U | Used-once width dims fail common-width requirements | W | heterogeneous width concentration | V(width on rectangular branches) |
| min_width.py:665 | U | Used-once program fails fixed-scale/growth restrictions | W | fixed program and coefficient premises | V(width with scaling init factors) |
| min_width.py:668 | U | Used-once abstract program has no executed residual-MLP bridge | W | residual-program bridge | V(width on release Transformer/hybrid blocks) |
| min_width.py:690 | U | Prediction or used-once limit constants cannot be evaluated | W | numerical certificate evaluation | ? |
| precision/quantity.py:29 | D | Numeric evaluation receives an envelope where it needs one monomial | numeric range/rounding value | piecewise crossing | V(bf16 with crossed axes) |
| precision/quantity.py:31 | D | Numeric evaluation moves an axis with an open exponent | numeric range/rounding value | upstream unresolved schedule | V(bf16 with fixed-beta open schedule) |
| precision/quantity.py:48 | U | Crossing asks for a monomial from a piecewise scale | precision crossing | piecewise crossing | V(bf16 with crossed axes) |
| precision/quantity.py:54 | U | Neither initial nor accumulated weight scale is present | weight precision | unestablished stored weight scale | V(unstepped exact-zero weight) |
| precision/quantity.py:64 | open axes | Schedule factor is undetermined | precision along scheduled axes | upstream unresolved schedule | V(bf16 with fixed-beta open schedule) |
| precision/range.py:46 | U sentinel | Weight is exactly zero at init | nonzero RMS entry model | exact zero has no nonzero scale | V(V4.1 bf16), exact zeros skipped by range lint |
| precision/range.py:51 | U | Stored entries have only a conditional active-support law | whole-tensor event rates and common loss scale | occupancy of sparse support | V(bf16 token embeddings, all four) |
| precision/range.py:152 | U | Eps is added inside the second moment | second-moment event rates | shifted-square distribution | V(bf16 with eps inside moment) |
| precision/range.py:155 | U | Statistic reads several spatial squares or the gradient rather than one instantaneous square | second-moment event rates | joint spatial square law | V(bf16 factored/preconditioned moment) |
| precision/range.py:158 | U | Running second moment integrates squares across steps | second-moment event rates | temporal second-moment distribution | V(bf16 Adam in all four families) |
| precision/range.py:172 | U | G²/eps leading term is open under inside-moment damping | second-moment scale and rates | competing additive terms with open exponent | V(bf16 with eps inside moment) |
| precision/range.py:214 | D | Onset did not bracket through the fixed point | transient gradient range | incomplete transient recurrence | ? |
| precision/range.py:216 | U relay | Onset fails or cannot complete bracket | transient gradient range | incomplete transient recurrence | ? |
| precision/range.py:232 | U relay | Batch moment dominance is unresolved | batch-sensitive stored range | upstream forcing window | V(bf16 with custom scaling window) |
| precision/range.py:256 | U | Nonlookup group has no primitive-declared full support | whole-gradient and moment event rates | sparse gradient support | V(bf16 masked/fused gradient) |
| precision/range.py:263 | U | Transform's second-moment statistic is undeclared | second-moment scale and event rates | optimizer statistic declaration | V(bf16 custom optimizer) |
| precision/range.py:445 | reason | A tensor in loss-scale group has no entry law | shared scale interval | entry/support distribution | V(bf16 with sparse or moving moments) |
| precision/rounding.py:176 | D relay | Weight, step, or diffusion exponent is unknown | rounding variance | upstream scaling refusal | V(bf16 with fixed-beta open schedule) |
| precision/rounding.py:208 | no result | A base value or usable single-axis law is absent | rounding-noise crossings | crossing inputs or piecewise order | V(bf16 with missing base or crossed axes) |
| precision/accumulation.py:77 | ValueError | Sum gain falls outside the modeled CLT-to-coherent band | accumulation error | cancellation beyond sum model | V(strongly cancelling reduction) |
| precision/accumulation.py:95 | reason | Sum count is fixed and base gain is unstated | accumulation swamping threshold | missing base gain | V(bf16 fixed reductions) |
| precision/accumulation.py:97 | reason | Sum gain is a piecewise exponent | accumulation swamping threshold | piecewise crossing | V(bf16 crossed axes) |
| precision/accumulation.py:101 | reason | Gain is not a sole power of count | accumulation swamping threshold | gain depends on additional counts | V(bf16 coupled count axes) |
| precision/lint.py:329 | reason relay | Primitive has not declared its sums | accumulation checks | reduction execution declaration | V(bf16 with undeclared reduction) |
| compounding.py:63 | D | Gap exceeds \(u/2\) for a frozen-state formula | frozen EMA drift | finite-precision law outside frozen regime | V(bf16 ordinary EMA gap) |
| compounding.py:108 | D | Gap exceeds \(u/2\) for ratchet path | EMA ratchet trajectory | finite-precision law outside frozen regime | V(bf16 ordinary EMA gap) |
| compounding.py:148 | D | Weight RMS is zero | relative update bias | no nonzero binade mixture | V(V4.1 zero-init group) |
| compounding.py:151 | D | Stored update is zero but noise is nonzero | relative update bias | zero denominator in bias ratio | V(rounded-away step) |
| compounding.py:201 | D | Block moment uses an intermediate rounding law | flush fraction | rounded block statistic distribution | V(low-precision block preconditioner) |
| compounding.py:211 | D | Eps inside \(v\) is a separately rounded term | flush fraction | joint rounding of \(g^2+\epsilon\) | V(eps-inside bf16) |
| compounding.py:252 | U | Required exponent absent | compounding exponent | upstream scale missing | V(bf16 unsettled/omitted group) |
| compounding.py:255 | U | Required scale is piecewise | compounding exponent | piecewise crossing | V(bf16 crossed axes) |
| compounding.py:267 | U | Weight starts exactly zero | stationary update/weight ratio | zero-start finite-precision walk | V(V4.1 zero-init groups) |
| compounding.py:270 | U | Step retracts to a manifold | update/weight ratio | retraction rounding law | V(bf16 sphere) |
| compounding.py:276 | U | Transform step is nonhomogeneous | update/weight ratio | competing output grades | V(bf16 composite optimizer) |
| compounding.py:305 | U | Moment statistic has no supported flush/eps law | gradient and eps flush orders | block/temporal/damped rounding law | V(bf16 preconditioner or eps-inside moment) |
| compounding.py:333 | U relay | Batch moment dominance fails | compounding gradient exponent | upstream forcing window | V(bf16 with changed scaling window) |
| compounding.py:340 | U | Required statistic or schedule carries reasons | freeze and flush exponents | upstream statistic or schedule | V(bf16 custom/fixed-memory optimizer) |
| compounding.py:348 | U | Moving clock lacks an entrywise flush carrier | flush gradient and eps | filter/state rounding dependence | V(bf16 moving-clock preconditioner) |
| compounding.py:380 | D | Microbatch count gives no inverse factor | compounding onset | invalid accumulation count | N(positive counts) |
| compounding.py:387 | D | Requested flush fraction is outside its open domain | compounding onset | degenerate probability threshold | N(valid threshold) |
| compounding.py:426 | U | Constraints hold only in a bounded or empty interval | one-sided onset | crossing of opposing wind​ows | V(bf16 competing flush conditions) |

## Solver, onset, and rendering

`R` = derived rules or the indicated subresult. `N` in this section means the saved releases complete the corresponding render, or the row is an invalid-input/internal guard. `V` always refers to the stated change, not an observed run.

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| errors.py:52 | relay | Plain derivation or value error needs context | originating output | contextual propagation | ? |
| errors.py:53 | relay | A typed exception must propagate unchanged | originating output | contextual propagation | ? |
| exponents.py:140 | SearchExhausted | Local normalization/search step budget is exceeded | requested exact expression/search result | finite exact search budget | V(large correlated graph) |
| exponents.py:215 | NotUniform | Type test depends on a free scaling axis | uniform symbolic result | branch under a free axis | V(parametric sweep) |
| exponents.py:270 | NotUniform | A read depends on a swept axis | uniform symbolic result | branch under sweep | V(parametric sweep) |
| exponents.py:589 | D | No component dominates on every ray | single governing scale | crossed regimes | V(independent fan/rank axes) |
| exponents.py:643 | NotUniform | Enumerating axis names depends on swept coordinates | uniform symbolic result | branch under sweep | V(parametric sweep) |
| exponents.py:653 | NotUniform | Axis-presence predicate depends on swept coordinates | uniform symbolic result | branch under sweep | V(parametric sweep) |
| exponents.py:684 | ScaleTooComplex | Reduced max-of-mins exceeds `MAX_MONOMIALS` | exact scale and dependent rules | envelope complexity | V(more coupled rays/streams) |
| exponents.py:696 | NotUniform | Envelope formed from swept-dependent scales | uniform symbolic result | changing envelope under sweep | V(parametric sweep) |
| _parametric_affine.py:31 | WorkBudgetExceeded | Parametric work allowance is exhausted | affine atlas | finite exact search budget | V(large parametric solve) |
| uniqueness.py:221 | D | Alternative proof search is too large | uniqueness proof | finite case budget | V(more disjunctive desiderata) |
| desiderata.py:219 | CaseSplitLimitError | Alternative search exceeds case budget | certified solution | finite case budget | V(more disjunctive desiderata) |
| desiderata.py:249 | CV | Completed branch certificate rejects | certified solution | exact solver verification | N(successful certificate required) |
| desiderata.py:254 | Infeasible relay | Search certifies no branch solution | certified solution | contradictory requirements | V(incompatible pins) |
| desiderata.py:279 | Infeasible relay | Alternative search has no feasible branch | certified solution | contradictory requirements | V(incompatible pins) |
| solve.py:167 | relay | Cached conflict failure is replayed | originating result | memoized failure | ? |
| solve.py:747 | D | Rule reads nonexistent input index | R | undeclared or inconsistent rule read | N(valid rule interface) |
| solve.py:788 | D | LP reads a change with negative coefficient and no lower bound | R | lower bound on change channel | V(reciprocal-like custom rule) |
| solve.py:930 | D | Symbolic forward alternatives disagree with the scale rule | R | equivalent symbolic lowering | N(valid primitive) |
| solve.py:950 | D | Forward alternative reads absent variable | R | missing symbolic coordinate | N(valid primitive) |
| solve.py:952 | D | Forward alternative reads unsupported variable kind | R | unsupported symbolic coordinate | V(custom rule) |
| solve.py:968 | D | Forward alternatives fail to reproduce derived scale | R | equivalent symbolic lowering | N(valid primitive) |
| solve.py:1069 | D | LP variable is bound twice | R | conflicting bound declaration | N(valid constraints) |
| solve.py:1094 | D | Forward term references absent tensor | R | missing symbolic coordinate | N(valid primitive) |
| solve.py:1540 | D | Unit scale requires a single-term forward rule | unit-gauge coefficient | nonmonomial unit normalization | V(unit gauge on composite op) |
| solve.py:1697 | D | Negatively read variable has no terms holding it | R | lower bound on change channel | V(custom rule) |
| solve.py:2429 | CV | Completed case result fails exact verification | certified solution | exact solver verification | N |
| solve.py:2460 | relay | Memoized solve failed | R | memoized failure | ? |
| solve.py:2462 | relay | Solve passes through stored failure | R | original solve refusal | ? |
| solve.py:2488 | CV | Certificate lacks a requested coordinate | certified solution | exact solver verification | N |
| solve.py:2550 | CV | Empty-branch certificate is invalid | certified solution | exact solver verification | N |
| solve.py:2559 | CaseSplitLimitError | Too many certified branches | certified solution | finite case budget | V(more disjunctions) |
| solve.py:2613 | CV | Search result violates a pin | certified solution | exact solver verification | N |
| solve.py:2620 | CV | Search certificate fails verification | certified solution | exact solver verification | N |
| solve.py:2623 | CV | Branch certificates provide no feasible leaf for the asserted result | certified solution | exact solver verification | N |
| solve.py:2626 | CV | Returned search result disagrees with certified branch results | certified solution | exact solver verification | N |
| solve.py:2694 | CaseSplitLimitError | Conflict search exhausts case budget | infeasibility proof | finite case budget | V(large inconsistent solve) |
| solve.py:2750 | CV | Reported infeasibility lacks certified conflict | certified conflict/result | exact solver verification | ? |
| solve.py:2761 | Infeasible | Constraints have an exact conflict | R | no stable feasible point | V(incompatible pins/desiderata) |
| solve.py:2821 | Infeasible relay | Cached subset is already infeasible | R | no stable feasible point | V(incompatible pins) |
| solve.py:2859 | Unbounded | Requested variable has no effect on a constrained tensor | corresponding coefficient | absent constraint/identifiability | V(unconstrained parameterization) |
| solve.py:2865 | Infeasible relay | Solver reports stage infeasible | R | no stable feasible point | V(incompatible pins) |
| solve.py:2872 | CV | Exact dual recovery at stage fails | certified solution | exact solver verification | ? |
| solve.py:2877 | CV | Stage lacks the required dual certificate | certified solution | exact solver verification | ? |
| solve.py:2888 | Infeasible relay | Pinned/empty-coordinate solve is infeasible | R | no stable feasible point | V(incompatible pins) |
| solve.py:2894 | CV | Primal cannot be reconstructed exactly | certified solution | exact solver verification | ? |
| solve.py:2911 | CV | Solve certificate fails validation | certified solution | exact solver verification | N |
| solve.py:3265 | D relay | Init-sized growing step needs a failed trained-gradient evaluation | lr/update | transient gradient response | V(gradient-linear optimizer) |
| solve.py:3802 | CV | Sampled rule has no certified sample | certified rule | exact sampled verification | N |
| solve.py:3805 | CV | Rendered sample disagrees with certificate | certified rule | exact sampled verification | N |
| solve.py:3818 | CV | Sampled gradient has no certified sample | certified gradient | exact sampled verification | N |
| solve.py:3823 | CV | Certified ray fails to reproduce requested weights | certified gradient | exact sampled verification | N |
| solve.py:3828 | CV | Sample does not identify a requested gradient group | certified gradient | exact sampled verification | N |
| solve.py:3832 | CV | Replay inputs differ from sampled inputs | certified gradient | exact sampled verification | N |
| solve.py:3835 | CV | Sample is uncertified | certified gradient | exact sampled verification | N |
| solve.py:3839 | CV | Returned gradient is different from certified gradient | certified gradient | exact sampled verification | N |
| solve.py:4058 | D | Graph has no loss | R | missing objective declaration | N(releases have loss) |
| solve.py:4068 | D | Init pin names absent parameter | R | invalid init declaration | N |
| solve.py:4073 | D | Pin conflicts with zero/fixed-point read of a value-changing map | init | mapped parameter init law | V(pin mapped parameter) |
| solve.py:4077 | D | Init pin conflicts with fixed constant | init | fixed init declaration | V(override fixed gain) |
| solve.py:4101 | D | Pretrained value disagrees with fixed init | init | incompatible pretrained gauge | V(pretrained constant override) |
| solve.py:4148 | _UnverifiedInits | Returned-rule replay does not reproduce certificates | joint init/rules | coupled crossed-fan verification | ? |
| solve.py:4154 | D | Trained stream reads fail to settle after coupling | R | coupled stream fixed point | ? |
| solve.py:4162 | D | Coupled rules change which streams outgrow the start | R | coupled grown-start regime | ? |
| solve.py:4178 | D | Forward scales fail to settle between solves | R | coupled forward fixed point | ? |
| solve.py:4236 | _UnverifiedInits | Returned candidate fails its own evaluation | joint init/rules | coupled crossed-fan verification | ? |
| solve.py:4243 | D | Replaying coupled rule fails and per-axis product cannot be kept | joint init/update/multiplier | certified joint fallback | ? |
| solve.py:4295 | Unsettled | Original derivation did not settle and no rule is moved in replay | sampled check | coupled fixed point | ? |
| solve.py:4382 | D | Parameter is identically zero-gradient only on some rays | R | ray-dependent gradient support | V(structural symmetry on one ray) |
| solve.py:4420 | D | Zero-init no-gradient param is read where the op cannot use zero | R | singular zero-init path | V(zero-init norm/gate) |
| solve.py:4447 | D | Frozen zero parameters are read as nonzero | R | singular frozen-zero path | V(freeze zero gains) |
| solve.py:4490 | D | Pretrained trainable group is unstepped in source | pretrained init | missing trained scale | V(pretrained inactive branch) |
| solve.py:4494 | D | Pretrained init/change scales require envelopes | pretrained init | piecewise trained scale | V(pretrain across crossed rays) |
| solve.py:4502 | D | Pretrained multiplier is piecewise | pretrained multiplier | piecewise trained gauge | V(pretrain across crossed rays) |
| solve.py:4524 | D | Declared overlap is not consumed by a qualifying average | R | incompatible overlap declaration | N |
| solve.py:4529 | D | Broadcast mean names no broadcast use | R | incompatible mean declaration | N |
| solve.py:4574 | D | Sinkhorn defect axes are undeclared | R | incompatible defect law | N |
| solve.py:4577 | D | Defect law has no positive-eps Sinkhorn reader | R | incompatible defect law | N |
| solve.py:4592 | D | Across-overlap average is not read coherently on its reduced count | R | coherent averaging premises | V(custom overlap declaration) |
| solve.py:4622 | D | Init-coherence output outside graph | R | invalid coherence declaration | N |
| solve.py:4624 | D | Init-coherence declaration names graph input | R | absent reduction to classify | N |
| solve.py:4630 | D | Declared init-coherent dims are outside the op's sums | R | invalid coherence declaration | N |
| solve.py:4638 | D | Primitive reads all summed dims jointly but declaration covers only some | R | partially coherent multidim read | V(custom coherence declaration) |
| solve.py:4641 | D | Copy sum must be declared coherent as a whole | R | partially coherent copy read | V(custom coherence declaration) |
| solve.py:4665 | D | Init-coherence source is absent on projected graph | projected rules | declaration through projection | V(project a graph with removed reads) |
| solve.py:4816 | D | Imposed scale cannot be honored by re-solve | R | incompatible scale constraint | V(incompatible imposed dimensions) |
| solve.py:4833 | D | Stream changes do not settle at attainment values | R | attainment fixed point | ? |
| solve.py:4895 | OrderUnchecked | Probe for an order fails | order-choice proof | order-dependent re-solve | V(extra order choices) |
| solve.py:4931 | D | Imposed order leaves no solution | R | contradictory ordered constraints | V(incompatible order) |
| solve.py:4937 | D | Exchange midpoint fails exact rescaling relation | R | finite equivalence of gauge exchanges | ? |
| solve.py:4943 | D | Exchange midpoint alters residual stream | R | residual gauge invariance | ? |
| solve.py:5504 | D | Parametric LP row has a nonsymbolic bound | parametric rules | symbolic coefficient representation | V(custom imposed bound) |
| solve.py:5795 | D | Evaluation fails at start-change stream reading | R | grown-start fixed point | ? |
| solve.py:5823 | Unsettled | Required evaluation is unsettled | R | stream fixed point | ? |
| solve.py:5864 | D | Free multipliers lack values at evaluation | R | missing gauge input | V(free multipliers without pins) |
| solve.py:6066 | _UnverifiedInits | Coupled built shares oscillate | coupled init/rules | built-share fixed point | ? |
| solve.py:6241 | NotUniform | Swept step's inner least fixed point refuses | swept scales | nested fixed-point uniformity | V(nested stream sweeps) |
| solve.py:6335 | Unsolved | Sweep map differs from certified propagation | R | certified sweep extraction | V(custom swept map) |
| solve.py:6338 | Unsolved | Swept map changes active change channels | R | support-changing fixed point | V(changing active stream channels) |
| solve.py:6341 | Unsolved | Sweep decreases below an attained iterate | R | monotonicity of stream iteration | V(nonmonotone sweep) |
| solve.py:6357 | Unsolved relay | Exact least-point machinery fails | R | fixed-point proof | ? |
| solve.py:6679 | InvalidState | Training-state rules leave blocking issues | scales at state | state outside rule premises | V(onset or state query) |
| solve.py:6697 | InvalidState | Forward-state rules leave blocking issues | scales at state | state outside rule premises | V(onset or state query) |
| solve.py:6710 | D | Path-change sweep does not settle | targeted change | stream fixed point | ? |
| solve.py:6730 | D | Step state leaves issues | next training state | state outside rule premises | V(onset or state query) |
| solve.py:6904 | BoundedCopySum | Omitting a coherent declaration would read a merely bounded copy sum as CLT | affected gradients and coefficients | lower bound on copy coherence | V(copy/stream-coherence ablation) |
| solve.py:6916 | D | CLT read of growing average requires the omitted coherence entry | gradients | coherent averaged-count law | V(copy/stream-coherence ablation) |
| fixpoint.py:107 | Unsolved | Candidate cells remain undecided | least fixed point | uniform cellwise proof | V(parametric fixed point) |
| fixpoint.py:125 | Unsolved | Update map decreases in an iterate variable | least fixed point | monotone map required | V(nonmonotone map) |
| fixpoint.py:128 | Unsolved | Map leaves nonnegative domain | least fixed point | self-map lower bound | V(missing nonnegative floor) |
| fixpoint.py:182 | Unsolved | Least solution is neither decided nor bounded across cells | least fixed point | uniform cellwise proof | V(parametric sweep) |
| fixpoint.py:211 | _Parametric | Some parameter cell has divergence or a jump | uniform least fixed point | parameter-dependent existence/continuity | V(parametric sweep) |
| fixpoint.py:220 | Diverges | Least solution is infinite on a ray | finite scales | divergent stream recursion | V(unstable stack) |
| fixpoint.py:226 | Jumps | Finite least solution jumps across rays | uniform scales | discontinuous stream regime | V(crossing stream regimes) |
| parametric_explore.py:251 | _Uncovered | Point is outside the presently explored cells | regional map | incomplete atlas | V(parametric solve) |
| parametric_explore.py:334 | AtlasUncertified | Explored disjunctive atlas rejects | regional rules | exact atlas verification | ? |
| parametric_explore.py:423 | AtlasUncertified | Another disjunctive atlas completion rejects | regional rules | exact atlas verification | ? |
| parametric_explore.py:474 | AtlasUncertified | Explored ordinary atlas rejects | regional rules | exact atlas verification | ? |
| parametric_explore.py:476 | AtlasUncertified | Ordinary atlas cannot cover cone | regional rules | incomplete cone coverage | V(parametric solve) |
| parametric_explore.py:515 | AtlasUncertified | Explored symbolic atlas rejects | regional rules | exact atlas verification | ? |
| parametric_explore.py:517 | AtlasUncertified | Symbolic atlas cannot cover cone | regional rules | incomplete cone coverage | V(parametric solve) |
| parametric_verify.py:42 | D | A variable lacks finite regional map | regional rule | finite uniform representation | V(parametric solve) |
| parametric_verify.py:45 | D | Regional map is nonhomogeneous | regional rule | homogeneous representation | V(parametric solve) |
| parametric_verify.py:53 | D | Regional map is unrepresentable | regional rule | envelope representation | V(parametric solve) |
| parametric_verify.py:62 | D | Regional map jumps on hyperplane | regional rule | continuity across cones | V(parametric solve) |
| provenance.py:553 | D | Init parities fail to stabilize in sweep budget | init provenance/scale | parity fixed point | V(more coupled streams) |
| provenance.py:557 | D | Stream lineage fails to stabilize in sweep budget | lineage/affected scales | lineage fixed point | V(more coupled streams) |
| provenance.py:901 | D | A reader requires independence where provenance records correlation | consuming rule | correlated-operand law | V(shared-source contraction) |
| provenance.py:1635 | relay | Prior use overflowed scale or search budget | current provenance read | memoized complexity refusal | V(large graph) |
| provenance.py:1651 | relay | Existing support split refusal is replayed | provenance read | upstream refusal | ? |
| provenance.py:1693 | relay | Coarsening attempts fail with scale/search cap | provenance read | bounded expression complexity | V(large graph) |
| rules.py:205 | D | Declared init coherence names no operand/output dim | forward rule | invalid coherence declaration | N |
| rules.py:269 | D | Claimed effective count is below one | contraction/update rule | inadmissible effective count | V(custom count law) |
| rules.py:516 | D | Broadcast gradient mean was not resolved | broadcast gradient | coherent mean law | V(custom broadcast use) |
| copies.py:269 | D | Centered gradient needs a zero-init per-copy weight that has not grown | gradient | symmetry-breaking onset | V(zero-init copy weights) |
| graph.py:524 | D | Trainable use follows untracked growing position reduction | gradient and coefficients | downstream effective use count | V(trainable head after growing reduction) |
| param_geometry.py:68 | D | Use count scales sub/superlinearly in declared batch | exposure | incompatible per-example normalization | V(batch-dependent use count) |
| param_geometry.py:246 | D | Use norm needed for row calculation is unknown | optimizer geometry | undeclared use norm | V(custom norm-dual transform) |
| param_geometry.py:263 | D | Use norm needed for column calculation is unknown | optimizer geometry | undeclared use norm | V(custom norm-dual transform) |
| param_geometry.py:336 | D | Lookup active fan is a min of crossed ID/use scales | fan, eps and optimizer factors | lookup occupancy across rays | V(scale vocab and uses independently) |
| param_geometry.py:369 | D | Base selected share times member count is nonintegral | route exposure | inconsistent exact base counts | N(valid routed config) |
| param_geometry.py:413 | D | Count and total are incomparable on declared axes | use/rank count | crossed count regime | V(independent use/count axes) |
| param_geometry.py:502 | D relay | Parameter geometry calculation raises | dependent rules | originating geometry refusal | ? |
| onset.py:516 | DegenerateInit | Strict init check finds a required read forced degenerate | onset result | singular zero-init read | V(zero-init or zeroed branch) |
| onset.py:530 | DegenerateInit | Strict init check finds zero gradient through a required start | onset result | structural zero-gradient start | V(zero-init or zeroed branch) |
| onset.py:805 | NoLimit | A rule divides one still-zero parameter by another | onset order | ambiguous multizero limit | V(zero-init singular path) |
| onset.py:810 | NoLimit | Dividing by a still-zero parameter makes a scale grow without bound | onset order | singular limit | V(zero-init singular path) |
| onset.py:853 | InvalidState | Unperturbed forward check fails | onset order | invalid zero-boundary state | V(zero-init singular path) |
| onset.py:858 | NoLimit | Nonzero state value vanishes in its zero-weight limit | onset order | discontinuity at zero | V(zero-init singular path) |
| onset.py:945 | D | Peak recurrence refuses/cuts before fixed point | peak gradient and peak-sized lr | transient maximum certification | V(gradient-linear step) |
| onset.py:948 | D | No stable gradient peak within allotted rounds | peak gradient and peak-sized lr | transient recurrence budget | V(gradient-linear step) |
| onset.py:999 | Unsettled | Attainment evaluation fails to settle | trained alignment/onset | attainment fixed point | ? |
| onset.py:1069 | Overstep | Selected lr would overshoot for the observed order | step order/peak-based lr | incompatible transient step size | V(gradient-linear step) |
| step_damping.py:220 | string | First nonzero derivative order is unsupported | damped step index/order | higher-order damping law | V(zero-init multi-stage path) |
| step_damping.py:243 | D | Damped recurrence fails to settle | damped step orders | transient fixed point | ? |
| seeded.py:89 | D | Seeded escape parameter has several uses | escape exponent | tied-use Hessian | V(tied adapter) |
| seeded.py:112 | NotAPair | Candidate parameter use is nonlinear in the parameter | pair escape | bilinear pair prerequisite | V(seeded nonlinear branch) |
| seeded.py:122 | NotAPair | Left factor reaches loss without right factor | pair escape | exclusive bilinear path prerequisite | V(adapter with bypass) |
| seeded.py:126 | NotAPair | Right use is nonlinear in the traversed input | pair escape | bilinear pair prerequisite | V(adapter with nonlinear right use) |
| seeded.py:133 | NotAPair | Intermediate op breaks the exclusive linear path | pair escape | bilinear path prerequisite | V(adapter with nonlinear intervening op) |
| seeded.py:138 | NotAPair | No path joins candidate factors | pair escape | no pair coupling | N(unrelated factors have no pair) |
| seeded.py:148 | D | Input to escape law is a piecewise scale | escape exponent | single-power mode approximation | V(seeded path on crossed rays) |
| seeded.py:169 | D | Parameter omitted by derivation | escape exponent | upstream rule refusal | V(seed an omitted group) |
| seeded.py:172 | D | Optimizer step is nonlinear in gradient | escape exponent | nonlinear optimizer mode Hessian | V(seeded adapters under Adam/Muon) |
| seeded.py:176 | D | Parameter has no step | escape exponent | absent dynamics | V(frozen/held seeded group) |
| seeded.py:178 | D | Manifold step projects the mode Hessian | escape exponent | projected mode dynamics | V(seeded manifold adapter) |
| seeded.py:183 | D relay | Required training state evaluation refuses | escape exponent | upstream state refusal | ? |
| seeded.py:188 | D relay | Path-gradient calculation refuses | escape exponent | upstream path refusal | ? |
| seeded.py:191 | D | No training gradient reaches the factor | escape exponent | absent mode driving signal | V(detached or dead factor) |
| seeded.py:213 | D | Diagonal curvature block outgrows cross block | escape exponent | beyond cross-Hessian-dominant model | V(seeded adapter with dominant self-curvature) |
| seeded.py:240 | D | Use is detached | seed example sum | absent weight gradient | V(detached factor) |
| seeded.py:256 | D | Intervening op lacks a rounding seed propagation rule | precision seed | rounding through intervening op | V(low-precision seeded adapter) |
| seeded.py:292 | D relay | Seed sweep cannot obtain required evaluation | escape | originating derivation refusal | ? |
| seeded.py:349 | D | Mode terms escape the small-growth regime on some axes | escape asymptotic | discrete growth beyond mode expansion | V(growing seeded-mode gain) |
| seeded.py:351 | D | Momentum × decay scale dominates cross coupling | escape asymptotic | decay-dominated mode | V(seed with scaled decay) |
| seeded.py:393 | D | L2 decay is coupled through gradient | escape exponent | gradient-coupled mode decay | V(seeded coupled L2) |
| seeded.py:399 | D | Pair factors' momentum or decay exponents differ | escape exponent | unequal-clock two-factor mode | V(groupwise clocks) |
| linting.py:362 | string relay | Escape resolved at wd zero only | escape under nonzero wd | seeded decay mode | V(nonzero decay) |
| linting.py:364 | string relay | Escape analysis raises outside wd-zero special case | escape time | original seeded refusal | V(seeded adapter) |
| parameterization.py:138 | D | Requested parameter is absent from rules | that parameter's coefficients | upstream omitted group | ? |
| parameterization.py:148 | ValueError refusal | Grown-start derivation is reused with gradient-growing optimizer | R | inconsistent training-scale regime | V(swap optimizer without rederive) |
| parameterization.py:152 | ValueError refusal | Recorded slice/eps rules belong to another optimizer | R | inconsistent transform contract | V(swap optimizer without rederive) |
| parameterization.py:154 | D | Derivation's fixed points did not settle | R | stream fixed point | ? |
| parameterization.py:157 | ValueError refusal | Graph positions already include batch/tokens scaling | scheduled R | per-token/data-axis separation | V(double-count declared data axes) |
| parameterization.py:162 | ValueError refusal | Coupled L2 needs a training declaration | wd/render | missing force-balance inputs | V(coupled L2) |
| parameterization.py:164 | ValueError refusal | Coupled L2 needs known nonzero stored scale | wd/render | missing L2 reference scale | V(coupled L2 on zero-init group) |
| parameterization.py:198 | relay | A refusal above is returned | R | originating reason | V(rendering cases above) |
| rules_data.py:579 | U relay | Serialized coefficient is marked undetermined | same coefficient on import | persistence of reason | V(export/import fixed-memory result) |
| codegen.py:226 | D relay | Any coefficient in generated groups is undetermined | generated executable groups | upstream missing rule | V(export fixed-memory schedule) |
| codegen.py:229 | M | Groups require execution beyond plain lr/eps/wd | code generation | optimizer execution interfaces | V(codegen for nonplain optimizer) |
| torch_bridge.py:63 | D relay | Group contains an undetermined coefficient | executable optimizer group | upstream missing rule | V(fixed-memory schedule in execution) |
| torch_bridge.py:74 | D | Trainable parameter lacks beta-clock rule | executable optimizer group | beta-clock declaration | V(incomplete custom rule) |
| torch_bridge.py:80 | D | Rendered beta lies outside \([0,1)\) | executable optimizer group | admissible clock domain | V(large batch/tokens extrapolation) |
| torch_bridge.py:82 | D | Moving-beta bound needs both betas | executable optimizer group | certificate premises | V(incomplete clock inputs) |
| torch_bridge.py:85 | D | Rendered beta pair fails its bound | executable optimizer group | certificate premises | V(clock extrapolation) |
| torch_bridge.py:123 | D | Stored stack of matrices is transposed | executable optimizer group | stacked parameter layout | V(transposed expert matrices) |
| init_law.py:41 | D | Orthogonal init needs transposed stack of matrices | executed init | stacked parameter layout | V(transposed expert matrices) |
| nondegeneracy.py:254 | D | Symbolic replay changes the rule it is certifying | nondegeneracy certificate | symbolic/ordinary equivalence | ? |
| crossover.py:385 | D | \(P,q,Pq\) lie outside the permitted coverage family | coverage bound | restricted crossover law | V(other coverage ray) |
| lipschitz_growth.py:173 | _NotDerived | Block bound is not affine in stream magnitude | depth Lipschitz growth | nonlinear bound composition | V(multiplicative stream path) |
| lipschitz_growth.py:217 | D | Number of blocks shrinks along the ray | depth Lipschitz growth | depth-product domain | V(shrinking depth projection) |
| lipschitz_growth.py:228 | open | No one uniform affine block factor is available across paths | depth Lipschitz growth | nonuniform product of block bounds | V(nonuniform blocks) |
| lipschitz_growth.py:232 | open | Blocks contract and contraction decay is not derived | depth Lipschitz decay | contractive depth asymptotics | V(contractive stack) |
| lipschitz_growth.py:252 | _NotDerived | Block changes stream norm/bound representation | depth Lipschitz growth | transport between norms | V(multi-stream block) |
| lipschitz_growth.py:258 | _NotDerived | Affine coefficient depends on incoming magnitude | depth Lipschitz growth | state-dependent product bound | V(gated stack) |
| rescaling.py:193 | NoPlacement | Too many held-use combinations | gauge placement search | finite case budget | V(many tied uses) |
| rescaling.py:214 | NoPlacement | Freed graph has unbounded scale/placement tradeoff | placement | unidentifiable gauge | V(unconstrained tied placement) |
| rescaling.py:216 | NoPlacement | Freed graph derivation refuses | placement | upstream derivation failure | ? |
| rescaling.py:236 | NoPlacement | Placement changes structural derivation regime | exact placement | gauge equivalence conditions | V(move fixed multiplier) |
| rescaling.py:242 | NoPlacement | Multiplier moves inside an op with no output-factor rule | exact placement | internal multiplier transport | V(move multiplier inside attention/gate) |
| rescaling.py:249 | NoPlacement | Zero/frozen status changes across placements | exact placement | incompatible structural regimes | V(move fixed multiplier) |
| rescaling.py:252 | NoPlacement | Init and update do not shift by one monomial | exact placement | gauge cannot reconcile scales | V(move fixed multiplier) |
| rescaling.py:257 | NoPlacement | A coefficient does not transform with the scale | exact placement | optimizer gauge invariance | V(move fixed multiplier) |
| rescaling.py:291 | NoPlacement | Loss rescaling cannot span differences | exact placement | gauge span obstruction | V(move fixed multiplier) |

The following guards are also part of the extraction. `NI` denotes `NotImplementedError`. For the abstract interfaces the reach is **no**, because shipped implementations provide the required member. Symbolic-beta refusals are local inputs to the schedule and atlas diagnostics.

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| calculus.py:96 | NI | Abstract optimizer has no transform selector | transform | interface implementation | N |
| calculus.py:106 | NI | No base-rank resolver | transform | interface implementation | N |
| calculus.py:110 | NI | No branch-specific settings | transform | interface implementation | N |
| calculus.py:115 | NI | No rank-one probe variant | transform | interface implementation | N |
| calculus.py:119 | NI | No update structure | update | interface implementation | N |
| calculus.py:132 | NI | No gradient/damping powers | schedule | interface implementation | N |
| calculus.py:220 | NI | No optimizer-level below-damping selection | damped step | interface implementation | V(custom optimizer) |
| calculus.py:266 | NI | No lr rule implementation | lr | interface implementation | N |
| calculus.py:600 | NI | Transform lacks grade record | step/schedule | interface implementation | V(custom transform) |
| calculus.py:651 | NI | Transform lacks name | descriptor | interface implementation | N |
| calculus.py:654 | NI | Transform lacks entry order | update/lr | interface implementation | N |
| calculus.py:661 | NI | Transform lacks below-damping order | damped step | interface implementation | V(custom transform) |
| calculus.py:665 | NI | Transform lacks vector variant | vector update | interface implementation | V(custom transform) |
| calculus.py:740 | NI | Unit-ball filtered gradient is unimplemented | tangent/filtered step | interface implementation | V(custom unit-ball transform) |
| parameterization.py:39 | NI | Abstract gauge has no multiplier | init/multiplier | interface implementation | N |
| grades.py:83 | NI | Abstract expression has no grades | update grade | interface implementation | N |
| grades.py:86 | NI | Abstract expression has no terms | update grade | interface implementation | N |
| grades.py:94 | GradeError | Requested damping term absent | damped grade | inconsistent expression | N |
| grades.py:101 | GradeError | Requested node absent | grade | inconsistent expression | N |
| grades.py:115 | NI | Abstract expression has no substitution rule | grade | interface implementation | N |
| grades.py:130 | GradeError | Output terms have different grades | homogeneous grade | nonhomogeneous step | V(composite transform) |
| symbolic_betas.py:59 | NotEvaluated | Gap power exceeds degree cap | symbolic filter | bounded representation | V(high-degree custom filter) |
| symbolic_betas.py:189 | ZeroGap | Divisor is identically zero | symbolic filter | singular filter | V(degenerate custom filter) |
| symbolic_betas.py:197 | NotRational | Power is outside supported rational function field | symbolic filter | nonrational beta dependence | V(custom filter) |
| symbolic_betas.py:200 | ZeroGap | Negative power of identically zero gap | symbolic filter | singular filter | V(degenerate custom filter) |
| symbolic_betas.py:218 | NotRational | Filter branches on symbolic beta truth | symbolic filter | piecewise beta law | V(custom filter) |
| symbolic_betas.py:221 | NotRational | Filter converts symbolic beta to float | symbolic filter | numeric-only beta law | V(custom filter) |
| symbolic_betas.py:228 | NotRational | Unsupported NumPy ufunc acts on gap function | symbolic filter | nonrational/unmodeled beta law | V(custom filter) |
| symbolic_betas.py:232 | NotRational | Unsupported NumPy function acts on gap function | symbolic filter | nonrational/unmodeled beta law | V(custom filter) |
| symbolic_betas.py:238 | NotRational | Unsupported NumPy operation hits symbolic fallback | symbolic filter | nonrational/unmodeled beta law | V(custom filter) |
| symbolic_betas.py:293 | VanishingLead | Leading polynomial vanishes at base betas | symbolic filter order | special-base cancellation | V(signed filter with cancelling base) |

## Execution and measurement refusals

`E` means an execution/probe output. These entry points are separate from printing the P156/P157 tables. An `N` condition here requires a malformed or unexecutable build, a nonstock optimizer, or a probe that the saved renders do not call. Cases with useful model variations are identified explicitly.

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| torch_optim.py:66 | M | Selected transform declares no executor | optimizer step | execution coverage | V(custom optimizer) |
| torch_optim.py:124 | M | A supplied group contains an unexecutable transform | optimizer step | execution coverage | V(custom optimizer) |
| torch_optim.py:148 | M | Tangent group's transform has no unit ball | optimizer step | tangent LMO | V(custom tangent optimizer) |
| torch_optim.py:167 | M | Stiefel initialization is zero | optimizer state | undefined manifold normalization | V(zero-init Stiefel) |
| torch_optim.py:231 | M | Gradient has sparse storage | optimizer step | sparse execution | V(sparse embedding gradients) |
| torch_ops.py:420 | M | Input-axis extents cannot be evaluated by one traced expression | E | runtime axis law | V(dynamic-position execution) |
| torch_ops.py:461 | M | Declared one-hot input is not one-hot | E | input encoding discrepancy | N(valid token encoding) |
| torch_model.py:327 | D | Init predictor has an unpredicted op | predicted RMS | init moment bridge | V(RMS request), ? at specific op |
| torch_model.py:332 | D | Init moment requires an unresolved own-row component | predicted RMS | shared-parameter self-correlation | V(tied head) |
| torch_model.py:452 | D | Trainable parameter lacks an executable rule | E | upstream omitted group | ? |
| torch_model.py:87 | MissingBaseDepth | Stack has no supplied base depth | E | missing base declaration | V(incomplete depth specification) |
| calculus.py:726 | M | Transform has no executable state | E | execution coverage | V(custom optimizer) |
| calculus.py:771 | M | Transform lacks its torch step | E | execution coverage | V(custom optimizer) |
| calculus.py:780 | M | Transform lacks executed state/response implementation | E | execution coverage | V(custom optimizer) |
| calculus.py:805 | M | A wrapper's inner transform is unexecutable | E | execution coverage | V(custom optimizer wrapper) |
| relative.py:143 | M | Relative first step sees zero weight scale | E | zero reference RMS | V(relative optimizer on zero group) |
| tangent.py:52 | M | \(W^\top W\) fails conditioning test | tangent step | nonregular Stiefel point | V(ill-conditioned constrained build) |
| tangent.py:63 | M | A per-vector sphere has a zero vector | tangent step | undefined tangent at zero | V(zero-init per-row sphere) |
| tangent.py:127 | M | Tangent optimizer fails requested dual gap | tangent step | certified numerical convergence | V(tangent optimizer) |
| dual.py:155 | D | No steepest-descent rule for the parameter | update/lr | undeclared use norm | V(norm-dual optimizer) |
| dual.py:158 | D | Required norm descriptor carries refusal | update/lr | undeclared use norm | V(norm-dual optimizer) |
| dual.py:231 | D | Tangent step on intersection of use balls | update/lr | tangent LMO for intersection | V(tied norm-dual optimizer) |
| dual.py:235 | D | Max of use norms has no governing use for tangent step | update/lr | joint tangent oracle | V(tied norm-dual optimizer) |
| dual.py:238 | D | Governing use reads only a slice | update/lr | mixed slice tangent geometry | V(tied sliced parameter) |
| dual.py:266 | D | Convex solve needs a law outside supported matrix dimensions/regime | update/lr | joint norm LMO | V(norm-dual optimizer) |
| dual.py:270 | D | Parts are governed by different norm types | update/lr | mixed norm geometry | V(shared weight across unlike uses) |
| max_norm.py:87 | D | No governing use dominates sibling use norms | update/lr | joint norm LMO | V(norm-dual shared parameters) |
| max_norm.py:129 | M | Rescaled governing-use update cannot implement requested constraint | executable max-norm step | coupled norm oracle | V(norm-dual shared parameters) |
| max_norm.py:227 | M | Max-norm solver misses dual gap | executable max-norm step | certified numerical convergence | V(norm-dual shared parameters) |
| overdrive.py:37 | D | Observed op use matches none in recorded norm geometry | overdrive check | use-to-norm correspondence | V(custom shared use) |
| score_clip.py:83 | D | No parameter controls the score component | clipping prescription | unidentifiable score factor | V(score clipping) |
| score_clip.py:91 | D | Score components overlap in parameter | clipping prescription | coupled score scaling | V(score clipping tied queries/keys) |
| score_clip.py:107 | D | Only one score operand has contracted feature concatenation | clipping prescription | component correspondence | V(concatenated score clipping) |
| score_clip.py:110 | D | Contracted concat axes differ | clipping prescription | component correspondence | V(concatenated score clipping) |
| score_clip.py:112 | D | Operand components cannot be paired | clipping prescription | component correspondence | V(concatenated score clipping) |
| score_clip.py:116 | D | Paired concat block shapes differ | clipping prescription | component correspondence | V(concatenated score clipping) |
| bounds.py:56 | D | Same field has both bound directions | bound merge | unsupported two-sided representation | V(combined bounds) |
| bounds.py:59 | D | Same field has competing declarations | bound merge | ambiguous bound ownership | N(valid declarations) |
| bounds.py:143 | M | Executed rank-one prerequisite raises | rank-one lift | prerequisite execution | V(rank-one first-step request) |
| bounds.py:145 | M | Executed rank-one prerequisite absent | rank-one lift | prerequisite evidence | V(rank-one first-step request) |
| bounds.py:153 | M | Primitive lacks a single outer-product certificate | rank-one lift | gradient rank law | V(rank-one first-step request on nonmatrix use) |
| bounds.py:188 | M | Constrained step has no transform-derived first-step lift | rank-one lift | constraint projection law | V(constrained rank-one step) |
| bounds.py:195 | M | lr was not derived | rank-one lift | upstream lr refusal | V(fixed-memory open schedule) |
| bounds.py:201 | M | Required damping regime unresolved | rank-one lift | damping law | V(damped rank-one step) |
| bounds.py:203 | M | Rank-one step switches to or from sign structure | rank-one lift | sign action on input law | V(sign rank-one step) |
| bounds.py:206 | M | Coupled L2 adds potentially full-rank weight to gradient | rank-one lift | additive rank dynamics | V(coupled L2) |
| bounds.py:244 | M | Upstream gain shifts disagree in direction | rank-one lift | competing gain regimes | V(rank-one request on mixed branches) |
| probes.py:30 | M | Probe statistic is nonfinite | E | undefined diagnostic | ? |
| probes.py:64 | M | Stacked state lacks explicit optimizer metric | noise metric | per-member quadratic metric | V(V4.1 stacked expert probe) |
| probes.py:96 | M | Muon update is not a fixed quadratic metric | \(B_\text{noise}\) | nonquadratic optimizer response | V(Moonlight or V4.1 Muon probe) |
| probes.py:106 | M | Selected update is not a fixed diagonal metric | \(B_\text{noise}\) | nonquadratic optimizer response | V(non-diagonal optimizer probe) |
| probes.py:114 | M | No inferred metric for optimizer | \(B_\text{noise}\) | undeclared optimizer metric | V(custom optimizer probe) |
| probes.py:502 | M | Gradient diagonal energy is zero | \(P_\text{eff}\) | undefined normalization | V(zero-gradient group) |
| probes.py:574 | M | Response state has zero input/update energy | optimizer-response probe | undefined normalization | V(gated or zero-gradient group) |
| probes.py:596 | M | Effective positions statistic is NaN | tested-use count | undefined diagnostic | ? |
| probes.py:606 | M | Predicted tested-use scale is zero | action diagnostic | undefined normalization | V(degenerate read) |
| probes.py:622 | M | Attention row has no mass | effective keys | empty attention support | V(fully masked row) |
| probes.py:631 | M | Signal energy is zero | participation ratio | undefined normalization | V(zero gradient) |
| probes.py:662 | M | Fewer than two nonzero rotated energies | spectral decay | insufficient spectral support | V(rank-one gradient) |
| probes.py:694 | M | All position gradients are zero | position correlation | undefined normalization | V(zero-gradient group) |
| validate.py:416 | M | Measured quantity is outside finite nonnegative domain | E | invalid diagnostic value | ? |
| validate.py:463 | M | Loss has unsupported number of feature dims | reference loss | multiclass axis semantics | V(custom loss layout) |
| validate.py:481 | M | Loss input has unsupported feature dims | reference loss | multiclass axis semantics | V(custom loss layout) |
| validate.py:502 | M | Target construction sees unsupported feature dims | reference targets | multiclass axis semantics | V(custom loss layout) |
| validate.py:521 | M | Loss inputs have unequal position counts | measured mean loss | mixed-position reduction | V(auxiliary indexer loss) |
| validate.py:594 | _Uncounted | A needed executed use count cannot be read | use-count check | executed count instrumentation | ? |
| validate.py:648 | M | Routed rank depends on member exposure the generic measurement cannot verify | use-count check | routed marginal occupancy | V(V4.1 rank verification) |
| validate.py:678 | M | Executed input records are incomplete | use-count check | execution observation | ? |
| validate.py:680 | M | Number of records differs from executions | use-count check | execution observation | ? |
| validate.py:706 | M | Outer-product count has no declared execution rule | use-count check | primitive use-count law | V(custom param use) |
| validate.py:712 | M | Executed per-use records are incomplete | use-count check | execution observation | ? |
| validate.py:718 | M | Executed feature slots cannot be counted | use-count check | physical feature lineage | V(noncanonical layout) |
| validate.py:721 | M | Executed counts disagree | use-count check | heterogeneous use counts | V(unequal occurrences) |
| validate.py:813 | M | Coincident depth uses reduce first-step actual outer products | first-step use-count check | tied-depth initial symmetry | V(depth-tied Llama) |
| validate.py:1005 | M | Seed RMS is nonfinite or negative | measured slope | invalid RMS | ? |
| validate.py:1014 | M | Seed RMS is zero | log slope | log of zero | V(exact-zero group) |
| validate.py:1087 | M | No traced batch/position roles for loss rank | measured mean loss | physical axis lineage | V(custom pairwise loss) |
| validate.py:1092 | M | Loss outputs disagree on batch/position counts | measured mean loss | mixed-position reduction | V(auxiliary indexer loss) |
| validate.py:1110 | M | Stack has no observed entering floating stream | stream measurements | execution observation | V(custom stack) |
| validate.py:1192 | M | Module return is outside tensor sequence contract | measured outputs | return representation | V(custom return type) |
| validate.py:1234 | M | Blocks differ in observed op sequences or node counts | depth measurements | structural repetition | V(heterogeneous unsegmented stack) |
| validate.py:1255 | M | Reference path does not emit requested role | role measurement | execution observation | ? |
| validate.py:1259 | M | Named FX outputs are not floating tensors | role measurement | execution observation | ? |
| validate.py:1271 | M | Quantity has no FX node | role measurement | execution observation | ? |
| validate.py:1273 | M | Traced node does not exist at base execution | role measurement | execution observation | ? |
| validate.py:1465 | M | Module measurement lacks requested outputs | conformance | execution observation | ? |
| validate.py:2025 | FloatingPointError | Init row moment is nonfinite | row-moment probe | outside finite moment domain | ? |
| validate.py:2292 | NI | Bounded-radial op declares an execution form the check cannot read | radial-share check | measurement implementation | V(custom normalization) |
| validate.py:2682 | M | Generated input has multiple position axes | drawn probe | multi-axis input law | N(single token axis) |
| validate.py:2824 | M | Probe feature matrix is nonfinite | spectral probe | finite covariance domain | ? |
| validate.py:2886 | M | Loss gradient norm is zero | aligned first-step change | undefined alignment | V(zero-gradient objective) |
| liveness.py:192 | Unexecuted | Graph cannot execute at requested sizes | size-domain check | executable shape family | V(target violating shape relation) |
| liveness.py:351 | Unexecuted | Ops require incompatible fixed extents | size-domain check | incompatible shape constraints | V(target violating shape relation) |
| liveness.py:355 | Unexecuted | Derived extents cycle indefinitely | size-domain check | shape-constraint fixed point | V(custom layout cycle) |

## Frontend refusals

Each numbered row in the next table is `frontend.py:<line>`. `N` here means the cited releases traced successfully, so this terminal graph-acceptance guard did not fire. This includes requirements that the saved traces passed by construction, such as valid layouts, repeated stacks, and executable attention masks. `P` in the output column means the optional \(P_\text{eff}\) probe. `GC` means the graph-equals-module check and therefore graph acceptance. `I` is the traced initialization mapping. The root column names the unsupported trace, law, or evidence even where the guard is checking invalid input.

| frontend.py:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| 185 | F | Attention operand lacks position axis | G | attention axis lineage | N |
| 212 | F | Fixed keys and varying runtime queries lack key-count relation | G | rectangular attention count law | N |
| 224 | F | Query/key extents differ without supported relation | G | rectangular attention count law | N |
| 477 | F | GQA key/value head counts disagree | G | valid head grouping | N |
| 480 | F | GQA query heads are indivisible by key heads | G | valid head grouping | N |
| 525 | F | Recorded operation execution fails | G | executable trace | N |
| 750 | F | Stored parameter shape does not factor into traced axes | I | parameter storage lineage | N |
| 762 | F | Parameter shape mapping remains ambiguous across builds | I | parameter storage lineage | N |
| 809 | F | Forward never reads a non-frozen-zero parameter | G | observable parameter use | N |
| 938 | F | Growing fan-in requires incompatible init under imposed shared placement | I | tied-use scaling | N |
| 952 | F | Pretrained parameter has nonunit multiplier | I | checkpoint gauge | N |
| 954 | F | Value-changing parameter map has nonunit multiplier | I | multiplier through parameter map | N |
| 956 | F | Norm-ball parameter has nonunit multiplier | I | constrained gauge | N |
| 1119 | F | Module uses unsupported torch parametrizations | G | parameter map semantics | N |
| 1129 | F | Depth stack base has more than one block | G | structural depth representation | N |
| 1131 | F | One stack grows on two axes | G | coupled structural depth | N |
| 1158 | F | Padding is not integer literal/extent | G | padding extent semantics | N |
| 1187 | F | Stack has no parameterized siblings | G | structural depth evidence | N |
| 1217 | F | Declared family names something other than a buffer | G | buffer declaration | N |
| 1245 | F | Parameter membership changes across builds | G | stable parameter identity | N |
| 1281 | F | Use lacks joint-gradient probe rule | P | per-use gradient law | V(P probe on undeclared use) |
| 1284 | F | Probe lacks traced activation reader | P | executed use observation | V(P probe on undeclared use) |
| 1296 | F | Probe loss is not one differentiable scalar | P | probe objective declaration | N |
| 1309 | F | Probe cannot identify one shared parameter | P | parameter correspondence | V(P probe on tied uses) |
| 1317 | F | Activation or output gradient is absent | P | executed use observation | V(P probe on inactive use) |
| 1321 | F | One-hot probe lacks lookup rule | P | lookup gradient law | V(P probe on custom lookup) |
| 1336 | F | Joint-gradient probe rule raises | P | originating probe refusal | ? |
| 1338 | F | Parameter gradient absent | P | observable gradient | V(P probe on inactive use) |
| 1342 | F | Reconstructed joint gradient shape differs | P | storage/use gradient mapping | ? |
| 1348 | F | Joint use-gradient values disagree with autograd | P | equivalent per-use VJP | ? |
| 1362 | F | Probe diagnostic is nonfinite | P | finite diagnostic domain | ? |
| 1365 | F | Gradient diagonal energy is nonpositive | P | undefined normalization | V(P probe on zero-gradient group) |
| 1401 | F | Stack parameter belongs to unmapped member | GC | parameter correspondence across depth | N |
| 1417 | F | Concrete stack executes no parameterized member | GC | structural depth evidence | N |
| 1441 | F | No module parameter maps to graph parameter | GC | parameter correspondence | N |
| 1445 | F | Alias parameter values disagree | GC | shared storage/value equivalence | N |
| 1450 | F | Parameter shape differs between module and graph | GC | storage shape equivalence | N |
| 1468 | F | A required layer buffer has no correspondence | GC | buffer correspondence | N |
| 1471 | F | Buffer alias values disagree | GC | buffer value equivalence | N |
| 1522 | F | Engine reference op fails to execute | GC | executable IR | N |
| 1541 | F | User module fails in float64 | GC | reference execution | N |
| 1548 | F | Module and engine return different numbers of outputs | GC | output correspondence | N |
| 1583 | F | Module gradient-of-gradient execution fails | GC | reference differentiation | N |
| 1599 | F | Input gradients disagree | GC | backward equivalence | N |
| 1636 | F | Mapped parameter gradient shape disagrees | GC | backward storage equivalence | N |
| 1651 | F | Parameter gradient values disagree | GC | backward equivalence | N |
| 1668 | F | Parameter gradient comparison exceeds tolerance | GC | backward equivalence | N |
| 1734 | F | Cannot copy module for float64 | GC | reference execution | N |
| 1737 | F | Parameter dtype cannot convert to float64 | GC | reference dtype | N |
| 1740 | F | Buffer dtype cannot convert to float64 | GC | reference dtype | N |
| 1743 | F | Input dtype cannot convert to float64 | GC | reference dtype | N |
| 1750 | F | Input count differs from traced placeholders | GC | input correspondence | N |
| 1796 | F | Reference value comparison differs | GC | forward/value equivalence | N |
| 1892 | _UntracedForward | FX lacks module rule and cannot trace module internals | G unless export recovers | executable trace | N as terminal, fallback use ? |
| 1913 | F | Torch lacks per-axis export setting | G | dynamic export capability | N |
| 1922 | F | Export reveals unsupported branch | G | size-dependent topology | N |
| 1925 | F | Dynamo/export trace fails | G | executable trace | N |
| 1965 | F | Export graph cannot be reconstructed | G | reconstruction semantics | N |
| 2018 | F | Scaling pair admits no integral geometric third build | G | exact extent family | N |
| 2059 | F | Activation options select no registered primitive | G | activation coverage | N |
| 2063 | F | Activation configuration fails primitive guard | G | activation theorem domain | N |
| 2409 | F | Growing trig-table pattern fails RoPE recognition | G | rotary table family | N |
| 2430 | F | Parameter map does not return tensor | G | parameter map semantics | N |
| 2435 | F | Parameter map fails structural classification | G | parameter map semantics | N |
| 2456 | F | Copying map on parameter lacks supported alias semantics | G | parameter map semantics | N |
| 2464 | F | Parameter map is outside permitted operations | G | parameter map semantics | N |
| 2467 | F | Value-changing map is outside supported parameter rules | G | parameter map semantics | N |
| 2470 | F | Mapped storage cannot be traced as an allowed parameter | G | parameter map semantics | N |
| 2476 | F | Map's trace does not preserve supported state | G | parameter map semantics | N |
| 2485 | F | Parameter-map execution checks fail for a trace build | G | parameter map equivalence | N |
| 2491 | F | Parameter-map classification differs across builds | G | invariant parameter map | N |
| 2500 | F | Parameter map fails supported numeric/shape contract | G | parameter map equivalence | N |
| 2504 | F | Value-changing map fails supported init contract | I | mapped parameter init | N |
| 2546 | F | FX node type for parameter operation is unsupported | G | parameter map semantics | N |
| 2565 | F | Parameter operation cannot be replayed through supported map | G | parameter map semantics | N |
| 2624 | F | A depth stack nests within another stack's block | G | nested structural depth | N |
| 2631 | F | Named stack has no module | G | stack correspondence | N |
| 2634 | F | Repeated stack base is not one block | G | structural depth representation | N |
| 2647 | F | A larger build lacks base parameters | G | invariant topology | N |
| 2654 | F | New parameter is outside a repeated base block | G | invariant topology | N |
| 2671 | F | New depth block pairs with unsupported base inventory | G | block correspondence | N |
| 2674 | F | Added block executes a different op sequence | G | structural repetition | N |
| 2679 | F | Module combines multiple stacks ambiguously | G | stack identification | N |
| 2688 | F | Added block differs from its structural reference | G | structural repetition | N |
| 2691 | F | Same block signature has an ambiguous base correspondence | G | stack identification | N |
| 2703 | F | Stack parameter shared outside repeating region | G | cross-stack tying | N |
| 2705 | F | Parameter shared between traced repeated blocks | G | depth-tied tracing | N |
| 2720 | F | Sequential connection check cannot execute | G | reference execution | N |
| 2724 | F | Blocks do not execute once in sequence | G | structural depth topology | N |
| 2728 | F | Repeated blocks have nonsequential connections | G | structural depth topology | N |
| 2741 | F | Deeper graph wiring/return differs from repeated stream | G | structural depth topology | N |
| 2753 | F | Block executed-graph comparison fails | G | reference execution | N |
| 2815 | F | Required permutation argument absent | G | permutation declaration | N |
| 2819 | F | Permutation axis is noninteger | G | permutation declaration | N |
| 2821 | F | Permutation axis outside rank | G | permutation domain | N |
| 2836 | F | Permute dims not integer sequence | G | permutation declaration | N |
| 2839 | F | Permute dims not a bijection | G | permutation domain | N |
| 2853 | F | Movedim source/destination axes not integer lists | G | permutation declaration | N |
| 2857 | F | Source/destination lengths differ | G | permutation domain | N |
| 2859 | F | Movedim axes repeat | G | permutation domain | N |
| 2864 | F | Unrecognized permutation op | G | permutation coverage | N |
| 2920 | F | Quantity vanishes or changes sign between builds | G | nonzero power-law tracing | N |
| 2925 | F | Two-build quantity cannot be read as allowed power law | G | exponent inference | N |
| 2935 | F | Third build disagrees with inferred power law | G | exponent inference | N |
| 3125 | F | Required literals differ across builds | G | size-dependent options | N |
| 3130 | F | Runtime position expression outside selector grammar | G | runtime extent algebra | N |
| 3135 | F | Expression combines feature and runtime extents | G | coupled runtime extent algebra | N |
| 3140 | F | Runtime extent function differs across builds | G | invariant extent algebra | N |
| 3146 | F | An op would freeze an unresolved runtime position extent | G | runtime extent algebra | N |
| 3195 | F | Declared stack has no residual add | G | stream identification | N |
| 3205 | F | A node executes before its stack stream input | G | stream ordering | N |
| 3243 | F | Learned gain has some zero init entries | G | per-entry gain support and onset | V(zero a subset of norm gains) |
| 3252 | F | Another seed changes base build | G | reproducible topology | N |
| 3263 | F | Primitive cannot read the parameter map | G | parameter map lowering | N |
| 3282 | F | Parameter rank changes across builds | G | invariant storage lineage | N |
| 3289 | F | Scalar parameter storage shape changes | G | invariant scalar storage | N |
| 3292 | F | Scalar parameter has unsupported stored shape | G | scalar storage semantics | N |
| 3299 | F | Builds trace different graphs | G | invariant topology | N |
| 3302 | F | Corresponding nodes differ across builds | G | invariant topology | N |
| 3316 | F | Node reads a value after unsupported alias mutation | G | alias/state semantics | N |
| 3321 | F | Operation mutates graph input in place | G | alias/state semantics | N |
| 3434 | F | Different uses roll token IDs differently | G | joint token position lineage | N |
| 3438 | F | Node lowering raises a caught error | G | originating lowering refusal | ? |
| 3452 | F | RoPE frequencies are not a module buffer | G | rotary buffer family | N |
| 3455 | F | Rotary buffer is not one entry per pair | G | rotary coordinate correspondence | N |
| 3467 | F | Buffer family absent or inconsistent across builds | G | buffer family declaration | N |
| 3478 | F | Feature axes mismatch buffer family | G | buffer axis law | N |
| 3486 | F | Buffer family cannot sample executed op | G | buffer family execution | N |
| 3493 | F | Executed buffer differs from declared family | G | buffer law verification | N |
| 3540 | F | Transposed convolution requested | G | transposed-convolution scaling | N |
| 3564 | F | Op cannot handle non-token physical layout | G | physical-layout lowering | N |
| 3573 | F | Another noncanonical-layout lowering path lacks support | G | physical-layout lowering | N |
| 3595 | F | Module outputs are not tensors | G | output contract | N |
| 3630 | F | Gathered parameter table leaves score-bias use | G | gathered-table use law | N |
| 3643 | F | Integer/sample-scalar feature map leaves allowed use | G | deterministic feature-map law | N |
| 3651 | F | Fixed table selection depends on batch extent | G | independence of examples | N |
| 3669 | F | Fixed index table reads parameter through view | G | lookup storage lineage | N |
| 3675 | F | Fixed index table selects nonparameter table in parameter path | G | lookup operand law | N |
| 3682 | F | Arithmetic combines parameter values directly | G | joint parameter map | N |
| 3722 | F | Selector bound has unsupported form | G | parameter selector algebra | N |
| 3732 | F | Parameter size selector lacks one integer axis | G | parameter selector algebra | N |
| 3738 | F | Parameter selector has unsupported integer lineage | G | parameter selector algebra | N |
| 3761 | F | Unsupported item in parameter index | G | parameter selector algebra | N |
| 3769 | F | Parameter view selectors differ by scaling axis | G | scale-aware parameter selection | N |
| 3790 | F | Evaluated selector is scaling-axis-dependent | G | scale-aware parameter selection | N |
| 3821 | F | Parameter permutation depends on scaling axis | G | invariant parameter orientation | N |
| 3840 | F | Parameter view axis lineage differs across builds | G | invariant parameter lineage | N |
| 3852 | F | Reshape cannot express scaling-aware matrix axes | G | executable parameter view | N |
| 3868 | F | Parameter map cannot be composed with preceding view | G | parameter map composition | N |
| 3871 | F | Operation changes parameter structure | G | parameter structural map | N |
| 3875 | F | Value-changing map lacks supported use conditions | G | parameter map/init law | N |
| 3906 | F | Deterministic feature map has unsupported batch/feature shape | G | input feature-map axes | N |
| 3919 | F | Deterministic feature map is zero on traced draw | G | nonzero base moment evidence | N |
| 3922 | F | Feature-map RMS varies along scaling axis | G | deterministic input moment law | N |
| 3983 | F | Deterministic map fails replay on base data | G | input feature-map execution | N |
| 3997 | F | Cast rounds a runtime-selected fixed table | G | table dtype/range law | N |
| 4005 | F | Runtime-selected table operation has keyword options | G | table view algebra | N |
| 4016 | F | Runtime-selected table enters unsupported op | G | table view algebra | N |
| 4026 | F | Runtime selector reads an input-computed table | G | data-dependent table law | N |
| 4034 | F | Runtime-selected fixed table grows with a scaling axis | G | growing table law | N |
| 4072 | F | Runtime table selection differs across builds | G | invariant selector algebra | N |
| 4095 | F | Table selector outside extent grammar | G | runtime extent algebra | N |
| 4100 | F | Input layout absent | G | input axis declaration | N |
| 4102 | F | Layout rank disagrees with input rank | G | input axis declaration | N |
| 4106 | F | Layout contains unknown axis letters | G | input axis declaration | N |
| 4136 | F | Module type has no lowering rule | G | primitive coverage | N |
| 4139 | F | Module consumes gathered table outside score bias | G | gathered-table use law | N |
| 4143 | F | Module consumes feature map beyond supported use | G | deterministic feature-map law | N |
| 4154 | F | Embedding options vary with scale | G | invariant lookup semantics | N |
| 4156 | F | Embedding combines sparse updates and frequency scaling | G | sparse lookup backward | V(sparse frequency-scaled embedding) |
| 4182 | F | Linear module acts over a position axis | G | position mixing law | N |
| 4184 | F | Linear input has several uncombined feature axes | G | multi-axis contraction | N |
| 4199 | F | Unfold configuration differs across builds | G | invariant spatial map | N |
| 4206 | F | Convolution axis roles do not match rank | G | spatial axis lineage | N |
| 4208 | F | Convolution changes grouped status across builds | G | invariant convolution semantics | N |
| 4212 | F | Convolution option differs across builds | G | invariant spatial map | N |
| 4260 | F | Same-padded convolution has nonunit stride | G | spatial extent law | N |
| 4288 | F | Batch statistics used only at some builds | G | invariant norm regime | N |
| 4292 | F | Batch norm channel is not its single feature axis | G | norm axis lineage | N |
| 4304 | F | Normalized trailing axis count changes | G | invariant norm axes | N |
| 4306 | F | Trailing normalized axes include nonfeatures | G | cross-role normalization law | N |
| 4312 | F | Norm eps differs across builds | G | scaling eps in frontend | N |
| 4315 | F | RMS of running inverse deviation scales | G | trained buffer moment law | N |
| 4374 | F | Softmax selects axis implicitly from rank | G | explicit axis declaration | N |
| 4377 | F | Softmax reduces flattened batch and positions | G | coupled-example softmax | N |
| 4380 | F | Fixed additive score table precedes softmax | G | additive score bias/mask law | N |
| 4385 | F | Softmax reduces batch | G | coupled-example softmax | N |
| 4389 | F | Query/key layout cannot execute | G | attention physical lineage | N |
| 4404 | F | Group-norm groups or eps change with build | G | invariant norm configuration | N |
| 4407 | F | Group norm lacks batch/channel/position layout | G | norm axis lineage | N |
| 4410 | F | Group norm gets a fixed gain or bias | G | fixed affine norm lowering | N |
| 4447 | F | Sliding window uses a different fixed key extent | G | rectangular mask count | N |
| 4482 | F | Mask computed from activations | G | data-dependent visibility law | V(activation-dependent masking) |
| 4489 | F | Fixed mask has unsupported rank | G | attention mask shape | N |
| 4491 | F | Mask is not broadcastable to scores | G | attention mask shape | N |
| 4499 | F | Finite additive attention bias has no fixed-table treatment | G | additive score bias law | N |
| 4501 | F | Additive mask has entries outside 0 and −∞ | G | mask vs score semantics | N |
| 4503 | F | Mask is neither boolean nor floating | G | mask encoding | N |
| 4507 | F | Visibility varies across batches/heads | G | heterogeneous visibility law | V(per-example padding mask) |
| 4514 | F | Query row has no visible key | G | empty softmax support | V(fully masked query) |
| 4529 | F | Fixed mask lacks visible-key scaling law | G | declared visibility count | V(irregular growing mask) |
| 4533 | F | Mask kind changes across builds | G | invariant mask semantics | N |
| 4575 | F | Runtime mask recognizer supplies a refusal | G | runtime visibility law | V(custom runtime mask) |
| 4580 | F | Causal attention has zero keys in some build | G | nonempty support | N |
| 4585 | F | MultiheadAttention lacks a q/k/v operand | G | attention input contract | N |
| 4590 | F | Averaged MultiheadAttention weights need unsupported read | G | head-averaged weight output | V(request averaged weights) |
| 4593 | F | Padding mask gives sequences differing visibility | G | heterogeneous visibility law | V(per-example padding mask) |
| 4599 | F | Appended key and value biases not both provided | G | attention option contract | N |
| 4601 | F | Explicit/causal mask accompanies appended key/value | G | appended-key mask semantics | V(appended KV with mask) |
| 4607 | F | Physical layouts disagree with `batch_first` | G | attention axis declaration | N |
| 4620 | F | Causal and explicit masks conflict in module lowering | G | mask composition | N |
| 4626 | F | Packed q/k/v projections have unequal features | G | packed projection layout | N |
| 4725 | F | Derived placement requested on untied weight | I | tied-use gauge | V(untied model with tied-only placement) |
| 4751 | F | Parameter view loses matrix axes | G | parameter axis lineage | N |
| 4766 | F | Viewed linear storage is not rank two | G | parameter axis lineage | N |
| 4772 | F | Mapped linear weight is not a matrix | G | matrix storage law | N |
| 4775 | F | Linear weight view cannot preserve matrix axes | G | parameter axis lineage | N |
| 4777 | F | Linear weight view duplicates matrix axis | G | parameter axis lineage | N |
| 4788 | F | Matrix/lookup parameter mapping raises | G | originating geometry refusal | ? |
| 4793 | F | Same lookup storage used with and without `max_norm` | G | mutation of shared parameter | V(mixed max-norm uses) |
| 4812 | F | Tensor indexing targets parameter table of other rank | G | lookup storage law | N |
| 4854 | F | Parameter map used on bias | G | mapped bias law | N |
| 4888 | F | Float tensor cast changes its numerical kind | G | nonidentity cast semantics | V(explicit quantizing cast) |
| 4906 | F | Functional unfold configuration changes by build | G | invariant spatial map | N |
| 4918 | F | Log sees a computed tensor with no lower-tail/domain law | G | logarithmic scale law | V(log-domain activation) |
| 4923 | F | Rsqrt sees unrestricted computed input | G | reciprocal moment law | V(custom normalization expression) |
| 4939 | F | Normalized trailing axis count varies | G | invariant norm axes | N |
| 4941 | F | Normalized trailing axes include nonfeatures | G | cross-role normalization law | N |
| 4946 | F | Functional norm gain is computed | G | data-dependent norm gains | V(gated gain expressed as norm weight) |
| 4957 | F | Functional norm eps varies across builds | G | scaling eps in frontend | N |
| 4966 | F | Fixed norm gain is nonconstant across entries | G | nonuniform fixed gain | N |
| 4969 | F | Fixed norm gain scales with an axis | G | scaling fixed gain | N |
| 4985 | F | Fixed layer-norm bias unsupported | G | fixed affine norm lowering | N |
| 4991 | F | Functional embedding weight is not parameter | G | lookup operand law | N |
| 4998 | F | Functional embedding options change across builds | G | invariant lookup semantics | N |
| 5000 | F | Functional embedding combines sparse and frequency scaling | G | sparse lookup backward | V(sparse frequency-scaled embedding) |
| 5002 | F | Functional `max_norm` mutation cannot be represented | G | parameter mutation semantics | V(functional max-norm lookup) |
| 5019 | F | Functional linear weight is not parameter | G | computed-weight map | N |
| 5021 | F | Functional linear lacks trailing features | G | contraction axis lineage | N |
| 5033 | F | Functional linear bias is not parameter | G | affine operand law | N |
| 5040 | F | Normalization order differs from 2 | G | general-p norm scaling | V(non-L2 normalization) |
| 5044 | F | Functional normalization eps changes across builds | G | scaling eps in frontend | N |
| 5120 | F | ID expansion sizes do not account for source rank | G | ID axis mapping | N |
| 5125 | F | Repeat tiles nonsingleton ID axis | G | ID copy law | N |
| 5140 | F | Expansion would erase a required literal singleton extent | G | ID axis lineage | N |
| 5144 | F | Expansion would erase position extent | G | ID axis lineage | N |
| 5150 | F | Expanded ID axis has unsupported extent expression | G | ID runtime extent law | N |
| 5156 | F | Random mask is handwritten outside registered dropout | G | stochastic mask law | V(handwritten dropout) |
| 5160 | F | Outer-product einsum outside recognized broadcasting | G | outer-product lowering | N |
| 5162 | F | No registered lowering for op | G | primitive coverage | N |
| 5170 | F | Pad literals differ across builds | G | invariant spatial map | N |
| 5173 | F | Pad mode is nonconstant | G | boundary condition law | V(reflect/circular padding) |
| 5188 | F | Evaluated padding value differs across builds | G | invariant spatial map | N |
| 5192 | F | Padding extent literals differ across builds | G | invariant spatial map | N |
| 5201 | F | Nonzero constant entries pad a feature axis | G | mixed feature moment law | N |
| 5206 | F | Feature padding targets nontrailing feature | G | physical feature lineage | N |
| 5213 | F | Feature pad count varies along scaling axis | G | feature pad scaling | N |
| 5218 | F | Feature padding crops values | G | sliced feature law | N |
| 5234 | F | Invalid pad tuple | G | padding argument domain | N |
| 5236 | F | Pad lengths not integer | G | padding extent domain | N |
| 5238 | F | Runtime-sized pad uses nonzero fill | G | runtime added-position law | N |
| 5248 | F | Pad acts on batch axis | G | batch-axis independence | N |
| 5253 | F | Pad produces nonpositive spatial extent | G | nonempty spatial support | N |
| 5257 | F | Crop erases entire source spatial axis | G | nonempty spatial support | N |
| 5260 | F | Dynamic pad acts on axis lacking runtime lineage | G | runtime extent algebra | N |
| 5288 | F | Interpolation arguments vary across builds | G | invariant spatial map | N |
| 5291 | F | Interpolate uses size instead of fixed integer factor | G | interpolation extent law | N |
| 5293 | F | Interpolation mode/options beyond nearest defaults | G | interpolation kernel law | V(other interpolator) |
| 5296 | F | Interpolation layout is not batch-feature-spatial | G | spatial axis lineage | N |
| 5300 | F | Factor not fixed positive integer per spatial axis | G | interpolation extent law | N |
| 5321 | F | Roll configuration varies across builds | G | invariant position map | N |
| 5325 | F | Roll flattens across axes | G | cross-role index semantics | N |
| 5328 | F | Shift count/type is incompatible with axes | G | roll argument domain | N |
| 5334 | F | Roll reads unsupported value kind or ID encoding | G | position-map operand law | N |
| 5343 | F | Rolled value lacks batch axis | G | roll axis lineage | N |
| 5360 | F | Rolled IDs used outside embedding | G | ID position semantics | N |
| 5382 | F | Cumulative operation uses unsupported axis role | G | cumulative reduction law | N |
| 5390 | F | Cumulative dim or dtype varies across builds | G | invariant reduction configuration | N |
| 5393 | F | Cumulative output dtype differs from input | G | nonidentity cast semantics | N |
| 5395 | F | Cumulative operation consumes unsupported kind | G | cumulative reduction law | N |
| 5401 | F | Cumulative primitive rejects its graph representation | G | originating reduction refusal | ? |
| 5407 | F | IDs enter numerical arithmetic as data | G | ID-as-value moment law | V(use IDs as raw features) |
| 5423 | F | Binary operands specified in unsupported keyword form | G | lowering argument semantics | N |
| 5433 | F | `alpha` varies, is zero, or is nonnumeric | G | invariant scalar scale | N |
| 5441 | F | ID integer arithmetic is more than scalar offset | G | ID algebra | N |
| 5475 | F | Added tensors have different features | G | feature-axis alignment | N |
| 5489 | F | Virtual broadcasts have unequal rank | G | broadcast lowering | N |
| 5515 | F | Parameter rank exceeds consumer rank | G | broadcast parameter mapping | N |
| 5520 | F | Parameter varies over batch | G | batch-dependent weights | N |
| 5523 | F | Parameter op materializes unsupported broadcast | G | parameter view semantics | N |
| 5536 | F | Broadcast parameter features cannot represent embedding | G | parameter repeat law | N |
| 5597 | F | Bias varies outside trailing features | G | bias axis lineage | N |
| 5612 | F | Fixed-index lookup uses unsupported padding/norm/frequency option | G | gathered-table update law | N |
| 5624 | F | Arithmetic combines gathered parameter tables | G | joint gathered coefficient law | N |
| 5645 | F | Op on gathered table is not a certified entry copy or fixed fill | G | gathered-table map | N |
| 5650 | F | Second gathered transform fails copy/fill recognition | G | gathered-table map | N |
| 5663 | F | Gathered bias added without query/key axes | G | gathered-score use law | N |
| 5670 | F | Gathered table does not broadcast to score tensor | G | score bias axis mapping | N |
| 5691 | F | Gathered bias varies along batch/features | G | heterogeneous gathered bias law | N |
| 5700 | F | Gathered score bias row count scales | G | growing lookup distribution | N |
| 5702 | F | Gathered score-bias index table differs between builds | G | growing index/degree law | N |
| 5724 | F | Gathered table escapes score-bias lowering | G | gathered-score use law | N |
| 5727 | F | Mask-fill score bias used as ordinary bias | G | mask representation | N |
| 5741 | F | Added constant differs across builds | G | affine scale law | N |
| 5759 | F | Fixed multiplied table shape varies | G | fixed-table extent law | N |
| 5763 | F | Fixed multiplied table values vary | G | fixed-table moment law | N |
| 5799 | F | Fixed table adds physical axes | G | table broadcast lineage | N |
| 5831 | F | Layout lacks required batch/position axis inventory | G | physical axis lineage | N |
| 5841 | F | Broadcast expansion adds axes | G | broadcast lineage | N |
| 5849 | F | Expansion shapes are incompatible | G | broadcast shape domain | N |
| 5851 | F | Expansion acts on unsupported axis role | G | role-dependent broadcast law | N |
| 5883 | F | Feature softmax axis not executed last | G | physical softmax lowering | N |
| 5887 | F | Feature softmax primitive rejects | G | originating softmax refusal | ? |
| 5896 | F | Position reduction count unknown | G | reduction count law | N |
| 5911 | F | Physical layout disagrees with semantic role axes | G | physical axis lineage | N |
| 5917 | F | Integer IDs are requested as ordinary physical tensors | G | ID encoding boundary | N |
| 5949 | F | Fixed table added to unsupported value kind | G | table operand semantics | N |
| 5951 | F | Fixed table has more broadcast axes than consumer | G | table broadcast lineage | N |
| 5954 | F | Fixed added table contains nonfinite entries | G | mask vs finite bias semantics | N |
| 5961 | F | Fixed added table varies along batch | G | independent-example law | N |
| 5984 | F | Added growing table has unsupported source genealogy | G | growing table law | N |
| 5992 | F | Growing added buffer uses unsupported family/view | G | buffer map lineage | N |
| 5999 | F | Growing buffer view is outside accepted representation | G | buffer map lineage | N |
| 6003 | F | Growing buffer's RMS changes across builds | G | buffer moment law | N |
| 6009 | F | Added table grows on unsupported axis role | G | buffer axis law | N |
| 6026 | F | Division includes rounding mode | G | discrete division scaling | N |
| 6040 | F | Traced-zero table is input-dependent | G | structural zero vs data-dependent law | N |
| 6044 | F | Identically zero fixed table not representable in product path | G | zero-support propagation | N |
| 6050 | F | Fixed table divided by computed tensor | G | reciprocal law | N |
| 6052 | F | Fixed divisor table shape varies | G | fixed-table extent law | N |
| 6055 | F | Fixed divisor has zero entries | G | singular division domain | N |
| 6057 | F | Fixed multiplier table contains nonfinite values | G | finite coefficient law | N |
| 6059 | F | Fixed multiplier adds physical axes | G | table broadcast lineage | N |
| 6072 | F | Division involves parameter | G | reciprocal parameter map | V(reciprocal learned gain) |
| 6082 | F | Gain parameter view varies over several features | G | multiaxis parameter map | N |
| 6102 | F | Both quotient operands are computed tensors | G | joint reciprocal law | V(custom quotient op) |
| 6112 | F | Literal numerator divided by tensor | G | reciprocal moment law | V(custom normalization) |
| 6120 | F | Scalar rescales residual stream | G | stream-scale transport | V(extra residual stream multiplier) |
| 6147 | F | Parameter varies on a position axis | G | learned position-dependent weights | N |
| 6155 | F | Literal base with computed exponent | G | exponential lowering | N |
| 6158 | F | Power base is outside computed activations | G | power operand semantics | N |
| 6161 | F | Exponent is tensor-valued | G | variable-exponent law | N |
| 6164 | F | Exponent changes with scaling axis | G | scale-dependent power law | N |
| 6168 | F | Exponent outside supported literal powers | G | fractional/negative moment law | V(custom fractional activation) |
| 6178 | F | Lerp coefficient is not a parameter | G | interpolation coefficient law | N |
| 6201 | F | Contraction has wrong position axis count | G | contraction axis lineage | N |
| 6224 | F | Shared attention feature axes are not singleton physically | G | broadcast attention lineage | N |
| 6244 | F | Attention operand features disagree | G | contracted feature correspondence | N |
| 6268 | F | Direct parameter matmul mixes position axes | G | trainable position-mixing law | N |
| 6273 | F | Fixed left projection outside 2-D table lowering | G | fixed spatial projection | N |
| 6283 | F | Fixed projection would freeze runtime-derived input geometry | G | runtime position algebra | N |
| 6321 | F | Non-token matmul pattern outside recognized forms | G | contraction physical lineage | N |
| 6328 | F | In-batch scores contract different features | G | feature correspondence | N |
| 6331 | F | In-batch scores have varying traced batch size | G | batch-coupled score law | V(scale an in-batch objective) |
| 6358 | F | SDPA q/k/v passed by unsupported keyword form | G | lowering argument semantics | N |
| 6362 | F | SDPA GQA flag is not one fixed boolean | G | invariant attention options | N |
| 6400 | F | Finite score bias entries require unmodeled fixed additive bias | G | additive score bias law | N |
| 6407 | F | Causal flag used with explicit mask | G | mask composition | N |
| 6474 | F | Traced extent one may vary at runtime so reshape cannot drop it | G | runtime singleton lineage | N |
| 6526 | F | Reshape infers extent fused with runtime position | G | runtime extent algebra | N |
| 6537 | F | Runtime position gets split/merged without replayable output | G | runtime extent algebra | N |
| 6552 | F | Batch-position flattening lacks canonical layout | G | batch/position lineage | N |
| 6562 | F | Batch-position merging changes feature axes too | G | coupled reshape semantics | N |
| 6613 | F | Reshape changes feature layout after derived position mapping | G | executable extent lineage | N |
| 6625 | F | Slice retains different axis fraction by build | G | invariant slice law | N |
| 6644 | F | Position permutation lacks recorded physical layout | G | physical position lineage | N |
| 6646 | F | Permutation reorders feature axes outside execution support | G | physical feature lineage | N |
| 6651 | F | Non-token physical permutation changes features | G | physical feature lineage | N |
| 6687 | F | Flatten turns batch or runtime positions into features | G | cross-role contraction semantics | N |
| 6707 | F | Reduction dtype differs across builds | G | invariant reduction configuration | N |
| 6709 | F | Reduction dtype differs from input | G | nonidentity cast semantics | N |
| 6714 | F | Reduction options vary by build | G | invariant reduction configuration | N |
| 6717 | F | Reduction axes repeat | G | reduction domain | N |
| 6719 | F | Reduction acts over batch | G | correlated-example reduction | N |
| 6722 | F | Reduction mixes position and feature axes | G | joint reduction law | N |
| 6727 | F | Maximum over growing count needs input-tail law and winner backward | G | extremes and selection law | V(global max over growing positions) |
| 6730 | F | Maximum over fixed count lacks winner backward | G | selection-gradient law | V(global max read) |
| 6744 | F | Reduction primitive rejects its representation | G | originating reduction refusal | ? |
| 6758 | F | Pool reduction count differs by build | G | growing position pool law | N |
| 6764 | F | Unfold lacks expected batch/channel/height/width roles | G | spatial axis lineage | N |
| 6766 | F | Unfold kernel, stride, or dilation is nonpositive | G | spatial parameter domain | N |
| 6768 | F | Unfold padding negative | G | spatial parameter domain | N |
| 6775 | F | Unfold output extent nonpositive | G | nonempty spatial support | N |
| 6818 | F | Tensor-unfold configuration varies across builds | G | invariant spatial map | N |
| 6821 | F | Tensor-unfold acts on non-position role | G | role-dependent unfold law | N |
| 6824 | F | Tensor-unfold size or step is nonpositive | G | spatial parameter domain | N |
| 6840 | F | Pool channel is not the single feature axis | G | spatial axis lineage | N |
| 6857 | F | Pool configuration changes across builds | G | invariant spatial map | N |
| 6903 | F | Adaptive max pool returns winner indices | G | winner-index lineage | V(use pooling indices) |
| 6911 | F | MaxPool2d module returns indices | G | winner-index lineage | V(use pooling indices) |
| 6919 | F | Functional max pool returns indices | G | winner-index lineage | V(use pooling indices) |
| 6942 | F | Concatenation has no computed tensor | G | operand-kind semantics | N |
| 6949 | F | Concatenation axis invalid for ranks | G | concat argument domain | N |
| 6951 | F | Concatenation axis varies across builds | G | invariant concat lineage | N |
| 6957 | F | Physical concat operands have different features | G | concat feature correspondence | N |
| 6960 | F | Physical concat layouts differ | G | concat layout correspondence | N |
| 6965 | F | Nonconcatenated physical extents differ | G | concat shape domain | N |
| 6975 | F | Concatenated physical axis has no executable runtime source | G | runtime concat extent law | N |
| 6989 | F | Feature concat contains parameter or table | G | mixed-kind feature law | N |
| 7006 | F | Repeat count is per-entry tensor | G | data-dependent copy law | N |
| 7018 | F | Expand/repeat adds leading float axes | G | physical broadcast lineage | N |
| 7022 | F | Repeat sizes not positional per-axis args | G | lowering argument semantics | N |
| 7026 | F | Repeat tiles whole feature axis | G | periodic feature copy law | N |
| 7048 | F | Modern copy path lacks singleton positions | G | copy shape law | N |
| 7060 | F | Copy path lacks leading batch axis | G | copy layout law | N |
| 7073 | F | Copied axis was nonsingleton | G | copy shape law | N |
| 7075 | F | New copy axis is ambiguous from count | G | copy axis declaration | N |
| 7080 | F | New copy axis is ambiguous from physical role | G | copy axis declaration | N |
| 7085 | F | New copy axis is ambiguous from value kind | G | copy axis declaration | N |
| 7124 | F | Runtime extent slice applied outside positions | G | runtime slice law | N |
| 7136 | F | Index selector changes across builds | G | invariant slice law | N |
| 7139 | F | Index selects from growing position axis outside supported form | G | scaling position selection | N |
| 7155 | F | Slice spans multiple/nonstandard position axes | G | position-slice lineage | N |
| 7159 | F | Selection spans several physical axes | G | multidimensional selection law | N |
| 7165 | F | Feature-axis slice is strided | G | strided feature support | N |
| 7172 | F | Index extracts one feature coordinate | G | feature coordinate vs readout law | V(single-coordinate readout) |
| 7175 | F | Integer selection uses multiple/nonstandard position axes | G | position-slice lineage | N |
| 7179 | F | Position index outside supported grammar | G | position selector algebra | N |
| 7187 | F | Position selection needs canonical token layout | G | position-slice lineage | N |
| 7189 | F | Feature selection needs canonical token layout | G | feature-slice lineage | N |
| 7225 | F | Unbind selector differs across builds | G | invariant selector law | N |
| 7227 | F | Unbind picks one entry of growing axis | G | single-coordinate law | N |
| 7234 | F | Split acts along position axis | G | position-split law | N |
| 7260 | F | Non-token position slice is strided | G | strided physical position law | N |
| 7264 | F | Slice clamping/negative bounds require unsupported replay | G | runtime slice algebra | N |
| 7269 | F | Growing position slice has unsupported boundary/count | G | scaling position subset law | N |
| 7286 | F | Index table comes from inputs or runtime extents | G | data-dependent selection law | N |
| 7293 | F | Index table varies off the selected position axis | G | heterogeneous row-degree law | N |
| 7297 | F | Index table grows with scaling axis | G | growing row-degree law | N |
| 7300 | F | Index table values differ between builds | G | invariant index law | N |
| 7309 | F | Gather index is not a single fixed table | G | gather index law | N |
| 7314 | F | Gather table is not a 1-D index law replicated on other axes | G | gather index law | N |
| 7317 | F | Gather acts on batch or unsupported non-position axis | G | coupled-example/axis gather law | N |
| 7320 | F | Gather source position extent differs across builds | G | growing gather degree law | N |
| 7335 | F | Scatter source and target shapes disagree off axis | G | scatter shape domain | N |
| 7342 | F | Scatter mutates a constant allocation | G | alias/state semantics | N |
| 7347 | F | Scatter target is not a fresh zero table | G | scatter accumulator semantics | N |
| 7357 | F | Group softmax source is a nonactivation | G | grouped softmax operand law | N |
| 7361 | F | Group softmax reduces batch/unsupported axis | G | coupled-example/axis softmax | N |
| 7365 | F | Group softmax denominator is a scaled sum | G | exact normalization semantics | N |
| 7372 | F | Denominator gather has unsupported index structure | G | grouped softmax membership | N |
| 7375 | F | Numerators divide by another group's denominator | G | grouped softmax membership | N |
| 7388 | F | Scatter-like source kind is unsupported | G | scatter operand law | N |
| 7392 | F | Scatter dimension or alpha differs across builds | G | invariant scatter algebra | N |
| 7396 | F | Scatter destination count incompatible with mapping | G | scatter extent law | N |
| 7401 | F | Scatter index shape is not source shape | G | scatter shape domain | N |
| 7405 | F | Scatter index not an accepted 1-D table | G | scatter index law | N |
| 7429 | F | Zero-table shape reads an unresolved runtime position | G | scatter destination extent law | N |
| 7436 | F | Map acts on batch or unsupported axis role | G | coupled-example/axis map law | N |
| 7439 | F | Table columns disagree with mapped positions | G | position-map shape domain | N |
| 7447 | F | Position-map primitive rejects lowering | G | originating position-map refusal | ? |
| 7470 | F | Executed input extent differs from traced extent | G | graph/physical equivalence | N |
| 7481 | F | Tuple output lacks supported lowering | G | return representation | N |
| 7495 | F | Split-like tuple producer lacks tensor input | G | split operand contract | N |
| 7498 | F | Tuple split/unbind reads a parameter | G | parameter slicing lineage | N |
| 7503 | F | Split-like dimension differs across builds | G | invariant selector law | N |
| 7507 | F | Split-like selector differs across builds | G | invariant selector law | N |
| 7511 | F | Tuple split acts along positions | G | position-split law | N |
| 7544 | F | Tuple output index unsupported | G | tuple selector law | N |
| 7545 | F | Indexing pattern has no lowering | G | selection coverage | N |

The remaining graph-acceptance sites follow. For `topk_dispatch.py`, `N` refers to the recognized release route, and the stated trigger describes the rejected variation. The factory at 137 is counted separately as a relay.

| file:line | kind | trigger | what it refuses | root cause | reach |
|---|---|---|---|---|---|
| buffers.py:78 | F | ALiBi cannot read runtime position extent | G | runtime buffer law | V(ALiBi without position extent) |
| fx_rewrites.py:52 | F | Stack has no explicit tensor list or supplies `out=` | G | stack lowering | N |
| fx_rewrites.py:73 | F | Einsum lacks explicit output or uses ellipsis | G | einsum lowering | V(equivalent einsum rewrite) |
| fx_rewrites.py:77 | F | Einsum has more than two operands | G | contraction decomposition | V(equivalent einsum rewrite) |
| fx_rewrites.py:79 | F | Einsum diagonal or undeclared output label | G | index contraction algebra | V(diagonal contraction) |
| fx_rewrites.py:84 | F | One operand reduces an unshared label | G | explicit unary reduction required | V(einsum with unary reduction) |
| fx_rewrites.py:95 | F | Einsum cannot lower to the supported single matmul | G | contraction decomposition | V(multiaxis contraction) |
| fx_rewrites.py:138 | F | Equation nonliteral or keyword args present | G | explicit einsum declaration | N |
| fx_rewrites.py:181 | F | Missing operand sizes for contraction broadcast | G | contraction axis lineage | N |
| structural.py:56 | Refused | Tensor has no inspectable storage | structural zero/lineage evidence | nonstrided storage | V(custom tensor type) |
| structural.py:174 | Refused | Op reads a varying tensor value | structural evidence | data-dependent control | V(data-dependent branch) |
| structural.py:192 | Refused | Op returns nested tensor | structural evidence | strided-coordinate representation | V(nested tensor path) |
| structural.py:196 | Refused | Varying tensor produces Python value | structural evidence | data-dependent control | V(data-dependent branch) |
| structural.py:268 | Refused | Hooked op attempts varying-value read | structural evidence | data-dependent control | V(data-dependent branch) |
| structural.py:686 | Refused | Executed backward is not derivative of forward values | structural gradient evidence | nonstandard VJP | V(custom surrogate backward) |
| structural.py:719 | Refused | Output is complex | structural gradient evidence | real cotangent model | V(complex path) |
| structural.py:728 | Refused | Autograd cannot execute required derivative | structural gradient evidence | missing derivative execution | V(custom backward) |
| topk_dispatch.py:115 | F | Top-k not largest entries on last member axis | G | selector semantics | N |
| topk_dispatch.py:137 | F factory | Rejected region instruction supplies reason | G | relay | N |
| topk_dispatch.py:154 | F | Repeated dispatch rows are read outside their selection | G | region closure | N |
| topk_dispatch.py:163 | F | No weighted selected-member sum consumes selection | G | route reduction law | N |
| topk_dispatch.py:187 | F | Graph returns an internal dispatch value | G | region closure | N |
| topk_dispatch.py:195 | F | Dispatch value used as shape/options metadata | G | slot extent/index semantics | N |
| topk_dispatch.py:198 | F | Floating slot value cast to integer index | G | data-dependent index law | N |
| topk_dispatch.py:232 | F | Operation on dispatch value lacks index-algebra meaning | G | slot index algebra | N |
| topk_dispatch.py:257 | F | Selected item unsupported for dispatch value kind | G | region value algebra | N |
| topk_dispatch.py:262 | F | Sort descending | G | slot permutation convention | N |
| topk_dispatch.py:264 | F | Sort input is not flat slot quantity | G | slot permutation domain | N |
| topk_dispatch.py:269 | F | Operation requires unpermuted slot order | G | slot order correspondence | N |
| topk_dispatch.py:274 | F | Floor division fails slot-to-token identity | G | token index law | N |
| topk_dispatch.py:287 | F | Index is neither flat slot, token, nor member | G | slot index algebra | N |
| topk_dispatch.py:295 | F | Gather is not per-token selected scores | G | selector correspondence | N |
| topk_dispatch.py:297 | F | Weights gathered from scores different from selection scores | G | weight/selection correspondence | N |
| topk_dispatch.py:304 | F | Index-select acts off row axis | G | slot layout lineage | N |
| topk_dispatch.py:315 | F | Member gather does not read a stack of member matrices | G | per-member parameter law | N |
| topk_dispatch.py:317 | F | Gathered source lacks one row per index kind | G | lookup correspondence | N |
| topk_dispatch.py:324 | F | Scatter index is not slot permutation | G | slot permutation law | N |
| topk_dispatch.py:331 | F | Scatter source not flat slot rows | G | slot layout lineage | N |
| topk_dispatch.py:333 | F | Scatter target not fresh of expected shape | G | alias/state semantics | N |
| topk_dispatch.py:341 | F | Target read before all entries initialized | G | alias/state semantics | N |
| topk_dispatch.py:350 | F | Index-add lacks each slot's token index | G | per-token route sum | N |
| topk_dispatch.py:353 | F | Index-add target not fresh per-token zeros | G | accumulator semantics | N |
| topk_dispatch.py:360 | F | Route sum reads unweighted or differently weighted rows | G | weight/row correspondence | N |
| topk_dispatch.py:363 | F | Route sum uses permuted rows without undoing permutation | G | slot order correspondence | N |
| topk_dispatch.py:366 | F | Routed rows never depend on selected member | G | member-private computation | N |
| topk_dispatch.py:372 | F | Batched matmul not member matrix applied to slot row | G | member matrix lowering | N |
| topk_dispatch.py:377 | F | Member matrices act on operand other than slot-row columns | G | member matrix layout | N |
| topk_dispatch.py:379 | F | Member matmul slot order or rank disagrees | G | slot order correspondence | N |
| topk_dispatch.py:386 | F | Sum is not over each token's own selected members | G | per-token route sum | N |
| topk_dispatch.py:389 | F | Sum axis is not selected-member axis | G | per-token route sum | N |
| topk_dispatch.py:393 | F | Slot sum keeps reduced axis | G | canonical route result layout | N |
| topk_dispatch.py:395 | F | Slot sum token layout does not correspond to scores | G | token layout lineage | N |
| topk_dispatch.py:415 | F | Routing weights divided by zero | G | meaningful weight normalization | N |
| topk_dispatch.py:420 | F | Weight operation outside selected-value normalization algebra | G | routing weight law | N |
| topk_dispatch.py:427 | F | Weights multiply something other than unweighted slot rows | G | weight/row correspondence | N |
| topk_dispatch.py:429 | F | Weighted rows have different slot order/layout | G | slot order correspondence | N |
| topk_dispatch.py:433 | F | Weight broadcasts outside a slot's row | G | slot broadcast law | N |
| topk_dispatch.py:454 | F | Permuted rows reshaped to tokens/slots without inverse | G | slot order correspondence | N |
| topk_dispatch.py:462 | F | Weighted rows undergo unsupported op before slot sum | G | weighted row algebra | N |
| topk_dispatch.py:464 | F | Member matrix applied on unsupported side | G | member matrix orientation | N |
| topk_dispatch.py:470 | F | Slot operation lacks per-row semantics | G | slot row algebra | N |
| topk_dispatch.py:474 | F | Slot operation mixes region values or slot orders | G | slot row independence | N |
| topk_dispatch.py:476 | F | Slot rows of different ranks broadcast | G | slot broadcast law | N |
| topk_dispatch.py:479 | F | Operation mixes member and token rows | G | slot index identity | N |
| topk_dispatch.py:482 | F | Ordinary tensor broadcasts over slot rows | G | slot broadcast law | N |
| topk_dispatch.py:546 | F | Dispatch survivor has an external consumer | G | region closure | N |

## Ranked root-cause clusters

I count **parameter × rendered field** cells. Rule diagnostics that leave those cells populated get a field count of **0** and a separate coverage count. Optional analysis outputs are counted in their own units. The ordering after the directly observed release hits uses the largest quantified variation first. Groups with unknown variation sizes follow. Line lists below refer to the tables above.

### Directly observed release hits

| Rank | Root cause | Rows and site count | Release reach and affected outputs | Existing work |
|---|---|---|---|---|
| 1 | Unequal fused row blocks under a matrix optimizer | `parts.py:72,173,273` **3** | V4.1 default, four fused `hc.fn.weight` rows at 173. **0 printed cells omitted**. Four per-slice step allocations are open, affecting four groups' update/lr justification. The four Balanced groups have no eps column value by design. | `docs/findings.md:84`, `docs/todo.md:570`, `verify/rowcoupled.md`. |
| 2 | Normalized update operator exceeds tested gain | `solve.py:3399,6980` **2** | V4.1 AdamW, **0 cells**, four operator/forced-response checks. The messages enumerate encoder and decoder expert `w_up` and `w_gate`. | `docs/todo.md:723`, `docs/findings.md:60`, `verify/hdepthT.md`, `verify/soundnessT.md`. |
| 3 | Router score read below its own order | `desiderata.py:146` **1 generic emission site** | V4.1 default, **0 cells**, two nondegeneracy failures on the joint experts/width ray. | `docs/todo.md:128,292,445`, `docs/findings.md:552,663`, `verify/P169.md`. |
| — | Coherent/own split of updates upstream of selection | **0 part-b origin sites**. `solve.py:6529` collects primitive issues. Origin `primitives/route.py:235` falls outside this part. | V4.1 default, **0 cells**, two route-change certificates and **33 distinct implicated parameter rows**, deduplicated from 47 occurrences in P156:176. Same diagnostic family appears for Kimi K3 in P157. | `docs/todo.md:128,292`, `docs/findings.md:663`, `verify/routing.md`, `verify/routed_r2.md`, `verify/P169.md`. |

### Release variations with countable outputs

| Rank | Root cause | Rows and site count | Reach and estimated refused outputs | Existing work |
|---|---|---|---|---|
| 4 | Fixed-memory stationary response and compatible drift/diffusion scaling | `sde.py:1031,1036,1132,1183,1193,1200` **6**, including one constructor shared by several reasons | Declared batch/tokens variation. Counting occurrences of each reason in `tests/golden/derivation/*.txt` gives **4,664 Muon cells**, **1,272 joint-order mismatch cells**, **232 fixed-beta Adam cells**. Total **6,168** across all golden configurations. These count lr/wd and eps where present. If the same refusal applies to each damped Moonlight matrix row, P157 gives **21 dense / 111 GDN / 102 KDA** cells from \(3\times7/37/34\). This is an affected-group projection, since changing memory/forcing can change which guards fire. | `docs/todo.md:138,331,400,705`, `docs/findings.md:76,118,748,901`, `verify/muon_r2.md`, `verify/adameta0.md`. |
| 5 | Finite-width rates for trained coefficients and optimizer state | `min_width.py:91` **1** | Min-width request. **60 dense / 300 GDN / 315 KDA / 415 V4.1 AdamW / 396 V4.1 default** optimizer-field certificates, using five populated columns per row less 19 absent eps fields in the V4.1 default. The underlying coefficients are already printed. | `docs/findings.md:123,898`, `docs/todo.md:667,677`, `verify/p89_p90.md`, `verify/p118.md`. |
| 6 | Init concentration outside proved chain/used-once programs | `min_width.py:118,129,132,366,368,370,375,379,398,402,405,409,413,545,547,555,563,566,662,665,668` **21** | Min-width request on all four. Between **0 and 12/60/63/83** init certificates per family, bounded by rendered row counts. Simple embeddings may certify and a rejected chain candidate may recover via used-once analysis. Saved renders contain no min-width result from which to count exact losses. | `docs/findings.md:124,898`, `docs/todo.md:84,667,677`, `verify/p89_p90.md`. |
| 7 | Entry/support and temporal/shifted-square laws for range | `sde.py:402,404`, `precision/range.py:51,152,155,158,172,256,263,445`, `compounding.py:201,211,305,348` **14** | Low-precision query on any release. The AdamW tables imply roughly **12/60/63/83 running-\(v\) distributions per regime**, before filtering unsupported or absent state. One token lookup per model is an identifiable sparse-support case. These are range outputs, with **0 coefficient cells** omitted in the saved renders. | `docs/todo.md:142,167,631,716`, `docs/findings.md:103,913,936,954`. |
| 8 | Missing first-step law on gated/atomic gradients | `latent.py:85,95,108,117,135,160,198,226,230,297,312,351,371,406,426,451,518,575,580,583`, `step_constants.py:499,1156,1218,1265,1696,1872` **26 origin sites**. `latent.py:317` relays. | First-step requests, especially gated GDN/KDA and V4.1, Muon on a gate-conditioned gradient, or a zero/near-zero norm. **Unknown exact count**, upper bound of one group result per 12/60/63/83 rendered groups on a global failure. The partial atom at 406 is explicitly a mixed zero/nonzero event. The inverse-moment failure at 499 has a divergent moment. | `docs/todo.md:105,117,297,513,580,692`, `docs/findings.md:38,586,695,1070`, `verify/sign_atoms_r2.md`, `verify/p87_p88.md`, `verify/normstat.md`, `verify/mhc_eps.md`. |
| 9 | Missing first-step composition for profiles, correlation, tied uses, and loss kernels | `along.py:153`, `step_constants.py:377,626,629,866,950,1213,1259,1314,1493,1512,1515,1518,1619,1625,1684,1714,1751,1757,1761,1826,1835,1947` **22** | First-step request on a correlated contraction, tied model, fixed-axis copied stream, or V4.1 with auxiliary loss. Global guards can block **up to 12/60/63/83 group results**. Exact per-dependency counts are absent from the supplied tables. | `docs/todo.md:297,436,449,459`, `docs/findings.md:194,203,348,354,586`, `verify/P167.md`, `verify/crossgram.md`, `verify/attnkernel.md`. |
| 10 | Update transform or physical layout outside the TP limit program | `calculus.py:744,1499`, `update_norms.py:525`, `physical_layout.py:41,94` **5** | TP request, especially V4.1 default Balanced, custom sign-orthogonal update, or a physical-layout graph. **19 Balanced assignments** in P156 are candidates for the default unsupported transform path. An earlier graph refusal can preempt all 19. | `docs/todo.md:197,206,336,409,523`, `docs/findings.md:229,468`, `verify/P162.md`. |
| 11 | Zero or outgrown stored reference scale | `calculus.py:3066,3069,3346`, `relative.py:122,143`, `precision/quantity.py:54`, `precision/range.py:46`, `compounding.py:148,151,267`, `torch_optim.py:167`, `tangent.py:63` **12** | V4.1 has **16 zero-init rows** per saved table. This counts candidates for weight-relative/rounding variations, not 16 failing baseline rows. The range sentinel represents exact zero and produces no range-lint failure. | `docs/todo.md:513,626,631`, `docs/findings.md:913,954`, `verify/mhc_eps.md`. |

### Remaining clusters

For the clusters below, the table gives source rows directly or identifies a complete, named slice of the inventory. Counts are of source sites. **0 observed** means no corresponding withheld coefficient was printed in the supplied release tables. A failed optional analysis can still suppress its entire output.

| Root cause | Rows and site count | Release reach and output estimate | Existing work |
|---|---|---|---|
| Filter asymptotics or a nonstandard memory/forcing window | `sde.py:68,79,92,353,358,364,366,467,469,473,476,597,607,627,629,632,639,661,678,696,703,707,728,730,733,737,740,759,761,766,784,816,818,825,833,865,876,881,1008,1014,1021,1048,1050,1064,1071,1085,1114,1121,1175,1195,1213,1223,1238`, `symbolic_betas.py:59,189,197,200,218,221,228,232,238,293`, `calculus.py:1968`, `update_norms.py:623,773` **67** | Mixed beta clocks, unusual forcing, clipped steps, heterogeneous exposure, rank and clock scaling. **0 observed**. Up to two or three schedule fields per affected group for broad failures, one output at eps/decay/diffusion-only sites. Count depends on the chosen declaration. | `docs/todo.md:331,400,580,705`, `docs/findings.md:76,748`, `verify/adameta0.md`. |
| Unresolved rank, frame capture, and transform-specific step laws | `calculus.py:255,763,1829,1837,1861,1980,1983,2282,2526,2601,2604,2644,2765,2913,3191`, `update_norms.py:206,534,627,707`, `capture.py:280,302,307,318,321,334,388,420,423,442,446` **30** | Auto rank, low exposure, rank-capped preconditioner, graft, blocked Shampoo/SOAP. **0 observed**. Usually one transform-dependent result per affected group, with a hard exception capable of blocking the render. | `docs/todo.md:126,468,474,580`, `verify/matrixopt.md`, `verify/P160.md`, `verify/P161.md`. |
| Missing diagnostic base law, crossing domain, or numeric enclosure | `min_width.py:198,216,218,330,337,341,422,427,488,491,499,636,643,690`, `precision/quantity.py:29,31,48,64`, `precision/range.py:214,216,232`, `precision/rounding.py:176,208`, `precision/accumulation.py:77,95,97,101`, `precision/lint.py:329`, `compounding.py:63,108,252,255,270,276,333,340,380,387,426`, `working_precision.py:15` **40** | Dense-input min-width query, stringent envelopes, or bf16 with missing/crossing laws. **0 observed**. One certificate or diagnostic per requested quantity and axis, exact number unknown. | `docs/todo.md:167,631,677`, `docs/findings.md:103,124,898,936,954`. |
| Transient, onset, and seeded-mode dynamics | `onset.py:516,530,805,810,853,858,945,948,999,1069`, `step_damping.py:220,243`, `seeded.py:89,112,122,126,133,138,148,169,172,176,178,183,188,191,213,240,256,292,349,351,393,399`, `linting.py:362,364`, `solve.py:3265`, `copies.py:269` **38** | Zeroed paths, gradient-linear peaks, seeded adapters under nonlinear optimizers, distinct clocks. **0 observed**. One escape result per attempted pair, or a peak/step result per active group. | `docs/todo.md:305,513,570,626`, `docs/findings.md:560,568,596,974,1082`. |
| Shared parameters, joint rays, and nonmonomial gauges | `solve.py:1540,4016,4019,4073,4077,4101,4148,4236,4243,4490,4494,4502,4937,4943,7711`, `overdrive.py:37,68`, `norm_ball.py:91,94,115`, `rescaling.py:214,216,236,242,249,252,257,291`, `torch_model.py:327,332` **30** | Tied head, joint fan rays, pretrained transfer, norm-ball or specialized gauge. **0 observed** at these sites. Typically one init, placement, or verification result per group. | `docs/todo.md:301,353,358,478,528`, `docs/findings.md:167,222`, `verify/fanir.md`, `verify/rowcoupled.md`. |
| Copy coherence, support, and declaration consistency | `solve.py:4382,4420,4447,4524,4529,4574,4577,4592,4622,4624,4630,4638,4641,4665,6904,6916`, `rules.py:205,269,516`, `graph.py:524`, `provenance.py:901`, `param_geometry.py:68,336,369,413,502` **26** | Declared coherence ablation, growing position reductions, or ray-dependent zeros. **0 observed**. Number depends on downstream gradient dependencies. | `docs/todo.md:100,142,184,398,449,716`, `docs/findings.md:43,675`, `verify/crossgram.md`, `verify/nondeg.md`. |
| Stream fixed points and exact-search representation | `exponents.py:140,215,270,589,643,653,684,696`, `_parametric_affine.py:31`, `uniqueness.py:221`, `desiderata.py:219`, `solve.py:2559,2694,4154,4162,4178,4833,4895,5504,5795,5823,6066,6241,6335,6338,6341,6357,6710`, `fixpoint.py:107,125,128,182,211,220,226`, `provenance.py:553,557,1635,1651,1693`, `parametric_explore.py:251,476,517`, `parametric_verify.py:42,45,53,62`, `rescaling.py:193` **48** | More coupled streams, independent axes, disjunctive desiderata or symbolic sweeps. **0 observed**, potentially the whole table on a hard refusal. | `docs/todo.md:164,301,364`, `docs/findings.md:661`, `verify/pr372_final_code.md`. |
| Exact feasibility, certificate integrity, and consistent symbolic IR | `desiderata.py:249,254,279`, `solve.py:747,788,930,950,952,968,1069,1094,1697,2429,2488,2550,2613,2620,2623,2626,2750,2761,2821,2859,2865,2872,2877,2888,2894,2911,3802,3805,3818,3823,3828,3832,3835,3839,4816,4931,6679,6697,6730`, `parametric_explore.py:334,423,474,515`, `nondegeneracy.py:254` **48** | Inconsistent pins, contradictory desiderata or custom symbolic maps. **0 observed**. A hard refusal can withhold every result of the solve. | `docs/todo.md:301,664,670`, `verify/pr372_statements.md`, `verify/pr372_final_code.md`. |
| Trace family, physical lineage and graph-equivalence premises | The **460** rows in the `frontend.py` table, the **48** rejection branches in `topk_dispatch.py`, its one factory, **8** `fx_rewrites.py` rows, `buffers.py:78`, and **8** `structural.py` rows. **526** including the factory. The trigger/root columns give the row lists for specific subfamilies such as data-dependent selection, dtype changes, and parameter views. | **0 terminal refusals observed** on saved traces. One terminal trace failure blocks the whole render. Optional structural evidence and \(P_\text{eff}\) failures have narrower scope. | `docs/todo.md:282,292,336,398`, `docs/findings.md:194,229,401`, `verify/routing.md`, `verify/P169.md`. |
| Executed optimizer, constrained geometry, or observable measurement unavailable | All **85** rows in **Execution and measurement refusals**, plus `calculus.py:3396,3448`, `param_geometry.py:246,263`. This includes narrower subfamilies named in the root cells, such as tangent LMOs, rank-one lifting, and quadratic noise metrics. | Rank/noise/\(P_\text{eff}\) probes, constrained optimizers, sparse execution, and custom outputs. **0 observed coefficient cells**. The probe output count depends on the requested measurements. | `docs/todo.md:309,321,497,628`, `docs/findings.md:605`, `verify/rowcoupled.md`, `verify/matrixopt.md`. |
| First-step comparison, numerical work limit, and singular Gaussian constants | `step_constants.py:1133`, `cross_arch.py:131,381,390`, `relative.py:122`, `constants.py:36,169,174,279,284`, `activations.py:387` **11** | First-step drawing at larger width, a κ comparison with an unstepped group, or unit-gauge Gaussian moment calculation on an unsupported law. **0 observed**. One requested comparison/constant per affected group, with global exceptions possible. | `docs/todo.md:27,97,171,580`, `docs/findings.md:695`, `verify/P167.md`. |
| Nonaffine depth bounds | `lipschitz_growth.py:173,217,228,232,252,258` **6** | Lipschitz-growth analysis of a gated, contracting, or nonuniform stack. **0 observed**. One bound per affected stream/ray. | `docs/todo.md:723`, `docs/findings.md:60`, `verify/hdepthNL.md`, `verify/lipschitz.md`. |
| Coefficient render and execution contracts | `parameterization.py:138,148,152,154,157,162,164,198`, `rules_data.py:579`, `codegen.py:226,229`, `torch_bridge.py:63,74,80,82,85,123`, `init_law.py:41`, `calculus.py:3450,3470` **20** | Fixed-memory export/execution, change optimizer without rederiving, missing clock declaration, or incompatible storage. **0 observed**. Relays can block the entire executable output while preserving the upstream reason. | `docs/todo.md:294,361,580`, `docs/findings.md:76,80`. |

The guard/interface rows and relays can overlap a causal cluster without adding any refused cells. I found no in-scope call to the exact APIs `refuse(`, `refuse_gradient(`, or `refuse_gradient_of(`. Those matches occur in `primitives/` and `tp/`. The three golden cell reasons all resolve to the schedule paths above. The other direct `undetermined (...)` string emitters in part b are `solve.py:7711` and `linting.py:362,364`. Exact reach for optional analyses remains unknown where the saved tables do not contain their outputs.