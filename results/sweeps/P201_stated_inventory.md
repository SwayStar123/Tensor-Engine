Codex (GPT‑6) · Exact serving model ID unavailable

# P201 — Stated-assumption inventory

Scope is master `9ca8e43e5f5c249171d7c4cbd9775e0041f74783`, with the charging rule read from `origin/cl-verify-status` at `175217b35340079cc6fac4be7d42d9b88c696955`. I used ranks 1–60 inclusive and omitted ranks 4 and 8, leaving 58 blocks. Rank 54 is a truncation in the release export. I give the underlying family and identify what the export can establish about it.

The table gives the release reach of **each name** in the indicated ranks. The counts use the ranking’s seven displayed columns per parameter. `verification.charged` takes the union of `Derivation.stated`, `param_stated` and rendered `Rule.assumes`. `statuses` applies it to every coefficient with a value and preserves the `undetermined` level for undetermined values. The readers below identify where a premise enters the rules. P153 found that selected LP rows and their duals do not establish narrower coefficient reach. Sources are [stated_rank.txt](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/sweeps/stated_rank.txt>), [stated_rank.py](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/sweeps/stated_rank.py>), and [P153](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/verify/P153.md:21>).

| Ranks included | Release reads per name | Derivations listing the name |
|---|---:|---|
| 1–26, except 4 and 8 | 3,052 | All eight sections |
| 27 | 2,884 | Both V4.1, both GDN, both KDA |
| 28–29 | 2,471 | Both Llama, GDN and KDA, plus V4.1 AdamW |
| 30–31 | 2,044 | Both V4.1, both KDA |
| 32–34 | 1,890 | Both Llama, GDN and KDA |
| 35–42 | 1,722 | Both GDN, both KDA |
| 43–48 | 1,526 | GDN, KDA and Llama Muon, plus V4.1 default |
| 49–54 | 1,330 | Both Llama, both V4.1 |
| 55–60 | 1,162 | Both V4.1 |

Source paths below are repo-relative. Python paths such as `solve.py` and `primitives/linear.py` are under `tensor_engine/`. Referee IDs refer to `results/pro_answers/verify/`. The quoted prior-work lines give the status and its scope.

## Ranks 1–26

### 1. summed backward noncancellation — `SUMMED_BACKWARD_NONCANCELLATION`, `assumptions.py:615`

**Statement.** In a stored gradient’s sum of random-init transposed products, the summed Z-dot terms neither cancel the summed CLT terms nor grow past them by more than a constant.  
**Readers.** The two random-backward premises carry `.summed` at `assumptions.py:633,698`. `provenance.py:1246–1274,1337–1390` adds it during the live backward walk to stored gradients upstream of a read that uses either premise. It backs the init and trained gradient rows, including batch, position and shared-use sums, and the gradient reads used to size ε and gradient-dependent steps.  
**Check.** The structural walk finds the readers. The per-vector transpose certificate gives no sum certificate.  
**Prior.** “Per-vector event proved under chronology and width budget. Stored sum open.” Task 110/129, `docs/todo.md:420–430`, `docs/findings.md:25–30`, P51 §§1B, 4.5, `Proofs/TransposeBounds.lean:24`, and P60-retry’s restricted innovation bounds.  
**Route. P.** Prove a projected innovation bound for the actual weighted stored sum under a global query budget, including when the same random matrix enters several contributions.

### 2. non-lazy tensors — `non_lazy_tensors`, `assumptions.py:1915`

**Statement.** Each covered tensor’s own parameter updates change it by at least its init scale.  
**Readers.** `solve.py:1287–1313,4170–4171` states it when the `non_lazy` desideratum has covered or failed members, globally and on parameters whose rules it moved. It backs trained own-change lower rows against the init scale. Absorbed changes and exempt or unattained own changes enter the report.  
**Check.** `Derivation.lazy`, `unattained_non_lazy` and `exempt_non_lazy` at `solve.py:536–585` diagnose failed and open sites. Known absorptions can establish failure. Equal-input lerp, equal-value attention and width-one RMSNorm expose gaps in the structural rules.  
**Prior.** “Solver obligation checked at the solved point. General absorption coverage open.” O13, `docs/todo.md:152–163,481–494`, `docs/formalization.md:803–824,1492,2297`, and `nondeg.md`.  
**Route. D.** Carry own changes through an index-level analysis of the executed primitive, with an explicit unknown result wherever it cannot establish a surviving change.

### 3. dense gradient support — `DENSE_GRADIENT_SUPPORT`, `assumptions.py:1042`

**Statement.** On the base init build, every required gradient coordinate is witnessed above rounding on some seed, restricted to columns the IDs reach for a column lookup.  
**Readers.** `param_geometry.py:419–475` supplies the premise for declared full or column support. `solve.py:3308–3309` attaches it to the parameter. `sde.py:399` reads full support for the entrywise batch law. `precision/range.py:234–258` attaches it to whole-tensor gradient and optimizer-state range rows. Compounding reads the supported entries for flush and ε onsets. Init evidence for trained and schedule calculations.  
**Check.** `validate.py:2157–2255` compares stored gradients with lower-precision and rounding controls, pools seeds and tracks lookup coverage. A `Liveness.proved` dead coordinate refutes it, including exact invariances. Repeated zeros without structural proof give partial or unmeasured results. Undeclared inputs with zero entries can be ineligible.  
**Prior.** “Refuted for the fused QKV bias’s key slice.” O11/O13, `docs/todo.md:142–162,324–327`, `docs/findings_log.md:255`, and the key-position null claim in `primitives/contract.py:147`.  
**Route. D.** Propagate per-slice forward zero support and backward demand into the existing support declaration.

### 5. dense gradient support beyond the sample — `DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE`, `assumptions.py:1033`

**Statement.** Every required coordinate receives gradient signal on the declared data across sizes and in training.  
**Readers.** Emitted beside rank 3 by `param_geometry.py:419–422` and attached at `solve.py:3309` and `precision/range.py:236`. It qualifies the same batch, range, flush and ε-onset rows. Trained and schedule use.  
**Check.** Base-build liveness or an exact invariance can give a counterexample. The seed test covers the base sample. Data zeros and never-read lookup columns have separate coverage requirements.  
**Prior.** “Per-coordinate structural support remains open.” O11/O13 and `docs/findings_log.md:255`; the fused key-bias null is an exact case.  
**Route. D.** Prove support or a dead slice over symbolic extents, conditional on explicit data support where the graph reads an external input.

### 6. backward alignment — `BACKWARD_ALIGNMENT`, `assumptions.py:725`

**Statement.** A grown weight’s transposed action on the backward signal has the tested forward-update gain with the fans exchanged.  
**Readers.** `primitives/linear.py:65–71` reads it in the grown backward term with growing transposed fan. `primitives/shortconv.py:78` reads it for the grown transposed window over growing taps. `claims/linear.py:267` records the claim regime. Live upstream gradient readers inherit it through `provenance.py:1246–1390`. Trained backward rows, hence gradient-sensitive step and ε calculations.  
**Check.** No registered check. The exact rank-one action is available under its overlap hypotheses. Forward alignment can coexist with a backward nullspace.  
**Prior.** “Rank-one identity proved. General forward-to-backward inference refuted.” P48 §§4.2, 6.9, `Proofs/Linear.lean:285–291`, `docs/todo.md:494`, `docs/formalization.md:148–174,2607`.  
**Route. C.** Check the executed update’s left singular-space capture of its actual cotangent, with the rule’s tested gain as the comparison scale.

### 7. uniform ids — `UNIFORM_IDS`, `assumptions.py:1808`

**Statement.** One-hot IDs have uniform occupancy and collision probability \(1/V\), giving a typical row the declared share of uses.  
**Readers.** `param_geometry.py:55` supplies the one-hot law. `primitives/linear.py:239–249,725–742` attaches it to selecting linear uses and their row-gradient accumulation. `rulelang/vocabulary.py:63–66` reads the row share and `overlap.py:59,122` reads the collision law for overlap. It backs row-gradient LR, ε and decay readings, lookup exposure, and precision accumulation diagnostics.  
**Check.** `validate.py:2356–2418` requires `inputs_are_data`, deduplicates batches, and checks excess collisions against the uniform null. A corrected \(p\)-value below the level refutes. A sample too small to reject even if all IDs agree is unmeasured.  
**Prior.** “Uniform lookup scaling proved conditionally. Token law is data.” `Proofs/Linear.lean:318–323`, `Proofs/RuleCheck/Param.lean:56`, `docs/todo.md:147–148`, P153 §a.  
**Route. C.** Check a declared occupancy and collision regime on real IDs, with a separate bound for the hottest row where a coefficient or range row reads it.

### 9. unit crossover constant — `UNIT_CROSSOVER_CONSTANT`, `crossover.py:21`

**Statement.** For a crossover with unfixed term constants, the unknown factor is read at one when locating equality of the terms.  
**Readers.** `crossover.py:147–148,470–502` attaches it to crossovers with unknown constants or an explicit unit convention. `solve.py:4258,6606` collects it, including imported crossover readings. Diagnostic only. It locates where a forward, change or backward exponent becomes visible.  
**Check.** Exact `Claim.term_constants` and known count factors can remove the unit convention for a particular comparison. No registered module check.  
**Prior.** “Diagnostic convention. Missing constants remain open.” O16, `docs/todo.md:167–184`, `docs/findings_log.md:2339,2982`, and P159/P160 for concrete spectral and action crossovers.  
**Route. P.** Derive a bounded interval for the ratio of the leading and dropped constants under an executed law, starting with claim pairs whose factors are already identified.

### 10. nondegenerate reads — `nondegenerate_reads`, `assumptions.py:1906`

**Statement.** Each enforced read against a fixed internal scale has trained scale Θ(1).  
**Readers.** `solve.py:1287–1313,4170–4171` states it when the `nondegenerate` desideratum applies to an enforced regime read or fails. It qualifies parameters whose coefficients moved to meet lower rows for activation knees, temperatures, normalizer ε and other recorded thresholds. Trained use.  
**Check.** `desiderata.py:113–126` and `solve.py:1294–1303` classify the solved reads. A degenerate read is failed. An unattained, potentially absorbed or otherwise uncertified contribution leaves the read open.  
**Prior.** “Partial per-primitive lower bounds. Release desideratum remains stated.” O13 and task 110, `docs/todo.md:152–163,481–496`, `docs/formalization.md:803–867,2297–2352`, `nondeg.md`, P150 and P166.  
**Route. D.** Require a surviving two-sided contributor for the exact read, and use that contributor in the solver’s nondegeneracy row.

### 11. canonical built part — `CANONICAL_BUILT_PART`, `claims/trained_rules.py:130`

**Statement.** If the built change is \(b=kW^\top v\) and its remainder is independent of \(W\) and centered, the split’s squared-moment terms add exactly.  
**Readers.** `claims/trained_rules.py:136–179` sets `PROPAGATION_SPLIT.identity_under`. `rules.py:426–444` uses its terms for the trained action of the fixed init map on a change. `crossover.py:495–498` attaches the premise when an identity crossover is emitted, then `solve.py:4258,6606` collects it. The attachment is diagnostic. The underlying operator upper bound has wider scope.  
**Check.** No registered check. Lineage identifies built-through-\(W^\top\) paths. The identity also needs the form and independent remainder.  
**Prior.** “Exact canonical identity proved. General split is an upper bound.” `Proofs/Composition3/ReuseRound3.lean:24`, `Proofs/TrainedRules/Split.lean:123`, `docs/formalization.md:1886–1899`, P149 §“Removes no global entry.”  
**Route. D.** Certify the actual canonical form and the remainder’s fresh sources per use. Use an upper-bound crossover where only the split bound applies.

### 12. bounded radial share beyond the sample — `BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE`, `assumptions.py:1737`

**Statement.** The gain-weighted output cotangent’s radial share stays uniformly below one across sizes and through training.  
**Readers.** `primitives/norm.py:143,169–177,206–209` attaches it beside rank 15 for uncentered norm variants via `primitives/base.py:490–493`; centered LayerNorm uses a centered-subspace premise. It backs attainment of the input-gradient row proportional to gain over input RMS, upstream of gradient-sensitive coefficients.  
**Check.** Rank 15 samples tangential energy at init. A consumer reading only radius can defeat the remainder.  
**Prior.** “Algebraic radial bound proved with orthogonality hypotheses. Ordered-init limit special case remains conditional as an engine discharge.” P39 as scoped in `assumptions.py:1742–1745`, P51 §4, `docs/findings_log.md:1094,1188`, `Proofs/TransposeBounds.lean:32`, `Proofs/Positivity.lean:340–360`.  
**Route. P.** Derive a width-uniform lower certificate for an independent tangential component of the cotangent in ordered consumers.

### 13. norm eps dominance beyond the sample — `NORM_EPS_DOMINANCE_BEYOND_SAMPLE`, `assumptions.py:1645`

**Statement.** Unsampled and trained rows keep their normalizing second moment at least ε.  
**Readers.** Via rank 14 and `primitives/base.py:490–493`, on norm uses, normalized residuals and depth-read normalized keys. It backs forward normalization, inverse-RMS change and backward rows, and ε-dominant rescaling on trained rays.  
**Check.** The base init check gives a sampled result. Structural zeros and the ε crossover are tracked separately at `solve.py:7066–7080`; they do not decide whether a trained change cancels a row into the floor.  
**Prior.** “Conditional lower bound. Trained floor premise open.” `docs/formalization.md:2297–2303`, `docs/findings_log.md:2030`, `normstat.md`, P151 and P168. Lean norm identities retain the ε term.  
**Route. P.** Prove a second-moment lower bound on the trained row over the target rays, or propagate an attained ε-regularized branch when the row enters the floor.

### 14. norm eps dominance — `NORM_EPS_DOMINANCE`, `assumptions.py:1649`

**Statement.** Each sampled nonzero init row’s normalizing second moment is at least ε.  
**Readers.** `primitives/norm.py:143,156–177,271–274` attaches it to norm rules and floored degree-zero rescaling. `primitives/residual.py:238–241` attaches it to normalized residuals. `primitives/depth_read.py:144–153` attaches it for RMS-normalized source keys. `solve.py:7066–7080` emits the corresponding diagnostic crossover. It backs forward, relative-change and backward reads.  
**Check.** `validate.py:2036–2069` uses the minimum sampled moment/ε ratio per seed. A ratio below one refutes. Zero-moment rows make the check partial, structural zeros have their own handling, and ineligible inputs give an unmeasured result.  
**Prior.** “Checked at base init. Positive ε can change the limiting rule.” `docs/findings_log.md:2030`, `docs/formalization.md:2297–2303`, P151, and `Proofs/Norm.lean:179,326,421,550`.  
**Route. C.** Use the existing ratio check to qualify the sampled init branch at its executed ε.

### 15. bounded radial share — `BOUNDED_RADIAL_SHARE`, `assumptions.py:1748`

**Statement.** Each sampled init statistic has gain-weighted tangential cotangent energy above its rounding floor.  
**Readers.** `primitives/norm.py:143,169–177,206–209` attaches it to uncentered norm backward attainment. An upstream parameter reads the resulting input-gradient row. The centered variant has its own condition.  
**Check.** `validate.py:2276–2323` evaluates the smallest tangential fraction relative to its dtype and statistic-size floor. A structurally radial consumer yields a floor-level refutation. An above-floor witness can be law-free where `undeclared` permits it.  
**Prior.** “Base-init check shipped. Θ(1) radial share observed. Centered norm needs two directions removed.” `docs/findings_log.md:1094,1188`, P51 §§4, R6, `Proofs/Positivity.lean:219–243`.  
**Route. C.** Use the existing tangential-margin check for the base build and retain the beyond-sample obligation wherever it has readers.

### 16. conditionally Gaussian update coherence — `CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE`, `assumptions.py:1255`

**Statement.** The covariance proxy for sign-like action is valid under the conditional Gaussian law, where \(P_{\rm sign}=(\pi/2)P_{\rm eff}\); the action generally reads the actual response \(E[x\,\mathrm{sign}(G)]\).  
**Readers.** `calculus.py:1379–1384` supplies the premise for the entrywise moment transform. `calculus.py:243–263` and `solve.py:3301–3304,3344–3347` attach it per selected parameter. It backs normalized step action and LR, with downstream decay dependence. Init and trained update use.  
**Check.** No registered check. `probes.py:247,520` distinguishes covariance from executed response and can compare them on a declared law.  
**Prior.** “Conditional Gaussian identity proved. Activated-input covariance proxy refuted.” P41 work in `docs/todo.md:692–697`, P48 §6.6, P161, `docs/findings_log.md:1411`, `Proofs/SignStein.lean:12–32`.  
**Route. P.** Derive the response and fluctuation moments directly for certified primitive laws and the actual filter.

### 17. attained step magnitude — `ATTAINED_STEP_MAGNITUDE`, `assumptions.py:1196`

**Statement.** An update retains a fixed fraction of its derived size on normalizing directions that carry a fixed share of the input energy.  
**Readers.** `calculus.py:243–251` attaches it when the selected transform requires attainment and the executed step keeps damping. `calculus.py:2066–2072,2167–2171` includes it in orthogonal capture or states it with uncertified capture. `update_norms.py:574` includes it by entailment. `solve.py:3301–3304` collects it for the update, maximal LR and linked decay. Init first-step and trained use.  
**Check.** No registered useful-direction magnitude check. A nonzero total step or exact total RMS can coexist with a zero tested action.  
**Prior.** “Entry-share and damped-entry criteria proved. History-wide useful share open.” P40/P48 §§4.4, 6.5, 6.8, P59’s regular oracle, `docs/todo.md:582,692`, `Proofs/StepShare.lean:11–20`.  
**Route. P.** Prove numerator survival and a denominator-relative floor on input-energy-weighted coordinates for a declared optimizer history law.

### 18. readout coherence, generic constants — `READOUT_COHERENCE_GENERIC`, `assumptions.py:509,535`

**Statement.** Where the sign argument has exceptions, the coherent fixed-init readout gain is attained only at base constants where its projected coefficient stays away from zero.  
**Readers.** `provenance.py:1484–1535` locates coherent readouts and sign-break reasons. `solve.py:3345–3347` appends `assumptions.readout_coherence`. It backs trained \(W_0\,\Delta x\) and maximal readout init, hence the init std or multiplier according to gauge and coupled rows.  
**Check.** The structural sign walk identifies a narrower one-use, one-position first-step class. No registered check of the generic projected coefficient.  
**Prior.** “Bias-free scalar-readout MLP stage 1 proved under `Soundness.Hyp`. Uniform generic margin open.” P48 §§1.5, 6.11, `soundnessT.md`, `docs/todo.md:494`, `docs/formalization.md:2031–2060,2338–2352`.  
**Route. P.** Prove a nonzero lower projection on an explicit domain of constants for a supported graph and declared data law.

### 19. product change moments — `PRODUCT_CHANGE_MOMENTS`, `assumptions.py:1088`

**Statement.** The mean square of each admitted product-change term is comparable to the product of its factors’ mean squares.  
**Readers.** Primitive assumptions at `primitives/attend.py:49`, `contract.py:78`, `gain.py:32`, `hyper_residual.py:103`, `lerp.py:28`, `mix.py:212`, `mul.py:28`, `pool.py:98`, and `route.py:373`. They enter the corresponding weighted-value, contraction, gain, stream-mix, interpolation, product, pooling and routed-product change rows through the primitive collection in `solve.py:7001–7005`. Trained change and maximality use.  
**Check.** No registered check. Source separation can prove a restricted product identity. Kept-index magnitude dependence can defeat the two-sided reading.  
**Prior.** “Change identities proved. General two-sided product moments refuted.” P48 §§4.1, 6.10, `docs/formalization.md:2263`, `Proofs/Elementwise.lean:974–979`.  
**Route. P.** Establish a conditional product-energy lower bound for the executed primitive, with a graph-readable independence or shared-input moment premise.

### 20. use-sum noncancellation beyond the sample — `USE_SUM_NONCANCELLATION_BEYOND_SAMPLE`, `assumptions.py:1313`

**Statement.** The coherent part of a per-example mean over uses retains a fixed share of one use’s contribution across sizes and training.  
**Readers.** `solve.py:3612–3626,3756` attaches it beside rank 21 for live trained uses with growing or unresolved position, copy or own-gradient counts. `rules.py:652` and `solve.py:3629–3637` read it for the coherent mean and loss-position normalization. This qualifies stored-gradient and tested-update rows.  
**Check.** Rank 21 can detect alignment at the base sample. A positive sign-flip result gives no width-uniform lower share.  
**Prior.** “Mean-position factor derived. Uniform coherent fraction remains stated.” `docs/todo.md:208,639`, `docs/findings_log.md:409`, P48 §§1, 6.7 and P161’s conditional action decomposition.  
**Route. P.** Bound a common projected component of the use mean below, and bound its residual variance above, after the actual mean-loss scaling.

### 21. use-sum noncancellation — `USE_SUM_NONCANCELLATION`, `assumptions.py:1323`

**Statement.** On declared data at base init, per-example use contributions align beyond the independent sign-symmetric null.  
**Readers.** Same live-use count trigger as rank 20 at `solve.py:3612–3626,3756`. It supplies init evidence for the coherent stored-gradient reading.  
**Check.** `validate.py:2601–2649` pools per-example Gram contributions and compares \(\|\sum g_u\|^2/\sum\|g_u\|^2\) to sign flips. It requires declared inputs and targets, supported execution and multiple units. Failure to reject the null is **partial**. A single unit is unmeasured.  
**Prior.** “Base-init oracle implemented. Position-layout coverage is conservative.” `docs/todo.md:147–148,208,639`, `docs/findings_log.md:409`.  
**Route. C.** Recover exact position and copy units from the executed layout, then apply the existing null to the same units the rule sums.

### 22. contraction forward moments — `CONTRACT_FORWARD_MOMENTS`, `assumptions.py:753`

**Statement.** Conditional on the common input, the contraction rows have finite moments, isotropic first-row second moment, and a second-row trace with uniform two-sided scale bounds.  
**Readers.** `primitives/contract.py:134–152` attaches it on the CLT forward branch when `_coherent` is false, beside the distinct product-law premise. It backs the init score row and its downstream reads. Same-input or recognized coherent contraction uses a different row.  
**Check.** `_distinct_sources` at `primitives/contract.py:154–155` certifies the product-law premise when applicable. Conditional isotropy, trace and bounds remain separate obligations.  
**Prior.** “Conditional contraction identity and Gaussian specialization proved. Automatic coverage remains conditional.” `docs/formalization.md:854,1679–1680`, `Proofs/AttnCond/Contract.lean:53,154`, `Proofs/AttnCond/Gaussian.lean:91,170`.  
**Route. D.** Match independent Gaussian projections of the same certified input to the existing specialization, including the input norm bounds.

### 23. spread attention — `SPREAD_ATTENTION`, `assumptions.py:1523`

**Statement.** At base init, sampled unmasked scores are finite and their within-row variance is consistent with the derived score mean square.  
**Readers.** `primitives/attend.py:49,63–72`, `softmax.py:69`, `sink_softmax.py:61` attach it on those primitive uses. It backs init key averaging and the scale interpretation used for probability and derivative rows.  
**Check.** `validate.py:2469–2532` locates and deduplicates actual normalizers, samples rows with at least two unmasked keys, and uses a corrected one-sided lower confidence bound on the log mean-square ratio. Excess variance or a nonfinite unmasked score refutes. `model.undeclared` gates data-dependent inputs; weight-only or unsupported sites can be unmeasured.  
**Prior.** “Init variance check can refute. Aggregate and pointwise spread are distinct.” P42/P49, `docs/todo.md:147–148,504–506`, `docs/formalization.md:126–129,168`.  
**Route. C.** Use the check for the sampled score regime and make pointwise weight and derivative claims read their own evidence.

### 24. spread attention beyond the sample — `SPREAD_ATTENTION_BEYOND_SAMPLE`, `assumptions.py:1504`

**Statement.** Aggregate averaging needs \(K_{\rm eff}=\Theta(K)\); pointwise softmax readings need all visible probabilities comparable to \(1/K\) and a noncancelling centered cotangent.  
**Readers.** Emitted beside rank 23 at the same Attend, Softmax and SinkSoftmax sites. It backs the aggregate attention row, per-entry weights and VJP/change rows, including trained score-dependent updates.  
**Check.** Rank 23 checks a weaker base-init statistic. No registered all-row, all-size or trained weight-floor and cotangent check.  
**Prior.** “Pointwise derivative criterion proved. Critical-rate trained spread refuted.” P49 and `p49-retry.md`, `docs/findings_log.md:1349,1366`, `docs/formalization.md:126–129`, and `Proofs/SpreadAttention.lean`.  
**Route. P.** Certify a bounded score-range regime and a centered-cotangent margin over the target rays. Apply the weaker effective-count bound to aggregate-only rows.

### 25. operand coordinates uncorrelated — `UNCORRELATED_COORDINATES`, `provenance.py:854`

**Statement.** A fixed contracted dimension is read as uncorrelated even though lineage repeats a source entry along it.  
**Readers.** `primitives/contract.py:193–200` declares the fixed contracted coordinates. `provenance.py:1033–1055` states the premise where repeated lineage is found. `solve.py:7002` adds it to the derivation. Init contraction moment and score row.  
**Check.** Lineage detects repetition. It merges cases such as orthogonal rotation and literal copying that have different covariances.  
**Prior.** “Lineage detects a shared source. Covariance still conditional.” `docs/findings_log.md:293,323,864`, `tools/formalization_map.py:499`, and conditional-moment declarations in `Proofs/AttnCond/`.  
**Route. D.** Carry the fixed-axis Gram of supported linear maps and copies through the trace, and read the actual contraction against that Gram.

### 26. traced power laws along width — `traced_power_law`, `assumptions.py:542–549`

**Statement.** The widths, scalars and loaded-table RMS readings continue the power laws inferred from the requested builds.  
**Readers.** `frontend.py:1178` puts this on `Graph.stated` for each inferred axis with a distinct third build. `solve.py:7001` collects it. It backs the extents, scalar factors and initial scales consumed by all rows using that axis. Init and trained input to the derivation.  
**Check.** `frontend.py:2911–2959` fits the pair and refuses inconsistent third values, zeros/sign changes, and unsupported rounded scalars. It allows the implemented rounding and rounded-extent rules. `frontend.py:1208,1726` checks graph/module agreement on the built example.  
**Prior.** “Checked on traced builds. An off-sample clamp can pass.” `tools/formalization_map.py:304–306`, `docs/todo.md:282–291`. No general Lean theorem for a Python build family.  
**Route. F.** Finite observations leave an arbitrary off-sample build function unspecified. An explicit symbolic size family can replace the extrapolation premise for supported expressions.

## Ranks 27–42

### 27. attained divisors — `attained_divisors`, `assumptions.py:383–388`

**Statement.** A forward scale appearing in a denominator attains its claimed order wherever the quotient is used.  
**Readers.** `solve.py:934–978,4965–4968` finds negatively read forward scales whose maximal envelope lacks an attained alternative on some region and adds the premise globally. It backs relative-change, inverse-norm and other quotient rows, at init or training as the divisor is read.  
**Check.** The forward-attainment sweep can discharge sites with a covering lower alternative. For remaining sites the code reports the premise.  
**Prior.** “Upper-only divisor gap remains. Two-sided coverage must account for alternatives.” `docs/formalization.md:803–867,2297–2303`, `nondeg.md`, P166, and the quotient reading in `primitives/norm.py:156–174`.  
**Route. D.** Certify an attained denominator on every active envelope region, or carry the quotient as one-sided where the lower divisor is missing.

### 28. tested-use noncancellation — `TESTED_USE_NONCANCELLATION`, `assumptions.py:1288`

**Statement.** A sign-like update’s tested action attains a fixed fraction of its predicted RMS and exceeds a fixed fraction with width-uniform positive probability.  
**Readers.** `rules.py:393–406` attaches it on sign structure with growing contracted fan. `primitives/linear.py:239–244`, `depth_read.py:195–200` and `rulelang/semantics.py:451–454` attach it to tested action reads, including transposed use and the short-convolution rule. It backs the update/delta rows and the grown backward action where read, hence LR.  
**Check.** No registered check. `probes.py:520,585` reads responses. A single draw may cancel within the stated law.  
**Prior.** “Second-moment and fixed-probability bounds proved for qualified coordinates. Samplewise claim refuted.” P41, P48 §§6.5, 6.7, P161, `docs/findings_log.md:1411`, `Proofs/SignStein.lean:14–24`.  
**Route. P.** Show a second- and fourth-moment bracket for the actual conditional tested action, including dependence and zero-gradient atoms.

### 29. declared P_eff — `declared_positions`, `assumptions.py:560–571`

**Statement.** The sign-like gain uses the declared effective position count, fixed along every undeclared axis.  
**Readers.** Same sites and growing sign-contraction trigger as rank 28. `primitives/linear.py:47–52` can read separate forward and transposed position declarations. It backs the fluctuation/coherent gain terms and LR, with routed counts where the use reads them.  
**Check.** Counts and layouts are checked structurally as applicable. The declared count’s agreement with the actual response is unregistered.  
**Prior.** “Gaussian covariance count proved. Graph position count can understate it without bound even at fixed \(P\).” `docs/todo.md:498,312`, `docs/findings_log.md:2982`, P161, `Proofs/SignStein.lean:28`.  
**Route. C.** Check a declared count against an interval for the response-based effective count on the executed use and data law.

### 30. attainment step undetermined — `TRAINED_ALIGNMENT`, `onset.py:62`

**Statement.** The step-2-and-later recurrence reads trained alignment from the first update, while the physical step attaining that alignment is undetermined.  
**Readers.** `onset.py:964–985` states it where aligned and init-coherence fixed points differ, and qualifies orders when the init-coherence comparison refuses. `onset.py:690–732` and `solve.py:3332–3347` attach it to the affected updates, op changes, gradient reports and gradient-coupled decay. `gradient_rests` feeds range and compounding. Trained transient use. LR and ε have separate peak and smallest-gradient reads.  
**Check.** Comparing recurrences identifies dependence on alignment. It supplies no finite-time lower witness.  
**Prior.** “Attainment step open. Regular-oracle bounds proved separately.” `docs/todo.md:119–120,185–187,305–308,582`, P48 §6.3, `p59.md`, and the conditional long-training results in `docs/formalization.md:1486–1499`.  
**Route. P.** Prove a lower recurrence for the built component that reaches the aligned order within a width-independent number of steps on a supported path.

### 31. eps below the trained gradient — `EPS_BELOW_TRAINED_GRADIENT`, `assumptions.py:813`

**Statement.** ε sized at a smaller onset gradient falls relative to the trained damping quantity on a growing ray, changing its effective training share.  
**Readers.** `solve.py:3025–3100` reads the eligible gradient orders and sizes ε. `solve.py:3328–3331` attaches it per parameter when the trained gradient is above the sizing gradient on some ray. It qualifies the ε column and numerical interpretations that compare ε with roundoff or cancellation residue. Trained numerical regime.  
**Check.** The exponent comparison is derived. No registered check locates the absolute width window where the tuned ε matters.  
**Prior.** “Exponent mismatch detected. Finite-base ε transfer remains conditional.” `docs/findings_log.md:70,91`, `docs/todo.md:114–120`, `mhc_eps.md`, P165 and P168.  
**Route. P.** Bound the attained gradient-to-ε ratio over a stated width window and use that bound to qualify the rendered ε.

### 32. head-averaged scores — `HEAD_AVERAGED_SCORES`, `assumptions.py:1568`

**Statement.** Scores, changes and shares are read as mean squares along a growing retained axis with fixed contraction size.  
**Readers.** `primitives/attend.py:32–36,63–72` attaches it if an upstream score contraction has a retained growing axis whose contracted size is fixed along that axis. It backs score and weighted-value reads at init and training scale.  
**Check.** The axis test is structural. No registered convergence or uniform-head check.  
**Prior.** “Fixed-step canonical-SGD head averages shown in P43. Uniform maxima refuted. Positions and other optimizers remain open.” `docs/todo.md:504–506`, `docs/findings_log.md:1381,1389`, `docs/formalization.md:130,778,2232`, `Proofs/HeadScores.lean:8`.  
**Route. P.** Prove fixed-step mean-square convergence across retained heads for an executed optimizer beyond canonical SGD.

### 33. common part of copy sum at scaled_dot_product_attention_key_shared — `COPY_COMMON_PREFIX` and `_copy_stated`, `solve.py:6846–6857`

**Statement.** Once a relevant downstream weight moves, the shared-key copies’ gradients are read as acquiring a nonzero common part that adds coherently.  
**Readers.** `provenance.py:1950–1975` marks the shared-key site and `primitives/expand.py:91,190` selects the trained coherent branch. `solve.py:6604,6860–6895` attaches it globally and per parameter when removing that site changes a trained gradient order or the comparison refuses. `onset.py:735–752` carries the site into transient orders. Trained K gradient and upstream update rows.  
**Check.** Structure finds a trainable path capable of building a common part. Ablation identifies dependence on the branch. Neither establishes its lower energy.  
**Prior.** “Init GQA copy reading agrees with TP. Trained common-part magnitude open.” `docs/formalization.md:1896–1899,2525`, `docs/findings_log.md:377,1017`, `Proofs/RuleCheck/Lower.lean` (`backward_expand_sound`).  
**Route. P.** Derive the first nonzero common key cotangent for an executed GQA step, with a lower bound after the key projection and normalization.

### 34. common part of copy sum at scaled_dot_product_attention_value_shared — `COPY_COMMON_PREFIX` and `_copy_stated`, `solve.py:6846–6857`

**Statement.** Once a relevant downstream weight moves, the shared-value copies’ gradients are read as acquiring a nonzero common part that adds coherently.  
**Readers.** Same attachment machinery as rank 33 at `provenance.py:1950–1975`, `primitives/expand.py:91,190`, `solve.py:6604,6860–6895`, and `onset.py:735–752`. Here the V gradient and its upstream update rows receive the coherent contribution. Trained use.  
**Check.** Structural eligibility and the single-site order ablation are available. The common V cotangent’s size remains unregistered.  
**Prior.** “Resolved copy rule proved conditionally. Training-built value mean remains open.” `docs/formalization.md:1896–1899,2525`, `docs/findings_log.md:377,1017`, `Proofs/RuleCheck/Lower.lean`.  
**Route. P.** Derive the leading common value cotangent through the weighted-value read and output projection, with a bound relative to copy noise.

### 35. symmetric activation input — `SYMMETRIC_ACT_INPUT`, `assumptions.py:1718`

**Statement.** The preactivation’s init law is symmetric for paired activation lower bounds; the ReLU6 reading additionally needs the specified fourth moment.  
**Readers.** `claims/positivity.py:1368–1372` maps activation attainment readings to the premise. `claims/attainment.py:234–244` collects it at eligible sites lacking a certificate. `solve.py:4969` appends it when forming the derivation. Init forward lower bounds, including divisor and nondegeneracy inputs where those depend on the activation.  
**Check.** `measurable.py:269` certifies applicable sign flips on growing slices. A shift, skew or failure of slice coverage leaves the premise open. The symmetry certificate alone does not give ReLU6’s fourth moment.  
**Prior.** “Paired-law lower bounds proved. Automatic discharge on certified flips.” `Proofs/ActLower.lean:55,110,131`, `docs/formalization.md:803–867,879`, and `claims/act_lower.py:41–43`.  
**Route. D.** Extend the sign-flip certificate through justified affine and gating paths, carrying the extra moment certificate separately.

### 36. integrable normalised read — `INTEGRABLE_READ`, `primitives/delta_rule.py:142`

**Statement.** The bulk-head exponent for gradients through a normalized scan output requires a finite inverse-square read moment.  
**Readers.** `primitives/delta_rule.py:440,480–493` includes it for a delta-rule use, even when a downstream normalizer’s consumer condition is absent. Its substantive reader is the backward gradient through a normalized scan output, especially the first position of a head. Init moment and optimizer sizing, especially gradient-linear steps.  
**Check.** `primitives/norm.py:703,836` has a TP normalizer-tail guard with structural tests and refusals. At position zero the undamped scalar score can have density at zero. A positive fixed ε makes the regularized derivative bounded. The guard and premise have different scopes.  
**Prior.** “Undamped inverse moment fails at position zero. Fixed-ε derivative limit proved. Option B recommended by the referee for particle estimation.” `docs/todo.md:201`, `docs/findings_log.md:6,562,675`, P141 and P151 §§1, 4, 5 and owner decision.  
**Route. P.** Derive ε-regularized gradient moments for the early positions and attach the inverse-moment obligation only to consumers that actually use the undamped approximation.

### 37. independent scan inputs — `INDEPENDENT_INPUTS`, `primitives/delta_rule.py:128`

**Statement.** The init predictor reads q, k, v, write strength and decay as independent by position, with isotropic key second moment.  
**Readers.** `primitives/delta_rule.py:319–331,480–493,790` attaches it when channel-law tracing cannot certify the slot sources and widening conditions. It backs the init state/read RMS prediction.  
**Check.** The graph check inspects channel-law chains, their origins, growing key fan-ins and widening after source sharing. A fixed bottleneck can preserve correlations or anisotropy and leave it stated.  
**Prior.** “Conditional channel-law cases derived. Exact traced joint law open.” O5 in `docs/todo.md:19–24,638–645`, `docs/findings_log.md:185,1833`, P128, `attnkernel.md`, `delta2.md`, and `Proofs/Recurrence/Identities.lean:70`.  
**Route. D.** Export the shared-source conditional Gram from traced projections and invoke the existing moment laws only when that Gram supplies their hypotheses.

### 38. effective memory — `EFFECTIVE_MEMORY`, `primitives/delta_rule.py:71`

**Statement.** The scan reads the minimum of sequence length, a Θ(1) decay horizon and a Θ(\(d_k\)) erasure horizon where applicable.  
**Readers.** `primitives/delta_rule.py:154–161,440,480–493,495–509` states it for decay or erasure and reads the horizon in state/read, change and backward memory sums. It backs init and trained-sum orders.  
**Check.** `primitives/delta_rule.py:583–621` checks structural decay-gap certificates and reports gaps or refused growing erasure regimes. The erasure transition has its own \(\beta\|k\|^2\) condition. It cannot establish centered isotropic effective rank from shape alone.  
**Prior.** “Centered iid rank law proved with scope repairs. Operational trained memory remains conditional.” P54, `docs/findings_log.md:150,2396`, `docs/todo.md:638–645`, `Proofs/Recurrence.lean:340–364`.  
**Route. P.** State the executed horizon in terms of a certified key covariance rank and contraction gap, and prove the response-energy formula for that class.

### 39. first-order change — `FIRST_ORDER_CHANGE`, `primitives/delta_rule.py:88`

**Statement.** The scan’s single-input perturbation terms capture its change order when joint higher-order input changes are controlled.  
**Readers.** `primitives/delta_rule.py:216–246,440,480–493` attaches it on delta-rule uses. Its reader is the trained change unroll over q, k, v, β and decay, using per-slot responses.  
**Check.** The rule enforces relevant transition-scale requirements and can compare input-change orders. No registered check bounds the realized joint remainder; comparable input orders alone do not establish leading-term attainment.  
**Prior.** “Unroll and path rules formalized. Two-sided aggregate change still conditional.” `Proofs/Recurrence.lean:36–76`, `claims/recurrence.py:628–639`, `docs/formalization.md:445–490`, P48 §6.10 and P128.  
**Route. P.** Bound the mixed perturbation remainder of the executed contraction scan relative to a certified surviving first-order term.

### 40. uncorrelated scores — `UNCORRELATED_SCORES`, `primitives/delta_rule.py:50`

**Statement.** The init scan uses CLT sums for key/value channels and memory scores where the corresponding terms are uncorrelated.  
**Readers.** `primitives/delta_rule.py:440,480–509,909–918` attaches it on scan uses and directly to memory, read and erasure accumulation rows. `:637–678` derives some coherent alternatives, including shared-input and self-read cases. The stated premise primarily backs init moments and precision accumulation.  
**Check.** Graph provenance can select coherent sums. It does not generally identify the across-position input Gram.  
**Prior.** “P52 gives the conditional overlap correction. P53 makes trained alignment a conditional upper reading.” `docs/todo.md:638–642`, `docs/findings_log.md:1833`, `Proofs/Recurrence.lean:123–129`, `Proofs/Recurrence/Identities.lean:70,148`.  
**Route. D.** Carry an overlap certificate into the scan so the rule can select CLT, mixed or coherent memory energy from the actual input family.

### 41. pooled gate energy — `POOLED_GATE_ENERGY`, `primitives/delta_rule.py:118`

**Statement.** Where a gate’s channel law is unresolved, pooled gate moments stand in for the channel-by-channel init state energy.  
**Readers.** `primitives/delta_rule.py:303–316,480–493,790` attaches it if `gate_laws` returns `None` for a decay or, with erasure, a write-strength gate. It backs the init RMS **constant** prediction.  
**Check.** The channel-law analysis detects supported chains and shared-source obstructions. Persistent unequal channels can move the pooled result.  
**Prior.** “Channel-law correction derived for supported chains. Traced LMs still hit pooled fallback.” `docs/todo.md:19–24`, `docs/findings_log.md:185`, P128 and `row0.md`. Recurrence energy identities supply the conditional formulas.  
**Route. D.** Recover the per-channel gate law for the traced embedding/projection cases and average the channel energies after the geometric sum.

### 42. write/erasure path noncancellation — `WRITE_ERASURE_NONCANCELLATION`, `primitives/delta_rule.py:288`

**Statement.** The leading write and erasure terms of the key, β and decay gradients retain a nonzero combined scale.  
**Readers.** `primitives/delta_rule.py:264–294,480–493` attaches it on erasing scans. It backs the combined key, β and decay backward rows at init and training scale.  
**Check.** `primitives/delta_rule.py:583–621` reports the exact self-key case where \(q=k\) and \(\beta\|k\|^2=1\), making the output the value and the key gradient zero. General residual cancellation is unregistered.  
**Prior.** “Path identities proved. Exact self-read cancellation proved.” `Proofs/Recurrence/Identities.lean:148`, `Proofs/Recurrence.lean:180,244,281`, P141 and `delta2.md`.  
**Route. C.** Compare the executed prediction-error cotangent with the separate path energies, using the self-read case as a known refutation.

## Ranks 43–60

### 43. orthogonal_flat_spectrum — `FLAT_SPECTRUM`, `calculus.py:1554`

**Statement.** The counted nonzero directions have comparable singular values, so counted rank gives the read scale.  
**Readers.** `calculus.py:2177–2186` attaches it when the orthogonalizer requires flat spectrum, subject to the rank-one branch. `calculus.py:2630–2639` attaches it for flat Rotated/SOAP. `solve.py:3373–3389` carries rank/spectrum premises into uncertified flat grown operators. `primitives/feature_softmax.py:240–259` and `route.py:931–957` cite it in validation diagnostics. It backs flat action, LR and some operator rows.  
**Check.** `probes.py:635` and `newton_schulz.py:281` give effective-rank and spectrum diagnostics. No registered flatness test.  
**Prior.** “Flat action and spectral bounds proved conditionally. Counted rank alone is insufficient.” P159/P160, `matrixopt.md`, `docs/findings_log.md:2921,2942`, `Proofs/Updates.lean:209–220`.  
**Route. P.** Bound the energy and mass in the useful singular band under a certified gradient law, and read that band in place of full flatness.

### 44. orthogonal saturated Newton-Schulz branch — `orthogonal_saturated_branch`, `newton_schulz.py:156–170`

**Statement.** A fixed fraction of counted damped singular values lies in the input window that the executed fixed-step quintic maps into its saturated band.  
**Readers.** `newton_schulz.py:271` selects the statement for the polar branch. `calculus.py:2161–2186` attaches it for the selected orthogonal update. `solve.py:3373–3389` can carry it into grown-operator bounds. It backs trained action/LR and its finite-rank crossover diagnostics.  
**Check.** `spectrum_status` at `newton_schulz.py:281` evaluates the band on supplied singular values. The rank-window inequality gives a structural ceiling. No registered user-module check.  
**Prior.** “Quintic band and rank window proved. Fixed-K saturation at unbounded counted rank refuted.” P48 §6.12, P159/P160, `docs/findings_log.md:4496`, `Proofs/StepShare/RankWindow.lean:10–74`.  
**Route. C.** Check the useful damped singular mass in the fixed-K window and select the supported branch using that condition.

### 45. post-filter normalisation memory class — `POST_FILTER_NORMALISATION_MEMORY`, `calculus.py:2017`

**Statement.** A post-filter normalized transform uses its declared memory class, conditional on its own centered stationary response and integrated covariance.  
**Readers.** `calculus.py:243–263` attaches it whenever `normalises_after_filter` is true. This includes orthogonal transforms and applicable undamped or constrained wrappers. `solve.py:3301–3304` carries it to the parameter. Schedule use for batch/duration LR and associated ε, decay and β-clock interpretation where the schedule reads those fields.  
**Check.** `sde.py:450–478` checks whether the executed filter tails follow declared clocks. No registered test of susceptibility and integrated covariance; zero susceptibility on Rademacher sign noise is an explicit obstruction.  
**Prior.** “Oddness, scale and centering results proved for specified laws. General schedule transfer open.” `docs/findings.md:601`, `docs/formalization.md:394–444`, P91–P94, `muon_r2.md`, `Proofs/PostFilter.lean:74`.  
**Route. P.** Derive nonzero stationary susceptibility and finite positive integrated covariance for the shipped filter and normalized transform under a declared innovation law.

### 46. row-space share — `ROW_SPACE_SHARE`, `capture.py:167`

**Statement.** The update row space carries a width-uniform positive share of the tested input energy.  
**Readers.** `capture.py:284–295,392–431` attaches it on the flat branch of a capture obligation when the step keeps the modeled row space. `solve.py:3342–3347` collects the certificate premises. `capture.py:159–175` also supplies the rank/share rise factor. It backs trained LR action and crossover diagnostics.  
**Check.** The certificate derives rank and frame dimensions where possible. It needs an overlap or frame lower bound to guarantee the energy share.  
**Prior.** “Exact leverage/action identities proved in qualified cases. \(m\ge T_{\rm eff}\) alone fails.” P149, P159, P160, `docs/formalization.md:339–358`, `Proofs/Capture.lean:268`.  
**Route. C.** Check actual covariance-weighted projector overlap and report a failing share even when counted rank is correct.

### 47. orthogonal input-covariance capture — `ORTHOGONAL_INPUT_CAPTURE`, `calculus.py:2066`

**Statement.** The executed damped orthogonal update captures a Θ(1) fraction of the input covariance action used to size LR.  
**Readers.** `calculus.py:2167–2186` supplies it for an orthogonalizer with an executed-op proof. `calculus.py:243–249,834` weakens the premise when an outer step changes the action. `solve.py:3338–3347` and `capture.py:392–466` attach own-input, population, persistence and depth obligations. Trained LR and linked decay.  
**Check.** Structural capture certificates cover some frame and null cases. General executed capture is unregistered. The input-span and filtered-gradient row-space overlap may vanish.  
**Prior.** “Executed frame/capture inequalities proved with explicit geometry. Universal input capture refuted.” P48 §6.9, P159/P160, `docs/formalization.md:339–358`, `Proofs/Capture.lean:268`.  
**Route. P.** Prove a positive covariance-weighted capture bound that survives the executed filter and damping under a declared frame and history law.

### 48. damped normalisation floor — `NORMALISATION_FLOOR`, `capture.py:129`

**Statement.** The filtered gradient keeps \(\|Y\|_F/(\|Y\|_F+\varepsilon)\) bounded away from zero.  
**Readers.** `capture.py:284–316,456` attaches it to row-space/frame, dictionary, centered-population and depth capture branches where those premises apply. `solve.py:3342–3347` gathers the obligations. It supplies the damping part of trained LR action and rank-window interpretation.  
**Check.** No registered history-wide floor check. The ratio can be computed directly given the executed filtered gradient and ε.  
**Prior.** “Floor characterized by a positive relative Frobenius limit when damping is positive.” P160, `Proofs/StepShare/DampingFloor.lean:10`, `docs/formalization.md:339–358`. Filtered histories can cancel, as in P48 §6.8.  
**Route. C.** Check the executed filtered Frobenius ratio on the intended history window, with a declared lower margin.

### 49. inits held on joint rays — `HELD_INITS`, `solve.py:5532`, built at `:3995–3999`

**Statement.** Held inits use the product of their single-axis rules on joint rays, with joint LR and multipliers solved conditional on those inits.  
**Readers.** `solve.py:3946–3992,3760` attaches it globally and to held parameters that lack a certified joint maximum or another recorded held verdict. `:5457` floats eligible inits through the certified atlas. It directly backs `init_std` or `multiplier` and the joint update rows that read the pin.  
**Check.** Atlas, bound and sampled-ray evidence can derive, bound or flag individual pins. Sampling cannot settle every joint maximality region.  
**Prior.** “Partial atlas certificates. One gate pin removed in P149’s case only.” Task 117, `docs/todo.md:301–303,362`, `docs/findings_log.md:348`, P149, `docs/formalization.md:2266,2695–2735`.  
**Route. D.** Allow the held init to float while the certificate tracks the same built-share and grown-start regimes over every reachable cone cell.

### 50. grown-map near identity — `GROWN_MAP_NEAR_IDENTITY`, `assumptions.py:866`

**Statement.** All grown block Jacobians obey \(\|A_l^{(L)}-I\|\le K/L\) on one depth-uniform event.  
**Readers.** `solve.py:6995–7016` attaches it when a growing stream update has `PROP_GROWN`. `primitives/residual.py:52–61,107` and `solve.py:7041–7054` apply the per-block tested-action budget where available. It backs the trained propagated-change and residual-factor rows, including the compounded response.  
**Check.** The solver’s tested \(L^{-1}\) budget is a necessary check on a narrower quantity. The full Jacobian also includes init factors, trained step operators and sandwiched gate changes.  
**Prior.** “Deterministic sufficient budgets and forced-response bound proved. Engine hypotheses remain open.” `docs/todo.md:723–730`, `docs/formalization.md:2681–2690`, P143, `Proofs/GrownMap.lean:34–47`, `Proofs/HDepth/ForcedResponse.lean:218`.  
**Route. P.** Certify the actual full Jacobian against the sufficient block budget, including the gate perturbation and each executed step component.

### 51. grown-map attainment — `GROWN_MAP_ATTAINMENT`, `assumptions.py:861`

**Statement.** The nondegeneracy reading attains the coherent grown-map sum across depth.  
**Readers.** `solve.py:7014–7016` attaches it globally when nondegeneracy is requested and a growing stream has a grown contribution. `bounds.py:97–101` labels a dominant grown-stream change upper-only under the premise; `nondegeneracy.py:180` names its reader. It backs trained stream and residual-factor lower rows.  
**Check.** No registered forcing-coherence check. Near-identity transport permits alternating block forcing to cancel.  
**Prior.** “Near-identity alone refuted as an attainment proof. Conditional forcing-cone bounds proved.” P48 §§4.5, 6.11, P143, P150, P162, `docs/formalization.md:2322,2688,2842`, `Proofs/HDepth/ForcedResponse.lean:164`.  
**Route. F.** General forcing coherence depends on the run and loss. An invariant cone or declared common-component lower bound gives a restricted certificate.

### 52. depth coherence policy — `DEPTH_COHERENCE`, `assumptions.py:853`

**Statement.** Untied init-map propagation reads the independent depth sum under HDEPTH and HORTH.  
**Readers.** `rules.py:273–283` selects coherence by channel and tying. `solve.py:7006–7008` attaches the premise when a growing stream carries `PROP`; `solve.py:8066` and `primitives/depth_stack.py:44` also describe conditional trained depth reads. It backs stream, residual-change and depth-transport rows.  
**Check.** Tying and identical writes can be found structurally. The generic gradient-generated joint history is outside the symmetry certificate.  
**Prior.** “Sign-symmetric gain-free cases proved. P158 obtains HORTH from the specified joint Gaussian law with statement fixes. General trained coherence undetermined in P162.” `hdepthNL.md`, `hdepthT.md`, `prenormhdepth.md`, `docs/formalization.md:1762,2660–2679,2841`, `Proofs/TrainedDeep/Sym.lean:232`.  
**Route. P.** Prove HORTH and a depth-uniform init-map prefix bound for the same loss-generated history in a supported pre-norm stack.

### 53. structural depth depth — `structural_depth`, `assumptions.py:552–557`

**Statement.** The `depth` axis grows by repetition of the traced block with identical operations.  
**Readers.** `frontend.py:1125,1179` attaches the statement to stack axes identified by `repeated_blocks`; `solve.py:7001` collects it. It backs counts, tying and repeated-block rows for init, changes and stored gradients.  
**Check.** `frontend.py:2638` checks repeated structure between the supplied base and deeper builds. A hidden depth-dependent scalar or branch outside the observed traces can escape.  
**Prior.** “Observed repetition checked. Hidden depth dependence remains a premise.” `tools/formalization_map.py:307–309`, `docs/todo.md:282–291`, `docs/formalization.md:1886–1899` for the resolved repeated-block rules.  
**Route. F.** Finite traces cannot force a general Python builder to be depth-parametric. An explicit repeated-body representation with symbolic depth makes that property derivable for supported builders.

### 54. `Stated(name='grown update operator` — truncated export of `assumptions.py:887–927`

**Statement.** An executed step’s RMS operator norm, including the applicable transform, retraction and decay components, is read within the trained tested-action budget.  
**Readers.** `rules.py:409–422` emits sign, independent or fractional-coherence statements on grown-map uses when their gain is neither decided by the ceiling nor refuted by the floor. `solve.py:6939–6957,3353–3389` adds descriptor assumptions and applicable retraction and decay statements to their parameters. Trained `PROP_GROWN` and depth-transport use. The base `GROWN_UPDATE_OPERATOR` at `assumptions.py:881` is a `Decided` label at `solve.py:3393–3404`. `P156-engine-script.py:34` splits serialized statements at the first colon, so the ranked token cannot recover variant-by-section counts.  
**Check.** The solver can derive a Frobenius-ceiling or descriptor operator bound, or fail the tested gain against a deterministic floor. No registered full-step operator check.  
**Prior.** “Deterministic bounds proved. General sign, retraction and decay operator premises remain conditional.” P48 §§4.2, 6.9, `matrixopt.md`, `docs/todo.md:723–730`, `Proofs/GrownMap.lean:10–26`.  
**Route. P.** Bound each executed operator component over the same depth/history event needed for the block bound, beginning with an optimizer whose transform already has a history-wide bound.

### 55. activation alignment — `ACTIVATION_ALIGNMENT`, `assumptions.py:574`

**Statement.** A growing contraction involving activation changes uses the declared coherence, from independent CLT to aligned LLN.  
**Readers.** `rulelang/__init__.py:464–483` emits it for growing `activation_gain` reads and weighted-product changes. Call sites are `primitives/contract.py:138`, `attend.py:150`, `depth_read.py:81`, `hyper_residual.py:53`, `mix.py:155`, `route.py:323`, `delta_rule.py:231–232,917`, and the short-convolution window at `shortconv.py:55–57`. It backs trained contraction, change and accumulation rows.  
**Check.** Counts and exact repetition can be read structurally. Realized partial alignment is unregistered.  
**Prior.** “Coherent upper bounds and special cases proved. Generic trained attainment remains conditional.” P48 §§4.3, 6.10, P53 and P161, `docs/findings.md:92`, `docs/formalization.md:1909–1915`.  
**Route. P.** Derive a common-component plus fluctuation reading for one executed contraction with a certified joint input/change law.

### 56. uncorrelated copy gradients — `UNCORRELATED_COPY_GRADIENTS`, `assumptions.py:716`

**Statement.** Separated, centered copy cotangents read by a readout are pairwise uncorrelated, giving a square-root copy gain.  
**Readers.** `primitives/expand.py:91,190` reads the separated-copy CLT branch. Growing broadcast sums in `primitives/bias.py:137`, `gain.py:87`, `norm.py:177`, `lerp.py:73`, `residual.py:118`, `depth_read.py:153` and `sink_softmax.py:103` read it on their independent branch. `provenance.py:1246–1390` carries it into live gradients. It supplies the init or centered-noise component of backward and parameter-gradient rows.  
**Check.** `provenance.copy_sums` distinguishes identical, separated and upper-only cases. Separation and zero mean alone leave pairwise covariance open.  
**Prior.** “Identical-copy and conditional expand rules proved. Separated-copy covariance remains stated.” `docs/todo.md:431–432`, `docs/findings_log.md:377,864,1017`, `docs/formalization.md:1896–1899,2525`.  
**Route. D.** Prove separation using the actual copy-index lineage and an independent source or a measure-preserving per-copy sign flip.

### 57. coefficient-gradient independence — `COEFFICIENT_GRADIENT_INDEPENDENCE`, `assumptions.py:771`

**Statement.** A coefficient’s coordinate-summed gradient reads the multiplied vector’s noise as independent of its cotangent at init, and the trained branch allows full alignment.  
**Readers.** `primitives/attend.py:154–156` for probabilities, `depth_read.py:132` for independent source-coefficient reads, `hyper_residual.py:94` for mixing/write entries, `mix.py:246` for mix coefficients and `route.py:354` for route scores. The routing-weight variant at `assumptions.py:1393` entails it. Live gradient readers inherit it through `provenance.py:1246–1390`. Backward init and trained use.  
**Check.** No registered joint-law check. Known exact null directions or a conditional independence certificate can settle special cases.  
**Prior.** “Conditional coefficient-gradient scaling proved. Executed general covariance open.” `Proofs/StreamMix.lean:91–100`, `docs/formalization.md:148–174,445–490`, P48 and the mHC-specific `sinkhorn.md` / P165 results.  
**Route. P.** Derive conditional covariance for one coefficient VJP with a fresh cotangent component and a separately bounded component built from its multiplied vector.

### 58. attained change not cancelled — `attained_change_uncancelled`, `assumptions.py:391–398`

**Statement.** An attained change used as a lower witness survives other parts that may be of the same or higher order.  
**Readers.** `solve.py:1263–1284,4170` states it for a non-ratio regime read met through an attained change when forward attainment alone cannot meet it and strict domination fails. It also attaches for requested non-lazy own-change witnesses, globally and on nearest parameters. Trained lower rows.  
**Check.** `solve.py:1327–1341` proves strict separation on all relevant axes where it holds. Co-leading terms leave the check open.  
**Prior.** “Strict-order case derived. Co-leading cancellation remains stated.” `docs/todo.md:611`, P48 §§1, 6.1, P60-retry §§207–231, `docs/formalization.md:2297–2352`.  
**Route. D.** Identify leading terms in distinct certified parity, support or innovation subspaces and use the protected projection as the lower witness.

### 59. correlated operands do not cancel — `NONCANCELLING`, `provenance.py:792`

**Statement.** Shared-source operands retain the usual leading sum/product exponent where the engine uses that exponent despite the dependence.  
**Readers.** `provenance.py:861–864,1045–1056` emits it when a relationship is unresolved or a growing coherent average still reads the products. `solve.py:7002` collects it. Init forward scales of sums, products and averages, with propagated downstream change and gradient consequences. Independent moment constants have their own refusal or scalar-map law.  
**Check.** Provenance records shared sources and coherent contractions; exact scalar-map and zero rules discharge some cases. General leading cancellation is unregistered.  
**Prior.** “Per-dimension coherence and some exact scalar cases derived. General dependent product and sum attainment conditional.” `docs/todo.md:515`, `docs/findings_log.md:293,323,989`, P48 §§1, 6.7, 6.10, and `Proofs/Elementwise.lean` for primitive identities.  
**Route. D.** Normalize exact repeated operands and signed leading terms where the primitive permits it, then require a law-based support certificate for unresolved products.

### 60. nested built share — `NESTED_BUILT_SHARE`, `assumptions.py:494,497–505`

**Statement.** A built share below one bounds reachable changes if a built part passing through its use again respects the same share.  
**Readers.** `solve.py:5945,6100–6128` attaches it for explicit or resolved subunit shares, including a subunit default on unlisted contractions. It states it globally and on `share_owners` parameters. `onset.py:988–1005` and `step_damping.py:254` carry it into onset and damping reads. Trained \(W_0\Delta x\), growth and affected update/ε rows.  
**Check.** `solve.py:6131` checks a pre-fixed-point inequality for the evaluator’s implied shares. The engine does not establish the needed nested-use bound for the actual reachable changes. Refused share evaluation can fall back to the whole-built operator bound.  
**Prior.** “Pre-fixed-point bound conditional on nested share. Iteration-side argument refuted.” `docs/findings_log.md:764,779,797`, `docs/todo.md:350–362`, P143/P149, `docs/formalization.md:1886–1899,2519–2539`.  
**Route. D.** Propagate the already-built channel as a separate quantity through repeated use, and certify a monotone recurrence for the reachable shares.

## Research batches

Ordered by the sum of the ranking’s coefficient-read charges for member names. A coefficient can contribute several charges within one batch. The reach table gives the underlying section sets.

1. **Normalizer and attention regimes — 21,924 reads.** Bounded radial share and its remainder, norm eps dominance and its remainder, spread attention and its remainder, head-averaged scores, integrable normalised read. The shared mechanism is lower control of a statistic or a cotangent projection after normalization. P49 supplies the pointwise derivative criterion and refutes general trained spread. P51 scopes the radial certificate. P151 proves the fixed-ε regularized limit. The open release question is which lower margins survive along the relevant rays. **Target:** prove two-sided ε-regularized backward moments for a conditioned row law with explicit lower statistic and surviving cotangent-projection margins.

2. **Backward and stored-gradient sums — 18,312 reads.** Summed backward noncancellation, backward alignment, use-sum noncancellation and its remainder, both shared-K/V copy common parts, uncorrelated copy gradients, coefficient-gradient independence. These are different projections and sums of dependent cotangents. P51 bounds ordered vectors, P60-retry gives restricted independent innovations, and P48 refutes inferring backward overlap from forward alignment. The coherent contribution and fluctuation of the actual stored sum remain open. **Target:** prove an init stored-gradient sum theorem for a finite ordered Gaussian program with weighted positions and copies, preserving a quantitative independent innovation after the sum.

3. **Structural support and lower bounds — 17,976 reads.** Non-lazy tensors, dense gradient support and its remainder, nondegenerate reads, attained divisors, symmetric activation input, attained change not cancelled. These require a surviving term at the precise slice, read or denominator consumed by a rule. The fused key-bias null is exact, paired activation lower bounds are formalized, and P150/P166 delimit lower-bound and coefficient-support claims. Composition through absorption and co-leading terms is open. **Target:** prove that an executable primitive’s index-level zero/support and protected-projection summary composes to a sound lower witness, or returns unknown, on every covered slice and ray.

4. **Entrywise update response and onset — 15,134 reads.** Conditionally Gaussian update coherence, attained step magnitude, tested-use noncancellation, declared P_eff, attainment step undetermined, eps below the trained gradient. Each depends on the actual response of a filtered and damped update on a tested use. P161 proves the conditional action decomposition, P48 refutes several proxy implications, P59 gives restricted oracle bounds, and P168 scopes finite-base ε conclusions. The response of a trained joint history remains open. **Target:** prove a finite-step tested-action lower bound for executed Adam under a declared conditional input/history law, including damping, zero atoms and a width-independent attainment step.

5. **Forward dependence and product energy — 14,532 reads.** Uniform ids, product change moments, contraction forward moments, operand coordinates uncorrelated, activation alignment, correlated operands do not cancel. The shared input law determines collisions, Gram entries and cross-moments. Conditional contraction identities are proved, P52 gives an overlap calculation, and P48 supplies dependent-product counterexamples. General lineage gives dependency without the needed quantitative joint moments. **Target:** define a graph-readable conditional Gram and moment certificate that proves the actual two-sided contraction energy on a supported shared-input primitive family.

6. **Delta-rule scan law — 10,332 reads.** Independent scan inputs, effective memory, first-order change, uncorrelated scores, pooled gate energy, write/erasure path noncancellation. All read the executed scan’s transition and write law. P52–P54 give overlap, trained projection and restricted rank-horizon results. P128/P141 and the delta-kernel reports verify restricted transfer and early-position laws. The traced shared-source joint gate law and surviving backpropagation paths remain open. **Target:** derive a finite-memory conditional second-moment recursion for the executed GDN/KDA transition with shared input and channel gates, including the key and β prediction-error gradients.

7. **Orthogonal step spectrum and capture — 9,156 reads.** Orthogonal flat spectrum, saturated Newton-Schulz branch, post-filter normalisation memory class, row-space share, orthogonal input-covariance capture, damped normalisation floor. The executed filter and quintic act on a spectrum with input-dependent directional weights. P159/P160 establish spectral and leverage formulas in qualified cases. P91–P94 and the Muon referee work scope response and schedule claims. Joint spectral mass, overlap and history persistence remain open. **Target:** prove a positive covariance-weighted action bound for executed damped NS5 after the shipped Nesterov filter under a declared joint frame and innovation law.

8. **Scaling-family and crossover certificates — 8,764 reads.** Unit crossover constant, traced power laws along width, inits held on joint rays, structural depth depth. A coefficient’s use of a scaling family requires evidence over axes or regions beyond the base trace. P149 certifies a restricted change to a joint pin; P153/P166 delimit what an LP support proves. Finite builds leave off-sample behavior open. **Target:** certify joint maximality of a held init over all reachable cone cells of a declared symbolic width/depth family, with a concrete failing ray when the certificate fails.

9. **Built change and readout propagation — 7,266 reads.** Canonical built part, readout coherence with generic constants, nested built share. These follow a change built through a transpose and then read by a fixed init map, sometimes through repeated uses. Lean proves the canonical identity; P48, P143 and P149 delimit generic readout and fixed-point claims. The open step is identifying a protected built part through actual recurrences. **Target:** prove that a separate built-channel recurrence is monotone and that its least pre-fixed point bounds reachable built actions from zero.

10. **Grown depth transport — 5,320 reads.** Grown-map near identity, grown-map attainment, depth coherence policy, and the grown update operator family. Block Jacobian transport and the forcing sum need distinct bounds. Lean proves conditional transport budgets, P158 supplies a restricted symmetry argument, and P162 verifies same-structure histories with different coherence. A full executed-history bound remains open. **Target:** prove one common-event \(K/L\) bound for the full Jacobian perturbation of a supported trained pre-norm block, including the sandwiched gate term and the transform, decay and retraction components that actually execute.