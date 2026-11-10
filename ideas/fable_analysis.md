# Reducing stated assumptions: ranked mechanisms

**Summary.** Roughly three to five instances per model can be removed honestly, out of about 35 once the open PRs merge. Three facts limit this. The tool counts distinct names per model, so a per-use discharge only moves the headline when it covers every use in a model. Every large family joins an init reading to a trained reading, and the P39 to P49 theorems cover init only. Under μP the attained and upper-only terms tie, so upper bounds alone removed about one instance in #180. The removals most likely to survive the bar are exact solver certificates, the schedule theorems of P45 and P47, proved entailments, and an all-spectrum bound for orthogonalised updates. P39 and the P48 certificates have the largest reach but small near-term drops. The larger honest gain is a ledger that separates what stability rests on from what maximality, diagnostics and batch or duration transfer rest on.

**What I measured and what I did not.** I ran `tools/assumption_reach.py` at the #155 head. Later figures are copied from PR descriptions, not re-run. Expected drops are my judgment. I ran no tests or Lean builds. I did not read the #192 diff or any task 114e output.

| Baseline at #155 head | Value |
|---|---:|
| Models | 195 |
| Stated instances | 7382 |
| Mean per model | 37.86 |
| Grid, rank, corpus means | 39.1, 17.4, 37.9 |

| Block of families | Instances | Per model |
|---|---:|---:|
| Schedule and diffusion, batch and duration only | 2291 | 11.75 |
| Lower-side and attainment readings | 1269 | 6.51 |
| Init-phase independence and symmetry | 915 | 4.69 |
| Solver-internal | 760 | 3.90 |
| Orthogonalised-update spectra and capture | 315 | 1.62 |
| Crossover diagnostics | 345 | 1.77 |
| Attention spread and head scores | 206 | 1.06 |
| Decay equilibrium, uniform ids | 373 | 1.91 |
| Everything else | 908 | 4.66 |

Open PRs already change this. #167 takes vanishing Ż to 26 models, non-lazy to 10 and nondegenerate reads to 5. #179 takes symmetric activation input to 13. The #180 fix adds "attained part not cancelled" on 155 models. #186 adds decay step stationarity on 191.

## Ranked removal mechanisms

**1. Exact certificates for the solver's own output**

- **Families and reach:** inits held on joint rays, 119 models and 1312 parameter uses. Previous-solve fixed point, 113 and 250. Exchange midpoint, 18. Attainment step undetermined, 130 and 566, is a weaker candidate.
- **Mechanism:** a final pass in `solve.py` substitutes the returned point into the original unfrozen constraints. It checks feasibility over the whole cone with the exact rational LP and regional atlas. A dual certificate proves each held init maximal, or yields a `NotMaximal` gap with a size.
- **Why general:** these statements are about the solver, not the world. One pass covers every graph and optimizer.
- **Most likely false removal:** a certificate checked on sampled rays, or against constraints that still contain the held value. Review 167 found attainment maps left over from the previous parameterization. Review 164 found a bound that ignored the use multiplier.
- **Needs:** engine work and `solver_certificates` Lean claims. No new mathematics.
- **Expected drop:** 1.0 to 1.4 per model. Count a removal only where the gap is zero or bounded. A blanket `NotMaximal` with unknown gap is reclassification.
- **Cost and risk:** about a week. Low mathematical risk. The onset family may not yield, because its transient reading is not derived as an upper bound.

**2. Prove the schedule consequences from the innovation model**

- **Families and reach:** moving-beta step bound, 115 and 1055. Beta clock kept, 152 and 1675. Slow-memory OU limit, 152 and 1675. Filtered step RMS, 179 and 1887. Linear step-diffusion response and two-moment dominance, 185 and 2369 each.
- **Mechanism:** put base betas in the optimizer descriptor so the existing `adam_clock_bound` discharge in `sde.schedule` becomes reachable. Formalise the P47 frozen-filter results per memory class. The innovation model stays stated once.
- **Why general:** the guard reads filter tails and clocks, never optimizer names.
- **Most likely false removal:** a theorem used outside its hypotheses. Review 186 found zero epsilon with zero history executing to NaN, an "iff" that fails at `alpha=0`, and independence claimed without zero mean. A warmup on the second beta alone sits outside the proved box.
- **Needs:** descriptor work now. Lean for the joint slow and hybrid limits, which #186 lists as open.
- **Expected drop:** 0.4 near term from moving-beta. Up to 2 more once the limits are formalised, on linear-numerator classes only.
- **Cost and risk:** small for betas. Weeks for the limits. P47 refuted the blanket moving-parameter extension.

**3. Deduplicate by proved entailment**

- **Families and reach:** orthogonal flat spectrum, 68 and 466, under the saturated branch. Damped normalisation floor, 40 and 246, under attained step magnitude. Orthogonal input-covariance capture, 40 and 275. Routed member selected every step, 22 and 90.
- **Mechanism:** `Stated.entails` exists but rests on prose. Require a Lean implication at the same use and phase, then drop the entailed name beside its parent.
- **Why general:** one rule in `calculus.reduced`.
- **Most likely false removal:** the parent is later discharged at init and the child, which also covered training, vanishes with it. Re-state the child unless the discharging theorem proves it too.
- **Needs:** four small Lean implications and an orphan test.
- **Expected drop:** 0.5 to 0.9. Label these deduplicated, not discharged.
- **Cost and risk:** days. Low.

**4. All-spectrum operator bound for orthogonalised updates**

- **Families and reach:** saturated Newton-Schulz branch, 68 and 468. Flat spectrum, 68 and 466.
- **Mechanism:** read the action from the proved operator-norm bound of the executed quintic in `claims/update_actions.py`. Attainment stays under attained step magnitude.
- **Why general:** dispatch on the transform's proved property. The saturated premise is false past rank about 2.5e5 at five iterations.
- **Most likely false removal:** an operator bound read as input capture or as an attained step. Review 180 found exactly this pattern for Frobenius readings.
- **Needs:** engine work in `calculus.Orthogonal`. It also supplies the bound whose absence blocks the Muon and HyperP safe rule.
- **Expected drop:** 0.35 to 0.6, overlapping item 3.
- **Cost and risk:** medium. Some coefficients may move.

**5. Orientation chronology plus the P39 tie**

- **Families and reach:** random backward independence, 195 and 1867. Bounded radial share, 150 and 491.
- **Mechanism:** `provenance.py` decides per matrix that no transposed use precedes a forward use in the unrolled init program. It also checks Gaussian iid init, a non-growing aspect ratio and a fixed consumer count. Lean ties the `TransposeBounds` cores to the rectangular limit map.
- **Why general:** one chronology predicate per parameter.
- **Most likely false removal:** tied embedding and unembedding passes a naive check, yet P39 shows a square matrix can then cancel. P48 section 6.4 refutes reuse after training, with ratio 2/5. Review 179 found storage copies with different init laws.
- **Needs:** the corrected rectangular master theorem in Lean. A gpt-6-pro theorem: the sandwich holds for every block of an L-block residual program once width exceeds a polynomial in L.
- **Expected drop:** 0.3 to 0.5 at fixed depth, up to 0.8 with the depth theorem. The trained reading becomes upper-only and joins the existing non-cancellation statement, with its uses listed.
- **Cost and risk:** high.

**6. Init non-cancellation by fresh innovation and orthogonal support**

- **Families and reach:** attained part not cancelled, 155 models. Correlated operands do not cancel, 32. Init stream and branch orthogonality, 10.
- **Mechanism:** reuse item 5's chronology. A contribution ending in the transpose of a fresh Gaussian matrix carries an innovation independent of every earlier contribution. Disjoint coordinate support from `lineage.Piece` gives exact additivity.
- **Why general:** backward maps are linear in the cotangent with forward-measurable coefficients.
- **Most likely false removal:** the #180 graph `h + (u - h)`, where both paths pass through the same matrix. Zero-init matrices carry no innovation. Expectation does not give realised bounds, per P48 section 6.2.
- **Needs:** engine work, Lean for P48 section 1.2, and the corrected component weights from the referee.
- **Expected drop:** 0.1 to 0.3 in the headline, more in parameter uses. Trained ties stay stated.
- **Cost and risk:** medium, after item 5.

**7. Exact symmetries of the executed training map**

- **Families and reach:** uncorrelated selected members, 22. Uncorrelated members' own changes, 22. Operand coordinates uncorrelated, 13. LayerNorm uncorrelated coordinates, 7 and 61. The trained part of symmetric activation input.
- **Mechanism:** extend `measurable.py` from init to every step. Coordinatewise transforms commute with hidden-unit permutations. Odd activations add sign flips.
- **Why general:** decided from the graph and the transform descriptor. It is testable bit for bit by training from a transformed init.
- **Most likely false removal:** energy on one coordinate, as in review 179. LayerNorm centring breaks single-unit flips. Symmetry gives expectations only.
- **Needs:** engine work and a small Lean equivariance lemma per transform.
- **Expected drop:** 0.15 to 0.3.
- **Cost and risk:** medium. Low falsehood risk because the control is exact.

## Levers beyond removal

- **A scoped ledger.** Report each instance by phase, bound side and scope. Scope is coefficient stability, maximality, diagnostics, or batch and duration. Compute the split by re-derivation, never by declaration. The schedule block is 11.75 per model and matters only for batch or duration transfer. Unit crossover constant and canonical built part locate crossovers and feed no coefficient.
- **The joint safe rule.** #180 found coefficients move without backward alignment in 28 grid cases, and in 10 each for two other families. Remove every lower-side assumption together, since single removals do not compose. Export each safe rule's own premises, which review 180 found missing.
- **Per-model checks.** A check confirms or refutes at the sampled scope. It does not lower the unchecked count, because the "beyond the sample" part stays stated, as in #168. Its value is refutation, as with Gemma3.

| Check | Statistic | Null and power |
|---|---|---|
| Tie non-cancellation | Energy of the sum over sum of part energies, at init and after a few steps | Null is ratio below a declared floor. Unit is one init draw. 59 clean draws for a 5 percent bound. Power control is the #180 graph. |
| Tested-use action | Executed update action over the rule's prediction | Controls are damping above the gradient and cancelling uses. |
| Attention spread | Effective keys over keys, and largest weight times keys | Control is a concentrated row with a row-constant cotangent. |
| Id law | Collision rate of the user's ids against the declared law | Counts only once the law is declared, per review 168. |

- **Restating once at a higher level.** Legitimate forms are a proved entailment, a theorem's explicit hypotheses replacing its consequences, and separating conventions from premises. "Beta clock kept" calls itself a convention. One generic-constants premise per model is legitimate only with a witness that each limit scalar is not identically zero, and only at fixed depth and steps. Cheating forms are merging names into "regularity", marking undeclared data facts irreducible, dropping a trained part during a split, and listing "all uses" in place of the uses.

## What not to expect

- **Attention families.** P42, P43 and P49 refute universal spread and uniform head scores. Structure decides only identical tokens or repeated keys.
- **Decay equilibrium.** P46 shows coherence attains both ends of its range. The tangent discharge reaches no grid model.
- **Declared P_eff.** #167 records that fixed use count cannot derive it.
- **Upper bounds alone.** They pay only after non-cancellation is decided at the tie.