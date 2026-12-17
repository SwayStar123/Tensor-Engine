# The end-to-end statement: obligations and trusted base

`formal/TensorEngine/EndToEnd.lean`, `end_to_end` (proof: the one deliberate `sorry`; registered open in
`tools/formalization_map.py`'s `OPEN_STATEMENTS`, never credited). A lemma serves the engine only if it plugs into it.

Status: P proved, ~ partly, O open. Paths under `formal/TensorEngine/`.

## Hypotheses (scope)

| # | Hypothesis | Meant to be discharged by | St |
|---|---|---|---|
| H1 | `parse text = .ok c₀` | trusted: the bound graph (below) | — |
| H2 | `Accepted`: strict, every coefficient's `verdict` none, one solve | the checker decides it. No shipped certificate meets it today: the 2-layer relu MLP's `mu[W_in]` is uncertified (update-input alignment not stated for W_in) | O |
| S1 | `ray`: one axis at rate one | batch, duration: SDE calculus (lead 47; `Proofs/AdamSde`, `BatchLimit`); heads, experts: lead 37, `AttentionHeads` | O |
| S2 | `depth`: no streams (Θ(1/L) per block not exercised) | joint width–depth limit (lead 45; `Proofs/DepthRay`) | O |
| S3 | `given = []` | permanent: a given pin is not derived | — |
| S4 | `targets`: sigma and mu only | alpha is a gauge direction (`NetsorTrainGauge` `Prog.sgd_gauge`) | ~ |
| S5 | `live`: every parameter gets a gradient | permanent (a dead parameter has no update to size) | — |
| S6 | `plain`: SGD | optimizer calculus semantics for the other descriptors (leads 44, 47) | O |
| S7 | `compiles` at some point | O34 compiler reach (attention, norms, biases with zero law trained, dense inputs refused today) | O |
| S8 | `gaussFwd`, `bwdOk`, `fwdFresh` on the compiled program | decided by `Core/Witness.lean` (`witness_sound`); `compile` does not imply them (stacked acts, act→bias→W) | ~ |
| T1 | `TrainNoKink`, P487's (8) (`RateNondeg`) | `TrainNoKink` at T = 2: `Prog.trainNoKink` under the witness conjuncts `kinkFree`, `kinkFresh` (`Scope.trainNoKink`). (8) gives its `pivots` at T = 2 (`NetsorTrainPivots` `train_pivots`); sufficient, not necessary; `end_to_end`'s positive learning rates give (8) (`rateNondeg_of_sign`) | ~ |

## Obligations (conclusion and bridges)

| # | Obligation | Discharged by | St |
|---|---|---|---|
| B1 | compile succeeds at x* (given S7, H2) | none: `compile` reads `c.lp.at` and refuses off-gauge points | O |
| B2 | `trainCheck` at x* (`sgdOp`: mu + factor = −pin) | none | O |
| B3 | accepted ⇒ x* lex-maximal over the checker's rows | `Proofs/Core/Cert.lean` `certified_maximal`; the rebuild is not proved equal to the engine's LP, op-line analyses trusted | ~ |
| B3m | dropping the engine's exact-minimum rows (`M ≤ piece`, `Core/Divisor.lean` `free`) does not change a certified value | the core proves x* lex-maximal over a relaxation containing the engine's feasible set, and x* is the engine's point: a certified coefficient attains the relaxation's maximum, so no dropped M row bound it; one that needs an M row has no dual and stays uncertified. Cost: x* meeting the M rows is the engine's, unchecked | ~ |
| B4 | checked replay = rule-model term at every point | `Proofs/Core/Replay.lean` `eval_subst` on `Expr.substFrag` only; link from `rowError = none` open | ~ |
| B5 | dropped replay parts are summands | `Proofs/Core/Carries.lean` (comparison only); `dropOver`, `dropRoles` trusted | ~ |
| B6 | compiled rows are their ops' terms' values; gradient rows sum consumer VJPs | `Proofs/Core/NetsorTermPasses.lean` `compile_sound` | P |
| B7 | program unshared and kink-free (every limit theorem's class) | decided by the witness conjuncts `unshared`, `kinkFree` (sound by `witness_sound`); `Scope.env` gives `Prog.Env`; `TrainNoKink` is covered by `Scope.trainNoKink` | P |
| C1a | every init row converges | `NetsorDenote` `Prog.rows_converge` (needs B7) | ~ |
| C1b | forward init limits positive | `NetsorLimit` `limitOps_sound`: marked ops only (not tanh/silu outputs, sums, `c.indep` ops) | ~ |
| C1c | backward init limits positive | `NetsorBackward` `bwdLimitOps_sound`: marked only (not multi-consumer sums, deep VJP chains) | ~ |
| C1d | readout outputs O(1) at init | `NetsorReadout` `Prog.mstar_y` (limit 0); `Tight` lemma absent | ~ |
| C2a | the first step is the derived gradient step | `NetsorTrain` `train_sound`, `Prog.delta_spec` | P |
| C2b | step-1 rows converge | `train_converge` under T1 | ~ |
| C2c | own step moves its op's output by Θ(1) | none (no positivity after a step, no `ownStep` lemma) | O |
| C2d | readout's own step moves an output by a nonzero limit | none | O |
| C3a | identity competitor stable | C1, C2b, a `Tight`-from-`CvI` lemma | O |
| C3b | identity competitor realises x* | C2c on `effStep` | O |
| C3c | stable ∧ realises y ⇒ the checker's rows hold at y (rows necessary in the limit) | none; gauge lifts `limitOps_gauge` (draws only), `Prog.sgd_gauge` (compensated) are pieces | O |
| C3d | `List ℚ` point ↔ `certified_maximal`'s `ℕ → ℝ` | glue | O |
| C4 | `emittedLr = lrStar` | none: `emittedLr` is opaque (Python `calculus.Optimizer.lr`); needs the lr map in the verified core | O |
| C5 | each stated premise other than `Gaussian init draws` holds on the compiled run | premises calculus (leads 110, 118): discharge or give a meaning in `Premise.holds` | O |
| W | a shipped certificate meets H1–T1 (non-vacuity witness) | evaluated only: `Core/Witness.lean`'s deciders, sound by `witness_sound`, run by a test on mlp3_tanh_nobias/SGD; no `native_decide` | ~ |

Proof shape for (3): C3c + C3d + B3 (B4, B5) bound every competitor; C3a, C3b attain.

## Trusted base

What a reader must accept for the statement to mean what it says:

- `Core/TermEval.lean`: what each op's valued term computes (`Valued.eval`, `vjpInput`), differentially checked against
  `defn/run.py` (`primcheck_term`).
- `Core/CertData.lean:753` `parse`, and the op fields the compiler trusts: `vt`, `law`, `vd`, `lossLaw`, `lossDim`
  (`Core/NetsorTermCompile.lean` header).
- The op line's `kind`: the link from a forward rule's shape (`add_forward` of an input and the parameter's scale, `GOp.passes`) to the value `x + b`.
- The op-line analyses `reads`, `budget`, `unit`, `zero`, `law`, `mapped`, `split`; `Expr.dropOver`, `dropRoles`
  (`Core/Cert.lean`, `Proofs/Core/Cert.lean` headers).
- `Programs/Defs.lean:22` `matsLaw` (what "at init" means); `Programs/Rate/CvI.lean:13` `CvI`, `RateIdeal` (the
  convergence).
- `EndToEnd.lean` `ms`, `Theta1`, `Tight` (what Θ(1), O(1) mean); `ownStep`, `effStep`, `Competitor` (what an update's
  own effect, maximal update and a competitor mean); `Premise.holds` (premise meanings); `lrStar` (the stored lr
  convention, effective − 2α); `Accepted`, `Scope`.
- `Proofs/Core/NetsorReg.lean:165` `Model`; `NetsorTrain.lean` `Model.stepAt`, `Prog.delta`, `Prog.sgd` (the step and
  its width scaling); `NetsorLimit.lean:293` `Model.Proved` (the loss law); `Core/NetsorTrain.lean` `sgdOp`
  (mu + factor is the effective step's entry exponent).
