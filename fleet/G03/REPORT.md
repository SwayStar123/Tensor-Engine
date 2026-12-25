F200-G03 | DONE | 19 adversarial proposals mapped to the verified core: 13 rejected by a named row, 2 partial, 4 gaps (lex order, `ic` unset, proposer-authored bound lines, `given` pins)

Static reading of `formal/TensorEngine/Core/` at master bbf02df. Nothing was executed: the core was not built
here, so every "rejects" below is the code path as written, not an observed refusal. Each row is a candidate planted
fault for a future `tests/plants/` case.

## Headline

- The LP side is tight: exact rationals only, duals checked, rows rebuilt from the bound graph, premises not droppable.
- The gaps are all in what the checker *trusts as bound*, not in what it checks. A "propose generically" pipeline is
  sound only if the proposer never authors bound lines (`op`, `var`, `order`, `assume`, `given`, `stated`); today
  nothing in the core separates "from the trace" from "from the proposer" beyond the digest, which binds whatever was
  sent.

## Table

Paths are under `formal/TensorEngine/Core/`. Family = the `Rejection.family` reported.

| # | Proposal | Why wrong | Rejecting checker / row, or GAP |
|---|---|---|---|
| 1 | Readout multiplier read as `1/(n+64)` | Not a monomial in the axis: 64 is a base constant folded into an exponent; the exponent is -1, the offset is O(1) and undetermined | **Rejected, structurally.** No type holds it: `Exp` is axis -> `Rat`; `Rules/Fields.lean:18 parseMono` refuses a non `axis:q` item; `CertData.lean:557 termRow` returns `none` for a key that is neither the axis nor `$i` (family `other`, refused by every what-if, `CertData.lean:159`). An affine *extent* stays in `TermIndex.lean` `Size.add`, never in a scale. |
| 2 | Same value, sent as x* = -1 with a fudged row bound absorbing the 64 | Row no rule produces | **Rejected.** `Divisor.lean:129 rowCheck` -> `matching`: the row must equal (`sameRow`) a replayed term's row; else family `other`/`unemitted`. A row left out instead: `Cert.lean:622 unmet`, family `recipe row`. |
| 3 | A `1e-3` cutoff decides `f <= g` (or which term dominates) | An order of scales is a statement on every ray, not at a tolerance | **Rejected.** `Scale.lean:165 violation` / `le`: the answer carries a ray checked exactly (`atOn g < atOn f`) or a Gordan certificate per case (`Scale.lean:71 certifies`); a failed check is an error, not `false`. `Protocol.lean:47 rat` parses two integers: `1e-3` has no wire form. |
| 4 | A cutoff picks a rule branch (`ite` on an unknown compared to a constant) | The branch depends on the unknown being solved | **Rejected.** `Cert.lean:220-222`, family `symbolic branch` (`taken.all (·.linear [])`). Open family: a what-if may accept it, the strict check never. |
| 5 | A cutoff decides "this entry is zero / this slot vanishes" | Numeric near-zero is not a zero | **Rejected.** `Vanish.lean` certifies a zero set by interval enclosure per dyadic cell; `ScalarBounds.lean` multipliers are exact. No float enters. |
| 6 | Exponent read from two sizes (slope of log-log), sent as x* | A fit, not a derivation; also pre-asymptotic | **Rejected.** `Lp.lean:76 stepOk`: x*_target must be bounded above by the step's duals over justified rows and x* must meet every row (`Lp.lean:88 check`, `Verdict.lean verdict`: `infeasible` or `LP`). A fitted value off the optimum fails one side. |
| 7 | Same fitted exponent sent as a pin | A pin is not derived | **Rejected** unless given: `Pins.lean:68 justify`, family `pinned` ("not given and not a joint ray"); a product pin must equal the weighted sum of settled single-axis solves on the same graph (`Pins.lean:52 part`). |
| 8 | Same fitted exponent declared `given` (sigma / alpha) | Proposer launders a fit as user input | **GAP (trust boundary).** `Pins.lean:68`: any `given` value for a `sigma`/`alpha` variable that is feasible is justified as "given". Reported as given, not as certified, but every coefficient reading that pin is then certified conditional on it. `given` is a bound line. |
| 9 | Fit decides a fact the rules read (an exact point, a tie, a copy deviation, an attained update) | Engine-side decision with no proof | **Rejected.** `Cert.lean replay`: `decidedFields` (`CertData.lean:178`) and `minimumReads.decided`, family named after the decider, "decided by the engine: no core fact checker"; `Divisor.lean:60` for `update attained` (only `Gradient.lean:43 updateAttained` grants it). |
| 10 | Tie-break order: the lex order of maximised variables permuted, giving a different x* | On a degenerate face the lex optimum depends on the order; a coefficient that changes with it is not determined | **GAP.** `CertData.lean:1040` checks only `steps == order`, and `order` is a bound line (trusted, digest only; `docs/research/derivation_certificates.md`). The core proves LexMax *in the given order*; no row asks the order to be the recipe's or the value to be order-invariant. `docs/todo.md` ("abc trades in `_order_choices`") records the same exposure on the engine side. |
| 11 | Tie-break inside the solver: a different pivot rule / row order gives different duals | Would matter only if duals were trusted | **Rejected by construction.** Duals are checked, not trusted (`Lp.lean:76`); `Scale.propose` (Bland) is untrusted, its ray or certificate re-checked (`Scale.lean:152 search`). A pin listed twice or also a target: `Pins.lean:62 pinFault`. |
| 12 | Sum respelling, linear: `a + b` vs `b + a`, `x + x` vs `2x`, a cancelling `+v -v` | Same form must give the same row | **Rejected.** `Lp.lean` `normalize` / `clean` merge and drop zero entries; `CertData.lean sameRow` compares cleaned forms. Scales compare semantically (`Scale.le` both ways), so a respelled envelope is the same scale. |
| 13 | Sum respelling, terms: `(a+b)+c` vs `a+(b+c)` read at different degrees | Degree of a sum is not spelling-dependent | **Rejected (refuses, does not guess).** `Degree.lean:30 plus`: unequal degrees with no constant operand give no degree (`equal`, `:24`); `Canonical.lean:111 equivalent` accepts only on complete shared forms (hashes order operands only). `TermIndex.lean:76 joinIndices` widens >2 alternatives to `unknown`. |
| 14 | `x - x` (or two reads of one draw) read as a sum of two terms at the larger scale | The terms cancel / are coherent | **Rejected for exact and lower reads.** `Cert.lean:354 exactOf`: >1 term or `addends` needs `uncorrelatedSum`, else no exact scale; lower rows then fall to the divisor premise (`forwardRests`, family `unstated premise` if not stated). Upper read stays valid (triangle). |
| 15 | Coherent sum read as CLT, engine entry present (`ic` set) but the proposer's call reads the incoherent arm | Under-states the sum by sqrt(n) | **Rejected.** `Linear.lean:232 coherenceDecided`: a coherence read the core did not decide (`Coherence.lean:12 cltAt`: fresh draw and every summed coordinate on a parameter axis, or `Slices.slicedSum`) is a decided read, family `init coherence`. |
| 16 | Coherent sum read as CLT with `ic` unset | Same error, by default instead of by entry | **GAP (candidate, unconfirmed by a run).** `Linear.lean:232` returns `none` when `initCoherent` is `none` ("the recipe's default reads every sum incoherent"). The read is then guarded only by the claim's premise in `Generated/Rests.lean`. `linear_init_forward`, `contract_init_forward`, `weighted_sum_orthogonal`, `position_reduce` have one; `feature_reduce`'s forward (`Rules/Gen.lean:633`, `sumGains ... "independent"` -> `equicorrelated_sum`, credited exact with no condition) has none, so a coherent feature sum would be read CLT with no premise and no decided flag. |
| 17 | CLT sum read as coherent (LLN) to claim a *lower* bound / attained change | Over-states by sqrt(n): fine above, false below | **Rejected below, allowed above.** Lower rows: `Divisor.lean:12 boundRead` (over-stated read), `Attained.lean:340 attainedAt` / `:284 structuralHolds` (each role needs a witness), `Cert.lean:283` ("a CLT reading over blocks" bounds from above only, `coreUpperOnly`), `Carries.lean:12 carries`; credit side `Credit.lean:42 creditFault` ("proved upper only, read in a lower-bound row"). **Partial:** `dropOver` / `dropRoles` summand claims are trusted, unproved (`Cert.lean` header). |
| 18 | Premise dropped: a claim's premise missing from `stated`, stated for another op only, or decided by Python and relisted as stated | The coefficient silently loses a condition | **Rejected.** `CertData.lean:682 unstated`: family `unstated premise` (refused by every what-if) or `decided premise`; `Credit.lean:36 conditionFault` for a conditional credit; `Lazy.lean statedMember` for desideratum members. The reported premises are computed by the core (`Cert.lean readsOf`, `:633 solvePremises`), so the proposer cannot shorten the list. Training-alignment discharge: `Premises.lean:74 discharge` / `:51 covered` ("missing bindings never license a discharge"). |
| 19 | Premise dropped by relabelling: a capped variable declared kind `sigma` (free), a `draw` / `psum` flag set on an op line, a claim -> premise row removed | Removes the row or fact that carried the premise | **GAP (trust boundary).** `Divisor.lean` (`free` docstring): "the core trusts the certificate's `var` kinds (a relabelled capped variable is caught only by the digest)"; `Coherence.lean` / `Dependence.lean` trust `Node.draw`, `psum`, `odd`; `Generated/Rests.lean` is trusted. Sound only while these lines come from `frontend.trace`, never from the proposer. |

## Gaps, in order of how I would close them

1. **Lex order (10).** State order-invariance as a checked fact: a coefficient is certified only if its step bound
   holds with no earlier target fixed that it trades against, or report it as order-conditional.
2. **`ic` unset (16).** Confirm with one plant (a coherent `feature_reduce` sum, `init_coherent=None`); if it
   certifies, make `coherenceDecided` fire whenever the core did not decide, set or unset.
3. **Bound lines (19, 8).** The proposer's interface must be the non-bound lines only (rows, whys, calls, x*, duals,
   proofs); the core should recompute `var` kinds and op flags from the op lines where it can, and `given` should be
   echoed per coefficient that reads it.
4. **Lower replays (17).** The summand claims of `dropOver` / `dropRoles` and "role and slot fix the value" are
   trusted, unproved: known, listed in the headers.

## Not covered

Time axis (`TimeProgram`, `TimeFilter`), Netsor limit (`NetsorLimit`, `NetsorTrain`) and the scalar-program checkers
(`Mehler`, `Gauss`, `Moment`) were not mapped: AutoP-style mistakes there (a clock read from two durations, a moment
from samples) need their own pass.
