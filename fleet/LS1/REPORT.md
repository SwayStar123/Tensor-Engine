F200-LS1 | DONE | 25 most-read rule-credited claims reviewed: 4 over-credited, 1 vacuous, 0 wrong side, 20 OK

Over-credited: `shortconv_window` (its Cauchy-Schwarz bound is stated only under tap/window independence, which the
grown-taps read violates), `flat_update_action` (EXACT under a partial isometry the executed quintic never produces),
`step_first_order_gain` (code reads three coefficients; the gain theorem is unread), `used_once_init_rate` (about
`Limits.gvars`, not an executed forward). Vacuous: `keymask_restriction` (tautologies on an inline `if`, no `Ops`).
Not fully reviewed: `max_norm_step` (a)-(h) and `fixpoint_least_candidate` were read, not checked against their
readers. Nothing was built or run; no Lean was compiled.

# Method

- Master `bbf02df`. Credited = bridge `rule` in `claims/credit.py` `BRIDGES` (56 claims; no claim has bridge
  `executor`). Demoted bridges (conditional, one-sided, undeclared) are not credited and were not reviewed.
- Read count: occurrences of the claim's name (either case) in `tensor_engine/**/*.py` outside `claims/`. This counts
  comments and docstrings too; the top 23 have >= 5, and two of the nine claims at 4 fill the list.
- Per claim: the generated statement (`formal/TensorEngine/Generated/`), the declared `bounds` / `terms_kind`, the
  hypothesis tags (`hd_`/`hr_`/`hf_`/`hp_`, `tools/formalization_map.py`), and the reading rule's source.
- Proofs were not read: Lean checks them. Only statements against uses.

# Table

| # | reads | claim (bounds) | rule use | Lean statement gist | verdict | fix |
|---|---|---|---|---|---|---|
| 1 | 18 | `mul_delta` (UPPER) | product change = max of 3 terms (mul, contract, attend, mix, route, pool) | exact split; ms(change) <= 3 x sum of the terms' ms, no hypotheses; lower only under `hp_` premises | OK | none |
| 2 | 12 | `round_nearest_stall` (EXACT) | constants stall = 1/2, move = 1 in `precision/*` | grid point w: \|d\| < u\|w\|/2 stalls; normal w and \|d\| > u\|w\| moves; binade boundary handled | OK | none (between the two constants nothing is decided, as stated) |
| 3 | 12 | `normalized_update_operator` (LOWER) | `rules.grown_operator`: floor that refutes a tested gain | sum U^2 = mn exactly: op^2 <= mn, >= m, >= n, = mn iff rank one; witness at every m, n | OK | the floor is used for Adam-like updates whose RMS is Θ(1), not 1; add the one-line homogeneity (c U) so the read needs no hand step |
| 4 | 11 | `step_first_order_gain` (EXACT) | `step_constants.ns_iterate`, `ns_derivative` read `ns_a/b/c` only | rank-one G: SGD, sign and NS gains and step norms, exact; p^5(1) enclosure | over-credited | `used_by` claims every transform's `first_step`; no code computes from the gain identities (`calculus.py` cites them in comments, also for multi-position gradients the statement excludes). Route the rank-one gains through the claim or cut `used_by` to the coefficients |
| 5 | 11 | `max_norm_step` (EXACT) | `max_norm.py` bounds, `certified`, rescaling | norm comparisons, attainment witnesses, weak duality over parts, rescaled step, damped line step | OK (partly reviewed) | 8 untagged hypotheses in `hypothesis_ledger.txt`; the tie of `certified`'s arithmetic and of the code's norms to the statement's n_k is unformalised (disclosed). "every `max_norm.bound` case is exact" rests on that tie |
| 6 | 10 | `per_token_step0_backward` (EXACT) | `backward_scale._per_token`: per-token band at init | W0 iid N(0,1) independent of theta: outside 3Q e^-u every token has 1-eps <= R_q <= (1+eps)(1+rho) | OK | nondegenerate: at n_in = 4096, Q = 2^18, u = 27.4 the failure is 9.9e-7 and eps 0.1769 (recomputed by hand). Gaussian init only; the family-eps monotonicity is a hand argument (disclosed) |
| 7 | 10 | `mlp_init_rate_homogeneous` (UPPER) | `min_width._homogeneous_ms` | homogeneous phi: E(ms(h) - q_l)^2 <= homMs/n, monotone in n | OK | setting is one sigma, equal widths, iid Gaussian, one fixed input, no bias; the rule evaluates a Python `evaluator` of `homMs`, tied to the Lean definition by test only |
| 8 | 9 | `first_layer_rate` (UPPER) | `min_width._first_layer_ms` | E(ms(h^1) - q_0)^2 <= 2 q_0^2 / n | OK | none |
| 9 | 8 | `mlp_init_rate` (UPPER) | `min_width._generic_ms` | L-Lipschitz phi: explicit constants, O(1/n) | OK | loose by 7-2000x (disclosed), so widths are conservative; `2aL/sqrt(0) = 0` junk value is covered by h = 0 there |
| 10 | 8 | `key_position_null` (EXACT) | softmax / contract `invariance` facts | shift invariance of both softmaxes; `contract` key shift; inline key-gradient formula | OK | generated header calls the 4th fact "read by the rules"; the prose says no rule reads it. Drop the fact or the header line |
| 11 | 8 | `flat_update_action` (EXACT) | `rules.update_gains` FLAT: gain fan_in - rank/2; `grown_operator` | Q a partial isometry (`hd_`, "definition"): \|Qx\|^2 = k^2(\|x\|^2 - \|x - V V^T x\|^2), \|Q\|_F^2 = r | over-credited | the executed Muon step has singular values p^k(t), in `newton_schulz_band`'s band only for t >= delta (that claim is `conditional`), 0.6964 at rank one (#4). Exact credit holds for the ideal polar factor only. State it for U diag(s) V^T with s in [lo, hi] (two-sided constants), make the band a `rests`, so the bridge becomes conditional. Equality also needs x in the row space; the rule reads a max, so the side is right |
| 12 | 7 | `add_bound` (UPPER) | change of a sum = max of parts | ms(x + y) <= 2(ms x + ms y), no hypotheses | OK | none |
| 13 | 6 | `linear_lookup` (EXACT) | lookup read at fan-in 1 | one-hot through `Ops.linear` selects a column, exactly | OK | none; the update's column size is the optimizer calculus's (disclosed) |
| 14 | 5 | `weighted_sum_vjp` (EXACT) | mix backward | two `HasDerivAt`, sum_r (s w_i g_r)^2 exact | OK | exact per source; reading all weights at one scale is an upper bound otherwise (prose says so, `bounds` does not) |
| 15 | 5 | `used_once_init_rate` (UPPER) | `min_width._used_once`: constants of a residual MLP's init RMS | NETSOR program, n x n matrices used once, phi Lipschitz through one functional: RMS rates X_k^2/n | over-credited | its own statement: "About `Limits.gvars`, not about an executed forward". The executed bridge (`residual_init_window`) is not in `BRIDGES`. Credit the window claim (make the rule read it) or demote this one to conditional on that bridge |
| 16 | 5 | `shortconv_window` (UPPER, bound) | shortconv forward, backward, delta; term 0 is the coherent (grown taps) reading | under MemLp, orthogonal taps, E w^2 = s^2 and `IndepFun` taps/window: (E o^2 = s^2 sum E u^2) AND (pointwise Cauchy-Schwarz) | over-credited | `a -> b -> P ∧ Q` parses as `a -> b -> (P ∧ Q)`: the deterministic bound is proved only under independence, exactly what grown taps, and a backward window g that depends on w, break. Three hypotheses are untagged. Make Cauchy-Schwarz its own top-level conjunct; tag independence `hp_` (`TAP_INDEPENDENCE`) on the CLT term |
| 17 | 5 | `keymask_restriction` (EXACT) | keymask forward / delta / backward = x | `(if k ∈ V then s k else ⊥) = s k` given k ∈ V, and the like; masked-softmax limit as L -> inf | vacuous | conjuncts 1-3 are tautologies about an inline expression; no `Ops` op, no derivative statement, though the prose claims derivative and selector-gradient facts. State it on an executed masked op (primcheck against `masked_fill`) with its VJP, or demote to `named`. Conjunct 4 (the limit) is real but no rule reads it |
| 18 | 5 | `hyper_depth_sum_coherent` (UPPER) | multi-stream residual, tied writes: constraint on the gap | substochastic M: \|X_L - Y_L\|_F^2 <= n L s^2 sum \|c\|^2\|b\|^2; equality at unit columns, c = 1 | OK | `torch_ops.sinkhorn` ends on a column normalisation, so `hd_substochastic` holds; the sharpness case needs eps = 0 (executed eps = 1e-6): attainment is approximate, the bound is unaffected |
| 19 | 5 | `fixpoint_least_candidate` (EXACT) | `fixpoint._least_candidate`, `_least`, `_by_cells` | monotone max-min-affine groups: least pre-fixed candidate is the least fixed point | OK (partly reviewed) | hypotheses are `hf_` facts decided in Python; `fixpoint.py` against `Fixpoint.step` is tied by test, not by the core |
| 20 | 5 | `fixed_sum_annihilation` (EXACT) | change of a weighted sum acts on the deviation | algebraic split; with zero column sums of D the mean drops | OK | none |
| 21 | 5 | `depthmix_uniform_weights` (EXACT) | `depth_read` at an absent random part (zero init) | w = 0: weights 1/n, read = mean | OK | holds at init only; training goes through `depthmix_spread_weights`. The `w = 0` hypothesis is untagged |
| 22 | 5 | `add_backward` (EXACT) | add / bias / residual stream backward | two `HasDerivAt` on `Ops.biasAdd` | OK | none |
| 23 | 5 | `act_bounded_forward` (UPPER) | tanh, silu, gelu, relu6, hardswish forward [x] | per entry \|act z\| <= \|z\| unconditional; ms bounds under \|x_i\| <= R | OK | upper side needs no R (any finite vector has one); the lower sides are not credited here |
| 24 | 4 | `unit_rms_rescale` (EXACT) | `UnitRMS.entry` | RMS homogeneity; gamma Q / RMS(Q) has RMS \|gamma\| | OK | about the mathematical rescale; the executed one is tied by a test (disclosed) |
| 25 | 4 | `orthogonal_damping` (EXACT) | Muon / grafted / dual eps exponent | G/(\|G\|_F + eps) invariant under (G, eps) -> (cG, c eps), c > 0 | OK | homogeneity only, on a formula not an `Ops` op (disclosed) |

# Cross-cutting

- Every `_scaling` proposition read here is an algebraic identity in real powers (`N^(a+b) = N^a N^b`). It checks that
  the coefficients match the identity's shape, never that the executed op has that exponent; the content is all in
  `_identity`. Nothing wrong, but a `_scaling_holds` theorem is not evidence for a rule.
- `hd_` ("part of the setting") is the tag that hides real premises: `partial_isometry` (#11) is a property the
  executed op lacks. Worth one pass over `DEFINITION_TAGS` asking "does the executed op satisfy this by construction".
- Untagged implication hypotheses (`A → B → conclusion`, #16, #21) escape the tag check's intent even where the
  ledger counts them.

# Not done

- Proof contents, axioms and build status were not checked.
- The other 31 rule-credited claims, and every demoted claim, were not reviewed.
- #5 and #19: statements read in full only for the conjuncts quoted above.
