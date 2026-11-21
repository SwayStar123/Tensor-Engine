# P310 (mHC) canonical cell comparison

## Canonical gauge and conventions

- The scaling axes are model width `n`, number of blocks `L`, sequences per step `B`, and total training tokens `D`. Each step processes `32 B` tokens, so `S = D/(32 B)` is the number of steps. Each block has one attention and one MLP sublayer. The four streams and the 20 Sinkhorn rounds are fixed.
- The canonical forward pass is the question's code with `μ = 1` everywhere, no residual-branch multiplier, and Sinkhorn `e = 10⁻⁶`. Here `e` denotes the forward Sinkhorn constant, and `ε` denotes Adam's floor.
- Table 1 covers AdamW on every parameter. All three answers use that assignment. The update is `U = m̂/(√v̂ + ε)` with bias correction and decoupled decay `W ← (1 − ηλ)W − ηU`. The reported memory quantities are `1−β1` and `1−β2`.
- A monomial gives scaling relative to the tuned reference, with omitted axes having exponent zero unless marked undetermined. `1` means every exponent is zero. In the initialization cells, `0` means all entries start at zero, and `const Θ(1)` means a deterministic order-one value with standard deviation exactly zero. The deterministic starts are ones for RMSNorm gains, 0.01 for the `alpha` gates, and zeros for the `base` tensors.
- The 29 rows cover six parameters outside the block stack and 23 names per block. `blocks.*` stands for every block index with the listed rule. The coefficient rows inside each `hc.fn.weight` form one parameter tensor and have one cell per quantity.
- The comparison keeps reported `n,L` powers and their qualifications. At fixed `n,L` all three give the same noise-dominated, many-step `B,D` powers. R2 also gives the full gradient-RMS factors shown below. A known power on one axis may coexist with an undetermined power on another.

## Conversion rules

1. **Forward multiplier and optimizer.** All three tables already have `μ = 1` and use AdamW. At fixed forward constants, the map on every parameter and optimizer state is the identity. It preserves the forward function, loss, parameter gradients, and hence both bias-corrected moments and the required Adam floor for every parameter. The product `ηλ` is already in the same per-step shrinkage convention. R2 and R3 discuss a `L^-1` write multiplier in a conditional depth argument, and their reported rows use the unmultiplied branch.
2. **Adam ε.** Each answer places ε outside the square root. A floor that tracks a gradient scale `s` already has scale `s` in these units, so its exponents carry over directly. The update and other parameters remain unchanged by the notation conversion.
3. **Notation.** Exponent pairs are joined into powers of `n, L, B, D`, and deterministic initialization is written using the values above. A question mark in the raw powers, or “undetermined” in a canonical cell, records a power left open in the answer. A fixed-depth width prescription leaves the joint depth power open when the answer explicitly withholds it.
4. **Sinkhorn scope.** The dagger (†) marks the 30 R1 entries with a nonzero `L` power. R1 gives those powers under an assumption that the positive Sinkhorn floor scales as `e ∝ L^-1` so that `eL` stays fixed. This changes the forward normalization, including the dependence of the final column sum `s_k/(s_k+e)` on the pre-normalization sum `s_k`. No exact parameter map to the fixed `e` in the question is established. The varying-`e` condition is **not convertible** to the canonical forward pass. The conditional powers are preserved as reported and counted as scope differences.

### Batch and duration factors

For each parameter entry `p`, R2 writes the mean gradient as `c_p s_p D^-1/2` with per-sequence noise scale `s_p`. At fixed `n,L`, its joint `B,D` factors for matched relative ε and preserved positive cumulative decay are encoded by `F_p = √(1 + c_p² B/D)`. The canonical R2 cells for η, ε and λ include these factors. The two power limits in that answer are as follows.

| Quantity | All three, noise-dominated many-step powers | R2 full RMS scaling at fixed n,L | R2 signal-dominated powers, if attainable |
|---|---|---|---|
| η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` | `B D^-1` |
| ε | `B^-1/2` | `B^-1/2 × F_p` | `D^-1/2` |
| λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` | `1` |
| 1−β1 | `B D^-1` | `B D^-1` with feasible memory lengths | `B D^-1` with feasible memory lengths |
| 1−β2 | `B D^-1` | `B D^-1` with feasible memory lengths | `B D^-1` with feasible memory lengths |

R2's full-RMS expressions are scaling relations. R2 gives the more general motion constraint `η_p/(R_p + ε_p) ≍ (h_p/s_p) B D^-1/2`, where `R_p = s_p B^-1/2 F_p` and `h_p` is the desired motion scale. R3 gives the same optional full-RMS ε factor at fixed `n,L`, while the R3 table chooses a floor relative to the step-noise scale. For a growing dimensionless floor `e_A = ε √B/s_p`, R3 gives the long-run example `η ∝ (1 + e_A)/√S`. Both R2 and R3 qualify that fixed motion alone leaves the floor undetermined and that tuned zero weight decay may stay zero. For a specified positive retained fraction `f`, both give `ηλ = 1 − f^(1/S)`. For the memory mapping, R2 gives a reciprocal-span rule `1−β_i = (1−β_i,0) S_0/S` within its feasible range. R2 also gives the e-folding-time rule used by R3, `β_i = β_i,0^(S_0/S)`, with `S_0 = 4096`. These choices yield the same many-step powers.

R3 additionally gives finite-run learning-rate matching under the stipulated Gaussian gradient model. It matches the ratio of the reference to new-run displacement statistic computed from the bias-corrected Adam updates, using either the RMS norm of their sum or the expected sum of their absolute values. The fixed-fraction memory rule, chosen dimensionless ε, and exact decay rule are part of that prescription. R2 describes the limits of its full-RMS scaling relations at short run lengths. The additional prescriptions extend the domain of the reported tables and have partial coverage across answers.

## DIFF list

| # | Classification | Cells | Difference |
|---|---|---|---|
| 1 | Scope | 30 † cells across init σ, η, ε and λ | All three describe attenuation of the direct stream path with a positive Sinkhorn floor, citing the uniform column-sum bound `4/(4+e)`. R1 gives depth powers conditional on keeping `eL` fixed. R2 and R3 retain the question's fixed `e` in their depth analysis, including their discussions of a shrinking write. |
| 2 | Scope | Depth component of all 99 DIFF cells, including the 30 above | R1 supplies definite `L` powers. R2 gives zero `L` powers for random initialization, for η and λ of the embedding and final norm and head, and for ε of the final norm and head. Its remaining optimizer depth powers are undetermined. R3 gives width-only prescriptions for random initialization, η, ε and λ, with the joint `L` powers unavailable. All three give the same reported fixed-depth `n` powers for init, η and λ. |
| 3 | Substantive | Width component of the 17 ε cells for `hc.*` and `collapse.*` | R1 and R3 give different numeric `n` powers in 11 cells and matching powers in six. R2 leaves all 17 routing width powers undetermined. The reasons concern which logit adjoints set the floor, cancellations in common-stream directions, and which gradient scale is used. |
| 4 | Scope | Additional batch and duration prescriptions for η, ε and λ, applied to every row | The common noise-dominated powers agree. R2 includes a signal-dominated continuation and R3 gives an optional full-RMS ε and a finite-run matching rule. The continuation and finite-run details have partial coverage and are n/c as all-source comparisons outside the common power slice. |

For the routing ε differences, the reported width powers and reasons are as follows. Each `hc` role occurs once in attention and once in the MLP. R1's premises include bounded logits, contraction of stream differences, independence in coefficient-gradient sums at initialization, and alignment in training. It qualifies early gradient scales affected by exact cancellations and notes that an early floor can become smaller relative to later gradients. R2 points to the dependence on the logit adjoint, different sensitivities for read, write, mixing and collapse logits, and different gradients over training. In particular, the three logit families in one `hc.fn.weight` need not share a gradient scale. R3 uses early gradients, a centered independent initial readout, and the leading common-stream cancellation for the residual mixer. It uses the smaller early scale for the shared `hc.fn.weight` floor.

| Parameter role | R1 n power | R2 n power | R3 n power |
|---|---|---|---|
| `hc.fn.weight` | −1 | undetermined | −1 |
| `hc.alpha_pre` | −3/2 | undetermined | −1 |
| `hc.alpha_post` | −1 | undetermined | −1 |
| `hc.alpha_res` | −1 | undetermined | −3/2 |
| `hc.base_pre` | −1 | undetermined | −1/2 |
| `hc.base_post` | −1/2 | undetermined | −1/2 |
| `hc.base_res` | −1/2 | undetermined | −1 |
| `collapse.fn.weight` | −1 | undetermined | −1/2 |
| `collapse.alpha` | −3/2 | undetermined | −1 |
| `collapse.base` | −1 | undetermined | −1/2 |

The listed initialization powers for the controller projections use the fixed-output readout choice. R2 separately describes `n^-1/2` as a conditional alternative for order-one random routing logits at initialization. R2's order-one η and λ width powers for the `alpha` and `base` groups are local scales for active logits. For an `alpha` contribution this assumes an order-one dynamic readout. These qualifications accompany the tabulated powers. No convention or extraction differences remain after normalization.

## AGREE counts

A cell is one parameter role and one quantity. AGREE means all three sets of reported powers agree in the overlapping batch and duration range. DIFF includes a reported power versus an undetermined power, or a power conditional on the altered Sinkhorn floor. The totals count each cell once even when both `n` and `L` differ. Here `n/c` denotes an unavailable comparison on the same quantity and convention. The separate continuations beyond the common batch and duration range are outside these counts.

| Table | Quantity | AGREE | DIFF | n/c |
|---|---|---:|---:|---:|
| 1 (AdamW) | init σ | 17 | 12 | 0 |
| 1 (AdamW) | μ | 29 | 0 | 0 |
| 1 (AdamW) | η | 0 | 29 | 0 |
| 1 (AdamW) | ε | 0 | 29 | 0 |
| 1 (AdamW) | λ | 0 | 29 | 0 |
| 1 (AdamW) | 1−β1 | 29 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 29 | 0 | 0 |
| **Total** | **203 cells** | **104** | **99** | **0** |

## Raw DIFF cells

Tuples give reported powers in `(n, L, B, D)` order, before monomial formatting. The last two coordinates give the common noise-dominated powers. For every R2 η, ε and λ entry, the signal-dominated powers and full-RMS factors are given in the batch and duration table above. A `?` is an undetermined axis. The dagger identifies the varying-Sinkhorn-floor condition in the reported prescription.

| Parameter | Quantity | R1 | R2 | R3 | Classification |
|---|---|---|---|---|---|
| `embed.weight` | init σ | `(0, 0, 0, 0)` | `(0, 0, 0, 0)` | `(0, ?, 0, 0)` | Scope |
| `embed.weight` | η | `(0, 0, 1/2, -1/2)` | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `embed.weight` | ε | `(-1, 0, -1/2, 0)` | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `embed.weight` | λ | `(0, 0, 1/2, -1/2)` | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.fn.weight` | init σ | `(-1, 0, 0, 0)` | `(-1, 0, 0, 0)` | `(-1, ?, 0, 0)` | Scope |
| `blocks.*.attn.hc.fn.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.fn.weight` | ε | `(-1, -2, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.fn.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.alpha_pre` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.alpha_pre` | ε | `(-3/2, -2, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.alpha_pre` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.base_pre` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.base_pre` | ε | `(-1, -2, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1/2, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.base_pre` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.alpha_post` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.alpha_post` | ε | `(-1, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.alpha_post` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.base_post` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.base_post` | ε | `(-1/2, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1/2, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.base_post` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.alpha_res` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.alpha_res` | ε | `(-1, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-3/2, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.alpha_res` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.base_res` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.hc.base_res` | ε | `(-1/2, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.attn.hc.base_res` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.norm.weight` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.norm.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.attn.norm.weight` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wq.weight` | init σ | `(-1/2, 0, 0, 0)` | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.attn.body.wq.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wq.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.attn.body.wq.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wk.weight` | init σ | `(-1/2, 0, 0, 0)` | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.attn.body.wk.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wk.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.attn.body.wk.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wv.weight` | init σ | `(-1/2, 0, 0, 0)` | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.attn.body.wv.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wv.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.attn.body.wv.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wo.weight` | init σ | `(-1/2, -1, 0, 0)` † | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.attn.body.wo.weight` | η | `(-1, -1, 1/2, -1/2)` † | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.attn.body.wo.weight` | ε | `(-1, 0, -1/2, 0)` | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.attn.body.wo.weight` | λ | `(1, 1, 1/2, -1/2)` † | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.fn.weight` | init σ | `(-1, 0, 0, 0)` | `(-1, 0, 0, 0)` | `(-1, ?, 0, 0)` | Scope |
| `blocks.*.mlp.hc.fn.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.fn.weight` | ε | `(-1, -2, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.fn.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.alpha_pre` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.alpha_pre` | ε | `(-3/2, -2, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.alpha_pre` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.base_pre` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.base_pre` | ε | `(-1, -2, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1/2, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.base_pre` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.alpha_post` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.alpha_post` | ε | `(-1, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.alpha_post` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.base_post` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.base_post` | ε | `(-1/2, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1/2, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.base_post` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.alpha_res` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.alpha_res` | ε | `(-1, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-3/2, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.alpha_res` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.base_res` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.hc.base_res` | ε | `(-1/2, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `blocks.*.mlp.hc.base_res` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.norm.weight` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.norm.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.mlp.norm.weight` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.body.w1.weight` | init σ | `(-1/2, 0, 0, 0)` | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.mlp.body.w1.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.body.w1.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.mlp.body.w1.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.body.w3.weight` | init σ | `(-1/2, 0, 0, 0)` | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.mlp.body.w3.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.body.w3.weight` | ε | `(-1, -1, -1/2, 0)` † | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.mlp.body.w3.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.body.w2.weight` | init σ | `(-1/2, -1, 0, 0)` † | `(-1/2, 0, 0, 0)` | `(-1/2, ?, 0, 0)` | Scope |
| `blocks.*.mlp.body.w2.weight` | η | `(-1, -1, 1/2, -1/2)` † | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `blocks.*.mlp.body.w2.weight` | ε | `(-1, 0, -1/2, 0)` | `(-1, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `blocks.*.mlp.body.w2.weight` | λ | `(1, 1, 1/2, -1/2)` † | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `collapse.fn.weight` | init σ | `(-1, 0, 0, 0)` | `(-1, 0, 0, 0)` | `(-1, ?, 0, 0)` | Scope |
| `collapse.fn.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `collapse.fn.weight` | ε | `(-1, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1/2, ?, -1/2, 0)` | Substantive + Scope |
| `collapse.fn.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |
| `collapse.alpha` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `collapse.alpha` | ε | `(-3/2, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Substantive + Scope |
| `collapse.alpha` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `collapse.base` | η | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `collapse.base` | ε | `(-1, -1, -1/2, 0)` † | `(?, ?, -1/2, 0)` | `(-1/2, ?, -1/2, 0)` | Substantive + Scope |
| `collapse.base` | λ | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `norm.weight` | η | `(0, 0, 1/2, -1/2)` | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `norm.weight` | ε | `(-1, 0, -1/2, 0)` | `(-1, 0, -1/2, 0)` | `(-1, ?, -1/2, 0)` | Scope |
| `norm.weight` | λ | `(0, 0, 1/2, -1/2)` | `(0, 0, 1/2, -1/2)` | `(0, ?, 1/2, -1/2)` | Scope |
| `head.weight` | init σ | `(-1, 0, 0, 0)` | `(-1, 0, 0, 0)` | `(-1, ?, 0, 0)` | Scope |
| `head.weight` | η | `(-1, 0, 1/2, -1/2)` | `(-1, 0, 1/2, -1/2)` | `(-1, ?, 1/2, -1/2)` | Scope |
| `head.weight` | ε | `(0, 0, -1/2, 0)` | `(0, 0, -1/2, 0)` | `(0, ?, -1/2, 0)` | Scope |
| `head.weight` | λ | `(1, 0, 1/2, -1/2)` | `(1, 0, 1/2, -1/2)` | `(1, ?, 1/2, -1/2)` | Scope |

## Full canonical cell table

### Table 1 — AdamW

| Parameter | Update | Quantity | R1 | R2 | R3 | Status |
|---|---|---|---|---|---|---|
| `embed.weight` | AdamW | init σ | `1` | `1` | `1` (undetermined in L) | DIFF |
| `embed.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `embed.weight` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `embed.weight` | AdamW | ε | `n^-1 B^-1/2` | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `embed.weight` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `embed.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `embed.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.fn.weight` | AdamW | init σ | `n^-1` | `n^-1` | `n^-1` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.fn.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.fn.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.fn.weight` | AdamW | ε | `n^-1 L^-2 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.fn.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.fn.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.fn.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.alpha_pre` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn.hc.alpha_pre` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.alpha_pre` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_pre` | AdamW | ε | `n^-3/2 L^-2 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_pre` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_pre` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.alpha_pre` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.base_pre` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `blocks.*.attn.hc.base_pre` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.base_pre` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_pre` | AdamW | ε | `n^-1 L^-2 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1/2 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_pre` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_pre` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.base_pre` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.alpha_post` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn.hc.alpha_post` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.alpha_post` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_post` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_post` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_post` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.alpha_post` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.base_post` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `blocks.*.attn.hc.base_post` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.base_post` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_post` | AdamW | ε | `n^-1/2 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1/2 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_post` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_post` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.base_post` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.alpha_res` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn.hc.alpha_res` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.alpha_res` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_res` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-3/2 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_res` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.alpha_res` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.alpha_res` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.base_res` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `blocks.*.attn.hc.base_res` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.hc.base_res` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_res` | AdamW | ε | `n^-1/2 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_res` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.hc.base_res` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.hc.base_res` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.norm.weight` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.attn.norm.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.norm.weight` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.norm.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.norm.weight` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.norm.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.norm.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wq.weight` | AdamW | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wq.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.body.wq.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wq.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wq.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wq.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wq.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wk.weight` | AdamW | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wk.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.body.wk.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wk.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wk.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wk.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wk.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wv.weight` | AdamW | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wv.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.body.wv.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wv.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wv.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wv.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wv.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wo.weight` | AdamW | init σ | `n^-1/2 L^-1` † | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wo.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.attn.body.wo.weight` | AdamW | η | `n^-1 L^-1 B^1/2 D^-1/2` † | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wo.weight` | AdamW | ε | `n^-1 B^-1/2` | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wo.weight` | AdamW | λ | `n L B^1/2 D^-1/2` † | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.attn.body.wo.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.attn.body.wo.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.fn.weight` | AdamW | init σ | `n^-1` | `n^-1` | `n^-1` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.fn.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.fn.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.fn.weight` | AdamW | ε | `n^-1 L^-2 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.fn.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.fn.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.fn.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | ε | `n^-3/2 L^-2 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.alpha_pre` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.base_pre` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `blocks.*.mlp.hc.base_pre` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.base_pre` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_pre` | AdamW | ε | `n^-1 L^-2 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1/2 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_pre` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_pre` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.base_pre` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.alpha_post` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.hc.alpha_post` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.alpha_post` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_post` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_post` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_post` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.alpha_post` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.base_post` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `blocks.*.mlp.hc.base_post` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.base_post` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_post` | AdamW | ε | `n^-1/2 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1/2 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_post` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_post` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.base_post` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.alpha_res` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.hc.alpha_res` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.alpha_res` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_res` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-3/2 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_res` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.alpha_res` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.alpha_res` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.base_res` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `blocks.*.mlp.hc.base_res` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.hc.base_res` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_res` | AdamW | ε | `n^-1/2 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_res` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.hc.base_res` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.hc.base_res` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.norm.weight` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.norm.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.norm.weight` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.norm.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.norm.weight` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.norm.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.norm.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.body.w1.weight` | AdamW | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w1.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.body.w1.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w1.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w1.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w1.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.body.w1.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.body.w3.weight` | AdamW | init σ | `n^-1/2` | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w3.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.body.w3.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w3.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w3.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w3.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.body.w3.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.body.w2.weight` | AdamW | init σ | `n^-1/2 L^-1` † | `n^-1/2` | `n^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w2.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.body.w2.weight` | AdamW | η | `n^-1 L^-1 B^1/2 D^-1/2` † | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w2.weight` | AdamW | ε | `n^-1 B^-1/2` | `n^-1 B^-1/2 × F_p` (undetermined in L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w2.weight` | AdamW | λ | `n L B^1/2 D^-1/2` † | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `blocks.*.mlp.body.w2.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `blocks.*.mlp.body.w2.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `collapse.fn.weight` | AdamW | init σ | `n^-1` | `n^-1` | `n^-1` (undetermined in L) | DIFF |
| `collapse.fn.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `collapse.fn.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` (undetermined in L) | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `collapse.fn.weight` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1/2 B^-1/2` (undetermined in L) | DIFF |
| `collapse.fn.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `collapse.fn.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `collapse.fn.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `collapse.alpha` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `collapse.alpha` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `collapse.alpha` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `collapse.alpha` | AdamW | ε | `n^-3/2 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `collapse.alpha` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `collapse.alpha` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `collapse.alpha` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `collapse.base` | AdamW | init σ | 0 | 0 | 0 | AGREE |
| `collapse.base` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `collapse.base` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `collapse.base` | AdamW | ε | `n^-1 L^-1 B^-1/2` † | `B^-1/2 × F_p` (undetermined in n and L) | `n^-1/2 B^-1/2` (undetermined in L) | DIFF |
| `collapse.base` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` (undetermined in L) | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `collapse.base` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `collapse.base` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `norm.weight` | AdamW | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `norm.weight` | AdamW | η | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p` | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `norm.weight` | AdamW | ε | `n^-1 B^-1/2` | `n^-1 B^-1/2 × F_p` | `n^-1 B^-1/2` (undetermined in L) | DIFF |
| `norm.weight` | AdamW | λ | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 × F_p^-1` | `B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `norm.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `norm.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `head.weight` | AdamW | init σ | `n^-1` | `n^-1` | `n^-1` (undetermined in L) | DIFF |
| `head.weight` | AdamW | μ | `1` | `1` | `1` | AGREE |
| `head.weight` | AdamW | η | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 × F_p` | `n^-1 B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `head.weight` | AdamW | ε | `B^-1/2` | `B^-1/2 × F_p` | `B^-1/2` (undetermined in L) | DIFF |
| `head.weight` | AdamW | λ | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 × F_p^-1` | `n B^1/2 D^-1/2` (undetermined in L) | DIFF |
| `head.weight` | AdamW | 1−β1 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
| `head.weight` | AdamW | 1−β2 | `B D^-1` | `B D^-1` | `B D^-1` | AGREE |
