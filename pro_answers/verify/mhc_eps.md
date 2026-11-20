# Referee: mHC gate ε after #283 (6495fea) and Rope lineage after O16 (0d33e81)

Read-only on master 9ca8e43e5. No pytest, Lean, builds or derivations were run. The numerics are numpy scripts
(float64, complex step) in `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/mhc_eps/`:
`copy_term.py`, `mixing_grad.py` / `mixing_grad_wide.py` (a port of `hyper_residual.conformance_graph`'s network) and
`rope_scores.py`. The engine values quoted below come from the failure diff in
`scratchpad/mhc-gated/c_4f0fc95c83338234e687f0100556.txt:89-93`, not from a run of mine.

## Correction to the brief

In `conformance_graph`, S_res and W_res do not split as "S n^-1 / W n^-1/2". Both move together:

| case | S_res (grad, lr, ε) | W_res (grad, lr, ε) |
|---|---|---|
| Sinkhorn ε = 0 | (L^-1, 1, **L^-1 n^-1**) | (L^-1, n^-1, **L^-1 n^-1**) |
| Sinkhorn ε = 1e-6 | (L^-1, 1, **L^-1 n^-1/2**) | (L^-1, n^-1, **L^-1 n^-1/2**) |

Per entry, S_* = Σ_pos (gate-logit cotangent) and W_* = Σ_pos xh ⊗ (cotangent), with xh entries Θ(1). So every S/W pair
has one gradient order, and one ε.

## Item 1: what ε is added to, and its order

Adam adds ε to √v̂, the gradient's **per-entry RMS**, not to the second moment. Since #283, the engine sizes ε at the
smallest such reading over the run (`solve.eps_readings`, `mono_min`).

Mixing logits Z → B = sinkhorn(Z), and G_jk = ∂L/∂B_jk = ⟨X_j, g_k⟩. Write X_j = m + dev_j and g_k = ḡ + c_k. Then:

- **Column-constant parts** (⟨m, ·⟩) are annihilated by exact column sums. The **row-constant part** ⟨dev_j, ḡ⟩ is
  annihilated by the row sums, up to ρ^(K−1). Only the doubly-centred ⟨dev_j, c_k⟩ survives. This is the mechanism of
  `sinkhorn.md` Lemma 3, here along width.
- **At init with zero gate biases**, W_post, W_head_pre and W_res have σ n^-1 (`test_streammix.py:158-161`). So C's
  spread across streams, pre's spread and the logits are all n^-1/2. That gives dev ~ L^-1 n^-1/2 and c ~ n^-3/2
  entries, so the doubly-centred init gradient is ~ n^-3/2 per entry.
  - The engine reads the uncentred ⟨dev_j, g_k⟩ (`HyperResidual.copy_backward` hands the mixing grad=g), which is
    L^-1 n^-1: an **upper bound, not attained**.
  - Measured on the port (block 1, K = 20, 16 seeds, d = 64..4096): slope **−1.38, −1.43, −1.29** per doubling. The
    repo's own note (`test_tp_primitives.py:979`) measured r^-1.43. Both say the order is not −1.
- **The Sinkhorn-ε channel** (`Sinkhorn._source_constant`): ε·C·ρ^(K−1) times the cotangent, with ρ taken at
  H+1 = Θ(1) (`SINKHORN_COLUMN_SENSITIVITY`, "an artefact of the interpolation route").
  - The executed rate is ∝ (logit scale)². In `copy_term.py`, the slope per octave of σ_z is ≈ 0 at K = 1, +2 at K = 2
    and +3.5 at K = 3.
  - At init the logits are n^-1/2, so the term is ~ n^-(K−1) below the engine's reading.
  - At K = 20 it sits at the 1e-19 float floor at every width (block 0 of `mixing_grad.py`, ε = 1e-6). The engine
    instead reads it as L^-1 n^-1/2 and lets it lift the minimum.
  - At K = 1 it is alive. Even there it sees only ⟨m, c_k⟩ (the doubly-constant ⟨m, ḡ⟩ hits Σ_k ∂s_k/∂Z = 0), so it
    is ~ n^-1 (measured −0.87 per doubling over 32..1024 at 6 seeds), not n^-1/2.
- **Training**: dev Θ(L^-1) and c Θ(n^-1) are coherent, so the gradient is L^-1 n^0. Both channels agree, which is why
  the grad/lr columns match.

**Verdict on (a): the test is right and master's rule is wrong.**
- The claim "Sinkhorn ε > 0 reads as ε = 0" holds in fact at K = 20. Master's n^-1/2 comes from using an upper bound
  (constant ρ) as the *smallest* reading, which inverts its role.
- Master's n^-1 at ε = 0 is also an unattained upper bound: the true init order is ≈ n^-3/2.
- So min-sizing over-sizes ε by ≈ n^1/2 (ε = 0) and ≈ n (ε > 0) against its own goal ("so it damps no step").
- Do **not** rewrite (a) to expect −L − W/2. The mhc-gated worktree's patch does exactly that, with hand-written
  exponents: reject it.

**Consistency with `sinkhorn.md`:** this is the width twin of its depth finding. Bulk alpha_res/base_res are L^-2,
while the engine's L^-1 comes from the uncentred cotangent and the constant-rate defect. The same two fixes cure both.
On the DeepSeek names:
- alpha_res·fn_res ≅ W_res and base_res ≅ S_res.
- `hc.fn` being "already right" was a depth statement only. Along width, its per-entry ε is min over the pre/post/res
  slices. Whether the res slice's ≈ n^-3/2 init order lies below the pre slice's is **UNVERIFIED**.

**Other gates** (my derivation; the engine's values are not checked):
- **post**: L^-1⟨b, g_k⟩, n^-1/2 at init and n^0 in training.
- **pre**: the norm's radial annihilation kills the mean part, leaving ⟨dev_j, g_h⟩ ~ L^-2 n^-1 at init and L^-2 in
  training (engine grad L^-2 ✓).
- For neither does the ε order rest on the Sinkhorn channel.

**(b) `test_hyper_residual_limit`:** its ε = 1e-6 is a hand-written constant. The docstring's "far above rounding,
far below the gradients" held only while ε's exponent equalled the gradient's.
- In the limit, an ε whose exponent is below the gradient's leading order is dropped (`tp/updates.py:380-393`: eps_c = 0
  unless eps.exp == top). That is `EPS_BELOW_TRAINED_GRADIENT`.
- Block 0's gates (exactly zero: exchangeable copies) and block 1's (they cancel in every kept order) then take
  undetermined eps-free steps, and everything downstream is undetermined. That explains the 80+ rows, and why reverting
  `tp/` does not help.
- Retuning 1e-6 would fit a constant to pass: reject that.
- The principled test asserts the limit matches the finite network with the rule's own ε. That needs three things:
  1. the limit reads block 0's zero as exact from the engine's derived `onset.block_null` (exchangeability, not parity);
  2. block 1's gradient at its true doubly-centred order, with ε at that order (item W1), so eps.exp == top and Adam's
     step is determined;
  3. a float64 finite reference (or ε checked from the rule to be above u × the cancelled term at the largest ratio), so
     rounding is never normalised into steps.

  The refusal set should then be the stated ones only.

## Item 2: Rope lineage and the lost `vanishing` finding

The lint (`linting._vanishing`) reports `derivation.regimes()` reads that vanish. In the growing-head-dim Llama (heads
fixed at 2, head_dim = width/2, `test_community_model_corpus.py:99-115`), the one `vanishing` is attend's ratio
diagnostic "head-specific score part" (`attend.py:91-102`): init scores vs trained, n^-1/2 when the head_dim sum is CLT
at init (as `test_regimes.py:82-95` asserts for plain attention).

RoPE does not change that:
- Within a rotation pair at one position, E[q_rot,i q_rot,i'] = 0 (orthogonal rows), and q and k are independent.
- So the terms of q_rot(m)·k_rot(n) stay uncorrelated: the sum is CLT. Measured in `rope_scores.py`: rms/√d = 0.96, 1.06,
  1.03, 0.93 for d = 64..4096, identical to unrotated.

The finding was therefore a **true positive**, and losing it is an engine over-statement (CORRECT that it is a bug):
- With `lineage.paired`, each rotated entry's swapped-half own piece has a different `_line` than its own piece. So
  `repeated_along`'s `one_read` exemption does not apply, and W_q / W_k read as repeated along head_dim.
- `product_coherence` then finds no CLT source, and the init scores read coherent.
- This is consistent with `test_lineage.py:992` ("lineage cannot tell copies from a rotation"). I inferred this
  mechanism from the code and did not execute it: **PLAUSIBLE**.
- The paired criterion ("no two terms read one entry") is sufficient for CLT but not necessary. A pairing whose
  partners are uncorrelated keeps the CLT size.

**Rule: restore the finding (engine bug). Do not update the expectation.**

## Work items for engineering

1. **ε channel rate at the logits' scale** (`primitives/sinkhorn.py:_source_constant`, `_copy_defect`;
   `claims/sinkhorn_sensitivity.py`).
   - Change: a small-logit rate claim, ρ ≤ c·(logit range)² (needs a Lean proof; the executed slope is in
     `copy_term.py`), so the copy defect reads ε·ρ^(K−1) at the logits' derived scale.
   - Until it is proved, an ε sized at a reading that rests on this unattained bound must state `EPS_DAMPED_ONSET`.
   - Proof: `test_depth_transferred_eps_keeps_the_exact_column_reading_of_the_mixing_gradient` passes **unchanged**.
     Add a K = 1 case where the channel is alive and ε must differ; it is the detector that must fire.
2. **Doubly-centred mixing reading** (`sinkhorn.md` build-order items 2–3: `copies.py` position-keyed centring,
   `HyperResidual.copy_backward` with grad = c, `HYPER_COTANGENT_DEVIATION`).
   - It moves the S_res/W_res init order to ≈ n^-3/2 and the bulk to L^-2, and with them ε.
   - Proof: an executed conformance row for the S_res init gradient along width at K = 20 (predicted −3/2; port
     −1.29..−1.43) and along depth (`sinkhorn.md` gate 5).
3. **`test_hyper_residual_limit`** (`tp/` reads `onset.block_null` as exact zeros; `tests/tp_checks.limit_vs_finite` /
   `tp/finite.py` get a float64 reference).
   - Then drop `eps=1e-6`, run the rule's ε, and assert that the refusals are only the stated ones.
   - Depends on 2 for block 1. Until then, a strict xfail citing this file is the only acceptable interim. It keeps the
     assertion; no retuned constant.
4. **Rope CLT** (`lineage.repeated_along` / `provenance.product_coherence`).
   - Change: a rotate-half pair whose two own pieces read one frame through one map at swapped lines is not a repetition
     for an independent second operand (its partner terms are uncorrelated). Self products stay coherent
     (`_rotated_self`).
   - Proof: the 4 `test_community_model_corpus[*growing_head_dim]` pass with ROPE_LINT unchanged. Add a `test_lineage`
     row asserting that rope(q)·rope(k) over the rotary dim is CLT, checked against an executed slope as in
     `rope_scores.py`, with `_rotated_self` still coherent.

## Rejected

- Updating (a) to expect L^-1 n^-1/2 (or −L − W/2, the mhc-gated patch): it enshrines an upper bound used as a minimum,
  with hand-written exponents.
- Retuning (b)'s 1e-6 to a width-scaled value: it fits a constant to pass.
- Updating ROPE_LINT to drop `vanishing`: the finding is true (RoPE scores are CLT at init).
