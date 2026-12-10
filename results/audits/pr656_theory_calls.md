# PR #656: independent theory calls on A, B/D, E, H (against origin/master 6c55a49)

Read-only audit: nothing was run. Where an item's status on master rests on #676 (9e5741f), the evidence is its
commit/PR text plus the code, not a test run here.

## Status on master

| Item | Status | Why |
|---|---|---|
| A `zero-sgd-reader` | **open** | Hand-built graph with no stream, repeat or traced broadcast: none of #676's changes reach it. |
| B/D Qwen ngram, dense, qsa | **fixed by #676 (unconfirmed)** | `Expand.repeats` (expand.py:44) and its use in `separated` (provenance.py:2446). The commit names the Qwen replica's divergence. #676's PR verification list does not name the 4 Qwen tests: run them. |
| E `gated_residual_broadcast` | **fixed by #676** | `fresh` later-layer draws (provenance.py:2418, 2439). `desiderata_scan` is in #676's "listed failures pass". |
| H `three*` broadcast | **fixed by #676** | `_Builder.broadcast_result` (frontend.py:7939). The frontend broadcast test is in the same list. |

The theory below applies to all four items: it checks that each closed item ended on the right reading, not just
on a passing test.

## Shared lemma: what a member or copy sum's mean really is

Take a copy term T_c = W_c^T g_c, where the draw W_c is independent across copies, Gaussian with variance σ² = 1/fan_in,
and g_c depends on W_c only through y_c = W_c x. Stein's lemma gives E[T_c]_j = σ² x_j E[tr ∂g_c/∂y_c]. That is the TP
Ż term, and it holds exactly, with no oddness needed downstream.
- Its Gauss-Newton part is PSD, so the mean is **coherent across copies**.
- Per copy: mean ~ (d_out/fan_in) κ against fluctuation s ~ (d_out/fan_in)^½ γ, where γ is g's scale and κ its
  sensitivity to y.
- Summed over G copies: coherent Stein part / CLT part = (G d_out / fan_in)^½ κ/γ.
- So the CLT exponent is right **iff the summed fan-out G·d_out does not outgrow the fan-in**, times κ/γ ≤ 1. This holds
  on the width ray (G ~ n/d_h, fan_in ~ n). It fails along an axis that grows G at a fixed fan-in: heads at fixed
  d_model, or an unrouted group on an experts axis.
- `UNCORRELATED_COPY_GRADIENTS` (assumptions.py:800) drops this term. Its text ("r^-1/2 Stein term ... dropped") never
  states the count condition. The premise is stated, so this is not a silent hole. But it is the boundary every
  mean-zero copy reading rests on. **Recommendation:** put the condition in the premise text, and add a negative control
  (a broadcast group, G growing at fixed fan-in) that measures the under-read.

## A: `test_a_reader_contracting_another_axis_keeps_the_statement[zero-sgd-reader]` (open)

**Math.** G_W = g mᵀ with m = Σ_r s_r y_r = n^-½ Σ_{r≤n} u_r x_r + Σ_{r∈c} v_r c_r; only the h rows grow. The h part
is n^-½ · n · E[u_r x_r] + O(1): coherent (n^½) whenever the data have a common product mean (a data mean, or u
correlated with x), CLT (Θ(1)) only when u and x are independent and mean-zero. The terms are apart only by **data**: no
weight draw negates one alone, so no derivation gives the mean zero.
**Size: n^½ in general (attained); Θ(1) only under a mean-zero, independent data law the engine does not declare.**

**What the control measures.** With mean-zero Gaussian inputs (`validate._inputs`), #641's sound bound on W is slack by
n^½ (lr n^-1, predicted ΔW n^-½, actual n^-1). That slack cancels the n^-½ by which the stated
`INPUT_PROPORTIONAL_UPDATE` under-reads W_c's slice. For SGD the change ratio is (actual/read)², so the predicted slope
is ≈ 1 before #641 and ≈ 0 after, matching the measured 0.98 and -0.03. With mean-shifted u and x the bound is attained
(ΔW = n^-½ as predicted), the slice under-read shows again, and the predicted slope is ≈ 1 > 0 + 0.3.

**Where the engine decides it.** W's unindexed axis, `broadcast_axes` (provenance.py:2072), then `_term_paths`
(provenance.py:2133) and `separated` (provenance.py:2370). `verdict` bounds it, "apart by data" (provenance.py:2037-2041),
and `broadcast_parameter_means` reads it "at init too" (provenance.py:2484). The general condition (copies separated
only by data or by unflipped draws are a bound) is correct with no special case and no new premise. Reading them CLT
would need a declared data law (mean zero, independent inputs), which the engine does not have.

**Verdict: check (test) bug.** #641's reading is sound and attained.
**SOUNDNESS: reading this sum as CLT would under-read W's gradient by n^½ on any data with a mean.** Then W's SGD lr
would be n× too large: divergence on real data. Do not move the rule.
- **Fix:** this leg feeds u and x with a common mean, e.g. `validate._inputs(...)` plus 1 on both. That is the regime
  where W's bound is attained, so the control measures the premise's failure alone. Keep the assertion as it is.
  Optionally fix the docstring ("Nothing is stated", while the test asserts it is stated).
- **Pins:**
  - Planted fault: the mean-shifted leg, slope ≈ 1, must fire.
  - Clean case: W's own gradient width slope on mean-shifted data must equal the engine's bounded +½ (attained).
  - Planted under-read: monkeypatch the verdict to mean-zero. The prediction drops to 0 and the mean-shifted measurement
    exceeds it by ½, so the gradient conformance must fire.

## B/D: Qwen replica, `layers.0.mixer.body.wq` / `wk` members (fixed by #676)

**Graph fact.** #656's derivation used softmax attention, but layer 0 is **GatedDeltaNet**:
q = normalize(silu(conv(grouped(x, wq)))).repeat_interleave(V_PER_K) (experiments/models/qwen.py:100-103).

**Math.** dx = Σ_c W_c^T g_c with g_c = Σ_{v∈rep(c)} J_{c,v}^T W_o,vᵀ δ. Each piece is odd in its own W_o slice (up to
the Stein term through δ, the premise), so E[T_c] = 0 and pieces on different slices are uncorrelated. Independently,
the shared lemma gives E[T_c] = Stein only, with G·d_h = n against fan_in = n, so the dropped part is ≤ CLT.
**Size: CLT, √G × member RMS.** The coherent G× reading over-reads by (n/d_h)^½: conservative, but enough to make the
stream LP infeasible.

**Where the engine decides it.** Before #676, `separated` read the repeat's axis (unlinked in `axis_links`) as
**summing** the members, and `own_odd` found no draw past silu: a bound. Now `Expand.repeats` carries each member to its
repeated entries (provenance.py:2446), and W_o's slices make each piece odd (`own_odd`, provenance.py:2410). The flag is
set in `refresh_use_attrs` (base.py:1530) and read in `grouped.BROADCAST_BACKWARD` (grouped.py:46-48). General: a repeat
copies and sums nothing. No premise beyond the existing `UNCORRELATED_COPY_GRADIENTS`.

**Verdict: rule bug,** but a structural misread of a repeat, not #656's "over-conservative premise". #676's repeat fix
is the right one.
**SOUNDNESS on #656's proposed fix (do not adopt as written).** It would read any member set "its own draws separate" as
mean-zero even where nothing is odd. The Stein mean is exact, but it is **coherent**. Along an axis growing G at a
fixed fan-in, that rule under-reads by (G·d_out/fan_in)^½. It is acceptable only with the count condition checked, or
with the condition stated as part of the premise.

**Pins:**
- Clean case: `test_copy_sum.py:1314` (repeat past an even map, mean-zero) and the 4 Qwen tests.
- Planted fault: the same graph with the repeated axis **summed** before the readout (`sum` over G2) must stay a bound.
- Planted fault for the premise boundary: a broadcast group on a `heads` axis at fixed width with a PSD-curvature
  readout. Measured, the member-sum slope must exceed CLT. Register it as a negative control of
  `UNCORRELATED_COPY_GRADIENTS`.

## E: `gated_residual_broadcast` (fixed by #676)

**Math.**
- dgate = Σ_d g_d f_d. On every backward path, copy d is read by a column slice of a weight that contracts d:
  - `head`, after the stack;
  - the next layer's W_up / W_gate, through the stream.
- Flipping that slice negates copy d's summand alone, up to two corrections:
  - the Stein term (the premise);
  - the norm's statistic coupling, -x̂_d (x̂·Wᵀδ)/(n·rms). It is O(1/n) per term and coherent in d (x̂_d f_d has a mean,
    since h contains gate·f), so it sums to Θ(1): the CLT order.
- **Size at init: CLT, √n × term.** In training a common part builds. It is read separately: `CopySum.common` via
  `_trained_after`, under `Assumptions.copy_common`.
- #656's route (oddness in W_down) is not the operative one. Its conclusion (CLT at init) is right.

**Where the engine decides it.** Before #676 the stream path reached the next layer's W_gate, which is in gate_d's
lineage (the block reused), so value = None: a bound. Now `fresh` gives a later layer's own draws no effect on the value
at t (provenance.py:2418); `local_sources` (provenance.py:625) excludes depth-tied parameters and those read outside the
block. General: an untied layer ℓ+1 draw is independent of layer ℓ's value. No new premise.

**Verdict: rule bug (over-conservative),** fixed by #676. Sound.
**Pins:** clean case, the scan (no conflict under adam, muon, sgd); planted fault, `tie_depth` on W_gate must keep the
bound (`fresh` must not apply to tied draws); measured, the gate gradient's init width slope equals the CLT exponent at
depth ≥ 2.

## H: `three` / `three_reversed` vs `three_expand` (fixed by #676)

**Math.**
- y_i = x_i (Σ_s B_s)(Σ_o C_o), so ∂L/∂B_s = Σ_i x_i g_i ΣC, with g_i = (outᵀδ)_i.
- Each term is odd in `out`'s column i, and separately in W_x's row i, up to Stein. The Stein mean
  σ_out² E[x_i y_i H] sums to ≤ the CLT size, because count n = out's fan-in.
- **Size: CLT.** The explicit form's mean-zero reading is right; the implicit form's bound over-read B's gradient by
  n^½ (ε 1 against n^-½). That was conservative, not unsound.

**Where the engine decides it.** A frontend axis bug: an implicit `mul` kept its first operand's axes
(`replace(a, ...)`), so the size-1 axis lost its lineage, the links failed and B's copies were unseparated.
`broadcast_result` (frontend.py:7939) now takes, per position, the operand torch does not broadcast; `row_major_kept`
skips single axes. General: the same function gives the same graph. No premise.

**Verdict: rule (frontend) bug,** fixed by #676.
**Pins:** clean case, the existing equivalence test (all 7 forms); planted fault, the result axes re-planted as the
first operand's, so the implicit form's rendered rules differ and the equivalence test fires.

## One-line verdicts

- **A:** check bug. #641's coherent bound is sound and attained on data with a mean; reading it CLT would be an n^½
  under-read. Fix the control by feeding mean-shifted u and x.
- **B/D:** rule bug, a repeat misread as a member sum. Fixed by #676 (run the 4 Qwen tests to confirm). #656's
  own-draw rule is unsound without the count condition.
- **E:** rule bug, over-conservative: later layers' own draws make the gate copies odd. Fixed by #676's `fresh`; CLT
  at init is right.
- **H:** frontend bug: an implicit broadcast's result axes were wrong. Fixed by #676's `broadcast_result`; the explicit
  form's CLT is right.
