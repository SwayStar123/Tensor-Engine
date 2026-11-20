# Referee: `results/pro_answers/routing-fable.txt` (frozen init map on an in-block grown change; PROP / PROP_GROWN)

My own scripts and raw output are in `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_routing/`:
- `drift.py` / `drift2.py`: an SGD pre-norm stack with the Lean `linChg` channel model, gradient-checked (fd −0.565322 vs −0.565322).
- `drift_sign.py`: the same stack with sign updates (first-step Adam).
- `thm1.py`: the Theorem 1 check.
- `out_*.txt`: raw output.

Setup: n = 128, L ∈ {16, 64, 256}, 3 seeds, T = 2, a = 1. I ran nothing in the repo.

## Verdicts

| Claim | Verdict |
|---|---|
| Rule "independent over depth **iff** no in-block grown factor" | **Right as the engine's reading, overstated as an "iff".** An in-block grown factor upstream of the init map makes aligned a sound upper bound, attained generically. But the answer's own Theorem 4 lists in-block grown words that are independent (tr D = 0; stop-gradient). A word with no grown factor keeps its k built share. |
| Theorem 1 | **Proved.** I re-derived it: per column, E\|w wᵀy − s²y\|² = (μ₄ + (p−2)s⁴)\|y\|², the columns are independent, and the weights are d_k². Numerically the mean is within 1 % and fluctuation / formula is 0.993–1.003 for Gaussian, Rademacher and uniform entries at (p, m) = (8,8), (5,20), (20,5). |
| Theorem 2 | **Proved** under its hypothesis that (D, y, r) is independent of W. Cross terms are k²⟨m_l, m_l′⟩. Within a block, the odd moments vanish. The hypothesis is (H1), stated. |
| Theorem 3, eq. (2) | **Proved** under (H1)–(H3). My code matches it: cos(measured, (2)) = 0.991–0.995 at L = 256 and \|pred\|/\|drift\| = 1.00 ± 0.03, for tanh and ReLU at every α. ηc² = a/L, so (2) has no α. The Hermite lemma is unnecessary for monotone φ (ReLU, tanh): φ′φ′ ≥ 0 pointwise. It is needed only for GELU / SiLU. |
| Σ_l c B⁰ dh₃ is L⁰ for every α ∈ [½, 1] and T ≥ 2 | **Confirmed**, slopes 64→256 below. At α = ½ the SGD drift still rises slightly at L ≤ 256 (+0.13 to +0.16), and (2) tracks that rise, so it is a finite-L effect and not a misfit. |
| Engine `Sprop` L^(½−α) under-reads the PROP channel on all of α ∈ (½, 1] | **Right**, and it corrects the given (which said only α = 1). At α = ¾, Q's slope is −0.20 / −0.26 (toward −¼) while the drift is flat. The value ½−α stays correct for Q alone, which is what PROP should hold. |
| Numerics | **Exponents reproduced; magnitudes are setup-specific.** In my SGD single-input setup the drift is ~30× smaller than the answer's, and at L = 256, α = 1 it is below Q (tanh .0017 vs .0037). Reason: RMS norm makes Δν ⊥ ν to first order, so ⟨ν^s, Δν^t⟩ is second order in the step. Sign updates break this (⟨sign ν^s, Δν^t⟩): the drift is then .026 vs Q .019, as the answer reports. |
| Theorem 4 table | **Heuristic**, as labelled. The rows are consistent with Theorems 1–3. |
| PROP_BUILT replacement | **Correct and general; it is one semantic route, not one edit.** Relabelling PROP_BUILT back to PROP_GROWN recovers the old table except for one route: a built word under a decorrelating init map is no longer demoted to PROP. No role or name enters, since the channel carries the history. Three further edits come with it, though: (a) the stream reads must see PROP_BUILT (`GROWN_RESPONSE_READ`, `hyper_residual.GROWN_READ`, `depth_push`, `solve.py` S row and its forward copy); (b) the "share = 0" gain on a PROP_BUILT input is a second, separate rule change; (c) the Lean rule-language mirror (`Rules/Read.lean:actingRoutes`) and about 30 RuleCheck / AbsInt proofs keyed on "prop_grown". The answer omits (c). |
| No emitted coefficient moves | **Verified by trace for `prenorm_mlp_stack` and the routing change alone.** See below. Bundling (b) voids this when fan_in > fan_out along an axis. For the full grid it is plausible but must be shown by a coefficient-identical golden diff. |
| Learned-gain argument against a per-op flag | **Right.** Under today's routing, γ (`decorrelates` false) passes the inherited change and emits G_γΔν into the same PROP_GROWN at W_up. G_γΔν has columns A⁰ᵀd, so A⁰ acts coherently with mean s²⟨ν^s, Δν⟩ d. No per-op flag can split one channel. Under PROP_BUILT, γ sends the inherited part to PROP_GROWN and the grown part to PROP_BUILT, and W_up then demotes only the inherited part. |
| SHARED variant | **Reject, not just "unverified".** `own` = SHARED ∪ LOCAL feeds `non_lazy` (`solve.py:1615`), `Derivation.own` and `attained_own`, so a propagated term would count as an update's own change. |
| Failing test (§5) | **Unsound as designed** (below). |
| Lean plan | **Incomplete.** It omits the rule-language mirror. `linChg_built` with a per-layer `built` flag is a role constant; use Fin 5 (spec). |

Drift slopes 64→256 (my code):

| update, φ | quantity | α = ½ | α = ¾ | α = 1 |
|---|---|---|---|---|
| SGD, tanh | Σ c B⁰ dh₃ | +0.16 | +0.03 | +0.04 |
| SGD, tanh | Q | +0.10 | −0.20 | −0.45 |
| SGD, ReLU | Σ c B⁰ dh₃ | +0.13 | −0.00 | +0.09 |
| SGD, ReLU | null (B⁰ resampled per block in the product) | −0.36 | −0.49 | −0.38 |
| SGD, ReLU | whole channel 2 (Q + B⁰dh₃) | +0.06 | −0.26 | −0.34 |
| sign, ReLU | Σ c B⁰ dh₃ | +0.02 | −0.11 | +0.01 |
| sign, ReLU | null | −0.44 | −0.50 | −0.42 |
| sign, ReLU | whole channel 2 | +0.07 | −0.14 | −0.17 |

## Why no coefficient moves (`prenorm_mlp_stack`, routing alone)

- **The `Sprop` row** (`solve.py:1623`) is Sprop ≥ every PROP term + ½:
  - Q gives ½ − α.
  - The moved term is per-block −1 at every α (k + gain(G_a) = −α + (α−1)), so it gives −½.
  - max(½−α, −½) = ½−α on α ≤ 1. Removing the moved term therefore leaves Sprop unchanged, and with it every row that reads it: the next block's Change(0), the head, and `bounds._depth_sums`.
- **The new S-row** S ≥ k + σ_B·gain + [grown_A · `updates` · DX] + 1 is implied by the same parameter's existing LOCAL row S ≥ k + σ_B·gain + [mu_A · `updates` · X] + 1. Three facts give this:
  - grown = mu on every solve axis (`solve.py:4454`; the LP has no duration axis);
  - both terms use the same `Ref("updates")` gains (`linear.DELTA`);
  - DX = S ≤ 0 = X (the bound row `S ≤ ONE`).
  The new row is tight at the solution (0 ≤ 0) and never binding. The answer's "becomes binding through the stream" should read "tight, implied".
- **The rekeyed `GROWN_RESPONSE`.** Its Require (per_block + L ≤ S) is the same inequality, and its forced response is O(1).
- **In general graphs** the same domination holds wherever dx ≤ x at V's input, but that is not proved for the whole grid. Stated rows, certificates and nondegeneracy attributions will change. The coefficient tables must not.

## The failing test (§5)

- **Wrong optimizer for the scaffolding.** `tests/prenorm_scaffolding.py` is Adam-only (`derive_adam`, `direction: "adam"`, ALPHAS {1, ½}). Under SGD the coupling is second order and weakest.
- **The statistic mixes Q with the moved term.** At α = 1 the whole channel-2 slope is −0.34 (SGD) or −0.17 (sign), against `Sprop` −½. Detection then rides on a tolerance comparable to the finite-L transients I see (±0.15).
- **The T = 1 "null" is degenerate.** dh₃ ≡ 0, and `loglog_slope` raises on zeros. It calibrates nothing.
- **Sound design:**
  - Use the shipped Adam scaffolding at α = 1, 3 seeds, L ∈ {64, 256}, with 16 dropped as transient. Use ≥ 3 depths if budget allows.
  - Split `lin_chg`'s channel 2 into W0@dx2 and W0@dx3.
  - Statistic: the depth slope of rms(Σ_l k W0_b dx3_l).
  - Prediction from the derivation: ≤ the depth exponent of the stream channel the term is routed into. Today that is `Sprop` = −½, so the test fails. After the fix it is `S` = 0, so it passes. Also assert W0@dx2 ≤ `Sprop`, which passes both today and after.
  - Null at the operating point: the same statistic with W0_b in that product replaced by an independent copy per block. This gives slope ≈ −½ and shows the detector separates (gap ≈ 0.45).
  - Tolerance from the seed spread of the null.
  - α = ½ is the agreement control (both readings 0).
- **Structural companion.** It is cheap but nearly restates the new routing. Keep it only as a regression check.

## PR #350 (`cl-attnres-depth-rule`, unmerged; master is at 9ca8e43e5)

- **Not touched:** `acting_routes`, `Channel`, `linChg` and `Read.lean:actingRoutes`.
- **Overlaps on the same lines:**
  - `rules.depth_coherence` is now `(channel, op, a) -> Coherence | Beta`: the update-built channels follow `Assumptions.depth_coherence`.
  - `base.stream_depth_sums`.
  - `vocabulary.depth_how`.
  - `solve._repeated_reads` / `_stated`.
  - `residual.GROWN_RESPONSE` becomes `grown_response(...)`.
  - `depth_push`, which is now a new `GROWN_RESPONSE_READ` consumer.
  - Lean `depthCoherencePolicy` with the "prop_grown" cases in `Delta4` / `PerOp6Delta` / `GrownBridge`.
- **Land #350 first**, then write PROP_BUILT against its signature. PROP_BUILT is update-built, so it joins PROP_GROWN's branch: it follows the stated coherence and is not hard-wired aligned.

## Implementation spec (after #350)

1. **`rules.py`.**
   - Add `Channel.PROP_BUILT`, described as "an inherited change acted on by a grown map since the last stream read", and add it to `CHANGE_CHANNELS`.
   - Use the answer's `acting_routes` verbatim.
   - In `depth_coherence`, put PROP_BUILT in the update-built set.
2. **Stream crossing: one fold.** Where an op with `stream_role == "update"` (residual, hyper_residual, depth_push) evaluates its delta, read the branch's change in prop_grown as max(prop_grown, prop_built) and its prop_built as None. Do this in the sweep, not in each rule. It is role-free, keeps `GROWN_RESPONSE_READ` / `GROWN_READ` unchanged, and lets the G_a word enter the near-identity Require. Also add PROP_BUILT to the S collections (`solve.py:1627` and `:7775`).
3. **Consumers.**
   - `solve` `_stated` / grown-branch checks (≈6945, 7009, 7033): treat "grown" as PROP_GROWN or PROP_BUILT.
   - `nondegeneracy._targets("S")`: add PROP_BUILT and the `Dprop_built` target.
   - `stream_depth_sums`: read the branch's grown ∪ built part with its coherence, not the whole of `d.delta` independent. That is a pre-existing looseness, now fixable.
4. **Do not bundle** the "share = 0 gain on a PROP_BUILT input". It is a separate rule change with its own golden check.
5. **Claims text.**
   - `assumptions.DEPTH_COHERENCE` and `RESIDUAL_DEPTH_SUMS` statement: PROP excludes in-block grown words, and prop_built is read coherently.
   - `claims/trained_stack.py` wording.
6. **Lean.**
   - Update `Rules/Read.lean:actingRoutes` and the channel lists in the RuleCheck / AbsInt proofs, then `python -m tensor_engine.rulelang --write`.
   - `TrainedDeep/Net.lean` `linChg` over Fin 5:
     For a linear layer, which decorrelates:
     - ch2 = kW0(dx2 + dx3)
     - ch3 = 0
     - ch4 = kG(dx2 + dx3) + k(W0 + G)dx4
     - `ss_succ` sums all five.
   - Then `M.db · 2` = k B0 dh₂ = Q for every T. Mirror the same in `tests/prenorm_scaffolding.lin_chg`.
7. **Gates.**
   - The derivation golden regenerates with **identical coefficient tables** across the grid. Any coefficient diff is a finding, not a regeneration.
   - The §5 test redesigned as above.
   - Add a findings entry: the drift is second order under single-input SGD with an RMS norm, and first order under sign / Adam updates.
