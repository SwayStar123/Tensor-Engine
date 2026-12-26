# Four calculi: selection, recurrence with state, fixed-point iteration, depth products

Design only. Master `bbf02df` (2026-12-26). No shipped code changed, nothing run except `wc`/`grep`/reading. Counts are
from the files. **(J)** marks a judgement or an estimate. Builds on `origin/cl-contraction-census`
(`results/contraction_census.md`, "the census"), which put route, delta_rule, sinkhorn and hyper_residual in class (c):
"own rule, the calculus lacks a building block".

## 0. Summary

**The main finding (J): the four are two calculi, not four.**

- **B (recurrence), C (fixed-point iteration) and D (depth products) are one object.** Each is a *perturbed linear
  iteration along an axis*, `e_{t+1} = A_t e_t + u_t`, read three ways:
  - B: along positions. `A_t` is the state transition.
  - C: along iterations. `A_t` is the linearised sweep, and the forward value is a fixed point.
  - D: along depth. `A_t` is the stream transport.

  Each needs only two things:
  1. One theorem, proved once: a **chain bound**. The accumulated response is
     `Σ_t (Π_{s>t} ρ_s) |u_t|`, with three regimes:
     - contractive: memory `1/(1−ρ)`, uniform in the count;
     - marginal (ρ ≡ 1): memory = count;
     - near-identity (`ρ ≤ 1 + c/T`): `e^c` times the marginal bound.
  2. A per-structure **contraction fact**: `ρ_t` in a named seminorm. The fact checkers are:
     - ScalarBounds ranges, for diagonal gates;
     - the rank-one erasure lemma (already `Core/Premises.erasure`);
     - a Dobrushin floor, for stochastic matrices;
     - a Schur test from row and column sums.

  The accumulated response then enters the **existing** contraction law `SumGains(M, how)` with `M` the chain's
  effective count. That is the missing building block the census named: "C applies to each increment, but the count of
  coherent increments (memory) is a separate fact."
- **A (selection) is separate.** It is order statistics. Its core theorem already exists in Lean in general form
  (`RouteFlips.flip_iff`, `flip_gap_lt`, `flip_measure_le`). What is missing is a generic `Sel` reader, not new
  mathematics.

**Ranking by value per effort (J):**

1. **CHAIN core + B (recurrence).** Flips the `cumsum_mixer` probe, opens the SSM / linear-attention family as
   derivations rather than one hand-matched shape, and reuses `TimeFilter`'s geometric-tail decider. Build first.
2. **D (depth products)** on the same core. Cheap once CHAIN exists. Turns the "constrain it with g.sinkhorn" refusal
   into a derived near-identity lr rule for unconstrained hyper-connections.
3. **A stage 1 (generic `Sel` reader, margin still stated).** Mostly Python plus a small core decider. Unlocks expert
   choice, k-max pooling / token pruning and argmax. Deriving the margin law (stage 2) is hard theory with a refuted
   unconditional version (P25), so it is gated.
4. **C (fixed-point iteration).** Mostly consolidation. The Sinkhorn n=4 moment numerics (810 lines) stay. Muon's
   quintic is not a contraction (it is an invariant band), so the family is narrower than it looks. Do its Dobrushin
   piece as part of D; leave the rest.

## 1. The shared core: CHAIN (serves B, C, D)

**Mathematical object.** A sequence of linear maps `A_t` on a normed space (or a seminorm on a quotient), and forcing
terms `u_t`, along an axis of length `T` (positions, iterations, depth). The response is `e_T = Σ_t Φ_{T,t} u_t`, where
`Φ_{T,t} = A_{T−1} ⋯ A_t`.

**The one theorem (Lean sketch).**

```lean
theorem chain_bound {T : ℕ} (ρ a e : ℕ → ℝ) (hρ : ∀ t, 0 ≤ ρ t)
    (h0 : e 0 ≤ a 0) (hstep : ∀ t < T, e (t+1) ≤ ρ t * e t + a (t+1)) :
    e T ≤ ∑ t in range (T+1), (∏ s in Ico t T, ρ s) * a t
-- regimes, as corollaries:
--  contractive:   (∀ t, ρ t ≤ r) → r < 1 → (∀ t, a t ≤ A) → e T ≤ A / (1 - r)          -- uniform in T
--  marginal:      (∀ t, ρ t ≤ 1) → e T ≤ ∑ a t                                        -- count
--  near-identity: (∀ t, ρ t ≤ 1 + c / T) → e T ≤ exp c * ∑ a t                        -- discrete Grönwall
-- second-moment form (independent increments): E e_T² ≤ ∑ (∏ ρ²) E a_t²  → memory 1/(1-ρ²)
```

The abstract form is about operator norms: `‖Φ_{T,t}‖ ≤ Π ρ_s` by submultiplicativity, in any seminorm that the `A_t`
respect.

**Exponent form.** This is the executable decision in the core.

- Inputs: the count's Mono `T`, the gap `g = 1 − ρ` as a Mono (or "exactly 0", or "≤ c/T"), and the forcing's
  exponents.
- Output: the effective count `M = min(T, g⁻¹)`, as a max-of-linear-forms exponent (the LP's envelope form already
  carries min/max), or a refusal ("expansive").
- `SumGains(M, how)` then applies unchanged, with `how` coming from the core coherence verdict (init) or the stated
  premise (training), as today.

**Reuse.**

- `Core/TimeFilter.lean` (284 lines) already decides "finite heads + geometric tails `Σ c_j r_j^k` with gaps on
  clocks": sum, `Σh²/(Σh)²` (one over the effective count), and tail memory, with soundness proofs. Its gaps run on
  `Order⟨batch, steps⟩`.
- Generalising `Order` to a Mono over any axis makes it the B decider for scalar and diagonal decays (J). Optimizer
  memory classes stay optimizer-side, as census B corrects. They are the same mathematics but declared per transform,
  and stay so.
- Existing Lean seeds:
  - `Proofs/Recurrence/DecayWeights.weight_sums_le` (≤ min(t+1, 1/(1−ρ))): the contractive and marginal regimes, for
    the delta scan only;
  - `Proofs/HyperFeedback/` (P18's feedback expansion of `(A_l + B_l)Δ_l + f_l`);
  - `HyperDepth.stack_disagreement`;
  - `SinkhornSensitivity/Contraction.pot_contract` (geometric iterates).

  These are three hand-made instances of `chain_bound`. CHAIN restates them as corollaries and deletes the bespoke
  statements (calculus first).
- `assumptions.py:1236` says outright that "the e^K bound by discrete Gronwall is not formalised". CHAIN's
  near-identity corollary is exactly that.

**Decidable vs stated.**

| item | verdict |
|---|---|
| `chain_bound` and its regimes | proved once (Lean) |
| `M = min(T, g⁻¹)` from Monos, expansive → refusal | decided (executable, extends `TimeFilter`) |
| `ρ_t` for a given transition term | decided by a per-structure fact checker (sections B, C, D) |
| trained gap (gates learn toward 1) | **stated** (`TRAINED_MEMORY` exists); or a desideratum row, see B.3 and D.3 |
| coherence of increments within the memory window | core verdict at init, stated in training (unchanged) |

**Plug-in, with no base-class hook.**

- One rule-language combinator, `Chain(count, gap)`. It is an `Expr` yielding the effective count and is used as
  `SumGains(Chain(...), how)`. It sits beside `SumGains` in `rulelang/__init__.py`, `rulelang/lean.py` and
  `Rules/Lang.lean`.
- It is backed by a new claim `CHAIN_MEMORY` (exponent `min(count, −gap)`), proved by `chain_bound`.
- Certificate rows stay `Why.rule` rows citing `CHAIN_MEMORY`. The gap enters as a decided fact (a new
  `CertData.parse` decider beside `Coherence`/`Overlap`) or as a `Source.premise`.

**Size (J).** Lean 300-500 lines (theorem, regimes, the Order-over-axes generalisation of `TimeFilter`, a decider
wrapper). Python 100-150 lines. Re-crediting `weight_sums_le` and `pot_contract` deletes their bespoke statements.

**Kill conditions.**

- (i) Restating `weight_sums_le` / `pot_contract` / `stack_disagreement` as corollaries needs more than the three
  regimes (a fourth regime means the abstraction is wrong).
- (ii) Generalising `TimeFilter.Order` breaks its soundness proofs beyond a mechanical re-index.

## A. SELECTION (order statistics)

### A.1 Object and theorem

`Sel_k(s)` along an axis `a` of extent `N` is the indicator of the `k` largest entries, with a declared tie rule. Four
generic quantities follow from the node, whatever surrounds it:

1. **support count** `k` (a Mono or `ScaledCount`; already `Sel.k` / `Sel.every`);
2. **exposure along `a`**, `k/N`: the adjoint of `Σ_{i∈Sel} w_i v_i` w.r.t. `v` is supported on `k` of `N` entries;
3. **hold**: the VJP holds `Sel` fixed (already the IR's semantics);
4. **flip excess** under a finite change `δ` of the ranking: the swapped entries' share.

**The theorem already exists in general form** (Lean, `Proofs/RouteFlips/`, census A):

- `flip_iff` (`Gate.lean:324`): `B ≠ A ↔ ∃ i ∈ A, ∃ j ∉ A, s i − s j < u j − u i`.
- `flip_gap_lt`: cutoff gap ≥ G and |u| ≤ M with a flip imply G < 2M.
- `flip_measure_le` (`Crossing.lean`): for any selection map locally constant off K,
  `P(flip) ≤ P(dist(s, K) ≤ r) + P(|u| > r)`.
- `cutoff_flip_probability` / `conditional_flip_exponent` (`Margin.lean:25`): from an assumed small-gap law
  `c₋x^β ≤ P(gap ≤ τx) ≤ c₊x^β`, two-sided flip bounds.
- `strictTopK_multiScale` / `routeSel_twoScale`: strict top-k is invariant under strictly increasing maps (the ranking
  tensor reading).
- `routed_effective_positions`: `M = 1 + Bin(P−1, k/N)`, `P_eff = 1/E[1/M]`, a generic exposure law.

These are general in `(N, k, s, u)`. The calculus reuses them as stated and re-credits them from `ROUTE_*` names to
`SELECTION_*` names. The one new theorem is a **gap-law instance at init**: for `N` exchangeable scores with a density
bounded above and below near the `k/N` quantile, the cutoff gap satisfies the small-gap law with `β = 1` and scale
`τ ≍ σ_s / (N f(q_{k/N}))`. This discharges `Margin.lean`'s hypothesis at init. Trained margins stay stated: P25
refutes the unconditional boundary-avoidance claim.

### A.2 Decided vs stated

| item | verdict |
|---|---|
| `k`, `k/N` exponents, `every` (no flip) | decided (term fields, exists) |
| flip ⇒ cutoff gap < 2‖δ‖∞ | proved (`flip_gap_lt`) |
| invariance under order-preserving maps (ranking tensor) | proved (`strictTopK_multiScale`); the "strictly increasing" check needs a core decider, see below |
| **balanced exposure at init** (E[share] = k/N exactly) | **decidable (J):** permutation symmetry of the members axis, the same structure `Core/Ties.tie` checks (equivariant ops, per-copy iid draws) ⇒ exchangeable scores ⇒ E[1_{i∈Sel}] = k/N. New core decider ~60 lines on `Ties`' Op list |
| margin law β and scale at init | derivable for a Gaussian / bounded-density input law (new instance above); today `route_margin_exponent` is an assumption with default 1 |
| margin in training, two-scale selection, balanced exposure in training | **stated** (`BOUNDARY_AVOIDANCE`, `TWO_SCALE_SELECTION`, `BALANCED_EXPOSURE`) |
| ties | decided where the term carries a first-winner rule (`Red.first`) or scores are continuous at init; otherwise stated (`ORDERED_SCORE_RANGE`) |
| order statistics' forward scale for fixed k, growing N (max of N Gaussians ~ √(2 log N)) | **risk:** the exponent is 0 up to logs. The LP has no log terms, so state "polylog factor dropped" or refuse. Never silently 0 |

### A.3 Plug-in

- Replace the shape matcher `selection.parts` / `applies` (route's exact gate shape) by a reader keyed on the `Sel`
  node alone. It emits a `Transfer` whose:
  - **forward** is the surrounding expression's own law, with `SumGains(k, how)` over the selected support;
  - **delta** is held change ⊕ `SELECTION_FLIP(jump, excess)`, read at `Sel.arg` (the ranking);
  - **pull** carries `SPARSE_RMS(active = k, total = N)` along `Sel.along`.
- The normaliser, weights and eps are not selection facts: they come from the surrounding `Co`/`Red` nodes
  (simplex / denominator floor facts, census table 1a). The defn `_instruction` site `defn/rules.py` "`Sel`: a margin
  and conditional jump law outside a selected sum" becomes this reader.
- **Axis-generic.** `along` may be a feature axis (token choice), a position axis (expert choice: each expert's support
  along positions is exactly `k`, so exposure is deterministic and no balance premise is needed) or a key axis (top-k
  attention, already via `keymask` "topk").
- Exposure flows to `sde.parameter_exposures` through the existing support marks. `refresh_routed_support` /
  `carried_selections` generalise from "members = parameter-indexing feature axis" to "the axis `Sel` cuts".
- Certificates: `Why.rule` rows on the re-credited claims. The balanced-exposure and strictly-increasing decisions go
  in `CertData.parse` as deciders.

### A.4 Deletes, and refusals that become derivations

Lines (counts; deletable share (J)):

| code | lines | fate |
|---|---|---|
| `defn/selection.py` `parts`/`matches`/`applies` 17-77 | 61 | deleted (replaced by `Sel` reader) |
| `defn/selection.py` rule text 80-117 | 38 | rewritten generic (~25 remain) |
| `route.py` rule helpers + `own_stated` + `sum_rule` + `invariance` + `lipschitz` | ~150 | ~100 deleted (J) |
| `route.py` `refresh_routed_support`/`carried_selections`/member predicates | ~120 | generalised, ~60 net (J) |
| `topk_dispatch.py` (802) | 802 | stays (frontend reach); its two refusals go |
| `keymask.py` topk mode | part of 627 | its selection reading moves to the `Sel` reader (J ~40) |
| Lean `Rules/*` route-named fields (`routeMarginExponent`, `routedGroup`, …) | ~6 fields | renamed generic |

Net hand rule lines removed (J): ~200-260. The `SelectionTail` eps machinery (~185) and crossovers (~60) are exposure
consequences and stay, keyed on the generic exposure.

Refusals that would derive (named):

- `topk_dispatch.EXPERT_CHOICE` (:37)
- `topk_dispatch.NOT_ROUTING` (:40): k-max pooling, token pruning
- `aten_lowering.py:417` "has no scalar law" for argmax/argmin, and the census' "max over a varying count (order
  statistic)"
- `defn/rules.py` "`Sel`: a margin and conditional jump law outside a selected sum"
- `carried_selections` "nested routing and unions of selections not derived": nested selections only, as a stage 3
  stretch (J)

Not covered:

- `sort`/`argsort` (a permutation, not a selection: refusal stays)
- `multinomial`/`bernoulli` sampling gates (a `Draw`, not `Sel`: needs a Gumbel-max reading `Sel_1(s + G)`, possible
  later via `Draw`, out of scope)

Generality probes: none of the 17 is a selection (census A, section 6). Add probes: expert choice, top-k pooling, argmax
gate, top-k attention respelling.

### A.5 Family and models

- token-choice top-k MoE (DeepSeek-V3 / Kimi K3 routers, already shipped, re-derived)
- **expert choice** (Zhou et al. 2022 EC routing)
- top-k sparse attention (`keymask` topk; e.g. a top-k KV selection layer)
- k-max pooling / token pruning (e.g. a token-dropping ViT)
- argmax / straight-through hard gates (a Switch-style k=1 router written with `argmax` + gather)

### A.6 Size, risks, stages

Size (J): Python +350/−500, Lean +150 (the init gap-law instance and the two deciders), re-credit renames.

Risks:

- The two-scale router selection work (commit `29da406`, `TWO_SCALE_SELECTION`, `ORDERED_SCORE_RANGE`) is keyed on
  route's ranking maps. Generalising its `row_keeping_use` reading is the fiddliest part (J).
- Log factors (A.2).
- Expert choice changes which parameters see which positions. The exposure is deterministic per expert but positions
  per expert are data-dependent, so `P_eff` is a new instance of `routed_effective_positions` with the roles swapped.

Stages:

1. **Generic `Sel` reader, margin stated, token-choice and keymask parity.** Kill if any route or keymask golden
   coefficient changes, any certified coefficient becomes uncertified, or the reader needs a shape branch per gate.
2. **Expert choice + argmax + k-max pooling.** Kill if expert choice needs a premise beyond those already stated for
   token choice plus "positions exchangeable" (`INDEPENDENT_POSITIONS`).
3. **Margin law at init derived (`β = 1`, τ).** Kill if the derived τ disagrees with the stated margin on the MoE
   goldens in a way the theory cannot explain, or the proof needs more than a bounded-density hypothesis on the input
   law.

## B. RECURRENCE WITH STATE

### B.1 Object and theorem

`Rec` (already in the IR, `defn/term.py:505`): state `S_t` (matrix-valued allowed), `S_t = A_t(S_{t−1}) + W_t`,
`y_t = R_t(S_t)`, with `A_t` linear in the state slot and `A_t`, `W_t`, `R_t` free of it. The generic law has four
parts:

- **stability** `‖A_t‖ ≤ ρ_t ≤ 1` (or near-identity);
- **memory** `M = min(T, (1−ρ)⁻¹)` by CHAIN;
- **forward** `y` is the read of a sum of `M` effective writes, `SumGains(M, how)`;
- **backward** is the reverse Rec (already generic in `diff.py`) with the same `M`.

**Theorem:** CHAIN, plus one **transition-norm algebra** proved once:

```lean
-- operator-norm facts the decider composes (spectral norm on the state's key side):
theorem diag_norm   : ‖diag a‖ ≤ sup |a i|
theorem rank_one_erasure (hk : ‖k‖^2 * β ∈ Icc 0 2) : ‖I - β • k ⊗ kᵀ‖ ≤ 1   -- eigenvalues 1, 1 - β‖k‖²
theorem comp_norm   : ‖A ∘ B‖ ≤ ‖A‖ * ‖B‖
theorem gap_of_comp (hA : ‖A‖ ≤ 1 - g) (hB : ‖B‖ ≤ 1) : ‖A ∘ B‖ ≤ 1 - g
```

`rank_one_erasure` is today's `Core/Premises.erasure` (`0 ≤ lo ≤ hi ≤ 2`) plus `erase_step_col_sq`, restated as a norm
fact.

### B.2 Decided vs stated

| item | verdict |
|---|---|
| `next` is affine in the state slot, with state-free coefficient | **decided:** new syntactic check over the `recur` node (one state occurrence, through `Ein`/`mul` with state-free cofactors), beside `Core/Degree`'s per-slot homogeneity |
| `ρ` of the coefficient | **decided** by the algebra above: `diag`/scalar gate ranges from `ScalarBounds`/`Chart` (sigmoid ∈ (0,1); `exp(−Δ·softplus)`; `exp(−exp w)`), erasure from the unit-key norm fact + β range, products by `comp_norm` |
| gap exponent at init | decided when the gate's range is certified independent of size (fixed gap ⇒ `M = Θ(1)`), or exactly 0 (identity: linear attention, cumsum ⇒ `M = T`) |
| `M` | decided (CHAIN / extended `TimeFilter`) |
| trained gap | **stated** (`TRAINED_MEMORY`), or a desideratum: "the gate's update moves log ρ by at most the gap", an LP row that yields the gate parameters' lr exponent (J: new, theory-only, certificate kind `desideratum`) |
| read coherence of q against the state | core verdict at init (q drawn independently of k, v), stated in training (`UNCORRELATED_SCORES`, P52) |
| erasure horizon Θ(dk) (delta's `effective_memory` third term) | the erasure gap `β‖k‖²/dk` along the state's key directions (a rank-one update touches 1 of dk directions per step). (J) This needs the averaged form of `rank_one_erasure`: the expected contraction per step is `1 − β‖k‖²(2−β‖k‖²)/dk`. That is the existing `write_erasure_telescope` horizon, restated |

### B.3 Plug-in

- Replace `scan.rank_one` (a 43-line pattern of one shape) and its 118 lines of rule text by a generic `Rec` reader:
  - decompose `next` (affine check);
  - get `ρ` from the norm algebra;
  - get `M = Chain(T, gap)`;
  - emit a `Transfer` whose forward is `R`'s law over `SumGains(M, how)` of `W`'s law, and whose pull is the reverse
    Rec with the same `M`.
- `Rec.memory` stops being a declared field (it is currently set by the builder) and becomes derived. That is the
  single-source fix.
- `defn/rec.py` (63, the init second-moment recursion per gate atom) becomes the second-moment corollary of CHAIN
  (`Σ Πρ² a²`), evaluated on the same decomposition. `delta_rule.gate_atoms` / `energy_grows` (63) move into it.
- Core: TermEval keeps refusing `recur` *values*. The decision needs only the affine split and ranges, not evaluation.
  So the TermEval gap ("`fold`, `recur` (a growing axis)") does not have to close for B (J: this is what makes B cheap).

### B.4 Deletes, and refusals that become derivations

| code | lines | fate |
|---|---|---|
| `defn/scan.py` `Transition`/`rank_one` 18-75 | 58 | deleted |
| `defn/scan.py` rule text 78-195 | ~118 | ~80 deleted, rest generic (J) |
| `defn/scan.py` premise derivation 209-321 | ~113 | ~60 deleted: `erasure_contracts`, `gate_laws`, `_unit_key` become the norm-algebra inputs (J) |
| `delta_rule.py` `effective_memory` 9, `gate_atoms`+`energy_grows` 63, `sum_rule` 40, `_read_sum` 13 | 125 | ~100 deleted (J) |
| `primitives/scan.py` rules + "growing positions" refusals | ~30 | deleted: cumsum is the marginal regime, cumprod is refused as non-linear in state |
| `defn/rec.py` | 63 | rewritten as the CHAIN second-moment instance (~30) |
| `claims/recurrence.py` (885) delta-specific claims | — | `delta_rule_contraction`, `decay_weights`, `state_bound`, `state_cap` re-credited to `CHAIN_MEMORY` + norm algebra; the readout/backward constants stay (J ~150 claim lines retire) |

Net hand rule lines removed (J): ~300-350.

Refusals that would derive:

- **`cumsum_mixer`** (generality probe): `S' = S + x`, identity transition, `M = T`
- `defn/rules.py:482` "a differentiated transition bound for this recurrence" (general)
- `primitives/scan.py` "growing positions" for cumsum
- `delta_rule` builder "memory above seq", envelope-memory refusals (`M = min(T, ·)` makes them derived)
- `todo.md:155`: the Mamba-2 ε error. It ships L^-1; the correct value is L^-1 n^-1/2, because Mamba-2's state has an
  extra n axis. A generic reader sees the state's labels and gets it right (J)

Not covered:

- the frontend recognising a Python loop as `Rec` (Mamba / SSD written as loops trace unrolled at fixed SEQ, census B,
  section 7): frontend reach, separate work
- mLSTM's normaliser `max(|n·q|, 1)`, a quotient of two Recs: needs the denominator-floor fact, refused until then

### B.5 Family and models

- linear attention (identity transition): a softmax-free Katharopoulos-style layer
- RetNet (fixed scalar γ < 1: contractive, `M = Θ(1)`, or `(1−γ) ∝ 1/T` if declared)
- GLA / HGRN2 (diagonal sigmoid gate)
- Mamba-2 / SSD (scalar-per-head `exp(−Δ softplus(a))`)
- Mamba-1 S6 (diagonal per channel)
- RWKV-6/7 (`exp(−exp w)` diagonal decay; RWKV-7's in-context rate is a rank-one erasure: gate ∘ erasure)
- DeltaNet / Gated DeltaNet (Kimi K3's KDA, the release replica)

All except Gated DeltaNet are reached through `delta_rule(erase=False)` today only if written via that surface. With a
generic `Rec` reader, any `g.define` recurrence of these shapes derives.

### B.6 Size, risks, stages

Size (J): Python +300/−450, Lean +250 (norm algebra, affine-split decider), on top of CHAIN.

Risks:

- Matrix-state reads (q·S) mix two coherence questions (state rows vs q): the read stays a `SumGains` over `dk` from
  the existing contraction law; only memory is new.
- The trained-gap desideratum is theory not yet refereed. Stage it behind the stated premise.
- Reverse Recs in `diff.py` must carry the same `M` (they do structurally).

Stages:

1. **CHAIN + generic `Rec` reader at parity on Kimi K3 and the `delta_lm` tests; `cumsum_mixer` derives.** Kill if any
   K3 golden coefficient moves or loses certification, or the affine-split decider needs a branch per gate kind.
2. **SSM family probes** (GLA, Mamba-2 scalar decay, RWKV-6 decay, RetNet) written via `g.define`; fix the Mamba-2 ε.
   Kill if any needs a fact outside {range, unit-norm, erasure}.
3. **Trained-gap desideratum** (lr exponent of gate parameters). Kill if the referee rejects it or it contradicts a
   shipped gate rule without an explanation.

## C. FIXED-POINT ITERATION

### C.1 Object and theorem

An iteration `x_{j+1} = F(x_j; θ)`, `j < K`, reading `x_K`. Its laws:

- **forward:** the fixed point's constraint set gives the scale (Sinkhorn: doubly stochastic ⇒ entries Θ(1/n));
  `x_K − x*` decays like `κ^K`;
- **sensitivity:** `∂x_K/∂θ` is a CHAIN response along iterations with `ρ = κ`, so it is uniform in K when κ < 1 (the
  implicit-function limit `(I − J)⁻¹ ∂F/∂θ`).

The theorem: CHAIN plus **one contraction certificate**, the oscillation (Dobrushin) contraction proved once:

```lean
-- a row-stochastic P with every entry ≥ α/n contracts oscillation: osc (P w) ≤ (1 - α) * osc w
theorem dobrushin (hP : ∀ i, ∑ j, P i j = 1) (hfloor : ∀ i j, α / n ≤ P i j) : osc (P.mulVec w) ≤ (1 - α) * osc w
```

Census C found this one argument written five times:

- `SinkhornSensitivity.Contraction.sweep_contract`
- `StreamMix.sinkhorn_round_osc*`
- `alternating.retention_terms` (Hilbert/tanh rate)
- P474 §1.2 ("a uniform positive floor α/n gives osc(Pw) ≤ (1−α) osc w")
- `sinkhorn_defect._bulk` (Birkhoff tanh R + Perron majorant)

The entry floor itself comes from logit ranges (`exp` of a range-bounded logit, `ScalarBounds`), which is how
`sinkhorn_prefinal_floor` already gets it.

**Muon's quintic is not this.** `newton_schulz_band` already says it does not converge (p'(1) ≈ −1.03, an invariant
band [17/25, 121/100] for t ≥ 1/500, geometric escape below). The generic form of that claim is a **scalar-map iterate
on an interval**: NS acts per singular value, so `p^K([a, b])` is an interval-arithmetic question for
`ScalarBounds`/`Chart` with a monotone-piece split. (J) That replaces one hand claim with a decided one, but it is a
separate small instance, not a contraction.

### C.2 Decided vs stated

| item | verdict |
|---|---|
| iteration recognised (a repeated sweep) | **decided:** generalise `Core/Alternating.check` (`nodes = program k`, Sinkhorn's exact schedule) to "a K-fold repetition of one sweep term" (J ~80 Lean lines; `check_sound` re-proved on the generic schedule) |
| entry floor ⇒ κ | decided (`ScalarBounds` range of the logits → `exp` floor → `dobrushin`) |
| forward scale of the fixed point | decided from the final step's constraint (fixed row/column sums: the existing `Facts.fixed`) |
| defect `κ^K` vs a growing consumer (depth) | decided: CHAIN regime comparison (see D: the `defect·L > 1` refusal) |
| n=4 small-σ moments (`sinkhorn_moments`, 810 lines) | **stay:** certified quadrature, not a scaling law |
| NS band | decided by scalar interval iteration (J), replacing `newton_schulz_band`'s hand statement |
| logit range in training | **stated** (as today) |

### C.3 Plug-in

- `defn/alternating.projection` keeps building the term. The reader asks the core for `(K, κ, fixed)`, emits
  `SINKHORN_EXECUTED`'s forward from `fixed`, and emits sensitivity as `Chain(K, 1−κ)`, uniform.
- The 4^iters rules go: `sinkhorn.py:157-166` `lipschitz` and `SINKHORN_STEP_DERIVATIVE`'s naive composition.
- `MixingBound` (`base.py:443`) becomes the output of this decision, not a hook. (J) That deletes `Primitive.mixing_bound`
  as a hook once D consumes the decision directly: one fewer base-class hook.

### C.4 Deletes, and refusals that become derivations

| code | lines | fate |
|---|---|---|
| `sinkhorn.py` `_copy_defect` 19, `lipschitz` 10, rule_set ~11 | 40 | deleted / generic |
| `defn/alternating.py` hand maths 151-274 (`numeric_scales`, `copy_backward`, `_source_constant`, `retention_terms`, `mean_retention`, `mixing_bound`, `_leakage`) | 124 | ~70 deleted (J); `copy_backward` stays |
| `sinkhorn_defect.py` `_bulk` | 43 | replaced by `dobrushin` + CHAIN (J); the Gaussian shell integral stays |
| `Core/Alternating.lean` | 73 | rewritten generic (same size) |
| claims `SINKHORN_STEP_DERIVATIVE`, `SINKHORN_COLUMN_SENSITIVITY`, `SINKHORN_LEAKAGE` | — | re-credited to `dobrushin` + `CHAIN_MEMORY`; the bespoke Lean in `SinkhornSensitivity/Contraction` and `StreamMix.*_osc*` collapses into corollaries (J: several hundred proof lines) |
| `sinkhorn_moments.py` | 810 | stays |

Net hand rule lines removed (J): ~150.

Refusals that would derive:

- the `todo.md` ~111-129 entry: "later Sinkhorn sums `bounded=False`", so a Sinkhorn with n ∝ width is undetermined
  (J: only if the floor's range is size-uniform; for Gaussian logits it is not, since max |x| ~ √log n, so this stays a
  stated range)
- the `iters < 20` refusal in `sinkhorn_moments` stays (numerics); the scaling path no longer needs it
- `update_norms.Balanced` (DeepSeek-V4.1-Flash's K=11 alternating l2 normalisation) gets an iteration-uniform reading
  instead of "no convergence used"

### C.5 Family and models

- mHC Sinkhorn mixer (DeepSeek-V4, `multi_stream`)
- Sinkhorn-balanced gradients (V4.1-Flash optimizer)
- Sinkhorn attention / OT layers (e.g. a Sinkformer)
- iterative normalisers with a stochastic-matrix sweep
- (scalar-iterate instance) Newton-Schulz in Muon and MARS-Shampoo

### C.6 Size, risks, stages

Size (J): Lean +300 (`dobrushin`, generic schedule, corollary restatements), Python +120/−250.

Risks:

- The value is mostly consolidation. The 810-line moment numerics are the bulk of the Sinkhorn code and are untouched.
- Log-growing ranges make "uniform in n" false for Gaussian logits; that must stay stated, not decided.

Stages:

1. **`dobrushin` + generic schedule check, restating the five instances.** Kill if any restatement needs a
   Sinkhorn-specific lemma beyond the floor.
2. **Balanced optimizer reading.** Kill if its l2 normalisation is not a stochastic sweep (it is l2, not l1: (J) it may
   need a Hilbert-metric version instead, which is the stop signal).
3. **NS scalar iterate** replacing `newton_schulz_band`. Kill if the interval split exceeds the term budget.

## D. DEPTH PRODUCTS

### D.1 Object and theorem

A `Fold` along depth whose step is `X ↦ A_l X + B_l(branch)`, with `Φ_{m,j} = A_{m−1} ⋯ A_j`. Plain residual is
`A = I` (marginal, `M = L`; the existing depth sum and α ∈ [½, 1] are `SumGains(L, depth_how)`). Hyper-connections /
mHC have a learned `n×n` mixer; normalised streams (nGPT) give contractive memory `min(L, 1/c²)` (`residual.py`'s
special `sum_rule`).

Census D: the engine has "no object for the transport product `Φ_{m,j}`". The calculus certifies three things and then
applies CHAIN once:

1. **norm bound**: `‖A_l‖₂ ≤ 1` by the **Schur test** `‖A‖₂ ≤ √(‖A‖₁‖A‖∞)` from row and column sums of a nonnegative
   matrix (doubly stochastic ⇒ 1; column-substochastic with defect δ ⇒ `1+δ`);
2. **contraction on the quotient** (consensus): `dobrushin` from C, with the entry floor;
3. **leak**: defect `δ` over `L` steps: `(1+δ)^L ≤ e^{δL}` (CHAIN near-identity), refusing or crossing over where
   `δL ≫ 1`. This is today's `hyper_residual.py:115` refusal, derived.

```lean
theorem schur_test (hA : ∀ i j, 0 ≤ A i j) : ‖A‖₂ ≤ Real.sqrt (‖A‖₁ * ‖A‖∞)
-- then chain_bound with ρ_l = ‖A_l‖ gives ‖Φ_{m,j}‖ ≤ ∏ ρ and the forced response R_L (depth_ordinary_training.md)
```

`R_L` (`docs/research/depth_ordinary_training.md`: `A_l = I + C_l/L` ⇒ `R_L ≤ √2 e^K`) is exactly CHAIN's near-identity
corollary.

### D.2 Decided vs stated

| item | verdict |
|---|---|
| step is affine in the stream | decided (the same affine-split decider as B, on `fold` instead of `recur`; `Core/Fold.decide`'s `transport` write already recognises the shape) |
| row/column sums, nonnegativity of `A` | decided from the mixer's producer: simplex facts (softmax rows), the Sinkhorn decision from C (`fixed`, defect), sigmoid ranges |
| `ρ`, consensus κ, leak δ·L | decided (Schur, `dobrushin`, CHAIN) |
| **unconstrained mixer** (HC: `A = I + ΔA`, init exactly I) | **desideratum (J):** product stability over L requires `Σ‖ΔA_l‖ = O(1)`, i.e. `ΔA = O(L⁻¹)`. That is an LP row on the mixer's update that yields its lr exponent (`L⁻¹` under SGD, the matching Adam form via the optimizer calculus). Theory-only and derived, replacing a refusal. This is `GROWN_MAP_NEAR_IDENTITY` turned from a premise into a desideratum |
| trained coherence across depth | **stated** (`DEPTH_COHERENCE`, `TRAINED_DEPTH_COHERENCE`; P134 shows it is not determined by init) |
| growing stream count n | (J) Schur gives a two-sided bound independent of n for doubly stochastic mixers, so the `hyper_residual.py:158` "√k product bound one-sided" refusal may lift; verify in stage 2 |

### D.3 Plug-in

- `defn/fold.py`'s `TRANSPORT` premise (L192-206, "products of `J_N(I+cJ_f)` bounded uniformly in depth. Stated, not
  proved") becomes a decided fact: certificate rows cite `CHAIN_MEMORY` + `SCHUR_TEST`.
- `fold.writes` / `fold.through` / the hyper rules read `SumGains(Chain(L, gap), depth_how)`. Then:
  - plain residual stays `Chain(L, 0) = L`;
  - nGPT gets `Chain(L, c²)`, which deletes `residual.py`'s special `sum_rule` branch;
  - mHC gets `Chain(L, κ)` on the consensus quotient with the leak.
- `Primitive.mixing_bound` (hook, `base.py:1728`) and `MixingBound` go: the producer's decided facts flow through the
  term, so there is one fewer base-class hook.
- `depth_read` (softmax over history) is **not** a product. It is a simplex-weighted sum, already `SumGains` with
  `P_eff`. It is untouched except through the simplex fact.

### D.4 Deletes, and refusals that become derivations

| code | lines | fate |
|---|---|---|
| `hyper_residual.py` module rules 28-98 + `rule_set` 110-134 + `sum_rule` 14 + `copy_backward`/`own_gains` 26 | ~136 | ~100 deleted (J) |
| `hyper_residual.py` builder refusals 150-190 | ~45 | ~25 deleted (mixing-bound and stream-count refusals) |
| `residual.py` `sum_rule` normalised-stream branch | 31 | deleted (J ~25) |
| `defn/fold.py` `TRANSPORT`, `grown_response` near-identity requirement | ~40 | premise → decided (J ~30) |
| `base.py` `MixingBound` + `mixing_bound` hook | ~30 (J) | deleted |
| claims `HYPER_STREAM_DEVIATION`, `COLUMN_SUBSTOCHASTIC_TRANSPORT`, `HYPER_DEPTH_BOUND`, `HYPER_DEPTH_SUM_COHERENT`, `hyper_feedback.*`, `hyper_depth.SINKHORN_STACK_*` | — | re-credited to CHAIN + Schur + `dobrushin`; `HyperDepth/`, `HyperFeedback/` and `StreamTransport` Lean collapse into corollaries (J: the largest proof-line saving of the four) |

Net hand rule lines removed (J): ~200-250.

Refusals that would derive:

- `hyper_residual.py:172` "mixing lacks a product bound across depth, so constrain it with g.sinkhorn": unconstrained
  and sigmoid mixers, via the desideratum
- `hyper_residual.py:115` leak refusal: becomes a derived crossover band
- `hyper_residual.py:131` "grown-map action must be ≤ L⁻¹": becomes a desideratum, not a refusal
- `hyper_residual.py:158` growing stream count: (J) stage 2
- `defn/rules.py` `_fold` "a transport bound for repeated non-additive writes": for affine writes

### D.5 Family and models

- mHC (DeepSeek-V4, 20-step Sinkhorn mixer)
- single-pass mHC (V4.1-Flash, one normalisation: defect from C)
- original hyper-connections (dynamic, unconstrained mixer at I init)
- learned residual scalars / ReZero-style `x + α_l f(x)` with trained α (near-identity desideratum)
- nGPT normalised stream (contractive memory)
- DenseFormer-style depth-weighted averages (a simplex mixer over history: depth_read's sibling, Schur-bounded)

### D.6 Size, risks, stages

Size (J): Lean +200 (Schur test, the fold instance of the affine decider), Python +200/−350, on top of CHAIN and C's
`dobrushin`.

Risks:

- P134: trained cross-block coherence is not determined. It stays stated, so D derives memory, not coherence.
- The desideratum must be refereed before it ships as a rule (it changes the lr of HC mixer params).
- `multi_stream` in `model_zoo` has no depth axis (explicit blocks). Reaching it needs a frontend fold recognition, so
  that part is reach, not calculus.

Stages:

1. **Schur + CHAIN restating the mHC rules at parity** (V4.1 replica goldens). Kill if any V4.1 golden coefficient
   moves or loses certification, or a restatement needs an mHC-specific lemma.
2. **nGPT branch + growing n.** Kill if the n-growing case needs a lower bound Schur does not give.
3. **Near-identity desideratum for unconstrained HC.** Kill if the referee rejects it, or the derived mixer lr
   contradicts the HC paper's tuned setting by more than a factor the theory explains (a finding, not a tune: record in
   `tests/references.py`).

## 2. Ranking and recommendation

| | value (J) | effort (J, lines incl. Lean) | hand rule lines removed (J) | probes / refusals turned (named above) | certified fraction |
|---|---|---|---|---|---|
| CHAIN core | enabler for B, C, D; closes the "discrete Grönwall not formalised" gap | +400-650 | — (re-credits 3-5 bespoke Lean statements) | — | up (J): `TRANSPORT`, `TRAINED_MEMORY`-adjacent rows move from stated to decided |
| B recurrence | high: `cumsum_mixer` probe (metric 2), the SSM family, Mamba-2 ε fix, `Rec.memory` single-sourced | +550 / −450 | ~300-350 | 1 probe + 4 refusals + 1 todo bug | up on K3 (J) |
| D depth products | medium-high: unconstrained HC, one hook deleted, largest Lean collapse | +400 / −350 | ~200-250 | 4-5 refusals | up on V4.1 (J) |
| A selection st.1-2 | medium-high: expert choice, argmax, k-max pooling | +500 / −500 | ~200-260 | 4 refusals, new probes | neutral st.1; up st.3 |
| C fixed point | low-medium: consolidation; 810 numeric lines stay; quintic out of family | +420 / −250 | ~150 | 1-2 (Balanced; n ∝ width stays stated) | small |

Certified fraction was **not measured**: `tools/cert_whatif.py --strict` needs torch, scipy and the built core, which
this VM did not have, and the task did not require them. Each stage's kill condition (i) checks it. The first step of
implementation should be a `cert_whatif --strict` baseline on the K3 and V4.1 replicas, filtered to coefficients whose
blocker cites a route, delta, sinkhorn or hyper premise.

**Recommendation: build CHAIN + B first, then D, then A stages 1-2. Do C's `dobrushin` inside D stage 1 and park the
rest of C.**

Reasons (J):

- B moves all three owner metrics at once: a probe, hand lines, and certified rows on a release replica.
- B rides an IR node (`Rec`) that execution and autodiff already treat generically.
- B needs no TermEval value support for `recur`.
- B's decider extends an already-verified one (`TimeFilter`).
- D shares B's affine-split decider and CHAIN, so its marginal cost is mostly the Schur test.
- A is independent and can run in parallel with a separate lead. Its stage 1 is mostly Python and does not wait on
  CHAIN.

## 3. What was reused (not re-derived)

- **Census** (`origin/cl-contraction-census`): class (c) diagnosis; the `SumGains` / `EQUICORRELATED_SUM` law as the
  sink every calculus feeds.
- **Selection:** `Proofs/RouteFlips/` (`flip_iff`, `flip_gap_lt`, `flip_measure_le`, `conditional_flip_exponent`,
  `routeSel_twoScale`), `routed_effective_positions`, `routed_count_bounds`; P25 (boundary avoidance refuted
  unconditionally, so trained margins stay stated); P106/P107/P117 refereed (`ALIGNED_ROUTED_PRODUCT` stays stated);
  `docs/research/routed_lr_regimes.md` (crossovers stay, keyed generically).
- **Recurrence:** `Proofs/Recurrence/DecayWeights.weight_sums_le`, `WriteErasure.write_erasure_telescope`,
  `Core/Premises.erasure`, `Core/TimeFilter` (geometric tails, effective count); P52 (`UNCORRELATED_SCORES`), P54 (rank
  law, erasure horizon), P141 (radial β); P26 read for scope (a gain → 1 does not fix exponents without key-law
  facts, consistent with keeping read coherence stated).
- **Fixed point:** P474 §1.2 (the Dobrushin kernel), P477 (`_bulk`), `SinkhornSensitivity/Contraction`,
  `StreamMix.*_osc*`, `sinkhorn_prefinal_floor`; `newton_schulz_band` and P82 (the quintic is a band, not a
  contraction, which is why NS is a separate scalar-iterate instance); P140 (sharp rate, unrefereed, not needed for
  exponents).
- **Depth:** P21 (R1/R2 dichotomy for stochastic products; the executed-Sinkhorn leak), P18 / `HyperFeedback`,
  `HyperDepth.stack_disagreement`, `docs/research/depth_ordinary_training.md` (`R_L`), `hdepth_one_step.md` (Dobrushin
  for row-stochastic products), P134 (trained coherence undetermined, so it stays stated); the d6 cut (2a00b92): not
  revived. CHAIN gives exponents, not d6's finite-depth interpolation.

## 4. Two corrections to the brief

- "Memory class for clocks" (B) is optimizer-side and declared per transform (`calculus.MemoryClass`). It is the same
  mathematics as a sequence decay (a geometric filter) and `TimeFilter` is the shared decider, but the classes stay
  declared. CHAIN does not derive them.
- "Newton-Schulz polar iterations (Muon's quintic)" (C) do not fit a contraction calculus: the quintic oscillates in a
  band. The engine already reads the five steps literally (`newton_schulz_polynomial`, `newton_schulz_band`). A generic
  scalar-interval iterate can replace that one claim, but it is not the fixed-point calculus.
