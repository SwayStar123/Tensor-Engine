# Limits from the master theorem (O34)

Research plan, 2026-12-13, at master 031d171. Status: proposal, nothing merged.

## 0. The finding that reframes O34

The 43 `limit` hooks do not feed coefficients.
- `Primitive.limit` is called only from `tp/program.py:914` (`LimitModel`).
- `tp/` is "validation of the engine, never an input" (`tp/__init__.py`). Its other imports into the engine are validation or lint only:
  - `calculus.limit_rule` is read only by `tp/`;
  - `linting` reads `SATURATED`;
  - `feature_reduce` reads `sum_power` inside `limit_fluctuation`.

What coefficients do read is the per-primitive rule claims (`linear_init_forward`, `linear_backward_random`, ...). Only 50 of the 187 read claims are credited (O33). The rest are uncredited because they rest on premises nothing discharges. The goldens state these premises thousands of times:

| Premise | Count |
|---|---|
| `gradient independence` (incl. variants) | 1290 |
| `random forward independence` | 1054 |
| `vanishing Z-dot` | 1054 |
| `unbuilt change independence` | 29 |

The tensor-program premises are those four plus `random backward independence` and `trained random backward independence`. These are the gradient-independence assumption and the Z-dot / Z-hat facts that a tensor-program master theorem exists to prove. `Core/Dependence` decides a related fact but proves only "invariance to changing a draw, not a law of draws".

So O34's payoff is not "replace the hooks". It is to **turn the master theorem into the law-level fact behind those premises, read by `Core/Cert` rows**. Deleting the hooks is a by-product.

## 1. What the hooks compute, and what the derivation reads

**Hooks.** Each hook maps an op to a series operation of `LimitModel`'s width-series tape.
- Size: 573 lines over 44 overrides, plus about 40 lines of `limit_fluctuation`.
- Tests: about 460 tests in 19 `test_tp_*.py` files, plus `tests/plants/refusals_*`.
- Most hooks are 2-20 lines that call one of `tape.add/scale/bilinear/smooth/concat/reduce/detach` or `model.grown/lookup/fixed_map/linear_map`.

| Group | Kinds | NETSOR reading |
|---|---|---|
| A. smooth / product maps | act, softmax, feature_softmax, sink_softmax, sinkhorn (fixed iterations), pool, mul, gain, lerp, hyper_residual, residual, shortconv, scan (product) | Nonlin, also reading moments (⁺) |
| B. matrix use | linear (`model.grown`, `lookup`, or a moment) | MatMul / transpose; SGD update as moment × vector |
| C. layout, no maths | add, bias, offset, scale, zero, stop_gradient, stream, stream_map, concat, depth_push, depth_stack, expand, reshape, rope, unfold, spatial_transform, score_bias, scan (sum) | LinComb, re-indexing of fixed axes |
| D. averages over a growing dimension | contract, mix, feature_reduce, position_reduce, norm's radial sum | Moment (1/n)Σψ |
| E1. selection | keymask, route, spatial_pool (max) | Nonlin, discontinuous at ties |
| E2. data-dependent normaliser | norm (eps, clamp, tail guard) | Nonlin of a moment, at the edge of `LocalRegAt` |
| E3. outer products and scans over a growing key dimension | delta_rule, depth_read, attend (scores over d) | outer reads, outside `Spec` |
| E4. stochastic | dropout | iid non-Gaussian coordinates, outside `Spec` |

**What the derivation reads.** The LP reads none of the hooks' outputs. Its limit-flavoured inputs are:
1. **Exponent terms** of rule claims. Example: `linear_init_forward` = σ + fan_in/2 + x + factor. The ½ is the CLT constant, and it rests on independence premises.
2. **Attainment**, from the `claims.core.Bounds` EXACT/UPPER bound kind and the `positivity.ATTAINS` table. This feeds `bound_types`, which feeds `Core/Attained` through `Generated/Readings.lean`.
3. **Alignment** (CLT vs LLN), decided by `Core/Coherence`, `Structure` and `Rank`, or stated (`backward alignment`).
4. **Desiderata** at x*: `non_lazy` and `nondegenerate`, each stated per tensor as `non-lazy tensor at h1` and similar.
5. **Refusals**: `DerivationError`, `issues`, and regime reads.

## 2. The route: traced graph → program → limit facts

**Master theorem.** `master` (`Programs/Resampling/Master.lean:105`, claim `netsor_pc_master`) has this shape:
- **Input:** a `Spec M`. Every instruction is a MatMul `W x/√n` or `Wᵀ x/√n`. Each input is `σ_k φ_k(moments; earlier g's)`, and each moment is `(1/n)Σψ`. All matrices are square with iid N(0,1) entries.
- **Hypotheses:** `ClassALoc` and `pivots I k`. `ClassALoc` asks for Borel kernels, continuous almost everywhere at the limit, with polynomial growth near m*.
- **Conclusion:** at rate ideal I, every row average of a test f converges to E f(m*, Z).
- It is an O(1)-gauge LLN at one width over a fixed horizon K. **It gives no exponents, no fluctuation orders and no positivity.**

`AdamNet.Net` / `FNet` wrap it for Adam training, whose gradients are outer products, through the frozen-ideal closeness chain. No Python-to-Lean generator exists. Each instance (Transformer about 1.9k lines limit-only, AdamBatch 1.25k, AttentionAdam 1.9k) is mostly an executed-model ↔ IR bridge.

**Route.** The calculus-first route is not a per-graph Lean `Net`, which would be a per-case proof. It is one verified compiler:
- **`Core/Netsor.lean` (executable):**
  - `compile : BoundGraph → x* → Except Refusal Prog`;
  - `Prog` is a syntactic `Spec`: kernels are ids from a per-kind catalogue, not ℝ-functions;
  - the decider absorbs x*'s multipliers, init scales and learning rates into `σ_k` (abc-symmetry), and refuses when a matmul is not then in the `1/√n` gauge.
- **`Proofs/Core/Netsor.lean`:**
  - `compile_sound`: `denote (compile g x*)` executes as the bound graph's ops (`Ops/` semantics) at gauge x*;
  - `compile_master`: every compiled program satisfies `ClassALoc`, so `master` applies, under a `pivots` premise. The proof uses one `LocalRegAt` lemma per catalogue kernel, which is per-primitive knowledge as CLAUDE.md requires.
- **Per-kind knowledge:** the 43 hooks become one `program` rule per kind (which instructions the op is). It is written once in Lean and checked against torch by `primcheck`.

**What the conclusion gives the engine, per tensor t at x*:**
- (a) **Value.** t's coordinates have a limit law, so t is O(1) at x*. If the law is δ₀, t is o(1).
- (b) **No independence premise needed.** Z-dot, Z-hat and backward Z are exact in the limit, so no GIA is needed for that value.
- (c) **Moments.** The limit moments are computable; this needs the evaluator (O35) and is used in stage 3.

**What it cannot give:**
- **Slopes.** A row is `form(x) ≤ b` and the dual uses its affine form. Master certifies `form(x*)`. The slope in multiplier exponents is +1 homogeneity for linear and positively homogeneous ops. For other ops it is a growth-class claim (tanh saturation) and stays a rule claim, though one free of tensor-program premises.
- **Fluctuation orders.** A row whose value is n^-½ (the CLT noise channel, 1/√d attention scores at init, SP readouts at init) is outside: master says only "→ 0". **To close:** a CLT master theorem at the same generality (`NETWORK_JOINT_READOUT_CLT` covers step 0, fresh reader only).
- **Other axes.** Depth, batch, duration, heads and experts are outside: K is fixed and there is one width. Depth-μP, SDE and clock factors stay on their own claims.
- **Positivity.** Attainment (`non-lazy tensor at ...`, `summed backward noncancellation`) needs E Z² > 0, which master does not supply. It is closed in stage 3 by evaluating moments in the core.

**Op kinds the program class cannot express today, and what would close each:**

| Kind | Why | Closer |
|---|---|---|
| Proportional widths (d_ff = 4n, GQA) | `master` is square | **Compiler only:** split an αn side into α n×n iid blocks (rational α via base n/q). No new theorem, but `compile_sound` must cover it. |
| Data / dropout masks / iid input vectors | `Spec` has no non-Gaussian iid input vectors | Extend `Spec` with iid initial vectors (Yang's NETSOR has them). Small for bounded entries; the general case is `Univ`. |
| route / keymask / max-pool top-k over a fixed dimension | discontinuous kernel | Already inside `ClassALoc` (a.e. continuity) with a no-atom witness at the limit scores. The engine refuses `TIED` already. That witness is the kernel's `NoAtom` side condition. |
| top-k over a growing dimension; Sinkhorn to convergence | not a finite fixed-K program | None planned; refusal stays. |
| delta_rule, outer-product reads (1/n)Σ_j Q(R_i,R_j) | outside `Spec` | The `Outer*` families (25k lines) by AdamNet-style closeness. Stage 4. |
| attention scores q·k/√d | a fluctuation (CLT) | CLT master theorem. The q·k/d (μP) scores are a moment and are inside. |
| Non-Gaussian init (orthogonal, pretrained) | entries not iid Gaussian | `Univ` law comparison (orthogonal). Pretrained weights stay a stated source. |
| Adam / sign / Muon updates | entrywise maps of outer products | Adam via `FNet` → `Net` (compile to `FNet` instead of `Spec`). Muon at fixed batch is finite-rank moments and fits `Spec`. |

## 3. Certification tie-in (R0, O33)

A new `Why` constructor, `limit t`, with these pieces:
- **`rowCheck`:**
  - `compile` (replayed in the checker from the cert's bound graph and x*) succeeded;
  - t is in the program;
  - the row's form evaluated at x* equals t's gauge exponent (0 for a compiled O(1) tensor, below 0 for one the program sends to δ₀).
- **What replaces what.** The row's value at x* is then justified by `compile_master`, a Lean proof. That is exactly O33's missing link: credit follows from a proof, not from a stated premise. The rule claim still supplies the slope, and the slope check reads no tensor-program premise. A row whose rule claim rests on `random forward independence`, `vanishing Z-dot`, `random backward independence` or `trained random backward independence` sheds them.
- **Remaining premise.** `pivots` stays a stated premise (`netsor pivots nondegenerate`) until stage 3 decides it with `Core/Rank` and the moment evaluator.
- **Attainment rows** (stage 3) get a `Why` pair: `limit t` plus a core positivity fact (E Z_t² > 0 from the certified moment evaluator). This retires the `ATTAINS` entries and the `non-lazy tensor at ...` premises for compiled tensors. It is R0's "use attained changes as witnesses for nondegenerate reads".
- **Emitter side:** `certificate._whys` emits `limit` for rows whose `RowSource` term is in a compiled program.

## 4. Staging

Each stage has a gate (measured with `tools/cert_whatif.py` on the derivation goldens) and a list of what it deletes.

**Stage 1: init forward and backward, the MLP fragment (one lead).** Detailed brief below.
- **Kinds:** linear (square and transposed, Gaussian, fresh or reused), act (relu, gelu, silu, tanh catalogue), add, scale, bias (zero-init), mul, feature_reduce (mean), plus μP readout as a moment.
- **Delivers:** `Core/Netsor.lean`, `compile_sound` and `compile_master` (K = forward + backward at init), the core.py binding, and the `limit` `Why` with its `rowCheck` case.
- **Gate:**
  - on `mlp2_relu`, `mlp2_unitbias` and `mlp3_tanh_nobias`, every step-0 forward and backward row's premises `random forward independence`, `vanishing Z-dot` and `random backward independence` are gone, and those rows' `cert_whatif` rejections do not name them;
  - no golden coefficient changes;
  - `compile_sound` is differentially checked at finite n for each kind (a few spot checks per op).
- **Deletes:**
  - those premises from the fragment's step-0 rule claims' `rests`;
  - `claim_bridge.hat_covariance` and `zdot_coefficient`, together with `NETSOR_MOMENT_MASTER_JOINTPL`'s separate Lean chain if it is a specialisation of `master` (done.md:1789 says it is; check the statement first);
  - `tests/test_tp_claim_bridge.py` cases for them.

**Stage 2: training (SGD as moments, Adam via `FNet`), and LimitModel on `Prog`.**
- **Delivers:**
  - `compile` to `FNet` for Adam;
  - `LimitModel` interprets the compiled `Prog` (one interpreter per instruction, keeping its series bookkeeping);
  - the transformer goldens (`transformer`, `attn_scaled` μP scores) at fixed batch.
- **Gate:**
  - update and change rows of the MLP and transformer goldens certified by `limit` for value;
  - `trained random backward independence` and `unbuilt change independence` gone from those rows;
  - test_tp_* verdicts unchanged on the compiled kinds.
- **Deletes:**
  - the `limit` and `limit_fluctuation` hooks for groups A–D (about 450 lines);
  - their `tests/tp_primitive_cases.py` / `test_tp_primitives.py` cases, replaced by `primcheck` spot checks;
  - the executed ↔ IR bridges of the Transformer (`ExecEq`, law transport), AdamBatch `NetBridge`/`NetRun` and AttentionAdam `Net*`, which become corollaries of `compile_sound` plus generic AdamNet;
  - the `NOT_BRIDGED` entries for `GaussianMatrix`.

**Stage 3: positivity and pivots in the core.**
- **Delivers:** moments of the compiled program evaluated by the O35 evaluator, with a soundness proof against `denote`; `pivots` decided.
- **Gate:**
  - `non-lazy tensor at ...`, `summed backward noncancellation` and `init kinks at bounded density` (the `NoAtom` side) gone for compiled tensors;
  - strict-certified count rises from 9/355 by the fragment's coefficients (a target set before the stage).
- **Deletes:** `ATTAINS` entries for compiled kinds, `netsor pivots nondegenerate`, and the attainment plants they made redundant.

**Stage 4: reach.**
- **Delivers:** proportional widths (block encoding), iid input vectors (dropout, data), selection with `NoAtom` witnesses, `Outer*` for delta_rule and depth_read.
- **Gate:** the replica goldens' width rows certified, apart from the listed CLT and other-axis rows.
- **Deletes:** the remaining hooks (E1, E4), the `Outer*` per-family entry points that `compile` replaces, and `tp/select` refusal duplicates.

**Not reached without new theorems:** fluctuation-order rows (needs a CLT master theorem), non-width axes, growing-dimension top-k, and Sinkhorn to convergence. Each stays on its rule claim with its stated premise. The doc's job here is to keep that list honest.

## 5. Prototype

Not done; it is not cheap.
- The end-to-end path is a Lean core decider. CLAUDE.md forbids a Python twin, and a Python sketch would be thrown away.
- This VM has no Lean toolchain or Mathlib cache.

Worked example of stage 1 on `mlp2_relu`, h1 = W_h1 x:
- `compile` yields g¹ = W x⁰/√n with σ absorbing x*'s init and multiplier, then h = relu(g¹), then the readout moment.
- `master` gives Z_{g¹} ~ N(0, σ² E x²) and Z_h = relu(Z_{g¹}).
- The step-0 rows reading h1 have value 0 at x*, with no independence premise. The backward row through Wᵀ gets its exact Z (Z-hat + Z-dot) instead of `vanishing Z-dot`.

## Stage 1 brief (for one lead)

**Goal.** Certify the value at x* of step-0 forward and backward rows on the MLP goldens from `netsor_pc_master`. This removes `random forward independence`, `vanishing Z-dot` and `random backward independence` from those rows.

**Build.**
1. `formal/TensorEngine/Core/Netsor.lean`:
   - `Prog`: MatMul or transpose with a matrix id; kernel ids for the input map; moments;
   - `compile` from `CertData`'s bound graph plus x*. It refuses non-square matrices, non-Gaussian draws, kernels outside the catalogue, and a gauge mismatch after absorbing x*.
2. `Proofs/Core/Netsor.lean`:
   - `denote : Prog → Spec M`;
   - `compile_sound` against the `Ops/` op semantics;
   - per-kernel `LocalRegAt` (relu, gelu, silu, tanh, identity, products);
   - `compile_master`: the conclusion of `master` for `denote (compile g x*)` under a `pivots` premise.
3. `Core/Divisor.lean`: `Why.limit` and its `rowCheck` case, through `Verdict`.
4. `tensor_engine/certificate.py`:
   - emit `limit` for step-0 rows of compiled tensors;
   - `core.py` binding;
   - `Rule.rests` drops the discharged premises for those rows and states `netsor pivots nondegenerate`.

**Rules.** CLAUDE.md binds:
- calculus first: one compiler, no per-graph instance;
- verified core, single source, with no Python twin;
- statement review for each new theorem;
- one code review;
- do not regenerate the execution golden.

**Gate.**
- On mlp2_relu, mlp2_unitbias and mlp3_tanh_nobias, `cert_whatif` names none of the three premises on step-0 rows.
- The derivation golden is unchanged except for those stated lists.
- `test_behaviour_dump.py`, the touched tests and `primcheck` spot checks pass, with the raw pytest summary line reported.
- `lean_cache.py build` of the new modules passes with no `sorryAx`.

**Deletes.**
- `claim_bridge.hat_covariance` and `zdot_coefficient`, plus their tests.
- `NETSOR_MOMENT_MASTER_JOINTPL`'s chain, if its statement is a `master` specialisation. Otherwise give a one-line reason in the report.

**Size.** One Opus lead with Sonnet workers on one Boat box. Lean is the critical path.
