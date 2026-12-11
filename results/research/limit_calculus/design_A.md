# Design A: the limit calculus, bottom-up from the Tensor Programs machinery

Designer A. Angle: what is the minimal extension of the program class and master theorem already proved in
`formal/TensorEngine/Proofs/Programs/` (and its training layer `TP4bLimits/Mu`) that makes the per-case directories
instances? Read-only study of master c2b094b; nothing was built or run (no `lake`). Counts are `wc -l` on this checkout.

Labels: **QUOTED** (path:line), **PROVED** (argument given here), **CONJECTURE** (argument or estimate, unchecked).
Paths: `P/` = `formal/TensorEngine/Proofs/`, `PP/` = `P/Programs/`.

## 0. Verdict

1. **No new IR is needed.** The program class is the NE⊗OR⊤ class `Nexort` / `Outer` (G-var lines, registers that are
   outer nonlinearities of any order, scalars as constant registers and as feedback). Its master theorem
   `Outer.master_xO` (+ `OuterAS`, `OuterNG`, `OuterRate`) is the one proved-once limit theorem: Gaussian, pseudo-
   Lipschitz kernels, any reuse and orientation of matrices, no rank, pivot or moment hypothesis, in probability / complete /
   a.s. / rate ideals, and a coupling of the rows to iid ket rows. QUOTED `PP/Outer/MomBdd.lean:186-198`.
2. **The training functor already exists and is small.** `P/TP4bLimits/Mu/` (core 3,148 lines): `Routine` (update
   class), `assignments` (symbolic training as programs), `assignments_correct` (exact at every width), and
   `architecture_mu_limit`, from which `shipped_adam_mu_limit` (Adam, any depth, any batch, any horizon) is a 10-line
   instance (`Mu/Adam.lean:37-42`). QUOTED `Mu/Limit.lean:357-368`, `Mu/Correctness.lean:669-672`.
3. **No per-case family uses it.** `grep` for `Programs.Outer*`/`Mu` imports finds only `TP4bLimits/*` and the `Outer*`
   family itself. The families re-prove the same induction: `Programs/Adam`, `AdamBatch`, `NormAdam` each contain the
   same 11 files (CloseBase, CloseInd, Congr, Consistent, IdealPL, IdealPW, IdealProg, LimOut, Limit, Exist, RowPW)
   at 1,822 / 2,200 / 1,999 lines; Muon, MuonBatch, AttentionLimit, Transformer, AdamNet, Blocks/Train each add their
   own "executed run = program" bridge (§1.3).
4. **The gap is six extensions, ≈ 9k new proved-once lines** (range 6-13k): X1 a.e.-continuous kernels, X2 kernels
   PL only near the limit scalars, X3 a richer update algebra (scalar slots, decay, row scale, low-rank core), X4 sorts
   (rectangular / classes), X5 a primitive library with `eval = Ops`, X6 the gauge lemma. Then ≈ 66k lines of the
   training-limit families become instances or are deleted (§5 ledger; CONJECTURE, estimated by file role).
5. **Three things are not instances and the design says so (§7):** (a) the rule-model *bound* theorems
   (`TrainedAttention/Stack/Deep/Rules`, 29k lines) are a different semantics (deterministic operator-norm bounds on an
   event), needing a second functor B of ≈ 5k lines; (b) depth-ray and time-uniform statements are statements about the
   *limit object's* recursion (second-stage limits), (U) not (L); (c) explicit-constant rates (RatesGeneral: "no engine
   code reads it", constants 10^(6.4e7)) should not be a calculus target.
6. **Compute decides (L), not (U)** (lesson of `compute_not_prove`). The calculus must emit determinacy side conditions
   (limit scalars that must be nonzero, null sets that must be null) as `Stated` premises; it cannot prove them.
   The repo already holds the witnesses that this is real: Muon at ε0 = 0 has no limit at τ*_0 = 0, Adam at ε = 0 has a
   two-point limit law (§7 O1, O6).

## 1. What exists (QUOTED), by layer

### 1.1 Layers

| layer | object | where | lines |
|---|---|---|---|
| L0 | NETSOR with matrix reuse, no transposes: `netsor_master_reuse`, `Lmat_cvp`, `NonDegenerate` | `PP/MasterThm.lean:41,74`, `PP/Defs.lean:102` | 3.8k top level |
| L1 | NETSOR⊤ / ⊤+ (`GenX`: abstract input map, moments as coefficients, pivots, Ż / Stein), `netsorGenM_master` | `PP/General/` (10.4k incl. `X/`), `PP/Transpose` 1.6k, `PP/Degenerate` 4.1k, `PP/Rate` 1.4k | ≈ 17.5k |
| L2 | rank-free: `NoRank.master_of_momBdd`, `master_iff_momBdd`; clipping route to `MomBdd`: `ClipMom`, `Stability` | `PP/NoRank` 3.0k, `PP/ClipMom` 2.3k, `PP/Stability` 1.4k | 6.7k |
| L3 | **NE⊗OR⊤ (`Outer`)**: `Kern`, `reg` (register = n^-r Σ ψ(R_α; R_β…)), `xO`, `KernPL`, `master_xO` | `PP/Outer/Lang.lean:1-20,38-60`, `PP/Outer/Limit.lean:23`, `PP/Outer/MomBdd.lean:198` | 3.4k |
| L3' | scalar programs and feedback (TP4b Def 2.6.1 `Nexort`, `ScalarHistory`), `nexort_master_theorem` (a.s., √n rate, Lp, non-Gaussian entries with `PolySmooth` kernels), `nexort_in_probability`, `nexort_complete`, `nexort_deterministic` (`CvI InvSqRate`), `nexort_vector_rate` (coupling to iid ket rows, `RootRate`) | `PP/OuterAS` 2.1k, `PP/OuterNG` 13.9k, `PP/OuterRate` 3.4k; `PP/OuterNG/Interleaved.lean:31`, `InterleavedMaster.lean:20`, `PP/OuterAS/Master.lean:18,114,121`, `PP/OuterRate/Primitive.lean:55` | 19.4k |
| L3'' | other classes: Borel poly-bounded φ at O(n^-s) (`netsor_measurable_master_rate`), class 𝒜 / piecewise with kinks without atoms (`NonSmooth`), universality (`Univ`) | `PP/Measurable` 8.7k, `PP/NonSmooth` 7.7k, `PP/Univ` 12.3k | 28.7k |
| L4 | **training functor** `Mu`: `Row`, `Fields`/`PairKernel`, `Routine`, `run`, `assignments`, `assignments_correct`, `assignments_regular`, `architecture_mu_limit` | `P/TP4bLimits/Mu/{Expression,Adjoint,Training,Correctness,Regularity,Representation,Limit}.lean` | 3.1k core (+3.2k ε=0 frontier) |
| L4' | blocks with dimension classes (rectangular, GQA, MoE, heads) embedded into square programs | `P/Blocks/Embed.lean:1-9` (444 lines), `Defs` 98, `Block` 160; `CDCMaster.lean:1-8` | 32k total |
| B | rule-model *bound* theorems (engine exponents bound the trained net on an operator-norm event) | `P/TrainedRules` 5.7k, `TrainedAttention` 8.1k, `TrainedStack` 6.0k, `TrainedDeep` 9.2k | 29k |

QUOTED, the class (Outer/Lang.lean:1-10): "Line b holds a register h^b and a G-var g^b = W_(mat b) (σ_b h^b) / √n (Wᵀ when
`tr b`). The register is an outer nonlinearity of order r_b of the rows R_α … Nonlin is order 0; Avg (a scalar) is an
order-1 register that ignores R_α … so scalars need no separate type."

QUOTED, the theorem (Outer/MomBdd.lean:186-198): "NE⊗OR⊤ master theorem (TP IVb Thm 2.6.10, Gaussian setup, in
probability, every degree): no rank, moment or orientation hypothesis. The G-vars and registers stay close in mean
square to the frozen program, and every pseudo-Lipschitz average of the ket rows (g_α, h_α) converges to its
expectation under the limit ket." Hypothesis `KernPL r ψ`: every kernel jointly pseudo-Lipschitz (`PP/Outer/Limit.lean:23`).

### 1.2 The training functor as it stands

QUOTED `Mu/Training.lean:12-27`:

```lean
abbrev HistoryMap := (t : ℕ) → (Fin (t+1) → ℝ) → ℝ
structure Routine (M V S B : ℕ) where
  eta : ℝ
  error : ℕ → (Fin B → ℝ) → Fin B → ℝ            -- loss derivatives, a scalar feedback map of the logits
  matrixQ : Fin M → HistoryMap                    -- entrywise map of the gradient history, per matrix
  vectorQ : Fin V → HistoryMap
  scalarQ : Fin S → HistoryMap
def Routine.Regular (u : Routine M V S B) : Prop := ...   -- every error / Q pseudo-Lipschitz
```

`Row M V S` (`Mu/Expression.lean:27`): `vector | scalar | mul m tr e | outer f es`, with `Row.kernels C` a *predicate on
kernels parametrised by a class `C`* (`Expression.lean:70`). `Fields` holds, for each matrix, a `PairKernel` (an outer
kernel `value : (Fin a → ℝ) → (Fin a → ℝ) → ℝ` over rows) representing n(W_t − W_0) (`Adjoint.lean:12,41`).
`assignments u o t` builds the symbolic weights and gradient history by reverse mode (`pull`); correctness:

QUOTED `Mu/Correctness.lean:669-672`: `assignments_correct … (ho : ∀ b, (o b).kernels SmoothKernel) … : Represents
(assignments u o t).1 w₀ (run u o w₀ t).1 ∧ ∀ j, GradientRep ((assignments u o t).2 j) w₀ ((run u o w₀ t).2 j)`.

QUOTED `Mu/Limit.lean:357-359`: `architecture_mu_limit (u) (hu : u.Regular) (o) (ho : ∀ b, (o b).kernels SmoothKernel)
(q : Selection …) (hq : ∀ j, (q j).2.kernels KernelPL) : MuLimit u o q`, proved by encoding the selected rows as a
`PrimitiveProgram` and applying `nexort_in_probability` (clause 1), `random_scalar_mu_limit` (clauses 2, 3).

What it covers: any finite Row program (matrices reused, transposes via backprop, outer averages, scalar feedback),
smooth kernels (`SmoothKernel f := Differentiable ℝ f ∧ ∀ a j, KernelPL (slotPartial f a j)`, `Expression.lean:67`),
an entrywise-of-history update `Q` of the (physically scaled) gradient, finite batch `B`, finite horizon `T`, μP
gauge fixed by `step` (`Training.lean:70`: matrices `w − (η/n) Q(g)`).
What it excludes: non-smooth kernels (relu, relu', sign, top-k), `Q` that is not entrywise of the gradient history
(Muon, Shampoo, weight decay, factored second moments, scalar-moment-dependent Q such as clipping), other gauges,
rectangular shapes, a coefficient on W_0 (decay), explicit rates and a.s. clauses beyond `ReadoutLaw`.

### 1.3 Evidence of duplication (QUOTED counts, same-named files)

| file | Programs/Adam | AdamBatch | NormAdam |
|---|---|---|---|
| CloseBase / CloseInd / Congr | 136 / 219 / 227 | 152 / 276 / 303 | 151 / 297 / 314 |
| Consistent / IdealPL / IdealPW / RowPW | 243 / 183 / 150 / 243 | 333 / 219 / 201 / 295 | 195 / 213 / 169 / 269 |
| IdealProg / LimOut / Limit / Exist | 74 / 87 / 182 / 78 | 44 / 90 / 209 / 78 | 67 / 41 / 203 / 80 |
| Relu{Null,Piv} / Pivots | - / 418 | 158+656 / 270 | 389+448 / 645 |

The independent "run = program" bridges (finite-n exactness, executed through `Ops.*`): `Programs/Adam` Defs+Exec 648,
AdamBatch Defs/Layout/Net/Exec/Grad 833, `Programs/Muon` Defs/Core/Exec/Rows 921, MuonBatch 1,588, `General/X/Mlp*` 2,521,
AttentionLimit `Exec*`+`Net` 1,052, Transformer `Exec*`+`Net` 1,144, AdamNet `Exec`+`ExecEq` 552, Blocks `Train*` 4,450.
The Mu bridge for the same MLP + Adam: `adam_output_matches`, `adam_gradients_match`, `adam_run_matches`
(`Mu/Adam.lean:53,83,200`), ≈ 250 lines, and it is per optimizer + per primitive, not per model (§4).

## 2. (i) The program class and its closure rules

**Decision.** Keep `Nexort`/`Outer` as the semantic target (it is proved) and `Row`/`Fields` (Mu) as the *surface*
that the engine's graph is compiled to. Extend the kernel *class*, not the syntax.

### 2.1 What a model is

A model is `o : Outputs M V S B` (one `Row` per logit) over labels `M` matrices, `V` initial vectors, `S` scalars. Rules:

| construct | program form | status |
|---|---|---|
| dense / matmul, tied or reused weight, any position/batch slot | `Row.mul m tr e` (the same `m` at many `e`) | QUOTED (reuse and orientation free in `master_xO`) |
| activation, gate, residual add, scale | `Row.outer f es` with r = 0 | QUOTED (`prefixRows`, `Representation.lean:20-30`) |
| Avg / Gram moment ⟨x, y⟩/n, mean-square | `Row.outer` r = 1 kernel ignoring the outer row = broadcast scalar row | QUOTED (`Outer/Lang.lean:5`) |
| normaliser x/√(ms(x)+ε) | `point g [x, avg(x²)]`: coefficient from a scalar register | needs **X2** if ε = 0; ε > 0 smooth after clipping the moment at 0 |
| softmax over S fixed positions (scores = Gram moments, multiplier 1/n) | order-0 smooth kernel on the S scalar rows; positions are S copies of the vector lines | in class; growing axis is not (§7 O3) |
| embedding lookup, readout | initial vectors `vector v` / scalars `scalar s` | QUOTED |
| batch of B inputs, S positions, T steps | repetition of lines; `Outputs := Fin B → Row` | QUOTED; fresh minibatch per step needs time-indexed `o` (X3c) |
| outer average of order r ≥ 2, V-statistics | `Row.outer` with r ≥ 2 | QUOTED (`Outer/Master.lean`, `ms_vstat`) |
| rectangular weights, MLP ratio, heads, GQA groups, experts | sorts (X4): `Blocks.Embed` D²-instruction expansion | QUOTED for GenX (`Blocks/Embed.lean:1-9`), needs a Row-level functor |
| non-Gaussian weight entries | same program, `PolySmooth` kernels | QUOTED clause 3 of `nexort_master_theorem` (`InterleavedMaster.lean:20`) |

### 2.2 Closure properties the class must have (and where each is proved)

- **Composition (lines reading earlier lines, registers reading registers):** `Outer.row`/`reg` recursion; the master
  theorem is an induction over lines (`Outer/Master.lean:139`). QUOTED.
- **Outer nonlinearities of every order:** `Kern r`. QUOTED.
- **Pseudo-Lipschitz closure:** products, compositions with PL maps, coordinate projections (`PseudoLipschitz.mul'`,
  `comp_hom`, `Mu/Regularity.lean`, `selection_pl`). QUOTED.
- **Transposes / backprop:** `Row.mul m true`; `pull` is reverse mode, `pull_correct` (`Correctness.lean:542`). QUOTED for
  smooth kernels.
- **Scalar feedback:** `ScalarHistory`, `nexort_ae` (`OuterNG/Feedback.lean:111`), `Routine.error`. QUOTED.
- **Uniform families of kernels in n:** `KernPLU` (`Outer/ClipDefect.lean:112`): kernels may vary with the width under
  uniform constants. QUOTED.
- **Closure of the update algebra under `assignments`:** needed for every new update class (X3).

### 2.3 Kernel classes: one predicate, three members

`Row.kernels C` already takes the class as a parameter. Define the class the *master theorem* consumes, relative to the
limit scalars `c*` (computed along the lines, as `ScalarHistory.limit`, `OuterNG/ScalarHistory.lean:30`):

```lean
/-- What `master_xO` needs of line k's kernel, given the limit scalars c* of the earlier lines and the limit row law μ_k. -/
inductive Admissible (μ : Measure (Fin (k+k) → ℝ)) (c₀ : Fin d → ℝ) : Kern r k → Prop
  | pl    (h : KernPL ψ)                                          -- X0 today
  | locPL (ρ : ℝ) (hρ : 0 < ρ) (h : ∀ B, PLUniformOn {c | ‖c - c₀‖ < ρ} ψ)  -- X2
  | aePL  (N : Set _) (hN : IsClosed N) (hμ : (μ.prod^(r) ) N = 0)
          (h : PL on Nᶜ with an oscillation modulus of polynomial growth) -- X1
theorem nexort_master_adm (hA : AdmissibleLines P c₀) : <same conclusion as master_xO / nexort_in_probability>
```

`AdmissibleLines` is defined by recursion on lines because μ_k and c* depend on earlier lines (as `ScalarHistory.limit`).
The user-facing hypotheses become the list of `(line, c*_i ≠ 0)` and `(line, μ_k(N_k) = 0)` conditions the compiler emits.

- **X2 (locPL), PROVED.** Replace kernel f by f̃(c, x) = f(π(c), x), π the nearest-point projection onto the closed ball
  of radius ρ/2 around c*. π is 1-Lipschitz, so f̃ is jointly PL. The executed program with f̃ and with f agree on the event
  that the scalars of all earlier lines lie within ρ/2 of c*, whose probability tends to 1 by induction over the scalar
  history (the same induction as `nexort_ae`). The limit of the f̃-program equals that of the f-program because both read
  scalars at c*. Uses of `P.regular` to localise: `OuterAS/Stability.lean:325,543`, `Coupling.lean:186`, `Primitive.lean:55-56`,
  `Program.lean:58`, `OuterNG/Feedback.lean:147` (7 sites). Cost ≈ 0.8k lines (0.4-1.2k).
  Covers: 1/(√τ+ε0) at τ* > 0 (Muon normaliser), RMSNorm with ε = 0 at ms* > 0, Frobenius/L2 norms, ratio coefficients,
  global-norm clipping min(1, c/x) (already PL).
- **X1 (aePL), PROVED for order-0 kernels, CONJECTURE for order ≥ 1.** Order-0 discontinuities (relu' = step, sign, top-k
  gate) of a row of the frozen program: the executed rows are mean-square close to the frozen rows, the frozen rows are iid
  ket rows (`frRows_good`), so the fraction of indices with dist(R̂_α, N) < δ tends to μ(N_δ) ↓ μ(N) = 0 as δ → 0, and off
  that fraction an PL kernel with oscillation modulus ω(δ) is within ω of its frozen value. This is the argument of
  class 𝒜 for GenX (`PP/NonSmooth/ClassA.lean`, `Osc`, `Tent`, `PB`, `Reg`: 1.2k reusable lines out of 7.7k). For order ≥ 1
  the same argument runs on the product law of pairs (R_α, R_β); the V-statistic version `ms_vstat` must be redone.
  Cost ≈ 2.5k (2-4k).
  Today's per-case version: `AdamBatch.KinkFree`/`NullTop` (`tensor_engine/claims/adam_batch.py:179-200`).

The *instance* obligations for these classes are statements about the limit law (`μ_k(N) = 0`, `c*_i ≠ 0`). They are
(U)-type (§7 O6). `NullTop` can fail: QUOTED `claims/adam_batch.py:190-193`, "a zero input gives h1*_(0,b) = 0, an atom; the
limit there is not proved".

## 3. (ii) Optimizer transforms as program operations

### 3.1 The functor

```lean
/-- Training(opt, T, P). `Transform` replaces `HistoryMap`: a symbolic map on `Fields` built from closed combinators. -/
structure Transform (M V S : ℕ) where
  step   : (t : ℕ) → Fields M V S → (Fin (t+1) → Fields M V S) → Fields M V S   -- (W_t, gradient history) ↦ W_{t+1}
  reg    : ∀ t A gs, A.Regular → (∀ j, (gs j).Regular) → (step t A gs).Regular              -- O-reg
  exact  : ∀ n w₀ w g, Represents A w₀ w → (∀ j, GradientRep (gs j) w₀ (g j)) →
             Represents (step t A gs) w₀ (shippedStep t w g)                                   -- O-exec
def Train (T : Transform M V S) (u : Routine …) (o : Outputs M V S B) : ℕ → Fields M V S := assignments T u o
theorem train_correct   -- = assignments_correct, unchanged proof shape
theorem train_limit     -- = architecture_mu_limit with `hu` replaced by T.reg
```

Existing code is the special case `step := update u` (`Mu/Training.lean:94-100`) with `Q` entrywise. The obligations of a
transform are exactly two (plus the null-set list of §2.3):

- **O-exec**: the symbolic step equals the shipped executed step (`Elementwise.execute`, `Ops.orthogonalise`, ...) on
  physical weights at every n. This is the only per-optimizer *computation*; it is model independent when the shipped step
  is stated on the gradient array (as `adam_run_matches` should be, today it is welded to the MLP).
- **O-reg**: the symbolic update maps are in the admissible kernel class (X0/X1/X2), uniformly over histories.

### 3.2 Update algebra (X3) and which engine transform lands where

`Fields.matrix m` is a `PairKernel`; today it is closed under `plusScaled` and entrywise `point f`. Add four combinators
(each: constructor, `eval` clause, regularity lemma, `Represents` step; Mu analogues: `Adjoint.lean` 89, `Expression` 330,
`Regularity` 561, `Correctness` update part ≈ 200):

```lean
PairKernel.pointS (f : (Fin k → ℝ) → (Fin c → ℝ) → ℝ) (es : Fin k → PairKernel E) (cs : Fin c → E)  -- f reads broadcast rows cs
PairKernel.core   (C : Fin a → Fin b → E) (L : Fin a → E) (R : Fin b → E)   -- Σ_{s,r} C_sr(broadcast) l_s ⊗ r_r
PairKernel.rowAvg (p : PairKernel E) (g : ℝ → ℝ) : E          -- (1/n) Σ_j g(p_ij): row statistic as a register
Fields.decay (a : ℕ → ℝ) / Fields.rowScale (d : E)             -- W_t = a_t W_0 + Δ_t ; W_t = diag(d) (W_0 + Δ_t)
```

| engine transform (`calculus.py`) | class | O-reg | O-exec | Lean today |
|---|---|---|---|---|
| `Identity` (SGD, momentum) | E: entrywise linear in history | Q linear | trivial | `Mu` stationary Q (`Adam.lean:17`) |
| `Elementwise` damped (Adam, ε outside root) | E | `shipped_adam_regular` (`Regularity.lean:555`), needs ε > 0, β₂ < 1 | `adam_run_matches` (`Adam.lean:200`), B = 1 | PROVED for MLP; bridge to generalise |
| `Elementwise` undamped (sign, Lion) / ε → 0 | E, 0-homogeneous | X1/X2: PL off {m = 0}; limit needs m* ≠ 0 | as Adam | counterexample QUOTED `claims/tp4b_mu.py:261-298`; `Mu/EpsilonZero` 1.7k conditional |
| `Elementwise` factored / Adam-mini (`SecondMoment`) | R: Q reads a row/column average of g² | `pointS` + `rowAvg`, ε > 0 | per-optimizer | CONJECTURE |
| `Orthogonal` (Muon, Newton-Schulz ks steps) | M: A·R(Gram)·Bᵀ | polynomial core, normaliser X2 at τ* > 0 | `orthogonalise_core` QUOTED `PP/Muon/Core.lean:1-14` | PROVED (old stack) |
| `Orthogonal` exact polar / spectral clip | M, non-polynomial | continuity needs full-rank Grams (§7 O1) | | obstruction |
| `Kronecker` (Shampoo), `Rotated` (SOAP) | M / eigenbasis | Shampoo: ε-regularised matrix function of a K×K core, smooth ⇒ PL on bounded sets; SOAP: eigenvector discontinuity | | CONJECTURE / obstruction |
| `Grafted` | E-norm × M-direction | ratio of scalar registers, X2 | | CONJECTURE |
| `Wrapper` clip, decoupled weight decay, weight-relative (LARS/LAMB) | scalar register coefficient / decay | X3 `pointS`, `decay`; X2 for 1/‖·‖ | | clip: `TP4bLimits/Clip` 4.8k (separate proof today) |
| `Assignment` Sphere | G: row-normalised retraction | `rowScale` with d = register of ‖W_i‖⁻¹ | | CONJECTURE |
| `Assignment` Stiefel / SpectralBall | G on the full-rank W | outside the class (§7 O8) | | obstruction |

**Muon, what its obligation really is.**

PROVED (equivariance ⇒ core form). Let U : ℝ^{n×n} → ℝ^{n×n} satisfy U(Q G P) = Q U(G) P for all orthogonal Q, P, and
let G = A C Bᵀ with A, B ∈ ℝ^{n×K} of full column rank, K ≤ n − 2. If Q fixes span(A) pointwise then QG = G, hence
Q U(G) = U(QG) = U(G); a vector fixed by all of O(span(A)^⊥) with dim ≥ 2 is 0, so the columns of U(G) lie in span(A);
symmetrically the rows lie in span(B). So U(G) = A R Bᵀ for a unique K×K R, and equivariance under Q, P mapping (A, B) to
(A', B') with equal Grams shows R depends only on (AᵀA, BᵀB, C). Shipped `Ops.orthogonalise` with `ks` Newton-Schulz
steps is this with R a polynomial in the normalised Grams (QUOTED exact for every n, `PP/Muon/Core.lean:1-14`), times
the Frobenius normaliser 1/(√τ+ε0), τ = tr(Cᵀ AᵀA C BᵀB).

Therefore for the shipped Muon: O-exec = `orthogonalise_core` (exists), O-reg = polynomial core (PL) + normaliser
locally PL at τ* > 0 (X2). **No pivot or rank hypothesis is needed**, matching QUOTED `claims/muon_limit.py:141-142` ("NO
pivot, injectivity or nondegeneracy condition, any μ and η"). The residual hypothesis `0 < ε0 ∨ τ*_w > 0` is an X2 side condition, sharp:
`muon_tau_alternative_needed`, `muon_eps0_degenerate_no_limit` (`claims/muon_limit.py:299-340`). That `τ*_w > 0` is
proved from structure in `PP/Muon/TauPos.lean` (484 lines) for the shipped MLP; in the calculus it is an emitted premise
(positivity of the limit Frobenius moment), discharged by a structural lemma or by computing it (L).

## 4. (iii) Limit kinds as functors or derived statements

Common frame: a **limit statement** is `CvI I (law) (average) (limit)` for a rate ideal `I` (`PP/Rate/Defs.lean:26-44`:
`ProbRate`, `SummableRate`, `InvSqRate`, `InvRate`, `FastRate`), so in probability / complete / O(n^-2) are one theorem
parametrised by `I`. The generic proof of the master theorem is already ideal-parametric (`Rate/Master.lean`,
`OuterAS/Master.lean`).

| limit kind | single theorem proved once | hypotheses | derived per instance |
|---|---|---|---|
| **init** (width → ∞, fixed program) | `Outer.master_xO` / `nexort_in_probability` / `nexort_complete` (exists); with X1, X2: `nexort_master_adm` | kernels admissible | kernel class of each primitive (tag in the rule), emitted side conditions |
| **trained** (T steps, any optimizer transform) | `train_limit` (= `architecture_mu_limit` + X3) | `Routine.Regular`, outputs admissible, transform `reg` | model as `Row`, transform bridges |
| **batch** (finite B per step, fixed batch) | in `Routine`/`Outputs` (exists) | | list of B inputs |
| **batch, fresh sample per step** | `train_limit` with time-indexed `o t` (X3c, ≈ 0.4k) | data scalars random with a.s. limit (random initial scalars exist: `random_scalar_mu_limit`) | sampler |
| **SDE / large-batch / small-lr** | **second stage** (below) | the explicit recursion of kets | per-recursion |
| **depth** (L fixed, L enters as a program parameter) | `train_limit` at each L; the program family is `stack blk L : Row` | | `blk`, tying |
| **depth** (L → ∞, joint ray, uniformity) | second stage; not an instance (§7 O4) | | |
| **finite-width rate** | `train_limit` with `I := InvSqRate` via `nexort_deterministic`; vector form `nexort_vector_rate` (X7, ≈ 0.5k) | deterministic or tight scalars | none |
| **explicit constants** (init, used-once) | rate recursion `Rates`/`RatesPair` (engine-read by `min_width`) | | per-primitive (L, p) data |
| **non-Gaussian entries** | `nexort_master_theorem` clause 3 with `PolySmooth` | smooth kernels | |

**Second stage.** Every first-stage limit is an explicit object: the ket recursion (`Encoding.limit = ∫ f(ketRow ξ) dstdPi`,
`Mu/Expression.lean:77-90`, `ScalarHistory.limit`). Depth, SDE, long-time and fixed-point statements are theorems about
sequences/limits of *these recursions* as a parameter varies, not about width. The design states them for the limit
program `LimitProg := (kernel recursion over Gaussian kets)` in one place and proves each family once by a
recursion-analysis argument (contraction, Gronwall, martingale CLT), the way `AdamSde` / `AdamSdeLimit` (6.3k, Θ-bounds on
drift and diffusion of Σ_t u_t) and `DepthRay` (13.9k) do today. The calculus's job is only to hand them the limit object
(a `LimitProg`) so they are stated about the engine's program and not about a hand-copied network. Interchange of the
width limit and the second limit is a (U) uniformity statement and is part of those theorems' hypotheses (`UniformInTime`
7.7k states constants "sufficient, not sharp", e.g. 2^64).

**Batch as a limit kind**: `B` appears only as `Fin B → Row`; the engine's B-dependence (SDE factors) is a second-stage
statement. This design does not touch step/β/ε schedules.

## 5. (iv) Proved once vs instance; line estimates

### 5.1 Already proved once (reuse as is)

| piece | lines (checkout) |
|---|---|
| `Outer`, `OuterAS`, `OuterNG`, `OuterRate`, `NoRank`, `ClipMom`, `Stability`, `Initial`, `InProb` | ≈ 33k |
| `Mu` core (`Row`, `Fields`, `assignments`, `assignments_correct`, `assignments_regular`, `architecture_mu_limit`) | 3.1k |
| Muon `orthogonalise_core` (`PP/Muon/Core.lean`) and `OpsReal/Updates` | 0.1k + |
| `Blocks/Embed`, `Block`, `Defs` (sort embedding for GenX) | 0.7k |

### 5.2 New proved-once pieces (CONJECTURE: estimates from the sizes of the named analogues)

| id | piece | analogue (lines) | estimate |
|---|---|---|---|
| X1 | `aePL` kernels in `Outer` (order 0 PROVED-argument; order ≥ 1 CONJECTURE) | `NonSmooth` Osc 269, Tent 122, PB 145, ClassA 150, Reg 338, PW 113, Master 495; `Outer/Master` 182 | 2.5k (2-4k) |
| X2 | `locPL`: localise the 7 `P.regular` sites; scalar-history induction | `OuterAS/Clipping` (kernel_bounds_on_cube user), `Feedback` induction | 0.8k (0.4-1.2k) |
| X3 | update algebra: `pointS`, `core`, `rowAvg`, `decay`, `rowScale`, time-indexed outputs; regularity + `Represents` + `pull` interaction | Mu `Adjoint` 89 + `Expression` 330 + `Regularity` 561 + `Correctness` 698 (touched 1.7k) | 1.5k (1.0-2.2k) |
| X4 | sorts: `Row` over dimension classes, embedding functor to the square program, master + train limit for classes | `Blocks/Embed` 444, `Block` 160, `Defs` 98, `CDCMasterSquare`, `Train*` 4.4k (to be absorbed) | 1.2k (0.8-2k) |
| X5 | primitive library: for each engine primitive a `Row` term, `eval = Ops.*`, kernel class tag, VJP data. Primitives: linear (exists), activation (exists), rmsnorm/layernorm/l2, residual add, gain, causal softmax + scores contract, embedding, GLU/gate, rope, conv, top-k gate | `Mu/MLP` 169; `Mu/Adam` bridge 250; `Blocks/Attention` 46, `AttentionLimit/Softmax` | 2.0k (1.5-3k): ≈ 150-250 per primitive |
| X6 | gauge lemma: homogeneity Q_{cε}(c g) = Q_ε(g) for the transform classes, reparametrisation W = n^a w, per-group lr/ε exponents | `AdamMap` 208 (Adam Lipschitz), `calculus.Elementwise` (ε tracks the quantity) | 0.3k |
| X7 | `ReadoutRate`: `train_limit` for `CvI InvSqRate` and the vector coupling | `Mu/Limit` clause 1 (≈ 60 lines) + `nexort_deterministic`/`nexort_vector_rate` | 0.5k |
| | **total, limits** | | **≈ 8.8k (6-13k)** |
| B | bound functor (§7 O9): per-primitive local bound lemmas + chain, on the shared operator-norm event | `TrainedAttention` Det 378, NormDet 202, Local* 445, Claims1-6 1.4k, Final; `Stab.opNormBound_holds` | ≈ 5k (4-8k) |

Per-instance cost after the build: model as `Row` (≈ 30-100 lines using the primitive library, e.g. the MLP at any depth is
`mlpOutput H φ ξ`, `Mu/MLP.lean:24`), optimizer bridge (≈ 250-500 lines, once per optimizer), claims-statement glue
(statements generated from `claims/*.py`; the Lean limit object becomes `Encoding.limit`/`ketAvg`, so callers are updated
in the same change). Witnesses of non-vacuity (`TrainedAttention/Gauss*`, `Witness*` 3.6k; `TrainedDeep/Witness*,Gauss*,Init*`
3.4k; AdamBatch `adam_batch_tanh_*`) stay per case unless made parametric: a witness is an instance of the hypothesis
`Admissible`, provable once for Gaussian init and smooth kernels (CONJECTURE; ≈ 1k).

### 5.3 Deletion ledger (CONJECTURE: by file role, not by import graph)

| family | lines | stays | deletable |
|---|---|---|---|
| `Programs/Adam` | 6,055 | ε = 0 sign regime 1,762 (conditional X1/X2) | ≈ 4.2k (machinery 2,769, pivots/null 876, bridge 450, rest) |
| `AdamBatch` | 7,468 | NullTop analysis ≈ 0.7k | ≈ 4.3k (machinery 3,335 + relu 1,011 − kept); **+ 2.9k pivot/dedup/gram files if demoted** (§7 O6) |
| `NormAdam` | 5,450 | Relu pivots ≈ 1.0k | ≈ 3.9k |
| `Programs/Muon` | 3,707 | `Core` 117, `TauPos` ≈ 0.5k (premise lemma) | ≈ 2.7k |
| `MuonBatch` + `MuonLimit` | 4,937 | tau/rank-cap ≈ 1.2k | ≈ 3.3k |
| `Programs/Training` | 7,684 | NT / flat-edge analyses | ≈ 5k |
| `General/X/Mlp*`, `BatchLimit`, `NormLimit`, `PreNormLimit`, `ResidualLimit` | 20,079 | depth-dependence statements about the *limit* (`prenorm_init_depth`: second stage) ≈ 3k | ≈ 15k |
| `AttentionLimit`, `AttentionHeads`, `AttentionAdam`, `AttentionScale`, `Attention*`, `AttnBall/Calc/Cond` | 21,686 | ball/calc analyses of the limit ≈ 5k | ≈ 14k |
| `AdamNet`, `Transformer*` | 11,021 | Parity/Support/Align (attainment analyses) ≈ 2.5k | ≈ 8.5k |
| `Blocks/Train*`, `AdamRelu` | 4,450 + 1,148 | | ≈ 4k |
| `RatesGeneral` explicit-constant master (not `Width`) | 5,587 | `Width` | ≈ 4.5k |
| **limits, subtotal** | | | **≈ 70k** (≈ 12% of 588k) |
| bound families `TrainedRules/Attention/Stack/Deep` | 29k | witnesses ≈ 7k, per-case claims ≈ 5k | ≈ 17k, replaced by ≈ 5k generic |

Net CONJECTURE: delete ≈ 87k, add ≈ 14k, net ≈ −73k lines, with the same or more theorems (every instance now covers any depth,
batch and horizon). The estimate is crude; the first deletion should be measured with the import graph
(`python tools/lean_import_graph.py --changed`).

## 6. (v) Three headlines as instances

### 6.1 AdamBatch family: `adam_batch_pw_limit` (`tensor_engine/claims/adam_batch.py:179`, `AdamBatch/Limit.lean`)

Today: T executed batch-mean Adam steps (B inputs) of the MLP with an n×n hidden matrix, gauge lr η/√n, ε/(n√n); hypotheses
`RegA` (act, ℓ'_b Lipschitz, 0 < β₂ < 1, ε > 0), act' bounded and a piecewise expression e, `KinkFree`; conclusion
`adam_pw_out_limit` / `adam_pw_avg_limit` / `adam_pw_net_avg_limit` (QUOTED `AdamBatch/Limit.lean:1-40`).

Derived from `train_limit`:

```lean
theorem adam_batch_pw_limit' (c : Cfg d) (hreg : RegA c) (e : PExpr 1) (hdact : ∀ x, e.eval ![x] = c.dact x) :
    -- all admissibility side conditions are emitted by the compiler
    Admissible (act-kernel) ∧ Admissible (step e) (aePL, N = e's kinks) → MuLimit (adamTransform c) (batchOutputs c) q
  := train_limit (adam_transform_reg c.β₂ c.ε hreg) …
```

Hypotheses the instance discharges: (i) `Routine.Regular`: `shipped_adam_regular` (QUOTED `Regularity.lean:555`, needs ε > 0,
β₂ < 1; β₁ free) and `error := ℓ'_b ∘ logit` Lipschitz; (ii) outputs smooth when act is smooth (tanh, silu, gelu, softplus):
**no further work today** (`shipped_adam_mu_limit` already covers it, with B > 1, every depth); (iii) for relu, act' = step: X1
with N = {h = 0} and the null-set premise `μ_k(N) = 0` = today's `NullTop` (AdamBatch/ReluNull 158 lines show how it is
proved for disjoint supports); (iv) the gauge: AdamBatch's W ~ N(0,1) with lr η/√n and ε/(n√n) versus Mu's physical
W/√n with lr η/n: since Adam's direction is homogeneous, `adS(cg; cε) = adS(g; ε)` for c > 0 (PROVED: m/(√v + ε) scales
numerator by c and denominator by c; the bias corrections are scalar and unchanged), so the gauges differ by the
reparametrisation and an ε rescaling (X6, ≈ 40 lines for Adam).

What the instance still owes: the executed-net bridge `net_avg` (the network's own fields equal the program rows) is
`adam_run_matches`-shaped, ≈ 250 lines once for all models.

Deleted from the directory: the 3,335 lines of machinery (Net, Defs, Layout, Congr, Exec, IdealPL, OuterDefs, Consistent, IdealProg,
RowPW, IdealPW, Exist, CloseBase, CloseInd, LimOut, Limit, Grad), 1,011 relu lines (replaced by X1 + a 150-line `NullTop`
lemma), and, if demoted, the 2,940 pivot/dedup/diag/gram lines: those state facts about the limit object (nonzero pivots,
cancelling classes), which Yang's closed-form Ż needs but the limit theorem does not (QUOTED `claims/adam_batch.py:202-225`:
"NO pivot, rank or input condition"; the pivot claims' `used_by` are all "the pivot structure of the moment-reading ideal program").

### 6.2 TrainedAttention family: `rule_model_attn_hd_adam_trained` (`claims/trained_attention.py:209`)

QUOTED statement: on an event E (operator-norm bounds on the init matrices, step and lower-bound conditions `Cond`), for the
pre-norm attention block with a bounded number of heads and growing head_dim, constants M0, M1 exist with `Realised`,
`BaseFwd` and `ChangeR A r (qAll …) vals[i]` for every tensor of the evaluation of `Rules.AttnHd.ops`, where
`Rules.EvaluatesTo 1 AttnHd.ops AttnHd.vals`. It is an **upper bound** `q(N) ≤ C N^(2·val)` along a ray, about the engine's
derived exponents `vals`, with no limit distribution and no gradient independence.

This is **not an instance of `train_limit`** (§7 O9). The honest reduction:

1. The *bound functor* B: a semantics `⟦Row⟧_B` assigning each Row node a quantity `q` and a per-op transfer lemma
   (`softmax_local`, `contract_local`, `attend_local`, `norm_change_le`, `lchg` channel decomposition: QUOTED
   `TrainedAttention/Local*.lean`, `Det`, `NormDet`); composition `prefix_chain`, `attn_chain` proved once by induction over the
   graph. The event E is the *same* operator-norm event as `Stab.opNormBound_holds` (`PP/Stability/Defs.lean:7,33`), so one event
   serves both functors.
2. Per primitive (X5) one `local` lemma: attention needs 4 (softmax, contract, attend, norm), the stack needs 3 more
   (residual, gain, depth sum). Estimated 150-400 lines each; today's attention-only total (Det 378 + NormDet 202 + Local* 445
   + Claims1-6 1,448) is ≈ 2.5k.
3. The tie to the engine is the *rule evaluator* statement `EvaluatesTo 1 ops vals` (a `decide +kernel` computation:
   `TrainedDeep/Model.lean`), which is the verified-core side; it is a (L) check and needs nothing new.

Deleted: Claims1-6 / Quant* / Local* / ModelHd* (≈ 4k) after the generic lemmas land; kept: `Gauss*`, `Witness*` (3.6k) unless
the witness is made parametric (an instance of the hypothesis `Cond` for Gaussian arrays). Uniformity in the number of
positions T (constants independent of T, claim round 7) is a hypothesis of the per-op lemmas, not something the master
theorem gives (§7 O3).

### 6.3 A rate: `netsor_mlp_t_steps_rate` (`claims/rates_general.py:115`)

QUOTED: "Exponent-only … P(|f_t − f*_t| ≥ ε) ≤ R.A/(nε²) + R.B/n … The constant is 10^(6.4e7) at T = 1"; "no engine code
reads it" (`rates_general.py:40`, the sibling `netsor_master_rate`); `min_width` reads only the init-time `Rates` claims
(`claims/rates.py` docstring).

Derived: `nexort_deterministic` (`OuterAS/Master.lean:18`) gives `CvI InvSqRate`, i.e. P(|avg − limit| ≥ ε) ≤ C(ε)/n² for the
encoded program; Mu's `Encoding` is such a program (`Mu/Limit.lean:362-364`); so the rate statement is `train_limit` with
`I := InvSqRate`. It is *stronger in n* (n^-2 vs n^-1) and states no constant, which is all the engine's claim says. Per
instance: nothing beyond the instance of §6.1. Deleted: `RatesGeneral/{Defs, Param*, Tail*, Reg*, Diag*, Master*, Train*,
Witness*}` ≈ 4.5k (keep `Width.lean`, `rate_to_width`, `mse_window`).
Not derived and kept: `Rates`/`RatesPair` (explicit geometric-in-depth constants at init, read by `min_width`): these come from
a *Lipschitz mean-square propagation recursion* over used-once programs, which is the explicit-constant functor of §4; it
should be re-expressed once as an abstract interpretation over `Row` with per-primitive constants (CONJECTURE, ≈ 2k, replacing
the 7.2k of `Rates`+`RatesPair` that are model-specific; Poincaré enters through `Poincare/` for K-input kernels).

## 7. (vi) Genuine obstructions (different mathematics, not different instances)

**O1. Exact polar / spectral Muon, SOAP, 0-homogeneous maps.**
The shipped Muon (fixed Newton-Schulz steps) is polynomial in the Grams (PROVED above): an instance. The idealised polar
U(G) = G(GᵀG)^{-1/2} equals A R Bᵀ with R = L_A^{-T}-conjugated polar of the K×K core (PROVED by the equivariance argument);
R is continuous only where the core is invertible, i.e. where the limit Grams of the left and right factors are nonsingular.
At a singular Gram the map is not determined by the Gram (A R Bᵀ ambiguous), so the executed limit is not determined by the
limit program (compare QUOTED `muon_eps0_degenerate_undetermined`, `claims/muon_limit.py:338-346`: two losses with the same
limit program have different executed limits). Needs a rank-stability hypothesis (the old `Programs/Muon/Pivots` 411 +
`MuonBatch Pivots*/Gram/Tau` ≈ 1.4k lines are exactly this, for specific models). Same shape: sign/Lion at ε = 0 (`adam_eps0_two_step_
counterexample`, QUOTED `claims/tp4b_mu.py:261-298`: a two-point limit law), normalised gradients, eigenvector-based SOAP.
General statement (CONJECTURE, evident from the above): a 0-homogeneous update has a width limit iff the limit of the
normalising scalar is nonzero (X2), and a *rank-valued* analogue for matrix-valued ones.

**O2. Null sets are properties of the limit law.** X1's hypothesis μ_k(N) = 0 holds for relu' when the limit pre-activation
has positive variance, fails when it is deterministic 0 (a zero input), and is checked per instance
(`NullTop`, `adam_batch_relu_limit_disjoint`, `ReluNull`). Computing the limit variance decides it at a point (L), not for
a family (U). Top-k routing (MoE) is the same with ties: `Blocks/MoeTopK`, `TopK` ≈ 3.9k lines today.

**O3. Softmax over a growing axis (T → ∞ with n, head_dim ~ n).** A fixed number S of positions is S copies of vector
lines (in class). A growing position axis is a *class of vectors with no matrix* and attention is a ratio of two order-1
registers over that class: N_p = (1/T) Σ_q e^{s_pq} v_q, D_p = (1/T) Σ_q e^{s_pq}. The kernel is not PL (denominator can be
arbitrarily small when scores are unbounded below). CONJECTURE: it is **clippable** in the sense of P71: truncate scores at ±K
(D ≥ e^{-K}·fraction of unclipped keys), the clipped kernel is Lipschitz with constant polynomial in K and the defect is
controlled by moments (this is the `clippable_xO` route, `Outer/ClipDefect.lean`, `Outer/MomBdd.lean:150-198`). But
`master_of_momBdd` requires `KernPL`; extending it to "clippable" kernels is new mathematics (≈ 1.5-3k). Plus sorts (X4)
with a ratio schedule (G9 is open: QUOTED `docs/todo.md`, R3). Today the TrainedAttention bounds avoid this by Jensen /
Cauchy-Schwarz (convex combination bounds), which is the bound functor B, not the master theorem.

**O4. Depth and time uniformity.** Width limit at fixed L is an instance; L → ∞ (or T → ∞) jointly with n needs constants
that are uniform in the program size. The explicit constants of `RatesGen` are towers (10^115 for 3 instructions, QUOTED
`rates_general.py:40-52`), so no uniformity can be extracted from the master theorem; `DepthRay` (13.9k) and `UniformInTime`
(7.7k) use the single-matrix structure (Gronwall, sewing, contraction). The calculus supplies the *limit recursion*; the
uniform-in-L/T claims are theorems about that recursion plus a quantitative first stage for the *specific* block. The compute
lesson applies: a certificate at L = 2,3,4 says nothing about all L (QUOTED `compute_not_prove` §0: an alternating stack is
zero at even L).

**O5. Rates: Poincaré versus Stein.** The fluctuation of an average of Lipschitz functionals of the Gaussian array (Poincaré,
`P/Poincare` 1.9k, `VardimPoincare`) is O(n^{-1/2}); the *bias* from reuse (Ż, correlated uses) is an exact Gaussian
integration-by-parts identity (Stein, `PP/Stein.lean`, `MStein`). Both are inside `nexort_deterministic`; but for Borel
(non-Lipschitz) kernels the rate is a different argument (`Measurable/`, O(n^-s) via prefix invariants), and for non-Gaussian
weights the vector rate needs the *staged* class: QUOTED `docs/todo.md` G10, "a matrix reused on its own outputs or in a
backward pass is open maths" (Setup 2.6.4 vector rate; scalars are fine). The calculus must carry the tag `Staged` on the
program and refuse the vector-rate-for-non-Gaussian clause outside it.

**O6. (U) premises the compiler can emit but not prove.** Nonzero limit scalars (τ*_w > 0, normaliser moments, m* ≠ 0 for sign),
null sets (O2), nonzero pivots / rank (O1), attainment ("the update moves the layer by Θ(1)": `adam_net_step_alignment`
reduces it to a Gram sum, `AdamNet/Align`, 180 lines), and non-vacuity witnesses. Each is *computable at the user's constants
at small step k* (L) and not for all constants/steps (U): QUOTED `compute_not_prove` verdict. Design rule: the compiler
returns `Derivation.stated` entries `(line, scalar ≠ 0)` / `(line, μ(N) = 0)`; the theorem is conditional on them (the
engine's existing "assumptions are explicit"); certified computation may discharge them at c0, never a theorem for all c.
The 2.9k lines of AdamBatch pivot files and 1.0k of Muon `TauPos`/`Pivots` are (U) theorems for specific models: keep
them only if the engine reads them.

**O7. Gauge off the maximal-update point.** `Mu` is the μP/maximal-update face of the stable abc polyhedron. NTK-type and
intermediate faces have different limits (`TP4bLimits/NT` 4.2k, `Dichotomy` 16.4k, `TP4Class` 22.8k classification:
`tp4_mup_characterization`, `tp4_ntp_characterization`). The classification (proved once, the LP) *selects* which limit
functor applies; each face needs its own limit theorem (kernel regression for NTK: the update is O(n^{-1/2}) on W, so the
program is the init GP plus a linear response, a different final formula, not a different master theorem). X6 covers moves
*along* a face (reparametrisation); crossing faces is a mathematical change.

**O8. Matrix operations on the full-rank init matrix (Stiefel, SpectralBall, polar retraction of W).** The class is
W_0 (iid Gaussian) + finite-rank updates (+ diagonal scalings). polar(W_0 + Δ) is not of this form (polar(W_0) is Haar, not
Gaussian). `Programs/Univ/Haar` exists for Haar *inits*; training with a Haar-valued full retraction is outside the class
(CONJECTURE: needs free-probability / spectral arguments).

**O9. Bound-type theorems are a different semantics.** `TrainedRules/Attention/Stack/Deep` assert `q(N) ≤ C N^{2 val}` on an
event, tie the rule *evaluator* (`Rules.EvaluatesTo`) to the executed net, and are designed to avoid gradient independence.
They do not need a limit and cannot be derived from one. The bound functor B (§6.2) is the right home; it shares the event
E with the master theorem's stability layer. Worth stating plainly: ≈ 29k of the "per-case" mass is of this kind.

**O10. Variable dimensions.** `Blocks/CDCMaster.lean:1-8` (QUOTED): "a fixed commensurate dimension ray … makes no assertion for
arbitrary asymptotic dimension sequences". Real-ratio schedules (VarDim, G9) have open a.s. statements
(`docs/todo.md` R3). X4 delivers commensurate classes only; ratio schedules need `Vardim*` (26.6k lines today) as separate
second-stage-style theorems on the schedule.

## 8. Build order, risks, what would falsify this design

1. **Measure before migrating.** Compute the real import closure of the 11 duplicated files (`lean_import_graph.py`) and
   confirm none feeds a claim other than the family's own. If `Programs.Adam.*` is imported by `Mu`, `AdamMlp.Cfg`/`adS` and
   `Adam.Exec` must stay (they do: `Mu/Adam.lean:1` imports `Programs.Adam.Exec`).
2. **X3 + X6 + primitive library first, with Adam and Muon as the two validations** (E and M classes). Success test: re-derive
   `adam_batch_limit` (smooth) and `muon_mlp_t_steps_limit` from `train_limit` with < 700 instance lines each, deleting
   `AdamBatch` machinery and `Programs/Muon` machinery in the same change (CLAUDE.md "no backwards compatibility").
3. **X2 next** (cheap, unlocks normalisers and Muon at ε0 = 0 with its premise), then **X1** (relu).
4. **X4 sorts**, absorbing `Blocks/Train*`; **B functor** for the 29k bound mass last; second-stage statements stay per family.
5. Hooks to the verified core: the kernel-class tag per primitive and the compiler's side-condition list are decision
   procedures (`Row.kernelClass : Row → KClass` with soundness `kernelClass e ≤ PL → e.kernels KernelPL`), written once in
   `formal/TensorEngine/Core/` per CLAUDE.md "verified core", with a Lean-vs-torch spot check per primitive.

Falsifiers, in order of likelihood:
- **F1.** `pull_correct` (smooth, `deriv`-defined gradient) does not extend to declared VJPs (relu, top-k): then X1 must carry
  `(f, df)` pairs and an `exec` lemma that the shipped backward equals `df` at the executed point; today AdamBatch's
  `Cfg.dact` field avoids `deriv` entirely. Cost +0.5k.
- **F2.** The a.e. closeness argument (X1) for order ≥ 1 registers fails for V-statistics whose pair law concentrates on N.
  Then only order-0 discontinuities are covered (enough for relu', sign, gates; not for kernels like 1[x_α > x_β]).
- **F3.** `Mu`'s symbolic `Fields` blow up (PairKernel arity grows per step, `PairKernel.point` concatenates arities):
  QUOTED `Adjoint.lean:21-26`. T-step Adam on B inputs has arity Θ(TB); a proof is unaffected, but any *decision* over `Fields`
  in the verified core must avoid enumerating it.
- **F4.** The ≈ 70k deletion is optimistic if the claims layer (`tensor_engine/claims/*.py`, generated Lean statements) pins
  the old limit objects (`uStar`, `zStar`, `Fstar`) in statements the engine's rules cite; those statements must change
  with the proofs (allowed: no backwards compatibility), at ≈ 1 claim file per family.
