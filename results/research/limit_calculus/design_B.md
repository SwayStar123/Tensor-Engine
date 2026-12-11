# Design B: the limit calculus read off the repeated proof templates

Angle: top-down from the proof skeletons that the per-case directories replicate, each abstracted into one parametric
theorem over an interface the instance fills. Read-only study of `formal/TensorEngine/Proofs/` at master c2b094b;
nothing was built or run (no `lake`). Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Line counts are
`wc -l` of the named files; "family totals" classify files by name prefix, so they are ±15%.

## 0. Verdict

1. **The skeleton is one theorem proved four-plus times, and its general form already exists in pieces.** The
   Adam-MLP, batch-Adam, norm-Adam and attention-Adam directories carry the same twelve-file chain
   (`Defs, Congr, Exec, Consistent, Exist, IdealProg/PL/PW, RowPW, CloseBase, CloseInd, LimOut, Limit`) with near-equal
   file sizes (e.g. `CloseBase` 136/152/151, `IdealPW` 150/201/169, `Exist` 78/78/80; see §1.2). `AdamNet`
   (`Proofs/AdamNet/`, 6.7k lines) is the generic copy for Adam with pseudo-Lipschitz maps, and `Transformer/` is its
   instance. The proof-once part of that chain is therefore already done once, for one optimizer and one regularity class.
2. **The deeper abstraction is already in the tree and unused by the Adam directories.** `Programs/Outer/` proves the
   NE⊗OR⊤ master theorem for outer nonlinearities of every order with no rank, orientation or moment hypothesis
   (`master_xO`, `Programs/Outer/MomBdd.lean:198`), and its limit object is defined by explicit recursion on lines
   (`Programs/Outer/Limit.lean:1-9`), so the "consistent outer pair" fixed point (`Consistent`+`Exist`, ≈1.6k lines in
   four copies) is not needed there. `docs/formalization_map.md:821` files `Outer` as "research toward the Adam /
   outer-product limits, not a shipped rule". An Adam run is an NE⊗OR⊤ program (PROVED in outline, §2.1; the check
   that each Adam kernel is `KernPL` is CONJECTURE until the Lean statement is written).
3. **Design.** Three layers, each proved once:
   (a) a *kernel class* interface `Sys` (= the existing `Outer` language) with three regularity routes
       (PL: `master_xO`; PW with no atoms: `rows_close` + `frozen_rows_lln_pw`; clipped moment cores: `frozen_close`);
   (b) a *network IR* `Net` (AdamNet's, made optimizer-parametric, PW-capable) with a `toSys` functor and one exactness
       theorem `exec_eq`, so "train T steps" is the functor `Unroll T` and the optimizer is a field with two classes of
       obligation (`EntryOpt`, `CoreOpt`);
   (c) *limit kinds as readouts* of a computable `LimitData`, plus a second, separate target for growth-axis claims
       (`Scale`: the rule-model soundness, `RuleCheck.evaluate_sound` + per-primitive realisation lemmas).
4. **Size.** In-scope families ≈ 61k (13 distributional-limit directories) + ≈ 28k (rule-model: TrainedAttention,
   TrainedStack, TrainedDeep, TrainedRules). Estimated deletable ≈ 40–48k and ≈ 12–16k; new proved-once ≈ 15–22k
   (§5). Per-instance cost today for the width limit of a transformer (`Transformer/`: Spec+Tags+Cfg+Net+ExecEq/Fwd/Bwd
   +Limit ≈ 1.95k) falls to ≈ 0.5k (a `Net` value and its `Reg`/`WF` side goals).
5. **What does not collapse** (§7): the pivot/no-atom/nondegeneracy mass (≈ 23k lines in the families, the (U) part:
   it is mathematics about inputs, not about programs), Muon's polar step, growing-axis attention, depth uniformity,
   non-Gaussian rates. Computation decides only (L) (pivot ≠ 0 at given constants); the proofs stay for (U).

## 1. Evidence: the templates

### 1.1 What one instance proves, step by step (read from `AdamBatch/`, `Programs/Adam/`)

| step | file(s) | content | QUOTED |
|---|---|---|---|
| C compile | `Defs, Net, Layout, Grad, Exec` | executed T-step run = executed program, exact at every width | `AdamBatch/Exec.lean:1-10` "The executed batch Adam run IS the executed program (exact, every width, every weight value)" |
| K causality | `Congr` | each row function / event reads only earlier stages | `Programs/Adam/Congr.lean:1-8` |
| F frozen ideal | `IdealProg`, `OuterDefs` | ideal program with events replaced by deterministic limit functions Fs, Gs and moments by limits | `Programs/Adam/IdealProg.lean:1-6` |
| P fixed point | `Consistent, Exist, OuterRec` | Fs, Gs consistent with their own limit law, Lipschitz | `Programs/Adam/OuterRec.lean:1-6` "used by `AdamMlp`, `NormAdamExec` and `AttentionAdam`" |
| R regularity | `IdealPL, IdealPW, RowPW, AdamMap` | ideal rows obey the LLN (PL: master; PW: piecewise LLN, no pivot hypothesis); Adam map bounded + Lipschitz | `AdamBatch/Limit.lean:1-12`; `Programs/Adam/AdamMap.lean:1-9` |
| S stability | `CloseBase, CloseInd` | induction over instructions: executed ≈ frozen in mean square (`Stab.gvars_msClose`, operator norm ≤ 8) | `AdamBatch/CloseInd.lean:1-12` |
| L limit | `LimOut, Limit` | transfer: outputs and every degree-1 PL average of trained quantities converge | `AdamBatch/Limit.lean:1-30` |
| N nondegeneracy | `Pivots, PivotGen, Relu*, Ridge, Dedup, Diag, Gram, Sep, FwdRel, Cancel, Weighted` | limit pivots ≠ 0; no atom at relu kinks; inputs separated | `AdamBatch/ReluNull.lean:1-15`, `Ridge.lean:1-6` |

Steps C, K, F, P, R, S, L (≈ 3.3k lines in `AdamBatch`, 4.0k in `Programs/Adam`, ≈ 4k in `NormAdam`, ≈ 3k in
`AttentionAdam`) are the same theorem at four instances. Step N is not a template: it is mathematics about the inputs
(see §7.1).

### 1.2 Cross-directory file sizes (lines; QUOTED by `wc -l`)

| file | `AdamBatch` | `Programs/Adam` | `NormAdam` | `AttentionAdam` | `AdamNet` |
|---|---|---|---|---|---|
| `CloseBase` | 152 | 136 | 151 | – | – |
| `CloseInd` | 276 | 219 | 297 | 167 | – |
| `Congr` | 303 | 227 | 314 | 267 | – |
| `Consistent` | 333 | 243 | 195 | 242 | 399 |
| `Exec` | 343 | 344 | 446 | 90 | 378 |
| `IdealPL` | 219 | 183 | 213 | – | – |
| `IdealPW` | 201 | 150 | 169 | – | – |
| `RowPW` | 295 | 243 | 269 | – | – |
| `Exist` | 78 | 78 | 80 | – | – |
| `Pivots` | 270 | 418 | 645 | – | – |

`MuonBatch` (4803) / `Programs/Muon` (3707) repeat the same chain for Muon (`Exec, Limit, Pivots, PL, Stab, Rows`);
the SGD directories (`BatchLimit` 6250, `NormLimit` 2895, `ResidualLimit` 2945, `PreNormLimit` 5091,
`AttentionLimit` 5787, `AttentionHeads` 4916) repeat `Net, Grad, Layout, Exec, Limit`.
Family totals (13 directories `Programs/Adam, AdamBatch, NormAdam, AttentionAdam, MuonBatch, Programs/Muon, BatchLimit,
NormLimit, ResidualLimit, PreNormLimit, AttentionLimit, AttentionHeads, AdamRelu`): 61.0k lines, of which by file-name
prefix ≈ 14.4k compile-like (`Exec|Grad|Net|Layout|Defs|Congr|Prog|Forms`), ≈ 10.8k closeness/limit
(`Close|Stab|PL|Ideal|Outer|Limit|Consistent|Exist`), ≈ 22.8k nondegeneracy/witness/null-set (`Pivot|Relu|Null|Eps0|
Witness|Ridge|Dedup|Diag|Gram|...`), ≈ 13k unclassified.

### 1.3 What is already generic (so a calculus reuses it, not re-proves it)

- Exact resampling and the NETSOR⊤+ master theorem, no rank hypothesis: `Programs/General*`, `NoRank`, `Degenerate`
  (4.1k), `NonSmooth` (7.7k: piecewise nonlinearities, `zG_noAtom` from a nonzero pivot, `NoAtom.lean:1-15`).
- Row-closeness calculus: `Programs/Degenerate/FrozenClose.lean:1-24` ("an executed program against its frozen
  program, row functional by row functional (the Adam limits ...)"): `RowClose`, `RowsLLN P`, closure under sum, Lipschitz
  maps, bounded and close products, `rowClose_heav` (step of a functional with no atom), `RowsLLN.outer_close`,
  `rows_close` (every column close if each input is a close row functional of lower columns).
- NE⊗OR⊤ language and master: `Programs/Outer/Lang.lean:1-12`, `Limit.lean:1-9`, `MomBdd.lean:190-205`
  (`momBdd_xO`, `master_xO`); `NETSOR⊤+` embeds (`Embed.lean:1-8`); a.s. form `OuterAS`; rate form `OuterRate`.
- The generic Adam IR: `AdamNet/Defs.lean:1-9, 54-66` (`Net`: instructions `fwd|bwd|row|mom` over row expressions
  `RE`, gradients as sums of outer products, per-group rates), limits `AdamNet/Limit.lean:1-12, 64-100`
  (`mom_limit`, `avg_limit`, `own_limit`).
- Non-asymptotic master: `RatesGeneral/Master.lean:1-8` (`netsor_master_rate`, tail constants as closed-form recursions).
- Rule-model graph soundness: `RuleCheck/Graph.lean:1-7` (`graph_sound`: locally sound nodes compose), `Sweep.lean:287`
  (`evaluate_sound`), `SweepHyp.lean:19` (`NodeHyp`); sublayer-stack interface `TrainedStack/SubStack.lean:1-8` ("read a
  sublayer only through four pointwise bounds ... the Gronwall bound closes the ball by induction"); optimizer gain
  interface `TrainedStack/Muon.lean:1-9` ("the stack theorems read the optimizer only through the layers' gains").

So the repeated *proofs* sit on top of generic *theorems* that were not wired together. The calculus is mostly the
wiring plus the three missing generalisations (optimizer field, PW kernels in the outer language, autodiff).

## 2. The interface

### 2.1 `Sys`: programs (no new IR at this level)

`Sys` is the existing NE⊗OR⊤ data `(mat tr σ r ψ)` of `Programs/Outer/Lang.lean`: line b is a register h^b (an outer
nonlinearity of order r_b of the rows (g^(<b), h^(<b))) feeding the G-var g^b = W_(mat b) (σ_b h^b)/√n. A kernel class
is a predicate on `ψ`:

```lean
inductive KClass | PL | PW (kinks : KinkSpec) | CoreClip (κ : ℝ)
def Regular : KClass → Sys → Prop      -- PL: KernPL r ψ (Outer/Limit.lean); PW: PwExpr kernels; CoreClip: Lipschitz after clip
structure LimitData (S : Sys) where     -- computable, no randomness
  Z    : (Fin K → ℝ) → ℕ → ℝ            -- limit row map zStar (Gaussian ξ ↦ G-vars)
  H    : (Fin K → ℝ) → ℕ → ℝ            -- limit registers (explicit recursion, Outer.frz)
  mom  : ℕ → ℝ                          -- limit moments mStar
```
Why Adam fits (PROVED in outline): after t Adam steps `W_t x/√n = W_0 x/√n − η (1/n) Σ_j Uf_t(R_i, R_j) x_j` with
`Uf_t(p) = Σ_(s<t) adS(p_0..p_s)` (`Programs/Adam/Defs.lean:12-20`, `OuterDefs.lean:1-9`): the second term is an
order-1 register with kernel `ψ(R_α; R_β) = Uf(δ(R_α) ⊙ x(R_β)) x(R_β)`; the loss derivative ℓ'(f) is an order-1
register ignoring R_α (`Outer/Lang.lean:7-9`: "Avg (a scalar) is an order-1 register that ignores R_α, a constant
vector read at every row"). `Uf` is bounded and Lipschitz (`OuterDefs.lean:20-33`, `adS_bound`, `adS_lip` at
`β₂ ∈ (0,1)`, `ε > 0`), so `KernPL` holds. CONJECTURE: the constants are uniform in n (`KernPLU`); only the μP gauge
factors (η/√n, ε/(n√n)) enter, and the program arrays are already normalised (`AdamBatch/Defs.lean:1-20`).

Routes for the master step, all of the form `Regular c S → Limit S`:

| route | class | theorem (exists?) | extra hypothesis |
|---|---|---|---|
| R1 | PL kernels | `master_xO` (`Outer/MomBdd.lean:198`), exists | none |
| R2 | PW kernels (relu', step) | `rows_close` + `frozen_rows_lln_pw` for outer events; exists for the instance chains, not for `xO` | `KinkFree`: no atom of each step argument along the limit |
| R3 | normalisation clipped at κ | `frozen_close` + `Muon/Limit.lean:1-9` argument; exists for Muon | limit τ* > κ |

CONJECTURE (the one new master-level theorem): `master_xO_pw`, R2 for `xO`, by running the `rows_close` induction
(`FrozenClose.lean`) with `RowsLLN` for the frozen PW program in place of `GenPL`. `AdamBatch/CloseInd.lean` and
`NormAdam/CloseInd.lean` are two instances of exactly this induction.

### 2.2 `Net`: architectures as programs (extends `AdamNet/Defs.lean`)

```lean
inductive RE (Tag Vec)                      -- row expressions (AdamNet Defs.lean:22-37, kept)
  | row a | vpar v | cst c | sum es
  | scl σ ms e        -- σ(moments) · e        : softmax weights, norm scales, loss derivatives
  | lip g e           -- g(e), g Lipschitz     : activations
  | bmul g e e'       -- g(e) e', g bounded Lipschitz : act'
  | vmul v e          -- bounded vector param (gain) · e
  | pw (p : PExpr 1) e e'   -- NEW: p(e) e' with p piecewise Lipschitz (relu' = step)       [route R2]
structure Net (Tag Mat Vec) where           -- AdamNet Defs.lean:54-66, with the optimizer made a field
  ins  : Tag → Ins Tag Mat Vec              -- fwd k e | bwd k e | row e | mom e e'
  grad : Mat ⊕ Vec → Outer Tag Vec          -- Σ_p l_p ⊗ r_p   (later derived by `autodiff`, §3 T7)
  opt  : Mat ⊕ Vec → OptSpec                -- NEW: replaces hard-wired Adam (`matrixStep`)
  init : Vec → Option ℝ
```
`Net.WF` (rank order) and `Net.Reg` (every map regular) are syntactic, decidable by `simp`/`decide`; `AdamNet` already
shows this (`Transformer/Limit.lean:113,140`: `fldRE_reg`, `matInRE_reg`).

Closure properties the class must have, and where each is already proved:

| closure | needed for | status |
|---|---|---|
| outer nonlinearities of every order (not only moments) | Adam/Lion events, batch means, MoE counts | `Outer/` (order r_b) |
| pseudo-Lipschitz composition, products (`PseudoLipschitz.mul'`) | `RE` constructors | `Programs/MasterThm.lean:21-27`, `Limits` |
| transposes and matrix reuse (fwd and bwd uses of the same W) | backprop | `Programs/General/X` (`cls`, `Umat`) |
| bounded-times-Lipschitz | act', gains | `RE.bmul` |
| piecewise with no atom | relu' | `rowClose_heav` + `KinkFree` |
| positions / batch slots | tokens, batch | tags: one instruction per slot, `Net.slot a t` (`AdamNet/Limit.lean:80`); B and T are fixed numbers (functors, §4) |
| softmax over a FIXED axis | attention at fixed T | `scl σ ms e` with σ a softmax of score moments (`Transformer/Spec.lean:1-8`) |
| softmax over a GROWING axis | head_dim / T → ∞ | **not closed**: §7.2 |
| normalisers | RMS/L2 norm, gain | `scl (sN ∘ ms)` of a moment; `vmul` gain (`NormLimit/ScaleFn`) |
| residual and depth | blocks, L fixed | `sum [row x, scl c (row branch)]`; depth is a program combinator `Net.repeat L` (§4.4) |
| weight tying, shared matrices | embeddings | same `Mat` in several instructions |

### 2.3 `OptSpec`: optimizer transforms as program operations

`calculus.py` classifies each transform by `Structure` (`assumptions.py:34-40`): ALIGNED (SGD), SIGN (Adam, Lion,
Adafactor), FLAT (Muon), INDEPENDENT. The Lean side needs two mathematically different classes and one wrapper:

```lean
structure EntryOpt where      -- class E: ALIGNED + SIGN. Entry (i,j) of ΔW is a function of that entry's gradient history
  upd : (t : ℕ) → (Fin (t+1) → ℝ) → ℝ                 -- scaled update after t+1 steps from g_0..g_t (g_s = Σ_p l_p,i r_p,j / (n√n))
  pl  : ∀ t, ∃ L p, PseudoLipschitz (upd t) L p       -- obligation 1 (SGD: linear, degree 1; Adam: bounded Lipschitz)
  causal : ...                                        -- reads only g_0..g_t (type-level: Fin (t+1))
  atomless : Option (NullSet upd)                     -- obligation 2, only for non-Lipschitz maps (sign, Lion, ε = 0)
structure CoreOpt where       -- class C: FLAT (Muon, Shampoo, SOAP-core). ΔW = A R(P,Q) Bᵀ/n
  K : ℕ → ℕ                                           -- rank of the history after t steps (≤ (t+1)·B·|slots|)
  core : (t : ℕ) → Mat (K t) (K t) → Mat (K t) (K t) → Mat (K t) (K t)    -- P = AᵀA/n, Q = BᵀB/n (moment matrices)
  exact : ∀ A B, update (A Bᵀ-history) = A (core P Q) Bᵀ / n              -- obligation 1 (`Muon/Core.lean:1-14` orthogonalise_core)
  pl_on : Region → PseudoLipschitz (core t) on the region                -- obligation 2 (clipped normaliser: `lip_nzClip`)
inductive OptSpec | entry (e : EntryOpt) | core (c : CoreOpt) | decay (λ) (o : OptSpec) | clip (τ) (o : OptSpec)
```

Obligation table against `calculus.py`'s transforms (the Lean side never reads Python; the table is the correspondence
the claims layer would check):

| transform (`calculus.py`) | class | what the instance discharges | status |
|---|---|---|---|
| SGD, heavy-ball momentum (`Identity`, `Momentum`; `linear = True`, `calculus.py:1084`) | E, `upd` linear | PL degree 1; unbounded, so the bounded-update shortcuts in `Uf_bound` are not used | the SGD directories exist; no entry-wise proof |
| Adam, AdamW (`Elementwise`, `second_moment_sized`) | E | `adS` bounded, Lipschitz for β₂ ∈ (0,1), ε > 0 (`Adam/AdamMap.lean:1-9`); decay = `decay λ` wrapper (affine, `TrainedStack/AdamW.lean:1-8`) | proved (AdamNet) |
| sign, Lion, Adam at ε = 0 | E with `atomless` | map is Lipschitz off {history = 0} (or {ema = 0}); needs: law of the entry history has no atom at the null set | `Adam/Eps0Sign*` (1.4k), `Eps0*`; per instance (§7.5) |
| Adafactor, Adam-mini (row/column second moments) | E extended: denominators are order-1 registers (row averages of g²) | `RowStat` registers; CONJECTURE: still `KernPL` after the ε-damping |
| clipping, global-norm clip (`Wrapper`, `clip_premise`) | `clip τ o` | scalar c_t = min(1, τ/‖g‖_F) with ‖g‖_F² a Gram trace = a moment; Lipschitz after κ-clip | `ClipMom` (2.3k) partial |
| Muon (`Orthogonal`) | C | `exact`, `pl_on` (Newton–Schulz fixed `ks`: polynomial; Frobenius normaliser clipped at κ) | proved per instance in `Programs/Muon`, `MuonBatch` |
| Shampoo (`Kronecker`), SOAP (`Rotated`) | C (core = matrix function of Grams) | `core` smooth at ε > 0; exact fractional powers at singular Grams: §7.1 | none |
| Sphere / Stiefel manifolds (`Manifold`) | `proj` wrapper | retraction after the step; not a program on Gaussian rows without an invariance argument | none; out |

Muon is NOT entrywise (PROVED, `Muon/Defs.lean:14-22`): for B inputs the Nesterov history is `A C Bᵀ/(n√n)` with
A = [δ_0..δ_w], B = [x_0..x_w]; Newton–Schulz and the Frobenius normaliser preserve the form `A R Bᵀ`, R a polynomial in
the K×K moment matrices (`Muon/Core.lean:1-14`); hence Muon is a *moment-coefficient* program (NETSOR⊤+, `xM`), not an
outer program: `W_t x/√n = W_0 x/√n − λ Σ_(w<t) Σ_(s,r≤w) R_w[s,r] ⟨x_r, x⟩ δ_s` (`Muon/Defs.lean:24-31`). That is the
reason `OptSpec` has two constructors: class E enters through outer registers, class C through scalar coefficients, and
both land in `Sys`. What class C needs beyond PL: the clip κ (executed `1/(√τ+ε0)` is not Lipschitz at τ = 0,
`Muon/Limit.lean:1-9`) and the event {all τ̂_w ≥ κ} of probability → 1 when τ*_w > κ (limit statement about
`LimitData`, an (L) check).

## 3. The template theorems (one per skeleton step, proved once over the interface)

```lean
variable (net : Net Tag Mat Vec) (T : ℕ)
-- T0 compile: Unroll
def Net.unroll (T) : Sys                                    -- Train(opt, T, net) as a program
theorem exec_eq (hwf : net.WF) : ∀ n Ws t ≤ T, net.exRun T Ws t  = rowsOf (net.unroll T) n Ws t       -- exact, every n
-- T1 regularity calculus
theorem reg_of_net : net.Reg → Regular (net.kclass) (net.unroll T)                                     -- syntactic
-- T2 master (R1/R2/R3)
theorem limit_rows  : Regular c (net.unroll T) → KinkFree? → ∀ q ∈ Reg-RE, avg_limit ...               -- AdamNet.avg_limit shape
-- T3 readouts
theorem mom_limit, own_limit, vown_limit                                                                -- AdamNet Limit.lean:64-139
-- T4 rate
theorem rate_net (hpiv : PivotOK lam ...) : ∀ n ε, P(|X_n − X*| ≥ ε) ≤ A/(nε²) + B/n   with (A,B) = rc net T lam
-- T5 scale (rule model)
theorem scale_sound (g : RGraph) (ρ : Realisation g) (hgain : OptGains ρ) : ∀ node, Upper (q ρ node) (exp g node)
-- T6 depth / batch / duration functors: Net → Net (syntactic), no new analysis
def Net.slots (B) ; def Net.repeat (L) ; def Net.scaleLr
-- T7 autodiff
def Net.autodiff (fwd : Net) (loss : …) : Net            -- derives bwd instructions + grad Outer
theorem autodiff_exact : net.eval-gradient = torch-autograd-gradient (per RE constructor VJP lemma)
```

For each: hypotheses and what is derived.

**T0 `exec_eq` (compile).** Hypothesis: `net.WF`. Content: after t steps the executed matrix acts as
W_0 x/√n + (entry-class: order-1 register; core-class: moment-coefficient terms). Per `OptSpec` constructor one
*expansion lemma* (entry: `W_t = W_0 + η/√n Σ_s upd(...)` as a register, QUOTED shape `AdamBatch/Defs.lean:12-20`;
core: `orthogonalise_core`). Proved once: `exec_eq` by induction on t, per RE constructor one `eval` clause
(today `AdamNet/ExecEq.lean` 174 + `Exec.lean` 378 + `Prog.lean` 382). Instance cost today: `Transformer/ExecEq+ExecFwd+
ExecBwd` = 848 lines, because the executed transformer `Transformer/Net.lean` (296) is written by hand and proved equal
to its `Net`. CONJECTURE: with `Net.eval` as the *definition* of the executed model, the remaining obligation is
per-constructor agreement with `Ops.*` (the `primcheck` differential tests already do this per op, CLAUDE.md "Lean
differential"), and the frontend's graph-equals-model check ties the traced module to the `Net`.

**T1 regularity.** `Net.Reg` syntactic ⟹ `Regular`. Proved once by recursion on `RE` (AdamNet `genPL_reR`,
`Reg.adS_pl`: `AdamNet/RowCalc.lean:58-62`). Instance: nothing (decide).

**T2 limit (the master step).** Statement: if `Regular c S`, `WF`, and for route R2 `KinkFree S`, then every
degree-1 pseudo-Lipschitz average of regular row expressions of the executed network converges in probability to
its expectation under `LimitData`. Proved once from `master_xO` (R1), the new `master_xO_pw` (R2), `frozen_close` (R3).
Derived per instance: nothing except `KinkFree` and the clip event (hypotheses about `LimitData`, §7).
Deletes the chain `Consistent, Exist, OuterRec, IdealPL, IdealPW, IdealProg, RowPW, CloseBase, CloseInd, LimOut, Limit`
(§6).

**T3 readouts.** `mom_limit`, `avg_limit`, `own_limit` (the update's own mean square, the quantity the engine's
maximal-update desideratum reads) are already generic over `Net` (`AdamNet/Limit.lean:64-139`); they become
generic over `OptSpec` once `ownLim` is part of each class (entry: `oQL`; core: `core·Gram`).

**T4 rate.** `netsor_master_rate` (`RatesGeneral/Master.lean`) is generic over `Sys`; the instance supplies
`PhiReg` constants and `PivotOK lam`. `PhiReg` for the T-step MLP is hand-derived in `RatesGeneral/TrainPL.lean:1-5`
(recursions `tH1, tH2, tV, tD2`). Proved once: `rc : RE → QC → QC` computing the regularity constants by recursion on
syntax, with `PhiReg (eval e) (rc e)` (each constructor: `RegQ.lean`, `RowReg.lean` are the pieces). `PivotOK lam` is
a hypothesis on `LimitData` (U); it is also *computable* at a witness (L) (§7.6). Hypothesis list is that of
`netsor_master_rate` (`claims/rates_general.py:_HYP`): regularity, pivots ≥ lam, bounded limit parameters.

**T5 scale.** §4.6.

**T6 functors.** `Net.slots B`, `Net.repeat L`, `Net.scaleLr c` are syntactic. `scaleLr` already exists
(`AdamNet/Limit.lean:25-48`: "a statement about `net.scaleLr 1` holds for `net`", used to get continuity in the lr
scale). `slots B` replaces each batch-instance of tags (t,b) by B copies and the loss gradient by the batch mean
(`AdamBatch/Defs.lean:14-30` is the hand-expanded form).

**T7 autodiff.** Per `RE` constructor one VJP lemma: for `lip g e`: ∂ = g'(e) ⊙ ∂e (needs `g'` as a regular function:
`bmul`); `sum`: fan-out; `scl σ ms e`: σ' terms through moments; `mom`: outer products. Today this is re-proved
as `Grad.lean` in `BatchLimit` 157, `AttentionLimit` 348, `AttentionHeads` 328, `ResidualLimit` 199, `PreNormLimit` 241,
`MuonBatch` 54, `AdamBatch` 45, plus `NormLimit/NetGrad*`: ≈ 1.4k+, each checking "the executed backward map is the
gradient" for one network. Lowest-certainty piece (CONJECTURE): writing backward rows as `RE` requires the
transposed-use `bwd` instruction to exist for every forward `fwd` (true for matrix uses; for `lip` and `scl` the
backward row is built from stored forward rows, which `RE.row` reads at the same step).

## 4. Limit kinds as functors / derived statements

Every kind has the shape `net ↦ (net.unroll T) ↦ LimitData ↦ statement`, with the statement a theorem about `LimitData`
(computable) once T2 has transferred it to the executed network. Instances differ only in the middle map.

| kind | functor on `Net` | single theorem | hypotheses | derived per instance |
|---|---|---|---|---|
| 4.1 init | `unroll 0` | T2 with no events (NETSOR⊤ master, no rank) | WF, Reg | `LimitData` (Cholesky recursion `limStage`, `Programs/Defs.lean:93-105`); closed forms are *evaluations* of it |
| 4.2 trained | `unroll T` | T2 (R1/R2/R3) | WF, Reg, KinkFree / τ*>κ | `LimitData` at T; trained-quantity limits via T3 |
| 4.3 batch | `slots B` | T2 on `slots B net` | same + (PW: KinkFree for each slot) | B fixed: nothing. B→∞ with lr scaling (SDE): a limit of `LimitData(B)`, §4.5 |
| 4.4 depth | `repeat L` (blocks), width first | T2 for each L, then analysis of the L-family of `LimitData` | none beyond T2 | depth laws are theorems about the recursion `LimitData(L)` (`ResidualLimit`, `PreNormLimit`: "statements about depth are about the LIMIT's dependence on L", `claims/residual_limit.py:14-16`); stack bounds via the SubStack interface |
| 4.5 duration / SDE | `unroll T`, T→∞ or lr scale | (L) per T; (U) as T→∞ | contraction / uniform-in-time hypotheses | not a width calculus; `UniformInTime` (5.2k), `AdamSde*` (4.9k) stay |
| 4.6 scale (rule model) | `Realise : RGraph → Inst` | `scale_sound` | per-primitive realisation lemmas, op-norm event, optimizer gains | the event probability and witnesses |
| 4.7 finite-width rate | `unroll T` | T4 | PhiReg (derived), PivotOK (U) | `lam`, witness constants |

### 4.6 The scale kind in detail (TrainedAttention, TrainedStack, TrainedDeep, TrainedRules)

These directories do not prove limits. They prove that the engine's exponents upper-bound the quantities of a trained
realisation along a ray in the axes (`claims/trained_attention.py` semantics: "`Upper` means q(N) ≤ C N^(2 val e) for
all N ≥ 1 along a ray"), deterministically on the operator-norm event of the init matrices, with Gaussian witnesses
for non-vacuity (`TrainedAttention.lean:1-24`). The skeleton there:

1. generic graph soundness `graph_sound`/`evaluate_sound` over `NodeHyp` (`RuleCheck/Graph.lean`, `SweepHyp.lean:19`);
2. per-architecture realisation `Inst` (`TrainedAttention/Net.lean`, 147; the MLP's in `TrainedRules`), whose per-op
   bounds "in the shape of the rule model's per-op claims" (`TrainedAttention/Local.lean:1-6`) are the `NodeHyp`s;
3. the optimizer enters only through gains: Adam: entries bounded (`adamMat_entries`, `TrainedStack/AdamW.lean`),
   Muon: operator norm ≤ 1.21 (`TrainedStack/Muon.lean:1-9`), so the stack theorems are shared;
4. depth by the sublayer-stack Gronwall interface (`TrainedStack/SubStack.lean:1-8`), shared by attention and MLP.

The calculus: `RealPrim p` = for each primitive p in `Rules` one deterministic lemma "if the inputs' base mean
squares and channel changes are bounded by q_in then the realised op's are bounded by the rule's output given that p's
operator-norm or entry-bound premise" (this is `Local*.lean` per architecture, proved once per primitive instead of
once per block). Then `scale_sound` is `evaluate_sound` with `q := realised quantities`. Instance: an `RGraph` (data
that already exists: `Rules.Attn.ops`, `Rules.AttnHd.ops`) and `Scales` hypotheses. The Gaussian witness and event
probability (`Gauss*`, ≈ 3.4k lines in `TrainedAttention`) are *not* absorbed: the op-norm event probability is
generic (Gaussian matrix norm, `Stability/OpNorm.lean`), but the lower-event / non-vacuity proofs are per architecture
(§7.7).

## 5. Proved once vs instance; line estimates

Analogues are existing files of the stated sizes; ranges reflect that Lean proof sizes vary ±40% on re-proof.

| piece | content | analogue (lines) | est. lines once | per instance |
|---|---|---|---|---|
| A `OptSpec` refactor of `AdamNet` | optimizer field, `EntryOpt`/`CoreOpt`/wrappers, ownLim per class | `AdamNet/Defs` 454, `RowCalc` 386, `Consistent` 399 (replaced by R1) | 1.2–2k | Adam 0; SGD ≈ 150; momentum 100; sign/Lion reuse `Eps0Sign*` + atomless proof |
| B R1 wiring | `net.unroll` → `master_xO`, readouts | `AdamNet/Limit` 158, `Outer/Embed` 190 | 0.8–1.5k | 0 |
| C PW route `master_xO_pw` + `pw` constructor | `rows_close` for outer programs, `rowClose_heav` | `AdamBatch/RowPW` 295, `IdealPW` 201, `CloseInd` 276, `Adam/RowPW` 243 | 1.5–2.5k | KinkFree (§7.3) |
| D `CoreOpt` generic (Muon, Shampoo family) | exact core, clip, event τ>κ, moment program | `Muon/{Core 117, Exec 328, Limit 295, PL 228, Stab 129, Final 274}` + `MuonBatch/{Exec*, Layout 286, Limit 313, PL 139, Stab 138}` ≈ 3.2k | 3–4.5k | core for Muon 0 (it is the NS polynomial); Shampoo: matrix-function core ≈ 500 |
| E autodiff + `eval`↔`Ops` | VJP per constructor, forward semantics | `Grad` files ≈ 1.4k, `Transformer/Exec*` 848 | 2–3k | 0 |
| F rate calculus `rc` + generic regularity | constants by recursion | `RatesGeneral/{TrainPL 218, Reg 298, RegQ ?, RowReg 326}` | 1.5–2.5k | `lam` witness |
| G scale: `RealPrim` for ≈ 12 primitives + `scale_sound` | realised local bounds, chain | `TrainedAttention/{Local*, Claims1-6, Quant*, Upk, ModelHd*}` ≈ 4.5k, `TrainedRules` 5.5k | 4–6k | `Scales`, graph; witness (§7.7) |
| total new | | | ≈ 15–22k | ≈ 0.3–0.6k + (U) lemmas |

Deletions (QUOTED sizes; ESTIMATE of what a file-by-file mapping removes):

| directory | now | template part removed | remains |
|---|---|---|---|
| `Programs/Adam` | 6055 | ≈ 3.3k (all but `Pivots 418, FrzNull 458, Traj 206, Eps0* ≈ 1.4k`) | N-mass |
| `AdamBatch` | 7286 | 3335 | ≈ 3.9k N-mass (Ridge, Dedup, Diag, Gram, Sep, FwdRel, Relu*) |
| `NormAdam` | 5335 | ≈ 3k | norm-specific, Relu*, Pivots 645 |
| `AttentionAdam` | 4838 | ≈ 3.5k | |
| `AdamNet` | 6679 | `Consistent 399`, parts of `ContClose 574`, `Close 171`, `Ideal 167` ≈ 1.3k (moved, not lost) | generic core |
| `Programs/Muon`+`MuonBatch` | 8510 | ≈ 5k | pivots/tau-positivity ≈ 3k |
| SGD: `BatchLimit, NormLimit, ResidualLimit, PreNormLimit, AttentionLimit, AttentionHeads` | 27.9k | `Net/Grad/Layout/Exec/Inv/Idx/Prog/Forms` ≈ 12–14k | closed-form limit analyses, ReLU parts, init symmetry |
| `TrainedAttention/Stack/Deep/Rules` | 28.5k | `Local*/Claims*/Quant*/Net` per-architecture ≈ 12–16k | `Gauss*`, `Witness*`, Gronwall |
| rates `RatesGeneral/Train*`, `MlpT*` | ≈ 2.6k | ≈ 2k | |

Total removed ≈ 45–55k lines of the 61k + 28k = 89k (≈ 50–60%); the non-collapsing 40%: pivot/no-atom (U) lemmas,
witnesses, depth/time analyses. Counts are from file-name classification, not from a dependency analysis; a
`tools/lean_import_graph.py --changed` pass per target would sharpen them.

## 6. Three headlines as instances

### 6.1 AdamBatch family: `adam_pw_avg_limit`, `adam_pw_net_avg_limit` (`AdamBatch/Limit.lean:1-30`)

*Today:* 209-line `Limit` over 3335 lines of template + ≈ 3.9k of N-lemmas. Statement: for a consistent pair (Fstar,
Gstar), act, ℓ'_b Lipschitz, act' a Lipschitz piecewise expression `e`, no atom of `e` along the limit
pre-activations (`KinkFree`), every degree-1 PL average of the executed trained rows converges to its limit.

*As an instance:* `net := mlpNet d B act dact dl` with tags {h1 t b, x1 t b, fI t b, h2 t b, oI t b, bI t b, δh2 t b},
Mat = {W}, Vec = {U cols, v}; `dact` enters as `pw e (row h1) (row ...)`; Adam on each group (`OptSpec.entry adam`),
batch mean via `slots B`. The statement is the instance of

```lean
theorem Net.avg_limit_pw (hreg : net.RegPW) (hwf : net.WF) (hk : net.KinkFree T) {D} (sel : Fin D → RE × ℕ)
    (hsel : ∀ d, (sel d).1.RegPW ∧ (sel d).2 ≤ T) {f L} (hf : PseudoLipschitz f L 1) :
    ToConst (fun n Ws => (∑ i, f fun d => net.reW (net.exRun T Ws (sel d).2).W … (sel d).1 i) / n)
            (∫ ξ, f (fun d => net.reR (limit rows ξ) … ) ∂ stdPi K)
```
(= `AdamNet.avg_limit` with `RegPW`/`KinkFree`; `AdamNet/Limit.lean:89-100` is the exact shape).

*Hypotheses discharged by the instance:* `RegPW`, `WF` (decide); the consistent pair is *not* a hypothesis any more
(R1/R2 define the limit by recursion, `Outer/Limit.lean:1-9`). `KinkFree`: the relu theorem `ReluNull` (158) + `ReluPiv`
(656) + `ReluLimit` (117): generic part is "pre-activation = (nonzero pivot)·ξ_j + (earlier terms) ⟹ no atom"
(`NonSmooth/NoAtom.lean:1-15`, `zG_noAtom`), which is a *generic* lemma; what remains instance-level is "the pivot is
nonzero" (hypothesis `ReluDisj`, "disjoint supports are a proof device of unknown necessity", `ReluNull.lean:14`).

*Deleted:* `Defs, Net, Exec, Layout, Congr, Grad, CloseBase, CloseInd, Consistent, Exist, IdealPL, IdealPW, IdealProg,
LimOut, Limit, OuterDefs, RowPW` (3335 lines) plus the same twelve in `Programs/Adam` and `NormAdam`'s template part.
Kept: `Pivots, PivotGen, Relu*, Ridge, Dedup, Diag, Gram, Sep, FwdRel, Cancel, Weighted` (≈ 3.9k), now stated against
`LimitData` of the `Net`.

*Risk:* `master_xO_pw` (CONJECTURE). If it fails, the fallback is to prove the `rows_close` induction once for `Net`
(that is what `AdamNet.CQ_reR` does for PL) and add the `pw` constructor there; the deletion list is the same, only
the new-proof size grows by ≈ 1k.

### 6.2 TrainedAttention family: `rule_model_attn_hd_adam_trained` (`TrainedAttention.lean:34-39`)

*Today:* `attnHd_adam_trained hr S R hH` yields `M0 M1` with the per-quantity `Upper` bounds, from `Rules.TrainedAttn`
(8038 lines: `Net` realisation, `Local*` per-op bounds, `Claims1-6` per-op claims for `qAll`, `Quant*`, `ModelHd*`
= soundness of the head_dim-growing block, `Final`, then `Gauss*` witness).

*As an instance:* `g := Rules.AttnHd.ops` (data); realisation `ρ : Realisation g` is `Inst V H D T` *derived* from `g`
(tokens, embed, ln, W_q, W_k, W_v, scores, softmax, attention, W_o, residual, ln_f, unembed are exactly the primitives of
`Rules`); `OptGains ρ` from `EntryOpt.bounded` (Adam: entries ≤ adamCSMax), i.e. `adamMat_entries` generalised.
Theorem: `scale_sound g ρ hgain : ∀ node, Upper (q ρ node) (exp g node)`; the claim is `evaluate_sound` applied to it,
with `AttnHd.evaluates` (QUOTED `TrainedAttention.lean:35-38`).

*Hypotheses discharged:* `Scales` (parameter exponents: `claims1:Scales`, instance data), operator-norm event
(generic), `hH` (bounded heads, head conditions derived). *Deleted:* `Net, Det (shared by RealPrim), Local*, Claims1-6,
Quant*, Upk, ModelHd*` ≈ 4.5k. *Kept:* `Gauss*`/`Witness*`/`Concentration` (3.4k): chi-square lower tail, non-vacuity.

*Obstruction exposed by this instance:* attention over T positions is only bounded (`O(1/T)` common part,
`TrainedAttention.lean:21-23`), not given a limit: the growing axis (§7.2).

### 6.3 Rate headline: `netsor_mlp_t_steps_rate` (`RatesGeneral/Train.lean:1-5`, `RatesGeneral.lean:21-23`)

*Today:* `t_steps_rate_of_reg` takes explicit regularity families `cφ cψ` (`PhiReg` of `tPhi, tPsi`), pivot hypothesis
`hpiv : ∀ u < tK T, PivotOK lam …`, and returns `P(|f_t − f*_t| ≥ ε) ≤ R.A/(nε²) + R.B/n` with `R = rMom … (thBd …)`.
Regularity constants come from hand recursions (`TrainPL` 218) and a witness (`TrainWitness` 136 +
`TrainWitnessRows` 609); the program itself and its exactness are `MlpT*` (1.55k).

*As an instance:* `rate_net net T lam hpiv`, with `(A, B) = rc net T lam` computed by recursion on the `RE` syntax (T4);
the MLP gives `tH1…tD2` as the recursion's values (CONJECTURE: equal as numbers, since both are the same
`PhiReg` composition; the existing proof only needs `≤`).

*Hypotheses discharged:* `Net.Reg` (decide), `Θ`-bound `thBd` (generic, `netsor_limit_param_bound`). Left: `hpiv`
(PivotOK): not derivable by computation uniformly. At the witness (a given net, T, lam) it *is* decidable by
evaluating `LimitData` pivots (the T = 1, y = η = 1 witness: `rates_general.py` note that constants reach 10^(6.4e7)).

*Deleted:* `TrainPL, TrainWitness*, Train` ≈ 1.05k, `MlpTExec`-type exactness (covered by T0) ≈ 0.5k–1.4k. The generic
`RatesGeneral` (5.5k) stays and the AS/rate-ideal forms of `OuterRate` (3.4k) become the R1 rate route
(`OuterRate` states rates for outer programs: CONJECTURE that its `Master.lean` covers `xO` of Adam; not read).

## 7. Genuine obstructions (different mathematics, not different instances)

**7.1 Nondegeneracy and separation (the 23k "N-mass"): (U) about inputs.** Pivot ≠ 0 of every use is an assertion
about the Gram of the *limit* rows. For the PL route the master theorem needs no pivots (R1, R2 are "no rank or pivot
hypothesis"); pivots are used to (a) prove KinkFree for relu, (b) prove claims that the trained limit differs from the
lazy one. The proofs are genuinely different per input family: ridge separation by `tanh'` asymptotics
(`AdamBatch/Ridge.lean:1-12`), antipodal/duplicate dedup (`Dedup.lean:1-10`, an exact identity between batches),
diagonal inputs (`Diag.lean`), signed-label cancellation killing a pivot (`Cancel.lean:1-12`, a *refutation*:
the premise is false for some inputs). No functor derives these; they stay as lemmas about `LimitData`, with
`LimitData` a computable object so that each can be *checked at constants* (L).
Computation decides (L): "pivot_k(c0) ≠ 0 at T ≤ 3 for the user's batch" (`results/research/compute_not_prove`:
"Computation decides only (L)"). It does not decide (U): the Chebyshev witness shows a quantity nonzero for k ≤ 3 and
zero at k = 4. So the calculus' hypothesis `KinkFree`/`PivotOK` has the type `Decided (L) ⊕ Proved (U)` and the
theorem consumes either; the claims layer says which.

**7.2 Growing axes: softmax over T→∞ keys, head_dim → ∞, experts.** The programs here average over the width index
`i ∈ [n]`. A sum over a growing axis of the same order is another width: `Blocks/` (22k) embeds block programs with
several dimension classes into square NETSOR⊤+ (`Blocks.lean:1-12`, "D² square instructions per block instruction"),
so *linear* growing axes are an instance of a functor `Embed` proved once there. Softmax over a growing axis is not:
the attention weights `exp(s_ij)/Σ_j exp(s_ij)` average over j with s_ij = ⟨q_i,k_j⟩/√d a function of two rows, an
outer register of order 1 with an *exponential* kernel (not PL; growth e^{|s|}) and a normaliser that is itself a
sum over the axis. `TrainedAttention` gets only `Upper` bounds (`heads_concentration`, `O(1/T)` for the common part).
New mathematics: concentration of the score law plus moment growth control for `exp`. No instance route.

**7.3 ReLU null sets (R2).** `KinkFree` is a measure statement about the limit rows. The generic fact: a coordinate
affine in a fresh Gaussian coordinate with slope = pivot ≠ 0 has an atomless law (`zG_noAtom`). Needed instance
data: the pivot of the *specific* use is nonzero (7.1), and for momentum (`AdamRelu/NullMom`, `FrzNull` 458,
`Traj` 206) the preactivation's dependence on the fresh coordinate passes through Adam's trajectory, handled by a
frozen-history analytic-function argument (`AdamBatch/ReluNull.lean:6-14`: "identity theorem for analytic functions,
or strict monotonicity"). That is Adam-specific mathematics (the history map is real-analytic on the trajectory) and
does not transfer to Lion (piecewise).

**7.4 Muon's polar map.** Fixed-`ks` Newton–Schulz is a polynomial core, so class C covers it. The exact polar map
(ks→∞) or Shampoo's `G (GᵀG)^{-1/2}` is Lipschitz only on the set where the Gram has smallest eigenvalue ≥ δ > 0;
the limit Gram's positivity is a pivot-type (U) hypothesis, and the clip/event argument of `Muon/Limit.lean:1-9` must be
repeated with δ in place of κ. Rank cap: for B inputs and T steps K(t) ≤ (t+1)B, so the K×K core grows with T and B but
is a fixed-size object per instance (`MuonBatch/RankCap.lean:1-6`). Beyond rank K: the exact direction depends on the
whole singular spectrum of a width-n matrix: no moment program.

**7.5 Sign and ε = 0.** `upd` discontinuous at {history = 0}. Needs: the law of the entry's gradient history, under the
limit, has no atom at the null set. For Adam first step `g/(|g|+ε)`→ sign as ε→0: `Eps0Sign*` (1.4k) prove limits as
ε_norm → 0 through clipped programs, instance-by-instance.

**7.6 Rates: which probabilistic inequality.** `netsor_master_rate` runs on exact Gaussian resampling plus an LLN with
tail constants (`lln_rate_cover`, `RatesGeneral/Master.lean:14-30`) and has the form A/(n t²)+B/n with **no
mean-square claim** because empirical parameters contain inverse empirical pivots with no finite-n moment
(`claims/rates_general.py:_FORM`). Gaussian concentration (Poincaré: `Poincare/Concentration.lean`) is what Lipschitz
(not PL of degree > 1) functionals admit; degree-p PL growth needs the moment form (`RatesGeneral/Tail.lean`); the
Stein-type step enters in the feedback/NG-regime (`OuterNG`, `Stein.lean`: not read in detail; CONJECTURE that the two
are not interchangeable: Poincaré controls variance of a given functional, Stein/resampling controls conditioning on
earlier rows). Non-Gaussian weights need Lindeberg (`Programs/Univ/Lindeberg`), outside the single master.
`rc` is only a *closed-form recursion*; its constants are astronomically loose (10^(6.4e7)): the calculus gives the
exponent, not a usable width.

**7.7 Witnesses (non-vacuity) and lower events.** The upper-bound theorems (§4.6) are vacuous if no realisation
satisfies the hypotheses. `Gauss*`/`Witness*` (3.4k in `TrainedAttention`, similar in `TrainedDeep`) prove positive
probability of the lower-bound event (chi-square tail, non-cancellation of the residual sum). These are per
architecture and per-quantity: a lower bound needs a *specific* non-cancellation, the opposite of the
per-primitive upper bounds. A generic `Lower` calculus exists for the rule model (`RuleCheck/Lower.lean:397`
`evaluate_sound_lower`) but its realisation side is again hand-written (`ConcreteAttn`).

**7.8 Depth.** For fixed L the width limit is T2. Uniformity in L is not a corollary: the master constants are
"geometric in depth" (`claims/rates.py`), and the joint width-depth limit and the α-dependent laws are analyses of the
`LimitData(L)` recursion (`DepthRay` 10.8k, `UniformInTime`). The calculus supplies the recursion as data; the
Gronwall-type closure (`TrainedStack/SubStack gronwall_ball`) is the only reusable proof, and it is already generic.

**7.9 Where the template itself is soft.** (a) Weight-decayed Adam (AdamW) is an affine wrapper, fine; but Adam with a
*moving* ε that scales with width and depth (the engine's gauge) must be absorbed into the μP gauge factors of
`OptSpec`, and `Net.Reg` demands ε > 0 at every instance, so `ε→0` (7.5) is a different theorem. (b) Non-iid initial
laws (zero-init readout, constant gains) are `vinit : Option ℝ` already; nGPT/sphere training is not an `OptSpec`
(manifold retraction), out. (c) Tied-embedding / unembedding with a *row-dependent* layout (token lookups) are
instances of `row` on one-hot input slots; a vocabulary growing with n is 7.2.

## 8. Order of work and the first checks (to falsify this design cheaply)

1. **E1 (days):** write `Adam MLP` as an `Outer` program and state `KernPL` for its kernels (`Programs/Adam/OuterDefs.lean`
   has `rowF, rowG, QF, QG` already "in the form of `Outer.outer_lln`"). If this fails, the R1 route is false and
   the design falls back to `AdamNet`-style closeness proofs (still one copy instead of four).
2. **E2:** state `master_xO_pw` and check that `FrozenClose.lean` + `NonSmooth/FrozenRowsPW.lean` suffice for it; if the
   `rowsLLN` for PW frozen programs requires moments (`xM`) rather than outer events, the deletion in 6.1 is halved.
3. **E3:** `OptSpec` as a field in `AdamNet` with Adam as the only inhabitant (pure refactor, no new mathematics);
   count lines changed, it measures piece A.
4. **E4:** `Net.eval` for `Transformer` plus a per-constructor agreement lemma with `Ops`; compare with
   `Transformer/ExecEq+Fwd+Bwd` 848.
5. **E5 (rule model):** state `RealPrim` for `linear` and `softmax` only; reprove `TrainedAttention/Local*` for them
   from it; line count decides piece G.

What can be wrong: (i) my reading that Adam events are `KernPL` with n-uniform constants; (ii) the exactness of
`Net.eval ↔ Ops`; (iii) whether `OuterRate`'s master matches `xO` of Adam; (iv) the `Scale` target's per-primitive
lemma shape (the rule model's channel decomposition may force architecture-level ordering of channels, which makes
`RealPrim` non-local). I read headers and statements of the files cited; I did not read the proof bodies of
`master_xO`, `OuterRate/*`, or `TrainedStack/*Sub`.
