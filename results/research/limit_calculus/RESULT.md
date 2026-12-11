# A limit calculus for the per-(architecture × optimizer × limit) proofs (2026-12-11, research)

**Inputs** (this directory):
- Census: `census_{programs,general,arch,optim,rules,rates}.md` (6 slices, Sonnet). `measure_dup.md` (textual
  duplication, Sonnet).
- Designs: `design_A.md` (bottom-up from the TP machinery) and `design_B.md` (top-down from the repeated proof
  templates). They were written independently (Sonnet).
- Adversaries: `adversary_A.md`, `adversary_B.md` (Sonnet; each saw only its own design).
- Prototypes: `proto_adambatch.md` and `proto_adammlp.md`. The Lean files are `formal/TensorEngine/Proofs/Proto/*.lean`.
- `referee.md` is the cold referee (Sonnet). It saw this file and the code, but neither the designs nor the adversaries.
- The lead (Opus) adjudicated. Master is c2b094b.

**Scope.** The per-case limit proofs, finite-width rates included. Several areas are out of scope, owned by sibling
efforts: the moment-claims layer (deliverable 4, dropped), time (steps, batch, β, ε, onset), assumptions, and axes
(shapes, roles).

**Labels.**
- **QUOTED** (path:line) is read in the code.
- **PROVED** means Lean-checked here, or an argument the lead checked.
- **CONJECTURE** covers every estimate not measured.
- **Line counts** are `wc -l` (comments included).
- **Class splits** are per file, from headers and headline statements. The census agents did not read every proof:
  ±10–15%.

## 0. Verdict

1. **Worth building, as a consolidation, not as new mathematics.** The calculus largely exists already, in pieces. The
   per-case directories simply do not route through it. Proved-once theorems already in the tree (QUOTED):
   - `AdamNet.Net.mom_limit`/`avg_limit` (`Proofs/AdamNet/Limit.lean:64,89`): Adam on *every* network of an IR.
   - `netsorGenM_master_frozen` (`Programs/Degenerate/Frozen.lean:214`).
   - `linprog_limit` (`AttentionLimit/LinProg.lean:234`).
   - `Outer.master_xO`, the NE⊗OR⊤ master with no rank, moment or orientation hypothesis (`Programs/Outer/MomBdd.lean:198`).
   - The `Mu` training functor (`TP4bLimits/Mu/Limit.lean:357`).
   - `block_master_*` (`Blocks/Block.lean:89`).
   - `used_once_init_rate` (`Rates/UsedOnceRate.lean:305`).
   - `NetsorCLT`.

   Only a few cases are instances of them:
   - Transformer of AdamNet.
   - The SGD residual, prenorm, norm and attention families, and MuonBatch, of the frozen master.
   - Blocks of the block master.

   AdamBatch, Programs/Adam, NormAdam and AttentionAdam re-prove the same Adam closeness induction (4 copies, about
   2–3.9k lines each, QUOTED headers "batch copy of Programs/Adam/Exist.lean" `AdamBatch/Exist.lean:1`).
2. **The prototype shows the instance route works.**
   - **What was proved (PROVED, Lean-checked, axioms only `propext`, `Classical.choice`, `Quot.sound`).** The AdamBatch
     output limit for the Lipschitz-act' headline, `Reg.adam_out_limit` (`AdamBatch/Limit.lean:191`), for the *same
     executed sequence* and the same sample space, now follows from `AdamNet.Net.mom_limit` in a 520-line instance file.
   - **Lines replaced.** About 3.2k AdamBatch-directory lines sit on the bespoke import closure.
   - **Gaps.** Two remain, both stated in §3:
     - The limit *constant* is written as the IR's `momR (mStar (Ostar))`, not as the bespoke `∫ v* act(h2*)`.
     - There is one extra hypothesis, `0 ≤ β₁ < 1`.
3. **What it buys: mostly a stop to growth, modestly a cut.**
   - Today a new architecture × Adam costs 5–7k lines (NormAdam 5.4k, AttentionAdam 4.9k, AdamBatch 7.5k).
   - Through the IR it costs about 0.1–0.3k once the generic bridges of §4 exist, and 0.5k today (the prototype).
   - Both adversaries recount the *deletions* at about 22–33k lines removable, against about 17–27k new, so the net
     shrink is about −5k to −30k (CONJECTURE). That is far from the designers' −73k. Most per-case files have
     importers outside their family (`adversary_A.md` break 4: 76k of the 98k "deletable" lines are reachable from kept
     files).
4. **It buys almost nothing for the shipped engine directly.** None of the architecture × optimizer × limit directories
   is read by the engine. Every one has 0 claims read and a "research" or "extra" bridge (QUOTED: census tables, from
   `docs/formalization_map.md`; e.g. `formalization_map.md:93` `Programs | 73603 | 0% … | research | 0 / 37 claims read`).
   The engine reads:
   - the primitive closed forms (class d);
   - `Core/`;
   - `Calculus`;
   - the rule model (`RuleCheck`);
   - solver certificates;
   - the `mlp_init_rate` chain (`min_width`);
   - `Fixpoint`, `Recurrence`, `DepthMix` and `SinkhornSensitivity`.

   Under "Formal work verifies the engine", the only engine-facing payoff is stage 1 of §5. That stage ties the
   rule-model *bound* families (TrainedAttention, Stack, Deep, Rules) to `RuleCheck`, which is engine-read through its
   differential test. Everything else serves TP research.
5. **The cross product is genuine in five places** (§6). In each, the cases need different mathematics:
   - non-smooth kernels (relu', sign, ε = 0);
   - non-entrywise optimizers (Muon's core, clipping);
   - nondegeneracy (pivots and no-atom, about 23k lines, the (U) part);
   - depth and time uniformity (second-stage statements about the limit recursion);
   - rates with explicit constants.

   A calculus parametrises these; it does not remove them.

## 1. Census

### 1.1 Totals (`Proofs/`, 587,724 lines, 2,595 files; the six slices sum exactly)

| class | lines | share | largest contributors |
|---|---:|---:|---|
| (a) general theory proved once | 148.6k | 25% | Programs 69.8k (master theorem family), general 25.7k (TP4bLimits/Mu, ProgramsAS/Modes, CLT, NetsorCLT), rates 25.1k (VardimReal/PL/Rate over `Spec`, RatesGeneral), rules 17.7k (RuleCheck LangSound, Blocks master), optim 7.2k (AdamNet, NetLaw) |
| (b) instance of an existing general theorem | 79.4k | 14% | arch 26.6k (Residual/PreNorm/Norm/AttentionLimit/Heads/Transformer), rules 17.7k (Blocks instances), Programs 13.1k (Muon, SGD MlpT), rates 8.7k, optim 8.5k (BatchLimit, MuonBatch, NetLaw adapters) |
| (c) per-case, no general theorem behind it | 148.7k | 25% | general 60.7k (TP4bLimits NT/Clip/Dichotomy 25k and TP4Class/Analytic 19.8k: MLP only), arch 33.7k (Trained* 23k, BlockDepthTwo 9.2k, Adam copies), rates 19.5k (DepthRay 13.1k, Rates/RatesPair), optim 15.9k (AdamBatch 6.6k, relu no-atom), rules 11.0k (LRT) |
| (d) moment identities / claims the engine reads | 54.9k | 9% | optim 24.1k, arch 14.5k, rates 8.3k (Sinkhorn, Recurrence), rules 4.3k |
| (e) solver, rule-check, certificate machinery | 89.1k | 15% | rules 77.5k (48.7k generated: Solver 31k, LRT certificates 16.5k), general 10.4k |
| (f) other (library, witnesses, glue) | 67.1k | 11% | spread evenly |

(a) is inflated by duplication. The master theorem is re-proved about 10 times, once per axis, each time as a new
top-level proof rather than a parameter. The axes are:
- nonlinearity class: `General`, `NonSmooth`, `Measurable`, `Univ`;
- rank: `NoRank`;
- convergence mode: `ProgramsAS`, `Rate`, `OuterRate`;
- entry law: `OuterNG`;
- syntax: `Transpose`, `Outer`, `BPLikePlus`.

About 6.2k lines of (a) are earlier stages that later files subsume (`census_programs.md` T3).

Support directories (72k): `Generated` 25.1k and `Axioms` 5.0k, both generated from claims. `AbsInt` 18.1k (no rule
computes from it). `Soundness` 13.3k (one MLP, one step: per case). `Rules` 4.8k and `Ops`/`OpsReal` 1.7k
(differential-tested). `Core` 4.2k (compiled into the engine).

### 1.2 (b) versus (c), checked against statements

Each row was checked against the statements, not the file names. QUOTED application sites are in the census files.

| family (lines) | class | why |
|---|---|---|
| ResidualLimit 3.0k, PreNormLimit 5.2k, NormLimit 3.0k | b | `netsorGenM_master_frozen` applied at `ResidualLimit/Limit.lean:44`, `PreNormLimit/Limit.lean:51`, `NormLimit/Limit.lean:38`; 2–3k lines of encoding plumbing per copy |
| AttentionLimit 5.9k, AttentionHeads 5.0k | b | `linprog_limit` at `AttentionLimit/Limit.lean:45`, `AttentionHeads/Limit.lean:49` |
| Transformer 4.2k | b | `AdamNet.Net.mom_limit/avg_limit/own_limit` at `Transformer/Limit.lean:77,122,223-236` |
| BatchLimit 6.3k, MuonBatch 4.9k, Programs/Muon 3.7k | b (+c) | `netsorGenM_master_frozen` at `BatchLimit/Limit.lean:42`, `MuonBatch/FrozenLimit.lean:87`, `Muon/Limit.lean:195`; c-part: relu no-atom (BatchLimit 3.6k), τ*>0 and clip (Muon 1.7k) |
| Blocks instances 12.6k | b | `block_master_free/stat/pw`, e.g. `Blocks/Train.lean:239`, `MoeTrain.lean:507` |
| **AdamBatch 7.5k, Programs/Adam 6.1k, NormAdam 5.5k, AttentionAdam 4.9k** | **c** | executed-vs-frozen-ideal closeness induction redone (`AdamBatch/Limit.lean:19-29` proof sketch); none imports AdamNet, `Outer.master_xO` or `Mu` although AdamNet's statement covers their smooth case (proved here, §3) |
| TrainedAttention 8.1k, TrainedStack 6.0k, TrainedDeep 9.2k, TrainedRules 5.7k | c | rule-model *upper bounds* on an operator-norm event along a width × depth ray (Gronwall); no TP theorem; `TrainedStack/CoreC.lean:1-5` re-proves TrainedDeep's core |
| BlockDepthTwo 9.7k | c | explicit two-step Gaussian moments; `GenXBridge.lean:1` "does not invoke a training-program limit theorem" |
| TP4bLimits NT/Clip/Dichotomy 25k, TP4Class/Analytic 19.8k | c | general in optimizer `Q` / parameterisation, fixed to the H-layer MLP; do not apply `Mu.architecture_mu_limit`; abc (SGD) and abcd (any Q) classifications of the same MLP prove the same questions twice (≈36k) |
| DepthRay 13.9k | c | per regime (α = 1, ½, nGPT, Adam); Gronwall / martingale / Euler→ODE redone per regime |
| Rates/RatesPair/VardimRate | c | five parallel rate frameworks (`census_rates.md`); `used_once_init_rate` instantiated once (`Rates/ResidualRate.lean:77`) |

### 1.3 What the shipped engine reads (from `used_by` and `docs/formalization_map.md`)

- **Engine-read.**
  - Primitive closed-form areas: StreamMix, Routing, Norm, Attention, AttentionScale, UpdateNorms, Dropout, Capture,
    RouteFlips, Elementwise, Precision, Updates, Schedules, GrownMap, Linear.
  - `Calculus` (17 of 18 claims).
  - `Proofs/Core` (the compiled core).
  - `RuleCheck`: about 69% rule-model credit, tied by a sampled differential test.
  - `TrainedRules` (30%).
  - `StepConstants` (10 of 11 claims).
  - Solver and `Coefficients` certificates.
  - The `Rates` MLP init chain (`min_width.py`).
  - `Fixpoint`, `DepthMix`, `Recurrence`, `SinkhornSensitivity`.
  - DepthRay's `depth_ray_sgd_exponents` (35 lines).
  - TP4Class's 5 certificate claims.
- **TP research only** (0 claims read; bridge "research", "extra" or "cited"):
  - every directory in §1.2 except the TrainedRules fraction;
  - Programs (0 of 37);
  - AdamNet, Mu, TP4bLimits, TPCor, CLT, UniformInTime.

  TrainedDeep and TrainedStack appear only as prose in `assumptions.py:989-995` (QUOTED, `census_arch.md`).
- The map's own headline (QUOTED `docs/formalization_map.md`): "single-source (claims the engine computes from,
  credited): 1% (2423 of 450765 lines)"; "rule model … 6% (25561 of 450765 lines)".

### 1.4 Duplication, measured (`measure_dup.md`)

- **Textual duplication is modest.** 8.1% of non-trivial lines have a strict normalised duplicate in another directory.
  12-gram overlap is 17.6% (upper bound).
- **Clusters:**
  - {AdamBatch, AdamRelu, NormAdam, Programs/Adam} (NormAdam 51% of 12-grams shared);
  - {TrainedDeep, TrainedStack};
  - {PreNormLimit, ResidualLimit} (`Limit` 0.63 line share);
  - {AttentionHeads, AttentionLimit};
  - {MuonBatch, Programs/Muon}.
- **Duplication is semantic more than textual.** Same-named files share only 30–55% of lines verbatim, because the case
  index (t ↦ (t, b)) changes every statement. That is exactly what an IR parameter absorbs.

## 2. The calculus (merge of A and B after both adversaries)

The designs agree on the architecture and differ on which existing object is the IR. A proposes `Mu`'s `Row` and
`Outer`. B proposes AdamNet's `Net`, made optimizer-parametric. The adjudication:
- **AdamNet's `Net` is the instance language.** It is the one the prototype and Transformer actually instantiate.
- **`Outer.master_xO` is the target master theorem.** It has no Consistent/Exist fixed point, and its limit object is
  defined by recursion.
- **`Mu` is not adopted.** Its limit object `Encoding.limit` has the identification with the printed recursion open
  (QUOTED `TP4bLimits/Mu/Limit.lean:356`). Its executed run is bridged to the shipped run only for one hidden matrix at
  B = 1 (`Mu/Adam.lean:200`; `adversary_A.md` break 1). Design A's "`shipped_adam_mu_limit` is a 10-line instance
  covering AdamBatch" is WEAKER (adversary A).

### 2.1 (i) Program class and composition

- **Instance language: `Net Tag Mat Vec`** (QUOTED `AdamNet/Defs.lean:54`).
  - A finite `Tag` set of instructions `Ins` (forward `fwd k e`, transposed, output) over row expressions `RE`.
  - `RE` constructors (`Defs.lean:72-80`): `row | vpar | cst | sum | scl σ (moments) | lip g | bmul g | vmul`.
  - Moments enter as scalar feedback.
  - Gradients are outer forms `mgrad`/`vgrad`.
- **Composition is a construction on `Tag` / `Numbering`.**
  - Blocks: a sum type of tags.
  - Residual: `sum`.
  - Depth L: an L-fold tag family, the `repeat L` functor (B §2.2).
  - Batch: `slots B`, a B-fold copy of the per-input tags, with batch-mean outer gradients. This is exactly the
    prototype's `Tag B` encoding.
  - Attention over a *fixed* number of positions: positions as tags, the scores as moments, softmax as a `scl` of a
    pseudo-Lipschitz map of moments. Transformer does this today.
  - Normalisers: `scl` with σ = (moment + ε)^(-1/2), pseudo-Lipschitz away from 0. ε = 0 needs the localisation X2 below.
- **Closure properties needed, each proved once:**
  1. Outer nonlinearities of any order (`master_xO`, exists).
  2. **X1: piecewise kernels with no atom on the limit law** (relu', gates). This needs a PW version of the `Outer`
     chain, about 3k lines (adversary B break 1; design A's 2.5k is low; CONJECTURE).
  3. **X2: kernels that are only locally pseudo-Lipschitz at the limit scalars** (normaliser at ε = 0, Muon's
     1/(√τ+ε0) at τ* > 0), about 0.8k. The argument holds with scalar coordinates tagged (adversary A break 3; PROVED
     in outline in `design_A.md` §2.3).
  4. **X4: sorts** (rectangular, heads, groups, experts) by the `Blocks/Embed` embedding, about 1.2k (CONJECTURE).
- **Not in the class:** softmax over a *growing* key axis, which is not pseudo-Lipschitz in the program's sense (§6).

### 2.2 (ii) Optimizers as program operations

**The functor.** `Train (opt) (T) : Net → Net` unrolls T steps. Each step appends forward, backward and update tags.
`opt` is a field (`OptSpec`) replacing AdamNet's hard-wired `adS`.

An optimizer supplies exactly two obligations (both designs agree):
- **O-exec.** The symbolic step equals the shipped executed step at every width (`calculus.Elementwise.execute`,
  `Ops.orthogonalise`). It is stated once per optimizer on the gradient array, not per model.
- **O-reg.** The update map lies in an admissible kernel class, uniformly over histories.

| `calculus.py` transform | class | O-reg | status |
|---|---|---|---|
| SGD, momentum (`Identity`) | E: linear in history | trivial | no IR proof exists (all SGD limits go through the frozen master per family); new, ≈0.3k |
| Adam, ε > 0 (`Elementwise` damped) | E | `adS` Lipschitz/bounded, oddness, zero-history, alignment facts | exists inside AdamNet (≈2.7k Adam-specific lines: Align, Parity, Zero, Cont, Own; `adversary_B.md` break 2); must be split out as the Adam `OptSpec` |
| sign, Lion, Adam ε → 0 (0-homogeneous) | E, needs X1/X2 off {m = 0} | the limit needs m* ≠ 0 a.s., and `atomless` fails for relu networks (δ_i x_j has an atom at 0; adversary B break 4) | obstruction (§6); `Programs/Adam/Eps0*` stays |
| Muon, Newton–Schulz (`Orthogonal`) | C: update = A·R(Gram)·Bᵀ / n, R polynomial in normalised Grams | polynomial core + X2 at τ* > 0 | exact core form QUOTED `Programs/Muon/Core.lean:1-14`; design A's equivariance proof needs full column rank and is wrong as written, the polynomial algebra is the right proof (adversary A break 3); generic class C ≈3–4.5k |
| clipping (global norm), weight decay, LARS/LAMB | scalar-register coefficient, `decay` | X2 for 1/‖·‖ | CONJECTURE; global clip is not entrywise (`TP4bLimits/Clip` 4.8k is separate today) |
| Shampoo, SOAP, exact polar, Stiefel / spectral-ball | non-polynomial matrix functions | need spectral gap or full-rank Grams | obstruction (§6) |

Realistic coverage after the build: SGD, momentum, Adam (ε > 0), Newton–Schulz Muon, decoupled decay. Clipping is a
CONJECTURE. The rest of `calculus.py` is outside.

### 2.3 (iii) Limit kinds

| kind | proved once | instance supplies | status |
|---|---|---|---|
| init limit | `master_xO` / `netsorGenM_master_frozen` (exist) | the `Net` | exists |
| trained limit, T steps, batch B fixed | `Net.mom_limit/avg_limit` generalised to `OptSpec` + X1 | `Net`, `OptSpec`, side premises | Adam/smooth exists; rest new |
| finite-width rate | rate-ideal form of the master (`Programs/Rate/Master.lean:208` `netsorGenM_master_I`, `nexort_deterministic`) | none | exists as a theorem; not instantiated by any per-case rate dir |
| explicit-constant rate | not a calculus target: the constants are about 10^(6.4e7) (RatesGeneral; no engine reader). The engine-read `Rates` MLP chain stays as is | — | — |
| SDE / large batch / small lr | **second stage**: a theorem about the *limit recursion* as a parameter varies (AdamSde, AdamSdeLimit) | the limit object, handed over by the calculus | out of scope (time calculus); interface only |
| depth L → ∞ (joint ray, α ∈ [½, 1]) | second stage: (U) about the limit recursion, not a corollary of the width limit | — | obstruction (§6) |
| rule-model bound (TrainedAttention/Stack/Deep/Rules) | **bound functor B**: per-primitive local bound lemmas, chained on the shared operator-norm event (`Stab.opNormBound_holds`), stated about `RuleCheck`'s model | per-primitive lemma | CONJECTURE ≈5k (4–8k); both designs propose it, neither verified it against `TrainedStack/Sub*` |

### 2.4 (iv) Proved once versus per instance

| piece | lines (CONJECTURE unless marked) |
|---|---|
| exists: AdamNet (6.7k), `Outer`+`OuterAS/NG/Rate` (≈19k), frozen master, `linprog_limit`, `Blocks/Embed` | 0 new |
| G1 re-index transport: `ToConst` along an injective re-indexing of the Gaussian arrays | ≈0.2–0.3k (MEASURED in the prototype: the "space bridge" is 235 lines, most of it generic) |
| G2 limit-object identification: AdamNet's `Ostar/mStar` ↔ the per-case `Fstar/Gstar` (and ↔ `Outer`'s recursion), by uniqueness of consistent outer pairs | 1.5–2.5k (finisher's estimate; no uniqueness lemma exists today) |
| G3 executed-network generation: `Net.exec` *is* the shipped run (gradients by a generic reverse-mode lemma) | ≈1k; replaces the per-case "run bridge" (175 lines in the prototype, 0.5–1.6k per family today) |
| G4 `OptSpec` split of AdamNet (Adam facts out, SGD/momentum/decay in) | 1–2k |
| X1 PW kernels, X2 local PL, X4 sorts | ≈3k + 0.8k + 1.2k |
| class C (Muon) | 3–4.5k |
| bound functor B | ≈5k (4–8k) |
| **total new** | **≈17–25k** |
| per new architecture (after G1–G3) | `Net` value + WF/Reg discharge: ≈0.1–0.15k (prototype: 85 + 32 lines) |
| per new optimizer | O-exec + O-reg: ≈0.3–0.5k (smooth E class); a new class is new mathematics |

## 3. Prototype (PROVED, Lean)

**File `Proofs/Proto/AdamBatchViaNet.lean` (520 lines).** The lead checked it with `lake env lean`: clean, no `sorry`,
`#print axioms` = [propext, Classical.choice, Quot.sound].

```lean
theorem adam_out_limit_via_net (hc : Reg c) (hβ₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    InProb.ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      ((net c).momR ((net c).mStar T ((net c).Ostar T)) t (.o ⟨b, hb⟩))
```

Proof: `toConst_transport … (AdamNet.Net.mom_limit (net_reg hc hβ₁) net_wf ht (.o ⟨b, hb⟩))`.

Comparison with `Programs.AdamBatch.Reg.adam_out_limit` (`AdamBatch/Limit.lean:191`):
- **Same:** the executed sequence (AdamBatch's own `run`, `init`, `netOut`), the sample space (`M := K c.B d T + 1`),
  and the hypotheses `Reg c`, t ≤ T, b < B.
- **Extra hypothesis:** `0 ≤ β₁ < 1`. It is carried by `AdamNet.Net.Reg` and used only in `stepReg_acfg`
  (`AdamNet/Zero.lean:66`). It can be dropped by weakening `StepReg` in AdamNet, not in the instance.
- **Limit value:** the IR's moment, not `∫ v* act(h2*)`. Identifying the two is G2 (§2.4). The finisher found no
  uniqueness lemma for consistent outer pairs to make it short.
- **Not covered:** the piecewise (relu) headline `adam_pw_out_limit`. It needs X1.

| part | lines | generic after the build? |
|---|---:|---|
| `Net` encoding (tags, `ins`, `mgrad`, `vgrad`, WF) | ≈85 | no: this *is* the instance |
| hypothesis discharge (`net_reg`, Lipschitz of ℓ′) | ≈32 | no |
| run bridge (executed batch-Adam step = IR step; 3 gradient equalities) | ≈175 | yes (G3) |
| space bridge (re-indexing ι, pushforward of the Gaussian law, `toConst_transport`) | ≈235 | yes (G1) |
| final theorem | ≈25 | — |

**Bespoke side.**
- **Direct count:** the `AdamBatch/` files on `AdamBatch/Limit.lean`'s import closure total about 3.2k lines.
- **Wider count:** 11.5k lines in all lie outside AdamNet's closure. That figure includes about 4.9k of
  `Programs/NonSmooth`, which serves the relu headline that the prototype does not cover.
- **Ratio for the Lipschitz headline:** 520 : ≈3,200 today. It drops to about 140 : 3,200 once G1 and G3 exist
  (measured parts plus CONJECTURE).

**Second file `Proto/AdamMlpViaNet.lean` (349 lines, batch-1 MLP, `adam_mlp_t_steps_limit`).**
- Checked clean, same axioms.
- **Partial:** the sample space is the IR's (3T+7 matrices, not 3T+5), with the same limit-value gap.
- Its bespoke closure has 8.7k lines outside AdamNet's.
- It confirms the encoding cost: about 25 lines of `Net` plus about 30 of discharge.

Representativeness: the census names the Adam closeness template the largest per-case (c) cluster in the
optimizer × architecture space (4 copies, about 22k lines with pivots). AdamBatch is its biggest copy.

## 4. Moment-claims layer

Dropped from this brief (a sibling effort owns it).

The census figure stands for them: `Claim(` count 1,351 + 15 `ConstClaim(`. Only about 150–300 of these are
closed-form moment identities (`census_rules.md`).

## 5. Staged build plan (engine value first, then TP research)

Sizes are CONJECTURE. "Deletes" means removable once the stage lands, after porting importers. Adversary A measured
the importers: 76k of the designers' 98k is imported from outside.

| # | stage | new Lean | deletes (Lean) | Python / tests | engine value |
|---|---|---|---|---|---|
| 1 | **Bound functor B on RuleCheck's model**: per-primitive local bounds + the shared op-norm event; restate `TrainedRules/Attention/Stack/Deep` headlines as instances whose statements are about `Rules.Protocol` | 4–8k | 4–8k of the 29k (witnesses ≈7k stay) | claims modules `trained_*` (≈3k lines) rewritten; tests unchanged (they check Python ↔ statement) | **yes**: moves the families from "research/cited" to the rule-model bridge (differential-tested) |
| 2 | **G1 + G3** (transport, executed-network generation) and route AdamBatch, Programs/Adam, NormAdam, AttentionAdam through AdamNet (smooth case) | 1–1.5k + 4 × 0.15k | ≈3.3k + 2.0k + 2.7k + 2.2k ≈ 10k of template; pivots/relu stay | `adam_batch`, `adam_limit`, `norm_adam`, `attention_adam` claims restated (statements only); no test deleted (the numeric limit tests check Python ↔ shipped run, which stays the Lean-model-vs-torch boundary) | none directly (0 claims read) |
| 3 | **G2** limit-object identification + **G4** `OptSpec` (SGD, momentum, decay) | 2.5–4.5k | ≈9k SGD encoding plumbing (`adversary_B.md` recount) | `batch_limit`, `residual/prenorm/norm_limit` claims restated | none |
| 4 | **X1, X2, X4** (PW, local PL, sorts) → relu headlines, ε = 0 norms, heads/GQA/MoE as instances | ≈5k | relu no-atom copies ≈6.9k (BatchLimit, TrainingNoAtom, AdamBatch, AdamRelu) partly | — | none |
| 5 | **class C** (Muon core) | 3–4.5k | Muon copies ≈3.4k | `muon_*` restated; `MUON_RANK_CAP` (read by `step_constants.py`) must keep its proof | none (rank cap is engine-read: keep) |
| 6 | **master-theorem consolidation**: one theorem parametric in (kernel class, rank, convergence ideal, entry law, syntax) | ≈4–6k | the ≈10 re-proofs: ≈15–25k, mostly in `Programs/` | none | none |
| — | not staged: depth rays, SDE/time, explicit-constant rates, TP4Class vs TP4bLimits dichotomy duplication (≈36k, MLP-only: a second-stage classification, not a limit instance) | | | | |

Totals for stages 2–6 (CONJECTURE): about 16–22k new against about 45–55k deletable. Net is about −25k to −35k,
dominated by stage 6 (master consolidation).

Without stage 6, net is about −5k to −15k, in line with both adversaries. The durable gain is the per-case cost:
- a new architecture: 5–7k → about 0.15k;
- a new optimizer in an existing class: a directory → about 0.4k.

"Proofs replace tests" deletes almost nothing here, for two reasons:
- These areas have no Python logic compiled from Lean.
- Their tests (`tests/test_claims_*`) check the Python↔shipped-torch boundary, which stays.

## 6. Obstructions (where the cross product is genuine)

1. **Nondegeneracy is (U), not (L).** About 23k lines are pivots, relu no-atom, Ridge/Dedup/Diag/Cancel, `TauPos` and
   witnesses. They are facts about the inputs and the limit law, not about programs.
   - The calculus emits them as side premises, e.g. "τ* > 0", "e has no atom on the limit pre-activations".
   - Computation decides (L) at given constants and shape. It does not decide uniformity over steps, width, batch or
     depth. QUOTED `origin/pro-answers:results/research/compute_not_prove/RESULT.md` §0: "Computation decides only (L)";
     the step-4 heavy-ball witness e₁..e₃ > 0, e₄ = 0; "the alternating stack is zero at even L".
   - The repo already holds sharpness witnesses:
     - Muon at ε0 = 0, τ*₀ = 0 has no limit (`claims/muon_limit.py`, `muon_eps0_degenerate_no_limit`).
     - Adam at ε = 0 has a two-point limit law (`claims/tp4b_mu.py`; `EpsZeroFrontier.lean:1283`
       `second_trained_not_in_probability`).
2. **Non-smooth kernels change the mathematics.**
   - Order-0 jumps (relu') need X1, a PW copy of the `Outer` chain, not a lemma.
   - Order ≥ 1 discontinuities (sign, Lion, Adam ε → 0) are not `RegularQ` (`EpsZeroFrontier.lean:720`
     `eps0_not_regularQ`). Their limits hold only a.s. or in law.
3. **Non-entrywise optimizers.**
   - Muon needs the core class C.
   - Exact polar, Shampoo and SOAP need a spectral gap (eigenvector discontinuity).
   - Global-norm clipping and Stiefel/spectral-ball retractions act on the full-rank W₀.
4. **Softmax over a growing axis.** No route closes it. The known limits fix the number of positions.
5. **Depth and time uniformity.**
   - DepthRay (13.9k), UniformInTime (7.7k) and BlockDepthTwo (9.7k) are second-stage statements about the limit
     recursion along a ray.
   - Their constants are towers (2^64 in UniformInTime).
   - The calculus can hand them the limit object; the analysis stays per regime (α = 1 versus α = ½ are different
     ODE/SDE arguments).
6. **Rates.** There are five frameworks; Poincaré versus Stein versus Borel concentration are different proofs.
   - A rate ideal parametrises the *mode*, not the concentration tool.
   - Non-Gaussian rates need Lindeberg.
   - The engine-read `Rates` MLP chain needs explicit constants, which the rate-ideal master does not give.
7. **Bound semantics.** Rule-model bounds (§2.3) are deterministic statements on an operator-norm event, not limits.
   They are a second functor, not an instance of the first.

## 7. Referee

See `referee.md` and §8 for what was changed.

## 8. Referee outcome

(filled after the referee)

## Branch

`cl-limit-calculus`; SHA in the final message.
