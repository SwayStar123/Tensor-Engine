# A limit calculus for the per-(architecture × optimizer × limit) proofs (2026-12-11, research)

**Inputs** (this directory):
- Census: `census_{programs,general,arch,optim,rules,rates}.md` (six slices). `measure_dup.md` measures textual
  duplication.
- Two independent designs: `design_A.md` (bottom-up from the TP machinery) and `design_B.md` (top-down from the
  repeated templates).
- `adversary_A.md` and `adversary_B.md`, each seeing only its own design.
- Prototypes: `proto_adambatch.md` (with a finisher pass) and `proto_adammlp.md`. The Lean files are
  `formal/TensorEngine/Proofs/Proto/*.lean`.
- `referee.md` is a cold referee that saw this file and the code, not the designs or adversaries. Its MUST-FIX items
  are applied here (§8).

All subagents ran on Sonnet; the lead (Opus) adjudicated. Master is c2b094b.

**Scope.** This covers the per-case limit proofs, finite-width rates included. Out of scope (sibling efforts):
- deliverable 4, the moment-claims layer (dropped);
- time (steps, batch schedules, β, ε, onset);
- assumptions;
- axes.

**Labels.**
- **QUOTED** (path:line) means read in the code.
- **MEASURED** means counted with `wc -l` or an import-closure script.
- **PROVED** means checked in Lean here (`lake env lean`, `#print axioms`).
- **CONJECTURE** covers every estimate not measured.

Class splits are per file, from headers and headline statements: ±10–15%. Counts exclude the 874 prototype lines in
`Proofs/Proto/`.

## 0. Verdict

1. **Build a narrow calculus, not a broad one.** It is worth building as the required path for *new* limit theorems.
   It is not worth building as a campaign to shrink the existing 588k lines.
   - **Measured cut.** The two adversaries and the referee recount the removable lines at about 22–33k, against about
     17–27k new. The net is therefore roughly +5k to −16k (CONJECTURE), not the designers' −73k.
     - Most per-case files have importers outside their family (MEASURED by `adversary_A.md` over `import` lines: of
       the 98k lines design A called deletable, 76k are reachable from kept files).
     - Several per-case files sit inside the general theorems' own closures. AdamNet's import closure contains 1,659
       lines of `Programs/Adam` and 1,172 of `AttentionAdam` (MEASURED, `referee.md`).
   - **Real gain: per-case cost.** It is CONJECTURE until a second instance is built through the generated bridges. A
     new architecture × Adam costs 4.9–7.5k lines today (NormAdam 5.45k, AttentionAdam 4.9k, AdamBatch 7.5k).
     - Through today's IR it still costs about 2–4k: Transformer, the one existing AdamNet instance, is 4.2k, of which
       about 2.3k is executed-run plumbing (MEASURED, `census_arch.md`).
     - With two generic bridges, G1 (transport) and G3 (an executed run generated from the IR), it would cost about
       0.1–0.2k: the prototype's encoding plus discharge is 117 lines (MEASURED).
2. **Most of the calculus is already in the tree. The per-case directories do not route through it.** Proved-once
   theorems that exist (QUOTED):
   - `AdamNet.Net.mom_limit`/`avg_limit`: Adam on every network of an IR (`Proofs/AdamNet/Limit.lean:64,89`).
   - `netsorGenM_master_frozen` (`Programs/Degenerate/Frozen.lean:214`).
   - `linprog_limit` (`AttentionLimit/LinProg.lean:234`).
   - The shared closeness induction `rows_close` (`Programs/Degenerate/FrozenClose.lean:316`).
   - `Outer.master_xO`, the NE⊗OR⊤ master with no rank, moment or orientation hypothesis (`Programs/Outer/MomBdd.lean:198`).
   - The `Mu` training functor (`TP4bLimits/Mu/Limit.lean:357`).
   - `block_master` (`Blocks/Block.lean:78`).
   - `used_once_init_rate` (`Rates/UsedOnceRate.lean:305`).

   The four Adam copies (Programs/Adam, AdamBatch, NormAdam, AttentionAdam; 23.9k lines, MEASURED) all call
   `rows_close` (e.g. `AdamBatch/CloseInd.lean:265`). They then each repeat its discharge: `Congr`, `CloseBase`,
   `CloseInd`, `Consistent`, `Exist`, `IdealPL/PW`, `RowPW`, `LimOut`, about 2.9–3.7k per copy (MEASURED). None of the
   four uses AdamNet.
3. **The prototype shows the instance route for one headline of one copy.** This is PROVED in Lean; axioms are only
   `propext`, `Classical.choice`, `Quot.sound`.
   - `AdamBatch`'s Lipschitz-act' output limit (`Reg.adam_out_limit`, `AdamBatch/Limit.lean:191`) follows from
     `AdamNet.Net.mom_limit`. It holds for the same executed sequence and the same sample space, in a 520-line file.
   - Two gaps remain (§3):
     - The limit *constant* is the IR's moment, not the bespoke `∫ v* act(h2*)`.
     - There is one extra hypothesis, `0 ≤ β₁ < 1`.
   - Nothing is deletable yet. AdamBatch's own `Reg.adam_out_limit` is derived from its piecewise (relu) theorem
     (`adam_pw_out_limit`, `Limit.lean:119`), which the IR does not cover. The prototype still imports 1.3k lines of
     AdamBatch's run definitions (MEASURED, `referee.md`).
4. **It buys nothing for the shipped engine.** No architecture × optimizer × limit directory has a claim read by the
   engine (QUOTED, `docs/formalization_map.md`, per-area table, e.g. `:93` `Programs | 73603 | 0% … | research | 0 / 37`).
   The rule-model *bound* families are already stated about the rule model (11/12, 6/13, 10/26 claim theorems,
   `formalization_map.md:279-281`). They count as "one-sided" or "cited", not engine-verifying, and a calculus does not
   change why. The map's headline is that 1% of declaration lines are single-source and credited, and 6% are about the
   rule model (QUOTED, generated block).
   - Under CLAUDE.md "Formal work verifies the engine", the owner's first decision is not the calculus but whether the
     0%-credit TP-research families keep growing.
   - If they do, every new one goes through the IR (narrow build, §5 stage A).
   - If they do not, freeze them. Leave the existing directories alone rather than spending 17–27k lines to save 5–16k.
5. **The cross product is genuine in six places** (§6), where cases need different mathematics:
   - non-smooth kernels: relu' needs a piecewise copy of the master chain; sign and ε = 0 limits are only a.s. or in law;
   - non-entrywise optimizers (Muon's core, global clipping, spectral methods);
   - nondegeneracy (pivots, no-atom), the (U) part computation cannot decide;
   - depth and time uniformity (second-stage statements about the limit recursion);
   - rates (different concentration tools, explicit constants);
   - bound-type statements (a second functor).

## 1. Census

### 1.1 Totals (`Proofs/`: 587,724 lines, 2,595 files; the six slices sum exactly, MEASURED and re-checked by the referee)

| class | lines | share | largest contributors |
|---|---:|---:|---|
| (a) general theory proved once | 148.6k | 25% | Programs 69.8k (master-theorem family), general 25.7k (Mu, ProgramsAS/Modes, CLT, NetsorCLT), rates 25.1k (VardimReal/PL/Rate over `Spec`, RatesGeneral), rules 17.7k (RuleCheck LangSound, Blocks master), optim 7.2k (AdamNet, NetLaw) |
| (b) instance of an existing general theorem | 79.4k | 14% | arch 26.6k, rules 17.7k (Blocks instances), Programs 13.1k (Muon, SGD MlpT), rates 8.7k, optim 8.5k (BatchLimit, MuonBatch, NetLaw adapters) |
| (c) per-case, no general theorem behind it | 148.7k | 25% | general 60.7k (TP4bLimits NT/Clip/Dichotomy 25k, TP4Class/Analytic 19.8k: MLP only), arch 33.7k (Trained* 23k, BlockDepthTwo 9.2k, Adam copies), rates 19.5k (DepthRay 13.1k, Rates/RatesPair), optim 15.9k (AdamBatch 6.6k, relu no-atom), rules 11.0k (LRT) |
| (d) moment identities / claims | 54.9k | 9% | optim 24.1k, arch 14.5k, rates 8.3k, rules 4.3k |
| (e) solver, rule-check, certificates | 89.1k | 15% | rules 77.5k (48.7k generated: Solver 31k, LRT certificates 16.5k), general 10.4k |
| (f) other (library, witnesses, glue) | 67.1k | 11% | spread |

**(a) counts the master theorem many times.** It is re-proved as a new top-level proof once per axis, about 10 times:
- nonlinearity class: `General`, `NonSmooth`, `Measurable`, `Univ`;
- rank: `NoRank`;
- convergence mode: `ProgramsAS`, `Rate`, `OuterRate`;
- entry law: `OuterNG`;
- syntax: `Transpose`, `Outer`, `BPLikePlus`.

6,226 lines are earlier stages that later files subsume (MEASURED, `census_programs.md` T3).

**Outside `Proofs/`** (72k lines in other `formal/TensorEngine/` directories):
- generated: `Generated` 25.1k and `Axioms` 5.0k;
- `AbsInt` 18.1k (no rule computes from it);
- `Soundness` 13.3k (one MLP, one step);
- differential-tested: `Rules` 4.8k and `Ops`/`OpsReal` 1.7k;
- `Core` 4.2k (compiled into the engine).

### 1.2 (b) versus (c), checked against statements

The referee re-opened the cited lines. All hold except the noted corrections.

| family (lines) | class | evidence |
|---|---|---|
| ResidualLimit 3.0k, PreNormLimit 5.2k, NormLimit 3.0k | b | `netsorGenM_master_frozen` at `ResidualLimit/Limit.lean:44`, `PreNormLimit/Limit.lean:51`, `NormLimit/Limit.lean:38`; each copy discharges `MsStab`/`AvgStab` side premises (2–3k plumbing) |
| AttentionLimit 5.9k, AttentionHeads 5.0k | b | `linprog_limit` at `AttentionLimit/Limit.lean:45`, `AttentionHeads/Limit.lean:49` |
| Transformer 4.2k | b | `AdamNet.Net.mom_limit/avg_limit/own_limit` at `Transformer/Limit.lean:77,122,223-236` |
| Programs/Muon 3.7k, MuonBatch 4.9k, BatchLimit 6.3k | b (+c) | `netsorGenM_master` with a nondegeneracy hypothesis at `Programs/Muon/Limit.lean:195`; frozen variants at `Programs/Muon/FrozenLimit.lean:94`, `MuonBatch/FrozenLimit.lean:87` (`_frozen_lt`), `BatchLimit/Limit.lean:42`; c-part: relu no-atom (BatchLimit 3.6k), τ* > 0 and clip (Muon 1.7k) |
| Blocks instances 12.6k | b | `block_master_free` `Block.lean:152`, `_stat` `Stat.lean:289`, `_pw` `PwBlock.lean:268`; used e.g. `Blocks/Train.lean:239` |
| **Programs/Adam 6.1k, AdamBatch 7.5k, NormAdam 5.45k, AttentionAdam 4.9k** | **c (shared tool)** | `rows_close` applied (`AdamBatch/CloseInd.lean:265`); the per-step discharge and the consistent-pair fixed point repeat per copy ("batch copy of Programs/Adam/Exist.lean", `AdamBatch/Exist.lean:1`); AdamNet's statement covers their smooth case (§3) but none uses it |
| TrainedAttention 8.1k, TrainedStack 6.0k, TrainedDeep 9.2k, TrainedRules 5.7k | c | rule-model upper bounds on an operator-norm event along a width × depth ray (Gronwall); `TrainedStack/CoreC.lean:1-5` re-proves TrainedDeep's core |
| BlockDepthTwo 9.7k | c | `GenXBridge.lean:1`: "does not invoke a training-program limit theorem" |
| TP4bLimits NT/Clip/Dichotomy 25k, TP4Class/Analytic 19.8k | c | general in optimizer / parameterisation, fixed to the H-layer MLP; neither applies `Mu.architecture_mu_limit`. The SGD abc (19.8k) and any-Q abcd (16.4k) classifications ask the same questions with different proofs; textual overlap ≈ 0 (`measure_dup.md`), so "duplicate" is semantic, not measured |
| DepthRay 13.9k | c | per regime (α = 1, ½, nGPT, Adam) |
| Rates, RatesPair, VardimRate | c | five parallel rate frameworks; `used_once_init_rate` instantiated once (`Rates/ResidualRate.lean:77`) |

### 1.3 Engine reads (`docs/formalization_map.md` per-area table, `used_by`, grep of `tensor_engine/`)

- **Engine-read** (claims computed from, nonzero):
  - Primitive closed-form areas: StreamMix 11/11, Routing 12/12, Attention 10/10, Norm 7/11, UpdateNorms 6/6,
    AttentionScale 1/1, and others in `census_arch.md`/`census_optim.md`.
  - `Calculus` 17/18.
  - `Rates` 4/11 (`min_width`).
  - `TrainedRules` 1/18.
  - `StepConstants` 10/11.
  - `RuleCheck`: 69% rule-model lines, tied by a sampled differential test.
  - `Proofs/Core`, through the compiled core.
  - Solver and `Coefficients` certificates.
- **Not engine-read** (0 claims read): every family of §1.2, and Programs (0/37), AdamNet, Mu/TP4bLimits, TP4Class
  (0/46), DepthRay (0/23, "extra"), SinkhornSensitivity (0/1, "named"), TPCor, CLT, UniformInTime.
  - TrainedDeep, TrainedAttention and TrainedStack are rule-model statements demoted to "one-sided" / "cited" (QUOTED
    `formalization_map.md:104,106,110`).

### 1.4 Duplication, measured (`measure_dup.md`)

- 8.1% of non-trivial lines have a strict normalised duplicate in another directory. 12-gram overlap is 17.6%, an upper
  bound.
- Clusters:
  - {AdamBatch, AdamRelu, NormAdam, Programs/Adam} (NormAdam shares 51% of 12-grams);
  - {TrainedDeep, TrainedStack};
  - {PreNormLimit, ResidualLimit};
  - {AttentionHeads, AttentionLimit};
  - {MuonBatch, Programs/Muon}.
- Same-named files share 30–55% of lines verbatim. The case index (t ↦ (t, b)) changes most statements.
  - That an IR parameter would absorb that difference is shown for one copy (§3), not in general (CONJECTURE).

## 2. The calculus (merge of A and B after both adversaries)

Both designs propose the same architecture: a network IR, an optimizer field, limit kinds as functors, and a separate
bound functor. They differ on which existing object to use as the IR.

**Adjudication:**
- **AdamNet's `Net` is the instance language.** It is what Transformer and the prototype instantiate.
- **`Outer.master_xO` is the long-run master.** Its limit is defined by recursion, so it has no Consistent/Exist fixed
  point. It has no training instance today (QUOTED `referee.md`: used only by `Outer.lean`, `ClipMom/Netsor.lean`).
- **`Mu` is rejected as the IR.**
  - Its limit object's "identification with the printed operator recursion is open" (QUOTED `TP4bLimits/Mu/Limit.lean:356`).
  - Its executed run is bridged to the shipped run only for `AdamMlp` (`TP4bLimits/Mu/Adam.lean:200`).
  - So design A's "`shipped_adam_mu_limit` is a 10-line instance covering AdamBatch" is WEAKER, not HOLDS.

### 2.1 (i) Program class and composition

- **IR.** `Net Tag Mat Vec` (QUOTED `AdamNet/Defs.lean:54`):
  - a finite `Tag` set of instructions `Ins` over row expressions `RE`;
  - the constructors are `row | vpar | cst | sum | scl σ (moments) | lip g | bmul g | vmul` (`Defs.lean:72-80`);
  - moments are scalar feedback, and gradients are outer forms `mgrad`/`vgrad`.
- **Composition is a construction on tags.** None of these is built as a generic functor today (CONJECTURE):
  - blocks are sum types of tags; a residual is `sum`;
  - depth L is an L-fold tag family (`repeat L`);
  - batch is a B-fold slot copy with batch-mean outer gradients; the prototype's `Tag B` is this, MEASURED at 85 lines
    with WF;
  - attention over a *fixed* number of positions uses positions as tags, scores as moments, and softmax as `scl`
    (Transformer does this);
  - normalisers are `scl` with σ = (moment + ε)^(-1/2).
- **Extensions to the class** (each proved once, all CONJECTURE in size):
  - **X1.** Piecewise kernels with no atom on the limit law (relu', gates). This is a piecewise copy of the master
    chain: the `Outer` chain's `momBdd_xO` needs `KernPLU`, and `frz_pl` fails for step kernels (`adversary_B.md`
    break 1, `adversary_A.md` break 2). Size ≈ 3k.
  - **X2.** Kernels pseudo-Lipschitz only near the limit scalars (normaliser at ε = 0, Muon's 1/(√τ+ε0) at τ* > 0).
    Size ≈ 0.8k; the argument is unchecked.
  - **X4.** Sorts (rectangular, heads, GQA, MoE) via `Blocks/Embed`. Size ≈ 1.2k.
- **Outside the class:** softmax over a growing key axis.

### 2.2 (ii) Optimizers as program operations

**The functor.** `Train opt T : Net → Net` unrolls T steps. `opt : OptSpec` replaces AdamNet's hard-wired Adam map
`adS`. An optimizer supplies two obligations:
- **O-exec.** The symbolic step equals the shipped `calculus.py` step on the gradient array at every width.
- **O-reg.** Its update map lies in an admissible kernel class, uniformly over histories.

| `calculus.py` transform | class | status |
|---|---|---|
| SGD, momentum (`Identity`) | E: linear in history | no IR instance exists; SGD limits go through the frozen master per family; ≈0.3k (CONJECTURE) |
| Adam ε > 0 (`Elementwise` damped) | E | inside AdamNet, with Adam facts spread over `Align`, `Parity`, `Zero`, `Cont`, `Own` (1.66k MEASURED; 2.42k with `ContClose`/`ContRows`): to be split out as the Adam `OptSpec` (G4, 1–2k CONJECTURE) |
| sign, Lion, Adam ε → 0 | E, 0-homogeneous | obstruction (§6.2) |
| Muon, Newton–Schulz (`Orthogonal`) | C: A·R(Gram)·Bᵀ/n, R polynomial in normalised Grams | exact core form QUOTED `Programs/Muon/Core.lean:1-14`; a generic class C ≈3–4.5k (CONJECTURE). Design A's equivariance argument assumes full column rank, so the core form should come from `Core.lean`'s polynomial algebra (lead check of the argument as written in `design_A.md` §3.2) |
| global clip, decoupled decay, LARS/LAMB | scalar-register coefficient / `decay` | CONJECTURE (X2 for 1/‖·‖) |
| Shampoo, SOAP, exact polar, Stiefel/spectral-ball | non-polynomial matrix functions | obstruction (§6.3) |

### 2.3 (iii) Limit kinds

| kind | proved once | status |
|---|---|---|
| init limit | `master_xO` / `netsorGenM_master_frozen` | exists |
| trained limit (T steps, fixed batch B) | `Net.mom_limit/avg_limit`, generalised to `OptSpec` + X1 | exists for Adam with smooth kernels; rest new |
| finite-width rate | rate-ideal master (`Programs/Rate/Master.lean:208` `netsorGenM_master_I`) | exists; no per-case rate directory instantiates it |
| explicit-constant rate | not a calculus target (constants ≈10^(6.4e7) in RatesGeneral, no engine reader). The engine-read `Rates` MLP chain stays | — |
| SDE / large batch / small lr | second stage: a theorem about the limit recursion as a parameter varies | interface only; time calculus is out of scope |
| depth L → ∞ | second stage (U) | obstruction (§6.5) |
| rule-model bound | **bound functor**: per-primitive local bounds on the shared operator-norm event | CONJECTURE ≈4–8k; neither design checked it against `TrainedStack/Sub*` |

### 2.4 (iv) Proved once versus per instance (sizes CONJECTURE unless MEASURED)

| piece | lines |
|---|---|
| exists: AdamNet (its `Limit` import closure is 28.4k, MEASURED), `Outer` family 22.8k (MEASURED), frozen master, `rows_close`, `linprog_limit`, `Blocks/Embed` | 0 new |
| G1 transport of `ToConst` along an injective re-indexing of the Gaussian arrays (prior art: `NetLaw/Transport.map_matsLaw_sel`, `K4.matsLaw_map_blk`) | ≈0.1–0.2k; the prototype's generic part is 66 lines (MEASURED); its other ≈130 lines are layout-specific |
| G2 limit-object identification: `Ostar/mStar` ↔ per-case `Fstar/Gstar` ↔ `Outer`'s recursion (no uniqueness lemma for consistent pairs exists) | 1.5–2.5k (finisher's estimate) |
| G3 executed run generated from the IR (reverse-mode gradient lemma + `Net.exec` = shipped ops) | ≈1k; replaces the per-architecture run bridge (prototype 175 lines + 1.3k of per-case run definitions; Transformer ≈1.9k) |
| G4 `OptSpec` split of AdamNet (+ SGD, momentum, decay) | 1–2k |
| X1 / X2 / X4 | ≈3k / 0.8k / 1.2k |
| class C (Muon) | 3–4.5k |
| bound functor | 4–8k |
| per new architecture after G1–G3 | `Net` value + WF/Reg: ≈0.1–0.2k (prototype 117 lines, MEASURED) |
| per new optimizer in class E | O-exec + O-reg ≈0.3–0.5k |

## 3. Prototype (PROVED)

### `Proofs/Proto/AdamBatchViaNet.lean` (520 lines)

Checked by the lead and the referee: `lake env lean` is clean, there is no `sorry`, and `#print axioms` gives
[propext, Classical.choice, Quot.sound].

```lean
theorem adam_out_limit_via_net (hc : Reg c) (hβ₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    InProb.ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      ((net c).momR ((net c).mStar T ((net c).Ostar T)) t (.o ⟨b, hb⟩))
-- proof: toConst_transport … (AdamNet.Net.mom_limit (net_reg hc hβ₁) net_wf ht (.o ⟨b, hb⟩))
```

**Comparison with `Programs.AdamBatch.Reg.adam_out_limit`** (`AdamBatch/Limit.lean:191`):
- **Same:** the executed sequence (AdamBatch's own `run`, `init`, `netOut`), the sample space (`M := K c.B d T + 1`),
  and `Reg c`, t ≤ T, b < B. It is derived from `AdamNet.Net.mom_limit`, not from the bespoke proof: the referee
  compiled it importing only AdamBatch's definition files.
- **Extra hypothesis:** `0 ≤ β₁ < 1`. It comes from `AdamNet.Net.Reg` and is used in `stepReg_acfg`
  (`AdamNet/Zero.lean:66`) and rebundled in `RowCalc.lean:74`. Whether it can be dropped from AdamNet is CONJECTURE.
  The claim's own statement says "No hypothesis on β₁" (`claims/adam_batch.py`).
- **Limit value:** the IR's moment rather than `∫ v* act(h2*)`. This needs G2.
- **Not covered:** the relu headline `adam_pw_out_limit`, from which AdamBatch derives `Reg.adam_out_limit`. It needs
  X1.

| part | lines (MEASURED) | generic after the build? |
|---|---:|---|
| `Net` encoding + WF | ≈85 | no (this is the instance) |
| hypothesis discharge | ≈32 | no |
| run bridge (3 gradient equalities, step and run identity) | ≈175 | yes, with G3 (CONJECTURE) |
| space bridge: layout-specific `Index` + `Res` | ≈130 | no today; yes with a canonical layout (CONJECTURE) |
| space bridge: generic `Transport` | ≈66 | yes (G1) |
| final theorem | ≈25 | — |

**Bespoke side (MEASURED, import-closure script):**
- 15 `AdamBatch/` files totalling 3.2k lines sit on `AdamBatch/Limit.lean`'s closure.
- The prototype still needs 1.3k of them: the run definitions `Net`, `Defs`, `Exec`, `Layout`, `IdealPL`, `Congr`.
- The other ≈1.9k is the piecewise closeness machinery the relu headline still needs.
- **Deletable today: 0.** After X1 + G2: ≤1.9k for AdamBatch, ≤8.6k across the four Adam copies (referee recount).
- Today's cost of the instance is 520 + 1.3k shared definitions. With G1 + G3 + a canonical layout it would be about
  0.15k (CONJECTURE).

### `Proto/AdamMlpViaNet.lean` (354 lines; batch-1 MLP, `adam_mlp_t_steps_limit`)

- Clean, with the same axioms.
- **Partial:** it lives on the IR's sample space (3T+7 matrices, not 3T+5) and has the same limit-value gap.
- It confirms the encoding cost: ≈25 lines of `Net` and ≈30 of discharge.

**Representativeness.** This is one headline of one of the four copies. NormAdam (normaliser: needs X2 at ε = 0) and
AttentionAdam (already inside AdamNet's closure) are untried.

## 4. Moment-claims layer

Dropped from this brief; a sibling effort owns it. Census figure for them: 1,351 `Claim(` + 15 `ConstClaim(`, of
which ≈150–300 are closed-form moment identities (`census_rules.md`, regex classification).

## 5. Staged build plan

Ordered by engine value, then TP research. Sizes are CONJECTURE.

There is no stage with engine value among the limit families: none is engine-read, and a calculus does not change
that (§0.4). The plan is therefore conditional on the owner's decision there.

| # | stage | new Lean | deletes (Lean) | Python / tests |
|---|---|---|---|---|
| 0 | **Decide**: freeze the 0%-credit TP-research families (no new directories) or keep extending them | 0 | 0 | 0 |
| A | **Narrow build (recommended if research continues)**: G1 transport, G3 generated executed run, G2 identification; rule: every *new* architecture/optimizer limit is a `Net` instance | ≈3–4.5k | 0 (it prevents ≈5k per future directory) | none |
| B | X1 (piecewise kernels) → route the four Adam copies through AdamNet | ≈3k + 4 × 0.15k | ≤8.6k (Adam copies' discharge; MEASURED upper bound by the referee); pivots/no-atom stay | claim statements restated (`adam_batch`, `adam_limit`, `norm_adam`, `attention_adam`: limit object and β₁ hypothesis change); no test deleted |
| C | G4 `OptSpec` (SGD, momentum, decay) → route the SGD frozen-master families | 1–2k | ≤9k of encoding plumbing (`adversary_B.md` recount, unverified by the referee) | `batch_limit`, `*_limit` claims restated |
| D | X2, X4, class C (Muon) | ≈5–6.5k | Muon copies ≈3.4k | `MUON_RANK_CAP` is read by `step_constants.py`: its proof stays |
| E | bound functor over the rule model | 4–8k | part of the 29k Trained* (witnesses stay) | `trained_*` claims restated |
| F | master-theorem consolidation (one theorem parametric in kernel class, rank, ideal, entry law, syntax) | ≈4–6k | the ≈10 re-proofs, unmeasured (largest potential, mostly `Programs/`) | none |

**Arithmetic (CONJECTURE).**
- Stages B–D: ≈10–14k new against ≤21k deletable, so a net of about −7k at best and positive at worst.
- Adding E and F gives the only route to a large cut, and F's deletions are unmeasured.

**"Proofs replace tests" deletes nothing here.** These areas have no Python logic compiled from Lean. Their
`tests/test_claims_*` (e.g. `test_executed_program_is_the_shipped_adam_run`, `test_batch_mean_gradient_is_autograd`)
check the Python↔torch boundary, which stays.

## 6. Obstructions (where the cross product is genuine)

1. **Nondegeneracy is (U), not (L).** Pivots, relu no-atom, Ridge/Dedup/Diag/Cancel, `TauPos` and witnesses are facts
   about inputs and the limit law. Their total size is unsummed: the census names them per family, e.g. AdamBatch's
   pivot/dedup/gram 2.9k and relu no-atom ≈6.9k across four families (CONJECTURE for the total).
   - The calculus emits them as side premises: τ* > 0, "no atom on the limit pre-activations".
   - Computation decides (L) at given constants and shape, not uniformity over steps, width, batch or depth. QUOTED
     `origin/pro-answers:results/research/compute_not_prove/RESULT.md` §0: "Computation decides only (L)". Its
     witnesses are the heavy-ball e₁..e₃ > 0, e₄ = 0, and "the alternating stack is zero at even L".
   - The repo holds sharpness witnesses: Muon at ε0 = 0, τ*₀ = 0 has no limit (`claims/muon_limit.py`,
     `muon_eps0_degenerate_no_limit`).
2. **Non-smooth kernels.**
   - relu' needs X1, a piecewise copy of the master chain, not a lemma.
   - Order ≥ 1 discontinuities (sign, Lion, Adam ε → 0) are not `RegularQ` (QUOTED `EpsZeroFrontier.lean:720`
     `eps0_not_regularQ`). Their second trained limit is not in probability (`:1283`
     `second_trained_not_in_probability`).
   - Design B's `atomless` hypothesis fails for relu networks, since δ_i x_j has an atom at 0 (`adversary_B.md`
     break 4).
3. **Non-entrywise optimizers.**
   - Muon needs class C.
   - Exact polar, Shampoo and SOAP need a spectral gap.
   - Global clip and Stiefel/spectral-ball retractions act on the full-rank W₀.
4. **Softmax over a growing axis.** No route; known limits fix the number of positions.
5. **Depth and time uniformity.**
   - DepthRay 13.9k, UniformInTime 7.7k and BlockDepthTwo 9.7k are second-stage statements about the limit
     recursion along a ray, with tower constants (2^64 in UniformInTime).
   - α = 1 and α = ½ are different ODE/SDE arguments.
   - A calculus can hand them the limit object; it cannot prove them.
6. **Rates.**
   - Five frameworks exist (master-replay with explicit constants, rate ideal, Borel, Poincaré + clipping, explicit MLP
     chain). Their concentration tools differ.
   - A rate ideal parametrises the mode, not the tool.
   - Non-Gaussian rates need Lindeberg.
   - The engine-read `Rates` chain needs explicit constants the ideal master does not give.
7. **Bound semantics.** The Trained* families are deterministic bounds on an operator-norm event. That is a second
   functor, not an instance of the limit functor.

## 7. What was not verified

- Every size in §2.4 and §5 not marked MEASURED is a CONJECTURE.
- No second instance was built through generated bridges (G1/G3 do not exist), so the 0.1–0.2k per-instance figure is
  the encoding part of one prototype, not a measured end-to-end cost.
- Claims sourced only to the adversary files (the 76k-of-98k reachability count, the 2.7k vs 1.66k Adam-specific
  lines) were measured by those agents with import-line scripts; the referee did not re-run them.

## 8. Referee outcome (`referee.md`)

All seven MUST-FIX items are applied:
1. **Lines replaced.** "3.2k lines replaced" → 0 deletable today, ≤1.9k after X1 + G2. The instance still imports
   1.3k of run definitions.
2. **Net arithmetic.** It is redone: +5k to −16k from the adversaries' inputs (§0.1), stages B–D at about −7k at best
   (§5). The earlier ranges are withdrawn.
3. **Engine claims.**
   - The Trained* families are already rule-model statements (one-sided or cited).
   - SinkhornSensitivity, DepthRay and TP4Class are moved to "not engine-read".
   - Stage 1 "moves to the rule-model bridge" is withdrawn.
4. **Verdict versus CLAUDE.md.** The verdict now leads with the owner's freeze-or-extend decision (stage 0) and
   recommends only the narrow build.
5. **Staging.** G2 now precedes any restatement or deletion (stages A/B).
6. **Representativeness.** It is stated: one headline, one of four copies; AdamMlp is partial.
7. **Missed general theorems.** `rows_close` is now the shared tool in §0.2 and §1.2, and G1's prior art is cited.
   `Programs/Training/RowProg` (applied only by `AdamT` and `Batch`) is a further unused general piece.

SHOULD-FIX applied:
- the Muon citations;
- the space-bridge generic part (66 lines);
- sizes: AdamMlp 354, Outer 22.8k, four Adam directories 23.9k, NormAdam 5.45k, Adam-specific 1.66k / 2.42k, per-copy
  template 2.9–3.7k;
- X2 downgraded to CONJECTURE;
- the 23k nondegeneracy total and the 36k abc/abcd "duplicate" relabelled;
- the IR-absorbs claim labelled;
- support directories placed outside `Proofs/`;
- the placeholders removed.

## Branch

`cl-limit-calculus` (see the commit that adds this file).
