# Task 44 plan (working file; trim or delete before the PR)

## 0. Verdict in five lines
- The convergence half is reachable for every L, H, T at once. Use the frozen-ideal Adam route (ε > 0), which has no rank or pivot issue, as a GENERIC program builder, not per-instance code. The staging "T = 2, then T, then L, then H" is an artifact of the SGD block-program route. Here T, L and H are parameters of one instance.
- Two parts of the premise are false or ill-posed:
  - (i) W_Q and W_K get NO Θ(1) update at step 1 under Adam either. In every layer and head, the scores after step 1 are 0 and the attention is uniform (§2).
  - (ii) "Θ(1/L) per block" cannot be proved by a fixed-L width limit (§1.4).
- "Features move Θ(1)" is trivial for the stream, because the trained embedding moves x_0 by Θ(1). The meaningful per-layer quantity is each matrix's own-update term ΔW·x, the engine's maximal-update desideratum.
- The lower bound is reachable for small lr (η < η₀(T, L, H, witness)) through continuity of the limit in η at η = 0, plus a step-1 alignment identity of Adam. It covers W_V, W_O, W_up, W_down, the embedding and the readout at every step t ≥ 1. W_Q / W_K at t ≥ 2 is second order in η and stays open.
- Existing instances cost ~5k Lean lines each (AttentionAdam 4.9k, NormAdam 5.3k, AdamBatch 7.3k, PreNormLimit 5.1k, AttentionHeads 4.9k). A bespoke L-layer transformer would cost 15k+ lines. A generic Adam program IR costs ~5k once, plus ~2.5k for the transformer as data.

## 1. The end-goal theorem

### 1.1 Network (width n; L, H, S, d, O, T fixed)
Graph: `deep_transformer(qk_norm=False, scale_heads=False)`, i.e. head_dim ∝ n, H fixed, d_ff = n (ratio 1, square programs), gelu, untied unembed, RMS norms with gains (ln_attn, ln_mlp, ln_f).

Tokens x_p ∈ ℝ^d (p < S; one-hot for a vocabulary). A batch is more positions with a block-diagonal causal mask.

Lean gauge, all arrays iid N(0,1), gains initialised to 1:
```
x_0p   = Ops.linear 1 E x_p                                   E : n×d
a_lp   = Ops.rmsnormGain εN γa_l x_lp
Q/K/V^{lh}_p = Ops.linear (1/√n) W^{Q/K/V}_{lh} a_lp
P^{lh} = Ops.causalSoftmax (Ops.contract (1/n) Q K);  A^{lh} = Ops.attendMap P V
y_lp   = Ops.residualAdd x_lp (Σ_h Ops.linear (1/√n) W^O_{lh} A^{lh}_p) c      (= merged-head W_o, `heads_merge_projection`)
b_lp   = Ops.rmsnormGain εN γm_l y_lp;  h_lp = Ops.linear (1/√n) U_l b_lp
x_{l+1,p} = Ops.residualAdd y_lp (Ops.linear (1/√n) D_l (gelu h_lp)) c
f_po   = Ops.linear (1/n) R (Ops.rmsnormGain εN γf x_Lp) o;   loss Σ_p ℓ_p(f_p·)
```
Backward: `Ops.linearT`, `rmsnormGainVjp`, `causalSoftmaxBack`, `attendBackP/V`, `contractBackA/B`, `geluVjp`.

Each group takes one shipped bias-corrected Adam step per t (`AttentionAdam.matrixStep` / `Training.adamUpd`, ε outside the root). The group lrs and epsilons are below.

### 1.2 Engine table (ran `derive_for` + `parameterize`, ADAM)
| group | init | lr | eps | Lean gauge (W = √n W̃, R = n R̃) |
|---|---|---|---|---|
| embed | 1 | 1 | n^-1 | lr η_E, eps ε_E/n |
| ln_attn, ln_mlp gains | 1 | 1 | L^-1 n^-1 | lr η_γ, eps ε_γ/(L n) |
| ln_f gain | 1 | 1 | n^-1 | lr η_γ, eps ε/n |
| W_q,k,v,o, W_up, W_down | n^-1/2 | n^-1 | L^-1 n^-1 | lr η/√n, eps ε/(L n√n), multiplier 1/√n |
| unembed | n^-1 | n^-1 | 1 | lr η_R, eps ε_R/n, multiplier 1/n |

Factors: res_attn = res_mlp = L^-1 (α = 1, so c = c0/L), scores = n^-1.

With scale_heads=True (heads ∝ n, fixed head_dim, scores factor 1) we are in the block-program regime of P0.7.2. That regime is not covered here.

Exact algebra worth a small claim: with ε ∝ c, a block matrix's Adam direction is independent of c, since `adS {ε/C} (g/C) = adS g` (`AttentionAdam.Prog.adS_scale`). This is the engine's "ε tracks its quantity" (recipe 5) for the depth factor.

### 1.3 Statement (math)
Hypotheses (`Reg`):
- every ℓ_p' is Lipschitz;
- act is Lipschitz, and act' is bounded and Lipschitz (gelu, tanh);
- εN > 0, 0 < β2 < 1, and every group ε > 0;
- β1, every η and c are arbitrary.

On the program's array space, n → ∞, every t ≤ T:

(C1) Outputs f_tpo, scores s^{lh}_tpq, attention P^{lh}_tpq, norm moments ms(x_ltp) and every other moment → constants (InProb.ToConst).

(C2) Every degree-1 pseudo-Lipschitz average (1/n) Σ_i F(fields_i) of the fields converges to its expectation over the limit rows. The fields are x, y, a, b, h, Q, K, V, A, the gains, the readout and the n-scaled backward signals.

(C3) For every matrix group g and 1 ≤ t ≤ T, the own update own_{g,t,p} := (W_{g,t} − W_{g,t−1}) in_{g,t,p}/√n is an outer average. Its ms → own*_{g,t,p}.

(C4) A network-law corollary transports C1–C3 to the network's own iid init (NetLaw pattern, `attnLawD`).

Feature learning (witness):
- S ≥ 2 orthonormal one-hot tokens (d = S);
- squared loss with some target y_p ≠ 0, or logistic loss;
- act = gelu or tanh;
- any L, H, T ≥ 1, β1 ∈ [0,1), β2 ∈ (0,1), ε's > 0, c ≠ 0;
- lrs η·r_g with fixed ratios r_g > 0.

Conclusion: ∃ η₀ > 0 such that for every η ∈ (0, η₀), every t ∈ [1, T], every l < L and every h:
- own*_{W_O^{lh},t}, own*_{W_down^l,t}, ms*(ΔE x) and ms*(ΔR) are all > 0;
- stretch: the same for W_V, W_up and the block gains (§3.4 F).

Negative, at any η: own*_{W_Q,1} = own*_{W_K,1} = 0, s*_{1} = 0 and P*_1 = causal-uniform, in every layer and head.

### 1.4 What "Θ(1/L) per block" can mean here
Each stream step is exactly x_{l+1} − x_l = c·branch_l with c = c0/L.

The theorem proves branch-change limits that are finite and nonzero at each FIXED L. It says nothing about their L-dependence, so it is consistent with the engine's depth exponents (L^-1 residual, L^0 lr, L^-1 ε) but does not verify them. Even ε's L^-1 is invisible: any ε > 0 gives the same kind of width limit.

Depth-uniform statements belong to task 45 (width-depth limit):
- upper bounds exist at finite width for α = 1 (`prenorm_transformer_trained_alpha_one`, a different model object);
- the init recursion's Θ(L^e) exists (`prenorm_init_depth_theta`);
- a depth-uniform LOWER bound on per-block movement is not reachable here.

The PR must say this, not claim Θ(1/L).

### 1.5 Lean sketch (names indicative)
```lean
namespace TensorEngine.Programs.Transformer
structure Cfg where
  L H S d O : ℕ;  x : Fin S → Fin d → ℝ;  dl : Fin S → (Fin O → ℝ) → Fin O → ℝ
  act dact : ℝ → ℝ;  c εN β₁ β₂ : ℝ;  lr eps : Group → ℝ      -- Group: embed | gainA l | gainM l | gainF | q l h | k l h | v l h | o l h | up l | down l | readout
structure Reg (c : Cfg) : Prop  -- the hypotheses above
def run (c : Cfg) {n} (W₀ : Weights c n) : ℕ → State c n          -- the Ops network + matrixStep, §1.1
def exRun (c) (T) (Ws : Idx (nMat c T) n → ℝ) := run c (W0 c T Ws) -- weights read from the program arrays

theorem transformer_adam_executed (c T Ws) : ∀ t ≤ T, netFields (exRun c T Ws t) = AdamNet.rows (tfNet c) T Ws t
theorem transformer_adam_limit (c T) (hc : Reg c) : ∀ t ≤ T, (C1) ∧ (C2) ∧ (C3)   -- InProb.ToConst, stdPi
theorem transformer_adam_qk_step1 (c T) (hc : Reg c) (hT : 1 ≤ T) :
  ∀ l h, ownStar c T (.q l h) 1 = 0 ∧ ownStar c T (.k l h) 1 = 0 ∧ ∀ p q, scoreStar c T l h 1 p q = 0 ∧ attnStar ... = uniform
theorem transformer_adam_feature_learning (w : Witness) : ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀, ∀ t ∈ Set.Icc 1 T, ∀ l < L, ∀ h, 0 < ownStar (w.cfg η) T (.o l h) t ∧ 0 < ownStar … (.down l) t ∧ …
```
Claims go in `tensor_engine/claims/adam_net.py` (generic) and `transformer_adam.py` (instance). Their `used_by` strings name:
- `derive_for` + `parameterize` on `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM (the per-group init / lr / eps exponents, residual and scores factors);
- `EngineOptimizer` direction "adam" with bias correction;
- `calculus.Elementwise` (ε placement);
- the `torch_ops` forward and backward ops.

The tie is a pytest, as in `test_claims_attention_adam._torch_run`. A Python transcription of the IR program must equal the shipped run in both gauges (mult and engine) to 1e-9.

## 2. Premise critique
1. **W_Q / W_K are not updated at step 1 under Adam either** (engine finding 9 extends to Adam and to depth):
   - At init, every backward row is linear in the readout R. In the frozen program ℓ'(f*) is a constant, so backward rows are odd and forward rows even under the flip R → −R. Proof by induction in program order: each odd moment's limit is 0, so the frozen constants it feeds keep every later row's parity.
   - So dP_0 = ⟨gA_0, V_0⟩* = 0, hence dS_0 = 0 and the W_Q / W_K gradient factor is 0 in L².
   - Adam with ε > 0 maps a vanishing gradient to adS(0) = 0, so the step-1 own update is 0.
   - A second flip W_Q → −W_Q gives s*_1 = 0 and P*_1 uniform. This is the `heads_first_step_attention` argument, made generic.
   - Numerical check (scratchpad `qk_step1.py`: L = 2, H = 2, S = 3, Lean gauge, engine exponents, 3 seeds): ms(ΔW_Q a) goes 2.9e-3 → 2.7e-4 → 1.6e-4 for n = 128 → 512 → 2048. The V, O, up and down own updates stay ≈ 0.03, 0.045, 0.028 and 0.013 (flat).
   - So "every layer's features move at every step" is false for the attention pattern and the Q/K updates at t = 1.
   - At t ≥ 2 they are expected to move: G_Q,1 ∝ dS_1 is O(η) at small η, so own_Q,2 = O(η²). Proving it needs a nonconstant dP_1 at a witness; open (§5).
2. **Stream movement is trivial.** E has lr Θ(1), so x_0 (hence every x_l) moves Θ(1) even with every block frozen. A meaningful per-layer statement is the own-update term ΔW_l·x (recipe step 3, the engine's maximal-update quantity) or the branch-output change before c. Q, K and V features also move at t = 1, but only because their input moves.
3. **"Every step t ≥ 1" at a fixed η is not provable in general**, and can fail at isolated η: `heads_step2_limit` has a zero at one η > 0. ℓ' can also vanish at a later output. The reachable form is small η (η < η₀(T, ...)) or a hypothesis on later gradients.
4. **Θ(1/L)**: see §1.4.
5. **Scope limits to state**:
   - head_dim ∝ n with H fixed. The engine's `scale_heads=True` regime (heads ∝ n) is P0.7.2 block programs.
   - d_ff = n. Rectangular weights would need the Blocks embedding.
   - S, d, O, T are fixed.
   - Degree-1 tests only.
   - ε > 0 (Adam), εN > 0.
   - The backward is the executed VJP ops; gradient correctness is a separate claim (§4 T4).
6. **The P0.7.2.1 obstacle does not apply.** The "rank stability of the training program" obstacle belongs to the block (fixed head_dim) route. The square frozen route already proves every T for one attention block under Adam (`attention_adam_limit`).

## 3. Proof architecture

### 3.1 What is generic today, and what is per instance
- Generic:
  - GenX programs (`gvarsT`, `InMap`);
  - the frozen master theorem (`netsorGenM_master_frozen`, `good_frozen_of_jointPL`);
  - the closeness calculus (`GenX.RowsLLN`, `rowClose_*`, `avg_mul_close`, `outer_close`);
  - Adam map regularity (`adS_lip`, `adam_lipT`) and `EventRec.star` (consistent outer families);
  - `AttnNet.Numbering` / `Spec` + `linprog_limit`, a generic tag-labelled program but SGD and linear coefficients only.
- Per instance, ~3.3k lines of the 4.9k in AttentionAdam:
  - slot layout and index arithmetic (Layout, 174);
  - row functions (Rows, 174);
  - executed identity (Step / Exec / Cols / Run / MatrixInvariant, ~600);
  - PL facts (229);
  - outer forms and Consistent (~500);
  - Ideal (~290);
  - Congr (267);
  - Close / CloseRows / CloseInd (~520);
  - Limit (382);
  - plus nondegeneracy (OutOne alone is 820).
- NormAdam and AdamBatch repeat the same skeleton. The todo already lists "unify the three Adam program forks".

### 3.2 The generic route: `AdamNet`, an IR for Adam-trained networks (new area `Proofs/AdamNet/`)
- **Tags.** Instructions are labelled by a Fintype `Tag` with an `AttnNet.Numbering` (rank order = dependency order). The same instruction set runs at every step t.
- **Kinds:** `fwd m e` / `bwd m e` (row := W_{m,t} e/√n or its transpose), `row e`, `mom e e'` (scalar := ⟨e, e'⟩_n).
- **Row expressions (deep embedding, so regularity is proved once by induction):**
  ```lean
  inductive RE (Tag : Type) (V : ℕ)
    | row (a : Tag) | vpar (v : Fin V) | cst (a : ℝ) | add (e e' : RE Tag V)
    | scl (σ : (Tag → ℝ) → ℝ) (e : RE Tag V)        -- σ of this step's moments, continuous (softmax, 1/√(ms+ε), ℓ')
    | lip (g : ℝ → ℝ) (e : RE Tag V)                 -- g Lipschitz (gelu)
    | bmul (g : ℝ → ℝ) (e e' : RE Tag V)             -- g bounded Lipschitz: g(e)·e' (act'(h) ⊙ Wᵀδ)
    | vmul (v : Fin V) (e : RE Tag V)                -- constant-init (hence bounded) vector parameter ⊙ e (gains)
  ```
- **Gradients:**
  - a matrix gradient is Σ over (left, right) tag pairs of row ⊗ row/(n√n);
  - a vector-parameter gradient is an RE/n, which may be a product of two rows (the gain);
  - vector inits are `none` (a fresh N(0,1) G-var) or `some a` (a constant).
- **Per-group lr and ε** follow the Lean gauge of §1.2.
- **Generic results** (each is today one per-instance development):
  - (E) the IR's executed run (shipped `matrixStep` on matrices, entrywise Adam on vectors) equals a compiled GenX program. Rows are row functions of G-vars plus events. A fwd/bwd at step t is a G-var minus η·(outer event of the summed Adam updates). Vector parameters are row functions.
  - (L) Under `Reg`, (C1)–(C3) hold for every IR net. This is AttentionAdam's Close / Consistent / Limit, done once by kind: G-var / moment / outer event.
- **Network-specific work** is only:
  - the instruction table `tfNet` (data);
  - its `Reg` (by `simp` over the RE constructors);
  - the per-instruction equality of the Ops network with the IR semantics (finite-width algebra, e.g. `rmsnormGain` = `scl (1/√(·+ε)) (vmul γ x)` with ms a `mom`).
- L blocks and H heads are tag parameters, so there is no per-block proof. AttentionAdam, NormAdam and AdamMlp are IR instances too: an option for retiring the forks later, not part of this task.

### 3.3 First hard lemma per stage
| stage | first hard lemma |
|---|---|
| IR closeness | `RE.close`: every RE is RowClose given the earlier columns and events, and moments are SCl. The new case is a bounded Lipschitz map of a product of two unbounded close rows (the gain gradient). It generalises `NormAdamExec` CloseInd:61 (L¹ closeness of products by Cauchy-Schwarz, then bounded-Lipschitz to L²). |
| IR limit | `AdamNet.good_succ`: slot B is close given everything below. This is the generic `AttentionAdam.Prog.good_succ` with a case split on the slot kind (G-var through `GenX.rows_close`, moment through `avg_mul_close` + `toConst_avgI`, outer through `RowsLLN.outer_close` + consistency). |
| IR exec | `AdamNet.step_ef`: the entry form W_t = W_0 − (η/√n) Σ_s adS(hist) holds for every matrix, with the gradients equal to the program's rank-P outer products. This is the generic `AttentionAdam.Prog.grad_of_ef`. |
| transformer exec | `tf_step_eq`: one Ops step = one IR step (forward + backward + Adam). Long but mechanical: one lemma per instruction family. |
| one block / T steps / L blocks / heads | none separate: they are parameters of `tfNet`. |

### 3.4 Lower bound (feasible route: small η via continuity, plus Adam's step-1 alignment)
- **A. Own update as an outer average.**
  - Step t own update = η·(1/n) Σ_j adS_t(hist_ij) in_{t,j}.
  - Its limit is η·O_t(ξ) with O_t(ξ) = E_ξ'[adS_t(Σ_p L_rp(ξ) R_rp(ξ'))_{r<t} · In_t(ξ')]. From (L).
- **B. η = 0 is static (exact).**
  - At η = 0 the rows of step t equal those of step 0.
  - With bias correction, adS of a constant history g is g/(|g| + ε) = adS_1(g) for every t.
  - So O_t(0) = D := E'[adS_1(G_0(ξ, ξ')) In_0(ξ')], the same at every t.
- **C. Continuity in η at 0** (the hard generic lemma, `AdamNet.limit_lr_seq`).
  - The closeness induction (L) also works between the executed program at lr η_n → η₀ and the frozen program at η₀. Every RE and outer form is jointly continuous in η, and η enters as a bounded factor of Adam sums.
  - A diagonal argument then gives continuity of every limit moment and outer average in η.
  - So own*_t(η)/η² = ‖O_t(η)‖² → ‖D‖² for every t ≤ T at once.
- **D. Step-1 alignment (pure analysis, generic).**
  - E_ξ[Σ_p L_p(ξ) D_p(ξ)] = E_{ξ,ξ'}[adS_1(G) G] with G = Σ_p L_p(ξ)R_p(ξ').
  - This is > 0 iff E[G²] = ⟨E[LLᵀ], E[RRᵀ]⟩_F > 0, because ξ and ξ' are independent and x·adS_1(x) > 0 for x ≠ 0.
  - It is ≥ λ_min(E[RRᵀ])·|b|² whenever E[LLᵀ] ⪰ bbᵀ.
  - Hence D ≠ 0, and the theorem holds for η < η₀ at every t ≤ T.
  - The same identity with G ≡ 0 gives the negative W_Q / W_K result at t = 1.
- **E. Init positivity for the transformer.**
  - Forward Grams are PD:
    - at init, cross terms with a fresh matrix's output vanish, so Gram(x_l) ⪰ Gram(x_0) = I;
    - Gram(a) is diag-scaled Gram(x);
    - Gram(V) = Gram(a);
    - A = M V with M lower-triangular uniform averaging, invertible;
    - Gram(gelu(h)) is PD for jointly Gaussian h with PD covariance and act non-constant.
  - Backward signal is nonzero:
    - in the frozen limit row map, R's coordinate ξ_R enters δ_l only through the identity path δ_L;
    - every transposed-use G-var is a function of its own matrix's coordinates and of forward inputs, so it is independent of ξ_R;
    - so E[δ_lp ξ_R] = ℓ'_p(0)·γf/√(μ*_Lp + εN) ≠ 0, and E[δδᵀ] ⪰ bbᵀ with b ≠ 0.
  - This covers W_O and W_down (left factor = c·stream gradient), the embedding and the readout in every block.
  - W_V, W_up and the block gains have left factors behind a transposed use (W_Oᵀδ, W_downᵀδ). They need "the Gaussian part of a transposed use has variance E[δ²] and is independent of its Ż part" (stretch).
  - Fallback for the backward signal if the support lemma stalls: a small branch constant c0·K ≤ 1/2 with operator-norm bounds in the limit.

## 4. Work breakdown
Sizes are Lean lines. P marks parallelisable. Every item:
- adds new files only (no edits to AttentionAdam, NormAdam or Programs except moving a lemma that is to be shared);
- has no `sorry` and no new axioms;
- builds its own module with `lake env lean` once the dependency closure is built (one `lake build` of `TensorEngine.Proofs.AttentionAdam.Limit` + `NormAdam.CloseInd` first, ~30–60 min on 4 cores).

| id | item | files | statement / acceptance | deps | size |
|---|---|---|---|---|---|
| P1 | engine pin + differential test | `tests/test_claims_transformer_adam.py` | `derive_for(deep_transformer(qk_norm=False, scale_heads=False), ADAM)` table = §1.2. A torch Ops network + `EngineOptimizer` run equals the hand gauge-mapped run (mult vs engine gauge, n = 64, L = 2, H = 2, S = 3, T = 3, float64, 1e-9). Later the IR transcription too. | none, P | 300 py |
| A1 | IR interface (lead / Opus) | `AdamNet/Defs.lean`, `Exec.lean` | `RE`, `Ins`, `Net`, `Net.eval` (width n, one step), `Net.run` (matrixStep / vector Adam), `Net.Reg` | none | 500 |
| A2 | compile + executed identity | `AdamNet/Prog.lean`, `ExecEq.lean` | `theorem Net.exec_eq (net) (T) {n} (Ws) : ∀ t ≤ T, ∀ a, (net.runEval T Ws t).row a = fun i => net.rowR a t (aA i) (aZ i) ∧ (net.runEval T Ws t).mom a = aZ i (net.momIdx a t)` | A1 | 1300 |
| A3 | RE calculus | `AdamNet/RowCalc.lean` | `RE.genPL : net.Reg → GenPL (rowR e)`; `RE.close` (RowClose under `Good`), including `close_blip_mul` (bounded Lipschitz of products; move NormAdam's local lemma to `Programs/Degenerate/FrozenClose`) | A1, P with A2 | 700 |
| A4 | ideal + consistent | `AdamNet/Ideal.lean`, `Consistent.lean` | `Ostar` via `EventRec.star`; `consistent_star`, `outerPL_star` | A1, P | 700 |
| A5 | closeness + limit | `AdamNet/Close.lean`, `Limit.lean` | `good_all`; `Net.limit : net.Reg → (C1) ∧ (C2)` (shapes of `attention_adam_limit` / `_avg_limit`) | A2–A4 | 1200 |
| A6 | own-update limit | `AdamNet/Own.lean` | (C3): `ToConst (fun n Ws => ms (own …)) (ownStar …)` with `ownStar = η² E‖O_t‖²` | A5 | 300 |
| T1 | Ops transformer | `Transformer/Cfg.lean`, `Net.lean` | §1.1 network, `run`, `Reg` | none, P | 500 |
| T2 | the instruction table | `Transformer/Tags.lean`, `Spec.lean` | `Tag L H S O` (inductive), `numbering`, `tfNet : Cfg → AdamNet.Net Tag`, `tfNet_reg : Reg c → (tfNet c).Reg` | A1, P with T1 | 900 |
| T3 | Ops = IR | `Transformer/ExecEq.lean` | `transformer_adam_executed` (§1.5): per-instruction lemmas, then induction on t | T1, T2, A2 | 1300 |
| T4 | backward = gradient (optional) | `Transformer/Grad.lean` | `HasFDerivAt` of Σ_p ℓ_p(f_p) in each parameter = the executed VJPs. Reuse `attention_backward_is_gradient`, `norm_mlp_gradient_is_derivative` and the PreNorm `Grad` chain rule over l. | T1, P | 2000 |
| T5 | limit instance + network law | `Transformer/Limit.lean`, `NetLaw/Transformer.lean` | `transformer_adam_limit` = `Net.limit ∘ tfNet` + T3; law transport (`netLawD`) | A6, T3 | 600 |
| B1 | Adam alignment | `AdamNet/Align.lean` | `∫∫ adS₁(Σ_p L_p ξ R_p ξ') (Σ_p L_p ξ R_p ξ') > 0 ↔ 0 < Σ_pq E[L_pL_q] E[R_pR_q]`, plus the λ_min lower bound; `adS_const_hist : adS (fun _ : Fin (t+1) => g) = g/(|g|+ε)` | none, P | 300 |
| B2 | η = 0 is static | `AdamNet/Zero.lean` | lr = 0 ⇒ rows and moments of step t = step 0, and ownStar/η² at t = O_1 at t | A2, P | 250 |
| B3 | continuity in lr | `AdamNet/Cont.lean` | `limit_lr_seq` (executed at η_n → η₀ ≈ frozen at η₀) ⇒ `momStar_continuous_lr`, `ownStar_div_tendsto` | A5 | 1000 |
| B4 | parity (negative result) | `AdamNet/Parity.lean`, `Transformer/QK.lean` | generic: a measure-preserving sign flip of a set of matrices under which every frozen row is even or odd kills odd moments; `transformer_adam_qk_step1` | A5, T2 | 900 |
| B5 | init structure | `AdamNet/Support.lean`, `Transformer/Init.lean` | `support`: the frozen limit G-var of a slot of matrix m is a function of m's coordinates and earlier rows. `fresh_fwd_law`: step-0 forward uses of a fresh matrix are N(0, Gram(inputs)), independent of the rest (or via finite-width conditional LLN, `Blocks/CondLLN`). Gram PD and backward ξ_R correlation (§3.4 E). | A5, T2 | 2000 |
| B6 | witness | `Transformer/Witness.lean` | `transformer_adam_feature_learning` (§1.5) from B1–B5 | B1–B5, T5 | 400 |
| C1 | claims + generation | `tensor_engine/claims/adam_net.py`, `transformer_adam.py` | `python -m tensor_engine.claims --write`; `tests/test_claims_transformer_adam.py` checks the registration and the Lean strings | per landed item | 300 |

Parallel waves:
1. A1, T1, P1, B1.
2. A2, A3, A4, T2, T4.
3. A5, T3.
4. A6, T5, B2, B3, B4.
5. B5, B6.

A1 must be frozen before wave 2: its interface is the contract for six workers.

Each item gets a fresh reviewer plus the statement review (degenerate witnesses, hypotheses that fail at init, prose overstatement).

## 5. Realistic assessment (one long session, 4 cores, 15 GB, one heavy build at a time)
- **Likely done:**
  - P1, A1, T1, B1, B2;
  - A2 (mechanical generalisation of AttentionAdam.Step / Exec);
  - A3, A4 (ports of existing local lemmas).
- **Medium risk:**
  - A5: generic closeness by kind over a deep-embedded RE with dependent tag indices; the elaboration cost is unknown.
  - T2 and T3: a large but mechanical instruction table.
  - If A5 lands, `transformer_adam_limit` for every L, H, T is reachable in the session, and with it the main convergence claim.
- **Likely to stall:**
  - B3, missing `AdamNet.limit_lr_seq`: the closeness induction with a convergent parameter sequence. Not conceptually new, but every closeness lemma gains an η argument.
  - B5, missing `AdamNet.support` and `fresh_fwd_law`: the coordinate structure of GenX's frozen limit row map (`zG` / `thetaStarG`) at step 0, used only in single-instance form in `AttentionAdam/OutOne` (820 lines for one output sign).
  - The witness B6 depends on both.
- **Open beyond this task:**
  - W_Q / W_K own update at t ≥ 2. Missing: `transformer_dp1_nonconst` (limit dP_1 not constant across allowed keys at the witness). Small η needs a DERIVATIVE of the limit in η (own_Q,2 = O(η²)), not only continuity. That is a linearised-program lemma `AdamNet.lr_deriv`.
  - W_V, W_up and the block gains at every t: the transposed-use Gaussian-part variance (§3.4 E).
  - The depth-uniform Θ(1/L) lower bound (task 45).
  - The `scale_heads=True` regime (block programs, P0.7.2).
  - d_ff ≠ n.
  - Degree > 1 tests.
- **Fallback if A5 stalls:** a bespoke one-block instance cloned from AttentionAdam (embedding + gains + residual + MLP, any T, ~5k lines). It is mechanical and high-confidence, but it duplicates code against the generality rule. Recommend only if the generic route is blocked by elaboration cost, and say so in the PR.

## A1 interface (frozen)
Files `formal/TensorEngine/Proofs/AdamNet/Defs.lean`, `Exec.lean`; namespace `TensorEngine.Programs.AdamNet`
(defs under `Net.`; `open GenX AttentionAdam`). Variables: `{Tag Mat Vec : Type} [Fintype Tag]` (`[Fintype Vec]` for
the layout, `[Fintype Mat]` for the arrays), `(net : Net Tag Mat Vec)`. Read both files before starting.

### Changes to §3.2 and why
- `add` became n-ary `sum {k} (es : Fin k → RE)` (sums over positions/heads; matches `rowClose_sum`).
- `scl` reads a finite list of moment tags: `scl {k} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tag) e`, σ
  **pseudo-Lipschitz** (not just continuous): GenPL, JointPL of the ideal program and SCl all need it. Instances pick a
  σ regular on all of ℝ^k that agrees on the reachable range (RMS norm: `1/√(|m|+εN)`, finite-width ms ≥ 0).
- Matrix and vector gradients share one form `Outer` (Σ_p l_p r_p): readout `l = row z, r = scl ℓ' (cst 1)`,
  embedding column `l = row δx₀_p, r = cst x_pc`, gain `l = row δa, r = row x̂` (a product of two rows, which only
  ever enters through the bounded Lipschitz adS). `vmul v` requires `net.Bdd v` (constant init).
- The gauge is fixed by the IR (gradients are `mOuterW/(n√n)`, `vOuterW/n`): matrices lr `mlr/√n`, eps
  `meps/(n√n)`; vectors lr `vlr`, eps `veps/n` (`Net.step`). Engine exponents enter only through T2's data / P1.
- The layout and the program-side row functions are fixed here (Exec.lean), so A2, A3, A4 run in parallel.
- The width-n pass computes only matrix-use outputs and moments (`pass`, rank recursion); a row instruction is
  coordinate-local (`rowVal`) and shared verbatim by the program side (`reR = ev` with program readers). The executed
  identity is therefore three reader equalities (fb, mom, vpar).

### Defs.lean
```lean
inductive RE (Tag Vec) | row (a : Tag) | vpar (v : Vec) | cst (c : ℝ) | sum {k} (es : Fin k → RE Tag Vec)
  | scl {k} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tag) (e) | lip (g : ℝ → ℝ) (e) | bmul (g : ℝ → ℝ) (e e') | vmul (v : Vec) (e)
RE.eval (u m : Tag → ℝ) (w : Vec → ℝ) : RE Tag Vec → ℝ        -- scl: σ (m ∘ ms) * e;  bmul: g e * e';  vmul: w v * e
RE.Reads (P : Tag → Prop), RE.Reg (bdd : Vec → Prop)            -- Reg: scl σ PL, lip g Lip, bmul g bounded+Lip, vmul bdd v
inductive Ins (Tag Mat Vec) | fwd (k : Mat) (e) | bwd (k : Mat) (e) | row (e) | mom (e e')
structure Outer (Tag Vec) where P : ℕ; l r : Fin P → RE Tag Vec
structure Net (Tag Mat Vec) [Fintype Tag] where
  N : AttnNet.Numbering Tag; ins : Tag → Ins Tag Mat Vec; mgrad : Mat → Outer Tag Vec; vgrad : Vec → Outer Tag Vec
  vinit : Vec → Option ℝ  -- some c: constant; none: iid N(0,1)
  β₁ β₂ : ℝ; mlr meps : Mat → ℝ; vlr veps : Vec → ℝ
Net.WF : Prop := ∀ a, (net.ins a).Reads fun b => net.N.rk b < net.N.rk a
Net.Bdd v := (net.vinit v).isSome
structure Net.Reg : Prop  -- β₂pos, β₂lt, meps : ∀ k, 0 < meps k, veps, ins : ∀ a, (ins a).Reg Bdd, mgrad, vgrad (Outer.Reg)
Net.rowVal (fb m : Tag → ℝ) (w : Vec → ℝ) : Tag → ℝ   -- row: eval on earlier rows; fwd/bwd: fb a; mom: 0
Net.ev fb m w e := e.eval (net.rowVal fb m w) m w
Net.pass (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) : Tag → (Fin n → ℝ) × ℝ
Net.fbW W w b : Fin n → ℝ;  Net.momW W w b : ℝ;  Net.reW W w e : Fin n → ℝ
Net.mOuterW W w k i j := Σ_p reW (l p) i * reW (r p) j;  Net.vOuterW W w v i := Σ_p reW (l p) i * reW (r p) i
Net.acfg (ε) : AdamMlp.Cfg   -- β₁ β₂ ε of the net
accUpd (c : AdamMlp.Cfg) (t) (g : ℕ → ℝ) := Σ_(s : Fin t) AdamMlp.adS c fun r : Fin (s+1) => g r
structure State (Mat Vec) (n) where mat : Mat → MatrixState n n; vec : Vec → MatrixState n 1   -- .W, .w
Net.initVec g, Net.init W₀ g, Net.step s S (shipped matrixStep per group), Net.run W₀ g : ℕ → State
```
Lemmas: `RE.eval_congr`, `Net.rowVal_congr`, `Net.ev_congr` (under WF, reads below rank r), `Net.rowVal_row`,
`Net.pass_fwd/pass_bwd/pass_mom` (under WF: `pass a = (Ops.linear(T) (1/√n) (W k) (reW W w e), 0)`, `(0, Σ_i reW e i
* reW e' i / n)`), `Net.pass_row`, `accUpd_congr`; one `example` checks a 3-instruction forward pass against `Ops`.

### Exec.lean
```lean
Net.run_W (hn : 0 < n) t k i j : (net.run W₀ g t).W k i j = W₀ k i j - net.mlr k / √n *
    accUpd (net.acfg (net.meps k)) t fun r => net.mOuterW (net.run W₀ g r).W (net.run W₀ g r).w k i j
Net.run_w (hn : 0 < n) t v i : (net.run W₀ g t).w v i = net.initVec g v i - net.vlr v *
    accUpd (net.acfg (net.veps v)) t fun r => net.vOuterW (net.run W₀ g r).W (net.run W₀ g r).w v i
-- layout: vslot v ∈ [0, |Vec|); slot a t := |Vec| + t|Tag| + N.idx a; K T := |Vec| + (T+1)|Tag|
Net.lab : ℕ → Option (Tag × ℕ);  lab_slot, lab_vslot, vslot_lt_slot, vslot_lt_K, slot_lt_K (t ≤ T),
  slot_lt_slot_step (r < t), slot_lt_slot_rk (rk b < rk a)
-- program row (u z : ℕ → ℝ: G-vars, events by slot)
Net.fbR u z t b   -- fwd/bwd k: u (slot b t) - mlr k * z (slot b t); else 0
Net.momR z t b    -- mom: z (slot b t); else 0
Net.initR u v     -- some c: c; none: u (vslot v)
Net.vparR u z v t -- = initR u v - vlr v * accUpd (acfg (veps v)) t (vOuterR u z v)   (vparR_eq)
Net.reR u z t e := net.ev (net.fbR u z t) (net.momR z t) (fun v => net.vparR u z v t) e
Net.vOuterR u z v t, Net.mOuterR k r u z u' z', Net.kern k t u z u' z' := accUpd (acfg (meps k)) t (mOuterR k · u z u' z')
Net.phiR u z j    -- matrix use at (a,t): reR u z t e; else 1
Net.psiR u z j    -- mom (a,t): reR t e * reR t e'; else 0
Net.oP k := (mgrad k).P;  Net.iA r p, Net.iB r p, Net.iC t P : Fin (t*P + t*P + 1)
Net.oRow k (tr : Bool) e t u z : Fin (t * oP k + t * oP k + 1) → ℝ  -- own factors (l if ¬tr, r if tr), other, input
Net.oQ k t x y := accUpd (acfg (meps k)) t (r ↦ Σ_p x (iA r p) * y (iB r p)) * y (iC ..)
oRow_iA, oRow_iB, oRow_iC;  oQ_fwd : oQ k t (oRow k false e t u z) (oRow k false e t u' z') = kern k t u z u' z' * reR u' z' t e
                            oQ_bwd : oQ k t (oRow k true e t u' z') (oRow k true e t u z) = kern k t u z u' z' * reR u z t e
-- arrays
Net.nMat T := |Mat| + K T + 1;  Net.matIdx T k;  Net.freshIdx T j;  Net.pMat T : ℕ → Fin (nMat T);  Net.pTr : ℕ → Bool
Net.W0 T Ws k := blk Ws (matIdx T k);  Net.g0 T Ws v := Ops.linear (1/√n) (blk Ws (freshIdx T (vslot v))) (fun _ => 1)
Net.exRun T Ws t := net.run (net.W0 T Ws) (net.g0 T Ws) t
```

### A2 (`AdamNet/Prog.lean`, `ExecEq.lean`): define, then prove
```lean
def Net.execZ {n} (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ   -- executed events, recursion on e (as AttentionAdam.execZ):
  -- lab e = some (a,t), ins a = fwd k e₀: i ↦ (Σ_j oQ k t (oRow k false e₀ t (A i) (Z i)) (oRow k false e₀ t (A j) (Z j))) / n
  -- bwd k e₀: i ↦ (Σ_l oQ k t (oRow k true e₀ t (A i) (Z i)) (oRow k true e₀ t (A l) (Z l))) / n;  mom: (Σ_l psiR (A l) (Z l) e)/n;  else 0
def Net.Xexec : GenX.InMap := fun a G j => net.phiR (eg (G j)) (fun e => net.execZ (fun i => eg (G i)) e j) a
abbrev Net.aA T Ws : Fin n → ℕ → ℝ := fun i => eg (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n (net.K T) Ws i)
abbrev Net.aZ T Ws : Fin n → ℕ → ℝ := fun i e => net.execZ (net.aA T Ws) e i
theorem Net.aA_col (hwf : net.WF) {j} (hj : j < net.K T) (i) : net.aA T Ws i j = (if net.pTr j then
    Ops.linearT (1/√n) (blk Ws (net.pMat T j)) (fun l => net.phiR (net.aA T Ws l) (net.aZ T Ws l) j)
  else Ops.linear (1/√n) (blk Ws (net.pMat T j)) (fun l => net.phiR (net.aA T Ws l) (net.aZ T Ws l) j)) i
theorem Net.aZ_fwd {a k e₀ t} (h : net.ins a = .fwd k e₀) (i) : net.aZ T Ws i (net.slot a t) = (∑ j, net.oQ k t
    (net.oRow k false e₀ t (net.aA T Ws i) (net.aZ T Ws i)) (net.oRow k false e₀ t (net.aA T Ws j) (net.aZ T Ws j))) / n
theorem Net.aZ_bwd (h : net.ins a = .bwd k e₀) (i) : net.aZ T Ws i (net.slot a t) = (∑ l, net.oQ k t
    (net.oRow k true e₀ t (net.aA T Ws i) (net.aZ T Ws i)) (net.oRow k true e₀ t (net.aA T Ws l) (net.aZ T Ws l))) / n
theorem Net.aZ_mom (h : net.ins a = .mom e e') (i) :
    net.aZ T Ws i (net.slot a t) = (∑ l, net.psiR (net.aA T Ws l) (net.aZ T Ws l) (net.slot a t)) / n
theorem Net.aA_vslot (v i) : net.aA T Ws i (net.vslot v) = net.g0 T Ws v i
theorem Net.exec_eq (hwf : net.WF) {T t : ℕ} (ht : t ≤ T) {n} (Ws : Idx (net.nMat T) n → ℝ) (i : Fin n) :
    (∀ b, net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i = net.fbR (net.aA T Ws i) (net.aZ T Ws i) t b) ∧
    (∀ b, net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w b = net.momR (net.aZ T Ws i) t b) ∧
    (∀ v, (net.exRun T Ws t).w v i = net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t)
theorem Net.reW_exRun (hwf) (ht : t ≤ T) Ws e i :
    net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i = net.reR (net.aA T Ws i) (net.aZ T Ws i) t e
```
Route: causality (`execZ_congr`, `phiR_congr`: slot j reads below j; use the `slot_lt_*` lemmas and `rowVal_congr`),
then strong induction on t: `run_W`/`run_w` + `oQ_fwd/bwd` + `Prog.act_of_entry`/`actT_of_entry` + `pass_*`.

### A3 (`AdamNet/RowCalc.lean`): `{M K} {A Z A' Z' : GenX.Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ}`,
`(hL : GenX.RowsLLN GenX.GenPL A' Z' U Zs)`
```lean
theorem Net.genPL_reR (hreg : net.Reg) (t) {e} (he : e.Reg net.Bdd) : GenPL fun u z => net.reR u z t e
theorem Net.genPL_vparR (hreg) v t : GenPL fun u z => net.vparR u z v t
theorem Net.genPL_phiR (hreg) j : GenPL fun u z => net.phiR u z j;   Net.genPL_psiR (hreg) j (same)
theorem Net.genPL_oRow (hreg) k tr {e} (he : e.Reg net.Bdd) t c : GenPL fun u z => net.oRow k tr e t u z c
theorem Net.bdd_vparR (hreg) {v} (hv : net.Bdd v) t : ∃ B, ∀ u z, |net.vparR u z v t| ≤ B
theorem Net.close_vparR (hreg) (hL) v t (hinit : RowClose A Z A' Z' fun u _ => net.initR u v)
    (hfac : ∀ r < t, ∀ p, RowClose A Z A' Z' (fun u z => net.reR u z r ((net.vgrad v).l p)) ∧
      RowClose A Z A' Z' (fun u z => net.reR u z r ((net.vgrad v).r p))) :
    RowClose A Z A' Z' fun u z => net.vparR u z v t        -- bounded Lipschitz adS of products (close_blip_mul)
theorem Net.close_reR (hreg) (hwf : net.WF) (hL) (t) {r : ℕ}
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => net.fbR u z t b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : InProb.RV M, InProb.SCl α α' ∧
      (∀ n Ws i, net.momR (Z n Ws i) t b = α n Ws) ∧ ∀ n Ws i, net.momR (Z' n Ws i) t b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => net.vparR u z v t)
    {e} (he : e.Reg net.Bdd) (hr : e.Reads fun b => net.N.rk b < r) : RowClose A Z A' Z' fun u z => net.reR u z t e
```
(`RowClose` = `GenX.RowClose`; GenPL proofs need no WF: the rank guards are static.)

### A4 (`AdamNet/Ideal.lean`, `Consistent.lean`)
Outer functions: `abbrev Net.OuterFns := Tag → (k : Mat) → (t : ℕ) → (Fin (t * net.oP k) → ℝ) → ℝ` (only k = the
matrix of tag a is read; indexing by k avoids casts); `Of a k t` is a function of the row's own factors, the first
`t * oP k` coordinates of `oRow` (`Fin.castAdd 1 (Fin.castAdd (t * oP k) c)`).
```lean
def Net.idealZ (Of) (u m : ℕ → ℝ) : ℕ → ℝ   -- use (a,t) of k: Of a k t (own part of oRow k tr e t u (idealZ ..)); mom slot j: m j; else 0
def Net.idealPhi Of k m u := net.phiR (eg u) (net.idealZ Of (eg u) (eg m)) k;   Net.idealPsi (psiR, same)
def Net.thStar T Of := GenX.thetaStarG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) (net.K T)
def Net.uStar T Of ξ := eg (GenX.zG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.K T) (net.thStar T Of) ξ)
def Net.mStar T Of : ℕ → ℝ := fun b => GenX.pg (net.thStar T Of) 4 b b
def Net.zStar T Of ξ := net.idealZ Of (net.uStar T Of ξ) (net.mStar T Of)
def Net.Consistent T Of : Prop;  def Net.OuterPL Of : Prop := ∀ a k t, ∃ L, PseudoLipschitz (Of a k t) L 0
def Net.Ostar T : net.OuterFns
theorem Net.consistent_star T : net.Consistent T (net.Ostar T)
theorem Net.outerPL_star (hreg) T : net.OuterPL (net.Ostar T)
theorem Net.jointPL_idealPhi (hreg) (hO : net.OuterPL Of) : GenX.JointPL (net.idealPhi Of);  jointPL_idealPsi (same)
theorem Net.oQ_regular (hreg) k t : (∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (net.oQ k t) L B) ∧ ∃ B L, 0 ≤ L ∧ Outer.Regular (net.oQ k t) B L
theorem Net.idealZ_use (hcons : net.Consistent T Of) {a t k e tr} (ht : t ≤ T) (h : a is a use of k on e, tr = transposed) (u m) :
    net.idealZ Of u m (net.slot a t) = Outer.outerLim (stdPi (net.K T))
      (fun ξ => net.oRow k tr e t (net.uStar T Of ξ) (net.zStar T Of ξ)) (net.oQ k t) (net.oRow k tr e t u (net.idealZ Of u m))
```
(the last is exactly `RowsLLN.outer_close`'s `hI`; mirror AttentionAdam.Ideal / Consistent / OuterForms / PL.)

### A5 (`AdamNet/Close.lean`, `Limit.lean`)
```lean
theorem Net.mom_limit (hreg : net.Reg) (hwf : net.WF) {T t : ℕ} (ht : t ≤ T) (a : Tag) :
    InProb.ToConst (M := net.nMat T) (fun n Ws => net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a)
      (net.momR (net.mStar T (net.Ostar T)) t a)
theorem Net.avg_limit (hreg) (hwf) {T D : ℕ} (sel : Fin D → RE Tag Vec × ℕ) (hsel : ∀ d, (sel d).1.Reg net.Bdd ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    InProb.ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun d => net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n)
      (∫ ξ, f (fun d => net.reR (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ) (sel d).2 (sel d).1)
        ∂(stdPi (net.K T)))
```
(C1 = `mom_limit`; C2 = `avg_limit`, a field is any regular RE, e.g. `.row a`, `.vpar v`; C3 (A6) is the own update
`(1/n) Σ_j kern …` average, read off `oQ`.) Route: `Good B` over slots (columns, events, moments below B), `good_succ`
by slot kind (placeholder/G-var via `GenX.rows_close`; use event via `outer_close` + `oQ_regular` + `idealZ_use`;
moment via `avg_mul_close` + `toConst_avgI`), A3 for the row functions, A2 to transfer.

T2 builds `tfNet c : Net Tag MatId VecId` (numbering by `AttnNet.Numbering.ofKey`), `tfNet_wf : (tfNet c).WF`,
`tfNet_reg : Reg c → (tfNet c).Reg`; T3 equates the Ops network with `pass` via `pass_*` / `rowVal_row`.
