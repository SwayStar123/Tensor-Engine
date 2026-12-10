# P450 follow-ups 3, 5, 6, 7: implementation specs v3 (after the onset and trained-CLT research)

Base: PR #670 after its fix round (anchors as v2 at 3920fc8edf; REF-B's at ae61eb248a); P450, P452 Tn, R-Tn, A# as v2.
RES §n = `results/research/onset_open_problems/RESULT.md`; REF-A / REF-B = `results/audits/onset_referee_{A,B}.md` (win
over RES); CLT §n = `results/research/trained_clt_release/RESULT.md` under its referee REF-CLT =
`results/audits/trained_clt_release_referee.md`. **Δ3[src]** marks a change from v2 (v2's Δ marks dropped); "v2 wording"
= `p450_followups_v2.md`'s text.

## 0. Conventions and shared decisions

- **Steps and alignment.** As v2 (step k reads θ_{k−1}; (LA); K_S; `onset._recurrence` :1330 assumes K_S ⊇ {2, 3, …}).
- **Fresh batches (FB).** Given the data δ the run is a P450-class program P_δ (P452 T3 Lemma 1.1); fixed-batch theorems
  (T1c Thm 1, M4, MM, P452 T1, T5) are not about P_δ. K_S = ∅ only from premises holding ν-a.e. (Prop 4.1), i.e.
  ν(Z_ex) = 1; a zero on a data event is a data probability, never ∅, never CLT-read. **Δ3[RES §5, REF-A 1.4, 2.2]**
  Small lr is an interval: Z_ex ⊆ Z = {first-order coefficient 0 or undefined} ∪ E_CB^c (class-balance failures; for
  sign, Lion, Muon, ε → 0 Adam, not SGD or H_ε Adam). p_k(t) ≤ 1 − ν(Z_ex) at every t; liminf_{t→0} p_k ≥ 1 − ν(Z) (NA_t
  off Z, else "(LA) up to ε"); lim = 1 only if ν(Z) = 0. Finite support: a data-uniform t₀ exists, but neither t₀ nor C
  in p_k ≥ 1 − ν(Z) − Ct is computable: print none. Continuous ν: no uniform t₀; Ct only under `UNIFORM_MARGIN` (P452 T3
  Ex 1.6 attains C = 2.4504).
- **ν input (new). Δ3[REF-A "ν input", R7 S-4]** Default: a symbolic report per cell listing the certified exact-zero
  predicates (an unseen token among the (k−1)·B·P_in slots; a decoupled read; label balance; V = 2 opposing batches in a
  readout-only graph; constant-kernel sign parity at odd k) and the certified-nonzero classes. "k ∈ K_S a.e." only from
  an a.e.-valid certificate or a named Stated premise, never stated where a certified Z_ex event has positive mass under
  every nondegenerate finite-support law: the cell reads "aligned except on <event>" (undetermined for `Orders.first`),
  never ∅. Optional: a user-declared iid finite-support token law (π, B, P_in), an assumption, never estimated; the core
  computes class-level closed-form masses (exact rationals for rational π) and the interval, every atom without a nonzero
  certificate counted in Z. Non-iid corpora: no number.
- **Lemma G. Δ3[RES §1, R7 S-9]** A first-order coefficient is a polynomial in the group lr multipliers η̂; "a.e. η̂"
  removes cross-group coincidences only, is vacuous on a tied ray, and is only ever Stated, never a certificate.
- **D0: K_S moves attainment, not the upper reading, unless `TRAINED_CLT` licenses a CLT read** (R2-B Prop 4.4).
  Licensed: (i) R2-B Thms 1, 3's row-wise class, per draw by P452 T3 Prop 6.1; (ii) AdamW at fixed relative ε̃ > 0 (P452
  T4a Thm A, T4b Thm B) under (C1) every growing matrix iid N(0, σ²/n) or zero init, fixed ratios of growing dims; (C2)
  every kernel SGD ± mom ± wd, Muon, or bias-corrected Adam(W) whose ε has its training gradient's width exponent; (C3)
  every map PC^{1,1}; (C4) (RS) at every MatMul and step; (C5) width-free constants, fixed K and batch, **Δ3[REF-CLT §6]
  n ≫ Q** (Q = B·T·K); **Δ3[REF-CLT §1, fix 3] (C6), a structural graph test: no fixed-fan-out output enters an
  O(1)-acting map (a scale-invariant op over a non-growing axis, e.g. a norm over a fixed-dim KV / latent; a selection;
  a Q_ε update at e1 ≤ 0, e1 = ½ − γ, ε_n/s_n = n^{−γ}).** Where (C6) fails, reads depending on the init environment ξ
  have a random limit: exponents survive (quenched; attained iff P(Θ̊(ξ) = 0) = 0), D0 never licenses them, and
  `RANDOM_LIMIT_ENVIRONMENT` reads them at n^{−½} around Θ̊(ξ) (CLT §3.11 Theorem RE, CONDITIONAL on [H0], [H-T], [H-W]
  piecewise analytic, [H-N]; gaps: Lemma E1 needs J ≤ n independent queries, Lemma T omits transposed constraints, DCT
  gives convergence in law and O_P only). (ii)'s FB lift: scalars proved (CLT §3.7), vectors COND on (T), stated. A
  MatMul input moved only by damped zero-limit-gradient sources fails (RS). Sign, Lion or H_ε on a hidden matrix:
  matrix–vector sums can be n^{−¼} (P452 T4b CE1 step 6, R-T4). **Δ3[REF-B CE1]** Kept: RES §7's "misattribution" is
  wrong; scalar sums are n^{−½}log n (CE1), vector rms n^{−1/(4m)} at order-m zeros is a heuristic. Elsewhere aligned.
- **ε rule.** As v2 (size ε at or below the exact order of each step's leading history entry, never at an upper-bound
  reading; regimes (a) ε ≪ σ, (b) ε ≍ σ, Lion always (a); "3, D" needs (c) or (d), type T, a training-scale competitor and
  a nonzero step-2 limit). **Δ3[REF-B (d), R7 S-2]** A falling step's cap or Thm O10.1(i) reading, and every gradient
  downstream of an unattained reading, is upper-only (#670 fix round): ε is never sized at it (`EPS_DAMPED_ONSET`).
- **Constants.** As v2 (per t₀(k, δ) and constant region; `SMALL_LR_SUPPORT`; under FB thresholds depend on δ).

## Task 3: alignment premises (3a) and ε at the exact order (3b)

**Implements.** As v2; Δ3 RES §7 (Thms O10.2, O11), REF-B O11.
**Code sites.** As v2, minus `calculus.FALLING_STEP` / `onset._step_order` (landed in #670).
**Landed in #670's fix round, not here. Δ3[REF-B O10 fix 1–5, RES Thm O10.1]** Under matched memory (every momentum
entry in the damped statistic, refreshed every step) the largest falling step is C_m·K(d,p)·ε^{d/p}, sharp (C_m² =
Σa_l²/b_l over the bias-corrected filters, 1 iff a = b; K = (−d)^{−d/p}(1−d)^{−(1−d)/p}). A transform predicate decides
matched memory (Kronecker: `every == 1` and (β₁ = 0 or β₂ > 0)); without it `_step_order` reads Thm O10.1(i)
(`+ (G_max − eps_at)`, G over all earlier steps) or refuses. A cap read is upper-only unless attained; its downstream
gradients join the unattained set (no ε sizing, no attainment claim). `FALLING_STEP`: "≤ C_m·`falling_step_cap`"; under
hybrid memory (1 − β₂ = c/H) it states the H^{½} factor. Plants: Kronecker(½, ½, every = 10), gradient growing in the
refresh window (fault); every = 1 under C_m·K·ε^{d/p} (clean); β = (0.9, 0), every = 1, falling gradient (fault).
**Decision 3a.** As v2 (in-law sources, `EPS_DAMPED_ONSET` on a refused sizing, `IN_LAW_ALIGNMENT`, `SMALL_LR_SUPPORT`).
**Decision 3b.** Python; ε rows are R0 rule instances. A first-generation source with v > 0 has the CLT order. **Δ3[RES
Thm O10.2, R6]** Thm Z: a smooth function of first-generation scalars whose first non-vanishing full differential has
order j (nonzero on supp Σ) has degree j/2 (products and loss zeros included); a kink of density exponent κ gives
(1 − κ)/2. Second generation, first read: max(ord d_n, −½) off a tie; at ord d_n = −½ the regime is undetermined unless
lim √n d_n is derived. From step 3 a memoryless reader of an atomic source sees an event-valued leader (CE-S): regime (a)
with the atom. Row cells: degree 0 or ½ per cell, rms = max over positive-mass cells, a label per cell. Outer step-1
matrix entries: c_n's label. No exact order, `EPS_DAMPED_ONSET`: ties, CLT-cancellation zero variance (∇F ⟂ supp Σ),
matrix sources after a discontinuous level. Cross-entropy with a label: exact (P452 T1 E2); other loss inputs state
`UNIT_LOSS_GRADIENT`. ε's exponent moves only where an exact order below every reading is derived.
**Stated.** `TRAINED_ALIGNMENT`, `SMALL_LR_SUPPORT`, `EPS_DAMPED_ONSET`, `INIT_KINK_DENSITY`: v2 wording.
`IN_LAW_ALIGNMENT`: v2 wording through "Lion keeps atoms at every eps;", then **Δ3[RES Thm O11, REF-B O11, R7 S-3]**: "in
(b) sign and Adam (beta2 > 0) have no atom at steps 2, 3, with fresh batches too, unless beta1 = 0 and two batch
gradients are exactly antiparallel (atom mass 1); Lion's atom is arccos(rho_L)/pi at every eps; the mass is not uniform in
eps~ (near arccos(r12)/pi within O(eps~) of 0). Proved in P452 T5's Model F at k = 3 when |r12| < 1 (assumed); assumed for
other in-law sources. (b) holds only where the leader's exact order equals eps's. Its orders hold in law."
**Plants.** As v2. Δ3[RES §7] faults: a second-generation tie at ord −½ given a regime label (clean: undetermined); an
order-2 Thm Z source read at degree ½ (clean: 1); FB, β₁ = 0, antiparallel batch gradients claimed atom-free.
**Validation.** As v2. Δ3[REF-B O11] Model F, FB, (b), k = 3: no atom for sign and Adam (0.9, 0.999); β₁ = 0 with
ĝ₂ = −ĝ₁: mass 1; Lion (0.9, 0.99), r̂ = 0: 0.4714.
**Release models.** No exponent moves. `IN_LAW_ALIGNMENT` at routers (V4.1, K3), mHC scalars (V4.1), AttnRes logits (K3),
regime (b), its FB clause assumed. **Δ3[REF-CLT §2]** Attention only where the derivation's score init order vanishes:
not Llama (head_dim 64 fixed, per-head qk rms_norm, scores0 = 1: H_unif false), nor V4.1 / K3's per-head queries. No
`SMALL_LR_SUPPORT`, no new `UNIT_LOSS_GRADIENT`. **Size:** M (~300 src, ~280 test lines, docs, goldens).

## Task 5: the K_S rule

**Implements.** As v2; Δ3 RES §§1, 3–6, 8; REF-A; REF-B O9; REF-CLT.
**Code sites.** As v2 (`alignment_steps.py`, `sum_cells`, `support`, `Transform.step_class` / β / `kernel_class`,
`unaligned_sums`, `Orders.first` :807, placement, `NEVER_ALIGNED` → `Derivation.decided`, `measurable.py`,
`check_homogeneity`), except **Δ3[REF-A 1.1]** v2's step multiplier c_m becomes the linear history filter W_{k−1,l}
(SGD family only; none for sign, Adam, Lion, Muon). Δ3 new `tensor_engine/data_events.py` (§0's ν report).
**Decision,** per sum S (a growing-axis contraction) and step k = 2 … fixed point.
1. **Exact zero, k ∉ K_S:** as v2 (zero flag, or disjoint supports on every data region). **Δ3[RES §5]** Supports per
   coincidence pattern by a semiring: gather, attention = union over the causal prefix, SwiGLU identity, a relu / GELU
   MLP adds a common class ⊤, BOS and absolute positions meet everything.
2. **K_S = ∅** only from a.e.-valid certificates (ν(Z_ex) = 1): C1, C2 under the FB premise, C6, tight coefficients,
   Lemma F, C8 if its identity holds for every δ, each through item 8's gate (Δ3[RES §6]); C3, M4 removed; never the v2
   list (zero jet, sign-type level-1 zero, D2, generators, a first-order zero on a data event). Adam there: Θ(t²) on
   proportional histories (T3 Rem 3.6); **Δ3[REF-A 3.3]** at ε̃ = 0 a t²log(1/t) term (coefficient h′(r)(…), (a₂ −
   b₂)Θ_x at r = 1) only on draws whose per-row init gradients are proportional across steps and whose O(t) changes are
   not, a data event under FB; distinct FB contexts have a jet.
3. **Mean-type. Δ3[RES §§6, 8, REF-A 4.4–4.5, REF-B O9]** Zero-mean **symmetric** independent readout (a two-point law
   gives E sign = 2/27): C2 on the step-1 tangent gives 2 ∉ K_S, every step class, only through item 8 (relu with decay:
   ρ̄₂ = −λσ_h/√(π(‖x‖₁² + λ²σ_h²)) ≠ 0; odd φ keeps it, over-revoked, sound). k = 3 in MM (B = 1, relu gate, iid
   relu-Gaussian columns, ε = 0) under `FROZEN_COLUMNS`: 3 ∈ K_S by a sign-pattern certificate (each term one sign; the
   Gram its nonvanishing term needs positive definite: pairs rational r > −1, triples rational leading minors of Σ_X; the
   pairwise test is unsound, Z* = (Z₁ − Z₂)/√2) for sign, Lion (every Σ_X ≻ 0), SGD, Adam at μ = y₂/y₁ < 0 or (b = 0,
   β₂ ≥ β₁²). Adam, μ > 0, b > 0: `MEAN_K3_DATA` per label-ratio atom μ₀ with a witness Θ_A(·, μ₀) ≢ 0; the all-ones
   witness fails at μ₀ = β₂/β₁ (e.g. μ₀ = 1, β₁ = β₂): undetermined there. t²log(1/t) terms count as nonzero. Sign
   descent k ≥ 4: same-label-sign event only. Z_ex: EZ1 antipodal read; EZ2 (Lion, b = 0, ξ* ∈ cone{ξ₁, −ξ₂}). Muon,
   Adam / Lion at k ≥ 4: undetermined.
4. **⟨y, dy⟩ at a normaliser (5c).** Degrees from y to the **logit vector** z; p = 0: ∅ (C1). **Δ3[RES §3, REF-A 1.1–1.4,
   3.1–3.4, 4.1–4.2, R7 S-8] p = 1:** Thm O1.1 (on E_CB, FB; sign, Adam (H_ε), Lion, Muon, SGD ± heavy-ball / dampened /
   Nesterov; untied iid zero-mean independent readout, y_u feeding only z_u [N]; Tier 1): S_u(θ_{k−1})/t → c_{u,k}(δ) =
   ⟨χ̊_u, T_u⟩ (√n t → ∞), χ̊_u = 1/V − e_{ℓ_u}, **T_u = −Σ_p η̂_p E[∂_p z_u · Σ_{m<k} U_*^{p,(m)}]**; SGD family only:
   Σ_m U_*^{(m)} = Σ_l W_{k−1,l}G₀^{(l)}, heavy ball W_{k−1,l} = (1 − β^{k−l})/(1 − β). NA₀(ii) by class balance (CB), an
   integer test. Thm O1.2: Σ_ℓ c(ℓ) = 0; c depends on δ only via the coincidence pattern and label partition; SGD family
   c = −Σ_l W_{k−1,l}Σ_{u′∈B_l}Θ(u,u′)(δ_{ℓ_uℓ_{u′}} − 1/V); k = 2, B·T = 1: c = −G(ℓ_u, ℓ₁)A(u,1). NZ(u,k): k ∈ K_{S_u}
   only from (i) Thm O1.3 under stated (AN) (continuous ν: SGD ± mom under (AN-Θ); memoryless sign at B·T = 1 and plain
   SGD when V ∤ (k−1)BT, a constant label-free kernel only) or (ii) an exact rational / interval enclosure of Thm O1.2's
   sum excluding 0. Z_ex: Z1 (decoupled read, mean-zero read features; **empty with BOS**, an additive position table, a
   non-centred activation or a bias: empty on the release LMs); V = 2 opposing batches **only in a readout-only graph**.
   Z, not exact: weighted label balance (SGD family; sign at B·T = 1), rational-kernel coincidences (labels (1, 2, 2)),
   V = 2 with a trained upstream tensor, E_CB^c. Never ∅; "no zero pattern ⇒ k ∈ K_S" is unsound. Else undetermined,
   `LOGIT_FIRST_ORDER`. **c = 0:** λ₂ = ⟨χ̊, w₂⟩ + Var_U(w) ≠ 0 certifies (enclosures of w, w₂: class R or zero-init
   readout at k = 2, no decayed tensor in z's cone; `SECOND_ORDER_JET` decided); k = 2, V = 2, c = 0 there: dead at every
   t (Z_ex); λ₂ = 0 or Pw = 0: undetermined (Ex A, Ex C). **Decay:** Thm O3.1 proved given T1c (A), Tier 1: decoupled
   lr-coupled decay (a = 1 − tη̂λ, [N]) with an untied independent zero-mean readout leaves c_u and "c_u ≠ 0" unchanged,
   so decided checks replace `DECAY_DESCENT`; tied heads undetermined (the single-token term −γ_E(φ + Var_p)(z̄₀) is
   level 0); coupled L2 undetermined.
5. **ΔW·x, ΔWᵀ·dz, own-W φ change, residual adds, vector gates:** `INIT_NONATOMIC`'s clause per k, as v2 (Lion needs
   NA₀^FB; vector gates need (RS_lim)). **Δ3[RES Thms O8.2–O8.5, REF-A 2.1, 2.3]** Untied embedding row, any optimizer:
   absent from the N = (k−1)·B·P_in training slots ⇒ zero (decay included, read as item 8's trained part); Σπ_j(1−π_j)^N
   (iid slots independent of the read token) is a **lower bound** on ν(Z_ex): seen rows can be exact zeros (zero-init
   readout at k = 2, a balanced class). Z_ex also: a centred read column independent of every training column; Gaussian
   columns, k = 2, sign / Lion / Adam(Q_ε̃) with Σ_u χ̊_u C_u r_u = 0 in L²; constant-kernel cells (sign on a scalar:
   mass C(k−1,(k−1)/2)2^{−(k−1)} at odd k; Lion at every β), never `INIT_NONATOMIC`. Overlap ⇏ ρ̄ ≠ 0 (V = 2, labels 1, 2
   on one token) except an LM head whose read label is unused in training, or K_ρ ≻ 0. Nonzero classes: SGD ± mom, any k,
   B, atomless labels, one trained factor; k = 2 sign-type, Gaussian columns. Masses are class-level over the coincidence
   partition, not a Bell(M) list. Other atoms: Z, or Stated `PATTERN_NONZERO`.
6. **In-law cells:** 2 ∈ K_S in law; k ≥ 3 undetermined, atom as in `IN_LAW_ALIGNMENT`. 7. **W₀·Δx_built:** never ∅.
8. **Decay (new). Δ3[RES §6, REF-A 4.1, 4.3, "DECAY_FREE"]** Read a matrix's trained part W_{k−1} − a^{k−1}W₀ (the literal
   change reads unaligned, C4). Revoke every parity or zero certificate whose factor's dependency cone (forward inputs;
   for backward factors every tensor to the loss) holds a decayed tensor, unless `DECAY_FREE`: per equal-rate class (same
   lr group and decay, so η̂_pλ_p equal structurally) the factor has exact joint degree 0 in that class. The per-class
   condition is the exact one (x = W₁e + W₂e at one rate keeps y₁ = y₀; RES's per-tensor necessity is wrong). Exact
   degrees only: a degree resting on a stated slot (RMSNorm at ε_norm > 0 under `NORM_EPS_NEGLIGIBLE`) revokes. Mixed
   degrees refuse; else Stated `DECAY_TANGENT`. y₁ = y₀ also needs ε_norm = 0 and an undecayed final gain (else y₁ ∝ y₀).
**Lean vs Python.** As v2: (a) support facts per data pattern (item 1's semiring); (b) C2 over GF(2)^P; (c) degree
composition to z; (d) C6, Lemma F, tight coefficients; (e) `trainedCltClass`, refusing (C4) on damped-only inputs and
**Δ3[REF-CLT fix 3]** (C6) by its graph test. Δ3: (f) Thm O1.2 and λ₂ enclosures excluding 0, (CB), histogram and
label-sign equalities; (g) the MM sign-pattern certificate; (h) `DECAY_FREE`; (i) class-level masses for a declared law.
Without the core: undetermined, stated.
**Stated / decided (exact wording).**
- `INIT_NONATOMIC`, v2 wording except **Δ3[RES §§3, 5, REF-A 1.4]** NA0(ii) and the last sentence: "each trained tensor's
  active-set gradient sums are nonzero unless the active set holds only position classes of identical law with a uniform
  label histogram (class balance, NA0(ii)) ...; and for each step k the ratio rho_*^(k)(delta) (P452 T3 Thm 2.1) is
  nonzero off the data events listed with the cell. Then step k's sum is aligned with probability at most 1 - nu(Z_ex)
  at every base lr and at least 1 - nu(Z) as the base lr goes to 0; no base lr is uniform over continuous data (P452 T3
  Ex 1.6)." Not stated on constant-kernel cells.
- `TRAINED_CLT`, v2 wording except **Δ3[REF-CLT §6, fix 3]**: "Assumed: (RS) where not refused, the fresh-batch lift for
  vectors, and many more width units than queries per step (n >> Q). Not licensed under sign, Lion or eps-free Adam on a
  hidden matrix (n^-1/4, P452 T4b CE1), for a zero on a data event, or for a read depending on the init environment
  (C6), which `RANDOM_LIMIT_ENVIRONMENT` reads."
- New `RANDOM_LIMIT_ENVIRONMENT` Δ3[REF-CLT §§1, 3]: "a read depending on the init environment xi (a fixed-fan-out output
  normalised over its fixed dimension, router ties at init, a router step with eps at or below its CLT gradient) has a
  random limit Theta(xi): its exponent is read per draw (attained if Theta(xi) != 0 almost surely) and it fluctuates at
  n^-1/2 around Theta(xi) in law, not in mean (Theorem RE: at most n independent queries, frozen programs per xi in T4a's
  class, piecewise-analytic walls, eps_norm negligible at init; transposed queries not covered)."
- New Stated Δ3 (RES / REF-A wording): `LOGIT_FIRST_ORDER` (5c p = 1; only where no certified exact zero has positive
  mass): "for almost every draw, class balance (CB) holds and c_{u,k}(delta) != 0; false for token data when a decoupled
  read, weighted label balance, V = 2 opposing batches, a (CB) failure or an uncertified kernel coincidence has positive
  probability". `PATTERN_NONZERO`: "every positive-mass pattern outside Z_ex and the undefined or in-law events has
  rho_*^(k) != 0 (NA_t there)" (then p_k = 1 − ν(Z_ex) below t₀). `UNIFORM_MARGIN` (continuous ν): "the scalars read by
  sign before step k have a bounded conditional density at zero, so p_k >= 1 - nu(Z) - C t (C not computed)".
  `FROZEN_COLUMNS`: "the mean-type cell's columns are iid relu-of-Gaussian with Gram Sigma_X, unmoved at O(t) by upstream
  training". `MEAN_K3_DATA`: "at label ratio mu0 (with a witness), Adam's k = 3 coefficient is nonzero for almost every
  input draw off the antipodal read". `DECAY_TANGENT`: "decay adds -lr*decay*(k-1)*theta_0 to step k's first-order
  direction; the first-order numerator is a parity-selected polynomial of degree <= 2 in the per-group decays, assumed not
  identically zero and the decays off its zero set".
- Decided: `SECOND_ORDER_JET` Δ3[REF-A]: (J2) holds for SGD ± heavy ball (any k), sign / Lion (k ≤ 3), Adam at ε̃ > 0,
  Adam at ε̃ = 0 off the proportional-history event (there the t²log(1/t) coefficient certifies; β₁ = β₂: undetermined).
  `DECAY_FREE` (item 8). `NEVER_ALIGNED`: v2 wording. `DECAY_DESCENT`: deleted.
- `HEAD_AVERAGED_SCORES` (master) Δ3[REF-CLT fix 4]: "converge" → "converge, given any shared fixed-dim key / value
  (V4.1's K = V head, K3's KV latent), to a random limit".
**Plants** (fault / clean). As v2 (support, C2, Euler, M4 fault, `trainedCltClass`, `check_homogeneity`). Δ3[REF-CLT]
(C6): a fixed-dim KV + norm read by growing heads, a tied router, a router at e1 = 0 / Llama-style per-head qk norm. Δ3
faults (RES, REF-A, REF-B): the history filter applied to Adam (clean: heavy ball once); Z1 claimed with BOS; V = 2
opposing batches with a trained gain in Z_ex (clean: readout-only); "no zero pattern ⇒ K_S" on labels (1, 2, 2); E_CB^c
omitted under sign; "Var ≢ 0 ⇒ level 2" (Ex C); a jet refused for FB distinct contexts at ε̃ = 0; relu + decay
"2 ∉ K_S" (clean: no decay); a two-point readout parity zero; `DECAY_FREE` through RMSNorm at ε_norm > 0 (clean:
W₁e + W₂e, one class, ε_norm = 0); "zero iff absent" on a seen zero-init-readout row; overlap ⇒ nonzero at V = 2; a C
printed for finite support; an a.e. premise on an unseen-token cell; the pairwise Gram test on Z*; the all-ones witness
at μ₀ = β₂/β₁.
**Validation.** As v2 (MM, M4, E1, Model A, FB-G, D2, CE-3a, models B–D, fuzz). Δ3 exact (numpy): CE-A (c = 0 at an
unseen token, mass 1 − Σπ_j²), CE-B (S = ±t²/4; heavy ball c = ∓(β/2)Θ), CE-D (c = ∓η̂/4), Ex A (−t⁴/32), Ex C
(⟨χ̊, w₂⟩ = −8/3), C3's ρ̄₂, E sign = 2/27, Lion in MM 0.0112237 (P452 T3 Prop 4.2).
**Release models.** No coefficient moves. **Δ3[REF-CLT §2, fix 2]** v2's "AdamW fails D0 (ii) in all three (W_Q/W_K
under H_unif …)" was wrong: Llama's W_Q/W_K are not damped (head_dim 64 fixed, heads grow, per-head qk rms_norm).
Llama fails D0 (ii) only on premises: [P1] per-group ε (its qk Adam golden states `EPS_BELOW_TRAINED_GRADIENT` on some
group), (RS) / RS_Λ, the vector FB lift, n ≫ Q. V4.1, K3: top-k (C3) and (C6) (shared fixed-dim KV / latent + norm,
router ties, router ε at e1 ≤ 0): ξ-dependent reads `RANDOM_LIMIT_ENVIRONMENT`. **Δ3[RES §§3, 6]** Z1 empty (BOS);
final-norm p = 1 cells read NZ (`LOGIT_FIRST_ORDER` or "aligned except on <event>"); AdamW decay revokes C2 / mean-type
zeros (RMSNorm at ε_norm > 0 never clears) and states `DECAY_TANGENT` on item-5 cells.
**Size:** XL: 5a (semiring, `unaligned_sums`, decay gate, (a), (e), (h); M–L), 5b (C2 + Lean; L), 5c (Euler to z, NZ,
λ₂, (c), (f); M), 5d (cells 3, 5–7, `INIT_NONATOMIC`, (g); M), 5e (`data_events`, (i); S–M).

## Task 6: onset windows

**Implements.** As v2; Δ3 RES §2 (Thms O12.1–O12.6), REF-B O12; split: 6a first onset (items 1–4, 6, 7), 6b item 5.
**Code sites, data.** As v2 (`Orders.first_onset`, `Orders.onset_exponent`; per ray deficits d_i > 0, pairs p with c_p,
e_p, M_p = A^{(m)} − e_iᵀ, A ≥ 0; refuse A < 0, d_i ≤ 0).
**Decision.** σ(Z) = max{σ : δ ∈ [0, d], δ_Z = 0, e_p + M_pδ ≥ σ for every pair whose row ∉ Z}; σ_lo = σ*_all = σ(∅).
1. **Lower bound, always:** a primal-feasible rational (δ, σ) over all pairs gives T_first ≥ c n^σ for any signs, gates
   and seeds, with no cap (T2b Thm 2.1; Z = ∅).
2. **Upper bound (restricted dual):** as v2 (T_first ≤ C n^{σ_Q} ln n from a dual on coherent pairs at uniform density;
   Thm 2.2 certificates for unsigned pairs; else [σ_lo, ∞)). **Δ3[RES Thm O12.5]** One F-row of unknown sign (κ ∈ [c₋,
   c₊], A⁰_ii = 0, remainder ≤ θc₋τ₀ certified by (D) with λ = e_{m₀}, θ < 1), other rows positive coherent: ODE first
   onset in [c n^{σ*}, C n^{σ*} ln n], the F-pair counted coherent; Euler not written.
3. **Log factor:** as v2 (Prop A.2 → Θ(n^{σ*}); Thm 4.3 → Θ(n^{σ*} ln n); else both ends).
4. **Gates from K_S. Δ3[RES Thm O12.4, REF-B O12.4, R7 S-1]** Cofinite or periodic: σ unchanged. Finite K (Euler,
   exact): trace d′(0) = d, d′(k+1)_i = min(d′(k)_i, min over pairs p of row i active at k of e_p + A^{(p)}·d′(k)) for
   k < k̄ = 1 + max(sup of finite K_p, max of complements of cofinite K_p), every pair active at its own steps: **full-
   system steps, not |K| steps** (those hold only for an initial segment). If d′(k̄) > 0 and no onset before k̄:
   c n^{σ̄} ≤ T − k̄ ≤ C n^{σ̄} ln n, σ̄ = σ(∅; S_∞; d′(k̄)); a gated pair matters iff σ̄ moves without it. Coefficients in
   [0, c₊] off K: bracket by d^up / d^lo; FB, K data-dependent in {0..k̄−1}: σ̄ ∈ [σ(·; d′_lo), σ(·; d′_hi)]. ODE: exponent
   level, lower side only, d′ = Γ_{S_r} ∘ … ∘ Γ_{S_1}(d) (largest pre-fixed point per constant-active-set interval). Static
   atoms: σ*(S(ζ)) per regime. Irregular or signed gates: lower bound only.
5. **Per quantity (6b). Δ3[RES Thms O12.1–O12.3, REF-B O12.1]** Any signs and gates, |c| ≤ c₊, A ≥ 0: T_i ≥ c n^{σ(Z)}
   for every Z ∌ i and feasible (δ, σ); Z = ∅ needs no cap, Z ≠ ∅ needs `ONSET_SATURATION`'s (U). Report [n^{L_i^all}, ∞)
   under (U), [n^{σ(∅)}, ∞) without. Positive systems with (U) and (L): c n^{L_i} ≤ T_i ≤ N C n^{L_i} ln n, both ends
   attained; L_i = max{σ(Z) : Z ⊆ J_i}, Z pruned only to subsets of a primal-certified superset of J_i (refuse beyond a
   cap). Signed: Thm O12.3's staged box certificate (rows outside J primal-excluded at τ̄; per Z and unsigned pair a
   rational λ ∈ Δ(P_k) with γ_Z(λ) > 0 strictly; per Z a dual y^Z on coherent pairs of value ≤ τ̄) gives T_i ≤ N C n^{τ̄}
   ln n; else the lower bound only.
6. **e = 0 gain-1 rows:** Euler only; |m| ≥ ρ₋ > 1 → Θ(log n) (Thm 4.4(a)), ½ ln n/ln r under Thm 4.4(c). **Δ3[RES Thm
   O12.6, REF-B]** |m| ≤ q < 1: slaved, any signs (δ_i ≤ min(d_i, min_{p∈F_i}(e_p + Aδ)_i)). m = 1 + cn^{−γ}: a pair with
   e = γ (c > 0), the (G1) test (c < 0). m = −1, forcing F ≥ 0 nondecreasing before its inputs' first onset (from their
   positive coherence): T_i ∈ [first F ≥ ε₀ − |x₀|, 1 + first F ≥ 2ε₀], upper end possibly ∞. Endogenous non-monotone F,
   state-dependent m, an O(1) interval ∋ 1: undetermined.
7. **Rays:** as v2 (one certificate per rational ray; never min d/α, Perron, Cor A.1 unchecked, Thm A's upper bound with a
   signed term, one primal per chamber), Δ3 nor T2b 2.6.1's persistence step.
**Lean vs Python.** As v2 (Cert(Z, δ, y), the primal-only checker, Thm 2.2 / Prop A.2 / Thm 4.3 checkers). Δ3[RES §2]: the
row-masked primal (bootstrap), the bare dual per Z (weak duality + Jensen per stage), (D^Z) strict margins, pruning
primals, the min-plus trace (a rational equality per step; upper / lower variants), the ODE pre-fixed vector δ ≤ min(d,
Φ_S(δ)). Claim `onset_lp_window`: T2a Thm A, T2b Thm 2.1 and Δ3 Thms O12.1, O12.2, O12.4 in the unit-Euler model.
**Stated.** `ONSET_INCREMENT_MODEL`: v2 wording. `ONSET_SATURATION` **Δ3[RES §2, REF-B O12.1]** in two halves: "(U) a
quantity that reaches its steady order stays below a width-independent multiple of it; (L) it stays above a
width-independent fraction of it. K_S need not be a half-line, so without (L) a quantity can fall back (P452 T2a E3:
exponent 3 becomes 4)." (U) alone with a per-quantity lower end over Z ≠ ∅; both with a per-quantity upper end.
**Plants.** As v2. Δ3[RES §2, REF-B]: x_{k+1} = x_k + x_k² + c₁n⁻¹1[k=0] + c₂n^{−½}1[k=5], d = 3: faults "|K| steps" (1)
and no recompute (3), clean ½; m = −1, F_l = min(ls, 1.5ε₀), x₀ = 0, s < ε₀/4: fault T_i ≍ T_F, clean upper end ∞;
"pair matters" judged on the trace; pruning to a primal-certified-small subset; a lower end over Z ≠ ∅ without (U).
**Validation.** As v2 (R2-G §1.4, T2a E3, E4, T2b CE-A, finite K; R2-F nets in the cloud). Δ3: the deciding example (½),
CX3's log, the m = −1 2-cycle, exact Euler.
**Release models.** No coefficient changes; a window replaces None where `first` is None (candidate: K3's depth stack).
**Size:** 6a M–L (~400 src, ~600 Lean, ~250 test), 6b M (~200 src, ~200 Lean, ~150 test).

## Task 7: discharges P450 and P452 allow

**Implements, (a), (c) (wordings included), plants, validation:** as v2. **(b)** As v2, `INIT_NONATOMIC` in v3 wording.
**(d) `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (`assumptions.py` :726): exponent part discharged in D0 (ii)**, now (C1)–(C6)
Δ3[REF-CLT]: g a retained query, ‖W₀ᵀg‖²/(nσ²ms(g)) has a deterministic limit ≥ ms(g − Gc̊)/ms(g) > 0, O_P(n^{−½})
fluctuation (P452 T4a Lemma R⁺ + Thm A(i), T4b Thm B; P60c needs a query budget growing with width). Kept: the
coefficient, finite width, sign / Lion / H_ε, (RS)-breaking damped sources, top-k, (C6) environments, growing query
budgets or fan ratios. Δ3 plant: (d) fires on a shared normalised KV head.
**Release models.** No exponent moves; (a) narrows `READOUT_COHERENCE`. **Δ3[REF-CLT §§2, 5]** (d): Llama only once its
derivation meets (C2) on every group ([P1]; not now) and n ≫ Q is stated; V4.1, K3 per ξ only. **Size:** S–M.

## A. Ambiguities against the code's semantics (v3)

Resolved: v1's A1, A4, A5, A7; Δ3 A3 (k = 3 means: MM, sign / Lion / Adam / SGD, Task 5 item 3) and the data law (§0 ν
input). Open: A6 (C8: every δ), A8 (W₀·Δx_built later). **Δ3[REF-CLT]** A2 narrowed: Llama fits D0 (ii) up to [P1],
(RS), the vector FB lift and n ≫ Q; V4.1 / K3 fail (C3), (C6). New Δ3: (i) item 8's equal-rate classes come from the
engine's group structure, never from tuned values (Lemma G); (ii) Model F's (b) clause and `FROZEN_COLUMNS` extend a
proved model to every source / cell they are stated on; (iii) Q = B·T·K is not an engine axis.

## B. Dependency waves (re-derived, Δ3)

Wave 0, landed: #670's fix round (matched memory, upper-only cap readings, `FALLING_STEP`); every task bases on it.
**3 → 5a, 5d** (`_orders`, placement; `in_law_sources`, `eps_regime`, `SMALL_LR_SUPPORT`). **6a ∥ 3**; merge 6a before
5a (`Orders.first`, round cut); **6a → 6b** (LP and certificate code). **Core checkers** (5a's (a), (e) with (C6), (h);
5b; 5c's (c), (f); 5d's (g); 5e's (i); 6's): no Python consumer, start now. **5a → 5c-Python, 5d, 5e, 7(d)**
(`alignment_steps.py`, `unaligned_sums`, the decay gate, `trainedCltClass`, the per-cell predicate type). 5e meets 5c and
5d only through that type, so it runs beside them. **5d → 7(b)** (`INIT_NONATOMIC`). **7(a, c)** free. Audit task 1 (Adam β
domain) precedes 5d's Adam cells; audit task 4 ((RS_lim), norm → kink) supplies premises. 5c no longer waits on O1.
**Waves:** 1 = 3, 6a, 7(a, c), all core checkers; 2 = 5a, 6b; 3 = 5c-Python, 5d, 5e, 7(d); 4 = 7(b).

## C. Blocked on new mathematics (open problems)

Δ3 solved (removed): O1 (Thm O1.1 on E_CB; NZ per pattern), O3 (Thm O3.1 given T1c (A), Tier 1), O8 (class theorems,
interval), O9 (MM), O10's falling step (landed in #670), O11 (Model F), O12's lower bound, window and finite-K trace.
- **Q ≫ n (top). Δ3[REF-CLT §6]** Every theorem behind D0, Theorem RE and the trained CLT holds at fixed Q = B·T·K with
  n ≫ Q; the release reads ≥ 8192 tokens per step against n ≤ 2048 (~5·10⁵ per training step at batch 512): Lemma E1's
  readout is revealed after n queries and P60c breaks the backward gain. Already stated (`PRODUCT_SCALE_COEFFICIENT`,
  `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`); the router ε sized at its init CLT gradient is the most exposed. Routes:
  proportional asymptotics (Q ∝ n; shallow models only so far), or Q as an engine axis beside `sde`'s batch and duration,
  coherence exponents derived jointly in (n, Q) as P60c does for W₀ᵀg (routes unchecked against `docs/papers/`).
- **O4 (D0, damped sources). Δ3[CLT §§3.2–3.4]** Not binding on Llama. Rate proved under rescaled (RS); AdamW-damped CLT
  COND (Lemma N or (TL)/(PB)); e1 dichotomy proved in the toy, general COND (e1 ≤ 0: random limit); (RS) not necessary.
  **O5 (V4.1, K3).** Top-k: `selectionClass` (DET / TIE_ND / withhold); init ties are a (C6) environment. **O6.** FB lift:
  scalars proved (CLT §3.7), vectors COND on (T). **RE. Δ3[REF-CLT §3]** Theorem RE: transposed constraints in Lemma T,
  J ≤ n, moments (in law only), [H-T] across ξ, walls within n^{−½} of ξ.
- **O7.** Sign / Lion / H_ε on hidden matrices: one level gives rms exponent −min(a,2)/4 (upper bound, CLT §3.8).
  **Δ3[REF-CLT §5] GAP:** "a = B_eff ≥ 3, so −½" for the release needs a bounded joint density of the live backward
  coordinates at depth (H5, unproven; false with token atoms or repeats): a stated reading. Nested levels (T4b (X*)).
- **New, Δ3[RES §10 unless marked].** **O13 (O1, O8; REF-A 1.3)** token data: ν(c = 0), ν(ρ̄ = 0) are finite pattern
  sums, semi-decidable; a class-level certificate is missing (rational kernels defeat ℚ-independence); multi-token tied
  heads; non-iid corpora. **O14** nonlinear history maps (Adam / Lion / Muon at k ≥ 3, sign at B·T > 1): no kernel form;
  (AN) for deep programs under continuous ν (DICH's moving-direction obstruction). **O15 (O2)** w₂ for general networks (a
  second-order TP tangent through relu flips, RMSNorm, attention); Muon; β₁ = β₂; λ₂ under decay. **O16 (O3)** a.e.
  nonvanishing of the decayed numerator; lr·wd = Θ(1) at fixed t; lr-independent decay; coupled L2 under Adam / sign /
  Lion. **O17 (O9; REF-B)** a Θ_A ≢ 0 witness on the slice μ₀ = β₂/β₁; Adam on Z_A; k ≥ 4; Muon; trained upstream; ε > 0.
  **O18 (O10, O11)** CLT-cancellation zero variance; order-≥ 2 matrix zeros; ties; type T under FB; (INN); k ≥ 4. **O19
  (O12)** signed per-quantity upper bounds beyond staged boxes; F-dominators with unsigned readers or cycles; Euler Thm
  O12.5; an ODE finite-K upper certificate; endogenous m = −1.
