# P450 follow-ups 3, 5, 6, 7 after P452: implementation specs v2 (after PR #670)

Base: PR #670 (`cl-p448-interval-upper` @ 3920fc8edf; anchors refreshed from v1's 0114490b72). P450 =
`origin/pro-answers:results/pro_answers/P450.md` (parts R2-X, T1c, "P450 T3"; A# = `results/audits/p450_engine_audit.md`).
"P452 Tn" = parts of `results/pro_answers/P452.md`. R-Tn = `results/audits/P452_referee_Tn.md`; they win over P452.
**Δ[src]** marks a change from v1 and its source; unmarked text is v1's and still holds.

## 0. Conventions and shared decisions

- **Steps and alignment.** Step k reads θ_{k−1}; (LA): ρ_k(S) has a nonzero limit; k ∈ K_S: the aligned reading (coherent
  count: `rules.gradient_common` :320, `vocabulary._gradient_coherence` :134, `base.backward_coherence` :1659) is attained
  at step k. `onset._recurrence` :1330 assumes K_S ⊇ {2, 3, …} for every sum read aligned, which P450 refutes.
- **Fresh batches (FB). Δ[R-T3 §1, §4, §7]** The engine reads a fresh batch per step. Given the data δ the run is a
  P450-class program P_δ (P452 T3 Lemma 1.1); fixed-batch theorems (T1c Thm 1, M4, MM, P452 T1, T5) are not about P_δ.
  k ∈ K_S means for ν-a.e. δ; "small lr" means lim_{t→0} p_k(t) = 1 (no t₀ is data-uniform, Ex 1.6). K_S = ∅ only
  from premises holding for ν-a.e. δ (Prop 4.1); a zero on a data event is a data probability, never ∅, never CLT-read.
- **D0 (corrected): K_S moves attainment, not the upper reading, unless `TRAINED_CLT` licenses a CLT read** (k ∉ K_S
  gives ρ → 0, not a CLT size: R2-B Prop 4.4). Licensed: (i) R2-B Thms 1, 3's row-wise class, per draw by P452 T3
  Prop 6.1; (ii) Δ[R-T4 §4] AdamW at fixed relative ε̃ > 0 (P452 T4a Thm A, T4b Thm B) under (C1) every growing matrix
  iid N(0, σ²/n) or zero init, fixed ratios of growing dims; (C2) every kernel SGD ± mom ± wd, Muon, or bias-corrected
  Adam(W) whose ε has the width exponent of the training gradient it is added to (ε_n/s_n a constant > 0 everywhere);
  (C3) every map PC^{1,1} (no relu, abs, top-k or other kink); (C4) (RS) at every MatMul and step; (C5) width-free
  constants, fixed K and batch. (ii)'s FB lift is not written (stated); top-k fails (C3); a MatMul input moved only by
  damped zero-limit-gradient sources (W_Q/W_K under H_unif, H_sym gates) fails (RS). Sign, Lion or H_ε on a hidden
  matrix: matrix–vector sums can be n^{−¼}, not n^{−½} (P452 T4b CE1). Elsewhere the upper reading stays aligned.
- **ε rule (new). Δ[R-T5 §1, §3]** Size ε at or below the exact order of each step's leading history entry, never at a
  reading that is only an upper bound (P452 T5 Thm 1; Adam with β₁ > 0 reads every past entry, sign with ε and Adam's
  numerator at β₁ = 0 only the current one). The damped recurrence runs on history-max readings fed only O_P upper
  bounds (Thm 6; CLT reads of trained sums only under D0). Label the regime from ord ε − ord σ: (a) ε ≪ σ, (b) ε ≍ σ;
  Lion is always (a). No "in law, otherwise 3, D" rule: "3, D" needs regime (c) or (d), type T (a live step-2
  gradient), a training-scale competitor and a nonzero step-2 limit, each necessary (P452 T5 Thms 2, 2′, Model F).
- **Constants.** (LA) holds for t ∈ (0, t₀(k, δ)) and per constant region (CE-3a); the engine decides the base-lr
  component meeting 0 and states the rest (`SMALL_LR_SUPPORT`); under FB thresholds depend on δ (β₀(δ)). Δ[R-T3 §4]

## Task 3: alignment premises (3a) and ε at the exact order (3b)

**Implements.** P450 §2 Thm E items 2–4, §4.5, §5; T1c Prop 3.1, §§2.1, 4.1; A2, A5. Δ P452 T3 Ex 6.3; P452 T5 §§2–7.
**Code sites.** 3a: `onset.py` docstring :10–11, `Onset` docstring :609, `TRAINED_ALIGNMENT` :64, `_orders` :1146–1168,
`alignment_params` :833, `gradient_rests` :864, new `in_law_sources(derivation, optimizer)`, `support_shifted(graph)`;
`solve.py` :4085–4105 (placement); `tp/compare.py:386`; goldens. 3b Δ[R-T5 §2]: `solve.eps_readings` :3780, `size_eps`
:3826, the `UNIT_LOSS_GRADIENT` placement :4097 (now scaled-dim loss inputs only), `assumptions.EPS_DAMPED_ONSET` :929,
`calculus.FALLING_STEP` :1054 (`onset._step_order` :908), new `ParamResult.eps_regime`; #670 docs on refuted claims:
`docs/research/p448_trained_alignment/README.md` :96–105, §5's "Adam ε-damped" column, §6's H_ε row; `docs/todo.md` :620.
**Decision 3a.** Python, no Lean (stating more is conservative). An in-law source: a trained parameter with no growing
dim, or a score op whose init order vanishes (H_unif), with an init gradient odd under a certified flip (`measurable`
parity on gradient contractions) and a scale-invariant transform (`noise_powers[0] == 0`) in regime (a) or (b). Δ[R-T5
§3] v1's "else linear, 3, D" is deleted: a refused sizing states `EPS_DAMPED_ONSET`, cells undetermined. `IN_LAW_
ALIGNMENT` goes downstream of a source; `SMALL_LR_SUPPORT` where a trained parameter shifts a read breakpoint additively.
**Decision 3b.** Python; it adds statements and moves no ε exponent except as below; ε rows are R0 rule instances. A
first-generation source with v > 0 has the CLT order; products add degrees; a kink of density exponent κ gives
(1 − κ)/2; a loss factor at a zero of order q gives q/2. Cross-entropy with a label has χ̊ ≠ 0 (P452 T1 E2): exact;
every other loss input, scalar ones included, states `UNIT_LOSS_GRADIENT` (Ex Z). No exact order derived (second
generation, non-product zero variance, row cells, matrices): `EPS_DAMPED_ONSET`. ε's exponent moves only where an exact
order below every reading is derived. A kink reading a zero-limit shift at θ₀ states `INIT_KINK_DENSITY` (R-T5 B3).
**Stated (exact wording).**
- `TRAINED_ALIGNMENT`, renamed "alignment from step 2" Δ[R-T3 §6–7]: "onset reads every sum it reads at the training
  scale as aligned at every step k >= 2 (`onset._recurrence`): it assumes each such k is in the sum's set K_S of steps
  whose alignment ratio has a nonzero limit for almost every data draw (P450 Theorem E items 2-3; P452 T3 Prop 1.5).
  K_S is a set, not a half-line: a width mean of preactivations misses step 2 under every optimizer (P450 T1c Prop 3.3,
  T3 Thm 2.3) and an in-law gate can miss step 3 (P452 T3 Ex 6.3); no step is derived to be in K_S. The orders listed
  (`Orders.trained_alignment`) differ at the fixed point from the init-coherence recurrence (`Orders.lower`), so each
  holds at a step only if every sum it reads has that step in K_S. Stated on a parameter whose update, or whose op's
  output change, is listed."
- New `IN_LAW_ALIGNMENT`, "alignment in law" Δ[R-T3 Ex 6.3, R-T5 §3.3, P452 §4 item 16]: "a trained tensor with no
  growing dim (a scalar gate, a depth or router logit), or attention scores at a vanishing init scale, has an init
  gradient whose width limit is zero. Under a scale-invariant step whose eps is at most that gradient's exact order
  (regime (a): below; (b): of its order), its first step is a function of a sqrt(n)-scale fluctuation and every sum
  downstream has an alignment ratio converging in law, not in probability (P450 T1c Prop 3.1(ii); P452 T5 Cor 1.1): a
  sign with deterministic |ratio| at step 2 in (a), zeta / (|zeta| + eps~) with a continuous law in (b). From step 3
  the law may put an atom at zero: with fresh batches under sign descent in (a), mass arccos(r12)/pi given the data at
  every small base lr, r12 the limit correlation of the tensor's first two batch gradients (P452 T3 Ex 6.3); Lion keeps
  atoms at every eps; in (b) sign and Adam have none at steps 2, 3 for a fixed batch (P452 T5 Thm 4, Prop 4.4), not
  shown for fresh batches. Its orders hold in law."
- New `SMALL_LR_SUPPORT`, "liveness at small base lr" Δ[R-T3 §4]: "onset's liveness (a sum of structurally nonzero terms
  is nonzero; liveness only grows) is generic in the base constants on the component of base lr meeting zero, per data
  draw. A trained parameter that shifts a kink's input can make two live factors' supports disjoint, and a sum over them
  zero at every width from some step on, at O(1) base lr and under every optimizer (P450 T1c CE-3a: from step
  1 + beta0 / t under sign descent). With fresh batches supports and beta0 depend on the data (one-hot: rows of tokens
  seen; relu active sets per input): the zero holds per data region. Stated on the parameters whose orders read a sum
  over such a kink." Docstrings :10–11 and :609 cite it instead of asserting genericity.
- `EPS_DAMPED_ONSET` Δ[R-T5 B2]: "so it damps no step" becomes "so it damps no step whose readings are exact orders
  (P452 T5 Thm 1); stated where a reading it is sized at is only an upper bound,". New `INIT_KINK_DENSITY` Δ[R-T5 B3]:
  "a kink whose argument a zero-limit scalar shifts at init has a bounded density at the kink, so its step-1 CLT reading
  bounds it (P452 T5 Prop 5: density exponent kappa > 0 gives n^-(1-kappa)/2)." `FALLING_STEP` gains: "a falling step
  reads the current gradient, not the history maximum; no bound covers it (P452 T5 Thm 6 is for nondecreasing steps)."
**Plants** (bool predicates). `in_law_sources` fires on Program G under sign; silent on a GELU MLP + Adam, Program G
under SGD, a refused sizing. `support_shifted` fires on CE-3a's biased relu pair, silent on SwiGLU. Δ Faults: Lion
labelled (b); P452 T5 Model F (frozen readout, SGD gate) read "3, D"; R-T5's Ex Z net (f = (1/n)⟨R, h + αh⟩, MSE
target 0, α zero-init, Adam) without `UNIT_LOSS_GRADIENT` (clean: the same net with a cross-entropy head).
**Validation.** Unit (`tests/test_alignment_premises.py`): each statement's placement and absence on Program G (sign,
Lion, Adam (0.1, 0.21), (0.9, 0.999), SGD), CE-3a, the dense Llama replica. Cloud (`GraphModel`, n = 2^12…2^16, 8 seeds
per optimizer): Program G, fixed batch, sign, t = 0.4, (a): Δα₂/t ∈ {0, 2}, frequencies in a binomial band around ½. Δ
FB gate (P452 T3 Ex 6.3), orthogonal inputs, sign, (a): zero branch near arccos(1/π)/π = 0.39688; (b), fixed batch: none
for sign and Adam. Δ[R-T5 B1] P452 T5 E3 (t = 0.7, Adam (0.9, 0.999)): Δα₃/t → −0.5752; #670 reads λ at step 3.
**Release models.** No exponent moves. `IN_LAW_ALIGNMENT` downstream of the first attention layer (all three), routers
(V4.1, K3), mHC scalars (V4.1), AttnRes logits (K3), all in regime (b); W_Q/W_K's law is stated (P452 T5: matrices
OPEN). No `SMALL_LR_SUPPORT`, no new `UNIT_LOSS_GRADIENT`. **Size:** M (~270 src, ~250 test lines, docs, goldens).

## Task 5: the K_S rule

**Implements.** P450 §2 Theorem E items 2–5, §5; T1c §§2–5; R2-C §2.5–2.6, §3.1, §5; R2-E §0, §2.2–2.3; P450 T2 §4(d).
Δ P452 T1 Thms 2.1, 4.1; P452 T3 §§1–4, 6; P452 T4a Thm A, T4b Thm B.
**Code sites.** New `tensor_engine/alignment_steps.py` (K_S per sum per step, a.e. δ); hooks `sum_cells(op)`, `support`;
Euler reuses `rescaling(op).degrees`. `calculus.Transform` gains derived `step_class`, Adam's (β₁, β₂), Δ the step-m
multiplier c_m on a constant history (dampened / Nesterov SGD differ, R-T1), Δ `kernel_class` (PL / discontinuous).
`_recurrence` :1330: `scale` per sum via `Assumptions.unaligned_sums`, filled only under D0 from a.e.-valid
certificates (precedent `provenance.copy_common` :2152). `_orders` lists only orders reading an undetermined step;
`Orders.first` :807 = first k from which every sum read is in K_S; placement `solve.py` :4085–4105; `NEVER_ALIGNED` →
`Derivation.decided`; `measurable.py` parity over the unrolled forward, backward and update; `check_homogeneity`.
**Decision,** per sum S (a growing-axis contraction) and step k = 2 … fixed point, for ν-a.e. δ.
1. **Exact zero, k ∉ K_S:** an `onset` zero flag at θ_{k−1}, or disjoint factor supports (`support` rules); at k ≥ 2 only
   where constants are frozen or move to the side they start on for every label sequence, and only if disjointness holds
   on every data region (token-coincidence and sign patterns). Δ[R-T3 §4]
2. **K_S = ∅** only from a.e.-valid certificates: C1 (Euler p = 0 included), C2 under the FB premise (5b), C6, the
   tight-coefficient composition, Lemma F, and C8 only if its regime-sign identity holds for every δ. **C3 and M4 are
   removed** (C3's premise has probability 0 for ν charging no hyperplane, < 1 for one-hot; M4: P452 T3 Prop 4.2, and
   sign χ_l can flip, R-T3 §4 (i)). Never a zero jet, a sign-type level-1 zero, "no symmetry found" (D2), a token or data
   generator, or a first-order zero on a data event ("first-order dead, higher order undetermined"; Adam: Θ(t²), P452
   T3 Rem 3.6). Δ[R-T3 §4, §7, §8]
3. **Mean-type** (zero-mean symmetric independent readout): C2 on the step-1 tangent gives 2 ∉ K_S, every step class (T1c
   Prop 3.3; FB-valid). k = 3, sign: stated where P452 T3 Prop 4.3's t² coefficient is nonzero a.e. (a data-law fact);
   Adam, Lion, Muon, SGD at k ≥ 3: undetermined (R2-C Thm M2 is fixed-batch). Δ[R-T3 §4, §7]
4. **⟨y, dy⟩ at a normaliser (5c).** Δ[R-T1 C1] Compose `degrees` from y to the **logit vector** z, never to the scalar
   loss (S_u = φ(z_u) needs y_u to feed only ℓ_u). p = 0: ∅ (C1). p = 1 certifies k ∈ K_{S_u} only from c_u ≠ 0, c_u
   summed over every trained tensor from init-limit laws (P452 T1 Thm 2.1), never the readout term alone; c_u = 0 is
   undetermined (R-T1: 2 ∈ K_{S_u} with c_u = 0). Δ[R-T1 C3] Under FB c_u is the per-draw c_{u,k}(δ) (P452 T3 Thm 3.1;
   V-way form unwritten, O1): p = 1 is undetermined until O1, for one-hot data in any case (CE 3.2). Δ[R-T3 §7] AdamW
   decay is outside P452 T1's hypotheses: state `DECAY_DESCENT`. Δ[R-T1 §6]
5. **ΔW·x, ΔWᵀ·dz, own-W φ change, residual adds, vector gates:** per k, k ∈ K_S at small lr is `INIT_NONATOMIC`'s clause
   ρ̄_*^{(k)}(δ) ≠ 0 for ν-a.e. δ (P452 T3 Thm 2.1): lim_{t→0} p_k(t) = 1 with NA_t, "(LA) up to ε" without (Prop 1.7).
   ρ̄_*^{(k)} depends on k, β₁, β₂, δ; Lion needs NA₀^FB. One-hot: a first-layer ΔW·x at an unseen token is zero with
   probability Σπ_j(1−π_j)^{(k−1)B}, a data-event zero. Δ[R-T3 §7] Vector gates need (RS_lim) (audit task 4). O8.
6. **In-law cells:** 2 ∈ K_S in law (regimes (a), (b)); k ≥ 3 undetermined, atom as in `IN_LAW_ALIGNMENT`; v1's check of
   β₂ = β₁(2 + β₁) is dropped (Program G is fixed-batch). Δ[R-T3 §8, R-T5 §3.3] **7. W₀·Δx_built:** never ∅ (R2-G 2.1).
**Lean vs Python.** Python searches and assembles K_S. Verified-core checkers: (a) support facts per data region; (b) C2
over GF(2)^P under the FB premise (one distinct input constant per step, generators from init tensors only) Δ[R-T3 §4];
(c) degree composition to z, p ∈ {0, 1}; (d) C6, Lemma F, tight coefficients (no M4); (e) Δ[R-T4 §4] `trainedCltClass`,
an allowlist over the (op class, kernel class, init law, ε vs training exponent) table for D0 (ii), refusing (C4) where
a MatMul input moves only through zero-limit-gradient tensors. Without the core: undetermined, stated.
**Stated / decided (exact wording).** `TRAINED_ALIGNMENT` leaves quantities whose sums are all in K_S from the fixed point.
- `INIT_NONATOMIC`, "init non-atomicity" Δ[R-T3 §2, §7]: "for each batch, each kink argument at init has an atomless
  limit or is an exact structural zero (NA0(i)); each trained tensor's active-set gradient sums are nonzero almost
  surely, an empty active set only as an exact finite-n zero, never a kink right after a norm under a sign-type step
  (NA0(ii) amended, P450 R2-C §3.3); each scalar parameter's init gradient has a nonzero limit (NA0(iii)); under Lion no
  two batches' init gradients cancel its step exactly (NA0^FB, P452 T3 Lemma 2.2); and for each step k the ratio
  rho_*^(k)(delta), the init-limit correlation of the factors the optimizer builds from the per-batch init gradients
  (P452 T3 Thm 2.1), is nonzero for almost every data draw delta. Then step k's sum is aligned with probability tending
  to 1 as the base lr goes to 0; no base lr is uniform over the data (P452 T3 Ex 1.6)."
- `TRAINED_CLT`, "trained CLT rate" Δ[R-T4 §3–4, R-T3 Prop 6.1]: "a sum certified unaligned at a step for almost every
  data draw is read there at its init (CLT) coherence. Sound in the row-wise class (SGD +- momentum +- decay or Muon on
  matrices; any entrywise rule on vectors and scalars) under rank stability (RS) and a bounded crossing density (D) of
  each kink argument (P450 R2-B Thms 1, 3; per data draw, P452 T3 Prop 6.1), and for AdamW at a fixed relative eps > 0
  when every growing matrix has Gaussian or zero init, every map is C^{1,1} (no relu, top-k or other kink), (RS) holds
  at every MatMul and constants, step count and batch are fixed (P452 T4a Thm A, T4b Thm B). Assumed: (RS) where not
  refused, and for AdamW the lift to fresh batches, which is not written. Not licensed under sign, Lion or eps-free Adam
  on a hidden matrix (a matrix-vector sum can be n^-1/4, P452 T4b CE1), nor for a zero on a data event."
- New `DECAY_DESCENT`, "decay outside the descent results", on AdamW parameters reading a 5c or item-5 cell Δ[R-T1 §6,
  R-T3 §2]: "weight decay adds -lr*decay*(k-1)*theta_0 to step k's first-order factor; the descent and history results
  (P452 T1, T3 Thm 2.1) exclude it; assumed not to make a nonzero first-order coefficient vanish."
- Decided, never stated: `NEVER_ALIGNED`, "sum never aligned" Δ: "K_S of <sum> is empty for almost every data draw by
  <certificate>: the derived step is stable, but its maximal update is not attained through this sum."
**Plants** (fault / clean). Support: relu(h + b)·relu(−h + b), b > 0, claimed disjoint / zero-init biases; Δ one-hot rows
disjoint on one token pattern / on all. C2: a dropped bilinear sumset / CX0 constant-folded; nothing certified on a = x + y,
b = xy² − x²y, D2; Δ an unroll identifying step-1 and step-2 inputs, token generators for ∅. Euler: Δ degrees to the
loss / to z; a gated downstream claimed p = 1 / RMSNorm → linear readout. **M4 flips to a fault** Δ[R-T3 §7]: Lion (0.9,
0.99) + relu + frozen readout on batch data, ∅ claimed (P452 T3 Prop 4.2: ξ₁ = e₁, ξ₂ = ξ* = e₂, t = 0.5, m₂ = 0.002797).
Δ C3 reflection claimed ∅. Δ `trainedCltClass`: faults AdamW with relu, top-k, sign on a hidden matrix, or a tensor at
ε_n/s_n → 0; clean a GELU MLP + AdamW at fixed ε̃. `check_homogeneity`: SiLU declared degree 1 / relu.
**Validation** (cloud `GraphModel`, FB, ≥ 3 seeds, null-calibrated bands) Δ[R-T3]: MM (two-layer relu, B = 1), sign:
m₁/t → 0, k = 3 as Prop 4.3; M4 instance m₂ ≈ 0.002797; E1 (LRM) k = 3: sign 0, Adam (0.9, 0.999) 0.34625; Model A
(t = 0.3): distinct tokens ρ₂ → 0, same token −0.2293; FB-G p₃ → ½. As v1: D2 undetermined, CE-3a no certified 3,
models B–D and fuzz 25 / 34 unchanged, the SGD LayerNorm MLP's step-2 peak drops only under `TRAINED_CLT`.
**Release models.** No coefficient moves. AdamW fails D0 (ii) in all three (W_Q/W_K under H_unif: ε below their training
gradient, (C2), damped-only moves, (C4); V4.1, K3: top-k, (C3)). One-hot data leave the final norm's p = 1 undetermined;
`DECAY_DESCENT` is new on AdamW parameters; `TRAINED_ALIGNMENT` stays on most deep orders. **Size:** XL: 5a (support
pass, `unaligned_sums`, checker (e); M), 5b (C2 + Lean; L), 5c (Euler to z, p = 0, p = 1 refusal, C6 / Lemma F / tight;
S–M; c_u lands with O1), 5d (cells 3, 5–7, `INIT_NONATOMIC`; M).

## Task 6: onset windows

**Implements.** P450 §2 onset, §5 "Growth"; R2-G §1; R2-F §2; audit A8. Δ P452 T2a Thms A–C, A.2; T2b 2.1–4.5 but 3.1(d).
**Code sites.** `Orders.first` :807; `_recurrence` :1375 (round-limit cut); new `Orders.first_onset() -> OnsetWindow(lo,
hi, log_class, certificate)` and Δ[R-T2 item 6] `Orders.onset_exponent(quantity, name) -> (lower, upper | None,
certificate)` (v1's per-quantity σ* was wrong: σ* is the **first** onset only), on `solve.py`'s exact-rational LP.
Delete `LogarithmicOnset`, `linearized_log_growth_factor`, `linearized_logarithmic_onset` (:83–124; tests only).
**Data,** per rational ray Δ[R-T2]: deficits d_i > 0; pairs p = (i, m), one per term of row i's increment
Σ_m c_p n^{−e_p} Π_j x_j^{A^{(m)}_j} (x_i = q_i / steady_i; each a `solve.state` rule instance), M_p = A^{(m)} − e_iᵀ,
A^{(m)} ≥ 0, e_p ≥ 0 rational; #670's interval readings give two LPs (monotone in (A, e, d)). Refuse A < 0, d_i ≤ 0.
**Decision.** σ(Z) = max{σ : δ ∈ [0, d], δ_Z = 0, e_p + M_pδ ≥ σ for every pair whose row ∉ Z}; σ_lo = σ*_all = σ(∅).
1. **Lower bound, always:** a primal-feasible rational (δ, σ) over **all** pairs gives T_first ≥ c n^σ for any signs,
   gates and seeds (T2b Thm 2.1); the primal alone certifies it.
2. **Upper bound (restricted dual):** if every pair has 0 ≤ c ≤ c₊ and a dual y sits on pairs with c ≥ c₋ (sums in K_S
   at uniform density: cofinite or periodic), T_first ≤ C n^{σ_Q} ln n, σ_Q the LP over those pairs (T2a Thm A, Rem
   A.3); exact iff σ_Q = σ*_all. Unsigned pairs: a Thm 2.2 certificate (rational envelope (s̄ > σ̂, w); per unsigned
   pair (D) λ with γ_D > 0, or γ_G1 > 0, or γ_G0 > 0; margins reported, n₀ ≍ exp(C/γ)) gives σ*_P = σ*_all and the
   window (Cor 2.2a). Otherwise report [σ_lo, ∞) (admissible, CE-A).
3. **Log factor:** Θ(n^{σ*}) if Prop A.2's check passes (rational α > 0, M_pα ≥ 1 ∀p, exact pairs P′: e = 0, M_pα = 1,
   A entries in {0} ∪ [1, ∞), one per row; activation closure of argmin d/α = all); Θ(n^{σ*} ln n) if a Thm 4.3
   certificate at σ* passes with an upper bound; else [n^{σ*}, n^{σ*} ln n] (T can sit inside: n√(2 ln n)).
4. **Gates from K_S:** cofinite or periodic: σ unchanged. Finite K: recompute deficits d′ at sup K by |K| exact max-plus
   steps (order level, coherent terms): σ*(𝒫∖pair; d′) ∈ [σ*, σ*(𝒫∖pair)]; **T2b Thm 3.1(d) without the recompute is
   wrong** Δ[R-T2 item 1]; under FB K depends on δ. Static atoms: σ*(S(ζ)) per regime. Irregular gates: lower bound only.
5. **Per quantity** Δ[R-T2 item 6]: L_i = max_{Z∌i} σ(Z), only for positive systems (all c ∈ [c₋, c₊]) with both halves
   of (S) stated (`ONSET_SATURATION`; T2a Thm B): lower end from one primal, upper end from Cert(Z, ·, ·) for every
   Z ∌ i (2^{N−1} LPs; refuse beyond a cap); no polylog window. Signed or gated: T_i ≥ c n^{σ_lo} only.
6. **e = 0 gain-1 rows:** Euler only (the ODE misses κ > 2 growth) Δ[R-T2]: |m| ≥ ρ₋ > 1 → Θ(log n) (Thm 4.4(a)),
   ½ ln n/ln r only under Thm 4.4(c); |m| ≤ q < 1 → slaved, bracketed by the forcing (Thm 4.5); |m| ∋ 1 → undetermined.
7. **Rays:** one certificate per rational ray; concavity gives σ*(Σλ_l r_l) ≥ Σλ_l σ*(r_l) between them. Never min d/α,
   Perron, Cor A.1 without a checked supersolution, Thm A's upper bound with a signed term, or one primal per chamber.
**Lean vs Python.** Python extracts pairs and solves. Verified core: Cert(Z, δ, y) (δ rational in the box, δ_Z = 0; y ≥ 0,
Σy = 1, supp y ⊆ P_Z; accept iff min_{p∈P_Z}(e_p + M_pδ) = y·e + Σ_{j∉Z} d_j w_j⁺; sound by weak duality, `cert_sound`;
P_Z = ∅ reported, not certified), the primal-only checker, rational checkers for Thm 2.2's margins and Prop A.2 / Thm
4.3; each pair a checked rule instance. Δ Claim `onset_lp_window` (`used_by` both methods): T2a Thm A and T2b Thm 2.1 in
the unit-Euler model (finite induction, Jensen, weighted AM–GM; P452 §6), replacing v1's R2-G Thm 1.1.
**Stated.** Δ[R-T2] `MONOMIAL_ONSET` becomes `ONSET_INCREMENT_MODEL`, "onset increment model": "a quantity the recurrence
leaves below its steady order at its fixed point grows by a per-step increment (Euler steps) that is a sum of terms,
each a width-independent coefficient times one product of the normalised sizes of the quantities it reads (P452 T2a's
pair model). Its first onset takes at least c n^sigma_lo steps whatever the coefficients' signs (P452 T2b Thm 2.1); the
upper end C n^sigma ln n assumes every coefficient nonnegative and bounded, and bounded below on the certifying terms,
whose sums are in K_S at a uniform density (P452 T2a Thm A)." New `ONSET_SATURATION`, "saturation after onset", only
with a per-quantity upper end: "a quantity that reaches its steady order stays within width-independent bounds of it
(both halves of (S)); K_S need not be a half-line, so a quantity can fall back (P452 T2a E3: exponent 3 becomes 4)."
**Plants.** LP checker: fault A = [[0,3],[1,2]], d = (1,10), e = 0 certified at σ = 2 (min d/α) or the Perron value;
clean σ* = 11, δ = d, y = e₂. Δ finite K: fault x_{k+1} = x_k + x_k² + c·1[k = 0], d = 3, at σ*(𝒫∖pair) = 3; clean
exponent 0. Δ E3 (ẋ₁ = x₁², ẋ₂ = n⁻³x₁, d = (1, 2)): fault quantity 2 at σ* = 1; clean L₂ = 3 with (S). Δ x² (c = 1)
plus x² (c = −1): fault an upper bound; clean [σ_lo, ∞). Δ gain-1 κ > 2: fault ODE; clean Euler. Refusals: A < 0, d ≤ 0.
**Validation.** Exact Euler tests (numpy): R2-G §1.4's σ* = 11, 11/3, 1 (n log n), ½; Δ T2a E3 (T₂/n³ bounded), E4
(σ* = 3, T/(n³ ln n) ∈ [2.1, 2.4]), T2b CE-A (exponents 1, 3, ∞), finite K; `test_provenance.py` :929 gets a window.
Cloud: R2-F's deep linear (L = 2) and two-layer tanh nets, n = 1024…8192, 3 seeds, τ − ½ ln n/ln r = O(1) (Thm 4.4(c)).
**Release models.** No coefficient changes; a window replaces None where `first` is None (candidate: K3's depth stack).
**Size:** M–L (~400 src, ~600 Lean, ~250 test lines).

## Task 7: discharges P450 and P452 allow

**Implements.** R2-G §2; T1c C1 / C2; P450 T3 §T3.3, R2-F Cor 4.2; A9, A10. Δ P452 T4a Lemma R⁺, Thm A(i); T4b Thm B.
**(a) Readout coherence, first step** (`assumptions.readout_coherence` :583, `provenance.coherent_readouts` :1570).
Discharged on the branch without a sign-flip reason (`Transform.keeps_sign`). Δ Under FB the read is fresh: given δ,
Thm 2.1's direction part is unchanged (ζ holds the read's side variables); a nonzero Δx at the read stays with the
upstream update's statements [v2 inference from P452 T3 Lemma 1.1, unrefereed]. Wording: "For the first upstream step
on one sample, one use per matrix, W iid Gaussian: derived per data draw (P450 R2-G Thm 2.1). The change through W's
own transpose is live iff E[Z psi(Z, zeta)] != 0, true for every odd nondecreasing step map psi not identically zero.
With the backward depending on W x0 the theorem gives a lower bound, for SGD at every fan ratio and for sign-type steps
once fan_in/fan_out exceeds a constant, which holds along every ray where the coherent and CLT gains differ. That the
input change is nonzero at the read is the upstream update's statement. Later steps, a batch and a reused matrix stay
assumed." Lean (clean): `odd_monotone_stein`, ‖W₀b‖² = ⟨a,b⟩² + ‖W_⊥b‖².
**(b) `FIRST_STEP_ALIGNMENT` (:2229), `UPDATE_INPUT_ALIGNMENT` (:1510)** (`rules.tested_use_stated` :393) Δ[R-T3 §1, §7].
`FIRST_STEP_ALIGNMENT` is discharged where B·T grows along no axis (ν ~ r/fan_in → 0 over the step's own rows, which FB
leaves unchanged). The next step reads fresh inputs, so T1c C1's deterministic k_S = 2 does not apply: item 5's clause
does. Both are replaced by `INIT_NONATOMIC` + "batch Gram of the column preactivations nonsingular, every chi_u nonzero"
+ `SMALL_LR_SUPPORT`; kept where B·T reaches a growing fan.
**(c) `USE_SUM_NONCANCELLATION` (:1554): reworded, not discharged:** "...has a nonzero population coherent part (P450 T3
§T3.3: gamma = 1 iff it is; an exact zero at every n gives gamma = 1/2; a zero only in the limit leaves gamma <=
max(1/2, 1 - 1/(2c)) at P = n^c, R2-F Cor 4.2). A data-law premise: the sampled check validates it at the base build."
**(d) `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (`assumptions.py` :726): exponent part discharged in D0 (ii)** Δ[R-T4 §4].
In (C1)–(C5), g a retained query, ‖W₀ᵀg‖²/(nσ²ms(g)) has a deterministic limit ≥ ms(g − Gc̊)/ms(g) > 0, O_P(n^{−½})
fluctuation (P452 T4a Lemma R⁺ + Thm A(i), T4b Thm B; P60c needs a query budget growing with width). Where
`trainedCltClass` admits the derivation the exponent rests on `TRAINED_CLT`. Kept: the coefficient, finite width, sign /
Lion / H_ε, (RS)-breaking damped sources, top-k, growing query budgets or fan ratios. The init statement is unchanged.
**Plants.** (a) fires on a batch-2 readout, a reused matrix and an even step map; discharges a one-use B = 1 readout
under sign. (b) fires when B·T grows with width, clean at fixed B·T. Δ (d) fires on a sign-trained hidden matrix, a relu
MLP, a top-k router and an H_unif attention W_Q; clean on a GELU MLP + AdamW at fixed ε̃.
**Validation.** `tests/test_readout_coherence.py`: R2-G's κ = 1, 16, 64 table (n_out = 256), ρ_op near 0.7071 / 0.8246 /
0.8958 (SGD), 0.6397 / 0.6689 / 0.7179 (sign). Δ (d): cloud, GELU MLP + AdamW, steps 2–5, n = 2^10…2^14, 3 seeds:
the ratio converges, spread shrinking like n^{−½}.
**Release models.** No exponent moves; (a) narrows `READOUT_COHERENCE` to later steps, batch and reuse on fan_in >
fan_out uses; (d) discharges nothing (D0 (ii) fails). **Size:** S–M (~150 src, 2 Lean claims, ~200 test lines).

## A. Ambiguities against the code's semantics (v2)

Resolved: v1's A1 (FB), A4 (Euler, fixed batch), A5 (pair LP), A7 (3b). Open: A2 (D0 fits no release model), A3 (k = 3
means: sign only), A6 (C8: every δ), A8 (W₀·Δx_built later). New: P452 T5's Models T, F and "3, D" table are fixed-batch;
ρ̄_*^{(k)}(δ), c_{u,k}(δ), token patterns and r₁₂ need ν, which the engine does not take: data clauses are stated.

## B. Dependency waves (re-derived)

**3 → 5a, 5d** (`_orders`, `alignment_params`, placement; `in_law_sources`, `eps_regime`, `SMALL_LR_SUPPORT`). **6 ∥ 3**;
merge 6 before 5a (`Orders.first`, round cut). **5b, 5c's Lean checkers**: no Python consumer, start now. **5a → 5c-Python,
5d, 7(d)** (`alignment_steps.py`, `unaligned_sums`, `trainedCltClass`). **5d → 7(b)** (`INIT_NONATOMIC`). **7(a, c)**
free. Audit task 1 (Adam β domain) precedes 5d's Adam cells; audit task 4 ((RS_lim), norm → kink) supplies premises.
**Waves:** 1 = 3, 6, 7(a, c), 5b, 5c-Lean; 2 = 5a; 3 = 5c-Python, 5d, 7(d); 4 = 7(b).

## C. Blocked on new mathematics (open problems)

- **O1 (5c p = 1).** Causal LM, final RMSNorm y_u → z_u, sign / Adam (H_ε) / Lion / Muon / SGD ± mom, FB: prove for
  ν-a.e. δ (n → ∞, then t → 0) S_u(θ_{k−1}; ξ^{(k)})/t → c_{u,k}(δ) = −Σ_p η̂_p E⟨χ̊_u, ∂_p z_u(ξ^{(k)})·Σ_{m<k} U_*^{p,(m)}⟩
  and decide ν(c_{u,k} = 0) = 0 from (graph, token law); check P452 T1's vector-χ extension against T1c's NA₀ / (L).
- **O2 (5c).** When c_u = 0, decide k ∈ K_{S_u} at level 2 (φ(z) = ⟨χ̊, z⟩ + Var_U(z) + O(|z|³)), at k ≥ 3 and under FB.
- **O3.** With AdamW's −η̂λ(k−1)θ₀ in D^*_{k−1} and c_u, prove the a.e.-nonzero criteria unchanged (or correct them).
- **O4 (D0, every release model).** (RS) and a trained CLT when a MatMul input moves only through damped zero-limit
  sources, also at ε_n/s_n → 0 on them (regime (b)); Q_ε is only C^{1,1}. **O5 (V4.1, K3).** The same with top-k
  selection under an atomless-margin premise. **O6.** The FB lift of T4a Thm A / T4b Thm B, as T3 Prop 6.1 for R2-B.
- **O7.** Sign / Lion / H_ε on hidden matrices: a premise restoring n^{−½} for matrix–vector sums after one discontinuous
  level; nested discontinuities at k ≥ 2 (T4b (X*), T4a Conj G).
- **O8 (item 5).** Certify ν(ρ̄_*^{(k)} = 0) = 0 on release-like data ((AN) for deep programs, token patterns under
  position-mixing attention) and a data-uniform p_k(t) ≥ 1 − Ct. **O9 (5d).** Mean-type k ≥ 3 under Adam / Lion with FB.
- **O10 (3b).** Exact orders of ε's leader for second-generation, non-product zero-variance, row-cell and matrix sources;
  a history bound for falling steps. **O11 (3a).** Under FB, do sign and Adam in regime (b) keep "no atom at k = 2, 3"?
- **O12 (6).** Per-quantity onset with signed or gated terms (tropical path theorem); F-dominators of unknown sign; the
  polylog window of later T_i; gain-1 rows at |m| = 1.
