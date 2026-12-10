# O5a: trained CLT with top-k selection (V4.1-Flash, K3)

Read/think only; no code run. Sources: referee `results/audits/P452_referee_T4.md` (wins), P452 `T4a.md` (Thm A, (A1),
Step 0, Cor 3.4, Thm B), `T3.md` Prop 6.1/6.2, spec `p450_followups_v2.md` §0/§C, engine master
(`primitives/route.py`, `keymask.py`, `tp/select.py`, `assumptions.py`, `provenance.py`), models
`experiments/models/{deepseek,kimi}.py`, release protocol. "T4a Thm A" is used only through its referee-confirmed
statement; nothing below re-proves it.

## 0. Verdicts

| # | Claim | Status |
|---|---|---|
| 1 | H1 (every release top-k is a scalar-level selection over a fixed finite set) | **CONFIRMED** for V4.1 router + indexer and K3 router at fixed width-axis configs; **REFUTED** along the experts/granularity axis (E, k grow: growing member set, out of class) |
| 2 | Positive-margin theorem: selection = limit selection w.p. 1 - O(n^{-q/2}); T4a Thm A / T4b Thm B conclusions unchanged (same IF, n^{-1/2}); also scalar-level relu | **CONDITIONAL** (T1) on T4a Thm A + (M) + (RS) per cell; the only non-citation step is the coupling, proved |
| 2' | (C3) refinement: kinks on scalar-level arguments with positive limit margin are in class | **CONDITIONAL** (C1) |
| 3a | Init router (engine-derived readout rule: logit limit 0, all experts tied): selection = F(ζ) exactly, ζ ~ N(0, G_n ⊗ I_E); downstream limit is a mixture; deterministic-centred CLT **FAILS** | exact law **PROVED**; failure **REFUTED-by-counterexample** (CE-A, CE-B) |
| 3b | Replacement at init k = 0 (forward + gradient reads): conditional CLT given ξ, stable mixture limit, rate n^{-1/2} within each cell, non-Gaussian within cell when Cov(IF, ζ) ≠ 0 | **CONDITIONAL** (T2) on T4a Thm A + Cor 3.4 + (H-G) |
| 3c | SP-type logits (O(1) random) at init | **CONDITIONAL**, same T2 (easier: ζ enters at O(1) as an external constant) |
| 3d | Margin premise from the init law | **PROVED at k = 0** for iid-Gaussian-row readout routers (P(tie) = 0, explicit near-tie bound, L2); **OPEN** for k ≥ 1 (two-scale, needs Gaussian field with nonsingular covariance at the tie) |
| 3e | Data-law atomlessness at later steps | **REFUTED as stated** for discrete token batches (no atomless ν); replaced by a per-batch check (§3.5) |
| 3f | Indexer at init (rms_norm over fixed index_dim of vanishing readouts) | **OPEN**: positive energy in (A1) fails (0/0); scale-free random direction; see O5a-1 |
| 4 | Any top-k needs T4a Thm B's (OBL)/(OD)/(P1)-(P3)? | **NO**: none of the release selections is an Outer/row-level kernel; (P1)-(P3) are vacuous |
| 5 | Engine decision procedure with soundness + Lean statements | §5 (decision: graph + exchangeability; soundness CONDITIONAL on T1/T2) |
| 6 | k ≥ 1 with tied limits, router/indexer training under the mixture | **OPEN** (O5a-2) |

Release status: the three release models stay outside the class for the MoE/indexer arms at init (tied limit) and for
training k ≥ 1. T1 would cover them only where the engine's TP series shows a positive leading-order gap.

## 1. Classification (code-verified)

Facts read from the code (file:line on master):

| Selection | Scores | Fixed along width? | Scalar-level? |
|---|---|---|---|
| V4.1 MoE (`deepseek.py:118-133`; `sparse_swiglu_route` :86) | sqrt_softplus(router(x)), router = Linear(d, E): fan-in d grows, fan-out E fixed; strictly increasing map; bias buffer `balance` | E = 8, k = 2 (release PROTOCOL "Models"); ×granularity jointly, a separate axis | yes: scores tensor dims (batch, positions, E) all fixed; ζ_{t,e} = n^{-1/2}⟨w_e, x_t⟩ is a Moment of an initial vector (`provenance.kind_of`: "fn") against a program vector |
| V4.1 indexer top-k (:155-191, :246) | I_{ts} = Σ_h w_{th} relu(q_{th}·k_s/√di), q = rms_norm over di of a readout of the latent, k = rms_norm over di of Linear(head_dim → di)(kv_c) (V4.1) or readout of x (V4), w = Linear(d, H_I)(x) | di = 32, H_I = 4, head_dim = 64, top-k 64 / 128, window 128, T = 1024 (`sweep.py:78`): all in `Dims`, none a function of width | yes: finite family of readout scalars composed with rms_norm (fixed dim), relu (kink), bilinear |
| K3 MoE (`kimi.py:155-170`) | sigmoid(router(x)), x = RMSNorm output | fixed E, k = 2·granularity | yes |

- H1 **CONFIRMED** on these. The only other selection-like maps are constants (window, blocks masks) or smooth
  (softmax over fixed positions, Sinkhorn, sink_softmax). K3 has no key top-k (grep: only `route` at :168).
- Row-level arguments: none (no per-feature / per-channel top-k, no growing candidate set). Along the experts or
  granularity axis E and k grow: the member set grows and `provenance.grows(scores.dims)` is true: out of class.
- Balance bias: `register_buffer("balance", torch.zeros(experts))` (deepseek.py:118, kimi.py:159), passed as
  `bias=self.balance`; **no code in `experiments/` ever writes it** (grep), and `route.limit` refuses a nonzero bias
  (route.py ~:735). In the release replicas b ≡ 0; the real models' load-balancing update is not modelled.
- Causal visibility: a query with visible compressed keys ≤ k selects all: no boundary (the engine has
  `visible_counts`); only queries with more visible keys than k can have a tie.

## 2. Positive margin

**Setting.** A selection instruction j (position t, step k') ranks N_j fixed members by s + b; the program's scalars
Θ include the limit scores θ̊_j. Cell: the selected set. Gap m_j := (k-th) - ((k+1)-th) of the limit ranking scores.

Hypotheses:
- (S) Every selection and every relu used as a kink has a scores tensor with no growing dim (decidable on the graph,
  `provenance.grows`); member counts, k, positions, batch, steps K fixed.
- (T) The program with each selection (and kink) replaced by its constant is in T4a Thm A's class: (C1) Gaussian
  matrices/readout rows iid with all moments, (C2) AdamW at ε̃ > 0 (or SGD/Muon), (C4)/(RS) at every MatMul on the
  cell's limit Grams, (C5).
- (M) m := min_j gap_j > 0 over every selection of every forward pass of steps ≤ K at the TP limit; every kinked
  scalar (relu argument) has |θ̊| > 0. The limit scores are deterministic (fixed batch); σ̊_j := the limit cell.
- (B) b_j is an n-independent constant or a deterministic function of cell history (e.g. sign of load - mean).

**Lemma 2.1 (cell lemma, deterministic). PROVED.** Let θ, θ̊ ∈ ℝ^N, S̊ the top-k set of θ̊ with gap m > 0. If
‖θ - θ̊‖_∞ < m/2 then the top-k set of θ is S̊ (unique, no tie). *Proof.* a ∈ S̊, b ∉ S̊: θ_a - θ_b >
θ̊_a - θ̊_b - m ≥ 0. ∎ Same with bias b (θ → θ + b) and with the relu pattern (|θ̊| > r, ‖θ-θ̊‖ < r).

**Theorem T1 (positive-margin trained CLT). CONDITIONAL on (S), (T), (M), (B).** Let Θ_n be any finite set of the
program's scalars. Then:
(a) P(some selection of steps ≤ K differs from σ̊) ≤ P(E_n^c) + (2C_q/m)^q n^{-q/2} for every q, where E_n is the
rank/Gram event of T4a Lemma R⁺ and C_q the constant of T4a Thm A(iii);
(b) Θ_n = Θ_n^{σ̊} on the complement of that event, where Θ^{σ̊} is the program with every selection frozen at σ̊;
(c) T4a Thm A(i)-(ii) hold for Θ_n: Θ_n → Θ̊ (computed with σ̊), √n(Θ_n - Θ̊) ⇒ N(0, Var IF), IF from T4a §3.2 for the
frozen program (no flip-surface term: selection is locally constant), centring at the TP limit, rate O_P(n^{-1/2});
the same conclusions for T4b Thm B's rate (scalars; vector rms needs 𝓗(c), per the referee).
*Supports:* D0 (ii) with (C3) weakened to (C3′) below; engine `TRAINED_CLT` for MoE/indexer arms.
*Proof.* Frozen program: replace each selection op by the 0/1 mask of σ̊ (finite, deterministic), each relu by its
limit branch. By (T) + (S) it satisfies (A1)-(A2) (masks constant, weights s_e/Σ_sel s smooth at limit scores, (RS) on
cell Grams). Step 0 of T4a localises each kernel's scalar dependence to a ball around θ̊; choose the radius r ≤ m/2.
(a): by T4a (iii) for the localised frozen program, L_n := max over selection scores |θ_j(P_n) - θ̊_j| has
‖L_n‖_q ≤ C_q n^{-1/2}; Markov gives P(L_n ≥ m/2) ≤ (2C_q/m)^q n^{-q/2}. (b): induct over instructions in program
order; the first instruction where actual and frozen programs could differ is a selection whose argument equals the
frozen program's on {L_n < m/2} ∩ E_n, hence by Lemma 2.1 selects σ̊. (c): Θ_n and Θ_n^{σ̊} agree off a
probability-o(1) event, apply T4a Thm A to the frozen program. The rank event E_n of Lemma R⁺ is "finitely many
localised Gram/s² scalars within δ of their limits" (T4a §1 *Order*), so its complement has the same Markov rate; I
read it that way and mark the rate in (a) accordingly. ∎

**No circularity:** σ̊ is defined by the TP recursion itself (limit scores computed with earlier selections at their
limits); (M) is a statement about that recursion.

**Corollary C1 ((C3′), scalar-level kinks).** In D0 (ii), (C3) "no relu, abs, top-k" is weakened to: every non-PC^{1,1}
map has a scalar-level argument (S) with positive limit margin (M). Reason: T4a (A1) requires regularity only *near the
limit* θ̊; a relu on a scalar with θ̊ ≠ 0 is linear near θ̊. Row-level relu (argument a row of a width vector, density
at 0) stays excluded (T4a §5, referee Cor 5.2).

**Which Grams for (RS).** The expert matrix W^e is queried only with the selected tokens' vectors: forward inputs
{x_t^{(k)} : t ∈ S_e^{(k)}} for every step k at which e is selected, and backward cotangents {c w_{t,e} g_t : t ∈ S_e^{(k)}}
(c w g = 0 off the selection: absent, not zero queries). (RS) is the nonsingularity of the Gram of that retained family
and s̊² > 0 of each new backward query, computed at σ̊. An expert with S_e empty at every step has no queries and is
irrelevant. A single selected token is fine if its RMS > 0. For the attention keymask the selection only zeros scalar
softmax coefficients; the downstream W_o Gram is that of {y_t = Σ_s P^{σ̊}_{ts} v_s} (singular if two queries have
equal rows: an existing, selection-independent (RS) issue). The Gram depends on σ̊, so the engine decides (RS) per cell.

**Balance bias.** In release b ≡ 0, so the ranking is the ranking of the logits: the tie class of §3. If b were a fixed
n-independent vector with distinct entries, it dominates logits that vanish like n^{-1/2} (engine router: init std
n^{-1}, mult 1): positive margin min gap(b), T1 applies. A bias updated from loads (sign of load - mean) is a function
of the selection cell, so under (M) it is deterministic (b̊_k = β(σ̊_{<k})); the premise then reads at s + b̊_k. Integer
loads tie often: such ties are about b's update only, the ranking margin is what (M) needs.

**Indexer relu.** Same treatment: 1[q_h·k_s > 0] is locally constant at positive limit pre-activation. A plateau
I_{ts} = 0 (all relu inactive) is *not* a discontinuity: it is an open region where the tie-break (an index rule,
n-independent) decides; the discontinuity set is {I_a = I_b} minus that plateau, which is null whenever I_a - I_b is a
nonconstant analytic piece. (The executor's torch.topk tie-break is unspecified; the engine already refuses a boundary
tie, `tp/select.py` TIED.)

**What T1 does not say.** The selection is held at σ̊_k per forward pass; σ̊_k and σ̊_{k+1} may differ. It does not
discharge `SELECTION_FIXED` / `RESELECTION_*` (a step Θ(1) in scores crosses a Θ(1) margin between steps).

## 3. Tied limits (the engine's router is a tied limit at init)

### 3.1 Engine scaling of the router
Findings log 2026-10-07: for a fixed expert count the router (fan-in d growing, fan-out E fixed, a readout) derives
init std n^{-1}, multiplier 1, Adam lr n^{-1}, ε 1 (multiplier-free gauge). With x_t of unit RMS the logits are
r_{t,e} = n^{-1}⟨w_e, x_t⟩ ~ n^{-1/2}: **limit 0 for every expert, a tie at order 1**; its init gradient is a zero-limit
sum (H_sym: iid symmetric readout rows, gradient odd in the row sign, P450.md table). `tp/select.py` already says "a
router's scores at init are all act(0) to leading order, the logits' n^{-1/2} fluctuation being what separates them".

### 3.2 Exact init law
Let ζ_{t,e} := √n r_{t,e} = n^{-1/2}⟨w̃_e, x_t⟩ with w̃_e iid N(0, I_n) (rescaling of the init), independent of every
quantity R that does not use the router rows (true at the layer where they first appear: the rows are fresh).

**Lemma 3.1 (PROVED, exact at every n).** Conditional on R, ζ ~ N(0, G_n ⊗ I_E), G_n := (⟨x_t,x_{t'}⟩/n)_{t,t'}, a
function of R, G_n → G̊ in probability. With b = 0 or b constant across experts and a strictly increasing score map
(sqrt_softplus, sigmoid, exp), Sel_n(t) = top-k of (ζ_{t,e})_e =: F(ζ)(t) *exactly*, and F is positively homogeneous of
degree 0. *Proof.* Gaussian linearity; monotone maps preserve the order. ∎

**Lemma 3.2 (near-tie bound, PROVED).** For one token with G_tt = g > 0: P(some pair |ζ_e - ζ_e'| < δ) ≤
C(E,2) δ/√(π g). *Proof.* ζ_e - ζ_e' ~ N(0, 2g), density ≤ 1/(2√(π g)), so P(|·| < δ) ≤ δ/√(π g); union bound. ∎
Consequences: P(tie at the cutoff) = 0 exactly; if the true ranking score is n^{-1/2}ζ + n^{-1}η with η = O_P(1), the rescaled perturbation is n^{-1/2}η and
P(Sel_n ≠ F(ζ)) ≤ C(E,2)·2M n^{-1/2}/√(π g) + P(|η| > M) = O(n^{-1/2}) (a pair flips only if |ζ_e - ζ_e'| < 2n^{-1/2}M).
This is the init instance of `ROUTE_MARGIN` with β = 1 and of `TWO_SCALE_SELECTION` (lexicographic (coarse score 0,
fresh readout)): proved here for k = 0, b equal across members, nothing else.

### 3.3 The limit object
Write ζ = (G_n^{1/2} ⊗ I)ξ with ξ ~ N(0, I) standard, **independent of R by construction** (ξ | R ~ N(0,I)).

- (H-G) G̊ ≻ 0 on the router-input Gram across the fixed tokens (RMSNorm gives G_tt = 1; distinct tokens' limit
  inputs linearly independent; needed so G^{1/2} is C^{1,1} near G̊. If only G̊_tt > 0 is known, Lemma 3.1/3.2 and
  the cell law still hold; the CLT part below needs (H-G)).
- Conditional on ξ, the init forward and init-gradient program is a program in R with the *external constants* ξ:
  scores enter as the Scalar G_n^{1/2}ξ (scaled by n^{-1/2} in the μP case, by 1 in the SP case, a smooth Scalar
  instruction of a Gram, in class for G̊ ≻ 0), and the selection is the constant cell F(ξ) (homogeneity: F(G_n^{1/2}ξ)
  depends on n only through G_n, constant near G̊ off the null tie set). Router rows enter the init forward/gradient
  *only through ζ* (the row-wise gradient entries Σ_t g_{t,e} x_{t,i} contain no w̃).

**Theorem T2 (tied/random router logits at init, k = 0). CONDITIONAL on (S), (T) for each cell of positive
probability, (H-G), router rows iid Gaussian, b equal across members.** Let Θ_n be scalars of the init forward and
init-gradient program (all layers; layer ℓ's router rows fresh given the earlier program, ξ^{(ℓ)} independent). Let
σ(ξ) := F(G̊^{1/2}ξ) (hierarchical over layers: G̊^{(ℓ)} depends on earlier cells), Θ̊^σ(c) := the TP limit of the frozen
program with router-logit constant c. Then
(a) Sel_n = σ(ξ) (cells) with law μ_{G̊}(σ) := P(F(G̊^{1/2}ξ) = σ) + o(1); μ_G has no atom at ties.
(b) μP-type: (Θ_n)_n ⇒ Θ̊^{σ(ξ)}(0): a **mixture** of deterministic limits indexed by the cell; Θ_n has O(1)
fluctuation whenever Θ̊^σ(0) depends on σ (CE-A).
(c) Conditionally on ξ: √n(Θ_n - Θ̊^{σ(ξ)}(n^{-1/2} G_n^{1/2}ξ)) ⇒ N(0, Σ^{σ(ξ)}) and, with the centring expanded,
√n(Θ_n - Θ̊^{σ(ξ)}(0)) ⇒ ∇_cΘ̊^{σ(ξ)}(0)·G̊^{1/2}ξ + Σ^{1/2}N, N independent of ξ (stable convergence, T3 Prop 6.1's
dominated-convergence argument). Within each cell the rate is n^{-1/2}; the limit law within a cell is
Law(∇_cΘ̊^σ·G̊^{1/2}ξ + Σ^{σ,1/2}N | ξ ∈ C_σ), **non-Gaussian and not centred at the cell's TP limit whenever
∇_cΘ̊^σ ≠ 0** (CE-B).
(d) SP-type (logits ζ at O(1)): same with c = G_n^{1/2}ξ an O(1) constant: (√n(Θ_n - Θ̊^{σ(ξ)}(G_n^{1/2}ξ)), ξ) ⇒
(Σ^{σ(ξ)1/2}N, ξ): Gaussian within the cell, centring random but ξ-measurable; no cone-conditioning term.
*Supports:* what replaces TRAINED_CLT at tied selections; the engine's `tp.select` lexicographic reading at init is
the conditional-on-ξ limit (one draw of the mixture).
*Proof.* (a): Lemma 3.1, (H-G) and the portmanteau theorem (cells open off the null tie set; G_n → G̊). (c),(d): for
a.e. ξ, the conditional program is T4a Thm A's program with n-dependent constants c_n → c (T4a Cor 3.4: centring at
Θ̊(c_n), here c_n = n^{-1/2}G_n^{1/2}ξ → 0 resp. G_n^{1/2}ξ → G̊^{1/2}ξ; G_n is a Scalar of R, so the constants
depend on R smoothly only through G_n, a C^{1,1} Scalar at G̊ ≻ 0); selection frozen at σ(ξ) by Lemma 2.1 (nonzero
rescaled gap a.s., Lemma 3.2). Then for bounded continuous f, g:
E[f(√n(Θ_n - Θ̊(c_n)))g(ξ)] = ∫g(x)E[f(·)|ξ = x]φ(x)dx → ∫g E f(Σ(x)^{1/2}N)φ dx by dominated convergence (no uniformity
in x needed, exactly T3 Prop 6.1). The μP expansion Θ̊^σ(n^{-1/2}c) = Θ̊^σ(0) + n^{-1/2}∇Θ̊·c + O(n^{-1}) gives (c). (b)
follows from (a) and consistency. ∎
*Scope limits (honest):* k = 0 only: from step 1 the router rows enter the program through updates (entries of
Q(Σ_t g_{t,e}x_{t,i})) and x^{(k)} depends on ζ^{(0)} at O(n^{-1/2}); T3 Prop 6.2 states the same obstruction ("if v
depends on R₀ ... the block is not a fixed Gaussian vector"). Hierarchical layers with several routers are covered
because each layer's rows are fresh given the earlier program.

### 3.4 Counterexamples (hand-checked)
**CE-A (deterministic-centred CLT fails; O(1) fluctuation).** E = 2, k = 1 (normalised, weight 1), T = 2 tokens with
x_1, x_2 of unit RMS and Gram [[1,ρ],[ρ,1]], ρ = 1/2. Experts: frozen A_1, A_2 ∈ ℝ^{n×n} iid N(0,1/n), y_t =
A_{sel(t)}x_t, Θ_n = n^{-1}⟨y_1, y_2⟩. Router rows w̃_1, w̃_2 iid N(0, I_n), independent of A, x. Then:
- sel(t) = 1 iff d_t := ζ_{t,1} - ζ_{t,2} > 0; Cov(d_1,d_2) = ρ + ρ = 2ρ (one ρ per expert), Var d_t = 2, corr = ρ = 1/2. By Sheppard, P(sel(1) = sel(2)) = 1 - arccos(ρ)/π = 1 - (π/3)/π = **2/3**.
- Same expert: Θ_n = x_1^T A^T A x_2/n → ρ (E[A^TA] = I, concentration O(n^{-1/2})) = 1/2. Different experts:
  A_1x_1, A_2x_2 independent isotropic: Θ_n = O_P(n^{-1/2}).
- So Θ_n ⇒ (1/2)·Bernoulli(2/3): mean 1/3, variance (1/4)(2/3)(1/3) = 1/18. Not concentrated: a deterministic TP limit
  does not exist, and √n(Θ_n - c) has no limit for any constant c. The engine's size read is fine (O(1) with
  probability 2/3), its attainment read "CLT size" is wrong on a probability-1/3 event (spec §0: "a zero on a data
  event is a data probability, never CLT-read").
**CE-B (non-Gaussian, shifted limit with a deterministic TP limit).** E = 2, k = 1, T = 1, g = G_11 = 1, sigmoid
scores, **unnormalised** weight, Θ_n := s_{sel} = σ(max(ζ_1,ζ_2)/√n). TP limit Θ̊ = σ(0) = 1/2 in every cell.
σ(x/√n) = 1/2 + x/(4√n) + O(n^{-3/2}), so √n(Θ_n - 1/2) ⇒ M/4, M = max of two iid N(0,1), density 2φ(x)Φ(x).
E M = 2E[ZΦ(Z)] = 2Eφ(Z) (Stein) = 2·1/(2√π) = 1/√π. The limit has mean 1/(4√π) ≈ 0.141 ≠ 0 and the skew-normal
(shape 1) law: non-Gaussian, not centred at Θ̊. T4a Thm A (ii) fails here and its failure is exactly (M) failing.
**CE-C (relu plateau is harmless; the tie-break is not a discontinuity).** I = Σ_h w_h relu(s_h) is 0 with
probability 2^{-H_I} per key: inside the plateau the selection is the index rule; the ranking among positives
decides when ≥ k positives (V4.1: T_c ≈ 512-1024 keys, k = 64/128, H_I = 4: ≥ k positives has probability 1 - o(1)
for late queries; for queries with visible count just above k the plateau can contain the cutoff: the cutoff is then
index-decided, deterministic given the sign pattern; cells are still finite and locally constant). No new failure.

### 3.5 Later steps, trained scores (O5 second half)
- A selector has leading-order scores r̊_k (deterministic or ξ-measurable) plus n^{-1/2}Z_k. The engine's rule
  (`tp.select`) is the lexicographic order; the margin premise is: the Gaussian field of the *first order at which
  scores differ* has nonsingular covariance on the pairs tied at the previous order, i.e. P(tie through all kept
  orders) = 0 given the cell. At k = 0 this is Lemma 3.1 (**derived**, not assumed, for iid-Gaussian-row readout
  routers). For k ≥ 1 it needs (i) the joint CLT of (ζ^{(0..k)}) with feedback (OPEN, O5a-2), (ii) that never-selected
  experts keep their init rows (their gradient is zero: routed support, `route.py` docstring) so unselected experts
  stay exchangeable at the coarse level and are separated by fresh readouts: this reproduces `TWO_SCALE_SELECTION`'s
  structure, whose Thm 8 is not formalised.
- **Data-law atomlessness (T3-style "ν-a.e. δ") is not available**: the batch is discrete (finite vocab, fixed
  positions), so ν has atoms and "ν(margin = 0) = 0" is false in general: exactly-tied limit scores on specific
  batches carry positive probability. What is available: (i) structural ties (experts with equal router rows) are
  decided from the graph; (ii) the zero set of m(δ; c) in the base constants c is a proper analytic subset when
  nonconstant: genericity in constants (the engine's `RESONANT_BASE_CONSTANTS` already carries it). So the later-step
  premise stays **stated**: `BOUNDARY_AVOIDANCE`, narrowed at init (k = 0) to a theorem for readout routers.

## 4. Do any of these need (OBL)/(OD)? **No.**
T4a Thm B is for Q(κ(ω_i, ω_j))φ: a discontinuity whose argument varies along the summed width index. Every release
selection argument is a function of finitely many width-contraction scalars (§1), so its discontinuity set is a
*scalar* set {θ : tie}; in the coupling it is a Scalar instruction S(θ) frozen on an event of probability 1 - O(n^{-q/2})
(T1) or a finite-cell mixture (T2). (P1)-(P3) concern row/pair kernels and are vacuous. The obstruction of T4a §5
(an n^{-1/2} fraction of rows moves O(1) after a *row-level* kink) does not arise: a scalar-level flip moves *all*
rows coherently but with probability o(1) (T1) or by a cell label (T2). The one place where a row-level kink could
sneak in is a selection with a width-growing scores dim (E ∝ n or per-feature top-k): excluded by (S).

## 5. Engine decision procedure and soundness

For each op with a selection (`route`, `keymask(mode="topk")`, a relu/abs-type scalar kink):
1. **Level** (graph): `provenance.grows(scores.dims)` is false and member count, `top` fixed along every scaling axis
   (`count_grows`), no growing positions. Else **refuse the CLT licence** (row-level/growing member set; keep stated).
2. **Boundary exists?** (graph, `visible_counts`): k ≥ visible members at every query ⇒ no selection boundary, constant
   mask, in class.
3. **Class of the leading ranking scores** (from the TP series, `tp.select.topk_mask` orders):
   - **P** (leading orders differ across members at the cutoff, deterministic, gap ≥ certified separation): `SELECTION_MARGIN`
     stated with the measured gap; T1 applies; certified only where the leading scores are exact (distinct rational
     biases, or exactly closed-form limits). A numerically computed gap is a *state*, not a certificate (ROUNDING).
   - **F** (tied to leading order by exchangeability: iid router rows, same input, no distinguishing deterministic
     term; the engine's μP router at init) and the first differing order is a fresh readout Gaussian field with G̊_tt
     > 0: Lemma 3.1 certifies ties-null at k = 0; **TRAINED_CLT not licensed** for any scalar whose cell-limit depends
     on the cell; state `MIXTURE_SELECTION` (the TP limit is a draw from the cell law μ_G; exponents are unchanged if
     they are cell-independent, which holds for the engine's route rules whose cell dependence is only through k/N).
     Size reads use the max over cells; attainment reads carry the atom.
   - **T** (tied through every kept order: shared router rows, structural tie): refuse (`TIED`), unchanged.
4. A scalar-level relu is class P iff its limit argument is nonzero (certified like P), else class F/T for its argument.
5. (RS) is decided per cell on the cell's limit Grams of the retained queries (§2); in class F the engine can decide
   it only for the cells it enumerates (or for a cell-independent sufficient condition); otherwise stated.

**Soundness statement (S5).** If the procedure returns P for every selection and kink, and the rest of the program
satisfies (C1), (C2), (C4)-(C5) with (RS) at σ̊, then T1 gives TRAINED_CLT for the MoE/indexer arms with the same
Σ (frozen-program IF). If it returns F for some selection and (C1)-(C5) hold per cell, then for init (k = 0) T2
applies and the licence is the conditional/mixture one. In every other case no licence (conservative). This is sound
*conditionally* on T4a Thm A (cited, referee-confirmed) and Cor 3.4.

**Premises discharged / narrowed.**
- spec D0 (ii) (C3): replaced by (C3′): top-k and relu admitted at scalar level with positive limit margin (C1).
- `BOUNDARY_AVOIDANCE`: derived at init (k = 0) for iid-Gaussian-row readout routers (Lemma 3.1/3.2); still stated after training.
- `ROUTE_MARGIN` β = 1: its Gaussian-at-init instance is Lemma 3.2 (P(near-tie) linear in δ); `TWO_SCALE_SELECTION`: k = 0 instance proved.
- `SELECTION_FIXED`, `RESELECTION_*`, `ROUTE_FLIP` (`keymask.py`, `route.py`): not discharged (§2 last remark).
- `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`: for MoE experts at positive margin the referee's exponent-level statement
  transfers per cell (Lemma R⁺ on the frozen program); at tied limits only the conditional-on-ξ version at k = 0.

## 6. Lean-formalisable statements
1. `topk_cell`: for `θ θ' : Fin N → ℝ` and `S : Finset (Fin N)`, `card S = k`, `∀ a ∈ S, ∀ b ∉ S, θ' a - θ' b ≥ m`,
   `∀ a, |θ a - θ' a| < m/2` ⇒ `∀ a ∈ S, ∀ b ∉ S, θ a > θ b` (Lemma 2.1; pure order/ℝ lemma; with bias: replace θ by θ + β).
2. `topk_scale_invariant`: for `c > 0` and strictly monotone `φ`, the strict top-k set of `φ ∘ (c • θ)` equals that of `θ`
   (Lemma 3.1's homogeneity and monotone-map step).
3. `no_tie_atomless`: independent real random variables X_a, X_b with atomless laws ⇒ `P(X_a = X_b) = 0` (Fubini on
   the product, `Measure.prod`, `NoAtoms`); then a.s. no tie at the (k, k+1) boundary by a finite union.
4. `near_tie_bound`: Gaussian difference density ≤ 1/√(2πv) ⇒ `P(|X| < δ) ≤ 2δ/√(2π v)` (Lemma 3.2; needs only the
   Gaussian density bound, Mathlib `gaussianReal`).
5. `selectionClass` (Core-style decision procedure): a Boolean over a record
   `{scoreDimsGrow : Bool, memberGrows : Bool, topGrows : Bool, minVisible : ℕ, k : ℕ}` returning
   `Level.scalar | Level.row`, with soundness `Level.scalar → (the set of cells is finite, card ≤ C(N,k)^positions)`
   (finite-cell premise of the coupling). The class P/F/T split needs the TP series; its soundness is the statement:
   if the leading coefficient arrays of two members are not equal (exact rational arithmetic) the cutoff gap is positive.
6. `frozen_coupling` (abstract): for a finite instruction list whose selection steps are `Fin N → ℝ ↦ finite set`
   composed with measurable maps, on `{∀ j, |θ_j - θ̊_j| < m/2}` the actual list equals the frozen list (induction on the
   instruction list). The CLT itself is not formalised anywhere (referee §4 item 5); T1/T2 stay conditional on it.

## 7. Open problems (crisp)
- **O5a-1 (indexer at init).** rms_norm over the fixed index_dim of vanishing readouts: q = ζ_q/|ζ_q|·√di is a
  scale-free random direction, the limit is random (uniform on S^{di-1} for isotropic ζ), and T4a (A1) "positive energy"
  fails (0/0). Prove a T2-type conditional theorem for the composite F(ζ) = Σ_h w_h relu(·) with the ranking invariant
  under the common positive scale, and decide whether eps_norm (F.rms_norm's finfo.eps, an n-independent constant) turns
  q → 0 deterministically at n ≫ 1/eps (then the ranking is the cubic form w·q·k in ζ and the same cell calculus applies).
- **O5a-2 (k ≥ 1).** Joint stable CLT of (ζ^{(0)}, ..., ζ^{(K)}) with feedback (x^{(k)} depends on earlier readouts at
  O(n^{-1/2})), plus damping of the router update at fixed ε̃ (O4), giving the lexicographic selection law at every step:
  the proof of `TWO_SCALE_SELECTION` (p34 Thm 8) in a proved class.
- **O5a-3.** Uniformity in ξ of Thm A's constants (not needed for T2 but needed for a Berry-Esseen-type rate in the mixture).
- **O5a-4.** Vector rms rates after the selection level (referee's 𝓗(c) gap) apply unchanged: T1 inherits it.
- **O5a-5.** Growing-E regime (E ∝ n, granularity axis): selection over a growing set by scalar scores; not in any
  theorem here.
