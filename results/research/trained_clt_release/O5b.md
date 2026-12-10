# O5b: trained CLT with top-k selection (V4.1, K3)

Sources: referee `results/audits/P452_referee_T4.md` (wins); P452 `T4a.md` (§1 Lemma R⁺, §3.1 Thm A, §3.3 Step 0, §4 Thm B, §5.1
depth / level); `T4b.md`; spec `p450_followups_v2.md` §0 D0, §C O5; engine on origin/master: `primitives/route.py`,
`keymask.py` (:317), `tp/select.py`, `assumptions.py` (`ROUTE_MARGIN`, `BOUNDARY_AVOIDANCE`, `TWO_SCALE_SELECTION`,
`SELECTION_BIAS`), `onset.py` (`DegenerateInit`), `experiments/models/{deepseek,kimi}.py`, `experiments/release/PROTOCOL.md`.
Nothing was executed. "TIE" = limit scores equal at the order where they are first compared.

## 0. Verdicts

| # | Claim | Status |
|---|---|---|
| V1 | Every top-k of the release models (both MoE routers, the indexer, K3's route) is **scalar-level**: its argument is a finite family of width contractions over fixed index sets. None is row- or pair-level, so **T4a Thm B's (OBL)/(OD) are not needed** (§1, §4) | PROVED from the code read (Prop 1) |
| V2 | Partition lemma: true program = Σ_π 1{selection = π}·(frozen program 𝒜^π), exactly (Lemma C) | PROVED |
| V3 | Positive limit margin on every selection: T4a Thm A (i)(ii), T4b Thm B conclusions unchanged, IF of the frozen branch (Thm 1); P(sel ≠ π̊) = o(1) | PROVED; rate O(n^{-q/2}) ∀q CONDITIONAL on H-E |
| V4 | Positive margin **cannot be derived from the init law** and is **false at init for the shipped routers** (iid rows, b ≡ 0): the init pattern is uniform over C(E,k) patterns at every n (Prop 3) | PROVED |
| V5 | Tied limits (the shipped case): limit object is a **pattern mixture** (Π^∞, N^{Π^∞}), selection law = a function of the tie-scale Gaussian Ξ, centre Θ̊^{Π} random, fluctuation conditionally Gaussian but unconditionally non-Gaussian (Thm 2) | PROVED under H1–H3 |
| V6 | Premise H3 (atomless walls) **is derivable at step 0** from Gaussian init and positive input energy; at later steps it is an IF-covariance premise (ND), checkable from T4a §3.2's Σ, failing on codimension-one base constants (resonance ηλ = 1) | PROVED (init); CONDITIONAL (later) |
| V7 | Vectors: a scalar-level selection does **not** create the n^{-1/4} vector exponent of T4b CE1; pattern-conditionally the vector rms is the branch's (Prop 4) | CONDITIONAL on T4b Thm B for the branch |
| V8 | Engine reading "relative size n^{-1/2}" is wrong for any pattern-dependent scalar under TIE (relative size Θ(1)), right pattern-conditionally; law non-Gaussian (CE1, CE2) | REFUTED as stated (hand-checked) |
| V9 | Decision procedure `selectionClass` + soundness (Thm 5); lexicographic top-k lemma = the claim `tp/select.py:topk_mask` lacks (Lemma K) | PROVED |
| V10 | Not covered (OPEN): random-limit coefficients (scale-invariant step on CLT-scale gradient), branch-uniform (RS), law-convergence rate, experts growing with width, fresh batches (§8) | OPEN |

## 1. Level classification (task item 1)

Level = what the discontinuity's argument is, in T4a §5.1's sense. *Scalar-level*: a finite family of program scalars
(Moments / Scalars: contractions over the growing width, entering through fixed index sets). *Row-level*: constant along the
summed width index, argument per row. *Pair-level*: varies along the summed width index inside an Outer sum.

| Top-k | Code | Argument | Fixed along width (release config) | Level |
|---|---|---|---|---|
| DeepSeek MoE route, top-k of s + b, s = sqrt_softplus(router x), normalised weights s_e / Σ_sel s, scale 1.5 | `deepseek.py:86` (sparse), :133 (`route`), router `Linear(d, E)` :114 | z_{te} = ⟨R_e, x_t⟩, tokens t, experts e | E = 4 default, 8 release (`PROTOCOL.md:16`), k = 2·granularity, tokens B·T (seq 1024 release), fan-out E | **scalar** |
| DeepSeek indexer top-k, selector I_{ts} = Σ_h w_{th} relu(q_{th}·k_s/√d_I) | `deepseek.py:155-191`, :246 `keymask(...,"topk",count,selector=index)` | q = rms_norm over `index_dim` of `wq(qr)` (fan-in latent = d/2, fan-out H_I·d_I), k_s = rms_norm(`wk`(kv_c)) (V4.1: `wk` is `Linear(head_dim, index_dim)`: fixed × fixed), w_{th} = `Linear(d, H_I)` | index_dim 8 → 32, index_heads 2 → 4, topk 4 / 8 → 64 / 128, candidates T_c = seq / ratio | **scalar** (relu acts on a contraction over fixed index_dim: scalar-level kink) |
| Kimi K3 LatentMoE route, sigmoid scores, normalised, scale 1 | `kimi.py:155-169`, router `Linear(d, E)` on the full-width x | z_{te} | E = 4 default, k = 2·granularity, fan-out E | **scalar** |
| Fixed masks (`keymask` "window", "blocks", HCA topk=None) | `keymask.py` | none (index arithmetic) | all | not a selection |

Facts read from the code: (i) experts, k, tokens, index heads, index_dim, top-k counts, positions are **fixed along width**; only the
`experts` and `granularity` axes grow E, k (`frontier.py:13` MOE_AXES): top-k over a growing set is **not** scalar-level (OPEN, §8). (ii) The
balance buffer `balance` is `register_buffer(zeros)` (`deepseek.py:118`, `kimi.py:159`) and is **never written** anywhere under `experiments/` or
`tensor_engine/` (grep `balance`): b ≡ 0, so the selection is topk(s) with no bias. No sign-of-load update exists in the repo. (iii) The indexer's
inputs are `detach`ed and it is trained by its own KL loss (`keymask.objective`); the KL reads relu(u), so its gradient contains the kink pattern
1{u > 0}. (iv) The engine's own router init: logits n^{-1/2} at init, step Θ(1) (`findings.md:392`; `findings_log.md:277` "init logits (n^-1/2 by
the init rule)"): a zero-limit Moment with multiplier 1/n (μP readout), ζ := √n z a CLT-scale Gaussian. I did not open the derivation code for
the indexer's `wq` / `w` exponents: they are read through the same readout-like rule (fan-in growing, fan-out fixed), **not verified** (H0 below).

**Prop 1 (PROVED, from the table).** Each selection of the release models is a Borel map F of a finite vector of program scalars, followed by
kernels that, for fixed value of the selection (the pattern), are smooth in the program's vectors and scalars. Proof: the table's arguments are
the only inputs of F (MoE: the E·B·T logits; indexer: u = (q, k, w) and the product u_q·u_k over fixed d_I, through relu = σ·u with
σ = 1{u > 0}, a finite-alphabet pattern); downstream, the route weights w_e = 1{e ∈ Π} s_e / Σ_{Π} s (S > 0 for sqrt_softplus, sigmoid), the keymask
(−∞ off the pattern) and the SwiGLU / softmax kernels are PC^{1,1} given the pattern. No width-summed index enters F. ∎ Hypothesis:
**H0 (scalar form)**: the engine's derived multipliers make each ranking entry a Moment with n-independent constants (readout form, n^{-a}, a ≥ 0 only
where the limit is 0), so that ζ = n^a·Moment is a CLT-scale scalar (T4a Thm A (ii) with Θ̊ = 0). For a fixed-fan-out layer at a = 0 (SP-like init) the entries
are O(1) Gaussian single coordinates, a *random-limit* scalar outside (C1) of the referee's D0 (OPEN, §8).

## 2. The partition lemma and the frozen program

**Selection program.** T4a's NE⊗OR⊤ program with instructions (Sel_j): Π_j = F_j(θ^{(j)}) ∈ 𝔸_j (finite alphabet), θ^{(j)} a finite vector of earlier
scalars, F_j Borel; kernels may take Π_{<·} as a discrete argument. Pattern π = (π_j) ∈ ∏𝔸_j (n-independent, finite, but huge: C(8,2)^{#tokens}
per layer and step). **Frozen program 𝒜^π**: every Π_j replaced by the constant π_j.

**Lemma C (PROVED).** Let E_π := {F_j(θ^{π,(j)}_n) = π_j ∀j}, θ^π the scalars of 𝒜^π. Then (a) on E_π every vector and scalar of the true
program equals that of 𝒜^π; (b) E_π = {Π_true = π}; (c) the E_π partition Ω; so Θ_n = Σ_π 1_{E_π} Θ_n^π exactly, for every n.
*Proof.* (a) Induction on instruction order. Instructions before Sel_j do not depend on Π_j; by induction hypothesis they coincide, so Sel_j in the true
program reads θ^{π,(j)}, equal to π_j on E_π; later instructions then coincide. (b) ⊇: (a) gives true = 𝒜^π, so Π_true = π; ⊆: Π_true = π
means F_j(θ^{true,(j)}) = π_j; (a) applied up to the first j where it could fail gives induction. (c) Π_true is one pattern. ∎
(H: none beyond the program form. Engine computation supported: `Assumptions.held_selection` / `SELECTION_FIXED` are *a branch of this
decomposition*; `route.carried_selections` and the frozen graph the engine already builds for "selection held" are 𝒜^π. A balancing buffer updated
from the integer loads N_e = Σ_t 1{e ∈ Π_t} is a function of earlier patterns: finite state, inside the alphabet, so `SELECTION_BIAS`'s "no counterpart
in the graph" is removed by carrying b in the state, with no analytic term.)

**Lemma K (lexicographic cone; PROVED).** Let z̊ ∈ ℝ^N, δ := min positive gap between distinct values of z̊, ‖v‖_∞ < δ/2, `allowed` ⊂ [N], and
topk break ties by index. Then topk(z̊ + v) = the top k of the total preorder: (allowed, z̊_e, v_e, −index) lexicographically. In particular topk(z̊ + λv) is the
same for every λ ∈ (0, δ/(2‖v‖_∞)). *Proof.* z̊_e > z̊_{e'} ⇒ z_e − z_{e'} > δ − 2‖v‖_∞ > 0; for z̊_e = z̊_{e'}: z_e − z_{e'} = v_e − v_{e'}. ∎
This is exactly the series-order selection of `tp/select.py:topk_mask` (keys = coefficient arrays by decreasing order, `allowed` first, stable index last)
and fills `claim_bridge.py`'s "unclaimed; unproved (the masked case, exact ties (index tie-break) not covered)" for the *selection map*; the series-wide limit
(that the executed width-n selection equals the lexicographic limit) is Thm 2 below.

**Lemma G (init gap; PROVED, hand-checked).** z_e iid N(0, σ²), e ≤ N, Δ = z_(k) − z_(k+1). For a pair, z_e − z_{e'} ~ N(0, 2σ²), density at 0 is
1/(2σ√π), so P(|z_e − z_{e'}| ≤ ε) ≤ ε/(σ√π) and P(Δ ≤ ε) ≤ C(N,2)ε/(σ√π). Exact for N = 2, k = 1: Δ = |z_1 − z_2| half-normal, density at 0 =
2/(σ√(4π)) = 1/(σ√π) (tight). The exact density at 0 for general (N,k) is N!/((k−1)!(N−k−1)!)·∫(1−Φ)^{k−1}φ²Φ^{N−k−1}dx > 0. With
σ = n^{-1/2}c: P(√n Δ ≤ x) ≍ x: the engine's β = 1 in `ROUTE_MARGIN` at init (the Gaussian case) is a proved fact, not a stated one.

## 3. Positive margin (task item 2)

**Setting for Thm 1/2 (hypotheses).**
- **H1 (branch class).** 𝒜^π satisfies T4a Thm A: iid N(0, σ²/n) matrices, non-growing rows with all moments, (A1) every kernel PC^{1,1} *given the frozen
  pattern and frozen kink patterns σ = 1{u>0}* (so relu-of-scalar in the indexer is allowed, relu of a width vector is not), (A2) (RS) at every MatMul of 𝒜^π on its
  limit Grams, n-independent constants, fixed K, fixed batch, AdamW at fixed ε̃ > 0 (Q_ε is C^{1,1}, Lemma Q; unselected experts have gradient exactly 0 ⇒ Q_ε(0) = 0 smooth).
- **H2 (cone).** At the branch limit θ̊^{π,(j)}, F_j is conical: F_j(θ̊ + v) = G_j(v) for ‖v‖ < r_j, G_j(λv) = G_j(v), λ > 0. (True for top-k, relu, sign:
  Lemma K, finitely many hyperplanes.) Case **margin**: G_j constant, i.e. θ̊ off every wall of F_j.
- **H3 (wall nondegeneracy).** The Gaussian Ξ^{π,(j)} = lim √n(θ_n^{π,(j)} − θ̊^{π,(j)}) of T4a Thm A (ii) gives mass 0 to the walls of G_j (sufficient: every
  wall function, a nonzero real-analytic function on the affine support of Ξ, is not identically 0 there; for tied experts: Var(Ξ_e − Ξ_{e'}) > 0).
- **H-E (rate).** P(E_n^c) = O(n^{-q/2}) ∀q for T4a's coupling event E_n (rank / localisation). T4a §1 "Order" paragraph and Step 0 give → 0 and each failure
  event as a deviation of a scalar of the localised program, which is O(n^{-1/2}) in every L^q (V1); the rate of E_n^c is a reading of that paragraph, not stated there.

**Theorem 1 (deterministic selection; PROVED qualitatively, CONDITIONAL for the rate).** Assume H0, H1 for the single pattern π̊ and H2 "margin" for
every Sel_j on 𝒜^{π̊}: **dist(θ̊^{π̊,(j)}, walls_j) = m_j > 0 for all j** (the limit ranking gap of every top-k at every token / step / layer is positive, computed
on the frozen branch's TP limit recursively; a relu / sign argument has non-zero limit). Then
(a) P(Π_true ≠ π̊) → 0; (b) T4a Thm A (i)(ii) hold for Θ_n unchanged, Σ = Var IF^{π̊} (the selection adds no IF term); (c) Θ_n − Θ̊ = O_P(n^{-1/2}) for scalars, and
vector rms as T4b Thm B for 𝒜^{π̊}; (d) under H-E, P(Π_true ≠ π̊) ≤ Σ_j P(|θ^{loc}_{n,j} − θ̊_j| ≥ m_j) + P(E_n^c) = O(n^{-q/2}) ∀q (Markov on T4a (V1)); no exponential / Gaussian
tail is claimed: kernels are PC^{1,1} of polynomial growth, so moments are what Step 0 gives; a Gaussian tail of √n·m would need a sub-Gaussian concentration of the localised program, not written.
*Proof.* Lemma C: Θ_n = Θ_n^{π̊} on E_{π̊}; E_{π̊}^c ⊂ ∪_j{F_j(θ^{π̊,(j)}_n) ≠ π̊_j} ⊂ ∪_j{|θ^{π̊,(j)}_n − θ̊^{(j)}| ≥ m_j}, probability → 0 by T4a Thm A (i) for 𝒜^{π̊};
Slutsky transfers (i)(ii) and O_P rates; (d) as stated. ∎ L^q rates of Θ_n itself need moments of the true program on E^c (not claimed).
*Engine premise it supports:* `TRAINED_CLT` for a derivation containing top-k / relu-of-scalar, replacing D0 clause (C3) "no top-k / relu" by "no kink on an argument with a growing
dimension"; `BOUNDARY_AVOIDANCE` (:1664) at the branch: decided where the frozen limit gap is positive.

**What this does not buy for the shipped models.** Prop 3 below: at step 0 the limit gap of the shipped routers is 0. Theorem 1 applies only to a selection whose branch limit
has distinct values: a router given distinct deterministic scores by a biased b ≠ 0 with distinct entries (not shipped: b ≡ 0), a selection after a deterministic Θ(1) router move
that separates the experts (not at the tie level, §5), and the indexer's relu *when the limit u ≠ 0* (a = 0 random-limit case excluded).

**Balance bias, relu (item 2 remainder).** b ≡ 0 as shipped. Were b updated by the sign of load deviations (integer loads), b_k is a function of the earlier patterns
(Lemma C remark), a constant on each branch; b separates experts at scale γ ≫ n^{-1/2}: the tie-scale ranking becomes lexicographic (b, ζ) (Lemma K). The indexer's relu: the
selection is a function of the *pre-relu* argument u; the output atom is harmless (CE4). RMSNorm over index_dim of a zero-limit input: with the fixed norm eps the map is smooth
(ms + eps > 0) and I is homogeneous of degree (a_w + a_q + a_k) in the scales, so F is conical (Lemma K) and the same Thm 2 applies; with energy ms(u) ≫ eps the map is
scale-free and q̂ is a random direction at O(1): that regime has n-dependent constants (outside H1). The regime change is at n^{-2a} ≈ eps (`findings.md` "norm epsilon is exact").

## 4. Is (OBL)/(OD) needed? (task item 4)

**No (PROVED, Prop 1 + Lemma C).** T4a Thm B handles discontinuities *inside a width Outer sum* (sign(κ(ω_i, ω_j)) with free-side row i and summed column j; §5.1 pair-level) and
row-level kinks whose flip surface has width-dimension (CE1: a fraction n^{-1/2} of rows moves by O(1); vector rms n^{-1/4}). Every release top-k has an argument that is a *finite*
vector of scalars: on E_π the program is the smooth 𝒜^π, so no discontinuous kernel appears and (OBL)/(OD)/(P1)–(P3) are never invoked. The router's own update Q(Σ_t c_{te}x_{ti}) is
row-wise in x_{·i} with *scalar* coefficients c_{te} (sum over the fixed tokens): at AdamW fixed ε̃ it is C^{1,1} (no discontinuity); at sign / Lion it is a row-level kink of
scalar argument, outside this note (T4b Prop 4.3 / O7).

**Prop 4 (vectors; CONDITIONAL on T4b Thm B for the branch).** Under H1 for 𝒜^π with T4b Thm B's weighted-L² premise 𝓗(c), conditionally on E_π the rms of any vector of the true program
equals that of 𝒜^π and is Θ̊^π-rms + O_P(n^{-1/2}). Proof: Lemma C(a). The n^{-1/4} of the referee's §2 CE1 comes from a row-level kink with a bounded-density discriminant; here the kink
is applied once to a scalar, then frozen. A re-selection between steps is a change of branch (an O(1) jump on E_π ∩ E'_{π'}, the engine's flip term), not a vector-rms exponent.
*Engine premise:* narrows "matrix–vector sums after a discontinuity stay n^{-1/4} / CLT size assumed" of D0 to selections with a growing-dimension argument.

(RS) downstream (item 2): checked per branch on the frozen graph's limit Grams. First-use (RS) at an expert MatMul is branch-uniform: its input queries {x_t : t ∈ S_e^π} have a Gram that is a
principal submatrix of the token Gram, nonsingular if the full Gram is (CONDITIONAL remark; later steps have pattern-dependent queries and need the branch's Grams).
The router row R_e is an initial vector: its update is a Nonlin of rows, no new (RS) obligation beyond `route`'s unselected rows having gradient 0.

## 5. Tied limits at init (task item 3)

**Router init in the engine:** logits z_{te} = ⟨R_e, x_t⟩ with the engine's multiplier 1/n: Moment of an initial vector with iid N(0,1) rows, so z = n^{-1/2} ζ, ζ_{te} ~ N(0, ms x_t) exactly
Gaussian at every n given x (rows iid across e). Scores s = f(z) = f(0) + f'(0)n^{-1/2}ζ + …: **all limit scores equal f(0)**: TIE. `onset.py:639` refuses only ties through *every* kept order
(`DegenerateInit`: zero-init or identical copies); the iid-row router passes because the n^{-1/2} order separates the experts (`tp/select.py` docstring).

**Prop 3 (PROVED; margin premise cannot come from the init law).** Router rows iid, b = 0, one token: P(Π_0 = π) = 1/C(E,k) for every n (exchangeability of (z_e)_e; Π_0 is a function of the
rank order and the order is uniform), a.s. no ties (z_e − z_{e'} has density). E = 8, k = 2: 1/28 per pattern. Hence no n-independent deterministic pattern exists at step 0 and Thm 1 never
applies to the shipped router's first selection. With T tokens, (ζ_{t·})_t are Gaussian with covariance Σ_x ⊗ I_E (Σ_x the limit token Gram), patterns are jointly random, tokens correlated through Σ_x.

**What *is* derivable from the init law (V6, PROVED).** H3 at step 0: Var(ζ_{te} − ζ_{te'}) = 2 ms(x_t) > 0 whenever the router input has positive energy (RMSNorm'd inputs), so
P(Π_0 on a wall) = 0 at every n and in the limit. The indexer: u are Gaussian polynomial functionals of (w, q, k); walls {u_h = 0} and {I_s = I_{s'} > 0} are zero sets of nonzero analytic
functions of a Gaussian vector with nonsingular covariance (distinct non-parallel input directions): null. *Identical inputs* (repeated token windows) give an exact structural tie
I_s ≡ I_{s'} at every n and step: a stable tie broken by index, harmless; but an atom of the output (relu = 0, CE4) is not an atom of the argument.

**Theorem 2 (tied limits: pattern mixture; PROVED under H0, H1', H2, H3).** H1': each branch π with lim P(E_π) > 0 satisfies H1 (branches of mass 0 enter with weight → 0 and need nothing: for bounded h,
|E[1_{E_π}h(Θ_n^π)]| ≤ ‖h‖P(E_π) → 0), and Σ over H1-branches of lim P(E_π) = 1. Let Ξ^π, N^π be the jointly Gaussian limits (Thm A (ii) for 𝒜^π alone) of
√n(θ^{π,(j)}_n − θ̊^{π,(j)})_j and √n(Θ_n^π − Θ̊^π). Define p_π := P(G_j^π(Ξ^{π,(j)}) = π_j ∀j). Then
(a) P(Π_true = π) → p_π, Σ_π p_π = 1; (b) for every bounded continuous h: E h(√n(Θ_n − Θ̊^{Π_true})) → Σ_π E[1{G^π(Ξ^π) = π} h(N^π)]: i.e. conditionally on the realised pattern,
Θ_n = Θ̊^{Π} + n^{-1/2}N^{Π} + o_P(n^{-1/2}); (c) Θ_n itself converges in law to the discrete mixture Σ_π p_π δ_{Θ̊^π} with the n^{-1/2} corrections as in (b);
(d) N^{Π} is **not Gaussian in general**: N^π = L_π Ξ^π + ε_π with ε_π independent of Ξ^π; N^{Π} = L_{Π(Ξ)}Ξ + ε_Π, a piecewise-linear function of Ξ plus an independent
Gaussian (exactly Gaussian iff L_π Ξ is, e.g. L_π ≡ 0 or one cell).
*Proof.* By Lemma C, E h(·) = Σ_π E[1_{E_π} h_n(π)], where only branch π's variables enter, so no union-program (RS) is needed. H2: F_j(θ_n^{π,(j)}) = G_j(Ξ_n^{π,(j)}) on
{|θ_n − θ̊| < r_j} (probability → 1, Thm A (i)). Thm A (ii) for 𝒜^π gives joint convergence (Ξ_n^π, N_n^π) ⇒ (Ξ^π, N^π); the map (ξ, ν) ↦ 1{G^π(ξ) = π}h(ν) is bounded with discontinuity set
inside the walls × ℝ, null by H3; the continuous mapping theorem gives each term's limit; sum over the finitely many π. (a): P(E_π) → p_π, and Σ_π P(E_π) = 1 for each n.
(d): Gaussian regression of N^π on Ξ^π. ∎
Rate: no rate is claimed for |P(Π_n = π) − p_π| (OPEN; the cells are convex cones, so a Berry–Esseen for convex sets applies once Ξ_n is an iid sum plus O(n^{-1/2}) remainder).
*Engine computation supported:* `tp/select.py:topk_mask` (series-order selection; its Monte Carlo particles sample the Ξ of this theorem: **a tp run of a TIE selection returns one pattern
of the mixture, not "the" limit**: comparing the engine's coefficient with it must be per pattern or averaged over patterns); `TRAINED_CLT` becomes `TRAINED_CLT` per branch plus a new
stated premise `SELECTION_PATTERN` (the law above), where the engine today states `held_selection` / `ROUTE_MARGIN` / `BOUNDARY_AVOIDANCE`.

**Nested levels (what the later steps look like).** After a coarse deterministic move the ranking is z̊_k^{π} + n^{-1/2}Ξ_k: Lemma K gives the lexicographic top-k (coarse: the branch limit
Z̊_k^π; fine: Ξ_k), which is `TWO_SCALE_SELECTION`'s structure (p34 Thm 8, unreviewed) for the case that the fine score is the Gaussian CLT-scale field of the branch. Quantised coarse
levels (sign of a CLT-scale gradient: P(equal signs) = ½) are themselves Sel instructions (F = sign, wall 0, Ξ = Gaussian) so a *deterministic-given-pattern* coarse move enters Thm 2 as
a tree. A coarse move that is a **continuous random function** of a CLT-scale gradient (Q_ε̃ applied to √n c with ε_n ∝ n^{-1/2}; the engine's "ε tracks the quantity it is added to" applied to the
router's own init gradient) gives a *random continuous centre*: OPEN (§8). Which of the two regimes the router's ε rule (`eps_regime`, spec Task 3b) puts the router in, I did not decide from code.

**Exchangeability (Lemma E, PROVED).** If the program's init law and hyperparameters are invariant under permuting experts (iid router rows and experts, equal rates, b ≡ 0) and Θ is a
permutation-invariant read, then Θ̊^{σπ} = Θ̊^π for σ ∈ S_E. With one token (or tokens that do not interact through Σ_x) all patterns are one orbit and the **centre is pattern-free**; with
T tokens the orbits are the overlap types of the token-expert incidence and Θ̊^π depends on them whenever tokens interact (an expert shared by tokens t, t' sums their gradients with Σ_x[t,t'] ≠ 0).
Whether the spread over orbits vanishes like T^{-1/2} (an LLN across tokens) is not proved. *Proof of Lemma E:* 𝒜^{σπ} is the relabelling of 𝒜^π and has the same init law, hence the same limit.

## 6. What a single-number "relative size n^{-1/2}" reading gets wrong (item (iii))

Under TIE the engine's `TRAINED_CLT` reading (relative fluctuation ρ ≍ n^{-1/2}, Gaussian, centred at a deterministic Θ̊) is wrong in three ways; all hand-checked below.
1. *Centre.* Any read that depends on the pattern has an O(1) seed-to-seed spread: ρ = Θ(1), not n^{-1/2} (CE1). Right pattern-conditionally (Thm 2 (b)).
2. *Law.* Reads that depend at first order on the tie-scale field (selected scores, selected weights s_e / Σ_sel s fluctuations) are n^{-1/2}-sized but non-Gaussian (CE2): the *size* is right, the Gaussian law and Var IF are not.
3. *Change between steps.* A step re-selects with limit probability p_flip = P(G_k(Ξ_k) ≠ G_{k−1}(Ξ_{k−1})) ∈ (0,1) in general; the engine's `ROUTE_FLIP` fraction min(1, (step/margin)^β) → 1 at margin n^{-1/2}, step Θ(1) is
   an *upper bound*, not the limit; `held_selection` is false exactly in the tied case.
Scalars: n^{-1/2} conditional on the pattern. Vectors: no n^{-1/4} from the selection (Prop 4); rms is the branch's, conditionally.

## 7. Counterexamples (hand-checked)

**CE1 (centre is random; REFUTED "ρ ≍ n^{-1/2}" for pattern reads).** E = 8, k = 2, one token, iid Gaussian router rows, b = 0. Θ_n := 1{expert 1 selected}. By exchangeability each pair is selected with
probability 1/C(8,2) = 1/28, so P(1 selected) = 7/28 = 1/4 for **every n**. Θ_n ~ Bernoulli(1/4): mean 1/4, variance 3/16, sd √3/4 = 0.4330, relative spread √3 = 1.732 (does not decay). The same holds for any load N_e = Σ_t 1{e ∈ Π_t}
and any scalar that depends on the pattern; the aux-free balance update (sign of load − mean) would carry this randomness into b.

**CE2 (law not Gaussian though size n^{-1/2} is right).** E = 2, k = 1 (the weight read is s(z_{(1)}) of the selected expert, unnormalised, s'(0) = 1, scores s(0) = 0 after centring): √n·z_{(1)} ⇒ M := max(ζ_1, ζ_2), ζ iid N(0,1).
E M = 1/√π = 0.5642 (E max² = 1 since max² + min² = ζ_1² + ζ_2²). E M³ = 2E[ζ³Φ(ζ)] = 2(2E[ζΦ(ζ)] + E[ζ²φ(ζ)]) by Stein with g(z) = z²Φ(z); E[ζΦ] = ∫φ² = 1/(2√π), E[ζ²φ] = (1/2π)∫z²e^{-z²}dz = 1/(4√π),
so E M³ = 2·5/(4√π) = 5/(2√π) = 1.4105. Third central moment = E M³ − 3(E M)(E M²) + 2(E M)³ = (1/√π)(5/2 − 3 + 2/π) = (2/π − ½)/√π = 0.1366/1.7725 = 0.0771 ≠ 0. A Gaussian has third central moment 0. (Skewness 0.0771/0.8256³ = 0.137.)

**CE3 (the nondegeneracy H3 cannot be dropped: first-order data do not determine the pattern law).** E = 2, k = 1. Sequences z_1 − z_2 = n^{-1}ξ and z_1 − z_2 = n^{-1}|ξ| (ξ ~ N(0,1)) have identical first-order data
(√n(z_1 − z_2) → 0, so Ξ-contrast ≡ 0, a wall hit with probability 1) yet P(Π = 1) = 1/2 vs 1. So Thm 2's conclusion fails without H3: the pattern law is set by the second-order (n^{-1}) fluctuation (V-statistic diagonal
terms, T4a §3.3 "j = i terms O(n^{-1})"), beyond T4a. A concrete H3 failure on a codimension-one set of base constants: AdamW R^{(1)} = (1 − ηλ)R^{(0)} − ηU, ηλ = 1 annihilates the init part exactly (the engine's
`RESONANT_BASE_CONSTANTS`, `assumptions.py` :1698ff), so the fine-scale contrast ζ_e − ζ_{e'} of step 1 is that of the update alone; with sign-type U on one token, U_e = ±sign(x) with equal signs w.p. ½ gives the exact tie z_e = z_{e'} with
probability ½ (structural, index tie-break, not Gaussian-resolved).

**CE4 (an atomless *output margin* is the wrong premise; the right one is wall avoidance at the argument).** Indexer with one head, w > 0, two keys: I_s = w·relu(u_s), u_1, u_2 iid N(0,1) (O(1) random-limit or ζ-scale in the cone case). P(I_1 = I_2 = 0) = P(u_1 ≤ 0, u_2 ≤ 0) = 1/4 > 0: the output
margin has an **atom**. The selection of top-1 with index tie-break is F(u) = 1 on {u_1 ≤ 0, u_2 ≤ 0} ∪ {u_1 > 0, u_1 ≥ u_2}, 2 on {u_2 > u_1, u_2 > 0}; its discontinuity set is {u_1 = u_2 > 0} ∪ {u_2 = 0, u_1 < 0}, Lebesgue-null.
So P(F discontinuous at the limit) = 0 although P(margin = 0) = 1/4. The premise of Thm 2 is on the *argument's walls* (H3), not on the margin of the relu output.

**CE5 (Thm 1 cannot cover the shipped init).** Prop 3 itself: the limit gap is 0 and the pattern is uniform; "positive margin at init" is false for iid rows, so the positive-margin theorem is a theorem about later, deterministic-separated selections only.

## 8. Decision procedure and soundness (task item 5)

**`selectionClass(op, step)`** for every re-selecting op (`route`, `keymask` "topk", and a relu / sign of a scalar):
1. *Level* (graph only): every dim of the ranking tensor and of the selection's argument is non-growing (`provenance.count_grows` false for the members, tokens, heads, index_dim). Else class **GROWING**: refuse, stay stated (OPEN).
2. *Form (H0)*: each ranking entry is a Moment of the traced program with n-independent constants (derived multiplier exponents; entries from a fixed-fan-out layer at exponent 0 are random-limit: class **RANDOM_LIMIT**, refuse).
3. *Limit gap*: with the frozen-branch TP limit (the held-selection graph; at init the leading-order score is act(0) for iid rows), compute the k-th minus (k+1)-th limit score gap g (exact, over the allowed set).
   g > 0 on every selection: **DET**. g = 0 with the next kept order a nondegenerate Gaussian field (H3 on the branch's IF covariance Σ, T4a §3.2, contrasts of the tied entries; at step 0 by the init law, §5): **TIE_ND**. g = 0 through every kept order, or Σ singular on the tied contrast: **TIE_DEGENERATE**
   (`DegenerateInit` / `topk_mask` ties): refuse.
4. *Output*: DET ⇒ license `TRAINED_CLT` at n^{-1/2}, Gaussian, Σ = Var IF of the branch (Thm 1). TIE_ND ⇒ license the pattern-conditional CLT (Thm 2 (b)) and state `SELECTION_PATTERN` (the mixture; relative size of pattern-dependent reads Θ(1) unless Lemma E certifies a pattern-free centre; non-Gaussian law). GROWING / RANDOM_LIMIT / TIE_DEGENERATE: stay at the current stated reading.

**Theorem 5 (soundness; PROVED given Thms 1–2, Lemma K, Prop 1).** If every selection of a derivation is classified DET or TIE_ND with all other hypotheses of T4a Thm A (C1, C2, C4, C5 of the referee's D0, with C3 relaxed to "kinks only on scalar-level arguments") on every branch of positive mass (H1'),
then the stated conclusion of step 4 holds. *Proof:* Prop 1 puts the derivation in the selection-program class; DET / TIE_ND are H2 + (margin or H3) of Thm 1 / Thm 2. ∎ The list of what is *not* checked: H1' (branch-uniform (RS)), H-E, and the finite-precision caveat (bf16 autocast in the release training rounds scores at relative 2^-8, creating ties
the exact-arithmetic theory excludes).

**Lean-formalisable statements** (each ties to shipped code):
- **L1 (Lemma C).** For `State : ℕ → Type`, selectors `F j : State_{<j} → 𝔸 j`, kernels `f j : State_{<j} → 𝔸 j → State j`, the run `s j = f j s_{<j} (F j s_{<j})` equals the frozen run `s^π j` iff `F j s_{<j} = π j ∀j`; so `run = Σ_π 1{sel(run) = π}·s^π`. (Pure; the shape of `Assumptions.held_selection` and `route.carried_selections`.)
- **L2 (Lemma K).** `topk (z̊ + v) = lexTopk (allowed, z̊, v, idx)` for `‖v‖_∞ < δ(z̊)/2`; statement over `Fin N → ℚ`, decidable. Single source for `tp/select.py:topk_mask`'s ordering; a `Core` decision `selectionClass` DET iff gap(z̊) > 0 (rational comparison), soundness `DET → ∃ r > 0, ∀ v, ‖v‖ < r → topk(z̊+v) = topk z̊`.
- **L3 (Lemma G).** `P(|Z_e − Z_{e'}| ≤ ε) ≤ ε/(σ√π)` for iid Gaussians (Mathlib `gaussianReal`, density bound `1/(2σ√π)`), union bound for the gap.
- **L4 (Lemma E).** invariance of the TP limit under a relabelling that preserves the init law (statement on the program's law; needs a Lean notion of the TP limit, heavier).
- **L5 (Thm 2's last step).** continuous mapping for a bounded function with null discontinuity set (Mathlib has portmanteau; the cone-wall nullity is an analytic-zero-set argument, heavier). T4a Thm A itself is not formalised (referee §4.5); L1–L3 are the clean first pieces and need none of it.

## 9. Which engine premise each result discharges or narrows

| Result | Engine item | Effect |
|---|---|---|
| Prop 1 + §4 | D0 (C3) (spec §0), `trainedCltClass` faults "top-k" | narrowed: top-k / relu **of a scalar-level argument** no longer faults; growing-dim argument still faults |
| Lemma C, Thm 1 | `held_selection`, `SELECTION_FIXED`, `route.carried_selections`; `BOUNDARY_AVOIDANCE` | branch decomposition proved; held selection exact on E_π; boundary avoidance decided where the frozen limit gap > 0 |
| Lemma G | `ROUTE_MARGIN` (β = 1, Gaussian init) | discharged at init for iid Gaussian logits, any N, k (proof, not a stated default) |
| Lemma K | `TWO_SCALE_SELECTION`, `claim_bridge` `select.py:topk_mask` (unclaimed) | the selection map's lexicographic limit proved incl. `allowed` and index tie-break; Thm 2 proves the width-n selection → lexicographic limit under H3 |
| Prop 3, Thm 2 | `ROUTE_FLIP` min(1, ·)^β reading; "TP limit of a tied top-k" | flip fraction is p_flip ≤ 1 (the engine's value an upper bound); a `tp` run is one pattern of a mixture |
| Thm 2 + (ND) | `SELECTION_BIAS` ("no counterpart in the graph") | removed for integer-load-driven b (finite state in the alphabet); b ≡ 0 as shipped |
| Prop 4 | D0 "vector n^{-1/4} / CLT size assumed" after a discontinuity | does not arise from scalar-level selections |
| Thm 1/2 on branches | `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (:726) exponent part | holds per branch under H1; coefficient pattern-dependent; the premise stays stated for RANDOM_LIMIT / GROWING / TIE_DEGENERATE |

**Release models.** DeepSeek-V4.1-Flash and K3 top-k's are scalar-level, so O5's obstruction is **not** the (OBL) machinery. What remains per model is unchanged outside O5: W_Q/W_K damped sources (O4: (RS)), fresh batches (O6), and a new
reading: the first selection is a uniform random pattern (CE1), so `TRAINED_CLT` for a MoE read is a *pattern-conditional* statement (Thm 2) unless Lemma E certifies a pattern-free centre.

## 10. Open problems (crisp)

- **O5-1 (random-limit coefficients).** Prove the trained CLT for Q_ε̃ (or sign) applied to √n·c with c a CLT-scale scalar (continuous random coarse move: the router under ε_n ∝ n^{-1/2}); the limit centre is a random function of a Gaussian, outside T4a's deterministic-centre class.
- **O5-2 (branch-uniform (RS)).** A certificate that (RS) holds on every branch of positive mass without enumerating C(E,k)^{#tokens}·(steps × layers) branches (and C(T_c, topk) for the indexer): by symmetry classes (Lemma E) or an envelope on Grams.
- **O5-3 (rate of the pattern law).** |P(Π_n = π) − p_π| = O(n^{-1/2})? Needs Berry–Esseen for Ξ_n = n^{-1/2}ΣIF + O(n^{-1/2}); the cells are convex cones.
- **O5-4 (second-order ties).** The pattern law when H3 fails (CE3): n^{-1} expansion including V-statistic diagonal terms; the resonant base constants (ηλ = 1) as the first instance.
- **O5-5 (growing N).** Selection over experts / candidates growing with width (`experts`, `granularity` axes): margins and the pair-count in Lemma G grow; no scalar-level reduction.
- **O5-6 (fresh batches).** Combine T3 Prop 6.1's stable convergence with Thm 2: given the data δ the pattern law p_π(δ); ν-a.e. wall avoidance at later steps (needs coarse deterministic gaps, absent under quantised sign / saturating moves); and measurability of δ ↦ p_π(δ).
- **O5-7 (pattern spread vs tokens).** Does the orbit spread of Θ̊^π shrink like T^{-1/2} in the token count at fixed width limit? Heuristic only.
- **O5-8 (tail).** Exponential tail of P(Π_n ≠ π̊) under sub-Gaussian concentration of the localised program, versus the n^{-q/2} proved under H-E.
- **O5-9 (SP-like fixed-fan-out layers).** Random-limit scalars (a = 0) feeding a top-k (the indexer's `wq` if the engine's gauge leaves it at exponent 0): a program class with n-dependent constants; not T4a.
