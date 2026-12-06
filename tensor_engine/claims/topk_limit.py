"""Width limits of top-k mixture-of-experts layers (`docs/research/topk_moe_limit.md`): finite-history and
two-scale transfer of the executed selection, fresh readouts, and a single-router MoE layer at init and after
one step.

Lean: statements generated into `formal/TensorEngine/Generated/TopKLimit.lean` over the objects of
`formal/TensorEngine/Proofs/TopKLimit/Defs.lean`; proofs in `formal/TensorEngine/Proofs/TopKLimit/*.lean`.
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "TopKLimit"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TopKLimit.Defs",)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology", "TensorEngine.TopKLimit")
EXTRA_THEOREMS: tuple[str, ...] = ()

MODEL = ("The model (`TopKLimit.moeLaw`, `Defs.lean`) is one layer: router logits cR<Q_e, act(U x)>, members "
         "W2 act(W h / sqrt n) / sqrt n, normalised top-k by `Ops.route` with route scale 1, a 1/n readout, ideal "
         "scores (torch's sqrt-softplus thresholds softplus at 20 and jumps there, so DeepSeek's executed keys match "
         "only while the logits stay below 20). Against the release routers (DeepSeek-V4.1, the Kimi K3 replica): ")

ROUTE_HISTORY_TRANSFER = Claim(
    name="route_history_transfer",
    used_by="primitives.route (`BOUNDARY_AVOIDANCE`'s consequence: the transfer it licenses, p22 Theorem 14)",
    statement=("A1, finite-history transfer on the executed selection `Ops.routeSel`. Frozen-history keys s_n(A) "
               "(the keys a network computes when every selection is replaced by the history A) close in probability "
               "to keys k_n(A) (deterministic, or random through a width-independent seed), and an observable L_n(A) "
               "to l_n(A). If the limit keys keep a margin at every decision of their own causal history, eventually "
               "in width and uniformly in probability, the executed history (`histRec` of `Ops.routeSel`) equals the "
               "limit history with probability -> 1 and the observable read along it closes to the limit observable. "
               "Verifies the implication `BOUNDARY_AVOIDANCE` is stated for (margin => width transfer of the "
               "selection history and loss) for any network whose frozen programs converge; the margin itself stays "
               "a hypothesis."),
    terms=(),
    conditional_on=("limit-key margin at every visited decision",),
    lean_identity="""
∀ {T B N : ℕ} (k : ℕ) (hk : k ≤ N) {Ω : ℕ → Type} [∀ n, MeasurableSpace (Ω n)] 
  (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)] 
  (s κ : ∀ n, Hist T B N → Fin T → Fin B → Ω n → Fin N → ℝ) (L ℓ : ∀ n, Hist T B N → Ω n → ℝ) 
  (hs : ∀ A t b e, InProbClose P (fun n ω => s n A t b ω e) (fun n ω => κ n A t b ω e)) 
  (hL : ∀ A, InProbClose P (fun n => L n A) (fun n => ℓ n A)) 
  (hgap : ∀ ε > 0, ∃ δ > 0, ∀ᶠ n in atTop, P n {ω | ∃ t b, ¬ Margin k 
  (κ n (prefixH (histRec fun A t b => Ops.routeSel (κ n A t b ω) k none) t) t b ω) δ} 
  ≤ ENNReal.ofReal ε),
  Tendsto (fun n => P n {ω | histRec (fun A t b => Ops.routeSel (s n A t b ω) k none)
        ≠ histRec (fun A t b => Ops.routeSel (κ n A t b ω) k none)}) atTop (𝓝 0) ∧
    InProbClose P (fun n ω => L n (histRec (fun A t b => Ops.routeSel (s n A t b ω) k none)) ω)
      (fun n ω => ℓ n (histRec (fun A t b => Ops.routeSel (κ n A t b ω) k none)) ω)
""",
)

ROUTE_LEX_HISTORY_TRANSFER = Claim(
    name="route_lex_history_transfer",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s consequence: p34 Lemma 3 / Theorem 4)",
    statement=("A2, two-scale transfer on `Ops.routeSel`. Frozen keys a(A) + d_n F_n(A) with deterministic coarse "
               "keys a, d_n > 0 -> 0 and a fine field F_n converging in law to nu, which almost surely has a strict "
               "lexicographic cutoff at every decision of its lexicographic history: the executed history converges "
               "in law to that history, and an observable converging in probability along every frozen history "
               "converges in law along the executed one. The coarse part must be exact: a correction to a slower "
               "than d_n belongs in F_n (p34 Counterexample 1). Verifies the mechanism `TWO_SCALE_SELECTION` states "
               "(selection = lexicographic top-k of coarse and fine keys) given its convergence and cutoff "
               "hypotheses, which stay hypotheses here."),
    terms=(),
    conditional_on=("fine field converges in law", "strict lexicographic cutoff almost surely"),
    lean_identity="""
∀ {T B N : ℕ} (k : ℕ) (hk : k ≤ N) {Ω : ℕ → Type} [∀ n, MeasurableSpace (Ω n)] 
  (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)] 
  (a : Hist T B N → Fin T → Fin B → Fin N → ℝ) (δ : ℕ → ℝ) (hδ : ∀ n, 0 < δ n) (hδ0 : Tendsto δ atTop (𝓝 0)) 
  (F : ∀ n, Ω n → Hist T B N × Fin T × Fin B × Fin N → ℝ) 
  (ν : Measure (Hist T B N × Fin T × Fin B × Fin N → ℝ)) [IsProbabilityMeasure ν] (hF : InLawTo P F ν) 
  (hstrict : ν {x | ¬ LexStrictHist k a x} = 0) 
  (L : ∀ n, Hist T B N → Ω n → ℝ) (hLm : ∀ n A, AEMeasurable (L n A) (P n)) (ℓ : Hist T B N → ℝ) 
  (hL : ∀ A, InProbTo P (fun n => L n A) (ℓ A)),
  (∀ H, Tendsto (fun n => P n {ω | histRec (fun A t b =>
        Ops.routeSel (fun e => a A t b e + δ n * F n ω (A, t, b, e)) k none) = H}) atTop
        (𝓝 (ν {x | lexHist k a x = H}))) ∧
    InLawTo P (fun n ω => L n (histRec (fun A t b =>
        Ops.routeSel (fun e => a A t b e + δ n * F n ω (A, t, b, e)) k none)) ω) (ν.map fun x => ℓ (lexHist k a x))
""",
)

FRESH_READOUT_CLT = Claim(
    name="fresh_readout_clt",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s fresh-field hypothesis, p34 Lemma 6)",
    statement=("A3, fresh readouts. Router rows q iid N(0, 1), independent of streams h_n whose Gram converges in "
               "probability to K = R R^T and of statistics Y_n converging in law to mu_Y: the readouts n^-1/2 sum_i "
               "q_ei h_ji and Y_n converge jointly in law to N independent Gaussian vectors of covariance K, "
               "independent of Y's limit (given the streams the readouts are exactly Gaussian with covariance the "
               "empirical Gram). Proves `TWO_SCALE_SELECTION`'s fresh-field convergence where the rows are "
               "independent of the streams (at init, and for rows no gradient has reached): a special case."),
    terms=(),
    lean_identity="""
∀ {N : ℕ} {M m : ℕ} {Ω₀ : ℕ → Type} [∀ n, MeasurableSpace (Ω₀ n)] 
  (P₀ : ∀ n, Measure (Ω₀ n)) [∀ n, IsProbabilityMeasure (P₀ n)] 
  (h : ∀ n, Ω₀ n → Fin M → Fin n → ℝ) (hhm : ∀ n, Measurable (h n)) 
  (K R : Fin M → Fin M → ℝ) (hR : ∀ j j', K j j' = ∑ l, R j l * R j' l) 
  (hK : ∀ j j', InProbTo P₀ (fun n ω => (1 / (n : ℝ)) * ∑ i, h n ω j i * h n ω j' i) (K j j')) 
  (Y : ∀ n, Ω₀ n → Fin m → ℝ) (μY : Measure (Fin m → ℝ)) [IsProbabilityMeasure μY] (hY : InLawTo P₀ Y μY),
  InLawTo (fun n => (P₀ n).prod (Limits.weightLaw N n))
      (fun n p => ((fun e j => (1 / Real.sqrt n) * ∑ i, p.2 e i * h n p.1 j i), Y n p.1))
      ((gaussField N R).prod μY)
""",
)

MOE_TOPK_INIT = Claim(
    name="moe_topk_init",
    used_by="primitives.route (`uncorrelated selected members`, claims.ROUTE_FORWARD and ROUTE_NORMALIZER at init)",
    statement=("B1, the single-router MoE at init, executed through `Ops.route`. Router scale cR_n > 0 eventually "
               "with sqrt(n) cR_n -> c0 >= 0 (cR = 1/n, the release routers' init std n^-1: c0 = 0, logits "
               "Theta(n^-1/2); cR = n^-1/2: Theta(1) logits). The executed selections at B tokens converge in law to "
               "the top-k of N independent Gaussian vectors of covariance the stream kernel K = R R^T (`streamKer`), "
               "at any logit scale (top-k reads the order); the routed outputs' Gram converges in law to "
               "`routedGram`, V(b, b') sum over S_b and S_b' of w w, distinct members uncorrelated; at c0 = 0 the "
               "gates are 1/k and the output energy converges in probability to V(b, b) / k. So in the limit, at "
               "init: ROUTE_FORWARD's second moment c^2 sum w^2 E v^2 with ROUTE_NORMALIZER's weights 1/k, and "
               "`uncorrelated selected members`. The model (`TopKLimit.moeLaw`, `Defs.lean`) is one layer: router "
               "logits cR<Q_e, act(U x)>, members W2 act(W h / sqrt n) / sqrt n, normalised top-k by `Ops.route` "
               "with route scale 1, a 1/n readout. Against the release routers (DeepSeek-V4.1, the Kimi K3 replica): "
               "a shared expert adds a selection-independent output (the routed part is unchanged); SwiGLU members "
               "keep the argument (it uses only that each member's output is a fresh linear projection, as "
               "`w_down`), with another kernel V; route scale c multiplies the Gram by c^2 (verified at c = 1 only, "
               "literally); the router reads act(U x), not a normed residual stream (the proof needs only a "
               "converging stream Gram). A special case of the engine's claims, at init."),
    terms=(),
    lean_identity="""
∀ {B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N) 
  (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ) 
  (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) (hpos : ∀ b, 0 < streamKer act xs b b) 
  (cR : ℕ → ℝ) (hcR : ∀ᶠ n in atTop, 0 < cR n) (c0 : ℝ) (hc0 : 0 ≤ c0) 
  (hlim : Tendsto (fun n : ℕ => Real.sqrt n * cR n) atTop (𝓝 c0)),
  (∀ sel : Fin B → Finset (Fin N), Tendsto (fun n => moeLaw N n {θ | ∀ b, moeSel act φ k (cR n) none θ (xs b) = sel b})
        atTop (𝓝 (gaussField N R {G | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b}))) ∧
    (∀ b b', InLawTo (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i, execY act φ k (cR n) θ (xs b) i * execY act φ k (cR n) θ (xs b') i)
        ((gaussField N R).map fun G => routedGram φ k c0 (memberKer act R) G b b')) ∧
    (c0 = 0 → ∀ b, InProbTo (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i, execY act φ k (cR n) θ (xs b) i ^ 2) (memberKer act R b b / k))
""",
)

MOE_ROUTER_FIRST_STEP_TIE = Claim(
    name="moe_router_first_step_tie",
    used_by="primitives.route (`ROUTER_MAXIMALITY`: its Theta(1) step fails at step 0; findings 2026-12-05)",
    statement=("B4, the router at the release routers' init (std n^-1) still ties after one step. Without a "
               "selection bias, after one SGD step at the muP rate, and after one Adam step with fixed eps > 0 at "
               "the coherent gradient scale, every logit converges in probability to 0: the router's gradient at "
               "init is the readout's fresh readout of the members' outputs, O(n^-1/2), and Adam's first router step "
               "is eps-dominated. So the engine's `ROUTER_MAXIMALITY` (each step moves the logits by Theta(1)) fails "
               "at step 0, the coarse limit ties all N members at step 1, and the step-1 selection is decided at the "
               "n^-1/2 scale (under SGD and stronger smoothness `moe_frozen_gaussian_clt` gives that field; a strict "
     "selection also needs no reachable split, B5). For k >= 2 a sign step (eps = o(n^-1/2)) would move them by a "
               "random Theta(1); at k = 1 the router has no gradient. The model (`TopKLimit.moeLaw`, `Defs.lean`) is "
               "one layer: router logits cR<Q_e, act(U x)>, members W2 act(W h / sqrt n) / sqrt n, normalised top-k "
               "by `Ops.route` with route scale 1, a 1/n readout. Against the release routers (DeepSeek-V4.1, the "
               "Kimi K3 replica): the mechanism (a readout independent of the members at init) also holds with a "
               "residual stream, a shared expert and SwiGLU members, but the theorem covers this layer only: a "
               "special case of the failure."),
    terms=(),
    lean_identity="""
∀ {B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) 
  (η β1 β2 ε : ℝ) (hε : 0 < ε) (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 < β2 ∧ β2 < 1) 
  (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) (b' : Fin B) (e : Fin N),
  InProbTo (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ 1)
        (xs b') e) 0 ∧
    InProbTo (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ))
        (moeAdamRun act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs (fun _ => none) θ 1).1 (xs b') e) 0
""",
)

GAUSSIAN_CONTRAST_NULL = Claim(
    name="gaussian_contrast_null",
    used_by="primitives.route (`BOUNDARY_AVOIDANCE` in the two-scale regime: a fine tie between members whose "
            "contrast has positive variance has probability 0)",
    statement=("A nonzero linear functional on the support of a centred Gaussian has null level sets: under "
               "`gaussLaw R` (covariance R R^T on a finite index set), {x | sum_i w_i x_i = c} has measure 0 whenever "
               "R^T w is nonzero, i.e. the contrast w has positive variance. A subset of such a set (the same tie on a "
               "positive-probability prefix event) is null too."),
    terms=(),
    lean_identity="""
∀ {I : Type} [Fintype I] (R : I → I → ℝ) (w : I → ℝ) (c : ℝ), (∃ j, ∑ i, w i * R i j ≠ 0) →
  gaussLaw R {x | ∑ i, w i * x i = c} = 0
""",
)

NO_REACHABLE_SPLIT_IFF = Claim(
    name="no_reachable_split_iff",
    used_by="primitives.route (`BOUNDARY_AVOIDANCE` / `TWO_SCALE_SELECTION`: the exact strictness test for a "
            "Gaussian fine field, P423 eq. 9, P424 §3)",
    statement=("The exact strictness criterion for a centred Gaussian fine field (P420 sol eq. 4, astra eq. 9, refereed "
               "by P423 and P424 §3). For coarse keys a and the fine law `gaussLaw R`, with k <= N: the lexicographic "
               "cutoff is almost surely strict at every decision of the lexicographic history iff, at every decision, "
               "with probability 0 the cutoff cuts a tie group holding two members of equal coarse key whose contrast "
               "has zero variance (`NoReachableSplit`: no L^2 class is split on a reachable prefix). Members whose "
               "contrasts have positive variance never tie (`gaussian_contrast_null`), so only L^2 classes can be "
               "split, and a class that is split with positive probability on a reachable prefix breaks strictness."),
    terms=(),
    lean_identity="""
∀ {T B N : ℕ} (k : ℕ) (hk : k ≤ N) (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
  (R : Hist T B N × Fin T × Fin B × Fin N → Hist T B N × Fin T × Fin B × Fin N → ℝ),
  NoReachableSplit k a R ↔ gaussLaw R {x | ¬ LexStrictHist k a x} = 0
""",
)

MOE_TOPK_SGD_TWO_SCALE = Claim(
    name="moe_topk_sgd_two_scale",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s consequence on the single-router layer)",
    statement=("B5, the executed selection of the single-router layer under its Gaussian fluctuation CLT. If the "
               "frozen-history logits of the unbiased SGD run (`frozenLogit`) have coarse keys a whose n^-1/2 "
               "fluctuation field (`fluctField`) converges in law to `gaussLaw R` (`MoeGaussianCLT`, proved on paper "
               "for weighted C^{1,1} maps: `moe_frozen_gaussian_clt`), and no L^2 class is split on a reachable "
               "prefix (`NoReachableSplit`, exact by `no_reachable_split_iff`), the executed selection history "
               "converges in law to the lexicographic history of (a, R). The field's regularity is "
               "`MoeGaussianCLT`'s; only the scores' strict monotonicity is assumed beside it. The split hypothesis is "
               "needed for this law (a split class makes `lexHist` fall back to the empty set): the cutoff need not be "
               "strict even under a valid Gaussian CLT (P420 astra §5, confirmed by P422: T = 6, all maps smooth, the "
               "cutoff splits two members equal at both scales). Without C^{1,1} smoothness the CLT itself fails "
               "(P420 sol §3, confirmed by P423: T = 2, a Lipschitz loss derivative with an oscillating cusp gives two "
               "subsequential limits). " + MODEL + "as `moe_topk_init`."),
    terms=(),
    conditional_on=("frozen-field Gaussian CLT", "no reachable split of an L^2 class"),
    lean_identity="""
∀ {T B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hφ : StrictMono φ) (k : ℕ) (hk : k ≤ N)
  (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
  (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
  (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ),
  MoeGaussianCLT act dact φ dφ η dl xs a R → NoReachableSplit k a R →
  ∀ H, Tendsto (fun n => moeLaw N n
    {θ | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ = H})
    atTop (𝓝 (gaussLaw R {x | lexHist k a x = H}))
""",
)

MOE_FROZEN_GAUSSIAN_CLT = Claim(
    name="moe_frozen_gaussian_clt",
    used_by="primitives.route (`TWO_SCALE_SELECTION`: the fine field of the single-router layer at every horizon)",
    statement=("B6, the frozen-field CLT of the single-router layer at the release routers' init (P420, refereed by "
               "P422 §2 and P423 §1). For SGD at the muP rates over T steps, with weighted C^{1,1} activation, scores, "
               "their derivatives and the loss derivatives (`MoeSmooth`, `C11W`), the frozen-history logits converge "
               "to deterministic coarse keys a and their n^-1/2 fluctuation field converges in law, jointly over every "
               "frozen history, step, token and member, to a centred Gaussian `gaussLaw R` (`MoeGaussianCLT`; "
               "singular covariances allowed). The coarse keys vanish at steps 0 and 1, for every frozen first selection "
               "(as B4 for the executed one). Distinct members' init contrasts have variance exactly twice the stream "
               "kernel's diagonal `streamKer` (nondegenerate wherever it is positive). With B5 this "
               "certifies the executed selection history wherever `NoReachableSplit` holds. Fixed-eps Adam needs a "
               "recursive retained-span condition (P422) and is not stated here. " + MODEL + "as `moe_topk_init`; the "
               "frozen-field structure (a centred Gaussian per frozen history about deterministic coarse keys) is the "
               "fine-field premise `TWO_SCALE_SELECTION` assumes (a premise of B5, not the selection itself)."),
    terms=(),
    lean_identity="""
∀ {T B N : ℕ} (act dact ddact φ dφ ddφ : ℝ → ℝ) (hsm : MoeSmooth act dact ddact φ dφ ddφ) (η : ℝ)
  (dl ddl : Fin B → ℝ → ℝ) (hdl : ∀ b, C11W (dl b) (ddl b)) (xs : Fin B → Fin 2 → ℝ),
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ),
    MoeGaussianCLT act dact φ dφ η dl xs a R ∧
    (∀ A b e, a A 0 b e = 0) ∧ (∀ (h : 1 < T + 1) A b e, a A ⟨1, h⟩ b e = 0) ∧
    ∀ A b e f, e ≠ f → contrastVar R (A, 0, b, e) (A, 0, b, f) = 2 * streamKer act xs b b
""",
)

CLAIMS = (ROUTE_HISTORY_TRANSFER, ROUTE_LEX_HISTORY_TRANSFER, FRESH_READOUT_CLT, GAUSSIAN_CONTRAST_NULL,
          NO_REACHABLE_SPLIT_IFF, MOE_TOPK_INIT, MOE_ROUTER_FIRST_STEP_TIE, MOE_TOPK_SGD_TWO_SCALE, MOE_FROZEN_GAUSSIAN_CLT)

__all__ = claim_exports(globals())
