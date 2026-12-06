    used_by=("primitives.route (`ROUTER_MAXIMALITY`'s step-0 reading: a step growing with its gradient, at the lr "
             "the aligned gate gradient sizes, leaves the scores o(1), so the router's Theta(1) step waits on "
             "`attainment step undetermined`) and solve.size_eps (a router's eps at its init-scale gradient: an eps "
             "not shrinking with it damps the first step to o(1), MSSP's side of the recorded eps disagreement)"),
    statement=("B4, the router at the release routers' init (std n^-1) after one step. Without a selection bias, "
               "after one SGD step at the muP rate and after one Adam step with fixed eps > 0 at the coherent "
               "gradient scale, every logit converges to 0 in probability (proved; the rate n^-1/2, the fresh "
               "readout of the selected members' contrast, is the engine's init reading, derived for deep stacks "
               "in P430 under tangent-Gram hypotheses, not proved here). The engine reads the same: the aligned "
               "Theta(1) step `ROUTER_MAXIMALITY` sizes the lr by is not a step-0 reading under SGD, and its eps, "
               "at the init-scale gradient, shrinks with it. Later steps are not covered. """Width limits of top-k mixture-of-experts layers (`docs/research/topk_moe_limit.md`): finite-history and
two-scale transfer of the executed selection, fresh readouts, and a single-router MoE layer at init and after
one step.

Lean: statements generated into `formal/TensorEngine/Generated/TopKLimit.lean` over the objects of
`formal/TensorEngine/Proofs/TopKLimit/Defs.lean`; proofs in `formal/TensorEngine/Proofs/TopKLimit/*.lean`.
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "TopKLimit"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Plumbing", "TensorEngine.Proofs.TopKLimit.Defs")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology", "TensorEngine.TopKLimit")
EXTRA_THEOREMS: tuple[str, ...] = ()

MODEL = ("The model (`Defs.lean`) is one layer: router logits cR<Q_e, act(U x)>, members W2 act(W h / sqrt n) / "
         "sqrt n, normalised top-k by the real-valued `Ops.routeSel` / `Ops.route` with route scale 1, a 1/n readout and "
         "ideal scores. The release MoEs differ: DeepSeek-V4.1 adds a shared expert, SwiGLU members, route scale 1.5, a "
         "normed residual stream and a thresholded sqrt-softplus (it jumps at 20); the Kimi K3 replica adds latent "
         "projections and a routed RMSNorm; both select with torch's topk.")

ROUTE_HISTORY_TRANSFER = Claim(
    name="route_history_transfer",
    used_by="primitives.route (`BOUNDARY_AVOIDANCE`'s consequence: the transfer it licenses, p22 Theorem 14)",
    statement=("A1, finite-history transfer on the executed selection `Ops.routeSel`. Frozen-history keys s_n(A) "
               "(the keys a network computes with every selection replaced by the history A) close in "
               "probability to keys k_n(A) (deterministic, or random through a width-independent seed), and an "
               "observable L_n(A) to l_n(A). If the limit keys' visited cutoff gaps stay bounded away from zero "
               "in probability, uniformly for large widths, the executed history differs from the limit history "
               "with vanishing outer probability and the observable read along it closes to the limit "
               "observable. The implication `BOUNDARY_AVOIDANCE` licenses (p22 Theorem 14); the uniform margin "
               "itself stays a hypothesis."),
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
    statement=("A2, two-scale transfer on `Ops.routeSel`. Frozen keys a(A) + d_n F_n(A), with deterministic "
               "coarse keys a, d_n > 0 -> 0 and F_n = (s_n - a) / d_n the entire rescaled residual, converging "
               "in law to nu, which almost surely has a strict lexicographic cutoff at every decision of its "
               "lexicographic history: the executed history converges in law to that history. Observables with "
               "deterministic limits l(A) along every frozen history converge in law, along the executed "
               "history, to l evaluated on the limiting history. The mechanism `TWO_SCALE_SELECTION` states, "
               "given its convergence and cutoff premises (p34 Lemma 3 / Theorem 4)."),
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
  (hL : ∀ A, Programs.CvP P (fun n => L n A) (ℓ A)),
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
    statement=("A3, fresh readouts (p34 Lemma 6). Router rows q iid N(0, 1), jointly independent of streams h_n "
               "whose Gram converges in probability to K = R R^T and of statistics Y_n converging in law to "
               "mu_Y: the readouts n^-1/2 sum_i q_ei h_ji and Y_n converge jointly in law to N independent "
               "Gaussian vectors of covariance K, independent of Y's limit. The independence premise holds at "
               "init; for rows that stayed unselected it fails in general (remaining unselected depends on the "
               "rows' own scores)."),
    terms=(),
    lean_identity="""
∀ {N : ℕ} {M m : ℕ} {Ω₀ : ℕ → Type} [∀ n, MeasurableSpace (Ω₀ n)]
  (P₀ : ∀ n, Measure (Ω₀ n)) [∀ n, IsProbabilityMeasure (P₀ n)]
  (h : ∀ n, Ω₀ n → Fin M → Fin n → ℝ) (hhm : ∀ n, Measurable (h n))
  (K R : Fin M → Fin M → ℝ) (hR : ∀ j j', K j j' = ∑ l, R j l * R j' l)
  (hK : ∀ j j', Programs.CvP P₀ (fun n ω => (1 / (n : ℝ)) * ∑ i, h n ω j i * h n ω j' i) (K j j'))
  (Y : ∀ n, Ω₀ n → Fin m → ℝ) (μY : Measure (Fin m → ℝ)) [IsProbabilityMeasure μY] (hY : InLawTo P₀ Y μY),
  InLawTo (fun n => (P₀ n).prod (Limits.weightLaw N n))
      (fun n p => ((fun e j => (1 / Real.sqrt n) * ∑ i, p.2 e i * h n p.1 j i), Y n p.1))
      ((gaussField N R).prod μY)
""",
)

MOE_TOPK_INIT = Claim(
    name="moe_topk_init",
    used_by="primitives.route (`uncorrelated selected members`, claims.ROUTE_FORWARD and ROUTE_NORMALIZER at init)",
    statement=("B1, the single-router MoE at init, executed through `Ops.route`. Router scale cR_n > 0 "
               "eventually with sqrt(n) cR_n -> c0, 0 <= c0 < oo (cR = 1/n, the release routers' init std n^-1: "
               "c0 = 0; cR = n^-1/2: Theta(1) logits); positive stream-kernel diagonals and K = R R^T. The "
               "executed selections at the B tokens converge jointly in law to the top-k of N independent "
               "Gaussian vectors of covariance K (`streamKer`); each entry of the routed outputs' Gram converges "
               "in law to `routedGram` (distinct members uncorrelated in the limit); at c0 = 0 and k > 0 the "
               "selected gates tend to 1/k and the output energy to V(b, b) / k in probability: ROUTE_FORWARD's "
               "c^2 sum w^2 E v^2 with ROUTE_NORMALIZER's 1/k, in the limit at init. " + MODEL),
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
        (fun n θ => (1 / (n : ℝ)) * ∑ i, moeRouteExec act φ k (cR n) none θ (xs b) i * moeRouteExec act φ k (cR n) none θ (xs b') i)
        ((gaussField N R).map fun G => routedGram φ k c0 (memberKer act R) G b b')) ∧
    (c0 = 0 → ∀ b, Programs.CvP (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i, moeRouteExec act φ k (cR n) none θ (xs b) i ^ 2) (memberKer act R b b / k))
""",
)

MOE_ROUTER_FIRST_STEP_TIE = Claim(
    name="moe_router_first_step_tie",
    used_by=("primitives.route (`ROUTER_MAXIMALITY`'s step-0 reading: a step growing with its gradient, at the lr "
             "the aligned gate gradient sizes, leaves the scores o(1), so the router's Theta(1) step waits on "
             "`attainment step undetermined`) and solve.size_eps (a router's eps at its init-scale gradient: an eps "
             "not shrinking with it damps the first step to o(1), MSSP's side of the recorded eps disagreement)"),
    statement=("B4, the router at the release routers' init (std n^-1) after one step. Without a selection bias, "
               "after one SGD step at the muP rate and after one Adam step with fixed eps > 0 at the coherent "
               "gradient scale, every logit converges to 0 in probability (proved; the rate n^-1/2, the fresh "
               "readout of the selected members' contrast, is the engine's init reading, derived for deep stacks "
               "in P430 under tangent-Gram hypotheses, not proved here). The engine reads the same: the aligned "
               "Theta(1) step `ROUTER_MAXIMALITY` sizes the lr by is not a step-0 reading under SGD, and its eps, "
               "at the init-scale gradient, shrinks with it. Later steps are not covered. " + MODEL),
    terms=(),
    lean_identity="""
∀ {B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ)
  (η β1 β2 ε : ℝ) (hε : 0 < ε) (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 < β2 ∧ β2 < 1)
  (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) (b' : Fin B) (e : Fin N),
  Programs.CvP (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ 1)
        (xs b') e) 0 ∧
    Programs.CvP (fun n => moeLaw N n)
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
               "contrasts have positive variance tie with probability zero (`gaussian_contrast_null`), so only L^2 classes can be "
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
    statement=("B5, the executed unbiased SGD selection history of the single-router layer under its Gaussian "
               "fluctuation CLT. If the frozen-history logits' n^-1/2 fluctuation field about coarse keys a "
               "converges in law to `gaussLaw R` (`MoeGaussianCLT`), the scores are strictly increasing and no "
               "L^2 class is split on a reachable prefix (`NoReachableSplit`, exact by "
               "`no_reachable_split_iff`), the executed history converges in law to the lexicographic history of "
               "(a, R). The CLT and the split condition are premises (paper status and counterexamples: "
               "docs/research/topk_moe_limit.md). " + MODEL),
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

CLAIMS = (ROUTE_HISTORY_TRANSFER, ROUTE_LEX_HISTORY_TRANSFER, FRESH_READOUT_CLT, GAUSSIAN_CONTRAST_NULL,
          NO_REACHABLE_SPLIT_IFF, MOE_TOPK_INIT, MOE_ROUTER_FIRST_STEP_TIE, MOE_TOPK_SGD_TWO_SCALE)

__all__ = claim_exports(globals())
