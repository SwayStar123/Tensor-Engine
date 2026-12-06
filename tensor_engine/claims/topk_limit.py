"""Width limits of top-k mixture-of-experts layers (`docs/research/topk_moe_limit.md`): finite-history and
two-scale transfer of the executed selection, fresh readouts, and a single-router MoE layer at init and after
one step.

Lean: statements generated into `formal/TensorEngine/Generated/TopKLimit.lean` over the objects of
`formal/TensorEngine/Proofs/TopKLimit/Defs.lean`; proofs in `formal/TensorEngine/Proofs/TopKLimit/*.lean`.
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "TopKLimit"
LEAN_DOC_WIDTH = 120
LEAN_IMPORTS: tuple[str, ...] = (
    "Mathlib.Analysis.SpecialFunctions.Sigmoid", "TensorEngine.Proofs.Programs.Plumbing",
    "TensorEngine.Proofs.TopKLimit.Defs",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology", "TensorEngine.TopKLimit")
EXTRA_THEOREMS: tuple[str, ...] = ()

MODEL = ("The model (`Defs.lean`) is one layer: router logits cR<Q_e, act(U x)>, members W2 act(W h / sqrt n) / "
         "sqrt n, normalised top-k by the real-valued `Ops.routeSel` / `Ops.route` with route scale 1, a 1/n readout and "
         "ideal scores. The release MoEs differ: DeepSeek-V4.1 adds a shared expert, SwiGLU members, route scale 1.5, a "
         "normed residual stream and a thresholded sqrt-softplus (it jumps at 20); the Kimi K3 replica adds latent "
         "projections and a routed RMSNorm; both select with torch's topk.")

# B5 / B6's map hypotheses: ReLU, kinked losses and torch's thresholded sqrt-softplus fail them
SMOOTH_MAPS = ("activation, scores and their first derivatives are weighted C^{1,1}; "
               "loss derivatives are weighted C^{1,1}; scores are positive")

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
               "given its convergence and cutoff premises (p34 Lemma 3 / Theorem 4). The history conclusion is "
               "proved as the deterministic case of `route_cmp_history_transfer`."),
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

ROUTE_CMP_HISTORY_TRANSFER = Claim(
    name="route_cmp_history_transfer",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s consequence with random coarse keys)",
    statement=("A2's history conclusion with random keys, on `Ops.routeSel`. Each ordered member pair at each "
               "decision of the frozen keys s_n(A) gets its own positive scale r_n(omega) (random allowed: the "
               "selection reads only signs); the scaled "
               "differences r_n (s_n e - s_n g) converge jointly in law to a comparison field nu (coarse keys may "
               "be random functions of earlier limit fields; ties known in advance are scaled up to their fine "
               "field). If nu almost surely has a strict cut across every visited top-k cutoff of its limit "
               "history (both orientations of every cross pair; ties within either side allowed), the executed history converges in law to that history. "
               "That holds when k <= N and, at every frozen history, no comparison of distinct members has an atom "
               "at 0. A2's history law is the case r_n = 1 on pairs with unequal deterministic coarse keys, 1 / d_n "
               "on tied ones. Observables along the history are not in the conclusion."),
    terms=(),
    conditional_on=("scaled key differences converge in law", "strict cut almost surely"),
    lean_identity="""
∀ {T B N : ℕ} (k : ℕ) {Ω : ℕ → Type} [∀ n, MeasurableSpace (Ω n)]
  (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
  (s : ∀ n, Ω n → Hist T B N × Fin T × Fin B × Fin N → ℝ) (r : ∀ n, Ω n → CmpIdx T B N → ℝ)
  (hr : ∀ n ω i, 0 < r n ω i) (ν : Measure (CmpIdx T B N → ℝ)) [IsProbabilityMeasure ν]
  (hD : InLawTo P (fun n ω => cmpField (r n ω) (s n ω)) ν),
  (ν {D | ¬ CutStrictHist k D} = 0 → ∀ H, Tendsto (fun n => P n {ω | histRec (fun A t b =>
      Ops.routeSel (fun e => s n ω (A, t, b, e)) k none) = H}) atTop (𝓝 (ν {D | cutHist k D = H}))) ∧
    (k ≤ N → (∀ i : CmpIdx T B N, i.2.2.2.1 ≠ i.2.2.2.2 → ν {D | D i = 0} = 0) → ν {D | ¬ CutStrictHist k D} = 0)
""",
)

ROUTE_MULTISCALE_HISTORY_TRANSFER = Claim(
    name="route_multiscale_history_transfer",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s consequence at any finite depth of scales)",
    statement=("Lexicographic multi-scale transfer on `Ops.routeSel`. Each comparison i (ordered pair at a decision "
               "of the frozen keys s_n(A)) expands exactly as s_n e - s_n g = sum_l rho_n(l, i) X_n(l, i) over levels "
               "l = 0..m with deterministic scales rho_n(l, i) > 0 per comparison, rho_n(l + 1, i) / rho_n(l, i) -> 0. "
               "If the levels converge jointly in law together with the exact-zero pattern of every level but the "
               "last (`levelZero`), and in the limit that pattern is the limit levels' own, the comparison field is "
               "each comparison's first nonzero limit level (`levelCmp`); where it almost surely has a strict cut "
               "across every visited cutoff, the executed history converges in law to its history. Strictness holds "
               "when k <= N and each comparison of distinct members has a level l whose limit vanishes with "
               "probability 0 on the stratum where the levels before l vanish. Depth 0 is "
               "`route_cmp_history_transfer` with deterministic scales; A2 is depth 1 with deterministic coarse "
               "keys. The zero pattern is one sufficient cancellation certificate (a level negligible at the next "
               "scale but nonzero is not admitted); without one, joint convergence of the levels does not order a "
               "coarse tie: levels (sqrt(d_n), -1) at scales (1, d_n) have limit (0, -1) yet a positive difference."),
    terms=(),
    conditional_on=("levels and their zero pattern converge jointly in law",
                    "the limit zero pattern is the limit levels' own", "strict cut almost surely"),
    lean_identity="""
∀ {T B N m : ℕ} (k : ℕ) {Ω : ℕ → Type} [∀ n, MeasurableSpace (Ω n)]
  (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
  (s : ∀ n, Ω n → Hist T B N × Fin T × Fin B × Fin N → ℝ)
  (ρ : ℕ → Fin (m + 1) → CmpIdx T B N → ℝ) (hρ : ∀ n l i, 0 < ρ n l i)
  (hρ0 : ∀ (l : Fin m) i, Tendsto (fun n => ρ n l.succ i / ρ n l.castSucc i) atTop (𝓝 0))
  (X : ∀ n, Ω n → Fin (m + 1) → CmpIdx T B N → ℝ)
  (hX : ∀ n ω (i : CmpIdx T B N), s n ω (i.1, i.2.1, i.2.2.1, i.2.2.2.1) - s n ω (i.1, i.2.1, i.2.2.1, i.2.2.2.2)
    = ∑ l, ρ n l i * X n ω l i)
  (μ : Measure ((Fin (m + 1) → CmpIdx T B N → ℝ) × (Fin m → CmpIdx T B N → ℝ))) [IsProbabilityMeasure μ]
  (hμ : InLawTo P (fun n ω => (X n ω, levelZero (X n ω))) μ) (hz : μ {p | p.2 ≠ levelZero p.1} = 0),
  (μ {p | ¬ CutStrictHist k (levelCmp p.1)} = 0 → ∀ H, Tendsto (fun n => P n {ω | histRec (fun A t b =>
      Ops.routeSel (fun e => s n ω (A, t, b, e)) k none) = H}) atTop (𝓝 (μ {p | cutHist k (levelCmp p.1) = H}))) ∧
    (k ≤ N → (∀ i : CmpIdx T B N, i.2.2.2.1 ≠ i.2.2.2.2 →
      ∃ l, μ {p | (∀ l' < l, p.1 l' i = 0) ∧ p.1 l i = 0} = 0) → μ {p | ¬ CutStrictHist k (levelCmp p.1)} = 0)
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
  (∀ sel : Fin B → Finset (Fin N),
      Tendsto (fun n => moeLaw N n {θ | ∀ b, moeSel act φ k (cR n) none θ (xs b) = sel b})
        atTop (𝓝 (gaussField N R {G | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b}))) ∧
    (∀ b b', InLawTo (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i,
          moeRouteExec act φ k (cR n) none θ (xs b) i * moeRouteExec act φ k (cR n) none θ (xs b') i)
        ((gaussField N R).map fun G => routedGram φ k c0 (memberKer act R) G b b')) ∧
    (c0 = 0 → ∀ b, Programs.CvP (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i, moeRouteExec act φ k (cR n) none θ (xs b) i ^ 2) (memberKer act R b b / k))
""",
)

MOE_ROUTER_FIRST_STEP_TIE = Claim(
    name="moe_router_first_step_tie",
    used_by="primitives.route (`ROUTER_MAXIMALITY`: its Theta(1) step fails at step 0; findings 2026-12-05)",
    statement=("B4, the router at the release routers' init (std n^-1) after one step. Without a selection bias, "
               "after one SGD step at the muP rate and after one Adam step with fixed eps > 0 at the coherent "
               "gradient scale, every logit converges to 0 in probability (proved; the mechanism, the readout's "
               "fresh readout of the members at init, suggests O(n^-1/2), which is not proved). So the aligned "
               "Theta(1) score step that `ROUTER_MAXIMALITY` sizes the router's lr for does not occur at step 0 "
               "on this layer; later steps are not covered, and whether the release MoEs' deeper backward paths "
               "keep the vanishing is an open check. " + MODEL),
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

MOE_ROUTER_ONSET_EPS = Claim(
    name="moe_router_onset_eps",
    used_by="primitives.route (scope of B6's deterministic coarse keys)",
    statement=("P432: freezing the first selection to {0, 1} gives an order-one random coarse key in the "
               "one-token, three-member top-2 MoE, refuting deterministic coarse keys at onset eps = kappa / sqrt(n)."),
    terms=(),
    lean_identity="""
∀ (η κ β1 β2 : ℝ) (hη : 0 < η) (hκ : 0 < κ)
  (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 ≤ β2 ∧ β2 < 1) (xs : Fin 1 → Fin 2 → ℝ),
  let L := fun n (θ : MoeW 3 n) => moeLogit (fun _ => 1) (1 / (n : ℝ))
    (moeAdamStep (fun _ => 1) (fun _ => 0) Real.sigmoid
      (fun z => Real.sigmoid z * (1 - Real.sigmoid z)) (1 / (n : ℝ)) η β1 β2
      (κ / Real.sqrt n) (fun _ _ => 1) xs (fun _ => {0, 1}) 0 (moeAdamInit θ)).1 (xs 0) 0
  TendstoInDistribution L atTop (fun d : ℝ => -η * d / (|d| + κ)) (moeLaw 3)
    (ProbabilityTheory.gaussianReal 0 (1 / 32)) ∧
  ∀ c : ℝ, ¬ Programs.CvP (moeLaw 3) L c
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

# R, the update map's regularity (`MoeOpt.Regular`): its sole optimizer hypothesis
REGULAR_UPDATE = ("the update map is regular (`MoeOpt.Regular`): weighted C^{1,1} per entry of U, Q, v in the entry "
                  "and its coherent gradient history, and on W, W2 a fixed multiple of the matrix plus a span of the "
                  "gradient factors' outer products with locally C^{1,1} coefficients in their Gram moments")

MOE_TOPK_TWO_SCALE = Claim(
    name="moe_topk_two_scale",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s consequence on the single-router layer)",
    statement=("B5, the executed unbiased selection history of the single-router layer at every fixed horizon, for "
               "k ≤ N, under any regular update map (`MoeOpt.Regular`, R). Instances (`moe_regular_updates`): SGD at "
               "the muP rates; zero-dampening, non-Nesterov heavy ball with a separate decoupled decay; and plain "
               "bias-corrected Adam on U, Q, v at a fixed positive coherent eps (0 < beta2 < 1) beside a regular rule "
               "on W, W2 (heavy ball in the instance). Adam on W, W2 is not R. For a weighted C^{2,1} activation, "
               "positive weighted C^{2,1} scores (`MoeSmooth`), strictly increasing scores and weighted C^{1,1} loss "
               "derivatives (`C11W`), the frozen-history logits have B6's coarse keys a and Gaussian fluctuation limit "
               "`gaussLaw R` (`moe_frozen_gaussian_clt`); if no L^2 class is split on a reachable prefix "
               "(`NoReachableSplit`, exact by `no_reachable_split_iff`), the executed selection history converges in "
               "law to the lexicographic history of (a, R). Routed outputs and branch readouts are not in the "
               "conclusion. The split condition is a premise (counterexamples: docs/research/topk_moe_limit.md). "
               + MODEL),
    terms=(),
    conditional_on=("no reachable split of an L^2 class", SMOOTH_MAPS, "strictly increasing scores", REGULAR_UPDATE),
    lean_identity="""
∀ {T B N : ℕ} (o : MoeOpt) (ho : o.Regular B) (act dact ddact φ dφ ddφ : ℝ → ℝ)
  (hsm : MoeSmooth act dact ddact φ dφ ddφ) (hφ : StrictMono φ) (k : ℕ) (hk : k ≤ N)
  (dl ddl : Fin B → ℝ → ℝ) (hdl : ∀ b, C11W (dl b) (ddl b)) (xs : Fin B → Fin 2 → ℝ),
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ),
    MoeGaussianCLT act dact φ dφ o dl xs a R ∧
    (NoReachableSplit k a R → ∀ H, Tendsto (fun n => moeLaw N n
      {θ | moeOptHist (T := T) act dact φ dφ k (1 / (n : ℝ)) o dl xs (fun _ => none) θ = H})
      atTop (𝓝 (gaussLaw R {x | lexHist k a x = H})))
""",
)

MOE_FROZEN_GAUSSIAN_CLT = Claim(
    name="moe_frozen_gaussian_clt",
    used_by="moe_topk_two_scale (B5)",
    statement=("B6, the frozen-field CLT of the single-router layer (P420, refereed by P422 §2 and P423 §1) under any "
               "regular update map (`MoeOpt.Regular`, R): over T steps, for a weighted C^{2,1} activation, positive "
               "weighted C^{2,1} scores (`MoeSmooth`) and weighted C^{1,1} loss derivatives (`C11W`), the "
               "frozen-history logits' n^-1/2 fluctuations about deterministic coarse keys a converge in law, jointly "
               "over every frozen history, step, token and member, to a centred Gaussian `gaussLaw R` "
               "(`MoeGaussianCLT`; singular covariances allowed). R is width-free in coherent units: an eps that "
               "scales with width against the gradient it damps is outside it. It does not discharge the engine's "
               "general `TWO_SCALE_SELECTION` assumption. " + MODEL),
    terms=(),
    conditional_on=(SMOOTH_MAPS, REGULAR_UPDATE),
    lean_identity="""
∀ {T B N : ℕ} (o : MoeOpt) (ho : o.Regular B) (act dact ddact φ dφ ddφ : ℝ → ℝ)
  (hsm : MoeSmooth act dact ddact φ dφ ddφ) (dl ddl : Fin B → ℝ → ℝ) (hdl : ∀ b, C11W (dl b) (ddl b))
  (xs : Fin B → Fin 2 → ℝ),
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ),
    MoeGaussianCLT act dact φ dφ o dl xs a R
""",
)

MOE_SGD_COARSE_KEYS = Claim(
    name="moe_sgd_coarse_keys",
    used_by="moe_frozen_gaussian_clt (B6's keys identified for SGD)",
    statement=("For SGD at the muP rates (`moeSgdOpt`, an instance of R), all coarse keys in "
               "B6's limit vanish at steps 0 and 1 for every frozen first selection, and distinct members' init "
               "contrasts have limiting variance exactly twice the stream kernel's diagonal. " + MODEL),
    terms=(),
    conditional_on=(SMOOTH_MAPS,),
    lean_identity="""
∀ {T B N : ℕ} (act dact ddact φ dφ ddφ : ℝ → ℝ) (hsm : MoeSmooth act dact ddact φ dφ ddφ) (η : ℝ)
  (dl ddl : Fin B → ℝ → ℝ) (hdl : ∀ b, C11W (dl b) (ddl b)) (xs : Fin B → Fin 2 → ℝ)
  (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
  (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ),
  MoeGaussianCLT act dact φ dφ (moeSgdOpt η) dl xs a R →
    (∀ A b e, a A 0 b e = 0) ∧ (∀ (h : 1 < T + 1) A b e, a A ⟨1, h⟩ b e = 0) ∧
    ∀ A b e f, e ≠ f → contrastVar R (A, 0, b, e) (A, 0, b, f) = 2 * streamKer act xs b b
""",
)

MOE_REGULAR_UPDATES = Claim(
    name="moe_regular_updates",
    used_by="calculus (`Transform.regularity`, `Optimizer.regular_update`: the updates in R, which B5 / B6 cover)",
    statement=("Instances of R (`MoeOpt.Regular`): SGD at the muP rates; zero-dampening, non-Nesterov heavy ball "
               "with a separate decoupled decay; plain bias-corrected Adam (`Ops.adamUpdate`, fixed betas, no decay) "
               "on U, Q, v at a fixed eps > 0 in coherent units with 0 < beta2 < 1, beside heavy ball on W, W2. "
               "Adam's first-step direction x / (|x| + eps) has derivative 1/eps at 0 and 1/(4 eps) at eps, so its "
               "derivative's Lipschitz constant is at least 3/(4 eps^2): an eps falling with width against the "
               "coherent gradient has no width-uniform bound. Entrywise Adam on W, W2 (fixed eps > 0, nonzero lr) "
               "leaves the gradient factors' span: not R."),
    terms=(),
    lean_identity="""
∀ (B : ℕ) (η β wd β1 β2 ε : ℝ),
  (moeSgdOpt η).Regular B ∧ (moeHeavyBallOpt η β wd).Regular B ∧
  (0 < ε → 0 < β2 → β2 < 1 → (moeAdamVecOpt η β1 β2 ε (moeHeavyBallOpt η β wd)).Regular B) ∧
  (0 < ε → β1 ≠ 1 → β2 ≠ 1 →
    deriv (fun x => Ops.adamUpdate β1 β2 ε (fun _ => x) 1) 0 = 1 / ε ∧
    deriv (fun x => Ops.adamUpdate β1 β2 ε (fun _ => x) 1) ε = 1 / (4 * ε)) ∧
  (1 ≤ B → η ≠ 0 → 0 < ε → (0 ≤ β1 ∧ β1 < 1) → (0 ≤ β2 ∧ β2 < 1) →
    ¬ (moeAdamOpt η β1 β2 ε).Regular B)
""",
)

CLAIMS = (ROUTE_HISTORY_TRANSFER, ROUTE_LEX_HISTORY_TRANSFER, ROUTE_CMP_HISTORY_TRANSFER,
          ROUTE_MULTISCALE_HISTORY_TRANSFER, FRESH_READOUT_CLT,
          GAUSSIAN_CONTRAST_NULL,
          NO_REACHABLE_SPLIT_IFF, MOE_TOPK_INIT, MOE_ROUTER_FIRST_STEP_TIE, MOE_ROUTER_ONSET_EPS,
          MOE_TOPK_TWO_SCALE,
          MOE_FROZEN_GAUSSIAN_CLT, MOE_SGD_COARSE_KEYS, MOE_REGULAR_UPDATES)

__all__ = claim_exports(globals())
