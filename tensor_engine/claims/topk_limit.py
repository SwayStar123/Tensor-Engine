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
               "n^-1/2 scale (`moe_router_step1`). For k >= 2 a sign step (eps = o(n^-1/2)) would move them by a "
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

MOE_TOPK_SGD_TWO_SCALE = Claim(
    name="moe_topk_sgd_two_scale",
    used_by="primitives.route (`TWO_SCALE_SELECTION`'s consequence on the single-router layer)",
    statement=("B5, transfer under the fluctuation CLT. If the frozen-history logits of the unbiased SGD run "
               "(`frozenLogit`) have coarse keys a whose n^-1/2 fluctuation field (`fluctField`) converges in law to "
               "nu with an almost surely strict lexicographic cutoff (`MoeFluctuationCLT`), the executed selection "
               "history converges in law to the lexicographic history of (a, nu). At T = 0 with positive stream "
               "kernels the hypothesis holds. `MoeFluctuationCLT` is proved for T <= 1 (`moe_router_step1`) and open "
               "for T >= 2: it needs a CLT for fluctuations of trained Tensor-Program quantities, and the cutoff can "
               "tie at exceptional rates (p34 Counterexample 3). The model (`TopKLimit.moeLaw`, `Defs.lean`) is one "
               "layer: router logits cR<Q_e, act(U x)>, members W2 act(W h / sqrt n) / sqrt n, normalised top-k by "
               "`Ops.route` with route scale 1, a 1/n readout. Against the release routers (DeepSeek-V4.1, the Kimi "
               "K3 replica): as `moe_topk_init`."),
    terms=(),
    conditional_on=("MoeFluctuationCLT for T >= 2",),
    lean_identity="""
∀ {T B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N) 
  (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ),
  (∀ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
        (ν : Measure (Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)) [IsProbabilityMeasure ν],
        InLawTo (fun n => moeLaw N n) (fluctField act dact φ dφ η dl xs a) ν →
        ν {x | ¬ LexStrictHist k a x} = 0 →
        ∀ H, Tendsto (fun n => moeLaw N n
          {θ | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ = H})
          atTop (𝓝 (ν {x | lexHist k a x = H}))) ∧
    (T = 0 → (∀ b, 0 < streamKer act xs b b) → MoeFluctuationCLT (T := T) (N := N) act dact φ dφ k η dl xs)
""",
)

MOE_ROUTER_STEP1 = Claim(
    name="moe_router_step1",
    used_by="primitives.route (`TWO_SCALE_SELECTION` and `BOUNDARY_AVOIDANCE` at step 1 on the single-router layer)",
    statement=("B6, the step-1 selection at the release routers' init. At T = 1 with positive stream kernels "
               "`MoeFluctuationCLT` holds: the coarse logits are 0 at both decisions (B4), and for every frozen "
               "history the fluctuation field is jointly Gaussian in the limit (the fresh readout of the router's "
               "init row against the updated stream, the router step driven by the readout's fresh readout of the "
               "members, the stream's response to the router's backward, with deterministic coefficients), each pair "
               "of members' logit difference with positive variance; so the cutoff is strict almost surely and, by "
               "`moe_topk_sgd_two_scale`, the executed selections at steps 0 and 1 converge in law. A special case "
               "of `TWO_SCALE_SELECTION` (the selection decided at the fine scale) at T <= 1. The model "
               "(`TopKLimit.moeLaw`, `Defs.lean`) is one layer: router logits cR<Q_e, act(U x)>, members W2 act(W h "
               "/ sqrt n) / sqrt n, normalised top-k by `Ops.route` with route scale 1, a 1/n readout. Against the "
               "release routers (DeepSeek-V4.1, the Kimi K3 replica): as `moe_topk_init`; the step-1 coefficients "
               "differ with a residual stream and SwiGLU members, the structure (Gaussian per frozen history) is the "
               "special case proved."),
    terms=(),
    lean_identity="""
∀ {B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N) 
  (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) 
  (hpos : ∀ b, 0 < streamKer act xs b b),
  MoeFluctuationCLT (T := 1) (N := N) act dact φ dφ k η dl xs
""",
)

CLAIMS = (ROUTE_HISTORY_TRANSFER, ROUTE_LEX_HISTORY_TRANSFER, FRESH_READOUT_CLT, MOE_TOPK_INIT, MOE_ROUTER_FIRST_STEP_TIE, MOE_TOPK_SGD_TWO_SCALE, MOE_ROUTER_STEP1)

__all__ = claim_exports(globals())
