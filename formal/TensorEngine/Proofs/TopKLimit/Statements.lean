/- Width limits of top-k MoE: target statements (sorried; `docs/research/topk_moe_limit.md`).
   A1–A3 are pure probability on the executed selection `Ops.routeSel`; B1–B5 are the single-router MoE of `Defs`. -/
import TensorEngine.Proofs.TopKLimit.Defs

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TopKLimit

variable {T B N : ℕ}

/-- Every selected key beats every unselected one by at least `δ`. -/
def Margin (k : ℕ) (κ : Fin N → ℝ) (δ : ℝ) : Prop :=
  ∀ e ∈ Ops.routeSel κ k none, ∀ f ∉ Ops.routeSel κ k none, δ ≤ κ e - κ f

/-- **A1, finite-history transfer (p22 Theorem 14).** Frozen-history keys `s n A` (the keys a network computes
    when every selection is replaced by the history `A`) close in probability to keys `κ n A` (deterministic, or
    random through a width-independent seed such as a router bias), and an observable `L n A` to `ℓ n A`. If the
    limit keys keep a uniform margin at every decision of their own history, the executed history (the frozen
    keys routed causally by `Ops.routeSel`) equals the limit history with probability → 1, and the observable read
    along it closes to the limit observable. -/
theorem route_history_transfer (k : ℕ) (hk : k ≤ N) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
    (s κ : ∀ n, Hist T B N → Fin T → Fin B → Ω n → Fin N → ℝ) (L ℓ : ∀ n, Hist T B N → Ω n → ℝ)
    (hs : ∀ A t b e, InProbClose P (fun n ω => s n A t b ω e) (fun n ω => κ n A t b ω e))
    (hL : ∀ A, InProbClose P (fun n => L n A) (fun n => ℓ n A))
    (hgap : ∀ ε > 0, ∃ δ > 0, ∀ n, P n {ω | ∃ t b, ¬ Margin k
        (κ n (prefixH (histRec fun A t b => Ops.routeSel (κ n A t b ω) k none) t) t b ω) δ}
        ≤ ENNReal.ofReal ε) :
    Tendsto (fun n => P n {ω | histRec (fun A t b => Ops.routeSel (s n A t b ω) k none)
        ≠ histRec (fun A t b => Ops.routeSel (κ n A t b ω) k none)}) atTop (𝓝 0) ∧
    InProbClose P (fun n ω => L n (histRec (fun A t b => Ops.routeSel (s n A t b ω) k none)) ω)
      (fun n ω => ℓ n (histRec (fun A t b => Ops.routeSel (κ n A t b ω) k none)) ω) := by
  sorry

/-- The lexicographic limit history of coarse keys `a` and a fine field `x`. -/
def lexHist (k : ℕ) (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
    (x : Hist T B N × Fin T × Fin B × Fin N → ℝ) : Hist T B N :=
  histRec fun A t b => lexSel k (a A t b) fun e => x (A, t, b, e)

/-- Every decision of the lexicographic limit history has a strict lexicographic cutoff. -/
def LexStrictHist (k : ℕ) (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
    (x : Hist T B N × Fin T × Fin B × Fin N → ℝ) : Prop :=
  ∀ t b, LexStrictTop k (lexHist k a x t b) (a (prefixH (lexHist k a x) t) t b)
    fun e => x (prefixH (lexHist k a x) t, t, b, e)

/-- **A2, two-scale transfer (p34 Lemma 3, Theorem 4).** Frozen keys `a + δ_n F_n` with deterministic coarse keys
    `a`, a vanishing scale `δ_n > 0` and a fine field `F_n` converging in law to `ν`, which almost surely has a strict
    lexicographic cutoff at every decision of its lexicographic history. Then the executed history converges in law to
    that history, and an observable converging in probability along every frozen history converges in law along the
    executed one. The coarse part must be exact: a correction to `a` slower than `δ_n` belongs in `F_n` (p34
    Counterexample 1: Gram convergence alone gives no such expansion). -/
theorem route_lex_history_transfer (k : ℕ) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
    (a : Hist T B N → Fin T → Fin B → Fin N → ℝ) (δ : ℕ → ℝ) (hδ : ∀ n, 0 < δ n) (hδ0 : Tendsto δ atTop (𝓝 0))
    (F : ∀ n, Ω n → Hist T B N × Fin T × Fin B × Fin N → ℝ)
    (ν : Measure (Hist T B N × Fin T × Fin B × Fin N → ℝ)) [IsProbabilityMeasure ν] (hF : InLawTo P F ν)
    (hstrict : ν {x | ¬ LexStrictHist k a x} = 0)
    (L : ∀ n, Hist T B N → Ω n → ℝ) (ℓ : Hist T B N → ℝ) (hL : ∀ A, InProbTo P (fun n => L n A) (ℓ A)) :
    (∀ H, Tendsto (fun n => P n {ω | histRec (fun A t b =>
        Ops.routeSel (fun e => a A t b e + δ n * F n ω (A, t, b, e)) k none) = H}) atTop
        (𝓝 (ν {x | lexHist k a x = H}))) ∧
    InLawTo P (fun n ω => L n (histRec (fun A t b =>
        Ops.routeSel (fun e => a A t b e + δ n * F n ω (A, t, b, e)) k none)) ω) (ν.map fun x => ℓ (lexHist k a x)) := by
  sorry

/-- **A3, fresh readouts (p34 Lemma 6).** Router rows `q` iid N(0, 1), independent of streams `h n` whose Gram
    converges in probability to `K = R Rᵀ`, and of statistics `Y n` converging to `y`. The readouts
    `n^-1/2 Σ_i q_ei h_ji` and `Y n` converge jointly in law to `N` independent Gaussian vectors with covariance `K`,
    independent of the constant `y`. -/
theorem fresh_readout_clt {M m : ℕ} {Ω₀ : ℕ → Type*} [∀ n, MeasurableSpace (Ω₀ n)]
    (P₀ : ∀ n, Measure (Ω₀ n)) [∀ n, IsProbabilityMeasure (P₀ n)]
    (h : ∀ n, Ω₀ n → Fin M → Fin n → ℝ) (hhm : ∀ n, Measurable (h n))
    (K R : Fin M → Fin M → ℝ) (hR : ∀ j j', K j j' = ∑ l, R j l * R j' l)
    (hK : ∀ j j', InProbTo P₀ (fun n ω => (1 / (n : ℝ)) * ∑ i, h n ω j i * h n ω j' i) (K j j'))
    (Y : ∀ n, Ω₀ n → Fin m → ℝ) (hYm : ∀ n, Measurable (Y n)) (y : Fin m → ℝ)
    (hY : ∀ i, InProbTo P₀ (fun n ω => Y n ω i) (y i)) :
    InLawTo (fun n => (P₀ n).prod (Limits.weightLaw N n))
      (fun n p => ((fun e j => (1 / Real.sqrt n) * ∑ i, p.2 e i * h n p.1 j i), Y n p.1))
      ((gaussField N R).prod (Measure.dirac y)) := by
  sorry

/-- Regularity of the layer's maps: Lipschitz activation with bounded Lipschitz derivative; Lipschitz, strictly
    increasing, positive scores (sqrt-softplus, sigmoid, exp) with bounded Lipschitz derivative. -/
structure MoeReg (act dact φ dφ : ℝ → ℝ) : Prop where
  act_lip : ∃ L, LipschitzWith L act
  dact_lip : ∃ L, LipschitzWith L dact
  dact_bdd : ∃ C, ∀ z, |dact z| ≤ C
  φ_lip : ∃ L, LipschitzWith L φ
  φ_mono : StrictMono φ
  φ_pos : ∀ z, 0 < φ z
  dφ_lip : ∃ L, LipschitzWith L dφ
  dφ_bdd : ∃ C, ∀ z, |dφ z| ≤ C

/-- The stream kernel `E act(⟨ζ, x_b⟩) act(⟨ζ, x_b'⟩)`, `ζ ~ N(0, I_2)`. -/
def streamKer (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (b b' : Fin B) : ℝ :=
  ∫ ζ, act (∑ l, ζ l * xs b l) * act (∑ l, ζ l * xs b' l) ∂Programs.stdPi 2

/-- A member's output kernel `E act(Y_b) act(Y_b')`, `Y = R ξ` with stream kernel `R Rᵀ`. -/
def memberKer (act : ℝ → ℝ) (R : Fin B → Fin B → ℝ) (b b' : Fin B) : ℝ :=
  ∫ ξ, act (∑ l, R b l * ξ l) * act (∑ l, R b' l * ξ l) ∂Programs.stdPi B

/-- The routed output's Gram at tokens `b, b'` for router field `G`, logit scale `c0` and member kernel `V`:
    `V b b' Σ_{e ∈ S_b ∩ S_b'} w_be w_b'e`, `S_b` the top-k of `G · b`, `w_be = φ(c0 G_eb) / Σ_{S_b} φ(c0 G b)`. -/
def routedGram (φ : ℝ → ℝ) (k : ℕ) (c0 : ℝ) (V : Fin B → Fin B → ℝ) (G : Fin N → Fin B → ℝ) (b b' : Fin B) : ℝ :=
  let S := fun b => Ops.routeSel (fun e => G e b) k none
  let w := fun b e => φ (c0 * G e b) / ∑ e' ∈ S b, φ (c0 * G e' b)
  V b b' * ∑ e ∈ S b ∩ S b', w b e * w b' e

/-- The executed routed output at token `b`. -/
def execY (act φ : ℝ → ℝ) (k : ℕ) (cR : ℝ) {n : ℕ} (θ : MoeW N n) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.route (fun e => φ (moeLogit act cR θ x e)) (moeU act θ x) k true 1 none

/-- **B1, the single-router MoE at init.** Router scale `cR n > 0` with `√n cR n → c0 ≥ 0` (`cR = 1/n`, the release
    routers: `c0 = 0`, logits Θ(n^-1/2); `cR = 1/√n`: `c0 = 1`, Θ(1) logits). The executed selections at the tokens
    converge in law to the top-k of the Gaussian field `N` independent copies of covariance `K = R Rᵀ`
    (`streamKer`), whatever the logit scale (top-k reads the order only). The executed routed outputs' Gram
    converges in law to `routedGram` with member kernel `memberKer`; at `c0 = 0` the gates are `1/k` and the output
    energy converges in probability to `V b b / k` (`claims.ROUTE_FORWARD`'s `c² Σ w² E v²`, `ROUTE_NORMALIZER`'s
    `1/k`). -/
theorem moe_topk_init (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) (hpos : ∀ b, 0 < streamKer act xs b b)
    (cR : ℕ → ℝ) (hcR : ∀ n, 0 < cR n) (c0 : ℝ) (hc0 : 0 ≤ c0)
    (hlim : Tendsto (fun n : ℕ => Real.sqrt n * cR n) atTop (𝓝 c0)) :
    (∀ sel : Fin B → Finset (Fin N), Tendsto (fun n => moeLaw N n {θ | ∀ b, moeSel act φ k (cR n) none θ (xs b) = sel b})
        atTop (𝓝 (gaussField N R {G | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b}))) ∧
    (∀ b b', InLawTo (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i, execY act φ k (cR n) θ (xs b) i * execY act φ k (cR n) θ (xs b') i)
        ((gaussField N R).map fun G => routedGram φ k c0 (memberKer act R) G b b')) ∧
    (c0 = 0 → ∀ b, InProbTo (fun n => moeLaw N n)
        (fun n θ => (1 / (n : ℝ)) * ∑ i, execY act φ k (cR n) θ (xs b) i ^ 2) (memberKer act R b b / k)) := by
  sorry

/-- Two members have the same membership at every decision of `A` before step `t`. -/
def SameHistory (A : Hist T B N) (t : Fin T) (e e' : Fin N) : Prop :=
  ∀ t' < t, ∀ b, (e ∈ A t' b ↔ e' ∈ A t' b)

/-- The law of the weights with an independent N(0, I_N) selection bias. -/
def biasedLaw (N n : ℕ) : Measure (MoeW N n × (Fin N → ℝ)) := (moeLaw N n).prod (Programs.stdPi N)

/-- **B2 (target a), T SGD steps of the single-router MoE with a nondegenerate selection key.** The release router
    (`cR = 1/n`, μP rates `η n`), `B` tokens, a width-independent N(0, I_N) selection-only bias `β` (DeepSeek's
    `bias=`; MSSP's routing randomness). There are coarse limits `a` of the frozen-history logits and `ℓ` of the
    frozen outputs after `T` steps; members with the same history have equal coarse logits (so without `β` ties
    have positive probability); and with `β` the executed selection history converges in law to the causal top-k of
    `φ(a) + β`, and the executed outputs after `T` steps converge in law to `ℓ` along it. No margin hypothesis: `β`
    has a density and `a` is constant on each history. -/
theorem moe_topk_sgd_biased (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) :
    ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (ℓ : Hist (T + 1) B N → Fin B → ℝ),
      (∀ A (t : Fin (T + 1)) b e, InProbTo (fun n => moeLaw N n)
          (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs A θ (t : ℕ)) (xs b) e)
          (a A t b e)) ∧
      (∀ A b, InProbTo (fun n => moeLaw N n)
          (fun n θ => moeOut act φ (1 / (n : ℝ)) (A (Fin.last T) b)
            (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs A θ T) (xs b)) (ℓ A b)) ∧
      (∀ A t b e e', SameHistory A t e e' → a A t b e = a A t b e') ∧
      (∀ H, Tendsto (fun n => biasedLaw N n {p | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs
          (some p.2) p.1 = H}) atTop
          (𝓝 (Programs.stdPi N {β | histRec (fun A t b => Ops.routeSel (fun e => φ (a A t b e)) k (some β)) = H}))) ∧
      (∀ b, InLawTo (fun n => biasedLaw N n)
          (fun n p => moeOutExec act φ k (1 / (n : ℝ)) (some p.2)
            (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs (some p.2) p.1 T) (xs b))
          ((Programs.stdPi N).map fun β =>
            ℓ (histRec fun A t b => Ops.routeSel (fun e => φ (a A t b e)) k (some β)) b)) := by
  sorry

/-- **B3 (target b), the same under Adam** (`moeAdamStep`: ε > 0, 0 ≤ β1 < 1, 0 < β2 < 1, entrywise on the
    rescaled gradients). -/
theorem moe_topk_adam_biased (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η β1 β2 ε : ℝ) (hε : 0 < ε) (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 < β2 ∧ β2 < 1)
    (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) :
    ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (ℓ : Hist (T + 1) B N → Fin B → ℝ),
      (∀ A (t : Fin (T + 1)) b e, InProbTo (fun n => moeLaw N n)
          (fun n θ => moeLogit act (1 / (n : ℝ))
            (moeAdamFrozen act dact φ dφ (1 / (n : ℝ)) η β1 β2 ε dl xs A θ (t : ℕ)).1 (xs b) e) (a A t b e)) ∧
      (∀ A b, InProbTo (fun n => moeLaw N n)
          (fun n θ => moeOut act φ (1 / (n : ℝ)) (A (Fin.last T) b)
            (moeAdamFrozen act dact φ dφ (1 / (n : ℝ)) η β1 β2 ε dl xs A θ T).1 (xs b)) (ℓ A b)) ∧
      (∀ A t b e e', SameHistory A t e e' → a A t b e = a A t b e') ∧
      (∀ H, Tendsto (fun n => biasedLaw N n {p | moeAdamHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs
          (some p.2) p.1 = H}) atTop
          (𝓝 (Programs.stdPi N {β | histRec (fun A t b => Ops.routeSel (fun e => φ (a A t b e)) k (some β)) = H}))) ∧
      (∀ b, InLawTo (fun n => biasedLaw N n)
          (fun n p => moeOutExec act φ k (1 / (n : ℝ)) (some p.2)
            (moeAdamRun act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs (some p.2) p.1 T).1 (xs b))
          ((Programs.stdPi N).map fun β =>
            ℓ (histRec fun A t b => Ops.routeSel (fun e => φ (a A t b e)) k (some β)) b)) := by
  sorry

/-- **B4, the release router still ties after one step.** Without a bias, after one SGD step (and one Adam step
    with ε > 0) every logit of the release router converges in probability to 0: the router's gradient at init is
    the readout `v`'s fresh readout of the members' outputs, Θ(n^-1/2). So the coarse limit ties all `N` members at
    step 1 and A1 (or p34 Theorem 8's never-selected ties) cannot decide the step-1 selection: it is decided by the
    n^-1/2 fluctuations of the trained logits (B5). -/
theorem moe_router_first_step_tie (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ)
    (η β1 β2 ε : ℝ) (hε : 0 < ε) (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 < β2 ∧ β2 < 1)
    (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) (b' : Fin B) (e : Fin N) :
    InProbTo (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs none θ 1) (xs b') e) 0 ∧
    InProbTo (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ))
        (moeAdamRun act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs none θ 1).1 (xs b') e) 0 := by
  sorry

/-- The frozen-history logits of the SGD run at decision `(A, t, b, e)`. -/
def frozenLogit (act dact φ dφ : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) {n : ℕ}
    (θ : MoeW N n) (i : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N) : ℝ :=
  moeLogit act (1 / (n : ℝ)) (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs i.1 θ i.2.1) (xs i.2.2.1) i.2.2.2

/-- **Open: the fluctuation CLT of the release router** (target c). The frozen-history logits of the unbiased SGD
    run have coarse limits `a`, their n^-1/2 fluctuations `√n (ψ - a)` converge jointly in law to `ν`, and `ν` almost
    surely has a strict lexicographic cutoff at every decision of its lexicographic history. Holds at `T = 0` (A3:
    `a = 0`, `ν` Gaussian). Open for `T ≥ 1`: it needs a fluctuation CLT for trained Tensor-Program quantities, and the
    strict cutoff can fail at exceptional rates (p34 Counterexample 3: a d^-1 scale is then needed). -/
def MoeFluctuationCLT (act dact φ dφ : ℝ → ℝ) (k : ℕ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) :
    Prop :=
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (ν : Measure (Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)),
    IsProbabilityMeasure ν ∧
    (∀ A t b e, InProbTo (fun n => moeLaw N n) (fun n θ => frozenLogit act dact φ dφ η dl xs θ (A, t, b, e))
      (a A t b e)) ∧
    InLawTo (fun n => moeLaw N n)
      (fun n θ i => Real.sqrt n * (frozenLogit act dact φ dφ η dl xs θ i - a i.1 i.2.1 i.2.2.1 i.2.2.2)) ν ∧
    ν {x | ¬ LexStrictHist k a x} = 0

/-- **B5 (target c), the release router under the fluctuation CLT.** If `MoeFluctuationCLT` holds, the executed
    unbiased SGD history converges in law to the lexicographic history of (coarse limits, fluctuation field). At
    `T = 0` the hypothesis holds (second conjunct), so the init selection is certified unconditionally. -/
theorem moe_topk_sgd_two_scale (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) :
    (∀ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
        (ν : Measure (Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)) [IsProbabilityMeasure ν],
        (∀ A t b e, InProbTo (fun n => moeLaw N n) (fun n θ => frozenLogit act dact φ dφ η dl xs θ (A, t, b, e))
          (a A t b e)) →
        InLawTo (fun n => moeLaw N n)
          (fun n θ i => Real.sqrt n * (frozenLogit act dact φ dφ η dl xs θ i - a i.1 i.2.1 i.2.2.1 i.2.2.2)) ν →
        ν {x | ¬ LexStrictHist k a x} = 0 →
        ∀ H, Tendsto (fun n => moeLaw N n {θ | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs none θ = H})
          atTop (𝓝 (ν {x | lexHist k a x = H}))) ∧
    (T = 0 → (∀ b, 0 < streamKer act xs b b) → MoeFluctuationCLT (T := T) (N := N) act dact φ dφ k η dl xs) := by
  sorry

end TensorEngine.TopKLimit
