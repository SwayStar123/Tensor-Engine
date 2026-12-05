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
    (hgap : ∀ ε > 0, ∃ δ > 0, ∀ᶠ n in atTop, P n {ω | ∃ t b, ¬ Margin k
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
theorem route_lex_history_transfer (k : ℕ) (hk : k ≤ N) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
    (a : Hist T B N → Fin T → Fin B → Fin N → ℝ) (δ : ℕ → ℝ) (hδ : ∀ n, 0 < δ n) (hδ0 : Tendsto δ atTop (𝓝 0))
    (F : ∀ n, Ω n → Hist T B N × Fin T × Fin B × Fin N → ℝ)
    (ν : Measure (Hist T B N × Fin T × Fin B × Fin N → ℝ)) [IsProbabilityMeasure ν] (hF : InLawTo P F ν)
    (hstrict : ν {x | ¬ LexStrictHist k a x} = 0)
    (L : ∀ n, Hist T B N → Ω n → ℝ) (hLm : ∀ n A, AEMeasurable (L n A) (P n)) (ℓ : Hist T B N → ℝ)
    (hL : ∀ A, InProbTo P (fun n => L n A) (ℓ A)) :
    (∀ H, Tendsto (fun n => P n {ω | histRec (fun A t b =>
        Ops.routeSel (fun e => a A t b e + δ n * F n ω (A, t, b, e)) k none) = H}) atTop
        (𝓝 (ν {x | lexHist k a x = H}))) ∧
    InLawTo P (fun n ω => L n (histRec (fun A t b =>
        Ops.routeSel (fun e => a A t b e + δ n * F n ω (A, t, b, e)) k none)) ω) (ν.map fun x => ℓ (lexHist k a x)) := by
  sorry

/-- **A3, fresh readouts (p34 Lemma 6).** Router rows `q` iid N(0, 1), independent of streams `h n` whose Gram
    converges in probability to `K = R Rᵀ`, and of statistics `Y n` converging in law to `μY`. The readouts
    `n^-1/2 Σ_i q_ei h_ji` and `Y n` converge jointly in law to `N` independent Gaussian vectors with covariance `K`,
    independent of the limit of `Y n`: given the streams the readouts are exactly Gaussian with covariance the Gram. -/
theorem fresh_readout_clt {M m : ℕ} {Ω₀ : ℕ → Type*} [∀ n, MeasurableSpace (Ω₀ n)]
    (P₀ : ∀ n, Measure (Ω₀ n)) [∀ n, IsProbabilityMeasure (P₀ n)]
    (h : ∀ n, Ω₀ n → Fin M → Fin n → ℝ) (hhm : ∀ n, Measurable (h n))
    (K R : Fin M → Fin M → ℝ) (hR : ∀ j j', K j j' = ∑ l, R j l * R j' l)
    (hK : ∀ j j', InProbTo P₀ (fun n ω => (1 / (n : ℝ)) * ∑ i, h n ω j i * h n ω j' i) (K j j'))
    (Y : ∀ n, Ω₀ n → Fin m → ℝ) (μY : Measure (Fin m → ℝ)) [IsProbabilityMeasure μY] (hY : InLawTo P₀ Y μY) :
    InLawTo (fun n => (P₀ n).prod (Limits.weightLaw N n))
      (fun n p => ((fun e j => (1 / Real.sqrt n) * ∑ i, p.2 e i * h n p.1 j i), Y n p.1))
      ((gaussField N R).prod μY) := by
  sorry

/-- Regularity of the layer's maps: a Lipschitz activation (SiLU, tanh, softplus) whose derivative `dact` is
    bounded and Lipschitz; Lipschitz, strictly increasing, positive scores (sqrt-softplus, sigmoid) whose derivative
    `dφ` is bounded and Lipschitz. The derivative links make the steps of `Defs` torch's gradient steps. -/
structure MoeReg (act dact φ dφ : ℝ → ℝ) : Prop where
  act_deriv : ∀ z, HasDerivAt act (dact z) z
  φ_deriv : ∀ z, HasDerivAt φ (dφ z) z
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
  moeRouteExec act φ k cR none θ x

/-- **B1, the single-router MoE at init.** Router scale `cR n > 0` with `√n cR n → c0 ≥ 0` (`cR = 1/n`, the release
    routers: `c0 = 0`, logits Θ(n^-1/2); `cR = 1/√n`: `c0 = 1`, Θ(1) logits). The executed selections at the tokens
    converge in law to the top-k of the Gaussian field `N` independent copies of covariance `K = R Rᵀ`
    (`streamKer`), whatever the logit scale (top-k reads the order only). The executed routed outputs' Gram
    converges in law to `routedGram` with member kernel `memberKer` (distinct members' outputs are uncorrelated: each
    has its own output projection, as the release experts' `w_down`); at `c0 = 0` the gates are `1/k` and the output
    energy converges in probability to `V b b / k` (`claims.ROUTE_FORWARD`'s `c² Σ w² E v²` with `ROUTE_NORMALIZER`'s
    weights `1/k`, at the route's init in the limit). -/
theorem moe_topk_init (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (xs : Fin B → Fin 2 → ℝ) (R : Fin B → Fin B → ℝ)
    (hR : ∀ b b', streamKer act xs b b' = ∑ l, R b l * R b' l) (hpos : ∀ b, 0 < streamKer act xs b b)
    (cR : ℕ → ℝ) (hcR : ∀ᶠ n in atTop, 0 < cR n) (c0 : ℝ) (hc0 : 0 ≤ c0)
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

/-- The law of the weights with independent per-token N(0, I_N) selection noise. -/
def noisyLaw (B N n : ℕ) : Measure (MoeW N n × (Fin B → Fin N → ℝ)) :=
  (moeLaw N n).prod (Measure.pi fun _ : Fin B => Programs.stdPi N)

/-- The limit history of the noisy router: at each decision the top-k of `φ(a) + β_b`. -/
def noisyHist (φ : ℝ → ℝ) (k : ℕ) (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (β : Fin B → Fin N → ℝ) : Hist (T + 1) B N :=
  histRec fun A t b => Ops.routeSel (fun e => φ (a A t b e)) k (some (β b))

/-- **B2 (target a), T SGD steps of the single-router MoE with nondegenerate ranking keys.** The router at the
    release routers' scaling (`cR = 1/n`, μP rates `η n`), `B` tokens, and a width-independent N(0, I_N)
    selection-only noise `β_b` per token, frozen over training (noisy top-k; the release models have no such noise,
    their `balance` buffer is zero). There are coarse limits `a` of the frozen-history logits and `ℓ` of the frozen
    outputs after `T` steps; members with the same history have equal coarse logits (without noise, ties have positive
    probability: B4); with the noise, the executed history converges in law to the causal top-k of `φ(a) + β` and the
    executed outputs after `T` steps converge in law to `ℓ` along it, with no margin hypothesis (`β_b` has a density,
    `a` is constant on each history). Nondegenerate: two tokens' first selections differ with positive probability
    for `1 ≤ k < N`. A token-shared noise would not do: it selects one subset everywhere, whose exchangeable members
    get no coarse router gradient, so the limit history is constant. -/
theorem moe_topk_sgd_noisy (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) :
    ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (ℓ : Hist (T + 1) B N → Fin B → ℝ),
      (∀ A (t : Fin (T + 1)) b e, InProbTo (fun n => moeLaw N n)
          (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs A θ (t : ℕ))
            (xs b) e) (a A t b e)) ∧
      (∀ A b, InProbTo (fun n => moeLaw N n)
          (fun n θ => moeOut act φ (1 / (n : ℝ)) (A (Fin.last T) b)
            (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs A θ T) (xs b)) (ℓ A b)) ∧
      (∀ A t b e e', SameHistory A t e e' → a A t b e = a A t b e') ∧
      (∀ H, Tendsto (fun n => noisyLaw B N n {p | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs
          (fun b => some (p.2 b)) p.1 = H}) atTop
          (𝓝 (Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β = H}))) ∧
      (∀ b, InLawTo (fun n => noisyLaw B N n)
          (fun n p => moeOutExec act φ k (1 / (n : ℝ)) (some (p.2 b))
            (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun b' => some (p.2 b')) p.1 T) (xs b))
          ((Measure.pi fun _ : Fin B => Programs.stdPi N).map fun β => ℓ (noisyHist φ k a β) b)) ∧
      (1 ≤ k → k < N → ∀ b b', b ≠ b' →
        0 < Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β 0 b ≠ noisyHist φ k a β 0 b'}) := by
  sorry

/-- **B3 (target b), the same under Adam** (`moeAdamStep`: ε > 0, 0 ≤ β1 < 1, 0 < β2 < 1, entrywise on the
    rescaled gradients). -/
theorem moe_topk_adam_noisy (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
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
      (∀ H, Tendsto (fun n => noisyLaw B N n {p | moeAdamHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs
          (fun b => some (p.2 b)) p.1 = H}) atTop
          (𝓝 (Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β = H}))) ∧
      (∀ b, InLawTo (fun n => noisyLaw B N n)
          (fun n p => moeOutExec act φ k (1 / (n : ℝ)) (some (p.2 b))
            (moeAdamRun act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs (fun b' => some (p.2 b')) p.1 T).1 (xs b))
          ((Measure.pi fun _ : Fin B => Programs.stdPi N).map fun β => ℓ (noisyHist φ k a β) b)) ∧
      (1 ≤ k → k < N → ∀ b b', b ≠ b' →
        0 < Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β 0 b ≠ noisyHist φ k a β 0 b'}) := by
  sorry

/-- **B4, the router at the release routers' scaling still ties after one step.** Without noise, after one SGD step,
    and after one Adam step with fixed ε > 0 at the coherent gradient scale, every logit converges in probability to
    0. The router's gradient at init is the readout `v`'s fresh readout of the members' outputs, O(n^-1/2) (rescaled):
    SGD moves the logits by that much, and Adam's first router step is ε-dominated and moves them by as little. So the
    coarse limit ties all `N` members at step 1; A1 and p34 Theorem 8 (never-selected ties) cannot decide the step-1
    selection, the n^-1/2 fluctuations of the trained logits do (B5, B6). For `k ≥ 2` a sign step (ε = o(n^-1/2))
    would instead move them by a random Θ(1); at `k = 1` the gate is 1 and the router gets no gradient at all.
    Engine reading: the router's aligned Θ(1) change (`ROUTER_MAXIMALITY`) does not hold at step 0. -/
theorem moe_router_first_step_tie (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ)
    (η β1 β2 ε : ℝ) (hε : 0 < ε) (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 < β2 ∧ β2 < 1)
    (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) (b' : Fin B) (e : Fin N) :
    InProbTo (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ 1)
        (xs b') e) 0 ∧
    InProbTo (fun n => moeLaw N n)
      (fun n θ => moeLogit act (1 / (n : ℝ))
        (moeAdamRun act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs (fun _ => none) θ 1).1 (xs b') e) 0 := by
  sorry

/-- The frozen-history logits of the SGD run at decision `(A, t, b, e)`. -/
def frozenLogit (act dact φ dφ : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) {n : ℕ}
    (θ : MoeW N n) (i : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N) : ℝ :=
  moeLogit act (1 / (n : ℝ)) (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs i.1 θ i.2.1) (xs i.2.2.1) i.2.2.2

/-- The n^-1/2 fluctuation field of the frozen-history logits about coarse limits `a`. -/
def fluctField (act dact φ dφ : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (n : ℕ) (θ : MoeW N n) :
    Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ :=
  fun i => Real.sqrt n * (frozenLogit act dact φ dφ η dl xs θ i - a i.1 i.2.1 i.2.2.1 i.2.2.2)

/-- **Open: the fluctuation CLT of the router at the release routers' scaling** (target c). For some coarse keys
    `a`, the frozen-history logits' fluctuation field converges in law to `ν` (so the logits converge to `a`), and `ν`
    almost surely has a strict lexicographic cutoff at every decision of its lexicographic history. At `T = 0` and
    `T = 1` it holds when every token's stream kernel is positive (`moe_topk_sgd_two_scale`, `moe_router_step1`;
    `a = 0`, `ν` Gaussian per frozen history). Open for `T ≥ 2`: it needs a fluctuation CLT for trained Tensor-Program quantities, and the strict cutoff can fail at
    exceptional rates (p34 Counterexample 3: a d^-1 scale is then needed). -/
def MoeFluctuationCLT (act dact φ dφ : ℝ → ℝ) (k : ℕ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) :
    Prop :=
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (ν : Measure (Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)),
    IsProbabilityMeasure ν ∧ InLawTo (fun n => moeLaw N n) (fluctField act dact φ dφ η dl xs a) ν ∧
    ν {x | ¬ LexStrictHist k a x} = 0

/-- **B5 (target c), transfer under the fluctuation CLT.** If the frozen-history logits' fluctuation field
    converges in law with an almost surely strict lexicographic cutoff (`MoeFluctuationCLT`), the executed noiseless
    SGD history converges in law to the lexicographic history of (coarse limits, fluctuation field). At `T = 0`
    with positive stream kernels the hypothesis holds (second conjunct): only the init selection is certified
    unconditionally here; `moe_router_step1` extends this to `T = 1`. -/
theorem moe_topk_sgd_two_scale (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ) :
    (∀ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
        (ν : Measure (Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)) [IsProbabilityMeasure ν],
        InLawTo (fun n => moeLaw N n) (fluctField act dact φ dφ η dl xs a) ν →
        ν {x | ¬ LexStrictHist k a x} = 0 →
        ∀ H, Tendsto (fun n => moeLaw N n
          {θ | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ = H})
          atTop (𝓝 (ν {x | lexHist k a x = H}))) ∧
    (T = 0 → (∀ b, 0 < streamKer act xs b b) → MoeFluctuationCLT (T := T) (N := N) act dact φ dφ k η dl xs) := by
  sorry

/-- **B6, the step-1 selection without noise.** At `T = 1` with positive stream kernels, `MoeFluctuationCLT` holds:
    the coarse limits are 0 at both decisions (B4), and for every frozen history the fluctuation field is jointly
    Gaussian in the limit: the fresh readout of the router's init row against the updated stream, plus the router step
    driven by the readout's fresh readout of the members, plus the stream's response to the router's own backward,
    with deterministic coefficients. Each pair of members' logit difference has positive limit variance (the fresh
    readout of the updated stream alone has), so the lexicographic cutoff is strict almost surely and, by B5, the
    executed selections at steps 0 and 1 converge in law. -/
theorem moe_router_step1 (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ)
    (hpos : ∀ b, 0 < streamKer act xs b b) :
    MoeFluctuationCLT (T := 1) (N := N) act dact φ dφ k η dl xs := by
  sorry

end TensorEngine.TopKLimit
