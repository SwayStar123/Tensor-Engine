/- Width limits of top-k mixture-of-experts layers: definitions (`docs/research/topk_moe_limit.md`).
   Selection histories and their recursion, the lexicographic (two-scale) selection, convergence in probability and
   in law over a width-indexed family of probability spaces, and a one-layer MoE with ONE router over the full width
   (as the release models; the per-block router of `Blocks.moeTopSpec` is a different layer), executed with
   `Ops.route`, trained by an abstract update map (`MoeOpt`) with the selection held in the backward pass (torch's autograd). -/
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import TensorEngine.Ops.Updates
import TensorEngine.OpsReal.Route
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TopKLimit

/-! ### Selection histories -/

/-- A selection history: the selected set at every step `t` and token `b`. -/
abbrev Hist (T B N : ℕ) := Fin T → Fin B → Finset (Fin N)

variable {T B N : ℕ}

/-- The history before step `t` (empty from step `t` on). -/
def prefixH (A : Hist T B N) (t : Fin T) : Hist T B N := fun t' b => if t' < t then A t' b else ∅

/-- The history whose step-`t` selections are `F` of the history before `t`, built step by step. -/
def histUpTo (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) : ℕ → Hist T B N
  | 0 => fun _ _ => ∅
  | m + 1 => fun t b =>
      if (t : ℕ) < m then histUpTo F m t b else if (t : ℕ) = m then F (histUpTo F m) t b else ∅

/-- The causal history of a selection rule `F` (`F A t b` reads `A` before `t` only). -/
def histRec (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) : Hist T B N := histUpTo F T

/-- `histUpTo F m` at step `t`: `F` of the history before `t` where `t < m`, else `∅`. -/
theorem histUpTo_at
    (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) (t : Fin T) (b : Fin B) (m : ℕ) :
    histUpTo F m t b = if (t : ℕ) < m then F (histUpTo F t) t b else ∅ := by
  induction m with
  | zero => simp [histUpTo]
  | succ m ih =>
    simp only [histUpTo, ih]
    by_cases hlt : (t : ℕ) < m
    · simp [hlt, show (t : ℕ) < m + 1 by omega]
    · by_cases heq : (t : ℕ) = m
      · simp [heq]
      · simp [hlt, heq, show ¬ (t : ℕ) < m + 1 by omega]

/-- At each step the recursion uses exactly the zero-padded prefix of the final history. -/
theorem histRec_at_prefix
    (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) (t : Fin T) (b : Fin B) :
    histRec F t b = F (prefixH (histRec F) t) t b := by
  have hp : prefixH (histRec F) t = histUpTo F t := by
    funext j d
    unfold prefixH
    rw [histUpTo_at]
    by_cases hj : (j : ℕ) < t
    · rw [if_pos (show j < t from hj), if_pos hj]
      simp only [histRec, histUpTo_at, if_pos j.isLt]
    · rw [if_neg (show ¬ j < t from hj), if_neg hj]
  rw [hp, histRec, histUpTo_at, if_pos t.isLt]

/-- It is enough to check a proposed history at its own prefixes. -/
theorem histRec_eq_of_prefix
    (D : Hist T B N → Fin T → Fin B → Finset (Fin N)) (H : Hist T B N)
    (h : ∀ t b, D (prefixH H t) t b = H t b) : histRec D = H := by
  have aux (m : ℕ) : histUpTo D m = fun (t : Fin T) (b : Fin B) => if (t : ℕ) < m then H t b else ∅ := by
    induction m with
    | zero => simp [histUpTo]
    | succ m ih =>
      funext t b
      rw [histUpTo, ih]
      by_cases ht : (t : ℕ) < m
      · simp [ht, ht.trans (Nat.lt_succ_self _)]
      · by_cases he : (t : ℕ) = m
        · have hp : (fun (t' : Fin T) (b' : Fin B) => if (t' : ℕ) < m then H t' b' else ∅) = prefixH H t := by
            subst m
            rfl
          simp only [if_neg ht, if_pos he]
          rw [hp, h, if_pos (by omega)]
        · have hn : ¬ (t : ℕ) < m + 1 := by omega
          simp [ht, he, hn]
  funext t b
  simp [histRec, aux, t.isLt]

/-! ### Two-scale selection -/

/-- `S` is the strict lexicographic top-k of (coarse key `c`, fine key `f`): every selected member beats every
    other one at the coarse scale, or ties it there and beats it at the fine scale. -/
def LexStrictTop (k : ℕ) (S : Finset (Fin N)) (c f : Fin N → ℝ) : Prop :=
  S.card = k ∧ ∀ e ∈ S, ∀ g ∉ S, c g < c e ∨ (c g = c e ∧ f g < f e)

open Classical in
/-- The strict lexicographic top-k where it exists (it is then unique), else `∅`. -/
def lexSel (k : ℕ) (c f : Fin N → ℝ) : Finset (Fin N) :=
  if h : ∃ S, LexStrictTop k S c f then h.choose else ∅

/-! ### Comparison-field selection -/

/-- An ordered member pair at a decision: frozen history, step, token, members `e` and `g`. -/
abbrev CmpIdx (T B N : ℕ) := Hist T B N × Fin T × Fin B × Fin N × Fin N

/-- `S` is a strict top-k cut of the comparisons `d` (`d e g` signs `e` over `g`): `k` members, each beating every
    unselected member in both comparison directions. -/
def CutTop (k : ℕ) (S : Finset (Fin N)) (d : Fin N → Fin N → ℝ) : Prop :=
  S.card = k ∧ ∀ e ∈ S, ∀ g ∉ S, 0 < d e g ∧ d g e < 0

open Classical in
/-- The strict top-k cut where it exists (it is then unique), else `∅`. -/
def cutSel (k : ℕ) (d : Fin N → Fin N → ℝ) : Finset (Fin N) :=
  if h : ∃ S, CutTop k S d then h.choose else ∅

/-- The limit history of a comparison field `D`. -/
def cutHist (k : ℕ) (D : CmpIdx T B N → ℝ) : Hist T B N :=
  histRec fun A t b => cutSel k fun e g => D (A, t, b, e, g)

/-- Every decision of the limit history of `D` has a strict cut. -/
def CutStrictHist (k : ℕ) (D : CmpIdx T B N → ℝ) : Prop :=
  ∀ t b, CutTop k (cutHist k D t b) fun e g => D (prefixH (cutHist k D) t, t, b, e, g)

/-- The comparison field of keys `s` under per-pair scales `r`: `r i (s e - s g)`. -/
def cmpField (r : CmpIdx T B N → ℝ) (s : Hist T B N × Fin T × Fin B × Fin N → ℝ) : CmpIdx T B N → ℝ :=
  fun i => r i * (s (i.1, i.2.1, i.2.2.1, i.2.2.2.1) - s (i.1, i.2.1, i.2.2.1, i.2.2.2.2))

/-! ### Multi-scale comparisons -/

open Classical in
/-- The normalisation index of comparison `i`: the first nonzero level among `x 0 i, ..., x m i`, else `m` (also
    when every level vanishes, an all-level tie that can still split a cutoff). -/
def leadLevel {m : ℕ} (x : Fin (m + 1) → CmpIdx T B N → ℝ) (i : CmpIdx T B N) : Fin (m + 1) :=
  if h : ∃ l, x l i ≠ 0 then Finset.min' (Finset.univ.filter fun l => x l i ≠ 0) (by
    obtain ⟨l, hl⟩ := h
    exact ⟨l, by simp [hl]⟩) else Fin.last m

/-- The lexicographic comparison field of the levels `x`: each comparison's first nonzero level (0 if all vanish). -/
def levelCmp {m : ℕ} (x : Fin (m + 1) → CmpIdx T B N → ℝ) : CmpIdx T B N → ℝ :=
  fun i => x (leadLevel x i) i

/-- The exact-zero pattern of every level but the last: 1 where the level vanishes, else 0. -/
def levelZero {m : ℕ} (x : Fin (m + 1) → CmpIdx T B N → ℝ) : Fin m → CmpIdx T B N → ℝ :=
  fun l i => if x l.castSucc i = 0 then 1 else 0

/-! ### Convergence over a width-indexed family of probability spaces -/

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- `X n - Y n → 0` in probability under `P n` (random limits on the same spaces). -/
def InProbClose (P : ∀ n, Measure (Ω n)) (X Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun n => P n {ω | ε ≤ |X n ω - Y n ω|}) atTop (𝓝 0)

/-- `X n` converges in law to `ν`: the expectation of every bounded continuous test function converges. -/
def InLawTo {E : Type*} [TopologicalSpace E] [MeasurableSpace E] (P : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → E)
    (ν : Measure E) : Prop :=
  (∀ n, AEMeasurable (X n) (P n)) ∧
    ∀ g : E → ℝ, Continuous g → (∃ C, ∀ x, |g x| ≤ C) →
      Tendsto (fun n => ∫ ω, g (X n ω) ∂P n) atTop (𝓝 (∫ x, g x ∂ν))

/-- On probability spaces, bounded continuous tests characterize convergence in distribution. -/
theorem inLawTo_iff_tendstoInDistribution {E : Type*} [TopologicalSpace E] [MeasurableSpace E]
    [OpensMeasurableSpace E] {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {X : ∀ n, Ω n → E} {ν : Measure E} [IsProbabilityMeasure ν] :
    InLawTo P X ν ↔ TendstoInDistribution X atTop id P ν := by
  constructor
  · intro h
    apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ h.1 aemeasurable_id).2
    intro g
    exact h.2 g g.continuous ⟨‖g‖, fun x => by simpa using g.norm_coe_le_norm x⟩
  · intro h
    refine ⟨h.forall_aemeasurable, fun g hg ⟨C, hC⟩ => ?_⟩
    let gb : BoundedContinuousFunction E ℝ :=
      ⟨⟨g, hg⟩, ⟨2 * C, fun x y => by
        simpa [Real.dist_eq, two_mul] using (abs_sub _ _).trans (add_le_add (hC x) (hC y))⟩⟩
    exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
      h.forall_aemeasurable aemeasurable_id).1 h gb

/-! ### Gaussian laws -/

/-- The centred Gaussian law on a finite index set with covariance `R Rᵀ`. -/
def gaussLaw {I : Type*} [Fintype I] (R : I → I → ℝ) : Measure (I → ℝ) :=
  (Programs.stdG I).map fun ξ i => ∑ j, R i j * ξ j

instance gaussLaw_isProbability {I : Type*} [Fintype I] (R : I → I → ℝ) :
    IsProbabilityMeasure (gaussLaw R) := by
  unfold gaussLaw
  infer_instance

/-- The centred Gaussian field over `Fin N × I` with covariance `δ_ee' (R Rᵀ)_jj'`: `N` independent copies of a
    Gaussian vector over `I` with covariance `R Rᵀ`. -/
def gaussField {I : Type*} [Fintype I] (N : ℕ) (R : I → I → ℝ) : Measure (Fin N → I → ℝ) :=
  (Programs.stdG (Fin N × I)).map fun ξ e j => ∑ l, R j l * ξ (e, l)

/-- A field is the Gaussian law of a repeated diagonal block, reshaped by expert and coordinate. -/
theorem gaussField_eq_map_gaussLaw {I : Type*} [Fintype I] (N : ℕ) (R : I → I → ℝ) :
    gaussField N R =
      (gaussLaw (fun (a b : Fin N × I) => if a.1 = b.1 then R a.2 b.2 else 0)).map
        (fun z e i => z (e, i)) := by
  unfold gaussField gaussLaw
  rw [Measure.map_map (by fun_prop) (by fun_prop)]
  congr 1
  funext z e i
  simp only [Function.comp_apply, Fintype.sum_prod_type, ite_mul, zero_mul]
  rw [Finset.sum_eq_single e]
  · simp
  · intro f _ hfe
    exact Finset.sum_eq_zero fun j _ => if_neg hfe.symm
  · simp

/-! ### A one-layer MoE with a single router over the full width

Weights at width `n`: `U : n × 2` (input layer), `Q : N × n` (router rows), `W e, W2 e : n × n` (member `e`'s input
and output projections), `v : n` (readout), all entries iid N(0, 1) at init (`moeLaw`). Input `x ∈ ℝ²`. Forward:
`h = act(Ops.linear 1 U x)`, logits `ψ_e = cR Σ_i Q_ei h_i`, scores `φ(ψ_e)`, member outputs
`u_e = Ops.linear (1/√n) (W2 e) (act (Ops.linear (1/√n) (W e) h))`, routed output
`y = Ops.route (φ ∘ ψ) u k true 1 bias` (normalised top-k, optional selection-only bias), readout
`f = (1/n) Σ_i v_i y_i`. With `cR = 1/n` the router has the release routers' init (std n^-1, logits Θ(n^-1/2));
`cR = 1/√n` gives Θ(1) logits. Unlike the release MoEs (DeepSeek-V4.1, the Kimi K3 replica) the layer has no shared
expert, no gated (SwiGLU) member, route scale 1, no norm before the router and no residual stream. -/

/-- The weights (U, Q, W, W2, v). -/
abbrev MoeW (N n : ℕ) :=
  (Fin n → Fin 2 → ℝ) × (Fin N → Fin n → ℝ) × (Fin N → Fin n → Fin n → ℝ) × (Fin N → Fin n → Fin n → ℝ) ×
    (Fin n → ℝ)

/-- The input layer `U`. -/
def wU {n : ℕ} (θ : MoeW N n) : Fin n → Fin 2 → ℝ := θ.1
/-- The router rows `Q`. -/
def wQ {n : ℕ} (θ : MoeW N n) : Fin N → Fin n → ℝ := θ.2.1
/-- The members' input projections `W`. -/
def wW {n : ℕ} (θ : MoeW N n) : Fin N → Fin n → Fin n → ℝ := θ.2.2.1
/-- The members' output projections `W2`. -/
def wW2 {n : ℕ} (θ : MoeW N n) : Fin N → Fin n → Fin n → ℝ := θ.2.2.2.1
/-- The readout `v`. -/
def wv {n : ℕ} (θ : MoeW N n) : Fin n → ℝ := θ.2.2.2.2

/-- The iid weights of one projection matrix per expert. -/
def expertLaw (N n : ℕ) : Measure (Fin N → Fin n → Fin n → ℝ) :=
  Measure.pi fun _ : Fin N => Limits.weightLaw n n

instance (N n : ℕ) : IsProbabilityMeasure (expertLaw N n) := by
  unfold expertLaw Limits.weightLaw
  infer_instance

/-- Every entry iid N(0, 1). -/
def moeLaw (N n : ℕ) : Measure (MoeW N n) :=
  (Limits.weightLaw n 2).prod ((Limits.weightLaw N n).prod ((expertLaw N n).prod
    ((expertLaw N n).prod (Programs.stdPi n))))

instance moeLaw_isProbability (N n : ℕ) : IsProbabilityMeasure (moeLaw N n) := by
  unfold moeLaw Programs.stdPi
  infer_instance

section Moe

variable (act dact φ dφ : ℝ → ℝ) (k : ℕ) (cR : ℝ) {n : ℕ}

/-- First-layer pre-activation. -/
def moeH1 (θ : MoeW N n) (x : Fin 2 → ℝ) : Fin n → ℝ := Ops.linear 1 (wU θ) x

/-- The router's input, the stream `h = act(h1)`. -/
def moeH (θ : MoeW N n) (x : Fin 2 → ℝ) : Fin n → ℝ := fun i => act (moeH1 θ x i)

/-- The router logits `ψ_e = cR Σ_i Q_ei h_i`. -/
def moeLogit (θ : MoeW N n) (x : Fin 2 → ℝ) : Fin N → ℝ :=
  fun e => cR * ∑ i, wQ θ e i * moeH act θ x i

/-- The executed selection: `Ops.routeSel` of the scores `φ(ψ)` with a selection-only bias. -/
def moeSel (bias : Option (Fin N → ℝ)) (θ : MoeW N n) (x : Fin 2 → ℝ) : Finset (Fin N) :=
  Ops.routeSel (fun e => φ (moeLogit act cR θ x e)) k bias

/-- Member `e`'s hidden pre-activation `Ops.linear (1/√n) (W e) h`. -/
def moeH2 (θ : MoeW N n) (x : Fin 2 → ℝ) (e : Fin N) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) (wW θ e) (moeH act θ x)

/-- Member `e`'s output `u_e = Ops.linear (1/√n) (W2 e) act(h2_e)`. -/
def moeU (θ : MoeW N n) (x : Fin 2 → ℝ) (e : Fin N) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) (wW2 θ e) fun j => act (moeH2 act θ x e j)

/-- The normalised gate of member `e` under the selection `S`: `φ(ψ_e) / Σ_S φ(ψ)` on `S`, 0 off it. -/
def moeGate (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) (e : Fin N) : ℝ :=
  if e ∈ S then φ (moeLogit act cR θ x e) / ∑ e' ∈ S, φ (moeLogit act cR θ x e') else 0

/-- The routed output under the selection `S`. -/
def moeY (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => ∑ e ∈ S, moeGate act φ cR S θ x e * moeU act θ x e i

/-- The readout under the selection `S`. -/
def moeOut (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => wv θ) (moeY act φ cR S θ x) 0

/-- The executed routed output `Ops.route`. -/
def moeRouteExec (bias : Option (Fin N → ℝ)) (θ : MoeW N n) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.route (fun e => φ (moeLogit act cR θ x e)) (moeU act θ x) k true 1 bias

/-! Backward pass with the selection `S` held and loss derivative `χ = ℓ'(f)`. With
`r_e = (1/n) Σ_i v_i u_ei`, `D = Σ_S φ(ψ)` and `g` the gates: ∂f/∂ψ_e = φ'(ψ_e)/D (r_e − Σ_S g r) on `S`, 0 off it;
∂L/∂v_i = χ y_i / n; ∂L/∂W2_eij = χ g_e v_i act(h2_ej) / (n √n); ∂L/∂h2_ej = δ2_ej / n with
δ2_e = Ops.linearT (1/√n) (W2 e) (χ g_e v) ⊙ act'(h2_e); ∂L/∂W_eij = δ2_ei h_j / (n √n); ∂L/∂Q_ei = χ ∂f/∂ψ_e cR h_i;
∂L/∂h_j = δh_j / n with δh = Σ_e (n cR χ ∂f/∂ψ_e Q_e + Ops.linearT (1/√n) (W e) δ2_e);
∂L/∂U_jl = δh_j act'(h1_j) x_l / n. -/

/-- `∂f/∂ψ_e` with the selection held. -/
def moeDLogit (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) (e : Fin N) : ℝ :=
  let r := fun e' => (1 / (n : ℝ)) * ∑ i, wv θ i * moeU act θ x e' i
  if e ∈ S then
    dφ (moeLogit act cR θ x e) / (∑ e' ∈ S, φ (moeLogit act cR θ x e'))
      * (r e - ∑ e' ∈ S, moeGate act φ cR S θ x e' * r e')
  else 0

/-- `δ2_e`, n times the gradient at member `e`'s hidden pre-activation. -/
def moeDelta2 (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) (χ : ℝ) (e : Fin N) : Fin n → ℝ :=
  fun j => Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (fun i => χ * moeGate act φ cR S θ x e * wv θ i) j
    * dact (moeH2 act θ x e j)

/-- `δh`, n times the gradient at the stream. -/
def moeDeltaH (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) (χ : ℝ) : Fin n → ℝ :=
  fun j => ∑ e, (n * cR * χ * moeDLogit act φ dφ cR S θ x e * wQ θ e j
    + Ops.linearT (1 / Real.sqrt n) (wW θ e) (moeDelta2 act dact φ cR S θ x χ e) j)

/-- The gradient of the loss at one token, as weights (U, Q, W, W2, v). -/
def moeGrad (S : Finset (Fin N)) (θ : MoeW N n) (x : Fin 2 → ℝ) (χ : ℝ) : MoeW N n :=
  (fun j l => moeDeltaH act dact φ dφ cR S θ x χ j * dact (moeH1 θ x j) * x l / n,
   fun e i => χ * moeDLogit act φ dφ cR S θ x e * cR * moeH act θ x i,
   fun e i j => moeDelta2 act dact φ cR S θ x χ e i * moeH act θ x j / (n * Real.sqrt n),
   fun e i j => χ * moeGate act φ cR S θ x e * wv θ i * act (moeH2 act θ x e j) / (n * Real.sqrt n),
   fun i => χ * moeY act φ cR S θ x i / n)

/-- The batch gradient over tokens `xs` with selections `sel` and per-token loss derivatives `dl`. -/
def moeBatchGrad (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (sel : Fin B → Finset (Fin N))
    (θ : MoeW N n) : MoeW N n :=
  let g := fun b => moeGrad act dact φ dφ cR (sel b) θ (xs b) (dl b (moeOut act φ cR (sel b) θ (xs b)))
  (fun j l => ∑ b, wU (g b) j l, fun e i => ∑ b, wQ (g b) e i, fun e i j => ∑ b, wW (g b) e i j,
   fun e i j => ∑ b, wW2 (g b) e i j, fun i => ∑ b, wv (g b) i)

/-- One SGD step, learning rate `η n` on every weight: a gradient aligned with the weights' inputs moves the
    logits, member outputs, stream and readout by Θ(1) (the router's first step is Θ(n^-1/2): B4). -/
def moeSgdStep (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (sel : Fin B → Finset (Fin N))
    (θ : MoeW N n) : MoeW N n :=
  let g := moeBatchGrad act dact φ dφ cR dl xs sel θ
  (fun j l => wU θ j l - η * n * wU g j l, fun e i => wQ θ e i - η * n * wQ g e i,
   fun e i j => wW θ e i j - η * n * wW g e i j, fun e i j => wW2 θ e i j - η * n * wW2 g e i j,
   fun i => wv θ i - η * n * wv g i)

/-- SGD along a frozen selection history `A` (step `t` uses `A t`). -/
def moeSgdFrozen (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (A : Hist (T + 1) B N)
    (θ : MoeW N n) : ℕ → MoeW N n
  | 0 => θ
  | t + 1 => moeSgdStep act dact φ dφ cR η dl xs
      (fun b => if h : t < T + 1 then A ⟨t, h⟩ b else ∅) (moeSgdFrozen η dl xs A θ t)

/-- The executed SGD run: every step routes by the executed selection of its current weights, with a per-token
    selection-only bias. -/
def moeSgdRun (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (bias : Fin B → Option (Fin N → ℝ))
    (θ : MoeW N n) : ℕ → MoeW N n
  | 0 => θ
  | t + 1 =>
      let θt := moeSgdRun η dl xs bias θ t
      moeSgdStep act dact φ dφ cR η dl xs (fun b => moeSel act φ k cR (bias b) θt (xs b)) θt

/-! Adam (torch's, with bias correction), entrywise on each tensor's rescaled gradient: the gradients of U, Q, v
times `n` and of W, W2 times `n √n` (Θ(1) per entry for a gradient aligned with the weights' inputs), learning rates
`η` on U, Q, v and `η / √n` on W, W2. A fixed ε therefore sits at that coherent scale, above the router's first
rescaled gradient (O(n^-1/2), B4): Adam's first router step is ε-dominated, like SGD's. -/

/-- One entry of Adam at step `t + 1`: new first and second moments and the step `lr m̂ / (√v̂ + ε)`. -/
def adamEntry (β1 β2 ε lr : ℝ) (t : ℕ) (m v g : ℝ) : ℝ × ℝ × ℝ :=
  let m' := β1 * m + (1 - β1) * g
  let v' := β2 * v + (1 - β2) * g ^ 2
  (m', v', lr * (m' / (1 - β1 ^ (t + 1))) / (Real.sqrt (v' / (1 - β2 ^ (t + 1))) + ε))

/-- Adam's state: weights and the two moment tensors. -/
abbrev MoeAdam (N n : ℕ) := MoeW N n × MoeW N n × MoeW N n

/-- One Adam step at step count `t` on the rescaled batch gradient. -/
def moeAdamStep (η β1 β2 ε : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (sel : Fin B → Finset (Fin N)) (t : ℕ) (s : MoeAdam N n) : MoeAdam N n :=
  let g := moeBatchGrad act dact φ dφ cR dl xs sel s.1
  let sn : ℝ := Real.sqrt n
  let aU := fun j l => adamEntry β1 β2 ε η t (wU s.2.1 j l) (wU s.2.2 j l) (n * wU g j l)
  let aQ := fun e i => adamEntry β1 β2 ε η t (wQ s.2.1 e i) (wQ s.2.2 e i) (n * wQ g e i)
  let aW := fun e i j => adamEntry β1 β2 ε (η / sn) t (wW s.2.1 e i j) (wW s.2.2 e i j) (n * sn * wW g e i j)
  let aW2 := fun e i j => adamEntry β1 β2 ε (η / sn) t (wW2 s.2.1 e i j) (wW2 s.2.2 e i j) (n * sn * wW2 g e i j)
  let av := fun i => adamEntry β1 β2 ε η t (wv s.2.1 i) (wv s.2.2 i) (n * wv g i)
  ((fun j l => wU s.1 j l - (aU j l).2.2, fun e i => wQ s.1 e i - (aQ e i).2.2,
    fun e i j => wW s.1 e i j - (aW e i j).2.2, fun e i j => wW2 s.1 e i j - (aW2 e i j).2.2,
    fun i => wv s.1 i - (av i).2.2),
   (fun j l => (aU j l).1, fun e i => (aQ e i).1, fun e i j => (aW e i j).1, fun e i j => (aW2 e i j).1,
    fun i => (av i).1),
   (fun j l => (aU j l).2.1, fun e i => (aQ e i).2.1, fun e i j => (aW e i j).2.1, fun e i j => (aW2 e i j).2.1,
    fun i => (av i).2.1))

/-- Zero moments. -/
def moeAdamInit (θ : MoeW N n) : MoeAdam N n := (θ, 0, 0)

/-- The executed Adam run, with a per-token selection-only bias. -/
def moeAdamRun (η β1 β2 ε : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (bias : Fin B → Option (Fin N → ℝ)) (θ : MoeW N n) : ℕ → MoeAdam N n
  | 0 => moeAdamInit θ
  | t + 1 =>
      let s := moeAdamRun η β1 β2 ε dl xs bias θ t
      moeAdamStep act dact φ dφ cR η β1 β2 ε dl xs (fun b => moeSel act φ k cR (bias b) s.1 (xs b)) t s

end Moe

/-! ### A general update map

Coherent units: the batch gradient of U, Q, v times `n`, of W, W2 times `n √n` (Θ(1) per entry for a gradient
aligned with the weights' inputs, `moeCohGrad`). An optimizer `MoeOpt` maps the current weights and the coherent
gradient history `G 0, …, G t` to the weights after step `t`: entry by entry on the vector-like blocks U, Q, v (`ent`,
width-free), per member on the n × n blocks W, W2 (`mat`). Its state is the gradient history; a recursive state
(momentum, Adam's moments) is a function of it. SGD is `moeSgdOpt`. -/

/-- A first-order optimizer on the one-layer MoE. -/
structure MoeOpt where
  /-- Block `c` (0: U, 1: Q, 2: v) entry after step `t`, from its current value and its coherent gradient history. -/
  ent : Fin 3 → (t : ℕ) → ℝ → (Fin (t + 1) → ℝ) → ℝ
  /-- A member's W (`false`) or W2 (`true`) after step `t` at width `n`, from the current matrix and the coherent
      gradient history. -/
  mat : Bool → (n t : ℕ) → (Fin n → Fin n → ℝ) → (Fin (t + 1) → Fin n → Fin n → ℝ) → Fin n → Fin n → ℝ

/-- `F` is differentiable with a polynomially weighted Lipschitz derivative (a weighted C^{1,1} bound). -/
def C11Wn {k : ℕ} (F : (Fin k → ℝ) → ℝ) : Prop :=
  Differentiable ℝ F ∧
    ∃ L : ℝ, ∃ p : ℕ, ∀ x y, ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ L * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖

/-- Differentiable with a locally Lipschitz derivative. -/
def LocC11 {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (f : E → ℝ) : Prop :=
  Differentiable ℝ f ∧ ∀ s, ∃ δ > 0, ∃ L : ℝ, ∀ x ∈ Metric.ball s δ, ∀ y ∈ Metric.ball s δ,
    ‖fderiv ℝ f x - fderiv ℝ f y‖ ≤ L * ‖x - y‖

/-- The factors of a gradient history up to step `t`: (step, token). -/
abbrev Factor (t B : ℕ) := Fin (t + 1) × Fin B

/-- The empirical Gram moments `(1/n) Σ_i f_i f'_i` of left factors `d` (`inl`) and right factors `h` (`inr`). -/
def factorGram {t B n : ℕ} (d h : Factor t B → Fin n → ℝ) :
    Factor t B ⊕ Factor t B → Factor t B ⊕ Factor t B → ℝ :=
  fun a b => (∑ i, Sum.elim d h a i * Sum.elim d h b i) / n

/-- The regularity R the fluctuation CLT needs of an update map. On U, Q, v the entry map is weighted C^{1,1}
    jointly in the current entry and the gradient history. On W, W2, for a history of `B` outer products per step,
    the new matrix is a fixed multiple of the current one plus `1/√n` times a combination of the factors' outer
    products whose coefficients are locally C^{1,1} functions of the factors' Gram moments: the step stays in the
    factors' span (linear filters, decoupled decay, matrix polynomials). An entrywise nonlinear map of an n × n
    gradient (Adam's, a sign) is not of this form. -/
structure MoeOpt.Regular (o : MoeOpt) (B : ℕ) : Prop where
  ent_c11 : ∀ c t, C11Wn fun x : Fin (t + 2) → ℝ => o.ent c t (x 0) fun s => x s.succ
  mat_span : ∀ second t, ∃ (c : ℝ) (K : Factor t B → Factor t B →
      (Factor t B ⊕ Factor t B → Factor t B ⊕ Factor t B → ℝ) → ℝ), (∀ p q, LocC11 (K p q)) ∧
    ∀ n (W : Fin n → Fin n → ℝ) (d h : Factor t B → Fin n → ℝ),
      o.mat second n t W (fun s i j => ∑ b, d (s, b) i * h (s, b) j) =
        fun i j => c * W i j + (∑ p, ∑ q, K p q (factorGram d h) * d p i * h q j) / Real.sqrt n

/-- SGD at the μP rates (`moeSgdStep`): an entry moves by `-η` times its coherent gradient, an n × n block by
    `-η / √n` times it. -/
def moeSgdOpt (η : ℝ) : MoeOpt where
  ent _ t w g := w - η * g (Fin.last t)
  mat _ n t W G := fun i j => W i j - η / Real.sqrt n * G (Fin.last t) i j

/-- Heavy-ball momentum (torch's SGD, dampening 0) with decoupled weight decay `wd`, at the μP rates. -/
def moeHeavyBallOpt (η β wd : ℝ) : MoeOpt where
  ent _ t w g := (1 - η * wd) * w - η * ∑ s : Fin (t + 1), β ^ (t - (s : ℕ)) * g s
  mat _ n t W G := fun i j => (1 - η * wd) * W i j - η / Real.sqrt n * ∑ s : Fin (t + 1), β ^ (t - (s : ℕ)) * G s i j

/-- Bias-corrected entrywise Adam at the coherent gradient scale and μP rates of `moeAdamStep`. -/
def moeAdamOpt (η β1 β2 ε : ℝ) : MoeOpt where
  ent _ t w g := w - η * Ops.adamUpdate β1 β2 ε
    (fun j => if h : 0 < j ∧ j ≤ t + 1 then g ⟨j - 1, by omega⟩ else 0) (t + 1)
  mat _ n t W G := fun i j => W i j - η / Real.sqrt n * Ops.adamUpdate β1 β2 ε
    (fun s => if h : 0 < s ∧ s ≤ t + 1 then G ⟨s - 1, by omega⟩ i j else 0) (t + 1)

/-- Bias-corrected Adam on U, Q, v, with `m`'s rule on W, W2. -/
def moeAdamVecOpt (η β1 β2 ε : ℝ) (m : MoeOpt) : MoeOpt where
  ent := (moeAdamOpt η β1 β2 ε).ent
  mat := m.mat

section Opt

variable (act dact φ dφ : ℝ → ℝ) (k : ℕ) (cR : ℝ) {n : ℕ}

/-- The coherent batch gradient. -/
def moeCohGrad (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (sel : Fin B → Finset (Fin N)) (θ : MoeW N n) :
    MoeW N n :=
  let g := moeBatchGrad act dact φ dφ cR dl xs sel θ
  (fun j l => n * wU g j l, fun e i => n * wQ g e i, fun e i j => n * Real.sqrt n * wW g e i j,
   fun e i j => n * Real.sqrt n * wW2 g e i j, fun i => n * wv g i)

/-- One step of `o` at step count `t` on the coherent gradient history `G`. -/
def MoeOpt.step (o : MoeOpt) (t : ℕ) (θ : MoeW N n) (G : Fin (t + 1) → MoeW N n) : MoeW N n :=
  (fun j l => o.ent 0 t (wU θ j l) fun s => wU (G s) j l,
   fun e i => o.ent 1 t (wQ θ e i) fun s => wQ (G s) e i,
   fun e => o.mat false n t (wW θ e) fun s => wW (G s) e,
   fun e => o.mat true n t (wW2 θ e) fun s => wW2 (G s) e,
   fun i => o.ent 2 t (wv θ i) fun s => wv (G s) i)

/-- The weights at steps `0, …, t` (`moeOptPath … t s` for `s ≤ t`) of the run of `o` whose step `s` routes
    token `b` by `S s θ_s b`. -/
def moeOptPath (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : ℕ → MoeW N n → Fin B → Finset (Fin N)) (θ : MoeW N n) : ℕ → ℕ → MoeW N n
  | 0 => fun _ => θ
  | t + 1 => fun s =>
      let P := moeOptPath o dl xs S θ t
      if s ≤ t then P s
      else o.step t (P t) fun r => moeCohGrad act dact φ dφ cR dl xs (S (r : ℕ) (P r)) (P r)

/-- The weights after `t` steps. -/
def moeOptAt (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : ℕ → MoeW N n → Fin B → Finset (Fin N)) (θ : MoeW N n) (t : ℕ) : MoeW N n :=
  moeOptPath act dact φ dφ cR o dl xs S θ t t

/-- `o` along a frozen selection history `A` (step `t` uses `A t`). -/
def moeOptFrozen (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (A : Hist (T + 1) B N)
    (θ : MoeW N n) (t : ℕ) : MoeW N n :=
  moeOptAt act dact φ dφ cR o dl xs (fun s _ b => if h : s < T + 1 then A ⟨s, h⟩ b else ∅) θ t

/-- The executed run of `o`: every step routes by the executed selection of its current weights, with a per-token
    selection-only bias. -/
def moeOptRun (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (bias : Fin B → Option (Fin N → ℝ))
    (θ : MoeW N n) (t : ℕ) : MoeW N n :=
  moeOptAt act dact φ dφ cR o dl xs (fun _ w b => moeSel act φ k cR (bias b) w (xs b)) θ t

/-- The executed selection history of `o` over steps `0..T`. -/
def moeOptHist (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (bias : Fin B → Option (Fin N → ℝ))
    (θ : MoeW N n) : Hist (T + 1) B N :=
  fun t b => moeSel act φ k cR (bias b) (moeOptRun act dact φ dφ k cR o dl xs bias θ t) (xs b)

end Opt

/-! ### Objects of the claims (`tensor_engine/claims/topk_limit.py`) -/

/-- Every selected key beats every unselected one by at least `δ`. -/
def Margin (k : ℕ) (κ : Fin N → ℝ) (δ : ℝ) : Prop :=
  ∀ e ∈ Ops.routeSel κ k none, ∀ f ∉ Ops.routeSel κ k none, δ ≤ κ e - κ f

/-- The lexicographic limit history of coarse keys `a` and a fine field `x`. -/
def lexHist (k : ℕ) (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
    (x : Hist T B N × Fin T × Fin B × Fin N → ℝ) : Hist T B N :=
  histRec fun A t b => lexSel k (a A t b) fun e => x (A, t, b, e)

/-- Every decision of the lexicographic limit history has a strict lexicographic cutoff. -/
def LexStrictHist (k : ℕ) (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
    (x : Hist T B N × Fin T × Fin B × Fin N → ℝ) : Prop :=
  ∀ t b, LexStrictTop k (lexHist k a x t b) (a (prefixH (lexHist k a x) t) t b)
    fun e => x (prefixH (lexHist k a x) t, t, b, e)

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

/-- The frozen-history logits of the run of `o` at decision `(A, t, b, e)`. -/
def frozenLogit (act dact φ dφ : ℝ → ℝ) (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) {n : ℕ}
    (θ : MoeW N n) (i : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N) : ℝ :=
  moeLogit act (1 / (n : ℝ)) (moeOptFrozen act dact φ dφ (1 / (n : ℝ)) o dl xs i.1 θ i.2.1) (xs i.2.2.1) i.2.2.2

/-- The n^-1/2 fluctuation field of the frozen-history logits of `o` about coarse limits `a`. -/
def fluctField (act dact φ dφ : ℝ → ℝ) (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (n : ℕ) (θ : MoeW N n) :
    Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ :=
  fun i => Real.sqrt n * (frozenLogit act dact φ dφ o dl xs θ i - a i.1 i.2.1 i.2.2.1 i.2.2.2)

/-- The variance `E (x_i − x_i')²` of a contrast under `gaussLaw R`. -/
def contrastVar {I : Type*} [Fintype I] (R : I → I → ℝ) (i i' : I) : ℝ := ∑ j, (R i j - R i' j) ^ 2

/-- The cutoff of a top-k by (coarse `c`, fine `f`) falls inside `e`'s tie group: fewer than `k` members beat `e`
    lexicographically, and more than `k` beat or tie it. -/
def CutsTieGroup (k : ℕ) (c f : Fin N → ℝ) (e : Fin N) : Prop :=
  (Finset.univ.filter fun g => c e < c g ∨ (c g = c e ∧ f e < f g)).card < k ∧
    k < (Finset.univ.filter fun g => c e < c g ∨ (c g = c e ∧ f e ≤ f g)).card

/-- No reachable split of an L² class (P423, P424 §3): at every decision, with probability 0 under `gaussLaw R`, the
    cutoff of the lexicographic history cuts a tie group holding two members with equal coarse keys and a
    zero-variance contrast (an L² class of the fine field). -/
def NoReachableSplit (k : ℕ) (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
    (R : Hist T B N × Fin T × Fin B × Fin N → Hist T B N × Fin T × Fin B × Fin N → ℝ) : Prop :=
  ∀ t b, gaussLaw R {x | ∃ e f, e ≠ f ∧ a (prefixH (lexHist k a x) t) t b e = a (prefixH (lexHist k a x) t) t b f ∧
    contrastVar R (prefixH (lexHist k a x) t, t, b, e) (prefixH (lexHist k a x) t, t, b, f) = 0 ∧
    x (prefixH (lexHist k a x) t, t, b, e) = x (prefixH (lexHist k a x) t, t, b, f) ∧
    CutsTieGroup k (a (prefixH (lexHist k a x) t) t b) (fun g => x (prefixH (lexHist k a x) t, t, b, g)) e} = 0

/-- `g` is C¹ with derivative `dg`, and `dg` is Lipschitz with a polynomial weight (a weighted C^{1,1} bound). -/
def C11W (g dg : ℝ → ℝ) : Prop :=
  (∀ z, HasDerivAt g (dg z) z) ∧ ∃ L : ℝ, ∃ p : ℕ, ∀ x y, |dg x - dg y| ≤ L * (1 + |x| + |y|) ^ p * |x - y|

/-- A polynomially weighted Lipschitz map has a common size and Lipschitz envelope on balls. -/
lemma weighted_norm_envelope {E H : Type*} [NormedAddCommGroup E] [NormedAddCommGroup H]
    {F : E → H} (h : ∃ L : ℝ, ∃ p : ℕ, ∀ x y, ‖F x - F y‖ ≤ L * (1 + ‖x‖ + ‖y‖)^p * ‖x - y‖) :
    ∃ A ≥ (0 : ℝ), ∃ q : ℕ, ∀ T ≥ (0 : ℝ), ∀ u v : E, ‖u‖ ≤ T → ‖v‖ ≤ T →
      ‖F u‖ ≤ A * (1 + T + T)^q ∧
      ‖F u - F v‖ ≤ A * (1 + T + T)^q * ‖u - v‖ := by
  obtain ⟨L, p, hL⟩ := h
  let A := ‖F 0‖ + max L 0
  have hA : 0 ≤ A := add_nonneg (norm_nonneg _) (le_max_right _ _)
  refine ⟨A, hA, p + 1, ?_⟩
  intro T hT u v hu hv
  let r := 1 + T + T
  have hr : 1 ≤ r := by
    dsimp [r]
    linarith
  have hdiff (w : E) (hw : ‖w‖ ≤ T) :
      ‖F u - F w‖ ≤ max L 0 * r^p * ‖u - w‖ := by
    refine (hL u w).trans ?_
    have hbase : 1 + ‖u‖ + ‖w‖ ≤ r := add_le_add (add_le_add le_rfl hu) hw
    gcongr
    exact le_max_left _ _
  constructor
  · have hpow : 1 ≤ r^(p + 1) := one_le_pow₀ hr
    calc
      ‖F u‖ ≤ ‖F u - F 0‖ + ‖F 0‖ := norm_le_norm_sub_add _ _
      _ ≤ max L 0 * r^p * ‖u - 0‖ + ‖F 0‖ :=
        add_le_add (hdiff 0 (by simpa using hT)) le_rfl
      _ ≤ max L 0 * r^(p + 1) + ‖F 0‖ * r^(p + 1) := by
        rw [pow_succ r p, ← mul_assoc, sub_zero]
        have hur : ‖u‖ ≤ r := hu.trans (by
          dsimp [r]
          linarith)
        exact add_le_add (mul_le_mul_of_nonneg_left hur (by positivity))
          (le_mul_of_one_le_right (norm_nonneg _) hpow)
      _ = A * r^(p + 1) := by
        dsimp [A]
        ring
  · refine (hdiff v hv).trans ?_
    gcongr
    · exact le_add_of_nonneg_left (norm_nonneg _)
    · exact Nat.le_succ p

/-- The derivative and its Lipschitz constant on a scalar ball have a common envelope. -/
lemma C11W.deriv_envelope {g dg : ℝ → ℝ} (hg : C11W g dg) :
    ∃ A ≥ (0 : ℝ), ∃ q : ℕ, ∀ T ≥ (0 : ℝ), ∀ u v : ℝ, ‖u‖ ≤ T → ‖v‖ ≤ T →
      ‖dg u‖ ≤ A * (1 + T + T)^q ∧
      ‖dg u - dg v‖ ≤ A * (1 + T + T)^q * ‖u - v‖ := by
  exact weighted_norm_envelope (F := dg) (by simpa only [Real.norm_eq_abs] using hg.2)

/-- A polynomial derivative bound gives a polynomially weighted mean-value bound. -/
lemma C11W.pl {act dact : ℝ → ℝ} (ha : C11W act dact) :
    ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, Limits.PLn act C p := by
  obtain ⟨A, hA, q, h⟩ := ha.deriv_envelope
  refine ⟨A * 2 ^ q, by positivity, q, fun x y => ?_⟩
  let R := ‖x‖ + ‖y‖
  have hx : x ∈ Metric.closedBall (0 : ℝ) R := by
    simpa [R] using le_add_of_nonneg_right (norm_nonneg y)
  have hy : y ∈ Metric.closedBall (0 : ℝ) R := by
    simpa [R] using le_add_of_nonneg_left (norm_nonneg x)
  have hder (z : ℝ) (hz : z ∈ Metric.closedBall (0 : ℝ) R) :
      ‖deriv act z‖ ≤ (A * 2 ^ q) * (1 + R) ^ q := by
    have hz' : ‖z‖ ≤ R := by simpa using hz
    rw [(ha.1 z).deriv, mul_assoc, ← mul_pow]
    refine (h R (by positivity) z z hz' hz').1.trans ?_
    gcongr
    linarith
  simpa only [Real.norm_eq_abs, R, add_assoc] using
    (convex_closedBall (0 : ℝ) R).norm_image_sub_le_of_norm_deriv_le
      (fun z _ => (ha.1 z).differentiableAt) hder hy hx

lemma C11W.growth {g dg : ℝ → ℝ} (h : C11W g dg) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ r : ℕ, ∀ x, |g x| ≤ A * (1 + |x|) ^ r := by
  obtain ⟨C, _, p, hpl⟩ := C11W.pl h
  exact ⟨|g 0| + |C|, by positivity, p + 1,
    fun x => by simpa only [Real.norm_eq_abs] using hpl.growth x⟩

lemma C11W.continuous {g dg : ℝ → ℝ} (hg : C11W g dg) : Continuous g :=
  continuous_iff_continuousAt.mpr fun x => (hg.1 x).continuousAt

lemma C11W.measurable {g dg : ℝ → ℝ} (hg : C11W g dg) : Measurable g :=
  hg.continuous.measurable

/-- The smoothness of the frozen-field CLT (P422 §2, P423 item 1): weighted C^{1,1} activation, scores and their
    derivatives (both maps weighted C^{2,1}), with positive scores. -/
structure MoeSmooth (act dact ddact φ dφ ddφ : ℝ → ℝ) : Prop where
  act_c11 : C11W act dact
  dact_c11 : C11W dact ddact
  φ_c11 : C11W φ dφ
  dφ_c11 : C11W dφ ddφ
  φ_pos : ∀ z, 0 < φ z

/-- The frozen-history logits' fluctuation field about coarse keys `a` converges in law to the centred Gaussian of
    covariance `R Rᵀ`, jointly over every frozen history, step, token and member. -/
def MoeGaussianCLT (act dact φ dφ : ℝ → ℝ) (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ) :
    Prop :=
  InLawTo (fun n => moeLaw N n) (fluctField act dact φ dφ o dl xs a) (gaussLaw R)

end TensorEngine.TopKLimit
