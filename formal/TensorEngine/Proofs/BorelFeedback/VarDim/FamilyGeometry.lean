import TensorEngine.Proofs.BorelFeedback.VarDim.WindowFacts
import TensorEngine.Proofs.BorelFeedback.VarDim.UniformRates
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments
import TensorEngine.Proofs.Programs.Measurable.ACStep

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}

/-- Deterministic normalization and finite-width cutoffs have the same rates after adding seeds. -/
def ProfileRatesLift (F : Filter (PosProfile C)) (D : WindowFamily C L) : Prop :=
  ∀ b : PosProfile C → ℝ≥0∞, Rate F b → D.rate (fun z => b (D.profile z))

lemma fixed_lifts_profile_rates : ProfileRatesLift F (WindowFamily.fixed (L := L) F) :=
  fun _ h => h

lemma seeded_lifts_profile_rates (J : Finset (Fin L)) (B : Set (Row L)) (x₀ : Row L) :
    ProfileRatesLift F (WindowFamily.seeded F J B x₀) := by
  intro b hb s
  obtain ⟨A,hA,h⟩ := hb s
  exact ⟨1,one_pos,A,hA,h.mono fun n hn _ _ _ => hn⟩

/-- A conditional fluctuation estimate may choose a different cutoff at every
    moment order. The other bad events still have all-order family rates. -/
def WindowOrderClosure (D : WindowFamily C L) : Prop :=
  ∀ a : D.Index → ℝ≥0∞,
    (∀ s : ℕ, ∃ b : D.Index → ℝ≥0∞, D.rate b ∧ ∃ A : ℝ≥0∞, A ≠ ⊤ ∧
      ∀ z, a z ≤ b z + A / (minDim (D.profile z).1 : ℝ≥0∞)^s) → D.rate a

lemma fixed_window_order_closure : WindowOrderClosure (WindowFamily.fixed (L := L) F) := by
  intro a ha s
  obtain ⟨b,hb,A,hA,hAB⟩ := ha s
  obtain ⟨B,hB,hBt⟩ := hb s
  refine ⟨B+A,ENNReal.add_ne_top.2 ⟨hB,hA⟩,?_⟩
  filter_upwards [hBt] with n hn
  exact (hAB n).trans ((add_le_add hn le_rfl).trans_eq ENNReal.add_div.symm)

lemma seeded_window_order_closure (J : Finset (Fin L)) (B : Set (Row L)) (x₀ : Row L) :
    WindowOrderClosure (WindowFamily.seeded F J B x₀) := by
  intro a ha s
  obtain ⟨b,hb,A,hA,hAB⟩ := ha s
  obtain ⟨r,hr,D,hD,hDt⟩ := hb s
  refine ⟨r,hr,D+A,ENNReal.add_ne_top.2 ⟨hD,hA⟩,?_⟩
  filter_upwards [hDt] with n hn
  intro x hx hxx
  exact (hAB (n,x)).trans ((add_le_add (hn x hx hxx) le_rfl).trans_eq ENNReal.add_div.symm)

/-- Any eventual deterministic profile condition can be imposed at zero rate cost. -/
lemma eventual_profile_exception (G : Set (PosProfile C)) (hG : G ∈ F) :
    Rate F (fun n => if n ∈ G then 0 else 1) := by
  intro s
  have hEv : ∀ᶠ n in F, n ∈ G := hG
  refine ⟨0,ENNReal.zero_ne_top,hEv.mono fun n hn => ?_⟩
  change (if n ∈ G then (0 : ℝ≥0∞) else 1) ≤ _
  rw [if_pos hn]
  exact zero_le

/-- Retained finite-frame data used at both positive and dead pivots. -/
structure WindowFrame {n : ℕ} (P : Program C M L) (p : Scales) (k : ℕ)
    (x : ℕ → Row n) : Prop where
  sameSpan : ∀ j < k, cls P.mat P.tr j = cls P.mat P.tr k →
    ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.keep p k (cls P.mat P.tr k), a i • x i
  oppSpan : ∀ j < k, cls P.mat P.tr j = oppClass P.mat P.tr k →
    j ∉ P.keep p k (oppClass P.mat P.tr k) →
    ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.keep p k (oppClass P.mat P.tr k) with i < j, a i • x i
  sameUnit : IsUnit (gramOn x (P.keep p k (cls P.mat P.tr k))).det
  oppUnit : IsUnit (gramOn x (P.keep p k (oppClass P.mat P.tr k))).det

/-- A frame cutoff shared by the two Gaussian branches; positive pivots give
    the extra nonzero empirical innovation used for absolute continuity. -/
structure FamilyFrameWindow (D : WindowFamily C L) (P : Program C M L) (v : Convention) (p : Scales)
    (q : StagePolicy L) (k : ℕ) (η : ℝ) where
  event : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)
  measurable : ∀ z, MeasurableSet (event z)
  subset : ∀ z, event z ⊆ familyRestrict (P := P) (p := p) (v := v) D q z k
  rare : familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k \ event z)
  frame : ∀ z E, E ∈ event z → WindowFrame P p k
    (GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) (familyResampled (P := P) (v := v) D z E))
  leverage : ∀ z E, E ∈ event z → ∀ i,
    projU (GenX.xin (P.paddedWith v (D.profile z) (D.seed z))
      (familyResampled (P := P) (v := v) D z E)) (P.keep p k (oppClass P.mat P.tr k)) i i ≤ η
  live : ∀ z E, E ∈ event z → 0 < P.pivot p k →
    gsNrm (cls P.mat P.tr)
      (GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) (familyResampled (P := P) (v := v) D z E)) k ≠ 0

/-- The active Gaussian structure is defined on the retained inputs at the family's actual seed. -/
structure FamilyPositiveWindow (D : WindowFamily C L) (P : Program C M L) (v : Convention) (p : Scales)
    (q : StagePolicy L) (k : ℕ) where
  event : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)
  measurable : ∀ z, MeasurableSet (event z)
  subset : ∀ z, event z ⊆ familyRestrict (P := P) (p := p) (v := v) D q z k
  rare : familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k \ event z)
  fullBasis : ∀ z E, E ∈ event z →
    GoodPrefix P.mat P.tr (P.paddedWith v (D.profile z) (D.seed z))
      (P.keep p k (cls P.mat P.tr k)) (P.keep p k (oppClass P.mat P.tr k)) E
  leverage : ∀ z E, E ∈ event z → ∀ i,
    projU (GenX.xin (P.paddedWith v (D.profile z) (D.seed z))
      (familyResampled (P := P) (v := v) D z E)) (P.keep p k (oppClass P.mat P.tr k)) i i ≤ 1/2

/-- An old zero input is exact whenever its matrix will be read again. -/
lemma family_live_zero_input_span {D : WindowFamily C L} {K : ℕ} {q : StagePolicy L}
    (h : WindowFacts P p q K) (hk : k < K)
    {S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k}
    (hS : ReconstructionFor (D := D) (P := P) (v := v) (p := p) q S)
    {z : D.Index} {E : Fin (Width (D.profile z)) → Row k} (hE : E ∈ S.good z)
    {j : ℕ} (hj : j < k) (hz : P.pivot p j = 0) (hm : P.mat j = P.mat k) :
    let x := GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) (familyResampled (P := P) (v := v) D z E)
    ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.keep p j (cls P.mat P.tr j), a i • x i := by
  cases q with
  | restricted => exact S.subset z hE j hj hz
  | hybrid dead b =>
    have he := h.core.noReuse
    have hnot : j ∉ dead := fun hdead => he j hdead k hk hj hm
    exact ⟨b j _, (hS.1 z E hE).2 j hj hz hnot⟩

/-- Earlier exact spans give the same/orientation and causal opposite/orientation hypotheses. -/
lemma family_earlier_spans {D : WindowFamily C L} {K : ℕ} {q : StagePolicy L}
    (h : WindowFacts P p q K) (hk : k < K)
    (hL : ∀ j < K, ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    {S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k}
    (hS : ReconstructionFor (D := D) (P := P) (v := v) (p := p) q S)
    {z : D.Index} {E : Fin (Width (D.profile z)) → Row k} (hE : E ∈ S.good z) :
    let x := GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) (familyResampled (P := P) (v := v) D z E)
    (∀ j < k, cls P.mat P.tr j = cls P.mat P.tr k →
      ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.keep p k (cls P.mat P.tr k), a i • x i) ∧
    (∀ j < k, cls P.mat P.tr j = oppClass P.mat P.tr k →
      j ∉ P.keep p k (oppClass P.mat P.tr k) →
      ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.keep p k (oppClass P.mat P.tr k) with i < j, a i • x i) := by
  have hB := h.borel
  let x := GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) (familyResampled (P := P) (v := v) D z E)
  have hkeep {j : ℕ} (hj : j < k) {w : Fin (2*M)} (hw : cls P.mat P.tr j = w) :
      P.keep p j (cls P.mat P.tr j) = (P.keep p k w).filter (· < j) := by
    ext a
    rw [hw,Finset.mem_filter,mem_keep_iff_positive_of_memLp hB hL (hj.trans hk),
      mem_keep_iff_positive_of_memLp hB hL hk]
    exact ⟨fun ⟨ha,hc,hp⟩ => ⟨⟨ha.trans hj,hc,hp⟩,ha⟩,
      fun ⟨⟨_,hc,hp⟩,ha⟩ => ⟨ha,hc,hp⟩⟩
  have hzero {j : ℕ} (hj : j < k) {w : Fin (2*M)} (hc : cls P.mat P.tr j = w)
      (hn : j ∉ P.keep p k w) : P.pivot p j = 0 :=
    le_antisymm (le_of_not_gt fun hp => hn ((mem_keep_iff_positive_of_memLp hB hL hk).2 ⟨hj,hc,hp⟩))
      (integral_nonneg fun _ => sq_nonneg _)
  constructor
  · intro j hj hc
    by_cases hjKeep : j ∈ P.keep p k (cls P.mat P.tr k)
    · exact ⟨fun i => if i = j then 1 else 0, by simp [ite_smul,hjKeep]⟩
    · obtain ⟨a,ha⟩ := family_live_zero_input_span h hk hS hE hj (hzero hj hc hjKeep) ((cls_eq_iff P.mat P.tr).1 hc).1
      refine ⟨fun i => if i < j then a i else 0,?_⟩
      change x j = _ at ha ⊢
      rw [ha,hkeep hj hc,Finset.sum_filter]
      exact Finset.sum_congr rfl fun i _ => by by_cases hi : i < j <;> simp [hi]
  · intro j hj hc hn
    obtain ⟨a,ha⟩ := family_live_zero_input_span h hk hS hE hj (hzero hj hc hn) ((cls_eq_opp_iff P.mat P.tr).1 hc).1
    rw [hkeep hj hc] at ha
    exact ⟨a,ha⟩

/-- Deterministic scale convergence preserves all empirical-family deviation exponents. -/
lemma family_rate_mul_scale {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (hLift : ProfileRatesLift F D) {Ω : D.Index → Type*} [∀ z, MeasurableSpace (Ω z)]
    (μ : ∀ z, Measure (Ω z)) [∀ z, IsProbabilityMeasure (μ z)] (R : ∀ z, Set (Ω z))
    (α : PosProfile C → ℝ) {α₀ a : ℝ} (hα : Tendsto α F (𝓝 α₀))
    (Z : ∀ z, Ω z → ℝ)
    (hZ : ∀ ε > (0 : ℝ), D.rate (fun z => μ z (R z ∩ {w | ε ≤ |Z z w-a|}))) :
    ∀ ε > (0 : ℝ), D.rate (fun z => μ z (R z ∩
      {w | ε ≤ |α (D.profile z) * Z z w - α₀*a|})) := by
  intro ε hε
  let r := min 1 (ε / (2*(1+|a|)))
  let τ := ε / (2*(1+|α₀|))
  have hr : 0 < r := by dsimp [r]; positivity
  have hτ : 0 < τ := by dsimp [τ]; positivity
  let G : Set (PosProfile C) := {n | |α n-α₀| < r}
  have hG : G ∈ F := by
    have hg := hα.eventually (Metric.ball_mem_nhds α₀ hr)
    exact hg.mono fun n hn => by simpa only [Metric.mem_ball,Real.dist_eq] using hn
  have hBad := hLift _ (eventual_profile_exception G hG)
  apply hD.mono _ (hD.add hBad (hZ τ hτ))
  intro z
  by_cases hz : D.profile z ∈ G
  · change μ z _ ≤ (if D.profile z ∈ G then 0 else 1) + μ z _
    rw [if_pos hz,zero_add]
    apply measure_mono
    rintro w ⟨hR,hw⟩
    refine ⟨hR,?_⟩
    by_contra hsmall
    have hsmall' : |Z z w-a| < τ := lt_of_not_ge hsmall
    have ha : |α (D.profile z)-α₀| < r := hz
    have hαB : |α (D.profile z)| ≤ 1+|α₀| := by
      have hc := ha.le.trans (min_le_left _ _)
      calc
        |α (D.profile z)| = |(α (D.profile z)-α₀)+α₀| := by ring_nf
        _ ≤ |α (D.profile z)-α₀| + |α₀| := abs_add_le _ _
        _ ≤ _ := by linarith
    have hL : |α (D.profile z)-α₀| * |a| ≤ ε/2 := by
      calc
        _ ≤ (ε/(2*(1+|a|))) * |a| :=
          mul_le_mul_of_nonneg_right (ha.le.trans (min_le_right _ _)) (abs_nonneg _)
        _ ≤ (ε/(2*(1+|a|))) * (1+|a|) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        _ = ε/2 := by field_simp
    have hE : |α (D.profile z)| * |Z z w-a| < ε/2 := by
      calc
        _ ≤ (1+|α₀|) * |Z z w-a| := mul_le_mul_of_nonneg_right hαB (abs_nonneg _)
        _ < (1+|α₀|) * τ := mul_lt_mul_of_pos_left hsmall' (by positivity)
        _ = ε/2 := by dsimp [τ]; field_simp
    have hd : |α (D.profile z) * Z z w - α₀*a| ≤
        |α (D.profile z)| * |Z z w-a| + |α (D.profile z)-α₀| * |a| := by
      rw [show α (D.profile z) * Z z w - α₀*a =
        α (D.profile z) * (Z z w-a) + (α (D.profile z)-α₀)*a by ring]
      simpa only [abs_mul] using abs_add_le (α (D.profile z) * (Z z w-a)) ((α (D.profile z)-α₀)*a)
    have hBig : ε ≤ |α (D.profile z) * Z z w - α₀*a| := hw
    linarith
  · change μ z _ ≤ (if D.profile z ∈ G then 0 else 1) + μ z _
    rw [if_neg hz]
    exact (prob_le_one (μ := μ z)).trans (le_add_of_nonneg_right bot_le)

end TensorEngine.BorelFeedback.VarDim
