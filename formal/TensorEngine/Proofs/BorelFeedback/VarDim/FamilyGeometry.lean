import TensorEngine.Proofs.BorelFeedback.VarDim.WindowFacts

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
  exact ⟨A,hA,tendsto_fst.eventually h⟩

/-- A conditional fluctuation estimate may choose a different cutoff at every
    moment order. The other bad events still have all-order family rates. -/
def WindowOrderClosure (D : WindowFamily C L) : Prop :=
  ∀ a : D.Index → ℝ≥0∞,
    (∀ s : ℕ, ∃ b : D.Index → ℝ≥0∞, D.rate b ∧ ∃ A : ℝ≥0∞, A ≠ ⊤ ∧
      ∀ z, a z ≤ b z + A / (minDim (D.profile z).1 : ℝ≥0∞)^s) → D.rate a

lemma fixed_window_order_closure : WindowOrderClosure (WindowFamily.fixed (L := L) F) :=
  fun _ => Rate.FilterRate.of_le_add_div_pow

lemma seeded_window_order_closure (J : Finset (Fin L)) (B : Set (Row L)) (x₀ : Row L) :
    WindowOrderClosure (WindowFamily.seeded F J B x₀) :=
  fun _ => Rate.FilterRate.of_le_add_div_pow

/-- Any eventual deterministic profile condition can be imposed at zero rate cost. -/
lemma eventual_profile_exception (G : Set (PosProfile C)) (hG : G ∈ F) :
    Rate F (fun n => if n ∈ G then 0 else 1) := by
  apply Rate.FilterRate.of_eventually
  exact (show ∀ᶠ n in F, n ∈ G from hG).mono fun _ hn => ite_eq_left hn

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
lemma family_rate_mul_scale {D : WindowFamily C L} (hD : Rate.RateClosed D.rate)
    (hLift : ProfileRatesLift F D) {Ω : D.Index → Type*} [∀ z, MeasurableSpace (Ω z)]
    (μ : ∀ z, Measure (Ω z)) [∀ z, IsProbabilityMeasure (μ z)] (R : ∀ z, Set (Ω z))
    (α : PosProfile C → ℝ) {α₀ a : ℝ} (hα : Tendsto α F (𝓝 α₀))
    (Z : ∀ z, Ω z → ℝ)
    (hZ : ∀ ε > (0 : ℝ), D.rate (fun z => μ z (R z ∩ {w | ε ≤ |Z z w-a|}))) :
    ∀ ε > (0 : ℝ), D.rate (fun z => μ z (R z ∩
      {w | ε ≤ |α (D.profile z) * Z z w - α₀*a|})) := by
  have hA : Rate.CvI D.rate μ (fun z _ => α (D.profile z)) α₀ := by
    intro ε hε
    have hG : {n | |α n-α₀| < ε} ∈ F := by
      change ∀ᶠ n in F, |α n-α₀| < ε
      simpa only [Real.dist_eq] using Metric.tendsto_nhds.1 hα ε hε
    refine hD.mono (fun z => ?_) (hLift _ (eventual_profile_exception _ hG))
    split_ifs with hz
    · simp [not_le.mpr (show |α (D.profile z)-α₀| < ε from hz)]
    · exact prob_le_one
  have hY : Rate.CvI D.rate μ (fun z w => if w ∈ R z then Z z w else a) a := by
    intro ε hε
    refine hD.subset (fun z w hw => ?_) (hZ ε hε)
    by_cases hwR : w ∈ R z
    · exact ⟨hwR, by simpa only [ite_eq_left hwR, Set.mem_ofPred_eq] using hw⟩
    · simp [hwR, hε.not_ge] at hw
  intro ε hε
  refine hD.subset (fun z w hw => ?_) ((hA.mul hD hY) ε hε)
  simpa only [Set.mem_ofPred_eq, ite_eq_left hw.1] using hw.2

end TensorEngine.BorelFeedback.VarDim
