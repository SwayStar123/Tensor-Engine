/- The return feature of a link and the diagonal of the empirical projection. -/
import TensorEngine.Proofs.DyckTracking.Link

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "inC" => U.skeleton.inputClass k
local notation "outC" => U.skeleton.outputClass k

def span (i : Region U K R) (k t : ℕ) :=
  U.refocusSum i.val k t + floorScale i (U.skeleton.outputClass k)

omit [DecidableEq C] in
lemma span_pos (i : Region U K R) (k t) : 0 < span i k t :=
  add_pos_of_nonneg_of_pos (refocus_nonneg _ _ _ _) (floor_pos _ _)

lemma emp_square (x : Sample U K R k) (a : C) (f : Row k → ℝ) :
    0 ≤ emp x a (fun u => f u ^ 2) := winAvg_nonneg _ (fun _ => sq_nonneg _)

omit [Fintype C] [Nonempty C] in
lemma Link.feature_osc {ι : Type} {N : ι → PosProfile C} (ht : Link U k t) (h : Reusable U K) (hj : Jetted U K N)
    (hk : k < K) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      ∀ i, Osc (A * (2 + ‖thetaStar U (N i) k‖) ^ e) d (touched U t) (feature U k t (thetaStar U (N i) k)) := by
  rcases ht with ⟨rfl,_⟩ | ht
  · refine ⟨0,1,0,le_rfl,le_rfl,fun i => ?_⟩
    have he : feature U t t (thetaStar U (N i) t) = 0 := by
      funext u
      simp [feature]
    rw [he]
    exact ⟨measurable_const,by simp,fun j => by
      unfold touched
      split <;> simp,fun _ => by simp,fun _ _ _ _ _ => by simp⟩
  obtain ⟨A,d,e,hA,hd,ho⟩ := hj.gate_osc h (ht.1.trans hk)
  refine ⟨A,d,e,hA,hd,fun i => ?_⟩
  unfold feature
  simpa only [dite_eq_left ht.1] using osc_restrict ht.1.le (ho i k ht.1.le hk.le)

/-- A feature reads only the scalars executed by its own step. -/
lemma feature_visible (htk : t ≤ k) {θ θ' : Row L} (h : ∀ ℓ, U.skeleton.time ℓ ≤ k → θ ℓ = θ' ℓ) :
    feature U k t θ = feature U k t θ' := by
  funext u
  unfold feature
  split_ifs with ht
  · exact gate_visible U t _ fun ℓ hℓ => h ℓ (hℓ.trans htk)
  · rfl

/-- The row with the coordinates outside `S` zeroed. -/
def keepRow (S : Finset ℕ) (u : Row t) : Row t := fun i => if i.val ∈ S then u i else 0

lemma norm_keepRow_le (S : Finset ℕ) (u : Row t) : ‖keepRow S u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).mpr fun i => by
    unfold keepRow
    split_ifs
    · exact norm_le_pi_norm u i
    · simpa using norm_nonneg u

lemma measurable_keepRow (S : Finset ℕ) : Measurable (keepRow (t := t) S) :=
  measurable_pi_iff.mpr fun i => by
    unfold keepRow
    split_ifs
    · exact measurable_pi_apply i
    · exact measurable_const

omit [Fintype C] [Nonempty C] in
/-- A gate has a θ-jet on every box inside a set holding the boxes of the family, reading the coordinates its step
reads. -/
lemma JetBoxes.gate_tjet {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (hb : JetBoxes U K N r) (h : Reusable U K)
    (hk : k < K) :
    ∃ (S : Set (Row L)) (Γ : Row k → Mask L → Row L → ℝ) (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      (∀ i j, k ≤ j → j ≤ K → Metric.closedBall (thetaStar U (N i) j) (r i) ⊆ S) ∧
      (∀ (c : Row L) (ρ : ℝ), 0 < ρ → ρ ≤ 1 → Metric.closedBall c ρ ⊆ S →
        TJet (A * (2 + ‖c‖) ^ e) d c ρ (fun u θ => gate U k u θ) Γ) ∧
      ∀ u v : Row k, (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) → Γ u = Γ v := by
  obtain ⟨S, ⟨A, d, e, -, Γ, hT⟩, hB⟩ := hb.gates k hk
  refine ⟨S, fun u => Γ (keepRow (U.reads k) u), |A|, max d 1, e, abs_nonneg _, le_max_right _ _, hB,
    fun c ρ hρ hρ1 hc => ?_, fun u v huv => ?_⟩
  · exact (((hT c ρ hρ hρ1 hc).comp hρ.le _ (measurable_keepRow _) (norm_keepRow_le _) (g' := gate U k)
      fun u => funext fun θ => (h.reads k hk θ _ _ fun i hi => by simp [keepRow, hi]).symm).mono_deg hρ.le
      (le_max_left _ _)).mono_amp (mul_le_mul_of_nonneg_right (le_abs_self A) (by positivity))
  · have : keepRow (U.reads k) u = keepRow (U.reads k) v := funext fun i => by
      by_cases hi : i.val ∈ U.reads k
      · simpa [keepRow, hi] using huv i hi
      · simp [keepRow, hi]
    simp only [this]

omit [Fintype C] [Nonempty C] in
/-- The feature of a link has a θ-jet on every box inside a set holding the boxes of the family, reading the
coordinates the linked gate reads, and zero at the first use of a class. -/
lemma Link.tjet {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (ht : Link U k t) (hb : JetBoxes U K N r)
    (h : Reusable U K) (hk : k < K) :
    ∃ (S : Set (Row L)) (Γ : Row k → Mask L → Row L → ℝ) (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      (∀ i, Metric.closedBall (thetaStar U (N i) k) (r i) ⊆ S) ∧
      (∀ (c : Row L) (ρ : ℝ), 0 < ρ → ρ ≤ 1 → Metric.closedBall c ρ ⊆ S →
        TJet (A * (2 + ‖c‖) ^ e) d c ρ (fun u θ => feature U k t θ u) Γ) ∧
      (∀ u v : Row k, (∀ i : Fin k, i.val ∈ U.reads t → u i = v i) → Γ u = Γ v) ∧
      (t = k → ∀ u a θ, Γ u a θ = 0) := by
  by_cases htk : t < k
  · obtain ⟨S, Γ, A, d, e, hA, hd, hB, hT, hS⟩ := hb.gate_tjet h (htk.trans hk)
    refine ⟨S, fun u => Γ (GenX.restrRow htk.le u), A, d, e, hA, hd, fun i => hB i k htk.le hk.le,
      fun c ρ hρ hρ1 hc => ?_, fun u v huv => hS _ _ fun i hi => ?_, fun he => absurd he htk.ne⟩
    · refine (hT c ρ hρ hρ1 hc).comp hρ.le _ (GenX.measurable_restrRow _) (norm_restrRow_le htk.le) fun u => ?_
      funext θ
      simp [feature, htk]
    · simpa [GenX.restrRow] using huv (Fin.castLE htk.le i) hi
  · have he : t = k := by
      rcases ht with ⟨he, _⟩ | ht
      · exact he
      · exact absurd ht.1 htk
    refine ⟨Set.univ, fun _ _ _ => 0, 0, 1, 0, le_rfl, le_rfl, fun i => Set.subset_univ _, fun c ρ hρ hρ1 _ => ?_,
      fun _ _ _ => rfl, fun _ _ _ _ => rfl⟩
    refine ⟨fun u => ?_, fun _ => measurable_const, fun u => ?_, fun u a θ _ => by simp⟩
    · funext θ
      simp [feature, htk]
    · have : cubeJ c ρ (fun (_ : Mask L) (_ : Row L) => (0 : ℝ)) = fun _ _ => 0 := by
        funext a x
        simp [cubeJ]
      simp only [this]
      exact JReg.zero

lemma opp_gram (ht : U.Opp t k) (h : Admissible U K) (hk : k < K) (i : Region U K R) :
    pop i (fun u => feature U k t (thetaStar U i.val k) u ^ 2) = pivot U i.val t := by
  let a := moving U i.val
  have he := scaled_population_gram_stage (p := a) h.borel ht.1.le hk.le (ht.1.trans hk) le_rfl le_rfl
  have he' : popGram a.σ (U.skeleton.freeze a) (lawAt U i.val t) t t = pivot U i.val t := by
    rw [popGram, pivot, VarDim.Program.pivot, qStar]
    have hn := h.simple.no_same i.val (ht.1.trans hk)
    unfold VarDim.Program.keep at hn
    simp only [resStar,hn,sum_empty,sub_zero,sq]
    rfl
  rw [← he',he]
  simp only [popGram,pop,inp,dite_eq_left ht.1.le,a,VarDim.Program.freeze,feature,dite_eq_left ht.1,
    moving,Pi.one_apply,one_mul,sq,gate_thetaStar U i.val ht.1.le]
  rfl

lemma proj_D (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    proj x t j j = feature U k t (thetaHat x) (rows x (Fin.castLE (le_outerWidth _ outC) j))^2 /
      (width x.i outC * empiricalD x t) := by
  unfold proj project empiricalD emp
  rw [winAvg_eq (le_outerWidth _ outC), ← mul_assoc, mul_inv_cancel₀ (width_pos _ _).ne', one_mul, sq]
  rfl

lemma proj_nonneg (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    0 ≤ proj x t j j := by
  rw [proj_D]
  exact div_nonneg (sq_nonneg _) (mul_nonneg (width_pos _ _).le (emp_square x _ _))

end TensorEngine.DyckTracking
