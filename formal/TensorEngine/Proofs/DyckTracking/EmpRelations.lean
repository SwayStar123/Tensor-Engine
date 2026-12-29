/- Null-test transfer implies all the required column spans, including the
   chronological restriction on the opposite block. -/
import TensorEngine.Proofs.DyckTracking.EmpZero

open MeasureTheory Finset Filter Real Matrix
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k j : ℕ}
  {U : Usage C M 0} {R : WithTop ℝ} {x : Sample U K R k} {i : Region U K R}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr
local notation "opp" => oppClass U.skeleton.mat U.skeleton.tr k

/-- Null-test transfer uses nonsingular retained Grams and, at live
steps, a positive fitted scale and all leverages ≤ 1/2. -/
structure Rank (x : Sample U K R k) : Prop where
  same : IsUnit (gramOn (inputCols x) (prev U x.i.val k)).det
  opposite : IsUnit (gramOn (inputCols x) (basisAt U x.i.val k)).det
  live : 0 < pivot U x.i.val k → 0 < sigma x ∧ ∀ j, restrictP x j j ≤ 1/2

def Ranked : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | _+1, x => Ranked x.prev ∧ Rank x.prev

def Support (i : Region U K R) (k : ℕ) :=
  ∀ (c : C) (f : Row k → ℝ), Measurable f → Reads U c f → f =ᵐ[lawAt U i.val k] 0 →
    ∀ᵐ e ∂seedLaw i k, Ranked (⟨i,e⟩ : Sample U K R k) →
      ∀ j : Fin (Width i.val), j.val < width i c → f (rows (⟨i,e⟩ : Sample U K R k) j) = 0

def Exact (x : Sample U K R k) (j : ℕ) : Prop :=
  inputCols x j = ∑ r ∈ prev U x.i.val j, U.skeleton.coef (moving U x.i.val) j r • inputCols x r

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma same_input (he : cl k = cl j) : U.skeleton.inputClass k = U.skeleton.inputClass j := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff U.skeleton.mat U.skeleton.tr).mp he
  simp [inputClass_eq, hm, ht]

variable (h : FreeReusable U K) (hk : k < K)
include h hk

lemma Support.exact (ht : Support i k) (hj : j ≤ k) (hp : pivot U i.val j = 0) :
    ∀ᵐ e ∂seedLaw i k, Ranked (⟨i,e⟩ : Sample U K R k) → Exact (⟨i,e⟩ : Sample U K R k) j := by
  let S := insert j (prev U i.val j)
  let v := resVec U i.val j
  let F (u : Row k) := ∑ r ∈ S, v r * inpAt U i.val k r u
  have hs (r) (hr : r ∈ S) : r ≤ j ∧ cl r = cl j := by
    rcases mem_insert.mp hr with rfl | hr
    · exact ⟨le_rfl, rfl⟩
    exact ⟨(mem_keep_lt hr).1.le, (mem_keep_lt hr).2⟩
  have hm : Measurable F := by
    refine Finset.measurable_sum S fun r hr => measurable_const.mul ?_
    have hl := (hs r hr).1.trans hj
    rw [show inpAt U i.val k r = _ from funext (inpAt_eq hl)]
    exact (h.gate_meas (hl.trans_lt hk) 0).comp (measurable_restrRow hl)
  have hr : Reads U (U.skeleton.inputClass j) F := by
    intro u w hw
    refine sum_congr rfl fun r hmem => congrArg _ ?_
    obtain ⟨hl, he⟩ := hs r hmem
    rw [inpAt_eq (hl.trans hj), inpAt_eq (hl.trans hj)]
    exact gate_reads U r 0 _ _ fun t htc => hw (Fin.castLE (hl.trans hj) t)
      (htc.trans (same_input he))
  have hz : F =ᵐ[lawAt U i.val k] 0 := by
    have hi : Integrable (fun u => F u ^ 2) (lawAt U i.val k) :=
      integrable_sq_sum (fun a _ b _ => integrable_inp_mul h hk a b) v
    have he : ∫ u, F u ^ 2 ∂lawAt U i.val k = 0 := by
      unfold F
      rw [integral_sq_sum_stage h hj hk S (fun r hr => (hs r hr).1)]
      refine Eq.trans ?_ hp
      exact integral_congr_ae (ae_of_all _ fun u => congrArg (· ^ 2) (resStar_eq_sum subset_rfl u).symm)
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun _ => sq_nonneg _) hi).mp he] with u hu
    exact (pow_eq_zero_iff two_ne_zero).mp hu
  filter_upwards [ht _ _ hm hr hz] with e he
  intro hg
  let y : Sample U K R k := ⟨i,e⟩
  have hc : ∑ r ∈ S, v r • inputCols y r = 0 := by
    ext t
    rw [Finset.sum_apply]
    have heq (r) (hr : r ∈ S) : inputCols y r t =
        if t.val < width i (U.skeleton.inputClass j) then
          √((Width i.val : ℝ) / width i (U.skeleton.inputClass j)) * inpAt U i.val k r (rows y t)
        else 0 := by
      obtain ⟨hl, hh⟩ := hs r hr
      rw [inputCols_eq y (hl.trans hj), same_input hh, inpAt_eq (hl.trans hj),
        show thetaHat y = 0 from Subsingleton.elim _ _, block]
    by_cases hlt : t.val < width i (U.skeleton.inputClass j)
    · refine Eq.trans ?_ (show √((Width i.val : ℝ) / width i (U.skeleton.inputClass j)) *
        F (rows y t) = 0 by rw [he hg t hlt, mul_zero])
      unfold F
      rw [mul_sum]
      exact sum_congr rfl fun r hr => by rw [Pi.smul_apply, smul_eq_mul, heq r hr, ite_eq_left hlt, mul_left_comm]
    · exact sum_eq_zero fun r hr => by rw [Pi.smul_apply, smul_eq_mul, heq r hr, ite_eq_right hlt, mul_zero]
  have hnot : j ∉ prev U i.val j := fun hj => (mem_keep_lt hj).1.false
  have hv (r) (hr : r ∈ prev U i.val j) : v r = -U.skeleton.coef (moving U i.val) j r := by
    simp only [v, resVec, ite_eq_right (mem_keep_lt hr).1.ne, ite_eq_left hr]
    rfl
  unfold S at hc
  rw [sum_insert hnot, sum_congr rfl fun r hr => by rw [hv r hr, neg_smul], sum_neg_distrib,
    show v j = 1 by simp [v, resVec], one_smul, ← sub_eq_add_neg, sub_eq_zero] at hc
  exact hc

lemma Rank.basis (hr : Rank x) (he : ∀ j ≤ k, pivot U x.i.val j = 0 → Exact x j) : Basis x := by
  have sub (j) (hj : j < k) {w} (hw : cl j = w) :
      prev U x.i.val j ⊆ U.skeleton.keep (moving U x.i.val) k w := by
    intro t ht
    obtain ⟨hl, hc, hp⟩ :=
      (mem_keep_iff_positive h.borel (h.growth x.i.val) (hj.trans hk)).mp ht
    exact (mem_keep_iff_positive h.borel (h.growth x.i.val) hk).mpr ⟨hl.trans hj, hc.trans hw, hp⟩
  have span (j) (hj : j < k) (hz : pivot U x.i.val j = 0)
      (S : Finset ℕ) (hs : prev U x.i.val j ⊆ S) :
      ∃ b : ℕ → ℝ, inputCols x j = ∑ t ∈ S, b t • inputCols x t := by
    refine ⟨U.skeleton.coef (moving U x.i.val) j, (he j hj.le hz).trans (sum_subset hs ?_)⟩
    intro t _ ht
    have hz : U.skeleton.coef (moving U x.i.val) j t = 0 := by
      unfold VarDim.Program.coef cStar
      exact solveMat_of_not_mem ht
    rw [hz, zero_smul]
  refine ⟨fun j hj hc => ?_, fun j hj hc hn => ?_, hr.same, hr.opposite⟩
  · rcases (pivot_nn U x.i.val j).eq_or_lt with hz | hp
    · exact span j hj hz.symm _ (sub j hj hc)
    have ht : j ∈ prev U x.i.val k :=
      (mem_keep_iff_positive h.borel (h.growth x.i.val) hk).mpr ⟨hj, hc, hp⟩
    exact ⟨fun i => if i = j then 1 else 0, by simp [ite_smul, ht]⟩
  · have hz := le_antisymm (not_lt.mp fun hp => hn
      ((mem_keep_iff_positive h.borel (h.growth x.i.val) hk).mpr ⟨hj, hc, hp⟩)) (pivot_nn U x.i.val j)
    exact span j hj hz _ fun t ht => mem_filter.mpr ⟨sub j hj hc ht, (mem_keep_lt ht).1⟩

lemma Support.basis (ht : Support i k) :
    ∀ᵐ e ∂seedLaw i k, let x : Sample U K R k := ⟨i,e⟩
      Ranked x → Rank x → Basis x ∧ (pivot U i.val k = 0 → DependentInput x) := by
  have hall (j : ℕ) : ∀ᵐ e ∂seedLaw i k, Ranked (⟨i,e⟩ : Sample U K R k) →
      j ≤ k → pivot U i.val j = 0 → Exact (⟨i,e⟩ : Sample U K R k) j := by
    by_cases hj : j ≤ k
    · by_cases hp : pivot U i.val j = 0
      · exact (ht.exact h hk hj hp).mono fun _ he hr _ _ => he hr
      exact ae_of_all _ fun _ _ _ hz => absurd hz hp
    exact ae_of_all _ fun _ _ hj' => absurd hj' hj
  filter_upwards [ae_all_iff.mpr hall] with e he
  intro y hr hs
  exact ⟨hs.basis h hk (fun j => he j hr), he k hr le_rfl⟩

end TensorEngine.DyckTracking.Empirical
