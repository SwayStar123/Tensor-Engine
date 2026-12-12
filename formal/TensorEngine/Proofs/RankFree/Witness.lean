import TensorEngine.Proofs.RankFree.Embedding
import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalLip
import TensorEngine.Proofs.RankFree.MixedWitness
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Same-draw witness: A1, (1 + mean(A1))A1, then Aᵀ applied to the second column. -/
def feedbackWitness : Program 1 3 1 where
  mat := fun _ => 0
  tr := fun k => k == 2
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then 1 + eg θ 0 else eg u 1
  scalar := fun _ => .inl fun (u, _) => eg u 0

/-- The terminal mean of the transposed use. -/
def witnessTest : Kernel 3 (count 1 feedbackWitness.stage 3) := fun (u, _) => u 2

private lemma feedback_gatePL (p : ℕ) : feedbackWitness.gatePL p := by
  intro k hk
  interval_cases k
  · exact localPL_const 1 _
  · simpa [feedbackWitness] using
      localPL_add_eg (k := 1) (p := p) 1 0 (fun l => feedbackWitness.star 1 l) true
  · simpa [feedbackWitness] using
      localPL_add_eg (k := 2) (p := p) 0 1 (fun l => feedbackWitness.star 2 l) false

private lemma feedback_scalarPL (p : ℕ) : feedbackWitness.scalarPL p := by
  intro l hl
  have e : l = 0 := by omega
  subst l
  simpa [feedbackWitness] using
    localPL_add_eg (k := 1) (p := p) 0 0 (fun l : Fin 0 => feedbackWitness.star 1 l) false

private lemma feedback_mixed : feedbackWitness.Mixed Set.univ := by
  have h := pl_program_hcont feedbackWitness 0 (feedback_gatePL 0) (feedback_scalarPL 0)
  exact all_degree_program_mixed feedbackWitness ⟨_, h.1⟩ ⟨_, h.2⟩

lemma answer_moment_bound_instance : GenX.Meas feedbackWitness.input :=
  input_measurable feedbackWitness _ feedback_mixed

lemma linear_rank_free_rate_instance :
    feedbackWitness.gateCont (fun _ => 1) ∧ feedbackWitness.scalarCont (fun _ => 2) ∧
      HCont 2 witnessTest (feedbackWitness.law 3) (fun l => feedbackWitness.star 3 l) := by
  have h := pl_program_hcont feedbackWitness 0 (feedback_gatePL 0) (feedback_scalarPL 0)
  have hm := frozen_stats feedbackWitness le_rfl (frozen_poly feedbackWitness _ feedback_mixed)
  have hPL : LocalPL 1 witnessTest (fun l => feedbackWitness.star 3 l) := by
    change LocalPL 1 (fun w : Row 3 × Row (count 1 feedbackWitness.stage 3) => w.1 2)
      (fun l => feedbackWitness.star 3 l)
    simpa [eg] using
      localPL_add_eg (k := 3) (p := 1) 0 2 (fun l => feedbackWitness.star 3 l) false
  refine ⟨h.1, ?_, local_pl_hcont hm.moments hPL⟩
  intro l hl
  have he : l = 0 := by omega
  subst l
  have hs := h.2 0 (by decide)
  change HCont 1 (fun w : Row 1 × Row 0 => eg w.1 0) _ _ at hs
  exact hs.mono_degree (by decide)

lemma all_degree_reduction_instance :
    (∃ p, feedbackWitness.gateCont p) ∧ ∃ p, feedbackWitness.scalarCont p :=
  ⟨⟨_, linear_rank_free_rate_instance.1⟩, ⟨_, linear_rank_free_rate_instance.2.1⟩⟩

/-- A genuinely quadratic moment, outside degree-zero joint PL. -/
def quadraticMomentWitness : Program 1 3 1 :=
  { feedbackWitness with scalar := fun _ => .inl fun (u, _) => (eg u 0) ^ 2 }

lemma local_joint_pl_degree_one_instance :
    quadraticMomentWitness.gatePL 1 ∧ quadraticMomentWitness.scalarPL 1 ∧
      ¬ quadraticMomentWitness.scalarPL 0 := by
  have hg : quadraticMomentWitness.gatePL 1 := by
    intro k hk
    interval_cases k
    · exact localPL_const 1 _
    · simpa [quadraticMomentWitness, feedbackWitness] using
        localPL_add_eg (k := 1) (p := 1) 1 0 (fun l => quadraticMomentWitness.star 1 l) true
    · simpa [quadraticMomentWitness, feedbackWitness] using
        localPL_add_eg (k := 2) (p := 1) 0 1 (fun l => quadraticMomentWitness.star 2 l) false
  refine ⟨hg, ?_, ?_⟩
  · intro l hl
    have hl₀ : l = 0 := by omega
    subst l
    exact localPL_sq_eg 0 _
  · intro h
    have hg' := h 0 (by decide)
    change LocalPL 0 (fun w : Row 1 × Row 0 => (eg w.1 0) ^ 2)
      (fun l => quadraticMomentWitness.star 1 l) at hg'
    obtain ⟨_, ρ, hρ, C, hC, hg⟩ := hg'
    let a : Row 0 := fun l => quadraticMomentWitness.star 1 l
    let u : Row 1 := fun _ => 3 * C + 1
    have h₀ : ‖a - a‖ ≤ ρ := by rw [sub_self, norm_zero]; exact hρ.le
    have hh := hg u 0 a a h₀ h₀
    have hx : 0 < 3 * C + 1 := by positivity
    have he : ‖u‖ = 3 * C + 1 := by simp [u, pi_norm_const', abs_of_pos hx]
    simp only [eg, dite_eq_left (show (0 : ℕ) < 1 by decide), u, Pi.zero_apply, zero_pow (by decide : 2 ≠ 0),
      sub_zero, abs_of_nonneg (sq_nonneg (3 * C + 1)), sub_self, norm_zero, pow_zero, add_zero] at hh
    change (3 * C + 1) ^ 2 ≤ C * ‖u‖ * (1 + 1 + 1) at hh
    rw [he] at hh
    nlinarith only [hh, hC]

lemma local_joint_pl_rate_instance :
    feedbackWitness.gatePL 0 ∧ feedbackWitness.scalarPL 0 := by
  exact ⟨feedback_gatePL 0, feedback_scalarPL 0⟩

lemma local_joint_lip_rate_instance :
    feedbackWitness.gatePL 0 ∧ (∃ p, feedbackWitness.scalarCont p) :=
  ⟨local_joint_pl_rate_instance.1, ⟨_, linear_rank_free_rate_instance.2.1⟩⟩

lemma exact_opposite_rate_instance :
    feedbackWitness.Mixed Set.univ ∧ feedbackWitness.exactOpposite Set.univ ∧
      Admissible Set.univ 1 witnessTest (feedbackWitness.law 3) (fun l => feedbackWitness.star 3 l) ∧
      feedbackWitness.pivot 1 = 0 ∧ feedbackWitness.exactInput 1 := by
  let P := feedbackWitness
  let φ := P.frozen 3
  let ν := P.law 1
  let c := cls P.mat P.tr
  let d := 1 + eg (fun l : Fin (count 1 P.stage 1) => P.star 1 l) 0
  have hφ0 : φ 0 = fun _ => 1 := by
    rw [show φ = P.frozen 3 by rfl, P.frozen_gate_eq 3 0 (by decide)]
    rfl
  have hφ1 : φ 1 = fun _ => d := by
    rw [show φ = P.frozen 3 by rfl, P.frozen_gate_eq 3 1 (by decide)]
    rfl
  have hm := P.frozen_measurable_of_mixed feedback_mixed (k := 3) le_rfl
  have hν : ν = Measurable.limLaw P.mat P.tr 1 φ 1 1 :=
    (P.law_frozen_prefix (show 1 ≤ 3 by decide)).symm
  haveI : IsProbabilityMeasure ν := hν.symm ▸ Measurable.isProbabilityMeasure_limLaw (mat := P.mat) (tr := P.tr)
    (σ := 1) (θ := 1) hm 1
  let Γ := Measurable.popGram 1 φ ν
  have h00 : Γ 0 0 = 1 := by
    simp only [Γ, Measurable.popGram, inp, dite_eq_left (show (0 : ℕ) ≤ 1 by decide), hφ0, Pi.one_apply, one_mul]
    simp
  have h10 : Γ 1 0 = d := by
    simp only [Γ, Measurable.popGram, inp, dite_eq_left le_rfl,
      dite_eq_left (show (0 : ℕ) ≤ 1 by decide), hφ0, hφ1, one_mul, mul_one]
    simp
  have h11 : Γ 1 1 = d ^ 2 := by simp [Γ, Measurable.popGram, inp, hφ1, sq]
  have hL00 : cholRec c Γ 0 0 = 1 := by simp [cholRec_diag, h00]
  have hL10 : cholRec c Γ 1 0 = d := by
    rw [cholRec_lt_same c Γ (by decide : 0 < 1) (by decide : c 0 = c 1), hL00, h10]
    simp
  have hL11 : cholRec c Γ 1 1 = 0 := by simp [cholRec_diag, h11, hL10, show c 0 = c 1 by decide]
  have hR : Measurable.retained P.mat P.tr 1 φ ν (c 1) = {0} := by
    ext a
    rw [Measurable.mem_retained_iff, Finset.mem_singleton]
    constructor
    · exact fun ha => by omega
    · rintro rfl
      exact ⟨by decide, by decide, hL00.trans_ne one_ne_zero⟩
  have hp1 : P.pivot 1 = 0 := by
    have hpoly := frozen_poly P Set.univ feedback_mixed
    have hT := Measurable.polyClass (mat := P.mat) (tr := P.tr) (σ := 1) (θ := 1) hm
      (fun j => (hpoly j).2)
    change Measurable.qStar P.mat P.tr 1 φ ν = 0
    rw [hν, Measurable.qStar_eq_cholRec_sq (hT.memLp_inp hm), ← hν]
    change cholRec c Γ 1 1 ^ 2 = 0
    rw [hL11]
    norm_num
  have hp0 : P.pivot 0 = 1 := by
    have hz : Measurable.retained P.mat P.tr 1 φ (P.law 0) (c 0) = ∅ := by
      apply Finset.eq_empty_iff_forall_notMem.2
      intro j hj
      exact (Nat.not_lt_zero j) (Measurable.mem_retained_iff.1 hj).1
    change Measurable.qStar P.mat P.tr 1 φ (P.law 0) = 1
    have hr (u : Row 0) : Measurable.resStar P.mat P.tr 1 φ (P.law 0) u = 1 := by
      unfold Measurable.resStar
      rw [show Measurable.retained P.mat P.tr 1 φ (P.law 0) (cls P.mat P.tr 0) = ∅ from hz]
      simp [inp, hφ0]
    unfold Measurable.qStar
    simp_rw [hr]
    simp [Program.law, Measurable.limLaw]
  have he : P.exactInput 1 := by
    refine ⟨1, zero_lt_one, fun _ a => 1 + eg a 0, fun _ => measurable_const.add (Measurable.measurable_eg _ _), ?_⟩
    intro u a _
    change P.φ 1 (u, a) = ∑ j ∈ Measurable.retained P.mat P.tr 1 φ ν (c 1),
      (1 + eg a 0) * P.φ j (read u j, read a (count 1 P.stage j))
    rw [hR, sum_singleton]
    change 1 + eg a 0 = (1 + eg a 0) * 1
    ring
  refine ⟨feedback_mixed, ?_, all_degree_admissible Nat.one_pos linear_rank_free_rate_instance.2.2, hp1, he⟩
  intro k hk _ t ht
  have hk₂ : k = 2 := by
    by_contra hh
    have ht₂ : t ≠ 2 := by have := ht.1; omega
    have hh' := ((GenX.cls_eq_opp_iff P.mat P.tr).1 ht.2).2
    exact hh' (by simp [P, feedbackWitness, hh, ht₂])
  subst k
  have ht' := ht.1
  interval_cases t
  · refine ⟨⟨1, zero_lt_one, 1, zero_le_one, 0, ?_⟩, Or.inl (by rw [hp0]; norm_num)⟩
    intro u a _
    change |(1 : ℝ)| ≤ 1 * (1 + ‖mask Set.univ u‖) ^ 0
    norm_num
  · refine ⟨?_, Or.inr he⟩
    let θ : Row (count 1 P.stage 1) := fun l => P.star 1 l
    refine ⟨1, zero_lt_one, |eg θ 0| + 2, by positivity, 0, fun u a ha => ?_⟩
    have hA := (abs_eg_sub_le_norm a θ 0).trans ha
    have hb := abs_add_le (eg a 0 - eg θ 0) (eg θ 0)
    rw [sub_add_cancel] at hb
    have hc := abs_add_le 1 (eg a 0)
    rw [abs_one] at hc
    change |1 + eg a 0| ≤ (|eg θ 0| + 2) * (1 + ‖mask Set.univ u‖) ^ 0
    simp only [pow_zero, mul_one]
    linarith only [hc, hb, hA]

end TensorEngine.Programs.RankFree
