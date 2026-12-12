-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Embedding
import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalLip
import TensorEngine.Proofs.RankFree.MixedWitness
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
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

lemma answer_moment_bound_instance :
    GenX.Meas feedbackWitness.input ∧ (∫ u, (u 0) ^ 2 ∂feedbackWitness.law 3) = 1 := by
  refine ⟨input_measurable feedbackWitness _ feedback_mixed, ?_⟩
  let u (v : Row 1) := (v 0) ^ 2
  have hu : Measurable u := (measurable_pi_apply (0 : Fin 1)).pow_const 2
  have hmeas := feedbackWitness.frozen_measurable_of_mixed feedback_mixed (k := 3) le_rfl
  have hmarg := feedbackWitness.law_map_prefix_of_mixed feedback_mixed
    (j := 1) (k := 3) (by decide) le_rfl
  have he := integral_map (GenX.measurable_restrRow (show 1 ≤ 3 by decide)).aemeasurable
    (μ := feedbackWitness.law 3) (f := u) (by simpa only [hmarg] using hu.aestronglyMeasurable)
  change (∫ v, u (GenX.restrRow (show 1 ≤ 3 by decide) v) ∂feedbackWitness.law 3) = 1
  rw [← he, hmarg, ← feedbackWitness.law_frozen_prefix (show 1 ≤ 3 by decide)]
  have hφ : feedbackWitness.frozen 3 0 = fun _ => 1 := by
    rw [feedbackWitness.frozen_gate_eq 3 0 (by decide)]
    rfl
  rw [Measurable.integral_limLaw_one hmeas (by simp [hφ]) hu]
  simp [u, integral_sq_gaussianReal_zero]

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

/-- The counterexample's input that actually uses its mean in the second MatMul. -/
def inexactWitness : Program 1 3 1 :=
  { feedbackWitness with
    φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then 1 + eg θ 0 * eg u 0 else eg u 1 }

private lemma inexact_mixed : inexactWitness.Mixed Set.univ := by
  have hg : inexactWitness.gatePL 1 := by
    intro k hk
    interval_cases k
    · exact localPL_const 1 _
    · exact localPL_mul_eg 1 0 0 _
    · simpa [inexactWitness, feedbackWitness] using
        localPL_add_eg (k := 2) (p := 1) 0 1 (fun l => inexactWitness.star 2 l) false
  have hs : inexactWitness.scalarPL 1 := by
    intro l hl
    have e : l = 0 := by omega
    subst l
    simpa [inexactWitness, feedbackWitness] using
      localPL_add_eg (k := 1) (p := 1) 0 0 (fun l : Fin 0 => inexactWitness.star 1 l) false
  have hc := pl_program_hcont inexactWitness 1 hg hs
  exact all_degree_program_mixed inexactWitness ⟨_, hc.1⟩ ⟨_, hc.2⟩

private lemma inexact_dirFlat_zero : inexactWitness.dirFlat 0 := by
  intro r hr
  refine ⟨1, Rate.FastRate.mono (fun n hn => ?_) Rate.FastRate.zero⟩
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  have hEmpty : {W : Draw 1 n | 1 < StableDeg.mom (2 * r)
      (gsDir (cls inexactWitness.mat inexactWitness.tr)
        (GenX.xin inexactWitness.input (inexactWitness.rows 3 n W)) 0)} = ∅ := by
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro W hW
    let x := GenX.xin inexactWitness.input (inexactWitness.rows 3 n W)
    let c := cls inexactWitness.mat inexactWitness.tr
    have hx : x 0 = fun _ => 1 := by
      funext i
      rfl
    have he : gsRes c x 0 = fun _ => 1 := by simp [gsRes, hx]
    have hg : gsNrm c x 0 = 1 := by simp [gsNrm, he, ip, nsmul_eq_mul, hn']
    have hd : gsDir c x 0 = fun _ => 1 := by simp [gsDir_eq, he, hg]
    change 1 < StableDeg.mom (2 * r) (gsDir c x 0) at hW
    rw [hd] at hW
    simp [StableDeg.mom, nsmul_eq_mul, hn'] at hW
  rw [hEmpty, measure_empty]

/-- The erratum's three-use program satisfies all five requirements of clause (iv). -/
lemma single_pivot_instance :
    inexactWitness.Mixed Set.univ ∧ inexactWitness.SinglePivot Set.univ 1 2 := by
  refine ⟨inexact_mixed, ⟨?_, ?_, ?_, Set.mem_univ _, ?_, ?_, ?_, ?_⟩⟩
  · exact ⟨by decide, by decide⟩
  · intro j hj _
    have he : j = 0 := by omega
    exact he ▸ inexact_dirFlat_zero
  · intro j hj hj'
    omega
  · let c : Row (count 1 inexactWitness.stage 1) := fun l => inexactWitness.star 1 l
    let A : ℝ := |eg c 0| + 2
    refine ⟨1, zero_lt_one, A, by dsimp [A]; positivity, 1, fun u a ha => ?_⟩
    have h₁ := (abs_eg_sub_le_norm a c 0).trans ha
    have h₂ := abs_add_le (eg a 0 - eg c 0) (eg c 0)
    rw [sub_add_cancel] at h₂
    have h₃ : |eg a 0| ≤ A := by dsimp [A]; linarith only [h₁, h₂]
    have he : mask Set.univ u = u := by funext j; simp [mask]
    rw [he, pow_one]
    change |1 + eg a 0 * eg u 0| ≤ A * (1 + ‖u‖)
    have hh := abs_add_le (1 : ℝ) (eg a 0 * eg u 0)
    rw [abs_one, abs_mul] at hh
    have hm := mul_le_mul h₃ (abs_eg_le_norm u 0) (abs_nonneg _) (show 0 ≤ A by dsimp [A]; positivity)
    have hA : 1 ≤ A := by dsimp [A]; linarith [abs_nonneg (eg c 0)]
    linarith only [hh, hm, hA]
  · intro j hj hj'
    omega
  · intro j l hj hj' hEdge
    have he : j = 2 := by omega
    subst j
    obtain ⟨i, _, u, θ, v, hv⟩ := hEdge
    exact (hv rfl).elim
  · intro ht
    refine ⟨1, zero_lt_one, 1, zero_le_one, 0, ?_⟩
    intro u v θ _
    have hread (w : Row 2) : inexactWitness.φ 2 (w, θ) = w ⟨1, ht⟩ := by rfl
    simp only [hread, Function.update_self, pow_zero, one_mul]
    nlinarith [abs_nonneg (u ⟨1, ht⟩ - v)]

lemma inexact_witness_first_uses (k : ℕ) (hk : k < 2) :
    ∀ t, ¬ inexactWitness.opp t k := by
  intro t ht
  have ht₂ : t ≠ 2 := (ht.1.trans hk).ne
  have hk₂ : k ≠ 2 := hk.ne
  have htr := ((GenX.cls_eq_opp_iff inexactWitness.mat inexactWitness.tr).1 ht.2).2
  exact htr (by simp [inexactWitness, feedbackWitness, ht₂, hk₂])

lemma inexact_witness_test :
    Admissible Set.univ 1 (fun v : Row 3 × Row (count 1 inexactWitness.stage 3) => v.1 2) (inexactWitness.law 3) (fun l => inexactWitness.star 3 l) := by
  have hM := frozen_stats inexactWitness le_rfl (frozen_poly inexactWitness _ inexact_mixed)
  have hP : LocalPL 0 (fun v : Row 3 × Row (count 1 inexactWitness.stage 3) => v.1 2)
      (fun l => inexactWitness.star 3 l) := by
    simpa [eg] using
      localPL_add_eg (k := 3) (p := 0) 0 2 (fun l => inexactWitness.star 3 l) false
  exact all_degree_admissible Nat.one_pos (local_pl_hcont hM.moments hP)

lemma mixed_growth_rate_instance :
    inexactWitness.Mixed Set.univ ∧ (∀ k < 3, k ∈ (Set.univ : Set ℕ) → inexactWitness.admits Set.univ k) ∧
      Admissible Set.univ 1 (fun v : Row 3 × Row (count 1 inexactWitness.stage 3) => v.1 2) (inexactWitness.law 3) (fun l => inexactWitness.star 3 l) := by
  refine ⟨single_pivot_instance.1, ?_, ?_⟩
  · intro k hk _
    by_cases h : k = 2
    · subst k
      exact Or.inr (Or.inr (Or.inr ⟨1, single_pivot_instance.2⟩))
    · exact Or.inl (inexact_witness_first_uses k (by omega))
  · exact inexact_witness_test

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
