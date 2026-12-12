import Mathlib.MeasureTheory.Measure.LevyConvergence
import Mathlib.MeasureTheory.Measure.TightNormed
import TensorEngine.Proofs.Programs.Univ.Markov
import TensorEngine.Proofs.BorelFeedback.Envelope

open MeasureTheory Filter Topology Finset
open scoped ENNReal BoundedContinuousFunction Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

section Weak

variable {X : Type} [NormedAddCommGroup X] [MeasurableSpace X] [BorelSpace X]
    [ProperSpace X] [PolishSpace X]

/-- Compactly supported product tests give both tightness and point separation. -/
private lemma weak_of_bumps {μ : ℕ → ProbabilityMeasure X} {ν : ProbabilityMeasure X}
    (S : Set (X →ᵇ ℝ)) (h1 : 1 ∈ S) (hmul : ∀ F ∈ S, ∀ G ∈ S, F*G ∈ S)
    (hb : ∀ (a : X) (R : ℝ), 0 < R → ∃ F ∈ S,
      (∀ x, |F x| ≤ 1) ∧ (∀ x, R < ‖x-a‖ → F x = 0) ∧
      (∀ x, ‖x-a‖+1 ≤ R → F x = 1) ∧ 0 < F a)
    (h : ∀ G ∈ S, Tendsto (fun j => ∫ x, G x ∂(μ j : Measure X)) atTop
      (𝓝 (∫ x, G x ∂(ν : Measure X)))) :
    Tendsto μ atTop (𝓝 ν) := by
  choose F hF hB hzero hone hpos using hb
  let G (R : ℝ) := if hr : 0 < R then F 0 R hr else 1
  have hG (R : ℝ) : G R ∈ S := by unfold G; split; exact hF _ _ _; exact h1
  have hgb (R : ℝ) (x : X) : |G R x| ≤ 1 := by
    unfold G
    split
    · exact hB _ _ _ _
    · simp
  have hl : Tendsto (fun R : ℝ => ∫ x, G R x ∂(ν : Measure X)) atTop (𝓝 1) := by
    have ht := tendsto_integral_filter_of_dominated_convergence (μ := (ν : Measure X)) (l := atTop)
      (F := fun R x => G R x) (f := fun _ => 1) (fun _ => 1)
      (Eventually.of_forall fun R => (G R).continuous.aestronglyMeasurable)
      (Eventually.of_forall fun R => ae_of_all _ fun x => by rw [Real.norm_eq_abs]; exact hgb R x)
      (integrable_const 1) (ae_of_all _ fun x => tendsto_const_nhds.congr'
        (((eventually_gt_atTop 0).and (eventually_ge_atTop (‖x-0‖+1))).mono fun R hr => by
          simp only [G,dif_pos hr.1,hone _ _ hr.1 x hr.2]))
    simpa using ht
  have htight : IsTightMeasureSet {(μ j : Measure X) | j} := by
    have hu : Tendsto (fun R : ℝ => ENNReal.ofReal
        (1 - (∫ x, G R x ∂(ν : Measure X)) + R⁻¹)) atTop (𝓝 0) := by
      simpa using ENNReal.tendsto_ofReal ((hl.const_sub 1).add tendsto_inv_atTop_zero)
    refine isTightMeasureSet_range_of_tendsto_limsup_measure_norm_gt
      (μ := fun j => (μ j : Measure X)) ?_
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hu
      (Eventually.of_forall fun _ => zero_le) ((eventually_gt_atTop 0).mono fun R hR => ?_)
    refine limsup_le_of_le (by isBoundedDefault) ?_
    filter_upwards [((h _ (hG R)).const_sub 1).eventually
      (gt_mem_nhds (lt_add_of_pos_right _ (inv_pos.mpr hR)))] with j hj
    have hi := (integrable_const (μ := (μ j : Measure X)) (1 : ℝ)).sub ((G R).integrable _)
    refine le_trans (measure_mono ?_) ((Programs.Univ.meas_ge_le_ofReal_integral hi
      (fun x => sub_nonneg.2 (le_of_abs_le (hgb R x))) one_pos).trans (ENNReal.ofReal_le_ofReal ?_))
    · intro x hx
      change 1 ≤ 1 - G R x
      simp only [G,dif_pos hR,hzero 0 R hR x (by simpa using hx),sub_zero,le_refl]
    · simpa only [Pi.sub_apply,integral_sub (integrable_const (1 : ℝ)) ((G R).integrable _),
        integral_const,probReal_univ,one_smul,div_one] using hj.le
  have hsep : ((StarAlgebra.adjoin ℝ S).map
      (BoundedContinuousFunction.toContinuousMapStarₐ ℝ)).SeparatesPoints := fun x y hxy => by
    have hp := norm_pos_iff.mpr (sub_ne_zero.mpr (Ne.symm hxy))
    have hr := half_pos hp
    refine ⟨_, ⟨_, StarSubalgebra.mem_map.2
      ⟨F x _ hr,StarAlgebra.subset_adjoin ℝ _ (hF x _ hr),rfl⟩,rfl⟩,?_⟩
    change F x _ hr x ≠ F x _ hr y
    rw [hzero _ _ _ _ (half_lt_self hp)]
    exact (hpos _ _ _).ne'
  refine ProbabilityMeasure.tendsto_of_tight_of_separatesPoints ℝ htight hsep ?_
  have hspan (G : X →ᵇ ℝ) (hG : G ∈ StarAlgebra.adjoin ℝ S) : G ∈ Submodule.span ℝ S := by
    induction hG using StarAlgebra.adjoin_induction with
    | mem x hx => exact Submodule.subset_span hx
    | algebraMap a =>
      rw [Algebra.algebraMap_eq_smul_one]
      exact Submodule.smul_mem _ a (Submodule.subset_span h1)
    | add x y _ _ hx hy => exact Submodule.add_mem _ hx hy
    | mul x y _ _ hx hy =>
      have hxy := Submodule.mul_mem_mul hx hy
      rw [Submodule.span_mul_span] at hxy
      exact Submodule.span_mono (by rintro _ ⟨a,ha,b,hb,rfl⟩; exact hmul a ha b hb) hxy
    | star x _ hx =>
      have he : star x = x := by ext z; simp
      rwa [he]
  intro G hG
  replace hG := hspan G hG
  induction hG using Submodule.span_induction with
  | mem x hx => exact h x hx
  | zero => simp
  | add x y _ _ hx hy =>
    simp only [BoundedContinuousFunction.coe_add,Pi.add_apply]
    simp_rw [integral_add (x.integrable _) (y.integrable _)]
    exact hx.add hy
  | smul a x _ hx =>
    simp only [BoundedContinuousFunction.coe_smul,smul_eq_mul,integral_const_mul]
    exact hx.const_mul a

end Weak

variable {C : Type} [Fintype C] {K L : ℕ} {d : C → ℕ}

abbrev RowTuple (d : C → ℕ) (K L : ℕ) := (∀ b, Fin (d b) → Row K) × Row L

def tupleTests (d : C → ℕ) (K L : ℕ) : Set (RowTuple d K L →ᵇ ℝ) :=
  {G | ∃ (g₀ : Row L → ℝ) (g : ∀ b, Fin (d b) → Row K → ℝ),
    Continuous g₀ ∧ (∀ x, |g₀ x| ≤ 1) ∧ (∀ b i, Continuous (g b i)) ∧ (∀ b i x, |g b i x| ≤ 1) ∧
    ∀ x, G x = g₀ x.2 * ∏ b, ∏ i, g b i (x.1 b i)}

private def tent {k : ℕ} (R : ℝ) (a x : Row k) : ℝ := min 1 (max 0 (R - ‖x-a‖))

private lemma tent_bound {k : ℕ} (R : ℝ) (a x : Row k) : |tent R a x| ≤ 1 := by
  rw [abs_of_nonneg (le_min zero_le_one (le_max_left _ _))]
  exact min_le_left _ _

/-- Test the joint tuple law with bounded products, including empty classes. -/
lemma weak_of_tuple_tests {μ : ℕ → ProbabilityMeasure (RowTuple d K L)}
    {ν : ProbabilityMeasure (RowTuple d K L)}
    (h : ∀ G ∈ tupleTests d K L, Tendsto (fun j => ∫ x, G x ∂(μ j : Measure _)) atTop
      (𝓝 (∫ x, G x ∂(ν : Measure _)))) : Tendsto μ atTop (𝓝 ν) := by
  refine weak_of_bumps _ ?_ ?_ ?_ h
  · exact ⟨fun _ => 1,fun _ _ _ => 1,continuous_const,fun _ => by simp,
      fun _ _ => continuous_const,fun _ _ _ => by simp,fun _ => by simp⟩
  · rintro F ⟨f₀,f,hf₀,hb₀,hf,hb,hF⟩ G ⟨g₀,g,hg₀,hc₀,hg,hc,hG⟩
    refine ⟨fun x => f₀ x * g₀ x,fun b i x => f b i x * g b i x,hf₀.mul hg₀,?_,
      fun b i => (hf b i).mul (hg b i),?_,?_⟩
    · intro x
      rw [abs_mul]
      exact mul_le_one₀ (hb₀ x) (abs_nonneg _) (hc₀ x)
    · intro b i x
      rw [abs_mul]
      exact mul_le_one₀ (hb b i x) (abs_nonneg _) (hc b i x)
    · intro x
      simp only [BoundedContinuousFunction.coe_mul,Pi.mul_apply,hF,hG,prod_mul_distrib]
      ring
  intro a R hR
  let F (x : RowTuple d K L) := tent R a.2 x.2 * ∏ b, ∏ i, tent R (a.1 b i) (x.1 b i)
  have hc : Continuous F := by unfold F tent; fun_prop
  have hb (x : RowTuple d K L) : |F x| ≤ 1 := by
    simp only [F,abs_mul,Finset.abs_prod]
    refine mul_le_one₀ (tent_bound _ _ _) (by positivity) ?_
    calc
      _ ≤ ∏ _b : C, (1 : ℝ) := prod_le_prod₀ (fun _ _ => by positivity) (fun b _ => by
        exact (prod_le_prod₀ (fun _ _ => abs_nonneg _) (fun i _ =>
          tent_bound R (a.1 b i) (x.1 b i))).trans_eq (by simp))
      _ = 1 := by simp
  refine ⟨BoundedContinuousFunction.ofNormedAddCommGroup F hc 1
    (fun x => by rw [Real.norm_eq_abs]; exact hb x),
    ⟨tent R a.2,fun b i => tent R (a.1 b i),by unfold tent; fun_prop,tent_bound _ _,
      fun b i => by unfold tent; fun_prop,fun b i => tent_bound _ _,fun _ => rfl⟩,hb,?_,?_,?_⟩
  · intro x hx
    change F x = 0
    have hz {k : ℕ} {u w : Row k} (h : R < ‖w-u‖) : tent R u w = 0 := by
      simp [tent,max_eq_left (sub_nonpos.2 h.le)]
    rw [Prod.norm_def,lt_max_iff] at hx
    rcases hx with hx | hx
    · have hnot := mt (pi_norm_le_iff_of_nonneg hR.le).2 hx.not_ge
      obtain ⟨b,hb⟩ := not_forall.mp hnot
      obtain ⟨i,hi⟩ := not_forall.mp (mt (pi_norm_le_iff_of_nonneg hR.le).2 hb)
      exact mul_eq_zero_of_right _ (prod_eq_zero (mem_univ b)
        (prod_eq_zero (mem_univ i) (hz (lt_of_not_ge hi))))
    · exact mul_eq_zero_of_left (hz hx) _
  · intro x hx
    change F x = 1
    have ho {k : ℕ} {u w : Row k} (h : ‖w-u‖ ≤ ‖x-a‖) : tent R u w = 1 :=
      min_eq_left ((show 1 ≤ R-‖w-u‖ by linarith).trans (le_max_right _ _))
    unfold F
    rw [ho (norm_snd_le (x-a)),one_mul]
    exact prod_eq_one fun b _ => prod_eq_one fun i _ =>
      ho ((norm_le_pi_norm ((x-a).1 b) i).trans ((norm_le_pi_norm (x-a).1 b).trans (norm_fst_le (x-a))))
  · change 0 < F a
    have hp {k : ℕ} (u : Row k) : 0 < tent R u u := by simp [tent,hR]
    exact mul_pos (hp _) (prod_pos fun _ _ => prod_pos fun _ _ => hp _)

end TensorEngine.BorelFeedback.VarDim
