import TensorEngine.Proofs.BorelFeedback.VarDim.ClassPermutations
import TensorEngine.Proofs.BorelFeedback.VarDim.ModeState
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open Set Filter Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {c : C} {f : Row K × Row L → ℝ}

lemma measurable_observed_test (hB : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (n : PosProfile C) (i : Fin (Width n)) :
    Measurable (fun W => f (Program.observe P v c n W i)) := by
  have hRun := measurable_window_run (v := v) hB le_rfl n
  have hPar := (measurable_window_scalars hB n (Width n) K).comp hRun
  exact hm.comp (((measurable_pi_apply i).comp hRun).prodMk hPar)

lemma measurable_active_average (hB : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (n : PosProfile C) : Measurable (P.average v n c f) :=
  measurable_winAvg (n.1 c) (F := fun W i => f (Program.observe P v c n W i))
    (measurable_observed_test hB hm n)

lemma bounded_active_average {B : ℝ} (h : ∀ x, |f x| ≤ B) (n : PosProfile C) (W : Draw M n) :
    |P.average v n c f W| ≤ B := by
  let X (i : Fin (Width n)) := f (Program.observe P v c n W i)
  refine (abs_winAvg_le (n.1 c) X).trans ((winAvg_mono _ (h := fun _ => B) fun _ _ => h _).trans_eq ?_)
  exact winAvg_const (n.2 c) (le_outerWidth n.1 c) B

lemma bounded_class_center {B : ℝ} (hB : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (h : ∀ x, |f x| ≤ B) : |P.realLimit p c f| ≤ B := by
  let ν := (P.pop p K).law
  let G (u : Row K) := f (P.mask c u, (P.pop p K).θ)
  letI : IsProbabilityMeasure ν := population_probability hB le_rfl
  have hmG : Measurable G := hm.comp (measurable_id.prodMk measurable_const)
  have hGi : Integrable G ν := (integrable_const B).mono' hmG.aestronglyMeasurable
    (ae_of_all ν fun u => by simpa only [Real.norm_eq_abs] using h (P.mask c u, (P.pop p K).θ))
  change |∫ u, G u ∂ν| ≤ B
  refine abs_integral_le_integral_abs.trans ((integral_mono hGi.abs (integrable_const B) (fun _ => h _)).trans_eq ?_)
  simp

/-- Two active rows within the observable's class have exactly the same test expectation. -/
lemma integral_active_row_eq (hB : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (n : PosProfile C) (i j : Fin (n.1 c)) :
    (∫ W, f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) i))
        ∂matsLaw M (Width n)) =
      ∫ W, f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) j))
        ∂matsLaw M (Width n) := by
  classical
  let π : ∀ b : C, Equiv.Perm (Fin (n.1 b)) := Function.update (β := fun b => Equiv.Perm (Fin (n.1 b))) (fun b : C => Equiv.refl (Fin (n.1 b))) c (Equiv.swap i j)
  have hπ : π c i = j := by simp [π]
  let e (W : Draw M n) := W ∘ permuteDrawEquiv P n π
  let F (W : Draw M n) := f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) i))
  have he := permuteDraw_law P n π
  have hF : Measurable F := measurable_observed_test hB hm n _
  have hObs (W : Draw M n) :
      F (e W) = f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) j)) := by
    unfold e F Program.observe Program.parameters
    rw [run_permuteDraw,mask_permuteRows,padPerm_apply_active,hπ,scalars_permuteRows]
  have hLaw := MeasureTheory.integral_map (μ := matsLaw M (Width n)) he.measurable.aemeasurable hF.aestronglyMeasurable
  rw [he.map_eq] at hLaw
  change (∫ W, F W ∂matsLaw M (Width n)) = ∫ W, F (e W) ∂matsLaw M (Width n) at hLaw
  simp_rw [hObs] at hLaw
  exact hLaw

/-- The expectation of an integrable window average equals the expectation of any active row. -/
lemma integral_active_average_eq_row_integrable (hB : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (n : PosProfile C) (i : Fin (n.1 c))
    (hI : ∀ j : Fin (n.1 c), Integrable
      (fun W => f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) j))) (matsLaw M (Width n))) :
    (∫ W, P.average v n c f W ∂matsLaw M (Width n)) =
      ∫ W, f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) i))
        ∂matsLaw M (Width n) := by
  let F (j : Fin (n.1 c)) (W : Draw M n) :=
    f (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) j))
  have hFi (j : Fin (n.1 c)) : Integrable (F j) (matsLaw M (Width n)) := hI j
  have hAvg (W : Draw M n) : P.average v n c f W = (n.1 c : ℝ)⁻¹ * ∑ j, F j W := by
    exact winAvg_eq (le_outerWidth n.1 c) (fun i => f (Program.observe P v c n W i))
  let μ := matsLaw M (Width n)
  change (∫ W, P.average v n c f W ∂μ) = ∫ W, F i W ∂μ
  simp_rw [hAvg]
  rw [integral_const_mul, integral_finsetSum _ (fun j _ => hFi j)]
  have hF (j : Fin (n.1 c)) : (∫ W, F j W ∂μ) = ∫ W, F i W ∂μ :=
    integral_active_row_eq hB hm n j i
  have hSum : (∑ j, ∫ W, F j W ∂μ) = ∑ _j : Fin (n.1 c), ∫ W, F i W ∂μ :=
    Finset.sum_congr rfl fun j _ => hF j
  erw [hSum]
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    ← mul_assoc,inv_mul_cancel₀ (Nat.cast_ne_zero.2 (n.2 c).ne'),one_mul]

/-- The first absolute moment controls each active row mean and every conditional mean. -/
lemma marginal_modes_of_moments {ι : Type*} (F : Filter ι)
    (n : ι → PosProfile C) (p : ι → Scales)
    (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (hRowInt : ∀ j, ∀ i : Fin ((n j).1 c), Integrable
      (fun W => f (Program.observe P v c (n j) W (Fin.castLE (le_outerWidth (n j).1 c) i)))
      (matsLaw M (Width (n j))))
    (hInt : ∀ j, Integrable (P.average v (n j) c f) (matsLaw M (Width (n j))))
    (hP : ∀ r : ℝ, 1 ≤ r →
      (∀ᶠ j in F, Integrable (fun W => |P.average v (n j) c f W - P.realLimit (p j) c f| ^ r)
        (matsLaw M (Width (n j)))) ∧ Tendsto (fun j => ∫ W,
      |P.average v (n j) c f W - P.realLimit (p j) c f| ^ r ∂matsLaw M (Width (n j))) F (𝓝 0)) :
    MarginalModes P v c f F n p := by
  let μ (j : ι) := matsLaw M (Width (n j))
  let Z (j : ι) (W : Draw M (n j)) := P.average v (n j) c f W-P.realLimit (p j) c f
  letI (j : ι) : IsProbabilityMeasure (μ j) := inferInstanceAs (IsProbabilityMeasure
    (matsLaw M (Width (n j))))
  have hL : Tendsto (fun j => ∫ W, |Z j W| ∂μ j) F (𝓝 0) := by
    simpa only [Real.rpow_one] using (hP 1 le_rfl).2
  refine ⟨hP,fun j i hi => hRowInt j ⟨i.val,hi⟩,?_,?_⟩
  · intro ε hε
    filter_upwards [(tendsto_order.1 hL).2 ε hε] with j hj i hi
    let k : Fin ((n j).1 c) := ⟨i.val,hi⟩
    have he : Fin.castLE (le_outerWidth (n j).1 c) k = i := Fin.ext rfl
    have hRow := integral_active_average_eq_row_integrable (v := v) hp hm (n j) k
      (hRowInt j)
    rw [he] at hRow
    rw [← hRow]
    have hZeq : (∫ W, Z j W ∂μ j) =
        (∫ W, P.average v (n j) c f W ∂μ j)-P.realLimit (p j) c f := by
      unfold Z
      rw [integral_sub (hInt j) (integrable_const _)]
      simp [μ]
    rw [← hZeq]
    exact abs_integral_le_integral_abs.trans hj.le
  · intro M hM
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hL
      (fun j => integral_nonneg fun _ => abs_nonneg _) (fun j => ?_)
    have h' := condExp_sub (hInt j) (integrable_const (P.realLimit (p j) c f)) (M j)
    have hle : M j ≤ MeasurableSpace.pi := hM j
    have hc := condExp_const (μ := μ j) hle (P.realLimit (p j) c f)
    erw [hc] at h'
    calc
      _ = ∫ W, |(μ j)[Z j | M j] W| ∂μ j :=
        integral_congr_ae (h'.mono fun _ h => congrArg abs h.symm)
      _ ≤ _ := integral_abs_condExp_le _

end TensorEngine.BorelFeedback.VarDim
