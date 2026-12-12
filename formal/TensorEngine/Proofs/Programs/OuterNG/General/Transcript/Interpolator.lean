import Mathlib.Probability.Distributions.Gaussian.Fernique
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.EndpointComparison
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History

open MeasureTheory ProbabilityTheory Filter
open scoped Matrix
open scoped ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def mixEntry (ν : Measure ℝ) (θ : ℝ) : Measure ℝ :=
  (ν.prod (gaussianReal 0 1)).map fun z => Real.sin θ * z.1 + Real.cos θ * z.2

lemma std_mixEntry {ν : Measure ℝ} (hν : Univ.Std ν) (θ : ℝ) : Univ.Std (mixEntry ν θ) := by
  let γ := gaussianReal 0 1
  let a := Real.sin θ
  let b := Real.cos θ
  let F : ℝ × ℝ → ℝ := fun z => a*z.1+b*z.2
  have hνp : IsProbabilityMeasure ν := hν.prob
  have hγp : IsProbabilityMeasure γ := Univ.std_gaussian.prob
  have hf : Measurable F := (measurable_fst.const_mul a).add (measurable_snd.const_mul b)
  have hx : MemLp (id : ℝ → ℝ) 2 ν := (memLp_two_iff_integrable_sq aestronglyMeasurable_id).2 hν.int
  have hy : MemLp (id : ℝ → ℝ) 2 γ :=
    (memLp_two_iff_integrable_sq aestronglyMeasurable_id).2 Univ.std_gaussian.int
  have hxa : MemLp (fun x : ℝ => a*x) 2 ν := hx.const_smul a
  have hyb : MemLp (fun x : ℝ => b*x) 2 γ := hy.const_smul b
  have hLp : MemLp F 2 (ν.prod γ) :=
    (hxa.comp_fst γ).add (hyb.comp_snd ν)
  have hvar (μ : Measure ℝ) (hμ : Univ.Std μ) : variance (fun x : ℝ => x) μ = 1 := by
    rw [variance_eq_integral (show AEMeasurable (fun x : ℝ => x) μ from aemeasurable_id)]
    change (∫ x, (x - ∫ y, y ∂μ)^2 ∂μ) = 1
    rw [hμ.mean]
    simpa only [sub_zero] using hμ.var
  have hmean : ∫ z, F z ∂(ν.prod γ) = 0 := by
    change (∫ z : ℝ × ℝ, a*z.1+b*z.2 ∂(ν.prod γ)) = _
    rw [integral_add ((hxa.integrable (by norm_num : (1:ℝ≥0∞) ≤ 2)).comp_fst γ)
      ((hyb.integrable (by norm_num : (1:ℝ≥0∞) ≤ 2)).comp_snd ν),
      integral_fun_fst,integral_fun_snd,probReal_univ,probReal_univ,one_smul,one_smul,
      integral_const_mul,integral_const_mul,hν.mean,Univ.std_gaussian.mean,mul_zero,mul_zero,add_zero]
  have hf2 : Measurable fun x : ℝ => x^2 := measurable_id.pow_const 2
  change Univ.Std ((ν.prod γ).map F)
  refine ⟨(Measure.isProbabilityMeasure_map_iff hf.aemeasurable).2 inferInstance,
    (integrable_map_measure hf2.aestronglyMeasurable hf.aemeasurable).2 hLp.integrable_sq, ?_,?_⟩
  · change (∫ z, id z ∂(ν.prod γ).map F) = _
    rw [integral_map hf.aemeasurable aestronglyMeasurable_id]
    exact hmean
  · rw [integral_map hf.aemeasurable hf2.aestronglyMeasurable]
    have hV := variance_add_prod hxa hyb
    rw [variance_const_mul,variance_const_mul,hvar ν hν,hvar γ Univ.std_gaussian,mul_one,mul_one,
      Real.sin_sq_add_cos_sq] at hV
    change variance F (ν.prod γ) = 1 at hV
    rw [variance_eq_integral hf.aemeasurable,hmean] at hV
    simpa only [sub_zero] using hV

lemma moments_mixEntry (E : EntryLaws M) :
    ∃ m : ℕ → ℝ, ∀ n e θ, Univ.InClass m (mixEntry (E.law n e) θ) := by
  obtain ⟨m,hm⟩ := E.moments
  refine ⟨fun k => (2:ℝ)^k*(m k + (∫ x, |x|^k ∂gaussianReal 0 1)),fun n e θ => ?_⟩
  let ν := E.law n e
  let γ := gaussianReal (0:ℝ) 1
  let p := fun z : ℝ × ℝ => Real.sin θ * z.1 + Real.cos θ * z.2
  have hp : Measurable p := (measurable_fst.const_mul _).add (measurable_snd.const_mul _)
  have hstd := std_mixEntry (E.std n e) θ
  refine ⟨hstd.prob,hstd.mean,hstd.var.le,fun k => ?_⟩
  have hk : Integrable (fun x : ℝ => |x|^k) γ := Univ.subG_gaussian.integrable_abs_pow k
  have hφ : Measurable fun x : ℝ => |x|^k := measurable_id.abs.pow_const k
  have habs (z : ℝ × ℝ) : |p z|^k ≤ (2:ℝ)^k*(|z.1|^k+|z.2|^k) := by
    have hxy : |p z| ≤ 2 * max |z.1| |z.2| := by
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul,abs_mul]
      nlinarith [mul_le_mul_of_nonneg_right (Real.abs_sin_le_one θ) (abs_nonneg z.1),
        mul_le_mul_of_nonneg_right (Real.abs_cos_le_one θ) (abs_nonneg z.2),
        le_max_left |z.1| |z.2|, le_max_right |z.1| |z.2|]
    refine (pow_le_pow_left₀ (abs_nonneg _) hxy _).trans ?_
    rw [mul_pow]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rcases le_total |z.1| |z.2| with h | h
    · rw [max_eq_right h]
      exact le_add_of_nonneg_left (by positivity)
    · rw [max_eq_left h]
      exact le_add_of_nonneg_right (by positivity)
  have hI : Integrable (fun z : ℝ × ℝ => (2:ℝ)^k*(|z.1|^k+|z.2|^k)) (ν.prod γ) :=
    ((((hm n e).mom k).1.comp_fst γ).add (hk.comp_snd ν)).const_mul _
  have hIT := hI.mono' (hφ.comp hp).aestronglyMeasurable (ae_of_all _ fun z => by
    change ‖(|p z|^k)‖ ≤ _
    rw [Real.norm_of_nonneg (by positivity)]
    exact habs z)
  change Integrable _ ((ν.prod γ).map p) ∧ (∫ x, |x|^k ∂(ν.prod γ).map p) ≤ _
  refine ⟨(integrable_map_measure hφ.aestronglyMeasurable hp.aemeasurable).2 hIT,?_⟩
  rw [integral_map hp.aemeasurable hφ.aestronglyMeasurable]
  refine (integral_mono hIT hI habs).trans ?_
  rw [integral_const_mul,integral_add (((hm n e).mom k).1.comp_fst γ) (hk.comp_snd ν),
    integral_fun_fst (fun x : ℝ => |x|^k), integral_fun_snd (fun x : ℝ => |x|^k),
    probReal_univ,probReal_univ,one_smul,one_smul]
  exact mul_le_mul_of_nonneg_left (add_le_add ((hm n e).mom k).2 le_rfl) (by positivity)

/-- The angle may be chosen independently at each width. -/
def interpolated (E : EntryLaws M) (θ : ℕ → ℝ) : EntryLaws M where
  law n e := mixEntry (E.law n e) (θ n)
  std n e := std_mixEntry (E.std n e) (θ n)
  moments := by
    obtain ⟨m, hm⟩ := moments_mixEntry E
    exact ⟨m, fun n e => hm n e (θ n)⟩

abbrev MixDraw (M V n : ℕ) := PrimitiveDraw M V n × Entries M n

def mixLaw (E : EntryLaws M) (V n : ℕ) : Measure (MixDraw M V n) :=
  (drawLaw E V n).prod (matsLaw M n)

instance (E : EntryLaws M) (V n : ℕ) : IsProbabilityMeasure (mixLaw E V n) := by
  unfold mixLaw
  infer_instance

def mixDraw (θ : ℝ) (z : MixDraw M V n) : PrimitiveDraw M V n :=
  (z.1.1, Real.sin θ • z.1.2 + Real.cos θ • z.2)

lemma mixDraw_law (E : EntryLaws M) (θ : ℕ → ℝ) (V n : ℕ) :
    MeasurePreserving (mixDraw (θ n)) (mixLaw E V n) (drawLaw (interpolated E θ) V n) := by
  let μ := (Measure.pi fun _ : Fin n => stdPi V)
  let ν := Univ.prodLaw (E.law n)
  let γ := matsLaw M n
  let F := fun z : ℝ × ℝ => Real.sin (θ n)*z.1 + Real.cos (θ n)*z.2
  have hF : Measurable F := (measurable_fst.const_mul _).add (measurable_snd.const_mul _)
  let equiv := MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Idx M n)
  let P := Measure.pi fun e => (E.law n e).prod (gaussianReal 0 1)
  have hm : MeasurePreserving equiv P (ν.prod γ) :=
    measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Idx M n) (E.law n) (fun _ => gaussianReal 0 1)
  have hmap : MeasurePreserving (fun z : Idx M n → ℝ × ℝ => fun e => F (z e)) P
      (Univ.prodLaw ((interpolated E θ).law n)) := by
    refine ⟨measurable_pi_iff.2 fun e => hF.comp (measurable_pi_apply e),?_⟩
    exact Measure.pi_map_pi (fun e => hF.aemeasurable)
  let T : Entries M n × Entries M n → Entries M n := fun z e => F (z.1 e,z.2 e)
  have hT : MeasurePreserving T (ν.prod γ) (Univ.prodLaw ((interpolated E θ).law n)) :=
    hmap.comp (hm.symm equiv)
  have hProd : MeasurePreserving (Prod.map id T) (μ.prod (ν.prod γ))
      (μ.prod (Univ.prodLaw ((interpolated E θ).law n))) := by
    refine ⟨measurable_id.prodMap hT.measurable,?_⟩
    rw [← Measure.map_prod_map _ _ measurable_id hT.measurable,Measure.map_id,hT.map_eq]
  exact hProd.comp (measurePreserving_prodAssoc μ ν γ)

/-- Uniformity follows by selecting a violating angle at each bad width. -/
lemma eventually_uniform_of_diagonal {α : Type*} [Nonempty α] (P : ℝ → ℕ → α → Prop)
    (hP : ∀ f : ℕ → α, ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, P C n (f n))
    (hmono : ∀ ⦃C D n t⦄, C ≤ D → P C n t → P D n t) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ t, P C n t := by
  classical
  by_contra h
  let bad (n : ℕ) : Finset ℕ := (Finset.range (n+1)).filter fun k : ℕ => ∃ t, ¬ P (k:ℝ) n t
  have hmax (n : ℕ) (hn : (bad n).Nonempty) : ∃ t, ¬ P ((bad n).max' hn : ℝ) n t :=
    (Finset.mem_filter.1 (Finset.max'_mem _ hn)).2
  let f := fun n => if hn : (bad n).Nonempty then Classical.choose (hmax n hn) else Classical.choice ‹Nonempty α›
  obtain ⟨C,hC⟩ := hP f
  obtain ⟨k,hk⟩ := exists_nat_ge C
  have hbad : ∃ᶠ n in atTop, ∃ t, ¬P (k:ℝ) n t := by
    change ¬(∀ᶠ n in atTop, ¬∃ t, ¬P (k:ℝ) n t)
    intro hn
    exact h ⟨k, hn.mono fun n hn t => by
      by_contra ht
      exact hn ⟨t,ht⟩⟩
  obtain ⟨n, ⟨t,ht⟩, hCn, hn⟩ := (hbad.and_eventually (hC.and (eventually_ge_atTop k))).exists
  have hmem : k ∈ bad n := Finset.mem_filter.2 ⟨Finset.mem_range.2 (Nat.lt_succ_of_le hn),⟨t,ht⟩⟩
  have hne : (bad n).Nonempty := ⟨k,hmem⟩
  have hle : C ≤ ((bad n).max' hne : ℝ) := hk.trans (by exact_mod_cast Finset.le_max' _ _ hmem)
  have hno : ¬ P ((bad n).max' hne : ℝ) n (f n) := by
    dsimp [f]
    rw [dite_eq_left hne]
    exact Classical.choose_spec (hmax n hne)
  exact hno (hmono hle hCn)

def frameSize (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) : ℝ :=
  Lambda P K c x + ‖x.1‖

private lemma input_norm_rate (E : EntryLaws M) (V : ℕ) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => ‖x.1‖ := by
  have hYm (n : ℕ) (i : Fin n) : Measurable fun x : PrimitiveDraw M V n => ‖x.1 i‖ :=
    ((measurable_pi_apply i).comp measurable_fst).norm
  have hY : OTilde (fun n => drawLaw E V n) 0 fun n x => ‖fun i : Fin n => ‖x.1 i‖‖ := by
    refine OTilde.sup hYm fun p hp ε hε => ?_
    haveI : IsGaussian (stdPi V) := by rw [←stdG_fin]; infer_instance
    have hLp := IsGaussian.memLp_id (stdPi V) (ENNReal.ofReal p) ENNReal.ofReal_ne_top
    refine ⟨(eLpNorm id (ENNReal.ofReal p) (stdPi V)).toReal, ?_⟩
    filter_upwards [eventually_ge_atTop (1:ℕ)] with n hn i
    let f : PrimitiveDraw M V n → Fin V → ℝ := fun x => x.1 i
    have hf : MeasurePreserving f (drawLaw E V n) (stdPi V) :=
      (measurePreserving_eval (fun _ : Fin n => stdPi V) i).comp measurePreserving_fst
    have ht := eLpNorm_comp_measurePreserving (aestronglyMeasurable_id.norm :
      AEStronglyMeasurable (fun x : Fin V → ℝ => ‖x‖) (stdPi V)) hf (p := ENNReal.ofReal p)
    change eLpNorm (fun x : PrimitiveDraw M V n => ‖f x‖) _ _ = _ at ht
    change eLpNorm (fun x : PrimitiveDraw M V n => ‖f x‖) _ _ ≤ _
    rw [ht,eLpNorm_norm _ aestronglyMeasurable_id]
    conv_lhs => rw [← ENNReal.ofReal_toReal hLp.eLpNorm_ne_top]
    have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
    exact ENNReal.ofReal_le_ofReal (le_mul_of_one_le_right ENNReal.toReal_nonneg
      (Real.one_le_rpow hn' (show 0 ≤ (0 : ℝ) + ε by linarith)))
  refine hY.mono (fun _ => measurable_fst.norm.aestronglyMeasurable) fun n x => ?_
  rw [abs_of_nonneg (norm_nonneg _)]
  exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => by
    simpa only [Real.norm_of_nonneg (norm_nonneg _)] using
      norm_le_pi_norm (fun i : Fin n => ‖x.1 i‖) i

lemma frame_size_rate (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (D : ℕ) : OTilde (fun n => drawLaw E V n) 0 fun _ x => (frameSize P K c x)^D := by
  have hL := (lambda_rate P hs c E).add (input_norm_rate E V)
  have hm (n : ℕ) : Measurable fun x : PrimitiveDraw M V n => frameSize P K c x :=
    (measurable_Lambda P K c n).add measurable_fst.norm
  have hpos (n : ℕ) (x : PrimitiveDraw M V n) : 0 ≤ frameSize P K c x := by
    unfold frameSize
    linarith [one_le_Lambda P K c x,norm_nonneg x.1]
  by_cases hD : D = 0
  · subst D
    simpa using (OTilde.const (ν := fun n => drawLaw E V n) 1)
  · have hL' : OTilde (fun n => drawLaw E V n) 0 fun _ x => frameSize P K c x := hL
    have h := hL'.pow (fun n => (hm n).aestronglyMeasurable) D (Nat.pos_of_ne_zero hD)
    change OTilde (fun n => drawLaw E V n) ((D:ℝ)*0) (fun _ x => |frameSize P K c x|^D) at h
    simpa only [mul_zero,abs_of_nonneg (hpos _ _)] using h

lemma uniform_frameSize (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (D : ℕ) {p ε : ℝ} (hp : 1 ≤ p) (hε : 0 < ε) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ θ : ℝ,
      eLpNorm (fun z => (frameSize P K c (mixDraw θ z))^D) (ENNReal.ofReal p) (mixLaw E V n)
        ≤ ENNReal.ofReal (C * (n : ℝ)^ε) := by

  let P₀ (C : ℝ) (n : ℕ) (θ : ℝ) : Prop :=
    eLpNorm (fun z => (frameSize P K c (mixDraw θ z))^D) (ENNReal.ofReal p) (mixLaw E V n) ≤
      ENNReal.ofReal (C * (n : ℝ)^ε)
  refine eventually_uniform_of_diagonal P₀ ?_ ?_
  · intro θ
    have h := OTilde.comp (fun n => mixDraw_law E θ V n)
      (fun n => (((measurable_Lambda P K c n).add measurable_fst.norm).pow_const D).aestronglyMeasurable)
      (frame_size_rate P hs c (interpolated E θ) D)
    simpa only [zero_add, P₀, frameSize, Pi.add_apply] using h p hp ε hε
  · intro C D n θ hCD h
    exact h.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right hCD (by positivity)))

private lemma mix_gaussian_preserving (E : EntryLaws M) (V n : ℕ) :
    MeasurePreserving (fun z : MixDraw M V n => (z.1.1,z.2)) (mixLaw E V n)
      (drawLaw (gaussianEntries M) V n) := by
  rw [drawLaw_gaussianEntries]
  let μ := Measure.pi (fun _ : Fin n => stdPi V)
  let ν := Univ.prodLaw (E.law n)
  let γ := matsLaw M n
  change MeasurePreserving _ ((μ.prod ν).prod γ) (μ.prod γ)
  have hm : MeasurePreserving (Prod.map id (Prod.snd : Entries M n × Entries M n → Entries M n))
      (μ.prod (ν.prod γ)) (μ.prod γ) := by
    refine ⟨measurable_id.prodMap measurable_snd,?_⟩
    rw [← Measure.map_prod_map _ _ measurable_id measurable_snd,Measure.map_id,
      measurePreserving_snd.map_eq]
  exact hm.comp (measurePreserving_prodAssoc μ ν γ)

private lemma endpoint_matrix_difference {θ : ℝ} (hθ : θ ∈ Set.Icc 0 (Real.pi/2))
    (z : MixDraw M V n) :
    maxOpNormDiff (mixDraw θ z) z.1 ≤
      Real.cos θ * (sumOpNorm z.1 + sumOpNorm (z.1.1,z.2)) := by
  have ha : 0 ≤ Real.sin θ := Real.sin_nonneg_of_nonneg_of_le_pi hθ.1
    (hθ.2.trans (by linarith [Real.pi_pos]))
  have ha' : Real.sin θ ≤ 1 := Real.sin_le_one _
  have hb : 0 ≤ Real.cos θ := Real.cos_nonneg_of_mem_Icc ⟨by linarith [hθ.1,Real.pi_pos],hθ.2⟩
  have hab : |Real.sin θ - 1| ≤ Real.cos θ := by
    rw [abs_of_nonpos (sub_nonpos.2 ha')]
    apply (sq_le_sq₀ (by linarith) hb).1
    nlinarith [Real.sin_sq_add_cos_sq θ,mul_nonneg ha (sub_nonneg.2 ha')]
  unfold maxOpNormDiff
  refine (pi_norm_le_iff_of_nonneg
    (mul_nonneg hb (add_nonneg (sumOpNorm_nonneg _) (sumOpNorm_nonneg _)))).2 fun w => ?_
  rw [Real.norm_of_nonneg (matOpNormDiff_nonneg _ _ _)]
  let T : Matrix (Fin n) (Fin n) ℝ := Matrix.of (fun i j => blk z.1.2 w i j / Real.sqrt n)
  let G : Matrix (Fin n) (Fin n) ℝ := Matrix.of (fun i j => blk z.2 w i j / Real.sqrt n)
  have hmat : Matrix.of (fun i j => (blk (mixDraw θ z).2 w i j-blk z.1.2 w i j)/Real.sqrt n) =
      (Real.sin θ-1) • T + Real.cos θ • G := by
    ext i j
    simp only [T,G,mixDraw,blk,Pi.smul_apply,Pi.add_apply,Matrix.of_apply,Matrix.add_apply,
      Matrix.smul_apply,smul_eq_mul]
    ring
  change ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of (fun i j =>
    (blk (mixDraw θ z).2 w i j-blk z.1.2 w i j)/Real.sqrt n))‖ ≤ _
  rw [hmat,map_add,map_smul,map_smul]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul,norm_smul,Real.norm_eq_abs,Real.norm_eq_abs,abs_of_nonneg hb]
  calc
    _ ≤ Real.cos θ * ‖Matrix.toEuclideanCLM (𝕜 := ℝ) T‖ + Real.cos θ * ‖Matrix.toEuclideanCLM (𝕜 := ℝ) G‖ :=
      add_le_add (mul_le_mul_of_nonneg_right hab (norm_nonneg _)) le_rfl
    _ = Real.cos θ * (matOpNorm z.1 w + matOpNorm (z.1.1,z.2) w) := by
      rw [mul_add]
      rfl
    _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add
      (Finset.single_le_sum (f := fun w => matOpNorm z.1 w) (fun _ _ => matOpNorm_nonneg _ _) (Finset.mem_univ _))
      (Finset.single_le_sum (f := fun w => matOpNorm (z.1.1,z.2) w) (fun _ _ => matOpNorm_nonneg _ _) (Finset.mem_univ _))) hb

def stopAngle (κ : ℝ) (n : ℕ) : ℝ := Real.arccos ((n : ℝ)^(-(1 / 2 : ℝ) + κ))

lemma stopped_endpoint_cost (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (E : EntryLaws M) {κ ε p : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2)
    (hε : 0 < ε) (hp : 1 ≤ p) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (mixDraw (stopAngle κ n) z))
        (matMulOutputs P K c z.1)) (ENNReal.ofReal p) (mixLaw E V n)
          ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + κ + ε)) := by

  let μ := fun n => mixLaw E V n
  let F := fun n (z : MixDraw M V n) => mixDraw (stopAngle κ n) z
  let T := fun n (z : MixDraw M V n) => z.1
  let G := fun n (z : MixDraw M V n) => (z.1.1,z.2)
  let a := -(1 / 2 : ℝ) + κ
  have hF (n : ℕ) : MeasurePreserving (F n) (μ n) (drawLaw (interpolated E (stopAngle κ)) V n) :=
    mixDraw_law E (stopAngle κ) V n
  have hT (n : ℕ) : MeasurePreserving (T n) (μ n) (drawLaw E V n) := measurePreserving_fst
  have hG (n : ℕ) : MeasurePreserving (G n) (μ n) (drawLaw (gaussianEntries M) V n) :=
    mix_gaussian_preserving E V n
  let L := fun n z => Lambda P K c (T n z) + Lambda P K c (G n z)
  have hL : OTilde μ 0 L :=
    (OTilde.comp hT (fun n => (measurable_Lambda P K c n).aestronglyMeasurable)
      (lambda_rate P hs c E)).add
    (OTilde.comp hG (fun n => (measurable_Lambda P K c n).aestronglyMeasurable)
      (lambda_rate P hs c (gaussianEntries M)))
  have hD : OTilde μ a fun n z => maxOpNormDiff (F n z) (T n z) := by
    intro p hp ε hε
    obtain ⟨C,hC⟩ := hL p hp ε hε
    refine ⟨C,?_⟩
    filter_upwards [hC,eventually_ge_atTop (1:ℕ)] with n hn hn₁
    have h₁ : (1:ℝ) ≤ n := by exact_mod_cast hn₁
    have h₀ : (0:ℝ) < n := zero_lt_one.trans_le h₁
    have hb₀ : 0 ≤ (n:ℝ)^a := Real.rpow_nonneg h₀.le _
    have hb₁ : (n:ℝ)^a ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos h₁ (by dsimp [a]; linarith)
    have hb : Real.cos (stopAngle κ n) = (n:ℝ)^a :=
      Real.cos_arccos (by linarith) hb₁
    have hθ : stopAngle κ n ∈ Set.Icc 0 (Real.pi/2) :=
      ⟨Real.arccos_nonneg _,Real.arccos_le_pi_div_two.2 hb₀⟩
    have hm := (measurable_maxOpNormDiff M V n).comp ((hF n).measurable.prodMk (hT n).measurable)
    have hpt (z : MixDraw M V n) : ‖maxOpNormDiff (F n z) (T n z)‖ ≤ (n:ℝ)^a * L n z := by
      rw [Real.norm_of_nonneg (maxOpNormDiff_nonneg _ _),←hb]
      refine (endpoint_matrix_difference hθ z).trans (mul_le_mul_of_nonneg_left ?_ (hb ▸ hb₀))
      change sumOpNorm z.1 + sumOpNorm (z.1.1,z.2) ≤
        Lambda P K c z.1 + Lambda P K c (z.1.1,z.2)
      unfold Lambda
      linarith [norm_nonneg (P.rows K c z.1),norm_nonneg (P.rows K c (z.1.1,z.2))]
    have he := eLpNorm_mono_real (p := ENNReal.ofReal p) (μ := μ n) hm.aestronglyMeasurable hpt
    change _ ≤ eLpNorm (((n:ℝ)^a) • L n) (ENNReal.ofReal p) (μ n) at he
    rw [eLpNorm_const_smul,Real.enorm_of_nonneg hb₀] at he
    refine he.trans ((mul_le_mul' le_rfl hn).trans_eq ?_)
    rw [← ENNReal.ofReal_mul hb₀,zero_add,mul_left_comm,←Real.rpow_add h₀]
  exact endpoint_rate P hs c (interpolated E (stopAngle κ)) E μ hF hT (fun _ _ => rfl) hD p hp ε hε

end TensorEngine.Programs.OuterNG.Transcript
