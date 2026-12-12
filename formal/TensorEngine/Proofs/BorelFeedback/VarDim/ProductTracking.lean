import TensorEngine.Proofs.BorelFeedback.VarDim.ModeState
import TensorEngine.Proofs.BorelFeedback.VarDim.WeightedSampling

open MeasureTheory Filter Topology Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
    {P : Program C M L} {v : Convention} {p : Scales} {n : ℕ → PosProfile C}

/-- The only empirical limits needed for distinct-row products. -/
def ClassLimits (P : Program C M L) (v : Convention) (K : ℕ) (n : ℕ → PosProfile C) (p : Scales) : Prop :=
  ∀ b (g : Row K → ℝ), Continuous g → (∀ x, |g x| ≤ 1) →
    InProbability P v b (g ∘ Prod.fst) n (fun _ => p)

lemma class_integral_eq (p : Scales) (b : C) {g : Row K → ℝ} (hg : Measurable g) :
    (∫ x, g x ∂P.classLaw p K b) = P.realLimit p b (g ∘ Prod.fst) :=
  integral_map (measurable_mask b).aemeasurable hg.aestronglyMeasurable

private lemma class_mean_limit (h : ClassLimits P v K n p) (b : C)
    {g : Row K → ℝ} (hg : Continuous g) (hb : ∀ x, |g x| ≤ 1) :
    CvP (fun j => matsLaw M (Width (n j)))
      (fun j W => (∑ i, g ((jointRows P v (K := K) (n j) W).1 b i)) / (n j).1 b)
      (∫ x, g x ∂P.classLaw p K b) := by
  have he (j : ℕ) (W : Draw M (n j)) : P.average v (n j) b (g ∘ Prod.fst) W =
      (∑ i, g ((jointRows P v (K := K) (n j) W).1 b i)) / (n j).1 b := by
    unfold Program.average
    dsimp only
    rw [winAvg_eq (le_outerWidth (n j).1 b),div_eq_inv_mul]
    rfl
  rw [class_integral_eq p b hg.measurable]
  refine CvP.congr he (fun ε hε => ?_)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (h b g hg hb ε hε) (fun _ => bot_le)
  exact fun _ => measure_mono fun _ hw => Or.inl hw

private lemma parameter_limit (h : ClassLimits P v K n p) {g : Row L → ℝ} (hg : Continuous g) :
    CvP (fun j => matsLaw M (Width (n j)))
      (fun j W => g (P.parameters v (n j) K W)) (g (P.pop p K).θ) := by
  intro ε hε
  obtain ⟨δ,hδ,hd⟩ := Metric.continuousAt_iff.mp
    (hg.continuousAt (x := (P.pop p K).θ)) ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (h (Classical.arbitrary C) (fun _ => 0) continuous_const (fun _ => by simp) δ hδ)
    (fun _ => bot_le)
  intro j
  refine measure_mono fun W hw => Or.inr (le_of_not_gt fun hlt => ?_)
  rw [← dist_eq_norm] at hlt
  exact (show ε ≤ |g (P.parameters v (n j) K W) - g (P.pop p K).θ| from hw).not_gt
    (by simpa only [Real.dist_eq] using hd hlt)

variable {d : C → ℕ} {g₀ : Row L → ℝ} {g : ∀ b, Fin (d b) → Row K → ℝ}

/-- Only the coordinates of the newly inserted class are permuted. -/
private lemma permute_one_class (hp : P.jointBorel K) (v : Convention)
    (N : PosProfile C) (e : ∀ b, Fin (d b) → Fin (N.1 b))
    (h₀ : Continuous g₀) (hg : ∀ b i, Continuous (g b i))
    {s : Finset C} {b : C} (hb : b ∉ s) (π : Equiv.Perm (Fin (N.1 b))) :
    let Z := jointRows P v (K := K) N
    let H := fun W => g₀ (Z W).2 * ∏ a ∈ s, ∏ i, g a i ((Z W).1 a (e a i))
    (∫ W, H W * ∏ i, g b i ((Z W).1 b (π (e b i))) ∂matsLaw M (Width N)) =
      ∫ W, H W * ∏ i, g b i ((Z W).1 b (e b i)) ∂matsLaw M (Width N) := by
  let Z := jointRows P v (K := K) N
  let τ : ∀ a, Equiv.Perm (Fin (N.1 a)) :=
    Function.update (fun a => Equiv.refl (Fin (N.1 a))) b π
  let J (z : (∀ a, Fin (N.1 a) → Row K) × Row L) :=
    g₀ z.2 * (∏ a ∈ s, ∏ i, g a i (z.1 a (e a i))) * ∏ i, g b i (z.1 b (e b i))
  have hm : Measurable J := by
    unfold J
    have hm := fun a i => (hg a i).measurable
    fun_prop
  have hz := measurable_jointRows P v hp N
  have ht : Measurable (fun W => (fun a i => (Z W).1 a (τ a i), (Z W).2)) :=
    (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun _ =>
      (measurable_pi_apply _).comp ((measurable_pi_apply a).comp hz.fst)).prodMk hz.snd
  have he := congrArg (fun μ => ∫ z, J z ∂μ) (class_exchangeable P v K hp N τ)
  rw [integral_map ht.aemeasurable hm.aestronglyMeasurable,
    integral_map hz.aemeasurable hm.aestronglyMeasurable] at he
  refine Eq.trans (integral_congr_ae (ae_of_all _ fun W => ?_)) he
  have heq : τ b = π := Function.update_self _ _ _
  dsimp only [J,Z]
  rw [heq]
  congr 2
  exact prod_congr rfl fun a ha => by
    have hab : a ≠ b := fun he => hb (he ▸ ha)
    simp only [τ,Function.update_of_ne hab,Equiv.refl_apply]

private lemma unit_product_tracking (hp : P.jointBorel K) (h : ClassLimits P v K n p)
    (hn : Tendsto (fun j => minDim (n j).1) atTop atTop)
    (e : ∀ j b, Fin (d b) → Fin ((n j).1 b)) (he : ∀ᶠ j in atTop, ∀ b, Function.Injective (e j b))
    (h₀ : Continuous g₀) (hb₀ : ∀ t, |g₀ t| ≤ 1)
    (hg : ∀ b i, Continuous (g b i)) (hb : ∀ b i u, |g b i u| ≤ 1) (s : Finset C) :
    Tendsto (fun j => ∫ W, let z := jointRows P v (K := K) (n j) W
      g₀ z.2 * ∏ b ∈ s, ∏ i, g b i (z.1 b (e j b i)) ∂matsLaw M (Width (n j))) atTop
      (𝓝 (g₀ (P.pop p K).θ * ∏ b ∈ s, ∏ i, ∫ u, g b i u ∂P.classLaw p K b)) := by
  let Z (j : ℕ) := jointRows P v (K := K) (n j)
  have hz (j : ℕ) : Measurable (Z j) := measurable_jointRows P v hp _
  have hm (j : ℕ) (b : C) (i : Fin (d b)) (k : Fin ((n j).1 b)) :
      Measurable (fun W => g b i ((Z j W).1 b k)) :=
    (hg b i).measurable.comp ((measurable_pi_apply k).comp ((measurable_pi_apply b).comp (hz j).fst))
  induction s using Finset.induction_on with
  | empty =>
    simp only [prod_empty,mul_one]
    exact Blocks.integral_tendsto_of_cvp _ _ (fun j => h₀.measurable.comp (hz j).snd)
      zero_le_one (fun _ _ => hb₀ _) (parameter_limit h h₀)
  | @insert b s hbs ih =>
    let H (j : ℕ) (W : Draw M (n j)) :=
      g₀ (Z j W).2 * ∏ a ∈ s, ∏ i, g a i ((Z j W).1 a (e j a i))
    have hH (j : ℕ) : Measurable (H j) :=
      (h₀.measurable.comp (hz j).snd).mul (Finset.measurable_prod _ fun a _ =>
        Finset.measurable_prod _ fun i _ => hm j a i _)
    have hB (j : ℕ) (W : Draw M (n j)) : |H j W| ≤ 1 := by
      simp only [H,abs_mul]
      refine mul_le_one₀ (hb₀ _) (abs_nonneg _) ?_
      rw [Finset.abs_prod]
      exact (prod_le_prod₀ (fun _ _ => abs_nonneg _) (fun a _ =>
        Blocks.abs_prod_le_one _ fun i => hb a i _)).trans_eq (by simp)
    have ht := tendsto_atTop_mono (fun j => minDim_le (n j).1 b) hn
    have hlim := weighted_product_limit (fun j => (n j).2 b) ht hH hB ih
      (fun j i k W => g b i ((Z j W).1 b k)) (fun j i k => hm j b i k)
      (fun _ i _ _ => hb b i _) (fun i => ∫ u, g b i u ∂P.classLaw p K b)
      (fun i => class_mean_limit h b (hg b i) (hb b i)) (fun j => e j b)
      (he.mono fun _ hj => hj b) (fun j => permute_one_class hp v (n j) (e j) h₀ hg hbs)
    simp only [prod_insert hbs,← mul_assoc]
    simpa only [H,Z,mul_right_comm] using hlim

/-- Product tests of arbitrary finite selections, with a shared scalar observable. -/
lemma product_tracking (hp : P.jointBorel K) (h : ClassLimits P v K n p)
    (hn : Tendsto (fun j => minDim (n j).1) atTop atTop)
    (e : ∀ j b, Fin (d b) → Fin ((n j).1 b)) (he : ∀ᶠ j in atTop, ∀ b, Function.Injective (e j b))
    (h₀ : Continuous g₀) (hb₀ : ∃ B, ∀ t, |g₀ t| ≤ B)
    (hg : ∀ b i, Continuous (g b i)) (hb : ∃ B, ∀ b i u, |g b i u| ≤ B) :
    Tendsto (fun j => ∫ W, let z := jointRows P v (K := K) (n j) W
      g₀ z.2 * ∏ b, ∏ i, g b i (z.1 b (e j b i)) ∂matsLaw M (Width (n j))) atTop
      (𝓝 (g₀ (P.pop p K).θ * ∏ b, ∏ i, ∫ u, g b i u ∂P.classLaw p K b)) := by
  obtain ⟨A,hA⟩ := hb₀
  obtain ⟨B,hB⟩ := hb
  let D := max 1 (max A B)
  have hD : 0 < D := one_pos.trans_le (le_max_left _ _)
  have h₀' (x : Row L) : |g₀ x / D| ≤ 1 := by
    rw [abs_div,abs_of_pos hD,div_le_one hD]
    exact (hA x).trans ((le_max_left _ _).trans (le_max_right _ _))
  have hg' (b : C) (i : Fin (d b)) (x : Row K) : |g b i x / D| ≤ 1 := by
    rw [abs_div,abs_of_pos hD,div_le_one hD]
    exact (hB b i x).trans ((le_max_right _ _).trans (le_max_right _ _))
  have hl := unit_product_tracking hp h hn e he (h₀.div_const D) h₀'
    (fun b i => (hg b i).div_const D) hg' univ
  simp only [integral_div,prod_div_distrib,div_mul_div_comm] at hl

  let R := D * ∏ b, ∏ _i : Fin (d b), D
  have hr : R ≠ 0 := (mul_pos hD (prod_pos fun _ _ => prod_pos fun _ _ => hD)).ne'
  have hlim := hl.mul_const R
  dsimp only [R] at hr hlim
  simpa only [div_mul_cancel₀ _ hr] using hlim

end TensorEngine.BorelFeedback.VarDim
