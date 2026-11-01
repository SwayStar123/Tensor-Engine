/- Full coordinate exchangeability turns deterministic empirical limits into factorized
   finite-coordinate limits. The finite error is the collision probability of sampling
   with replacement; no finite-width independence is used. -/
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Analysis.SpecialFunctions.Choose
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.RandStream

open MeasureTheory ProbabilityTheory Filter Topology Finset
noncomputable section
namespace TensorEngine.Blocks

lemma card_injective_maps (r n : ℕ) :
    (univ.filter (fun q : Fin r → Fin n => Function.Injective q)).card = n.descFactorial r := by
  classical
  rw [← Fintype.card_subtype]
  let e : {q : Fin r → Fin n // Function.Injective q} ≃ (Fin r ↪ Fin n) :=
    ⟨fun q => ⟨q.1, q.2⟩, fun q => ⟨q, q.injective⟩, fun _ => rfl, fun _ => rfl⟩
  simpa using (Fintype.card_congr e).trans Fintype.card_embedding_eq

lemma sampling_error {r n : ℕ} (hn : 0 < n) (J : (Fin r → Fin n) → ℝ) (c : ℝ)
    (hJ : ∀ q, |J q| ≤ 1) (hc : |c| ≤ 1)
    (hEq : ∀ q, Function.Injective q → J q = c) :
    |(∑ q, J q) / (n : ℝ) ^ r - c| ≤
      2 * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r) := by
  classical
  have hn0 : (n : ℝ) ^ r ≠ 0 := pow_ne_zero _ (by exact_mod_cast hn.ne')
  have hnp : 0 < (n : ℝ) ^ r := pow_pos (by exact_mod_cast hn) _
  have heq : (∑ q, J q) / (n : ℝ) ^ r - c = (∑ q, (J q - c)) / (n : ℝ) ^ r := by
    rw [sum_sub_distrib]
    simp only [sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow]
    field_simp
  rw [heq, abs_div, abs_of_pos hnp]
  have hs : ∑ q : Fin r → Fin n, |J q - c| ≤
      ∑ q : Fin r → Fin n, if Function.Injective q then (0 : ℝ) else 2 := by
    refine sum_le_sum fun q _ => ?_
    by_cases hq : Function.Injective q
    · simp [hq, hEq q hq]
    · simp only [hq, ite_false]
      calc |J q - c| ≤ |J q| + |c| := abs_sub _ _
        _ ≤ 2 := by linarith [hJ q]
  have hcard : (univ.filter (fun q : Fin r → Fin n => ¬Function.Injective q)).card + n.descFactorial r = n ^ r := by
    rw [← card_injective_maps r n]
    simpa only [card_univ, Fintype.card_fun, Fintype.card_fin, not_not] using
      card_filter_add_card_filter_not (s := univ) (p := fun q : Fin r → Fin n => ¬Function.Injective q)
  have hsum : (∑ q : Fin r → Fin n, if Function.Injective q then (0 : ℝ) else 2) =
      2 * ((n : ℝ) ^ r - n.descFactorial r) := by
    rw [sum_ite, sum_const_zero, zero_add, sum_const]
    have hc' : ((univ.filter (fun q : Fin r → Fin n => ¬Function.Injective q)).card : ℝ) +
        n.descFactorial r = (n : ℝ) ^ r := by exact_mod_cast hcard
    simp only [nsmul_eq_mul]
    linarith
  calc |∑ q, (J q - c)| / (n : ℝ) ^ r ≤ (∑ q, |J q - c|) / (n : ℝ) ^ r :=
        div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hnp.le
    _ ≤ (∑ q : Fin r → Fin n, if Function.Injective q then (0 : ℝ) else 2) / (n : ℝ) ^ r :=
        div_le_div_of_nonneg_right hs hnp.le
    _ = 2 * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r) := by rw [hsum]; field_simp


lemma abs_prod_le_one {ι : Type*} [Fintype ι] (f : ι → ℝ) (h : ∀ i, |f i| ≤ 1) : |∏ i, f i| ≤ 1 := by
  rw [Finset.abs_prod]
  exact (Finset.prod_le_prod₀ (fun i _ => abs_nonneg (f i)) (fun i _ => h i)).trans_eq (by simp)

variable {E : Type*} [MeasurableSpace E]

/-- Invariance under every permutation of coordinates. -/
def Exchangeable {n : ℕ} (μ : Measure (Fin n → E)) : Prop :=
  ∀ p : Equiv.Perm (Fin n), μ.map (fun x i => x (p i)) = μ

lemma integral_prod_embedding {n r : ℕ} (μ : Measure (Fin n → E))
    (hμ : Exchangeable μ) (f : Fin r → E → ℝ) (hf : ∀ i, Measurable (f i))
    (e e' : Fin r ↪ Fin n) :
    (∫ x, ∏ i, f i (x (e i)) ∂μ) = ∫ x, ∏ i, f i (x (e' i)) ∂μ := by
  classical
  obtain ⟨p, hp⟩ := Equiv.Perm.exists_extending_pair e e' e.injective e'.injective
  have hm : Measurable (fun x : Fin n → E => fun i => x (p i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply _
  have hF : Measurable (fun x : Fin n → E => ∏ i, f i (x (e i))) :=
    Finset.measurable_prod _ fun i _ => (hf i).comp (measurable_pi_apply _)
  have h := congrArg (fun ν => ∫ x, ∏ i, f i (x (e i)) ∂ν) (hμ p)
  rw [integral_map hm.aemeasurable hF.aestronglyMeasurable] at h
  simpa only [hp] using h.symm

/-- The difference between sampling distinct coordinates and sampling with replacement. -/
theorem exchangeable_sampling_error {n r : ℕ} (hn : 0 < n) (μ : Measure (Fin n → E))
    [IsProbabilityMeasure μ] (hμ : Exchangeable μ) (f : Fin r → E → ℝ)
    (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ 1) (e : Fin r ↪ Fin n) :
    |(∫ x, ∏ i, ((∑ j, f i (x j)) / n) ∂μ) -
        (∫ x, ∏ i, f i (x (e i)) ∂μ)| ≤
      2 * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r) := by
  classical
  let J : (Fin r → Fin n) → ℝ := fun q => ∫ x, ∏ i, f i (x (q i)) ∂μ
  have hJ : ∀ q, |J q| ≤ 1 := by
    intro q
    simpa [J, Real.norm_eq_abs] using norm_integral_le_of_norm_le_const (μ := μ)
      (f := fun x => ∏ i, f i (x (q i))) (C := 1)
      (Eventually.of_forall fun x => by simpa only [Real.norm_eq_abs] using abs_prod_le_one _ (fun i => hb i _))
  have hEq : ∀ q, Function.Injective q → J q = J e := by
    intro q hq
    exact integral_prod_embedding μ hμ f hf ⟨q, hq⟩ e
  have h := sampling_error hn J (J e) hJ (hJ e) hEq
  have hi : ∀ q : Fin r → Fin n, Integrable (fun x => ∏ i, f i (x (q i))) μ := by
    intro q
    exact Integrable.of_bound (Finset.measurable_prod _ fun i _ =>
      (hf i).comp (measurable_pi_apply _)).aestronglyMeasurable 1
      (Eventually.of_forall fun x => by simpa only [Real.norm_eq_abs] using abs_prod_le_one _ (fun i => hb i _))
  have hprod : ∀ x : Fin n → E, (∏ i, ((∑ j, f i (x j)) / n)) =
      (∑ q : Fin r → Fin n, ∏ i, f i (x (q i))) / (n : ℝ) ^ r := by
    intro x
    rw [Finset.prod_div_distrib, Fintype.prod_sum]
    simp
  simp_rw [hprod]
  rw [integral_div, integral_finsetSum _ (fun q _ => hi q)]
  exact h

lemma sampling_error_tendsto (r : ℕ) :
    Tendsto (fun n : ℕ => 2 * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r)) atTop (𝓝 0) := by
  have hn : ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ r ≠ 0 := by
    filter_upwards [eventually_ge_atTop 1] with n hn
    exact pow_ne_zero _ (by exact_mod_cast (show n ≠ 0 by omega))
  have h := (Asymptotics.isEquivalent_iff_tendsto_one hn).1 (isEquivalent_descFactorial r)
  simpa using ((tendsto_const_nhds (x := (1 : ℝ))).sub h).const_mul 2


/-- Products preserve convergence in probability, on varying probability spaces. -/
lemma cvp_finset_prod {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {ι : Type*} (s : Finset ι)
    {X : ι → ∀ n, Ω n → ℝ} {a : ι → ℝ}
    (h : ∀ i ∈ s, Programs.CvP μ (X i) (a i)) :
    Programs.CvP μ (fun n x => ∏ i ∈ s, X i n x) (∏ i ∈ s, a i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (Programs.CvP.const (μ := μ) (1 : ℝ))
  | @insert i s hi ih =>
      simp_rw [Finset.prod_insert hi]
      exact (h i (Finset.mem_insert_self _ _)).mul (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

lemma abs_average_le_one {n : ℕ} (f : Fin n → ℝ) (h : ∀ i, |f i| ≤ 1) :
    |(∑ i, f i) / n| ≤ 1 := by
  by_cases hn : n = 0
  · subst n
    simp
  have hnp : 0 < (n : ℝ) := Nat.cast_pos.2 (Nat.pos_of_ne_zero hn)
  rw [abs_div, abs_of_pos hnp, div_le_one hnp]
  calc |∑ i, f i| ≤ ∑ i, |f i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin n, (1 : ℝ) := sum_le_sum fun i _ => h i
    _ = n := by simp

/-- A fixed finite list of coordinates, defined as zero before all indices fit. -/
def sampleProduct {dim : ℕ → ℕ} (μ : ∀ n, Measure (Fin (dim n) → E))
    {r : ℕ} (f : Fin r → E → ℝ) (q : Fin r → ℕ) (n : ℕ) : ℝ := by
  classical
  exact if h : ∀ i, q i < dim n then ∫ x, ∏ i, f i (x ⟨q i, h i⟩) ∂(μ n) else 0

/-- Propagation of chaos: full coordinate exchangeability and deterministic empirical limits
    force products at any fixed distinct coordinates to converge to products of the limits.
    No finite-width independence is assumed. -/
theorem exchangeable_product_limit {dim : ℕ → ℕ} (hdim : Tendsto dim atTop atTop)
    (μ : ∀ n, Measure (Fin (dim n) → E)) [∀ n, IsProbabilityMeasure (μ n)]
    (hμ : ∀ n, Exchangeable (μ n)) {r : ℕ} (f : Fin r → E → ℝ)
    (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ 1)
    (a : Fin r → ℝ)
    (havg : ∀ i, Programs.CvP μ (fun n x => (∑ j, f i (x j)) / dim n) (a i))
    (q : Fin r → ℕ) (hq : Function.Injective q) :
    Tendsto (sampleProduct μ f q) atTop (𝓝 (∏ i, a i)) := by
  classical
  let A : ∀ n, (Fin (dim n) → E) → ℝ := fun n x => ∏ i, ((∑ j, f i (x j)) / dim n)
  have hAc : Programs.CvP μ A (∏ i, a i) := cvp_finset_prod univ (fun i _ => havg i)
  have hAm : ∀ n, Measurable (A n) := fun n =>
    Finset.measurable_prod _ fun i _ =>
      (Finset.measurable_sum _ fun j _ => (hf i).comp (measurable_pi_apply j)).div_const _
  have hAb : ∀ n x, |A n x| ≤ 1 := fun n x =>
    abs_prod_le_one _ (fun i => abs_average_le_one _ (fun j => hb i _))
  have hAI : Tendsto (fun n => ∫ x, A n x ∂(μ n)) atTop (𝓝 (∏ i, a i)) :=
    integral_tendsto_of_cvp μ A hAm zero_le_one hAb hAc
  have hvalid : ∀ᶠ n in atTop, ∀ i, q i < dim n := by
    rw [Filter.eventually_all]
    intro i
    exact (hdim.eventually (eventually_ge_atTop (q i + 1))).mono fun n hn => by omega
  have hpos : ∀ᶠ n in atTop, 0 < dim n :=
    (hdim.eventually (eventually_ge_atTop 1)).mono fun n hn => hn
  have herr : ∀ᶠ n in atTop,
      |sampleProduct μ f q n - ∫ x, A n x ∂(μ n)| ≤
        2 * (1 - ((dim n).descFactorial r : ℝ) / (dim n : ℝ) ^ r) := by
    filter_upwards [hvalid, hpos] with n hv hn
    let e : Fin r ↪ Fin (dim n) := ⟨fun i => ⟨q i, hv i⟩, fun i j hij => hq (congrArg Fin.val hij)⟩
    have h := exchangeable_sampling_error hn (μ n) (hμ n) f hf hb e
    rw [abs_sub_comm] at h
    have he : ∀ i, e i = ⟨q i, hv i⟩ := fun i => rfl
    simp_rw [he] at h
    simpa only [sampleProduct, dite_eq_left hv, A] using h
  have hd : Tendsto (fun n => sampleProduct μ f q n - ∫ x, A n x ∂(μ n)) atTop (𝓝 0) := by
    rw [tendsto_iff_norm_sub_tendsto_zero]
    simp only [sub_zero, Real.norm_eq_abs]
    exact squeeze_zero' (Eventually.of_forall fun n => abs_nonneg _) herr
      ((sampling_error_tendsto r).comp hdim)
  simpa only [sub_add_cancel, zero_add] using hd.add hAI

/-- Average of products within successive blocks of d coordinates. -/
def blockProductAverage {n d : ℕ} (f : Fin d → E → ℝ) (x : Fin (n * d) → E) : ℝ :=
  (∑ j : Fin n, ∏ a, f a (x (finProdFinEquiv (j, a)))) / n

lemma integral_blockProductAverage {n d : ℕ} (hn : 0 < n)
    (μ : Measure (Fin (n * d) → E)) [IsProbabilityMeasure μ] (hμ : Exchangeable μ)
    (f : Fin d → E → ℝ) (hf : ∀ a, Measurable (f a)) (hb : ∀ a x, |f a x| ≤ 1) :
    (∫ x, blockProductAverage f x ∂μ) =
      ∫ x, ∏ a, f a (x (finProdFinEquiv (⟨0, hn⟩, a))) ∂μ := by
  classical
  let e : Fin n → (Fin d ↪ Fin (n * d)) := fun j =>
    ⟨fun a => finProdFinEquiv (j, a), fun a b h => (Prod.mk.inj (finProdFinEquiv.injective h)).2⟩
  have he : ∀ j a, e j a = finProdFinEquiv (j, a) := fun j a => rfl
  have hi : ∀ j : Fin n, Integrable (fun x => ∏ a, f a (x (finProdFinEquiv (j, a)))) μ := by
    intro j
    exact Integrable.of_bound (Finset.measurable_prod _ fun a _ =>
      (hf a).comp (measurable_pi_apply _)).aestronglyMeasurable 1
      (Eventually.of_forall fun x => by simpa only [Real.norm_eq_abs] using abs_prod_le_one _ (fun a => hb a _))
  have heq : ∀ j : Fin n,
      (∫ x, ∏ a, f a (x (finProdFinEquiv (j, a))) ∂μ) =
        ∫ x, ∏ a, f a (x (finProdFinEquiv (⟨0, hn⟩, a))) ∂μ := by
    intro j
    have h := integral_prod_embedding μ hμ f hf (e j) (e ⟨0, hn⟩)
    simp_rw [he] at h
    exact h
  unfold blockProductAverage
  rw [integral_div, integral_finsetSum _ (fun j _ => hi j)]
  simp_rw [heq]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp

/-- If a block limit exists, its bounded product moments factorize. -/
theorem exchangeable_block_factorization {d : ℕ} (hd : 0 < d)
    (μ : ∀ n, Measure (Fin (n * d) → E)) [∀ n, IsProbabilityMeasure (μ n)]
    (hμ : ∀ n, Exchangeable (μ n)) (f : Fin d → E → ℝ)
    (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ 1) (a : Fin d → ℝ)
    (havg : ∀ i, Programs.CvP μ (fun n x => (∑ j, f i (x j)) / (n * d : ℕ)) (a i))
    {b : ℝ} (hblock : Programs.CvP μ (fun _ x => blockProductAverage f x) b) :
    b = ∏ i, a i := by
  have hdim : Tendsto (fun n : ℕ => n * d) atTop atTop :=
    tendsto_atTop_mono (fun n => Nat.le_mul_of_pos_right n hd) tendsto_id
  have hsample := exchangeable_product_limit hdim μ hμ f hf hb a havg Fin.val Fin.val_injective
  have hm : ∀ n, Measurable (fun x : Fin (n * d) → E => blockProductAverage f x) := fun n =>
    (Finset.measurable_sum _ fun j _ => Finset.measurable_prod _ fun a _ =>
      (hf a).comp (measurable_pi_apply _)).div_const _
  have hbound : ∀ n (x : Fin (n * d) → E), |blockProductAverage f x| ≤ 1 := fun n x =>
    abs_average_le_one _ (fun j => abs_prod_le_one _ (fun a => hb a _))
  have hInt := integral_tendsto_of_cvp μ (fun _ x => blockProductAverage f x) hm zero_le_one hbound hblock
  have heq : (fun n => ∫ x, blockProductAverage f x ∂(μ n)) =ᶠ[atTop] sampleProduct μ f Fin.val := by
    filter_upwards [eventually_ge_atTop 1] with n hn
    have hnp : 0 < n := hn
    have hv : ∀ a : Fin d, (a : ℕ) < n * d := fun a => a.isLt.trans_le (Nat.le_mul_of_pos_left d hnp)
    rw [sampleProduct, dite_eq_left hv, integral_blockProductAverage hnp (μ n) (hμ n) f hf hb]
    congr 1
  exact tendsto_nhds_unique (hInt.congr' heq) hsample

#print axioms exchangeable_sampling_error
#print axioms exchangeable_product_limit
#print axioms exchangeable_block_factorization

end TensorEngine.Blocks
