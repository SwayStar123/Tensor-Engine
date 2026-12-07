/- The limit of the Borel VarDim theorems is the real-ratio recursion's Gaussian expectation (gaps G5a, G9).

   At ratios ρ > 0 the limit law μ^ρ of the padded program (class scales σ_c = √(ρ_w/ρ_s), cross factors
   θ_k = √(ρ_in/ρ_out)) is the law of `zRow` = Ẑ + Ż. By induction on the instructions, on full rows: the rows of
   Ẑ + Ż are a.s. the real recursion's rows `Spec.row` at the hats Ẑ, and Ẑ has the recursion's hat covariance
   (within a class Cov(Ẑ_a, Ẑ_b) = σ_c² E x_a x_b = t_a E X_a X_b, `integral_zHat_mul`; PSD as a covariance). The
   correction Ż_k is θ_k Σ_t a_t x_t for every solution a of the θ-normal equations (`dot_normal`); γ⁻¹ G⁺ b, rescaled
   by 1/σ_U, is one, since b lies in the range of G and θ_k σ_k = γ_k⁻¹ σ_U (`localTheta_mul`). Hence
   E_μ^ρ ψ_c = `S.realLimit ρ c ψ` for every Borel ψ and every test class of the gates (`integral_limLaw_eq_realLimit`);
   no continuity of φ or ψ is used. -/
import TensorEngine.Proofs.Programs.Measurable.IdentifyAdjoint
import TensorEngine.Proofs.VardimRate.BorelRate

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable

variable {C : Type} (S : Spec C)

/-- The class scale σ_c = √(ρ_w/ρ_s) at ratios ρ (w the window of c, s the source of its matrix). -/
def localScale (ρ : C → ℝ) (c : Fin (2 * S.M)) : ℝ := √(ρ (classWin S c) / ρ (S.source (classMat S c)))

/-- The cross scale θ_k = √(ρ_in/ρ_out) at ratios ρ (the windows of k's input and output, orientations tr). -/
def localTheta (tr : ℕ → Bool) (ρ : C → ℝ) (k : ℕ) : ℝ :=
  √(ρ (classWin S (cls S.mat tr k)) / ρ (classWin S (oppClass S.mat tr k)))

variable {S} {T : ℕ} {tr : ℕ → Bool} {ρ : C → ℝ}

lemma localScale_pos (hρ : ∀ c, 0 < ρ c) (c : Fin (2 * S.M)) : 0 < localScale S ρ c :=
  Real.sqrt_pos.2 (div_pos (hρ _) (hρ _))

lemma localTheta_pos (hρ : ∀ c, 0 < ρ c) (k : ℕ) : 0 < localTheta S tr ρ k :=
  Real.sqrt_pos.2 (div_pos (hρ _) (hρ _))

lemma localTheta_congr {a b : ℕ} (h : cls S.mat tr a = cls S.mat tr b) :
    localTheta S tr ρ a = localTheta S tr ρ b := by
  rw [localTheta, localTheta, h, GenX.oppClass_eq_of_cls S.mat tr h]

variable [Fintype C] [DecidableEq C]

/-- σ_a² = t_a. -/
lemma localScale_sq (htr : ∀ k < T, tr k = S.tr k) (hρ : ∀ c, 0 < ρ c) {a : ℕ} (ha : a < T) :
    localScale S ρ (cls S.mat tr a) ^ 2 = S.hatScale ρ a := by
  rw [localScale, Real.sq_sqrt (div_nonneg (hρ _).le (hρ _).le), classWin_cls_of_lt htr ha, classMat_cls]
  rfl

/-- θ_k σ_k = γ_k⁻¹ σ_U, U the class opposite to k. -/
lemma localTheta_mul (htr : ∀ k < T, tr k = S.tr k) (hρ : ∀ c, 0 < ρ c) {k : ℕ} (hk : k < T) :
    localTheta S tr ρ k * localScale S ρ (cls S.mat tr k) =
      (S.aspect ρ k)⁻¹ * localScale S ρ (oppClass S.mat tr k) := by
  rw [localTheta, localScale, localScale, classWin_cls_of_lt htr hk, classWin_opp_of_lt htr hk, classMat_cls,
    classMat_opp, Spec.aspect, inv_div]
  have ha := hρ (S.inputClass k)
  have hb := hρ (S.outputClass k)
  have e : ρ (S.inputClass k) / ρ (S.source (S.mat k)) =
      ρ (S.inputClass k) / ρ (S.outputClass k) * (ρ (S.outputClass k) / ρ (S.source (S.mat k))) := by
    field_simp
  rw [e, Real.sqrt_mul (div_nonneg ha.le hb.le), ← mul_assoc, Real.mul_self_sqrt (div_nonneg ha.le hb.le)]

/-- A sum over the earlier opposite uses is the sum over all earlier instructions of a function vanishing off them. -/
lemma sum_oppIdx {M : ℕ} {mat : ℕ → Fin M} {k : ℕ} (f : Fin k → ℝ)
    (hf : ∀ j : Fin k, cls mat tr j ≠ oppClass mat tr k → f j = 0) : ∑ t : oppIdx mat tr k, f t.1 = ∑ j, f j := by
  have h0 : ∑ j : {j : Fin k // ¬cls mat tr j = oppClass mat tr k}, f j = 0 := Fintype.sum_eq_zero _ fun j => hf j j.2
  rw [← Fintype.sum_subtype_add_sum_subtype (fun j : Fin k => cls mat tr j = oppClass mat tr k) f, h0, add_zero]

variable (S)

omit [Fintype C] in
lemma measurable_rowInput (P : MeasProgram S T) {k i : ℕ} (hi : i < T) :
    Measurable fun z : Fin k → ℝ => S.rowInput z i := by
  unfold Spec.rowInput
  refine (P.measurable i hi).comp (measurable_pi_iff.2 fun t => ?_)
  split_ifs
  exacts [measurable_pi_apply _, measurable_const, measurable_const]

omit [Fintype C] in
lemma measurable_row (P : MeasProgram S T) (a : ℕ → ℕ → ℝ) : ∀ k ≤ T, Measurable fun h : ℕ → ℝ => S.row a h k
  | 0, _ => measurable_const
  | k + 1, hk => by
    have ih := measurable_row P a k (by omega)
    exact (measurable_snoc k).comp (ih.prodMk ((measurable_pi_apply k).add
      (Finset.measurable_sum _ fun i _ => ((measurable_rowInput S P (by omega)).comp ih).const_mul _)))

lemma measurable_padHats (k : ℕ) : Measurable (padHats : EuclideanSpace ℝ (Fin k) → ℕ → ℝ) :=
  measurable_pi_iff.2 fun i => by
    unfold padHats
    split_ifs
    exacts [(measurable_pi_apply _).comp (WithLp.measurable_ofLp 2 _), measurable_const]

omit [Fintype C] in
lemma measurable_stageInput (P : MeasProgram S T) {k i : ℕ} (hk : k ≤ T) (hi : i < T) :
    Measurable fun v : EuclideanSpace ℝ (Fin k) => (S.stage ρ k).input S k i (padHats v) :=
  (measurable_rowInput S P hi).comp ((measurable_row S P _ k hk).comp (measurable_padHats k))

omit [Fintype C] in
lemma stageInput_congr {k : ℕ} (i : ℕ) {h h' : ℕ → ℝ} (hh : ∀ j < k, h j = h' j) :
    (S.stage ρ k).input S k i h = (S.stage ρ k).input S k i h' := by
  unfold Stage.input
  rw [S.row_congr (fun _ _ _ => rfl) hh]

section Bridge

variable (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T) (hρ : ∀ c, 0 < ρ c)
  {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
  (hT : TestClass S.mat tr (fun a => localScale S ρ (cls S.mat tr a)) (rowGate S T) (localTheta S tr ρ) Tc)

set_option hygiene false in
local notation "𝒁" => zRow S.mat tr (fun a => localScale S ρ (cls S.mat tr a)) (rowGate S T) (localTheta S tr ρ) T

set_option hygiene false in
local notation "𝑯" => zHat S.mat tr (fun a => localScale S ρ (cls S.mat tr a)) (rowGate S T) (localTheta S tr ρ) T

set_option hygiene false in
local notation "𝑿" => xRow S.mat tr (fun a => localScale S ρ (cls S.mat tr a)) (rowGate S T) (localTheta S tr ρ) T

variable (tr ρ) in
/-- The hats Ẑ of the limit row, zero from T on. -/
def hatVec (ξ : Fin T → ℝ) (t : ℕ) : ℝ := if t < T then 𝑯 t ξ else 0

variable (tr ρ) in
/-- The real recursion's rows at the hats Ẑ. -/
def hatRow (ξ : Fin T → ℝ) : Fin T → ℝ := S.row (S.stage ρ T).coef (hatVec S tr ρ ξ) T

omit [Fintype C] in
lemma measurable_hats (k : ℕ) : Measurable fun ξ : Fin T → ℝ => WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ :=
  (WithLp.measurable_toLp 2 _).comp (measurable_pi_iff.2 fun _ =>
    Finset.measurable_sum _ fun s _ => (measurable_pi_apply s).const_mul _)

omit [Fintype C] in
/-- The first k hats are a centred Gaussian vector; with stage k's second moments they have its law. -/
lemma map_hats {k : ℕ} (hk : k ≤ T)
    (hcov : ∀ i < k, ∀ j < k, ∫ ξ, 𝑯 i ξ * 𝑯 j ξ ∂stdPi T = (S.stage ρ k).cov i j) :
    (stdPi T).map (fun ξ => WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ) =
      multivariateGaussian 0 ((S.stage ρ k).hatCov k) := by
  have hm : Measurable fun ξ (j : Fin T) => 𝑯 j ξ :=
    measurable_pi_iff.2 fun j => Finset.measurable_sum _ fun s _ => (measurable_pi_apply s).const_mul _
  have := isGaussian_zHat (mat := S.mat) (tr := tr) (σ := fun a => localScale S ρ (cls S.mat tr a))
    (φ := rowGate S T) (θ := localTheta S tr ρ) T
  have h0 := (IsGaussian.hasGaussianLaw (hm.aemeasurable (μ := stdPi T))).map_fun
    (ContinuousLinearMap.pi fun t : Fin k => ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin T => ℝ)
      (Fin.castLE hk t))
  have hG : HasGaussianLaw (fun ξ => WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ) (stdPi T) := h0.toLp_pi 2
  refine map_toLp_eq_multivariateGaussian (fun t ξ => 𝑯 t ξ) hG (fun t => integral_zHat T t) ?_
    fun t l => hcov t t.isLt l l.isLt
  have hL2 (t : ℕ) : MemLp (𝑯 t) 2 (stdPi T) := memLp_finsetSum _ fun s _ => (memLp_coord s).const_mul _
  have h := posSemidef_gram (μ := stdPi T) (fun _ : Fin k => ()) (fun _ => 1) (fun _ => zero_le_one)
    (fun t ξ => 𝑯 t ξ) fun a b => (hL2 a).integrable_mul (hL2 b)
  convert h using 1
  ext a b
  simp [Stage.hatCov, hcov a a.isLt b b.isLt]

omit [Fintype C] in
/-- A function of the first k hats has the stage-k expectation. -/
lemma integral_hatVec_eq_expect {k : ℕ} (hk : k ≤ T)
    (hmap : (stdPi T).map (fun ξ => WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ) =
      multivariateGaussian 0 ((S.stage ρ k).hatCov k))
    (F : (ℕ → ℝ) → ℝ) (hF : ∀ h h', (∀ i < k, h i = h' i) → F h = F h')
    (hFm : Measurable fun v : EuclideanSpace ℝ (Fin k) => F (padHats v)) :
    ∫ ξ, F (hatVec S tr ρ ξ) ∂stdPi T = (S.stage ρ k).expect k F := by
  have he : ∀ ξ, F (hatVec S tr ρ ξ) = F (padHats (WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ)) := fun ξ =>
    hF _ _ fun i hi => by simp [hatVec, padHats, hi, hi.trans_le hk]
  simp_rw [he]
  rw [Stage.expect, ← hmap, integral_map (measurable_hats S k).aemeasurable hFm.aestronglyMeasurable]

omit [Fintype C] in
/-- Where the limit rows below k are the real rows, the prefixes of length i ≤ k are the stage-k rows. -/
lemma prefix_eq {k : ℕ} (hk : k ≤ T) {ξ : Fin T → ℝ}
    (hξ : ∀ t : Fin T, (t : ℕ) < k → 𝒁 ξ t = hatRow S tr ρ ξ t) {i : ℕ} (hi : i ≤ k) :
    (fun l : Fin i => 𝒁 ξ (Fin.castLE (hi.trans hk) l)) = S.row (S.stage ρ k).coef (hatVec S tr ρ ξ) i := by
  funext l
  rw [hξ _ (by simp only [Fin.val_castLE]; omega), hatRow, S.row_castLE,
    S.row_congr (fun j hj l => S.stage_coef_of_le ρ hk (hj.trans_le hi) l) fun _ _ => rfl]

omit [Fintype C] in
/-- There the inputs are x_i = σ_i X_i at the hats. -/
lemma xRow_eq {k : ℕ} (hk : k ≤ T) {ξ : Fin T → ℝ}
    (hξ : ∀ t : Fin T, (t : ℕ) < k → 𝒁 ξ t = hatRow S tr ρ ξ t) {i : ℕ} (hi : i ≤ k) (hiT : i < T) :
    𝑿 i ξ = localScale S ρ (cls S.mat tr i) * (S.stage ρ k).input S k i (hatVec S tr ρ ξ) := by
  rw [xRow, inp, dite_eq_left hiT.le, (S.stage ρ k).input_eq S hi, ← prefix_eq S hk hξ hi]
  simp only [rowGate, hiT, ↓reduceIte]

include htr P hρ hT

/-- The new hat covariances of stage k + 1 are those of Ẑ. -/
lemma integral_hat_mul_new {k : ℕ} (hk : k < T)
    (hrow : ∀ᵐ ξ ∂stdPi T, ∀ t : Fin T, (t : ℕ) < k → 𝒁 ξ t = hatRow S tr ρ ξ t)
    (hmap : (stdPi T).map (fun ξ => WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ) =
      multivariateGaussian 0 ((S.stage ρ k).hatCov k))
    {t l : ℕ} (htl : (t = k ∧ l ≤ k) ∨ (l = k ∧ t ≤ k)) :
    ∫ ξ, 𝑯 t ξ * 𝑯 l ξ ∂stdPi T = (S.stage ρ (k + 1)).cov t l := by
  have ht : t < T := by omega
  have hl : l < T := by omega
  have hm := measurable_rowGate S P
  rw [S.stage_succ_cov_new ρ k htl]
  refine (integral_zHat_mul hm hT (⟨t, ht⟩ : Fin T) ⟨l, hl⟩).trans ?_
  by_cases hc : S.sameClass t l
  · have hcls : cls S.mat tr t = cls S.mat tr l :=
      (cls_eq_iff _ _).2 ⟨hc.1, by rw [htr t ht, htr l hl]; exact hc.2⟩
    rw [ite_eq_left hcls, ite_eq_left hc, ← localScale_sq htr hρ ht, sq]
    have hae : ∀ᵐ ξ ∂stdPi T, 𝑿 t ξ * 𝑿 l ξ = localScale S ρ (cls S.mat tr t) * localScale S ρ (cls S.mat tr t) *
        ((S.stage ρ k).input S k t (hatVec S tr ρ ξ) * (S.stage ρ k).input S k l (hatVec S tr ρ ξ)) := by
      filter_upwards [hrow] with ξ hξ
      rw [xRow_eq S hk.le hξ (by omega) ht, xRow_eq S hk.le hξ (by omega) hl, ← hcls]
      ring
    rw [integral_congr_ae hae, integral_const_mul]
    refine congrArg _ (integral_hatVec_eq_expect S hk.le hmap
      (fun h => (S.stage ρ k).input S k t h * (S.stage ρ k).input S k l h)
      (fun _ _ hh => by rw [stageInput_congr S t hh, stageInput_congr S l hh]) ?_)
    exact (measurable_stageInput S P hk.le ht).mul (measurable_stageInput S P hk.le hl)
  · have hcls : cls S.mat tr t ≠ cls S.mat tr l := fun h => hc (by
      obtain ⟨h1, h2⟩ := (cls_eq_iff _ _).1 h
      exact ⟨h1, by rw [← htr t ht, ← htr l hl]; exact h2⟩)
    rw [ite_eq_right hcls, ite_eq_right hc]

/-- Instruction k's limit row is a.s. its real row: Ż_k = θ_k Σ_t a_t x_t at a = γ⁻¹ G⁺ b / σ_U. -/
lemma row_step {k : ℕ} (hk : k < T)
    (hrow : ∀ᵐ ξ ∂stdPi T, ∀ t : Fin T, (t : ℕ) < k → 𝒁 ξ t = hatRow S tr ρ ξ t)
    (hmap : (stdPi T).map (fun ξ => WithLp.toLp 2 fun t : Fin k => 𝑯 t ξ) =
      multivariateGaussian 0 ((S.stage ρ k).hatCov k)) :
    ∀ᵐ ξ ∂stdPi T, 𝒁 ξ ⟨k, hk⟩ = hatRow S tr ρ ξ ⟨k, hk⟩ := by
  have hm := measurable_rowGate S P
  obtain ⟨hsol, hpinv⟩ := dot_normal hm hT (fun _ _ h => localTheta_congr h) (⟨k, hk⟩ : Fin T)
  set σU := localScale S ρ (oppClass S.mat tr k)
  set σk := localScale S ρ (cls S.mat tr k)
  set θk := localTheta S tr ρ k
  set G := (S.stage ρ k).gram S k
  set b := (S.stage ρ k).cross S k
  have hσU : 0 < σU := localScale_pos hρ _
  have hσk : 0 < σk := localScale_pos hρ _
  have hθ : 0 < θk := localTheta_pos hρ k
  have hopp (j : ℕ) (hj : j < k) : cls S.mat tr j = oppClass S.mat tr k ↔ S.reverse k j := by
    rw [cls_eq_opp_iff, htr j (by omega), htr k hk]
    rfl
  have hscale (t : oppIdx S.mat tr k) : localScale S ρ (cls S.mat tr t) = σU := by rw [t.2]
  -- the Gram and cross entries of the opposite inputs
  have hC (t t' : oppIdx S.mat tr k) : ∫ ξ, 𝑿 t ξ * 𝑿 t' ξ ∂stdPi T = σU ^ 2 * G t.1 t'.1 := by
    have hae : ∀ᵐ ξ ∂stdPi T, 𝑿 t ξ * 𝑿 t' ξ = σU ^ 2 *
        ((S.stage ρ k).input S k t (hatVec S tr ρ ξ) * (S.stage ρ k).input S k t' (hatVec S tr ρ ξ)) := by
      filter_upwards [hrow] with ξ hξ
      rw [xRow_eq S hk.le hξ t.1.isLt.le (by omega), xRow_eq S hk.le hξ t'.1.isLt.le (by omega), hscale, hscale]
      ring
    rw [integral_congr_ae hae, integral_const_mul, integral_hatVec_eq_expect S hk.le hmap
      (fun h => (S.stage ρ k).input S k t h * (S.stage ρ k).input S k t' h)
      (fun _ _ hh => by rw [stageInput_congr S _ hh, stageInput_congr S _ hh])
      ((measurable_stageInput S P hk.le (by omega)).mul (measurable_stageInput S P hk.le (by omega)))]
    simp only [G, Stage.gram, Matrix.of_apply,
      ite_eq_left (And.intro ((hopp t t.1.isLt).1 t.2) ((hopp t' t'.1.isLt).1 t'.2))]
  have hb (t : oppIdx S.mat tr k) : ∫ ξ, 𝑯 t ξ * 𝑿 k ξ ∂stdPi T = σk * b t.1 := by
    have hae : ∀ᵐ ξ ∂stdPi T, 𝑯 t ξ * 𝑿 k ξ =
        σk * (hatVec S tr ρ ξ t * (S.stage ρ k).input S k k (hatVec S tr ρ ξ)) := by
      filter_upwards [hrow] with ξ hξ
      rw [xRow_eq S hk.le hξ le_rfl hk, hatVec, ite_eq_left (by omega : (t : ℕ) < T)]
      ring
    rw [integral_congr_ae hae, integral_const_mul, integral_hatVec_eq_expect S hk.le hmap
      (fun h => h t * (S.stage ρ k).input S k k h) (fun _ _ hh => by rw [hh t t.1.isLt, stageInput_congr S _ hh])
      (((measurable_pi_apply _).comp (measurable_padHats k)).mul (measurable_stageInput S P hk.le hk))]
    simp only [b, Stage.cross, ite_eq_left ((hopp t t.1.isLt).1 t.2)]
  simp only [hC, hb] at hsol hpinv
  -- b lies in the range of G
  set v := cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun t t' : oppIdx S.mat tr k => σU ^ 2 * G t.1 t'.1) *ᵥ
    θk • fun t : oppIdx S.mat tr k => σk * b t.1
  have hw : b = G *ᵥ fun j =>
      if h : cls S.mat tr j = oppClass S.mat tr k then σU ^ 2 / (θk * σk) * v ⟨j, h⟩ else 0 := by
    funext i
    by_cases hi : S.reverse k i
    · have hpi := congrFun hpinv ⟨i, (hopp i i.isLt).2 hi⟩
      simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.smul_apply, smul_eq_mul] at hpi
      rw [Matrix.mulVec, dotProduct,
        ← sum_oppIdx _ fun j hj => by rw [dite_eq_right_of_eq_false (eq_false hj), mul_zero]]
      calc b i = (θk * σk)⁻¹ * ∑ t : oppIdx S.mat tr k, σU ^ 2 * G i t.1 * v t := by
            rw [hpi]
            field_simp
        _ = _ := by
            rw [mul_sum]
            exact sum_congr rfl fun t _ => by
              rw [dite_eq_left t.2, Subtype.coe_eta]
              field_simp
    · rw [Matrix.mulVec, dotProduct]
      simp only [b, Stage.cross, ite_eq_right hi]
      exact (sum_eq_zero fun j _ => by rw [show G i j = 0 from (S.stage ρ k).gram_row_eq_zero S hi j, zero_mul]).symm
  have hG := (S.stage ρ k).gram_isSelfAdjoint S k
  have hGa : G *ᵥ (S.stage ρ k).coefVec S ρ k = (S.aspect ρ k)⁻¹ • b := mulVec_cfc_inv_normal hG hw _
  have ha0 (j : Fin k) (hj : cls S.mat tr j ≠ oppClass S.mat tr k) : (S.stage ρ k).coefVec S ρ k j = 0 := by
    have hG0 : ∀ l, G j l = 0 := (S.stage ρ k).gram_row_eq_zero S fun h => hj ((hopp j j.isLt).2 h)
    rw [Stage.coefVec, Pi.smul_apply, cfc_inv_mulVec_eq_zero hG hG0 b, smul_zero]
  -- the real coefficients, rescaled, solve the θ-normal equations
  have hdot := hsol (fun t => (S.stage ρ k).coefVec S ρ k t.1 / σU) (funext fun t => by
    have h1 := congrFun hGa t.1
    simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.smul_apply, smul_eq_mul] at h1 ⊢
    have h2 : ∑ t' : oppIdx S.mat tr k, σU ^ 2 * G t.1 t'.1 * ((S.stage ρ k).coefVec S ρ k t'.1 / σU) =
        σU * ∑ j, G t.1 j * (S.stage ρ k).coefVec S ρ k j := by
      rw [← sum_oppIdx _ fun j hj => by rw [ha0 j hj, mul_zero], mul_sum]
      exact sum_congr rfl fun t' _ => by field_simp
    rw [h2, h1, ← mul_assoc θk, localTheta_mul htr hρ hk]
    ring)
  filter_upwards [hrow, hdot] with ξ hξ hd
  have e1 : hatRow S tr ρ ξ ⟨k, hk⟩ = hatVec S tr ρ ξ k +
      ∑ i : Fin k, (S.stage ρ k).coefVec S ρ k i * (S.stage ρ k).input S k i (hatVec S tr ρ ξ) := by
    rw [hatRow, show (⟨k, hk⟩ : Fin T) = Fin.castLE hk (Fin.last k) from Fin.ext rfl, S.row_castLE, Spec.row,
      Fin.snoc_last]
    refine congrArg _ (sum_congr rfl fun i _ => ?_)
    rw [S.stage_coef_of_le _ hk (Nat.lt_succ_self k), S.stage_succ_coef, ite_eq_left rfl, dite_eq_left i.isLt,
      Stage.input, S.row_congr (fun j hj l => S.stage_coef_of_le _ hk.le hj l) fun _ _ => rfl]
  rw [e1, ← sub_add_cancel (𝒁 ξ ⟨k, hk⟩) (𝑯 k ξ), hd, hatVec, ite_eq_left hk, add_comm,
    ← sum_oppIdx _ fun j hj => by rw [ha0 j hj, zero_mul]]
  refine congrArg _ (sum_congr rfl fun t _ => ?_)
  rw [xRow_eq S hk.le hξ t.1.isLt.le (by omega), hscale]
  field_simp

/-- Up to every k ≤ T, the limit rows are a.s. the real rows at the hats Ẑ, and Ẑ has stage k's covariance. -/
theorem hatRow_agree : ∀ k ≤ T, (∀ᵐ ξ ∂stdPi T, ∀ t : Fin T, (t : ℕ) < k → 𝒁 ξ t = hatRow S tr ρ ξ t) ∧
    ∀ i < k, ∀ j < k, ∫ ξ, 𝑯 i ξ * 𝑯 j ξ ∂stdPi T = (S.stage ρ k).cov i j
  | 0, _ => ⟨ae_of_all _ fun _ t ht => absurd ht (Nat.not_lt_zero _), fun i hi => absurd hi (Nat.not_lt_zero _)⟩
  | k + 1, hk => by
    obtain ⟨hrow, hcov⟩ := hatRow_agree k (by omega)
    have hmap := map_hats S (by omega) hcov
    refine ⟨?_, fun i hi j hj => ?_⟩
    · filter_upwards [hrow, row_step S htr P hρ hT (by omega) hrow hmap] with ξ h1 h2 t ht
      rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht | ht
      · exact h1 t ht
      · obtain ⟨t, htT⟩ := t
        subst ht
        exact h2
    · by_cases hij : i < k ∧ j < k
      · rw [S.stage_cov_of_le ρ k.le_succ hij.1 hij.2]
        exact hcov i hij.1 j hij.2
      · exact integral_hat_mul_new S htr P hρ hT (by omega) hrow hmap (by omega)

/-- **The Borel limit is the real-ratio recursion**: at ratios ρ > 0, for a test class containing the gates and a
    Borel test ψ, E ψ_c under the limit law at σ_c = √(ρ_w/ρ_s), θ_k = √(ρ_in/ρ_out) is `S.realLimit ρ c ψ`. -/
theorem integral_limLaw_eq_realLimit (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Measurable ψ) :
    ∫ u, classTest S c ψ u ∂limLaw S.mat tr (fun a => localScale S ρ (cls S.mat tr a)) (rowGate S T)
      (localTheta S tr ρ) T = S.realLimit ρ c ψ := by
  obtain ⟨hrow, hcov⟩ := hatRow_agree S htr P hρ hT T le_rfl
  have hm := measurable_rowGate S P
  have hpad : ∀ ξ, padHats (WithLp.toLp 2 fun t : Fin T => 𝑯 t ξ) = hatVec S tr ρ ξ := fun ξ =>
    funext fun i => by simp [padHats, hatVec]
  have hrr : ∀ ξ, classTest S c ψ (hatRow S tr ρ ξ) = ψ (S.realRow ρ T c (WithLp.toLp 2 fun t : Fin T => 𝑯 t ξ)) :=
    fun ξ => by
      unfold Spec.realRow
      rw [classTest, hpad, hatRow]
  have hreal : Measurable fun h : EuclideanSpace ℝ (Fin T) => ψ (S.realRow ρ T c h) :=
    hψ.comp (measurable_pi_iff.2 fun t => by
      unfold Spec.realRow
      split_ifs
      exacts [(measurable_pi_apply t).comp ((measurable_row S P _ T le_rfl).comp (measurable_padHats T)),
        measurable_const])
  rw [limLaw_eq_map_zRow hm T, integral_map (measurable_zRow hm T).aemeasurable
    (measurable_classTest S c hψ).aestronglyMeasurable,
    integral_congr_ae (hrow.mono fun ξ hξ => congrArg (classTest S c ψ) (funext fun t => hξ t t.isLt))]
  simp_rw [hrr]
  rw [Spec.realLimit, ← map_hats S le_rfl hcov, integral_map (measurable_hats S T).aemeasurable
    hreal.aestronglyMeasurable]

end Bridge

omit [Fintype C] [DecidableEq C] in
lemma localScale_one (c : Fin (2 * S.M)) : localScale S (fun _ => 1) c = 1 := by simp [localScale]

omit [Fintype C] [DecidableEq C] in
lemma localTheta_one : localTheta S tr (fun _ => 1) = 1 := funext fun _ => by simp [localTheta]

/-- At unit ratios (square programs) the limit law at unit scales and cross factors is the real recursion's. -/
theorem integral_limLaw_one_eq_realLimit (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T)
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hT : TestClass S.mat tr (fun _ => 1) (rowGate S T) 1 Tc) (c : C)
    {ψ : (Fin T → ℝ) → ℝ} (hψ : Measurable ψ) :
    ∫ u, classTest S c ψ u ∂limLaw S.mat tr (fun _ => 1) (rowGate S T) 1 T = S.realLimit (fun _ => 1) c ψ := by
  have e : (fun a => localScale S (fun _ => 1) (cls S.mat tr a)) = fun _ => 1 := funext fun a => localScale_one S _
  have h := integral_limLaw_eq_realLimit S htr P (fun _ => one_pos) (by rwa [e, localTheta_one]) c hψ
  rwa [e, localTheta_one] at h

end TensorEngine.VardimReal.Forward
