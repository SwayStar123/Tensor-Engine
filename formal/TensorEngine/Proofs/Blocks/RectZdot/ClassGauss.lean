/- Rectangular-class Ż: the Gaussian parts of the class. The Gaussian part of the pair (t; c, a) is the Cholesky
   combination of the coordinates (u; c, a) of t's class with the channel-a factor over √(dI w) (`eGauss_pair`), so the
   Gaussian part of channel c of the output of t (`bGauss`) is linear in the row (`plx_bGauss`) with the covariance
   `cGram` after standardisation (`cov_bGauss`). The class Gaussians `cXi` are then a Gram-Schmidt recursion in the L²
   module (`rect_class_gs_xi`). -/
import TensorEngine.Proofs.Blocks.RectZdot.ClassGS
import TensorEngine.Proofs.Blocks.RectZdot.Factor
import TensorEngine.Proofs.Blocks.RectZdot.Profile

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-! ### The Gaussian part of a pair -/

/-- The embedded Cholesky entry of a pair class is the channel-a entry over √(dI w). -/
lemma pg_pair (hPL : BlockPL S) (hlab : LabInj S) {K t : ℕ} (ht : t < K) (c a : Fin D)
    (hc : (c : ℕ) < S.outD t) (ha : (a : ℕ) < S.inD t) {u : ℕ} (hut : u ≤ t) :
    GenX.pg (rθ S K) 0 (eIdx t c a) (eIdx u c a) = (Real.sqrt (S.dI (S.mat t)))⁻¹ * bChol S K a t u := by
  rw [pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) (jointPL_eφ S hPL) (eIdx_lt ht c a)
    ((strictMono_eIdx c a).monotone hut), chol_pair S hlab c a hc ha t u ht rfl]

/-- **The Gaussian part of a pair.** -/
lemma eGauss_pair (hPL : BlockPL S) (hlab : LabInj S) {K t : ℕ} (ht : t < K) (c a : Fin D)
    (hc : (c : ℕ) < S.outD t) (ha : (a : ℕ) < S.inD t) (δ : Fin (K * (D * D)) → ℝ) {m : ℕ} (hm : t < m) :
    eGauss S K (eIdx t c a) δ = (Real.sqrt (S.dI (S.mat t)))⁻¹ *
      ∑ u : Fin m, if cls S.mat S.tr u = cls S.mat S.tr t then bChol S K a t u * rd δ (eIdx u c a) else 0 := by
  rw [eGauss_eq S (eIdx_lt ht c a) δ,
    sum_pair S hlab c a t (fun s => GenX.pg (rθ S K) 0 (eIdx t c a) s * eg δ s),
    sum_fin_upto (f := fun u => if cls S.mat S.tr u = cls S.mat S.tr t then bChol S K a t u * rd δ (eIdx u c a)
      else 0) hm (fun u hu => by simp only [bChol, cholRec_gt _ _ hu, zero_mul, ite_self]),
    if_pos rfl, mul_add, Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun u _ => ?_
    split_ifs with hu
    · rw [pg_pair S hPL hlab ht c a hc ha u.isLt.le, mul_assoc]
      rfl
    · rw [mul_zero]
  · rw [pg_pair S hPL hlab ht c a hc ha le_rfl, mul_assoc]
    rfl

/-- The Gaussian part of channel c of the output of t, from the coordinates (u; c, a). -/
lemma bGauss_formula (hPL : BlockPL S) (hlab : LabInj S) {K t : ℕ} (ht : t < K) (c : Fin D)
    (hc : (c : ℕ) < S.outD t) (δ : Fin (K * (D * D)) → ℝ) {m : ℕ} (hm : t < m) :
    bGauss S K t c δ = (Real.sqrt (S.dI (S.mat t)))⁻¹ * ∑ a : Fin (S.inD t), ∑ u : Fin m,
      if cls S.mat S.tr u = cls S.mat S.tr t then bChol S K (S.chI t a) t u * rd δ (eIdx u c (S.chI t a)) else 0 := by
  unfold bGauss
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => eGauss_pair S hPL hlab ht c (S.chI t a) hc a.isLt δ hm

/-! ### Linear forms of the row -/

lemma plx_rd (N e : ℕ) : Plx fun ξ : Fin N → ℝ => rd ξ e := by
  by_cases h : e < N
  · simp only [rd, dif_pos h]
    exact plx_coord _
  · simp only [rd, dif_neg h]
    exact plx_const 0

lemma plx_eGauss (K e : ℕ) : Plx fun ξ : Fin (K * (D * D)) → ℝ => eGauss S K e ξ := by
  unfold eGauss
  refine LocPL.finset_sum _ fun u _ => ?_
  by_cases h : (u : ℕ) ≤ e ∧ cls (eMat S) (eTr S) u = cls (eMat S) (eTr S) e
  · simp only [h, and_self, if_true]
    exact (plx_const _).mul (plx_coord u)
  · simp only [h, if_false]
    exact plx_const 0

lemma plx_bGauss (K t : ℕ) (b : Fin D) : Plx fun ξ : Fin (K * (D * D)) → ℝ => bGauss S K t b ξ := by
  unfold bGauss
  exact LocPL.finset_sum _ fun a _ => plx_eGauss S K _

lemma plx_cXi (K k : ℕ) (b : Fin D) (t : ℕ) : Plx fun ξ : Fin (K * (D * D)) → ℝ => cXi S K k b ξ t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have h : (fun ξ : Fin (K * (D * D)) → ℝ => cXi S K k b ξ t) = fun ξ => (cChol S K k t t)⁻¹ *
      (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K t b ξ
        - ∑ u : Fin t, if cls S.mat S.tr u = cls S.mat S.tr t then cChol S K k t u * cXi S K k b ξ u else 0) :=
    funext fun ξ => by rw [cXi.eq_1]
  rw [h]
  refine (plx_const _).mul (((plx_const _).mul (plx_bGauss S K t b)).sub (LocPL.finset_sum _ fun u _ => ?_))
  by_cases hu : cls S.mat S.tr u = cls S.mat S.tr t
  · simp only [hu, if_true]
    exact (plx_const _).mul (ih u u.isLt)
  · simp only [hu, if_false]
    exact plx_const 0

/-! ### Second moments of linear forms -/

/-- E[(Σ_i x_i ξ_(ι i))(Σ_i y_i ξ_(ι i))] = Σ_i x_i y_i for distinct coordinates. -/
lemma integral_lin_rd {N : ℕ} {α : Type*} [Fintype α] (ι : α → ℕ) (hι : Function.Injective ι) (hN : ∀ i, ι i < N)
    (x y : α → ℝ) :
    ∫ ξ, (∑ i, x i * rd ξ (ι i)) * (∑ i, y i * rd ξ (ι i)) ∂(stdPi N) = ∑ i, x i * y i := by
  have hint : ∀ i j, Integrable (fun ξ : Fin N → ℝ => rd ξ (ι i) * rd ξ (ι j)) (stdPi N) :=
    fun i j => integrable_mul_plx (plx_rd N _) (plx_rd N _)
  have e1 : ∀ ξ : Fin N → ℝ, (∑ i, x i * rd ξ (ι i)) * (∑ i, y i * rd ξ (ι i))
      = ∑ i, ∑ j, x i * y j * (rd ξ (ι i) * rd ξ (ι j)) := fun ξ => by
    rw [Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp only [e1]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).const_mul _]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => (hint i j).const_mul _]
  simp only [integral_const_mul, integral_rd_mul_rd]
  rw [Finset.sum_eq_single i]
  · simp [hN i]
  · intro j _ hji
    have : ¬ ι i = ι j := fun h => hji (hι h).symm
    simp [this]
  · simp

/-! ### The covariance of the Gaussian parts is the class Gram -/

lemma sum_castLE_congr {n m : ℕ} (h : n = m) (hn : n ≤ D) (hm : m ≤ D) (G : Fin D → ℝ) :
    ∑ a : Fin n, G (Fin.castLE hn a) = ∑ a : Fin m, G (Fin.castLE hm a) := by
  subst h
  rfl

/-- The Gaussian part of channel c of the output of an opposite use is a linear form of the pair coordinates. -/
lemma bGauss_eq_lin (hPL : BlockPL S) (hlab : LabInj S) {K k t : ℕ} (hk : k < K) (ht : t < k) (hto : OppUse S t k)
    (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    bGauss S K t (S.chI k b) ξ = ∑ q : Fin (S.outD k) × Fin k,
      ((Real.sqrt (S.dI (S.mat k)))⁻¹ *
        if cls S.mat S.tr q.2 = cls S.mat S.tr t then bChol S K (S.chO k q.1) t q.2 else 0)
        * rd ξ (eIdx q.2 (S.chI k b) (S.chO k q.1)) := by
  obtain ⟨hout, hin⟩ := S.dims_of_opp hto
  have hmat := ((cls_eq_opp_iff S.mat S.tr).1 hto).1
  rw [bGauss_formula S hPL hlab (ht.trans hk) (S.chI k b) (by rw [hout]; exact b.isLt) ξ ht, hmat,
    sum_castLE_congr hin (S.inD_le t) (S.outD_le k)
      (fun a'' => ∑ u : Fin k, if cls S.mat S.tr u = cls S.mat S.tr t then
        bChol S K a'' t u * rd ξ (eIdx u (S.chI k b) a'') else 0),
    Fintype.sum_prod_type, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun u _ => ?_
  split_ifs <;> ring

lemma eIdx_chan_injective {k : ℕ} (c : Fin D) :
    Function.Injective fun q : Fin (S.outD k) × Fin k => eIdx (q.2 : ℕ) c (S.chO k q.1) := by
  intro q q' h
  obtain ⟨h1, -, h3⟩ := eIdx_injective h
  exact Prod.ext (Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ h3))) (Fin.ext h1)

/-- **The covariance of the Gaussian parts.** -/
lemma integral_bGauss_mul (hPL : BlockPL S) (hlab : LabInj S) {K k t j : ℕ} (hk : k < K) (ht : t < k) (hj : j < k)
    (hto : OppUse S t k) (hjo : OppUse S j k) (b : Fin (S.inD k)) :
    ∫ ξ, bGauss S K t (S.chI k b) ξ * bGauss S K j (S.chI k b) ξ ∂(stdPi (K * (D * D)))
      = ((S.dI (S.mat k) : ℕ) : ℝ)⁻¹ * ∑ a : Fin (S.outD k), bGram S K (S.chO k a) t j := by
  have hcls : cls S.mat S.tr t = cls S.mat S.tr j := hto.trans hjo.symm
  simp only [bGauss_eq_lin S hPL hlab hk ht hto b, bGauss_eq_lin S hPL hlab hk hj hjo b]
  rw [integral_lin_rd (fun q : Fin (S.outD k) × Fin k => eIdx (q.2 : ℕ) (S.chI k b) (S.chO k q.1))
    (eIdx_chan_injective S _) (fun q => eIdx_lt (q.2.isLt.trans hk) _ _), Fintype.sum_prod_type,
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [bGram_eq_sum S hPL K (S.chO k a) hcls ht, Finset.mul_sum]
  refine Finset.sum_congr rfl fun u _ => ?_
  have hd : (Real.sqrt (S.dI (S.mat k)))⁻¹ * (Real.sqrt (S.dI (S.mat k)))⁻¹ = ((S.dI (S.mat k) : ℕ) : ℝ)⁻¹ := by
    rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  by_cases hu : cls S.mat S.tr u = cls S.mat S.tr t
  · simp only [hu, hcls, if_true]
    rw [← hd]
    ring
  · simp [hu]

/-- `cholRec` of a class reads the Gram entries of that class only. -/
lemma cholRec_congr_class {M : ℕ} (c : ℕ → Fin M) {Γ Γ' : ℕ → ℕ → ℝ} (w : Fin M) (n : ℕ)
    (h : ∀ a b, a < n → b < n → c a = w → c b = w → Γ a b = Γ' a b) :
    ∀ a < n, c a = w → ∀ s, cholRec c Γ a s = cholRec c Γ' a s := by
  intro a
  induction a using Nat.strong_induction_on with
  | _ a iha =>
  intro han hcw s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s a with h1 | rfl | h1
  · by_cases hm : c s = c a
    · have hsw : c s = w := hm.trans hcw
      rw [cholRec_lt_same c Γ h1 hm, cholRec_lt_same c Γ' h1 hm, h a s han (h1.trans han) hcw hsw,
        iha s h1 (h1.trans han) hsw s]
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [iha s h1 (h1.trans han) hsw t, ihs t t.isLt]
    · rw [cholRec_lt_ne c Γ h1 hm, cholRec_lt_ne c Γ' h1 hm]
  · rw [cholRec_diag, cholRec_diag, h s s han han hcw hcw]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [ihs t t.isLt]
  · rw [cholRec_gt c Γ h1, cholRec_gt c Γ' h1]

/-- The Gram of the standardised Gaussian parts of the opposite uses is the class Gram. -/
lemma gram_xi (hPL : BlockPL S) (hlab : LabInj S) {K k t j : ℕ} (hk : k < K) (ht : t < k) (hj : j < k)
    (hto : OppUse S t k) (hjo : OppUse S j k) (b : Fin (S.inD k)) :
    ∫ ξ, (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K t (S.chI k b) ξ) *
        (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K j (S.chI k b) ξ) ∂(stdPi (K * (D * D)))
      = cGram S K k t j := by
  have e : ∀ ξ : Fin (K * (D * D)) → ℝ,
      (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K t (S.chI k b) ξ) *
        (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K j (S.chI k b) ξ)
      = (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k)) ^ 2 *
        (bGauss S K t (S.chI k b) ξ * bGauss S K j (S.chI k b) ξ) := fun ξ => by ring
  simp only [e]
  rw [integral_const_mul, integral_bGauss_mul S hPL hlab hk ht hj hto hjo b]
  unfold cGram bGram
  rcases Nat.eq_zero_or_pos (S.outD k) with h0 | hpos
  · simp [h0]
  · have hd : (0 : ℝ) < S.dI (S.mat k) := by exact_mod_cast S.dI_pos (s := k) (a := S.chO k ⟨0, hpos⟩) (b := S.chI k b) (by show (0 : ℕ) < S.outD k; exact hpos) b.isLt
    rw [div_pow, Real.sq_sqrt hd.le, Real.sq_sqrt (Nat.cast_nonneg _)]
    field_simp

/-! ### The class Gaussians are a Gram-Schmidt recursion -/

/-- The standardised Gaussian parts and the class Gaussians as elements of the L² module. -/
def xiPL (K k : ℕ) (b : Fin D) (t : ℕ) : plSub (K * (D * D)) :=
  ⟨fun ξ => Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K t b ξ,
    (plx_const _).mul (plx_bGauss S K t b)⟩

/-- **The class Gaussians at an input channel are orthonormal or zero** (no pivot hypothesis). -/
theorem cXi_orth0 (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (b : Fin (S.inD k)) {t u : ℕ}
    (ht : t < k) (hu : u < k) (hto : OppUse S t k) (huo : OppUse S u k) :
    ∫ ξ, cXi S K k (S.chI k b) ξ t * cXi S K k (S.chI k b) ξ u ∂(stdPi (K * (D * D)))
      = if t = u ∧ cChol S K k t t ≠ 0 then 1 else 0 := by
  let D' : ℕ → plSub (K * (D * D)) := fun s => ⟨fun ξ => cXi S K k (S.chI k b) ξ s, plx_cXi S K k (S.chI k b) s⟩
  have hgram : ∀ a b' : ℕ, a < k → b' < k → cls S.mat S.tr a = oppClass S.mat S.tr k →
      cls S.mat S.tr b' = oppClass S.mat S.tr k →
      gramB (l2Form (K * (D * D))) (xiPL S K k (S.chI k b)) a b' = cGram S K k a b' := by
    intro a b' ha hb' hac hbc
    exact gram_xi S hPL hlab hk ha hb' hac hbc b
  have hchol := cholRec_congr_class (cls S.mat S.tr) (oppClass S.mat S.tr k) k hgram
  have hD : ∀ s < k, cls S.mat S.tr s = oppClass S.mat S.tr k →
      D' s = (cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (xiPL S K k (S.chI k b))) s s)⁻¹ •
        (xiPL S K k (S.chI k b) s - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (xiPL S K k (S.chI k b))) s t • D' t else 0 :
            plSub (K * (D * D)))) := by
    intro s hs hsc
    apply Subtype.ext
    funext ξ
    simp only [D', xiPL, Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, Submodule.coe_sub, Pi.sub_apply,
      Submodule.coe_sum, Finset.sum_apply, cXi.eq_1 S K k (S.chI k b) ξ s, hchol s hs hsc s]
    refine congrArg₂ (· * ·) rfl (congrArg₂ (· - ·) rfl (Finset.sum_congr rfl fun c _ => ?_))
    split_ifs with h
    · simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, hchol s hs hsc c]
      rfl
    · rfl
  have h := gs_orth_class (l2Form (K * (D * D))) (cls S.mat S.tr) (xiPL S K k (S.chI k b)) l2Form_symm
    l2Form_nonneg (k := k) (w := oppClass S.mat S.tr k) D' hD t ht hto u hu huo
  rw [l2Form_apply, hchol t ht hto t] at h
  exact h

/-- **The class-normalised recursion is Gram-Schmidt** (no nondegeneracy): the directions D^C are orthonormal for
    (1/outD) Σ_a E and the class Gaussians ξ^C(b) (`cXi`) standard and uncorrelated at every input channel b, except
    that a use with a zero class pivot has a zero direction and a zero Gaussian. -/
theorem rect_class_gs (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    (∀ t u : Fin k, OppUse S t k → OppUse S u k →
      (∑ a : Fin (S.outD k), ∫ ξ, cDir S K k (S.chO k a) ξ t * cDir S K k (S.chO k a) ξ u ∂(stdPi (K * (D * D))))
          / S.outD k = if t = u ∧ cChol S K k t t ≠ 0 then 1 else 0) ∧
    (∀ (b : Fin (S.inD k)) (t u : Fin k), OppUse S t k → OppUse S u k →
      ∫ ξ, cXi S K k (S.chI k b) ξ t * cXi S K k (S.chI k b) ξ u ∂(stdPi (K * (D * D)))
        = if t = u ∧ cChol S K k t t ≠ 0 then 1 else 0) := by
  refine ⟨fun t u hto huo => ?_, fun b t u hto huo => ?_⟩
  · rw [cDir_orth0 S hPL K k (hto.trans huo.symm)]
    simp only [Fin.val_inj]
  · rw [cXi_orth0 S hPL hlab hk b t.isLt u.isLt hto huo]
    simp only [Fin.val_inj]

end TensorEngine.Blocks
