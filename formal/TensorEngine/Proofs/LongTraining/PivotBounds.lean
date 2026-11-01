/- Gaussian row moments without inverse-pivot losses. -/
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.Degenerate.GS

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

section PositiveForm

variable {E : Type*} [AddCommGroup E] [Module ℝ E]
variable (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
variable (hB : ∀ x y, B x y = B y x) (hp : ∀ x, 0 ≤ B x x)

include hB hp in
/-- Cauchy--Schwarz for the possibly degenerate Gaussian second-moment form. -/
lemma positiveForm_cauchy (x y : E) : (B x y) ^ 2 ≤ B x x * B y y := by
  by_cases hy : B y y = 0
  · rw [Programs.psd_orth B hB hp hy x, hy]
    simp
  have hypos : 0 < B y y := lt_of_le_of_ne (hp y) (Ne.symm hy)
  have h := hp ((B y y) • x - (B x y) • y)
  simp only [map_sub, map_smul, LinearMap.sub_apply, LinearMap.smul_apply,
    smul_eq_mul] at h
  rw [hB y x] at h
  have hh : 0 ≤ B y y * (B x x * B y y - B x y ^ 2) := by nlinarith [h]
  exact sub_nonneg.mp ((mul_nonneg_iff_of_pos_left hypos).mp hh)

/-- The seminorm furnished by a positive bilinear form. -/
def positiveFormNorm (x : E) : ℝ := Real.sqrt (B x x)

lemma positiveFormNorm_nonneg (x : E) : 0 ≤ positiveFormNorm B x := Real.sqrt_nonneg _

include hp in
lemma positiveFormNorm_sq (x : E) : positiveFormNorm B x ^ 2 = B x x :=
  Real.sq_sqrt (hp x)

include hB hp in
lemma positiveForm_abs_le (x y : E) :
    |B x y| ≤ positiveFormNorm B x * positiveFormNorm B y := by
  calc |B x y| ≤ Real.sqrt (B x x * B y y) := Real.abs_le_sqrt (positiveForm_cauchy B hB hp x y)
    _ = positiveFormNorm B x * positiveFormNorm B y := Real.sqrt_mul (hp x) _

include hB hp in
lemma positiveFormNorm_add (x y : E) :
    positiveFormNorm B (x + y) ≤ positiveFormNorm B x + positiveFormNorm B y := by
  apply (Real.sqrt_le_left (add_nonneg (positiveFormNorm_nonneg B x)
    (positiveFormNorm_nonneg B y))).mpr
  have h := (le_abs_self (B x y)).trans (positiveForm_abs_le B hB hp x y)
  simp only [map_add, LinearMap.add_apply]
  rw [hB y x]
  nlinarith [positiveFormNorm_sq B hp x, positiveFormNorm_sq B hp y]

lemma positiveFormNorm_smul (c : ℝ) (x : E) :
    positiveFormNorm B (c • x) = |c| * positiveFormNorm B x := by
  unfold positiveFormNorm
  simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]
  rw [show c * (c * B x x) = c ^ 2 * B x x by ring,
    Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

lemma positiveFormNorm_zero : positiveFormNorm B 0 = 0 := by
  simp [positiveFormNorm]

include hB hp in
lemma positiveFormNorm_sum {ι : Type*} (s : Finset ι) (f : ι → E) :
    positiveFormNorm B (∑ i ∈ s, f i) ≤ ∑ i ∈ s, positiveFormNorm B (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [positiveFormNorm_zero]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact (positiveFormNorm_add B hB hp _ _).trans (add_le_add_right ih _)

end PositiveForm

/-- Gaussian L² seminorm, expressed with ordinary real integrals on pseudo-Lipschitz functions. -/
def gaussianL2 {k : ℕ} (f : plSub k) : ℝ := positiveFormNorm (l2Form k) f

lemma l2Form_symm {k : ℕ} (f g : plSub k) : l2Form k f g = l2Form k g f := by
  simp only [l2Form_apply]
  congr 1
  funext ξ
  ring

lemma l2Form_nonneg {k : ℕ} (f : plSub k) : 0 ≤ l2Form k f f :=
  integral_nonneg fun _ => mul_self_nonneg _

lemma gaussianL2_sq {k : ℕ} (f : plSub k) :
    gaussianL2 f ^ 2 = ∫ ξ, (f : (Fin k → ℝ) → ℝ) ξ * (f : (Fin k → ℝ) → ℝ) ξ ∂stdPi k :=
  positiveFormNorm_sq (l2Form k) l2Form_nonneg f

lemma gaussianL2_add {k : ℕ} (f g : plSub k) :
    gaussianL2 (f + g) ≤ gaussianL2 f + gaussianL2 g :=
  positiveFormNorm_add (l2Form k) l2Form_symm l2Form_nonneg f g

lemma gaussianL2_smul {k : ℕ} (c : ℝ) (f : plSub k) :
    gaussianL2 (c • f) = |c| * gaussianL2 f :=
  positiveFormNorm_smul (l2Form k) c f

section Row

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (hφ : JointPL φ)
include hφ

/-- The Gram--Schmidt row has a nonnegative residual even at a zero pivot.
    No bound on the parameters or their inverse pivots is needed. -/
lemma pivot_sq_and_row_sum {K k : ℕ} (hk : k < K) :
    (∫ ξ, resStar mat tr σ φ ψ K k ξ * resStar mat tr σ φ ψ K k ξ ∂stdPi k
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k ^ 2) ∧
    (∑ t : Fin k, if cls mat tr t = cls mat tr k then
        cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t ^ 2 else 0)
      ≤ gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k := by
  let θ := thetaStarG mat tr σ φ ψ K k
  have hXpl : ∀ a, Plx fun ξ => inpM σ φ θ k a (zG mat tr σ φ k θ ξ) := fun a => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a).pl_at
    exact LocPL.of_pl h
  have hDpl : ∀ s, Plx fun ξ => sg (stG mat tr σ φ k θ ξ) 1 s := fun s => by
    obtain ⟨L, p, h⟩ := (locPL_sg (locPL_stGM mat tr σ φ hφ k θ) 1 s).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub k := fun a => ⟨fun ξ => inpM σ φ θ k a (zG mat tr σ φ k θ ξ), hXpl a⟩
  let D : ℕ → plSub k := fun s => ⟨fun ξ => sg (stG mat tr σ φ k θ ξ) 1 s, hDpl s⟩
  have hΓ : gramB (l2Form k) X = gramG mat tr σ φ k θ := rfl
  have hgs := gs_bilin0 (l2Form k) (cls mat tr) X l2Form_symm l2Form_nonneg (u := k) D
    (fun s hs hc => by
      rw [hΓ]
      apply Subtype.ext
      funext ξ
      simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum,
        Pi.smul_apply, Pi.sub_apply, Finset.sum_apply, smul_eq_mul]
      rw [sg_dir_rec mat tr σ φ hs θ ξ, pg_star_inv mat tr σ ψ hφ hs hk
        ((cls_eq_iff mat tr).1 hc).1.symm]
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [hc]
      split_ifs with htc
      · rw [pg_star_chol mat tr σ ψ hφ hs t.isLt.le]
        simp [θ]
      · simp)
  let R := X k - ∑ t : Fin k, if cls mat tr t = cls mat tr k then
    cholRec (cls mat tr) (gramB (l2Form k) X) k t • D t else 0
  have hR : (R : (Fin k → ℝ) → ℝ) = resStar mat tr σ φ ψ K k := by
    funext ξ
    simp only [R, X, D, Submodule.coe_sub, Submodule.coe_sum, Pi.sub_apply, Finset.sum_apply]
    unfold resStar
    congr 1
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs <;> rfl
  refine ⟨?_, ?_⟩
  · have h := hgs.2.2.1 k le_rfl rfl
    change l2Form k R R = _ at h
    simpa only [l2Form_apply, hR, hΓ] using h
  · have h := l2Form_nonneg R
    have hres := hgs.2.2.2 k le_rfl rfl
    change l2Form k R R = _ at hres
    rw [hres] at h
    exact sub_nonneg.mp h

/-- Every Cholesky coefficient is at most the L² norm of its input, independently
    of all earlier pivot sizes. -/
lemma pivot_row_entry_le {K k t : ℕ} (hk : k < K) (ht : t ≤ k) :
    |cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t|
      ≤ Real.sqrt (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k) := by
  have hbes := (pivot_sq_and_row_sum mat tr σ φ ψ hφ hk).2
  rcases ht.lt_or_eq with hlt | rfl
  · by_cases hc : cls mat tr t = cls mat tr k
    · apply Real.abs_le_sqrt
      apply le_trans _ hbes
      have h := Finset.single_le_sum (f := fun u : Fin k => if cls mat tr u = cls mat tr k then
          cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k u ^ 2 else 0)
        (fun u _ => by split_ifs <;> positivity) (Finset.mem_univ (⟨t, hlt⟩ : Fin k))
      simpa [hc] using h
    · rw [cholRec_lt_ne (cls mat tr) _ hlt hc, abs_zero]
      exact Real.sqrt_nonneg _
  · rw [cholRec_diag, abs_of_nonneg (Real.sqrt_nonneg _)]
    refine Real.sqrt_le_sqrt (sub_le_self _ (Finset.sum_nonneg fun u _ => ?_))
    split_ifs <;> positivity

/-- The transpose correction coefficient is at most its residual pivot.  In
    particular normalizing it by that pivot does not lose a conditioning factor. -/
lemma zdotStar_abs_le_pivot {K k t : ℕ} (hk : k < K) (ht : t < k)
    (hc : cls mat tr t = oppClass mat tr k) :
    |pg (thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t| ≤
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k := by
  obtain ⟨L, p, hres⟩ := locPL_resStar mat tr σ ψ hφ K k
  let R : plSub k := ⟨resStar mat tr σ φ ψ K k, LocPL.of_pl hres⟩
  let Z : plSub k := ⟨fun ξ => ξ ⟨t, ht⟩, LocPL.of_pl (pseudoLipschitz_coord ⟨t, ht⟩)⟩
  have hZZ : l2Form k Z Z = 1 := by
    exact integral_coord_mul k ⟨t, ht⟩ ⟨t, ht⟩ |>.trans (by simp)
  have hRR := (pivot_sq_and_row_sum mat tr σ φ ψ hφ hk).1
  have hcs := positiveForm_cauchy (l2Form k) l2Form_symm l2Form_nonneg Z R
  rw [hZZ] at hcs
  change (∫ ξ, ξ ⟨t, ht⟩ * resStar mat tr σ φ ψ K k ξ ∂stdPi k) ^ 2 ≤
    1 * (∫ ξ, resStar mat tr σ φ ψ K k ξ * resStar mat tr σ φ ψ K k ξ ∂stdPi k) at hcs
  rw [hRR, one_mul] at hcs
  rw [zdotStar_eq_cov mat tr σ ψ hφ ht hc]
  have hnonneg : 0 ≤ cholRec (cls mat tr)
      (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k := by
    rw [cholRec_diag]
    exact Real.sqrt_nonneg _
  exact (abs_le_of_sq_le_sq hcs hnonneg)

/-- Reading a pivot at a later program stage does not change it. -/
lemma pivot_read_stage {K u s : ℕ} (hs : s < u) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 s s =
      cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s := by
  rw [pg_star_chol mat tr σ ψ hφ hs le_rfl]
  exact cholRec_congr (cls mat tr) s
    (fun c d hc hd => gramGM_stage mat tr σ hφ hs.le hc hd) s

/-- The residual keeps the same L² norm when evaluated in a larger Gaussian row. -/
lemma resU_second_moment {K u s : ℕ} (hs : s < u) (hsK : s < K) :
    (∫ ξ, resU mat tr σ φ ψ K u s ξ * resU mat tr σ φ ψ K u s ξ ∂stdPi u) =
      pg (thetaStarG mat tr σ φ ψ K u) 0 s s ^ 2 := by
  simp_rw [resU_eq_resStar mat tr σ φ ψ hφ hs]
  obtain ⟨L, p, hres⟩ := locPL_resStar mat tr σ ψ hφ K s
  rw [integral_restr hs.le (show Continuous (fun ξ =>
      resStar mat tr σ φ ψ K s ξ * resStar mat tr σ φ ψ K s ξ) from
      hres.continuous.mul hres.continuous),
    (pivot_sq_and_row_sum mat tr σ φ ψ hφ hsK).1,
    pivot_read_stage mat tr σ φ ψ hφ hs]

/-- Every Gaussian Gram--Schmidt direction has second moment at most one,
    including zero pivots and directions unused by subsequent instructions. -/
lemma direction_second_moment_le_one {K u s : ℕ} (hs : s < u) (hsK : s < K) :
    (∫ ξ, sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 s *
      sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 s ∂stdPi u) ≤ 1 := by
  simp_rw [sg_eq_lam_resU mat tr σ φ ψ hφ hs]
  simp_rw [show ∀ a b : ℝ, a * b * (a * b) = a ^ 2 * (b * b) from fun a b => by ring]
  rw [integral_const_mul, resU_second_moment mat tr σ φ ψ hφ hs hsK,
    pg_star_lam mat tr σ φ ψ hφ hs]
  split_ifs
  · by_cases h0 : pg (thetaStarG mat tr σ φ ψ K u) 0 s s = 0
    · simp [h0]
    · rw [inv_pow, inv_mul_cancel₀ (pow_ne_zero _ h0)]
  · norm_num

omit hφ in
/-- Gaussian coordinate functions have L² seminorm one. -/
lemma gaussianL2_coordinate {k : ℕ} (i : Fin k) :
    gaussianL2 (⟨fun ξ => ξ i, LocPL.of_pl (pseudoLipschitz_coord i)⟩ : plSub k) = 1 := by
  unfold gaussianL2 positiveFormNorm
  change Real.sqrt (∫ ξ, ξ i * ξ i ∂stdPi k) = 1
  rw [integral_coord_mul]
  simp

/-- A Gaussian G-variable has a polynomial second-moment bound in the instruction
    count.  The bound contains no inverse pivot, including for transpose reuse. -/
theorem gvar_second_moment_le {K u k : ℕ} (hu : u ≤ K) (hk : k < u) :
    (∫ ξ, zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨k, hk⟩ *
      zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨k, hk⟩ ∂stdPi u) ≤
      (2 * (k : ℝ) + 1) ^ 2 *
        gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k := by
  let θ := thetaStarG mat tr σ φ ψ K u
  let Γ := gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k
  let b := Real.sqrt Γ
  have hb : 0 ≤ b := Real.sqrt_nonneg _
  have hΓ : 0 ≤ Γ := integral_nonneg fun ξ => mul_self_nonneg _
  have hXpl : Plx (fun ξ => inpM σ φ θ u k (zG mat tr σ φ u θ ξ)) := by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ k).pl_at
    exact LocPL.of_pl h
  have hDpl : ∀ s, Plx (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s) := fun s => by
    obtain ⟨L, p, h⟩ := locPL_sg_star mat tr σ ψ hφ K u s
    exact LocPL.of_pl h
  have hZpl : Plx (fun ξ => zG mat tr σ φ u θ ξ ⟨k, hk⟩) := by
    obtain ⟨L, p, h⟩ := (locPL_stGM mat tr σ φ hφ u θ ⟨k, hk⟩ 0).pl_at
    exact LocPL.of_pl h
  let X : plSub u := ⟨fun ξ => inpM σ φ θ u k (zG mat tr σ φ u θ ξ), hXpl⟩
  let D : ℕ → plSub u := fun s => ⟨fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s, hDpl s⟩
  let Z : plSub u := ⟨fun ξ => zG mat tr σ φ u θ ξ ⟨k, hk⟩, hZpl⟩
  let e : Fin u → plSub u := fun i => ⟨fun ξ => ξ i, LocPL.of_pl (pseudoLipschitz_coord i)⟩
  have hXX : l2Form u X X = Γ := by
    exact gramGM_stage mat tr σ hφ hk.le le_rfl le_rfl
  have hX : gaussianL2 X = b := congrArg Real.sqrt hXX
  have he (i : Fin u) : gaussianL2 (e i) = 1 := gaussianL2_coordinate i
  have hD (s : Fin k) : gaussianL2 (D s) ≤ 1 := by
    apply (Real.sqrt_le_left (by norm_num : (0 : ℝ) ≤ 1)).mpr
    change (∫ ξ, sg (stG mat tr σ φ u θ ξ) 1 s * sg (stG mat tr σ φ u θ ξ) 1 s ∂stdPi u) ≤ 1 ^ 2
    simpa only [one_pow] using direction_second_moment_le_one mat tr σ φ ψ hφ
      (s.isLt.trans hk) ((s.isLt.trans hk).trans_le hu)
  have hL (s : ℕ) (hs : s ≤ k) : |pg θ 0 k s| ≤ b := by
    rw [pg_star_chol mat tr σ ψ hφ hk hs]
    rw [cholRec_congr (cls mat tr) k
      (fun a d ha hd => gramGM_stage mat tr σ hφ hk.le ha hd) s]
    exact pivot_row_entry_le mat tr σ φ ψ hφ (hk.trans_le hu) hs
  have hC (s : Fin k) : |cxU mat tr σ φ ψ K u k s| ≤ b := by
    have h := positiveForm_abs_le (l2Form u) l2Form_symm l2Form_nonneg
      (e ⟨s, s.isLt.trans hk⟩) X
    change |∫ ξ, ξ ⟨s, s.isLt.trans hk⟩ * inpM σ φ θ u k (zG mat tr σ φ u θ ξ) ∂stdPi u| ≤
      gaussianL2 (e ⟨s, s.isLt.trans hk⟩) * gaussianL2 X at h
    simpa only [he, hX, one_mul, cxU, eg_fin _ (s.isLt.trans hk)] using h
  have hZ : Z =
      ((∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s • e ⟨s, s.isLt.trans hk⟩ else 0)
        + pg θ 0 k k • e ⟨k, hk⟩)
        + ∑ s : Fin k, if cls mat tr s = oppClass mat tr k then cxU mat tr σ φ ψ K u k s • D s else 0 := by
    apply Subtype.ext
    funext ξ
    have h := zG_decomp mat tr σ φ ψ hφ hu hk ξ
    have hlt : ∀ s : Fin k, (s : ℕ) < u := fun s => s.isLt.trans hk
    simpa [Z, D, e, θ, eg, hk, hlt, apply_ite, ite_apply] using h
  have hsum (P : Fin k → Prop) [DecidablePred P] (F : Fin k → plSub u)
      (hF : ∀ s, P s → gaussianL2 (F s) ≤ b) :
      gaussianL2 (∑ s : Fin k, if P s then F s else 0) ≤ (k : ℝ) * b := by
    refine (positiveFormNorm_sum (l2Form u) l2Form_symm l2Form_nonneg _ _).trans ?_
    calc (∑ s : Fin k, gaussianL2 (if P s then F s else 0)) ≤ ∑ _s : Fin k, b := by
          apply Finset.sum_le_sum
          intro s _
          split_ifs with hs
          · exact hF s hs
          · simpa only [gaussianL2, positiveFormNorm_zero] using hb
      _ = (k : ℝ) * b := by simp
  have hsame := hsum (fun s => cls mat tr s = cls mat tr k)
    (fun s => pg θ 0 k s • e ⟨s, s.isLt.trans hk⟩) (fun s _ => by
      rw [gaussianL2_smul, he, mul_one]
      exact hL s s.isLt.le)
  have hopp := hsum (fun s => cls mat tr s = oppClass mat tr k)
    (fun s => cxU mat tr σ φ ψ K u k s • D s) (fun s _ => by
      rw [gaussianL2_smul]
      exact (mul_le_mul_of_nonneg_left (hD s) (abs_nonneg _)).trans (by simpa using hC s))
  have hdiag : gaussianL2 (pg θ 0 k k • e ⟨k, hk⟩) ≤ b := by
    rw [gaussianL2_smul, he, mul_one]
    exact hL k le_rfl
  have hn : gaussianL2 Z ≤ (2 * (k : ℝ) + 1) * b := by
    rw [hZ]
    have h := (gaussianL2_add _ _).trans (add_le_add
      ((gaussianL2_add _ _).trans (add_le_add hsame hdiag)) hopp)
    exact h.trans_eq (by ring)
  have hsq := sq_le_sq₀ (positiveFormNorm_nonneg (l2Form u) Z)
    (mul_nonneg (by positivity) hb) |>.mpr hn
  change gaussianL2 Z ^ 2 ≤ ((2 * (k : ℝ) + 1) * Real.sqrt Γ) ^ 2 at hsq
  rw [gaussianL2_sq, mul_pow, Real.sq_sqrt hΓ] at hsq
  exact hsq

end Row

#print axioms pivot_sq_and_row_sum
#print axioms direction_second_moment_le_one
#print axioms gvar_second_moment_le

end TensorEngine.LongTraining
