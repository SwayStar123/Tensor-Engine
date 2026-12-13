/- The limit parameters θ*_K are bounded by `thBd` (`netsor_limit_param_bound`): stage by stage, the new row of
   `GenX.thetaStarG` consists of Cholesky entries (|L*_kt| ≤ √Γ*_kk, Bessel for the Gram-Schmidt residual), the
   inverse pivot (≤ 1/lam), the Ż coefficients and the moment (Gaussian integrals bounded by `iBd` through `QPL`). -/
import TensorEngine.Proofs.RatesGeneral.RowReg
import TensorEngine.Proofs.RatesGeneral.Gauss
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.Degenerate.GS

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls cls_eq_iff oppClass sg eg stdPi cholRec cholRec_congr cholRec_diag cholRec_lt_ne gramB
  gs_bilin0)
open Limits (PseudoLipschitz)

/-! ### Gaussian integrals of regular integrands -/

section Basic

variable {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {F : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ} {c : QC}

lemma QPL.pseudoLipschitz (hF : QPL F θ₀ c) : PseudoLipschitz (F θ₀) c.L c.p := fun e e' => by
  simpa using hF.2 θ₀ θ₀ e e' (by simp) (by simp)

/-- A Gaussian integral of an integrand regular at θ₀ is bounded by `iBd`. -/
lemma QPL.abs_integral_le (hF : QPL F θ₀ c) : |∫ ξ, F θ₀ ξ ∂(stdPi m)| ≤ iBd m c := by
  have hb : ∀ ξ, ‖F θ₀ ξ‖ ≤ c.L * (1 + ‖ξ‖) ^ c.g := fun ξ => by
    simpa using hF.1 θ₀ ξ (by simp)
  calc |∫ ξ, F θ₀ ξ ∂(stdPi m)| = ‖∫ ξ, F θ₀ ξ ∂(stdPi m)‖ := (Real.norm_eq_abs _).symm
    _ ≤ ∫ ξ, c.L * (1 + ‖ξ‖) ^ c.g ∂(stdPi m) :=
        norm_integral_le_of_norm_le ((Programs.integrable_one_add_norm_pow_stdPi m c.g).const_mul c.L)
          (Filter.Eventually.of_forall hb)
    _ = c.L * ∫ ξ, (1 + ‖ξ‖) ^ c.g ∂(stdPi m) := integral_const_mul _ _
    _ ≤ iBd m c := mul_le_mul_of_nonneg_left (integral_one_add_norm_pow_le m c.g) hF.L_nonneg

lemma QPL.iBd_nonneg (hF : QPL F θ₀ c) : 0 ≤ iBd m c := mul_nonneg hF.L_nonneg (gm_nonneg m c.g)

/-- A sum over at most cm terms, each bounded by b. -/
lemma abs_sum_ite_le {k : ℕ} (P : Fin k → Prop) [DecidablePred P] (f : Fin k → ℝ) {b : ℝ} (hb : 0 ≤ b)
    (hf : ∀ u, P u → |f u| ≤ b) {cm : ℕ} (hcard : (Finset.univ.filter P).card ≤ cm) :
    |∑ u, if P u then f u else 0| ≤ cm * b :=
  calc |∑ u, if P u then f u else 0| ≤ ∑ u, |if P u then f u else 0| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ u, if P u then b else 0 := Finset.sum_le_sum fun u _ => by
        split_ifs with h
        · exact hf u h
        · simp
    _ = (Finset.univ.filter P).card * b := by
        rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
    _ ≤ cm * b := mul_le_mul_of_nonneg_right (by exact_mod_cast hcard) hb

end Basic

lemma thBd_nonneg (σ : ℕ → ℝ) (cφ cψ : ℝ → ℕ → QC) (lam : ℝ) (cm k : ℕ) : 0 ≤ thBd σ cφ cψ lam cm k := by
  induction k with
  | zero => simp [thBd]
  | succ k ih => exact ih.trans (le_max_left _ _)

/-! ### Bessel for the Gram-Schmidt residual -/

section Row

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  {K cm k : ℕ} {cφ : ℕ → QC} {Θ : ℝ} (hΘ : 0 ≤ Θ) (hφ : PhiReg φ cφ Θ K)
  (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) (hk : k < K)
  (hb : ∀ s t q, |thetaStarG mat tr σ φ ψ K k s t q| ≤ Θ) (hGC : GramCont mat tr σ φ ψ K k)
include hΘ hφ hcm hk hb hGC

/-- **Bessel**: Σ_(t<k, class of k) L*_kt² ≤ Γ*_kk (the Gram-Schmidt residual has B-square Γ*_kk − Σ L*_kt²). -/
lemma chol_sq_sum_le :
    (∑ t : Fin k, if cls mat tr t = cls mat tr k then
        cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t ^ 2 else 0)
      ≤ gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k := by
  set θ := thetaStarG mat tr σ φ ψ K k with hθ
  have hS := qpl_stG mat tr σ φ hφ hcm k hk.le θ hb
  have hx := qSt_L_nonneg σ cφ Θ cm k
  have hXpl : ∀ a, Plx fun ξ => inpM σ φ θ k a (zG mat tr σ φ k θ ξ) := fun a =>
    Programs.LocPL.of_pl (qpl_inpM σ φ hφ hk.le hΘ (parReg_id hΘ hb) hx
      (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => hS j 0) a).pseudoLipschitz
  have hDpl : ∀ s, Plx fun ξ => sg (stG mat tr σ φ k θ ξ) 1 s := fun s =>
    Programs.LocPL.of_pl (qpl_sg hx (S := fun θ e => stG mat tr σ φ k θ e) hS 1 s).pseudoLipschitz
  let X : ℕ → plSub k := fun a => ⟨fun ξ => inpM σ φ θ k a (zG mat tr σ φ k θ ξ), hXpl a⟩
  let D : ℕ → plSub k := fun s => ⟨fun ξ => sg (stG mat tr σ φ k θ ξ) 1 s, hDpl s⟩
  have hΓ : gramB (l2Form k) X = gramG mat tr σ φ k θ := rfl
  have hgs := gs_bilin0 (l2Form k) (cls mat tr) X
    (fun f g => by simp only [l2Form_apply]; congr 1; funext ξ; ring)
    (fun f => by rw [l2Form_apply]; exact integral_nonneg fun ξ => mul_self_nonneg _)
    (u := k) D
    (fun s hs hc => by
      rw [hΓ]
      apply Subtype.ext
      funext ξ
      simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
        Finset.sum_apply, smul_eq_mul]
      rw [sg_dir_rec mat tr σ φ hs θ ξ, pg_star_inv_of_cont mat tr σ ψ hGC hs hk ((cls_eq_iff mat tr).1 hc).1.symm]
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [hc]
      split_ifs with htc
      · rw [pg_star_chol_of_cont mat tr σ ψ hGC hs t.isLt.le]
        simp [hθ]
      · simp)
  have h4 := hgs.2.2.2 k le_rfl rfl
  have h0 : 0 ≤ l2Form k (X k - ∑ t : Fin k, if cls mat tr t = cls mat tr k then
      cholRec (cls mat tr) (gramB (l2Form k) X) k t • D t else 0)
      (X k - ∑ t : Fin k, if cls mat tr t = cls mat tr k then
      cholRec (cls mat tr) (gramB (l2Form k) X) k t • D t else 0) := by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  rw [h4] at h0
  exact sub_nonneg.1 h0

/-- |L*_kt| ≤ √Γ*_kk for every Cholesky entry of row k. -/
lemma chol_abs_le {t : ℕ} (ht : t ≤ k) :
    |cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t|
      ≤ Real.sqrt (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) k k) := by
  have hbes := chol_sq_sum_le mat tr σ φ ψ hΘ hφ hcm hk hb hGC
  rcases ht.lt_or_eq with hlt | rfl
  · by_cases hc : cls mat tr t = cls mat tr k
    · refine Real.abs_le_sqrt (le_trans ?_ hbes)
      have := Finset.single_le_sum (f := fun u : Fin k => if cls mat tr u = cls mat tr k then
          cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k u ^ 2 else 0)
        (fun u _ => by split_ifs <;> positivity) (Finset.mem_univ (⟨t, hlt⟩ : Fin k))
      simpa [hc] using this
    · rw [cholRec_lt_ne (cls mat tr) _ hlt hc, abs_zero]
      exact Real.sqrt_nonneg _
  · rw [cholRec_diag, abs_of_nonneg (Real.sqrt_nonneg _)]
    refine Real.sqrt_le_sqrt (sub_le_self _ (Finset.sum_nonneg fun u _ => ?_))
    split_ifs <;> positivity

/-- **The new limit row is bounded** by the stage-k terms of `thBd`: Cholesky entries by √I_gram, the inverse pivot by
    1/lam, the Ż coefficients by I_Ż (1 + cm √I_gram), the moment by I_mom, h* = 0. -/
theorem newRow_le {cψ : ℕ → QC} {lam : ℝ} (hlam : 0 < lam) (hψ : PhiReg ψ cψ Θ K)
    (hpiv : Programs.usedLater mat K k →
      lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
    (t : Fin (k + 1)) (q : Fin 5) :
    |newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) t q|
      ≤ max lam⁻¹ (max (Real.sqrt (iBd k (qGram σ cφ Θ cm k)))
          (max (iBd k (qZd σ cφ Θ cm k) * (1 + cm * Real.sqrt (iBd k (qGram σ cφ Θ cm k))))
            (iBd k (qMom σ cφ Θ cm cψ k)))) := by
  set θ := thetaStarG mat tr σ φ ψ K k with hθ
  set Ig := iBd k (qGram σ cφ Θ cm k) with hIg
  have hgram := qpl_gram mat tr σ φ hΘ hφ hcm hk.le hb
  have hΓ : gramG mat tr σ φ k θ k k ≤ Ig := (le_abs_self _).trans (hgram k k).abs_integral_le
  have hLb : ∀ u ≤ k, |cholRec (cls mat tr) (gramG mat tr σ φ k θ) k u| ≤ Real.sqrt Ig := fun u hu =>
    (chol_abs_le mat tr σ φ ψ hΘ hφ hcm hk hb hGC hu).trans (Real.sqrt_le_sqrt hΓ)
  have hIg0 : 0 ≤ Ig := (hgram 0 0).iBd_nonneg
  have hZ0 : 0 ≤ iBd k (qZd σ cφ Θ cm k) :=
    (qpl_zd_inp mat tr σ φ hΘ hφ hcm hk.le hb (t := 0) (Nat.zero_le _)).iBd_nonneg
  set B := max lam⁻¹ (max (Real.sqrt Ig) (max (iBd k (qZd σ cφ Θ cm k) * (1 + cm * Real.sqrt Ig))
    (iBd k (qMom σ cφ Θ cm cψ k)))) with hB
  have h1 : lam⁻¹ ≤ B := le_max_left _ _
  have h2 : Real.sqrt Ig ≤ B := (le_max_left _ _).trans (le_max_right _ _)
  have h3 : iBd k (qZd σ cφ Θ cm k) * (1 + cm * Real.sqrt Ig) ≤ B :=
    ((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
  have h4 : iBd k (qMom σ cφ Θ cm cψ k) ≤ B := ((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
  have hB0 : 0 ≤ B := (inv_nonneg.2 hlam.le).trans h1
  unfold newRowStar
  fin_cases q
  · exact (hLb t (by omega)).trans h2
  · simpa using hB0
  · show |if cls mat tr t = oppClass mat tr k then
        (∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * inpM σ φ θ k k (zG mat tr σ φ k θ ξ) ∂(stdPi k))
          - ∑ u : Fin k, if cls mat tr u = cls mat tr k then cholRec (cls mat tr) (gramG mat tr σ φ k θ) k u
              * ∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t * sg (stG mat tr σ φ k θ ξ) 1 u ∂(stdPi k)
            else 0
        else 0| ≤ B
    split_ifs with hopp
    · have ht : (t : ℕ) ≤ k := by omega
      have hI := (qpl_zd_inp mat tr σ φ hΘ hφ hcm hk.le hb ht).abs_integral_le
      have hS : |∑ u : Fin k, if cls mat tr u = cls mat tr k then cholRec (cls mat tr)
            (gramG mat tr σ φ k θ) k u * ∫ ξ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t
              * sg (stG mat tr σ φ k θ ξ) 1 u ∂(stdPi k) else 0|
          ≤ cm * (Real.sqrt Ig * iBd k (qZd σ cφ Θ cm k)) :=
        abs_sum_ite_le _ _ (by positivity) (fun u _ => by
          rw [abs_mul]
          exact mul_le_mul (hLb u u.isLt.le)
            ((qpl_zd_sg mat tr σ φ hΘ hφ hcm hk.le hb ht u).abs_integral_le) (abs_nonneg _) (Real.sqrt_nonneg _))
          (card_cls_le mat tr hcm hk.le (cls mat tr k))
      refine (abs_sub _ _).trans (le_trans ?_ h3)
      nlinarith
    · simpa using hB0
  · show |if (t : ℕ) = k ∧ Programs.usedLater mat K k then
        (cholRec (cls mat tr) (gramG mat tr σ φ k θ) k k)⁻¹ else 0| ≤ B
    split_ifs with hu
    · have hle := hpiv hu.2
      rw [abs_of_nonneg (inv_nonneg.2 (hlam.le.trans hle))]
      exact (inv_anti₀ hlam hle).trans h1
    · simpa using hB0
  · show |if (t : ℕ) = k then ∫ ξ, ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ ξ) ∂(stdPi k) else 0| ≤ B
    split_ifs with hu
    · exact ((qpl_mom mat tr σ φ hΘ hφ hcm hk.le hb hψ).abs_integral_le).trans h4
    · simpa using hB0

end Row

/-! ### The induction over the stages -/

section Main

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) (cφ cψ : ℝ → ℕ → QC) (lam : ℝ)

/-- Every entry of the limit parameters of stage k ≤ K is bounded by `thBd`, by strong induction on k with the
    stage-k terms from `newRow_le` at the bound of the earlier stages. -/
theorem thetaStar_le_thBd (hφ : ∀ Θ, 0 ≤ Θ → PhiReg φ (cφ Θ) Θ K) (hψ : ∀ Θ, 0 ≤ Θ → PhiReg ψ (cψ Θ) Θ K)
    (hlam : 0 < lam)
    (hpiv : ∀ u < K, PivotOK lam
      (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u) (Programs.usedLater mat K u)) :
    ∀ k ≤ K, ∀ s t q, |thetaStarG mat tr σ φ ψ K k s t q|
      ≤ thBd σ cφ cψ lam (cMax (cls mat tr) K) k := by
  have hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card
      ≤ cMax (cls mat tr) K := fun k hk =>
    Finset.le_sup (f := fun k => ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card)
      (Finset.mem_range.2 hk)
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk s t q
    cases k with
    | zero => exact s.elim0
    | succ k =>
      have hkK : k < K := by omega
      have ihk := ih k (Nat.lt_succ_self k) hkK.le
      have hΘ := thBd_nonneg σ cφ cψ lam (cMax (cls mat tr) K) k
      have hGC : GramCont mat tr σ φ ψ K k := fun j hj a b =>
        (qpl_gram mat tr σ φ (thBd_nonneg σ cφ cψ lam (cMax (cls mat tr) K) j)
          (hφ _ (thBd_nonneg σ cφ cψ lam (cMax (cls mat tr) K) j)) hcm (by omega)
          (ih j (by omega) (by omega)) a b).pseudoLipschitz.continuous
      have hrow := newRow_le mat tr σ φ ψ hΘ (hφ _ hΘ) hcm hkK ihk hGC hlam (hψ _ hΘ) (hpiv k hkK).1
      have hnew : ∀ t q, |newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) t q|
          ≤ thBd σ cφ cψ lam (cMax (cls mat tr) K) (k + 1) := fun t q =>
        (hrow t q).trans (le_max_right (thBd σ cφ cψ lam (cMax (cls mat tr) K) k) _)
      have hθ : thetaStarG mat tr σ φ ψ K (k + 1)
          = growP (thetaStarG mat tr σ φ ψ K k) (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k)) := rfl
      rw [hθ]
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · rw [growP_lastM]
        exact hnew t q
      · refine Fin.lastCases ?_ (fun t' => ?_) t
        · rw [growP_padM]
          simpa using thBd_nonneg σ cφ cψ lam (cMax (cls mat tr) K) (k + 1)
        · rw [growP_oldM]
          exact (ihk s' t' q).trans (le_max_left _ _)

/-- **Limit parameter bound** (`netsor_limit_param_bound`): every entry of θ*_K is bounded by `thBd`. -/
theorem netsor_limit_param_bound (hφ : ∀ Θ, 0 ≤ Θ → PhiReg φ (cφ Θ) Θ K)
    (hψ : ∀ Θ, 0 ≤ Θ → PhiReg ψ (cψ Θ) Θ K) (hlam : 0 < lam)
    (hpiv : ∀ u < K, PivotOK lam
      (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u) (Programs.usedLater mat K u)) :
    ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ thBd σ cφ cψ lam (cMax (cls mat tr) K) K :=
  thetaStar_le_thBd mat tr σ φ ψ K cφ cψ lam hφ hψ hlam hpiv K le_rfl

end Main

end TensorEngine.RatesGen
