/- Convergence in probability of the k = 2 j-row parameters R, α, rv, β and of the random function F_n (in the weighted
   sup norm) under the row law. -/
import TensorEngine.Soundness.RatesJoint
import TensorEngine.Soundness.K2Signs
import TensorEngine.Soundness.K2Model
import TensorEngine.Soundness.K2Law
import TensorEngine.Soundness.K2LlnA
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesRows

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP Tight stdPi)
open Programs.Training (LocPoly)

section Lln

variable {d : ℕ} (S : Setup 2 d)

/-! ### `LocPoly` pieces of a j-row -/

private lemma lip_abs {f : ℝ → ℝ} {K : NNReal} (h : LipschitzWith K f) (x y : ℝ) : |f x - f y| ≤ K * |x - y| := by
  simpa [Real.dist_eq] using h.dist_le_mul x y

/-- A continuous function of the row of polynomial growth. -/
private lemma locPoly_row {a : (Fin (d + 1) → ℝ) → ℝ} (ha : Continuous a) {C : ℝ} (hC : 0 ≤ C) (q : ℕ)
    (hb : ∀ r, |a r| ≤ C * (1 + ‖r‖) ^ q) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun _ r => a r) θs :=
  LocPoly.of_row ha.measurable hC q hb

private lemma locPoly_coord (c : Fin 4) (θs : Fin 4 → ℝ) :
    LocPolyF 4 (fun θ (_ : Fin (d + 1) → ℝ) => θ c) θs :=
  LocPoly.coord (s := c) c.2

private lemma locPoly_hraw (hS : Hyp S) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun _ r => hRowK S r) θs := by
  have hc := (hS.consts (0, .sigma)).le
  refine locPoly_row (hRowK_cont S) (C := S.c (0, .sigma) * ∑ a, |S.x a|) (by positivity) 1 (fun r => ?_) θs
  refine (abs_hRowK_le S hS r).trans ?_
  have : 0 ≤ S.c (0, .sigma) * ∑ a, |S.x a| := by positivity
  rw [pow_one]
  nlinarith [norm_nonneg r]

private lemma locPoly_h (hS : Hyp S) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun _ r => S.φ (hRowK S r)) θs := by
  obtain ⟨L, hL, hφ, -⟩ := phi_bounds S hS
  have hc := (hS.consts (0, .sigma)).le
  refine locPoly_row (hS.smooth.continuous.comp (hRowK_cont S)) (C := L * (S.c (0, .sigma) * ∑ a, |S.x a|))
    (by positivity) 1 (fun r => ?_) θs
  calc |S.φ (hRowK S r)| ≤ L * |hRowK S r| := hφ _
    _ ≤ L * (S.c (0, .sigma) * (∑ a, |S.x a|) * ‖r‖) := mul_le_mul_of_nonneg_left (abs_hRowK_le S hS r) hL
    _ ≤ _ := by
        rw [pow_one]
        have : 0 ≤ L * (S.c (0, .sigma) * ∑ a, |S.x a|) := by positivity
        nlinarith [norm_nonneg r]

private lemma locPoly_dh (hS : Hyp S) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun _ r => deriv S.φ (hRowK S r)) θs := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  exact locPoly_row ((hS.smooth.continuous_deriv le_rfl).comp (hRowK_cont S)) hL 0 (fun r => by simpa using hφ' _) θs

private lemma locPoly_eta (θs : Fin 4 → ℝ) : LocPolyF 4 (fun _ (r : Fin (d + 1) → ℝ) => r (Fin.last d)) θs := by
  refine locPoly_row (continuous_apply _) zero_le_one 1 (fun r => ?_) θs
  rw [one_mul, pow_one, ← Real.norm_eq_abs]
  linarith [norm_le_pi_norm r (Fin.last d)]

private lemma locPoly_jB (hS : Hyp S) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun θ r => jB S θ r) θs :=
  ((locPoly_dh S hS θs).mul ((locPoly_eta θs).add (((locPoly_coord 1 θs).mul (locPoly_coord 0 θs)).mul
    (locPoly_h S hS θs)))).congr fun _ _ => rfl

lemma locPoly_jU' (hS : Hyp S) (σ : ℝ) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun θ r => jU' S σ θ r) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨Kl, hKl⟩ := lamK_lip S hS
  have hlam := ((locPoly_coord 2 θs).mul (locPoly_jB S hS θs)).comp (lip_abs hKl)
  exact ((locPoly_hraw S hS θs).sub (hlam.const_mul σ)).comp (lip_abs hK) |>.congr fun _ _ => rfl

private lemma locPoly_jV (hS : Hyp S) (σ : ℝ) (θs : Fin 4 → ℝ) : LocPolyF 4 (fun θ r => jV S σ θ r) θs :=
  ((locPoly_jU' S hS σ θs).sub ((locPoly_coord 3 θs).mul (locPoly_h S hS θs))).congr fun _ _ => rfl

private lemma locPoly_sq {Ψ : (Fin 4 → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {θs : Fin 4 → ℝ} (h : LocPolyF 4 Ψ θs) :
    LocPolyF 4 (fun θ r => Ψ θ r ^ 2) θs :=
  (h.mul h).congr fun _ _ => (sq _).symm

private lemma locPoly_abs {Ψ : (Fin 4 → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {θs : Fin 4 → ℝ} (h : LocPolyF 4 Ψ θs) :
    LocPolyF 4 (fun θ r => |Ψ θ r|) θs :=
  h.comp (φ := abs) (L := 1) fun x y => by simpa using abs_abs_sub_abs_le_abs_sub x y

/-- The row average of an L² function of the row and the parameter, at a random parameter (the j-rows). -/
private lemma lln_rowJ {r : ℕ} {Ψ : (Fin r → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocPolyF r Ψ θs)
    {θ : ∀ n, JRows d n × IRows n → Fin r → ℝ} (hθ : ∀ c, CvP (rowLaw d) (fun n q => θ n q c) (θs c)) :
    CvP (rowLaw d) (fun n q => (∑ j, Ψ (θ n q) (q.1 j)) / n) (∫ x, Ψ θs x ∂(stdPi (d + 1))) :=
  lln_locPolyF_fst (fun n => Limits.weightLaw n 3) hΨ hθ

/-! ### The parameters -/

private lemma cvP_invSu (hS : Hyp S) : CvP (rowLaw d) (fun _ q => 1 / mSu S q) (1 / suS S) :=
  (CvP.const 1).div (cvP_mSu S hS) (suS_pos S hS).ne'

private lemma cvP_thJ0 (hS : Hyp S) : ∀ c, CvP (rowLaw d) (fun _ q => thJ0 S q c) (![1 / suS S, 0, 0, 0] c) := by
  intro c
  fin_cases c
  · exact cvP_invSu S hS
  · exact cvP_mKappa S hS
  · exact CvP.const 0
  · exact CvP.const 0

lemma cvP_mR (hS : Hyp S) : CvP (rowLaw d) (fun _ q => mR S q) (RS S) :=
  (lln_rowJ (locPoly_sq (locPoly_jB S hS _)) (cvP_thJ0 S hS)).sqrt

private lemma cvP_thJ1 (hS : Hyp S) : ∀ c, CvP (rowLaw d) (fun _ q => thJ1 S q c) (thJS1 S c) := by
  intro c
  fin_cases c
  · exact cvP_invSu S hS
  · exact cvP_mKappa S hS
  · exact (CvP.const 1).div (cvP_mR S hS) (RS_pos S hS).ne'
  · exact CvP.const 0

lemma cvP_mAlpha (hS : Hyp S) {σ : ℝ} (_ : σ = 1 ∨ σ = -1) : CvP (rowLaw d) (fun _ q => mAlpha S σ q) (alphaS S σ) :=
  (lln_rowJ (Ψ := fun θ r => S.φ (hRowK S r) * jU' S σ θ r) (θs := thJS1 S)
    ((locPoly_h S hS _).mul (locPoly_jU' S hS σ _)) (cvP_thJ1 S hS)).div
    ((cvP_mSu S hS).comp (· ^ 2) (by fun_prop)) (pow_ne_zero 2 (suS_pos S hS).ne')

lemma cvP_thJ (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    ∀ c, CvP (rowLaw d) (fun _ q => thJ S σ q c) (thJS S σ c) := by
  intro c
  fin_cases c
  · exact cvP_invSu S hS
  · exact cvP_mKappa S hS
  · exact (CvP.const 1).div (cvP_mR S hS) (RS_pos S hS).ne'
  · exact cvP_mAlpha S hS hσ

lemma cvP_mRv (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : CvP (rowLaw d) (fun _ q => mRv S σ q) (rvS S σ) :=
  (lln_rowJ (locPoly_sq (locPoly_jV S hS σ _)) (cvP_thJ S hS hσ)).sqrt

lemma cvP_mBeta (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : CvP (rowLaw d) (fun _ q => mBeta S σ q) (betaS S σ) :=
  lln_rowJ (Ψ := fun θ r => r (Fin.last d) * jV S σ θ r) (θs := thJS S σ)
    ((locPoly_eta _).mul (locPoly_jV S hS σ _)) (cvP_thJ S hS hσ)

/-! ### The random function F_n -/

private lemma locPoly_dnF (hS : Hyp S) (σ t : ℝ) (θs : Fin 4 → ℝ) :
    LocPolyF 4 (fun θ r => S.dnK (σ * t * θ 0 * S.φ (hRowK S r)) * jU' S σ θ r) θs := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  have harg : LocPolyF 4 (fun θ r => σ * t * θ 0 * S.φ (hRowK S r)) θs :=
    (((LocPoly.const (k := d + 1) (T := 4) (θ0 := extN θs) (σ * t)).mul (locPoly_coord 0 θs)).mul
      (locPoly_h S hS θs)).congr fun _ _ => rfl
  exact (harg.comp (lip_abs hK)).mul (locPoly_jU' S hS σ θs)

/-- The j-row average of `φ u'` at the random parameter `thJ`. -/
private lemma cvP_avg_phiU (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    CvP (rowLaw d) (fun n q => (∑ j, S.φ (hRowK S (q.1 j)) * jU' S σ (thJ S σ q) (q.1 j)) / n)
      (∫ r, S.φ (hRowK S r) * jU' S σ (thJS S σ) r ∂(stdPi (d + 1))) :=
  lln_rowJ (Ψ := fun θ r => S.φ (hRowK S r) * jU' S σ θ r) (θs := thJS S σ)
    ((locPoly_h S hS _).mul (locPoly_jU' S hS σ _)) (cvP_thJ S hS hσ)

private lemma cvP_avg_abs_phiU (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    CvP (rowLaw d) (fun n q => (∑ j, |S.φ (hRowK S (q.1 j))| * |jU' S σ (thJ S σ q) (q.1 j)|) / n)
      (∫ r, |S.φ (hRowK S r)| * |jU' S σ (thJS S σ) r| ∂(stdPi (d + 1))) :=
  lln_rowJ (Ψ := fun θ r => |S.φ (hRowK S r)| * |jU' S σ θ r|) (θs := thJS S σ)
    ((locPoly_abs (locPoly_h S hS _)).mul (locPoly_abs (locPoly_jU' S hS σ _))) (cvP_thJ S hS hσ)

private lemma cvP_avg_abs_U (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    CvP (rowLaw d) (fun n q => (∑ j, |jU' S σ (thJ S σ q) (q.1 j)|) / n)
      (∫ r, |jU' S σ (thJS S σ) r| ∂(stdPi (d + 1))) :=
  lln_rowJ (Ψ := fun θ r => |jU' S σ θ r|) (θs := thJS S σ) (locPoly_abs (locPoly_jU' S hS σ _))
    (cvP_thJ S hS hσ)

private lemma supCvP_congr {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {F F' : ∀ n, Ω n → ℝ → ℝ} {Fl Fl' : ℝ → ℝ} (hF : ∀ n ω t, F n ω t = F' n ω t) (hl : ∀ t, Fl t = Fl' t)
    (h : SupCvP μ F Fl) : SupCvP μ F' Fl' := by
  have e1 : F = F' := funext fun n => funext fun ω => funext (hF n ω)
  have e2 : Fl = Fl' := funext hl
  rwa [← e1, ← e2]

/-- Under SGD `F_n` is linear in `t`. -/
private lemma supCvP_mF_sgd (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hopt : S.opt = .sgd) :
    SupCvP (rowLaw d) (fun _ q => mF S σ q) (FS S σ) := by
  have ha := ((CvP.const σ).mul (cvP_invSu S hS)).mul (cvP_avg_phiU S hS hσ)
  refine supCvP_congr (fun n q t => ?_) (fun t => (FS_sgd S hopt σ t).symm) (supCvP_linear ha)
  simp only [mF, dnK_sgd S hopt]
  have hsum : ∑ j, σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j)) * jU' S σ (thJ S σ q) (q.1 j) =
      σ * t * (1 / mSu S q) * ∑ j, S.φ (hRowK S (q.1 j)) * jU' S σ (thJ S σ q) (q.1 j) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum]
  ring

/-- `F_n` is Lipschitz in `t` (Adam: `dn` is, `|σ| = 1`). -/
private lemma abs_mF_sub_le {σ : ℝ} (hσ1 : |σ| = 1) {Ld : NNReal} (hLd : LipschitzWith Ld S.dnK) {n : ℕ}
    (q : JRows d n × IRows n) (s t : ℝ) :
    |mF S σ q s - mF S σ q t| ≤ Ld * (|1 / mSu S q| *
      ((∑ j, |S.φ (hRowK S (q.1 j))| * |jU' S σ (thJ S σ q) (q.1 j)|) / n)) * |s - t| := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have h1 : mF S σ q s - mF S σ q t = (∑ j, (S.dnK (σ * s * (1 / mSu S q) * S.φ (hRowK S (q.1 j))) -
      S.dnK (σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j)))) * jU' S σ (thJ S σ q) (q.1 j)) / n := by
    simp only [mF, ← sub_div, ← Finset.sum_sub_distrib, sub_mul]
  have h2 : |∑ j, (S.dnK (σ * s * (1 / mSu S q) * S.φ (hRowK S (q.1 j))) -
      S.dnK (σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j)))) * jU' S σ (thJ S σ q) (q.1 j)| ≤
      Ld * |1 / mSu S q| * |s - t| *
        ∑ j, |S.φ (hRowK S (q.1 j))| * |jU' S σ (thJ S σ q) (q.1 j)| := by
    rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    have h3 := lip_abs hLd (σ * s * (1 / mSu S q) * S.φ (hRowK S (q.1 j)))
      (σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j)))
    have h4 : |σ * s * (1 / mSu S q) * S.φ (hRowK S (q.1 j)) - σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j))| =
        |1 / mSu S q| * |s - t| * |S.φ (hRowK S (q.1 j))| := by
      rw [show σ * s * (1 / mSu S q) * S.φ (hRowK S (q.1 j)) - σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j)) =
        σ * ((1 / mSu S q) * (s - t) * S.φ (hRowK S (q.1 j))) by ring, abs_mul, hσ1, one_mul, abs_mul, abs_mul]
    rw [h4] at h3
    calc _ ≤ Ld * (|1 / mSu S q| * |s - t| * |S.φ (hRowK S (q.1 j))|) * |jU' S σ (thJ S σ q) (q.1 j)| :=
          mul_le_mul_of_nonneg_right h3 (abs_nonneg _)
      _ = _ := by ring
  rw [h1, abs_div, abs_of_nonneg hn]
  refine (div_le_div_of_nonneg_right h2 hn).trans_eq ?_
  ring

/-- Under Adam `|F_n| ≤ (1/n) Σ |u'|`. -/
private lemma abs_mF_le {σ : ℝ} (hS : Hyp S) (hopt : S.opt = .adam) {n : ℕ} (q : JRows d n × IRows n) (t : ℝ) :
    |mF S σ q t| ≤ (∑ j, |jU' S σ (thJ S σ q) (q.1 j)|) / n := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [mF, abs_div, abs_of_nonneg hn]
  refine div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)) hn
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) (abs_dnK_le_one S hS hopt _)

/-- Under Adam `F_n` converges in the weighted sup norm: equi-Lipschitz and bounded by row averages. -/
private lemma supCvP_mF_adam (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hopt : S.opt = .adam) :
    SupCvP (rowLaw d) (fun _ q => mF S σ q) (FS S σ) := by
  obtain ⟨Ld, hLd⟩ := dnK_lip S hS
  have hσ1 : |σ| = 1 := by rcases hσ with rfl | rfl <;> simp
  have hL : CvP (rowLaw d) (fun n q => Ld * (|1 / mSu S q| *
      ((∑ j, |S.φ (hRowK S (q.1 j))| * |jU' S σ (thJ S σ q) (q.1 j)|) / n)))
      (Ld * (|1 / suS S| * ∫ r, |S.φ (hRowK S r)| * |jU' S σ (thJS S σ) r| ∂(stdPi (d + 1)))) :=
    (CvP.const (Ld : ℝ)).mul (((cvP_invSu S hS).comp abs continuous_abs.continuousAt).mul
      (cvP_avg_abs_phiU S hS hσ))
  have hF : ∀ t, CvP (rowLaw d) (fun n q => mF S σ q t) (FS S σ t) := fun t => by
    have h := lln_rowJ (Ψ := fun θ r => S.dnK (σ * t * θ 0 * S.φ (hRowK S r)) * jU' S σ θ r) (θs := thJS S σ)
      (locPoly_dnF S hS σ t _) (cvP_thJ S hS hσ)
    have e : thJS S σ 0 = 1 / suS S := rfl
    simp only [e] at h
    exact h
  exact cvP_sup_randFun (F := fun _ q => mF S σ q) hF (tight_of_cvP hL) (tight_of_cvP (cvP_avg_abs_U S hS hσ))
    (fun n q s t => abs_mF_sub_le S hσ1 hLd q s t) (fun n q t => abs_mF_le S hS hopt q t)

/-- F_n → F in the weighted sup norm (SGD: `supCvP_linear`; Adam: `cvP_sup_randFun`, |dn| ≤ 1). -/
lemma supCvP_mF (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : SupCvP (rowLaw d) (fun _ q => mF S σ q) (FS S σ) := by
  cases hopt : S.opt
  · exact supCvP_mF_sgd S hS hσ hopt
  · exact supCvP_mF_adam S hS hσ hopt

end Lln

end TensorEngine.Soundness
