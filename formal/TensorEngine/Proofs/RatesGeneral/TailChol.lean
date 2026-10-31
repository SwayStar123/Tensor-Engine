/- Tail constants of the empirical Cholesky entries: `rChol` is nonnegative, monotone in the Gram constants and in the
   column index, and bounds `Programs.cholRec` of a Gram matrix with tails (`cholRec_cvr`, the quantitative
   `cholRec_cvp`). -/
import TensorEngine.Proofs.Programs.Chol
import TensorEngine.Proofs.RatesGeneral.Tail

open MeasureTheory TensorEngine.Programs

noncomputable section

namespace TensorEngine.RatesGen

/-! ### The constants -/

/-- Constants of the residual Γ_ab − Σ_{t<j} L_jt L_at in `rChol`'s recursion. -/
def rRes (g : RC) (lam Θ : ℝ) (j : ℕ) : RC :=
  rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))

lemma rChol_succ (g : RC) (lam Θ : ℝ) (j : ℕ) :
    rChol g lam Θ (j + 1) = rMax (rChol g lam Θ j) (rMax (rSqrt (rRes g lam Θ j) lam)
      (rMul (rRes g lam Θ j) (rInv (rSqrt (rRes g lam Θ j) lam) lam) (Θ ^ 2) lam⁻¹)) := rfl

lemma rSqrt_le_rChol (g : RC) (lam Θ : ℝ) (j : ℕ) :
    (rSqrt (rRes g lam Θ j) lam).Le (rChol g lam Θ (j + 1)) := by
  rw [rChol_succ]
  exact (rMax_left _ _).trans (rMax_right _ _)

lemma rOff_le_rChol (g : RC) (lam Θ : ℝ) (j : ℕ) :
    (rMul (rRes g lam Θ j) (rInv (rSqrt (rRes g lam Θ j) lam) lam) (Θ ^ 2) lam⁻¹).Le (rChol g lam Θ (j + 1)) := by
  rw [rChol_succ]
  exact (rMax_right _ _).trans (rMax_right _ _)

lemma rChol_nonneg (g : RC) (lam Θ : ℝ) (j : ℕ) : (rChol g lam Θ j).Nn := by
  induction j with
  | zero => exact ⟨le_rfl, le_rfl⟩
  | succ j ih => exact rMax_nonneg ih

lemma rRes_nonneg {g : RC} (hg : g.Nn) (lam Θ : ℝ) (j : ℕ) : (rRes g lam Θ j).Nn :=
  rAdd_nonneg hg (rSum_nonneg j (rMul_nonneg _ _ (rChol_nonneg g lam Θ j) (rChol_nonneg g lam Θ j)))

lemma rChol_mono_succ (g : RC) (lam Θ : ℝ) (j : ℕ) : (rChol g lam Θ j).Le (rChol g lam Θ (j + 1)) :=
  rMax_left _ _

lemma rChol_mono_j (g : RC) (lam Θ : ℝ) {j j' : ℕ} (h : j ≤ j') :
    (rChol g lam Θ j).Le (rChol g lam Θ j') := by
  induction h with
  | refl => exact RC.Le.refl _
  | step _ ih => exact ih.trans (rChol_mono_succ g lam Θ _)

lemma rChol_mono_g {g g' : RC} (hg : g.Le g') (lam Θ : ℝ) (j : ℕ) : (rChol g lam Θ j).Le (rChol g' lam Θ j) := by
  induction j with
  | zero => exact RC.Le.refl _
  | succ j ih =>
    have hr : (rRes g lam Θ j).Le (rRes g' lam Θ j) :=
      rAdd_mono hg (rSum_mono j (rMul_mono Θ Θ ih ih))
    have hs := rSqrt_mono lam hr
    exact rMax_mono ih (rMax_mono hs (rMul_mono _ _ hr (rInv_mono lam hs)))

/-! ### The entries -/

section Entries

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
variable {N : ℕ} (cl : ℕ → Fin N) {Γ : ∀ n, Ω n → ℕ → ℕ → ℝ} {Γs : ℕ → ℕ → ℝ} {g : RC} {lam Θ : ℝ}

/-- The sum Σ_{t<b} (guarded) L_bt L_ct of products of entries with tails `rChol b`. -/
private lemma cvr_gram_sum (hg : g.Nn) {b a : ℕ}
    (hrowb : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
      (rChol g lam Θ b))
    (hrowa : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) a t) (cholRec cl Γs a t)
      (rChol g lam Θ b))
    (hbdb : ∀ t < b, |cholRec cl Γs b t| ≤ Θ) (hbda : ∀ t < b, |cholRec cl Γs a t| ≤ Θ) :
    CvR μ (fun n ω => ∑ t : Fin b, if cl t = cl a then cholRec cl (Γ n ω) b t * cholRec cl (Γ n ω) a t else 0)
      (∑ t : Fin b, if cl t = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0)
      (rSum b (rMul (rChol g lam Θ b) (rChol g lam Θ b) Θ Θ)) := by
  have hn := rMul_nonneg Θ Θ (rChol_nonneg g lam Θ b) (rChol_nonneg g lam Θ b)
  refine CvR.finset_sum (X := fun (t : Fin b) n ω => if cl (t : ℕ) = cl a then
      cholRec cl (Γ n ω) b t * cholRec cl (Γ n ω) a t else 0)
    (c := fun (t : Fin b) => if cl (t : ℕ) = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0) fun t => ?_
  exact CvR.ite_const (fun h => (hrowb t t.isLt h).mul (hrowa t t.isLt h) (hbdb t t.isLt) (hbda t t.isLt)
    (rChol_nonneg g lam Θ b) (rChol_nonneg g lam Θ b)) hn

/-- The diagonal entry L̂_bb = √(Γ̂_bb − Σ_{t<b} L̂_bt²) from the entries before it in its row. -/
lemma chol_diag_cvr (hg : g.Nn) (hlam : 0 < lam) {b : ℕ}
    (hΓ : CvR μ (fun n ω => Γ n ω b b) (Γs b b) g)
    (hrow : ∀ t < b, cl t = cl b → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
      (rChol g lam Θ b))
    (hbd : ∀ t < b, |cholRec cl Γs b t| ≤ Θ) (hpiv : lam ≤ cholRec cl Γs b b) :
    CvR μ (fun n ω => cholRec cl (Γ n ω) b b) (cholRec cl Γs b b) (rSqrt (rRes g lam Θ b) lam) := by
  have hn := rMul_nonneg Θ Θ (rChol_nonneg g lam Θ b) (rChol_nonneg g lam Θ b)
  refine CvR.congr (fun n ω => (cholRec_diag cl (Γ n ω) b).symm) ?_
  rw [cholRec_diag] at hpiv ⊢
  refine CvR.sqrt (CvR.sub hΓ ?_ hg (rSum_nonneg b hn)) hlam hpiv
  refine CvR.finset_sum (X := fun (t : Fin b) n ω => if cl (t : ℕ) = cl b then
      cholRec cl (Γ n ω) b t ^ 2 else 0)
    (c := fun (t : Fin b) => if cl (t : ℕ) = cl b then cholRec cl Γs b t ^ 2 else 0) fun t => ?_
  refine CvR.ite_const (fun h => ?_) hn
  have := (hrow t t.isLt h).mul (hrow t t.isLt h) (hbd t t.isLt) (hbd t t.isLt) (rChol_nonneg g lam Θ b)
    (rChol_nonneg g lam Θ b)
  simpa only [← sq] using this

/-- An off-diagonal entry L̂_ab = (Γ̂_ab − Σ_{t<b} L̂_bt L̂_at) / L̂_bb, b < a in one class. -/
lemma chol_off_cvr (hg : g.Nn) (hlam : 0 < lam) {a b : ℕ} (hab : b < a) (hm : cl b = cl a)
    (hΓ : CvR μ (fun n ω => Γ n ω a b) (Γs a b) g)
    (hrowa : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) a t) (cholRec cl Γs a t)
      (rChol g lam Θ b))
    (hrowb : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
      (rChol g lam Θ b))
    (hdiag : CvR μ (fun n ω => cholRec cl (Γ n ω) b b) (cholRec cl Γs b b) (rSqrt (rRes g lam Θ b) lam))
    (hbda : ∀ t < b, |cholRec cl Γs a t| ≤ Θ) (hbdb : ∀ t < b, |cholRec cl Γs b t| ≤ Θ)
    (hbdab : |cholRec cl Γs a b| ≤ Θ) (hbdbb : |cholRec cl Γs b b| ≤ Θ) (hpiv : lam ≤ cholRec cl Γs b b) :
    CvR μ (fun n ω => cholRec cl (Γ n ω) a b) (cholRec cl Γs a b)
      (rMul (rRes g lam Θ b) (rInv (rSqrt (rRes g lam Θ b) lam) lam) (Θ ^ 2) lam⁻¹) := by
  have hdef := cholRec_lt_same cl Γs hab hm
  have hpos : 0 < cholRec cl Γs b b := hlam.trans_le hpiv
  have hnum : |Γs a b - ∑ t : Fin b, if cl t = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0| ≤ Θ ^ 2 := by
    have e : Γs a b - ∑ t : Fin b, (if cl t = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0) =
        cholRec cl Γs a b * cholRec cl Γs b b := by
      rw [hdef]
      field_simp
    rw [e, abs_mul, sq]
    exact mul_le_mul hbdab hbdbb (abs_nonneg _) ((abs_nonneg _).trans hbdab)
  have hinv : |(cholRec cl Γs b b)⁻¹| ≤ lam⁻¹ := by
    rw [abs_inv, abs_of_pos hpos]
    exact inv_anti₀ hlam hpiv
  have hresn := rRes_nonneg hg lam Θ b
  have hsq := rSqrt_nonneg lam hresn
  refine CvR.congr (fun n ω => (by rw [cholRec_lt_same cl (Γ n ω) hab hm, div_eq_mul_inv])) ?_
  rw [hdef, div_eq_mul_inv]
  exact CvR.mul (CvR.sub hΓ (cvr_gram_sum cl hg (fun t ht h => hrowb t ht h) hrowa hbdb hbda) hg
    (rSum_nonneg b (rMul_nonneg Θ Θ (rChol_nonneg g lam Θ b) (rChol_nonneg g lam Θ b))))
    (CvR.inv hdiag hlam (by rwa [abs_of_pos hpos]) hsq) hnum hinv hresn (rInv_nonneg lam hsq)

/-- Quantitative `cholRec_cvp`: row k of the Cholesky coefficients of a Gram matrix with entry tails g, with every
    pivot of k's class at most k at least lam > 0 and every entry at most k bounded by Θ. -/
theorem cholRec_cvr (hg : g.Nn) (hΓ : ∀ a b, CvR μ (fun n ω => Γ n ω a b) (Γs a b) g) (k : ℕ) (hlam : 0 < lam)
    (hpiv : ∀ u ≤ k, cl u = cl k → lam ≤ cholRec cl Γs u u)
    (hbd : ∀ a ≤ k, ∀ b ≤ a, |cholRec cl Γs a b| ≤ Θ) :
    ∀ t, CvR μ (fun n ω => cholRec cl (Γ n ω) k t) (cholRec cl Γs k t) (rChol g lam Θ (k + 1)) := by
  have hnn := rChol_nonneg g lam Θ
  have key : ∀ a, a ≤ k → cl a = cl k → ∀ b ≤ a,
      CvR μ (fun n ω => cholRec cl (Γ n ω) a b) (cholRec cl Γs a b) (rChol g lam Θ (b + 1)) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro hak hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    intro hba
    have hrowa : ∀ t < b, CvR μ (fun n ω => cholRec cl (Γ n ω) a t) (cholRec cl Γs a t) (rChol g lam Θ b) :=
      fun t ht => (ihb t ht (by omega)).mono (rChol_mono_j g lam Θ ht).1 (rChol_mono_j g lam Θ ht).2
    rcases lt_or_eq_of_le hba with hlt | rfl
    · by_cases hm : cl b = cl a
      · have hbk : b ≤ k := by omega
        have hmk : cl b = cl k := hm.trans hma
        have hrowb : ∀ t < b, CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
            (rChol g lam Θ b) := fun t ht =>
          (iha b hlt hbk hmk t ht.le).mono (rChol_mono_j g lam Θ ht).1 (rChol_mono_j g lam Θ ht).2
        have hbdb : ∀ t < b, |cholRec cl Γs b t| ≤ Θ := fun t ht => hbd b hbk t ht.le
        have hdiag := chol_diag_cvr cl hg hlam (hΓ b b) (fun t ht _ => hrowb t ht) hbdb (hpiv b hbk hmk)
        have hoff := chol_off_cvr cl hg hlam hlt hm (hΓ a b) (fun t ht _ => hrowa t ht)
          (fun t ht _ => hrowb t ht) hdiag (fun t ht => hbd a hak t (by omega)) hbdb (hbd a hak b hba)
          (hbd b hbk b le_rfl) (hpiv b hbk hmk)
        exact hoff.mono (rOff_le_rChol g lam Θ b).1 (rOff_le_rChol g lam Θ b).2
      · refine CvR.congr (fun n ω => (cholRec_lt_ne cl (Γ n ω) hlt hm).symm) ?_
        rw [cholRec_lt_ne cl Γs hlt hm]
        exact (CvR.const 0).mono (hnn _).1 (hnn _).2
    · have hdiag := chol_diag_cvr cl hg hlam (hΓ b b) (fun t ht _ => hrowa t ht)
        (fun t ht => hbd b hak t ht.le) (hpiv b hak hma)
      exact hdiag.mono (rSqrt_le_rChol g lam Θ b).1 (rSqrt_le_rChol g lam Θ b).2
  intro t
  by_cases ht : t ≤ k
  · exact (key k le_rfl rfl t ht).mono (rChol_mono_j g lam Θ (by omega)).1 (rChol_mono_j g lam Θ (by omega)).2
  · refine CvR.congr (fun n ω => (cholRec_gt cl (Γ n ω) (by omega : k < t)).symm) ?_
    rw [cholRec_gt cl Γs (by omega : k < t)]
    exact (CvR.const 0).mono (hnn _).1 (hnn _).2

end Entries

end TensorEngine.RatesGen
