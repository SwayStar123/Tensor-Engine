/- The explicit regularity constants of the T-step μP SGD program (`Programs.GenX.tPhi`, `tPsi`, `Defs.lean`'s `tPhiC`,
   `tPsiC`): h1_t, h2_t, v_t and δh2_t are `QPL` in the moments (the parameter) and the row, with the recursions
   `tH1`, `tH2`, `tV`, `tD2`. Template: `plx_h1F`, `plx_h2F`, `plx_vF`, `plx_d2F`, `jointPL_tPhi`, `jointPL_tPsi`. -/
import TensorEngine.Proofs.RatesGeneral.RegQ
import TensorEngine.Proofs.Programs.General.X.MlpT

noncomputable section

namespace TensorEngine.RatesGen

open Programs (eg)
open Programs.GenX

lemma qle_trans {x y z : QC} (h₁ : x ≤ y) (h₂ : y ≤ z) : x ≤ z :=
  ⟨h₁.1.trans h₂.1, h₁.2.1.trans h₂.2.1, h₁.2.2.trans h₂.2.2⟩

lemma qSum_le_qSum {m m' : ℕ} {x : QC} (hm : m ≤ m') (hx : 0 ≤ x.L) : qSum m x ≤ qSum m' x :=
  ⟨mul_le_mul_of_nonneg_right (Nat.cast_le.2 hm) hx, le_rfl, le_rfl⟩

/-! ### Index bounds -/

lemma stepOf_le_succ {a : ℕ} (ha : a ≤ tK T) : stepOf T a ≤ T + 1 := by
  unfold stepOf
  refine Nat.div_le_of_le_mul ?_
  unfold tK at ha
  omega

lemma stepOf_le_of_posOf_pos {a : ℕ} (ha : a ≤ tK T) (hp : 0 < posOf T a) : stepOf T a ≤ T := by
  have hpos : posOf T a + bsz T * stepOf T a = a - 2 := Nat.mod_add_div _ _
  unfold tK at ha
  by_contra h
  have := Nat.mul_le_mul_left (bsz T) (show T + 1 ≤ stepOf T a by omega)
  omega

/-! ### The calculus on the program's functions -/

section Train

variable {act dact dl : ℝ → ℝ} {κ η Θ : ℝ} {T a : ℕ} {m₀ : Fin a → ℝ}

lemma eg_sub_le (j : ℕ) (x y : Fin a → ℝ) : |eg x j - eg y j| ≤ ‖x - y‖ := by
  unfold eg
  split_ifs with h
  · rw [← Pi.sub_apply, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (x - y) ⟨j, h⟩
  · simp

/-- A moment read, 1-Lipschitz in the moments. -/
lemma qpl_read (j : ℕ) (hm : ‖m₀‖ ≤ Θ) : QPL (fun (m _ : Fin a → ℝ) => eg m j) m₀ (qPar Θ) := by
  refine QPL.param (m := a) (f := fun m : Fin a → ℝ => eg m j) (eg_sub_le j) ?_
  have h := eg_sub_le j m₀ 0
  have h0 : eg (0 : Fin a → ℝ) j = 0 := by
    unfold eg
    split_ifs <;> simp
  rw [h0, sub_zero, sub_zero] at h
  exact h.trans hm

variable (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (ha0 : |act 0| ≤ κ)
  (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|) (hdb : ∀ x, |dact x| ≤ κ) (hm : ‖m₀‖ ≤ Θ)

include ha ha0 hd hdb hm

lemma qpl_h1F : ∀ t ≤ T + 1, ∀ r ≤ t,
    QPL (fun (m u : Fin a → ℝ) => h1F act dact η T (eg u) (eg m) r) m₀ (tH1 κ η Θ T t) := by
  intro t
  induction t with
  | zero =>
      intro _ r hr
      obtain rfl : r = 0 := by omega
      simp only [h1F_zero]
      exact QPL.eg 0
  | succ t ih =>
      intro ht r hr
      have iht := ih (by omega)
      rcases Nat.lt_or_ge r (t + 1) with hr' | hr'
      · exact (iht r (by omega)).mono (le_qMax_left _ _)
      · obtain rfl : r = t + 1 := by omega
        have hterm : ∀ q : Fin t, QPL (fun (m u : Fin a → ℝ) =>
            eg m (qIdx T q t) * act (h1F act dact η T (eg u) (eg m) q)) m₀
            (qMul (qPar Θ) (qLip κ (tH1 κ η Θ T t))) := fun q =>
          (qpl_read _ hm).mul (((iht q (by have := q.isLt; omega)).comp_lip1 ha ha0))
        have hc0 : 0 ≤ (qMul (qPar Θ) (qLip κ (tH1 κ η Θ T t))).L :=
          ((qpl_read 0 hm).mul ((iht t le_rfl).comp_lip1 ha ha0)).L_nonneg
        have hsum := (QPL.finset_sum hterm).mono (qSum_le_qSum (show t ≤ T by omega) hc0)
        have key : QPL (fun (m u : Fin a → ℝ) => h1F act dact η T (eg u) (eg m) t
            - η * (eg u (bIdx T t) - η * ∑ q : Fin t, eg m (qIdx T q t)
              * act (h1F act dact η T (eg u) (eg m) q)) * dact (h1F act dact η T (eg u) (eg m) t)) m₀
            (qAdd (tH1 κ η Θ T t) (qMul (qSmul η (qAdd qCoord (qSmul η (qSum T
              (qMul (qPar Θ) (qLip κ (tH1 κ η Θ T t))))))) (qBdd κ (tH1 κ η Θ T t)))) :=
          (iht t le_rfl).sub ((((QPL.eg (bIdx T t)).sub (hsum.smul η)).smul η).mul
            ((iht t le_rfl).comp_bdd hd hdb))
        exact (key.congr fun m u => (h1F_succ _ _ _).symm).mono (le_qMax_right _ _)

variable (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)

include hl hl0

omit hd hdb in
lemma qpl_vF {x : QC} (hx : 0 ≤ x.L) {r : ℕ} (hr : r ≤ T)
    (h : ∀ s < r, QPL (fun (m u : Fin a → ℝ) => h2F act dact dl η T (eg u) (eg m) s) m₀ x) :
    QPL (fun (m u : Fin a → ℝ) => vF act dact dl η T (eg u) (eg m) r) m₀ (tV κ η Θ T x) := by
  have hc0 : 0 ≤ (qMul (qLip κ (qPar Θ)) (qLip κ x)).L := by
    have hκ : 0 ≤ κ := (abs_nonneg _).trans ha0
    have hΘ : 0 ≤ Θ := (norm_nonneg _).trans hm
    simp only [qMul, qLip, qComp, qPar]
    positivity
  have hterm : ∀ s : Fin r, QPL (fun (m u : Fin a → ℝ) =>
      dl (eg m (outIdx T s)) * act (h2F act dact dl η T (eg u) (eg m) s)) m₀
      (qMul (qLip κ (qPar Θ)) (qLip κ x)) := fun s =>
    ((qpl_read _ hm).comp_lip1 hl hl0).mul ((h s s.isLt).comp_lip1 ha ha0)
  have hsum := (QPL.finset_sum hterm).mono (qSum_le_qSum hr hc0)
  unfold vF
  exact (QPL.eg 1).sub (hsum.smul η)

lemma qpl_d2F {x : QC} (hx : 0 ≤ x.L) {r : ℕ} (hr : r ≤ T)
    (h : ∀ s ≤ r, QPL (fun (m u : Fin a → ℝ) => h2F act dact dl η T (eg u) (eg m) s) m₀ x) :
    QPL (fun (m u : Fin a → ℝ) => d2F act dact dl η T (eg u) (eg m) r) m₀
      (qMul (qMul (qLip κ (qPar Θ)) (tV κ η Θ T x)) (qBdd κ x)) := by
  unfold d2F
  exact (((qpl_read _ hm).comp_lip1 hl hl0).mul
    (qpl_vF ha ha0 hm hl hl0 hx hr fun s hs => h s hs.le)).mul ((h r le_rfl).comp_bdd hd hdb)

lemma qpl_h2F : ∀ t ≤ T, ∀ r ≤ t,
    QPL (fun (m u : Fin a → ℝ) => h2F act dact dl η T (eg u) (eg m) r) m₀ (tH2 κ η Θ T t) := by
  intro t
  induction t with
  | zero =>
      intro _ r hr
      obtain rfl : r = 0 := by omega
      exact (QPL.eg (fIdx T 0)).congr fun m u => by simp [h2F_eq]
  | succ t ih =>
      intro ht r hr
      have iht := ih (by omega)
      rcases Nat.lt_or_ge r (t + 1) with hr' | hr'
      · exact (iht r (by omega)).mono (le_qMax_left _ _)
      · obtain rfl : r = t + 1 := by omega
        have hx : 0 ≤ (tH2 κ η Θ T t).L := (iht t le_rfl).L_nonneg
        have hterm : ∀ q : Fin (t + 1), QPL (fun (m u : Fin a → ℝ) =>
            eg m (pIdx T q (t + 1)) * d2F act dact dl η T (eg u) (eg m) q) m₀
            (qMul (qPar Θ) (qMul (qMul (qLip κ (qPar Θ)) (tV κ η Θ T (tH2 κ η Θ T t)))
              (qBdd κ (tH2 κ η Θ T t)))) := fun q =>
          (qpl_read _ hm).mul (qpl_d2F ha ha0 hd hdb hm hl hl0 hx (by omega) fun s hs =>
            iht s (by have := q.isLt; omega))
        have hc0 : 0 ≤ (qMul (qPar Θ) (qMul (qMul (qLip κ (qPar Θ)) (tV κ η Θ T (tH2 κ η Θ T t)))
            (qBdd κ (tH2 κ η Θ T t)))).L :=
          (hterm ⟨0, by omega⟩).L_nonneg
        have hsum := (QPL.finset_sum hterm).mono (qSum_le_qSum (show t + 1 ≤ T by omega) hc0)
        have key : QPL (fun (m u : Fin a → ℝ) => eg u (fIdx T (t + 1)) - η * ∑ q : Fin (t + 1),
            eg m (pIdx T q (t + 1)) * d2F act dact dl η T (eg u) (eg m) q) m₀
            (qAdd qCoord (qSmul η (qSum T (qMul (qPar Θ) (qMul (qMul (qLip κ (qPar Θ))
              (tV κ η Θ T (tH2 κ η Θ T t))) (qBdd κ (tH2 κ η Θ T t))))))) :=
          (QPL.eg (fIdx T (t + 1))).sub (hsum.smul η)
        exact (key.congr fun m u => (h2F_eq _ _ _).symm).mono (le_qMax_right _ _)

end Train

/-! ### The program's inputs and moments -/

section Program

variable {act dact dl : ℝ → ℝ} {κ η : ℝ} {T : ℕ}
  (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (ha0 : |act 0| ≤ κ)
  (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|) (hdb : ∀ x, |dact x| ≤ κ)
  (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)

include ha ha0 hd hdb hl hl0

theorem phiReg_tPhi (Θ : ℝ) : PhiReg (tPhi act dact dl η T) (fun _ => tPhiC κ η Θ T) Θ (tK T) := by
  intro a haK m₀ hm
  unfold tPhi
  by_cases h1 : 2 ≤ a ∧ posOf T a = T
  · simp only [h1, and_self, ↓reduceIte]
    exact (((qpl_h1F ha ha0 hd hdb hm (T + 1) le_rfl _ (stepOf_le_succ haK)).comp_lip1 ha ha0)).mono
      (qle_trans (le_qMax_left _ _) (le_qMax_right _ _))
  · by_cases h2 : 2 ≤ a ∧ posOf T a = 2 * T + 2 ∧ stepOf T a < T
    · simp only [h1, ↓reduceIte]
      simp only [h2, and_self, ↓reduceIte]
      exact (qpl_d2F ha ha0 hd hdb hm hl hl0 ((qpl_h2F ha ha0 hd hdb hm hl hl0 T le_rfl T le_rfl).L_nonneg)
        (show stepOf T a ≤ T by omega) fun s hs => qpl_h2F ha ha0 hd hdb hm hl hl0 T le_rfl s (by omega)).mono
        (qle_trans (le_qMax_right _ _) (le_qMax_right _ _))
    · simp only [h1, h2, ↓reduceIte]
      exact (QPL.const (L := 1) (x := 1) (by simp) 0 0).mono (le_qMax_left _ _)

theorem phiReg_tPsi (Θ : ℝ) : PhiReg (tPsi act dact dl η T) (fun _ => tPsiC κ η Θ T) Θ (tK T) := by
  intro a haK m₀ hm
  have hA : ∀ r ≤ T + 1, QPL (fun (m u : Fin a → ℝ) => act (h1F act dact η T (eg u) (eg m) r)) m₀
      (qLip κ (tH1 κ η Θ T (T + 1))) := fun r hr =>
    (qpl_h1F ha ha0 hd hdb hm (T + 1) le_rfl r hr).comp_lip1 ha ha0
  have hH2 := qpl_h2F (η := η) ha ha0 hd hdb hm hl hl0 T le_rfl
  have hx : 0 ≤ (tH2 κ η Θ T T).L := (hH2 T le_rfl).L_nonneg
  have hB : ∀ r ≤ T, QPL (fun (m u : Fin a → ℝ) => act (h2F act dact dl η T (eg u) (eg m) r)) m₀
      (qLip κ (tH2 κ η Θ T T)) := fun r hr => (hH2 r hr).comp_lip1 ha ha0
  have hV : ∀ r ≤ T, QPL (fun (m u : Fin a → ℝ) => vF act dact dl η T (eg u) (eg m) r) m₀
      (tV κ η Θ T (tH2 κ η Θ T T)) := fun r hr =>
    qpl_vF ha ha0 hm hl hl0 hx hr fun s hs => hH2 s (by omega)
  have hD : ∀ r ≤ T, QPL (fun (m u : Fin a → ℝ) => d2F act dact dl η T (eg u) (eg m) r) m₀
      (tD2 κ η Θ T) := fun r hr =>
    qpl_d2F ha ha0 hd hdb hm hl hl0 hx hr fun s hs => hH2 s (by omega)
  have hL : 0 ≤ (tPsiC κ η Θ T).L :=
    ((((hA 0 (by omega)).mul (hA 0 (by omega))).L_nonneg).trans (le_qMax_left _ _).1)
  have hs1 := stepOf_le_succ haK
  unfold tPsi
  by_cases h1 : 2 ≤ a ∧ posOf T a < T ∧ posOf T a < stepOf T a
  · simp only [h1, and_self, ↓reduceIte]
    exact ((hA _ (by omega)).mul (hA _ (by omega))).mono (le_qMax_left _ _)
  · by_cases h2 : 2 ≤ a ∧ posOf T a = T + 1
    · simp only [h1, ↓reduceIte]
      simp only [h2, and_self, ↓reduceIte]
      have hs := stepOf_le_of_posOf_pos haK (by omega)
      exact ((hV _ hs).mul (hB _ hs)).mono (qle_trans (le_qMax_left _ _) (le_qMax_right _ _))
    · by_cases h3 : 2 ≤ a ∧ T + 2 ≤ posOf T a ∧ posOf T a < 2 * T + 2 ∧ posOf T a - (T + 2) < stepOf T a
      · simp only [h1, h2, ↓reduceIte]
        simp only [h3, and_self, ↓reduceIte]
        have hs := stepOf_le_of_posOf_pos haK (by omega)
        exact ((hD _ (by omega)).mul (hD _ hs)).mono (qle_trans (le_qMax_right _ _) (le_qMax_right _ _))
      · simp only [h1, h2, h3, ↓reduceIte]
        exact QPL.const (L := (tPsiC κ η Θ T).L) (x := 0) (by rw [abs_zero]; exact hL) _ _

end Program

end TensorEngine.RatesGen
