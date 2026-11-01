/- Explicit polynomial and degree bounds on the training regularity certificates. -/
import TensorEngine.Proofs.LongTraining.BudgetMonotone

noncomputable section

namespace TensorEngine.RatesGen

lemma tH1_degrees (κ η Θ : ℝ) (T t : ℕ) :
    (tH1 κ η Θ T t).p = t ∧ (tH1 κ η Θ T t).g = 1 := by
  induction t with
  | zero => simp [tH1, qCoord]
  | succ t ih =>
      rw [tH1]
      dsimp only [qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
      rw [ih.1, ih.2]
      omega

lemma tH2_degrees (κ η Θ : ℝ) (T t : ℕ) :
    (tH2 κ η Θ T t).p = t ∧ (tH2 κ η Θ T t).g = 1 := by
  induction t with
  | zero => simp [tH2, qCoord]
  | succ t ih =>
      rw [tH2]
      dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
      rw [ih.1, ih.2]
      omega

/-- The input degree is exactly linear in the number of steps; growth stays linear. -/
theorem tPhiC_degrees (κ η Θ : ℝ) (T : ℕ) :
    (tPhiC κ η Θ T).p = T + 1 ∧ (tPhiC κ η Θ T).g = 1 := by
  dsimp only [tPhiC, tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
  rw [(tH1_degrees κ η Θ T (T + 1)).1, (tH1_degrees κ η Θ T (T + 1)).2,
    (tH2_degrees κ η Θ T T).1, (tH2_degrees κ η Θ T T).2]
  omega

/-- The moment degree is exactly linear in the number of steps; growth stays quadratic. -/
theorem tPsiC_degrees (κ η Θ : ℝ) (T : ℕ) :
    (tPsiC κ η Θ T).p = T + 2 ∧ (tPsiC κ η Θ T).g = 2 := by
  dsimp only [tPsiC, tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
  rw [(tH1_degrees κ η Θ T (T + 1)).1, (tH1_degrees κ η Θ T (T + 1)).2,
    (tH2_degrees κ η Θ T T).1, (tH2_degrees κ η Θ T T).2]
  omega

/-- A polynomial majorant of every coefficient in one training-certificate update. -/
def trainingRegularityBase (η Θ : ℝ) (T : ℕ) : ℝ :=
  16384 * ((T : ℝ) + 1) ^ 2 * (|η| + 1) ^ 2 * (Θ + 1) ^ 3

lemma trainingRegularityBase_one_le (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    1 ≤ trainingRegularityBase η Θ T := by
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  apply sub_nonneg.mp
  dsimp only [trainingRegularityBase]
  ring_nf
  positivity

lemma tH1_L_step_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T t : ℕ) :
    (tH1 2 η Θ T (t + 1)).L ≤
      trainingRegularityBase η Θ T * (tH1 2 η Θ T t).L ^ 2 := by
  have hL := tH1_L_one_le 2 η Θ T t
  have hB := trainingRegularityBase_one_le η hΘ T
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  let x := (tH1 2 η Θ T t).L - 1
  have hx : 0 ≤ x := sub_nonneg.mpr hL
  have heq : (tH1 2 η Θ T t).L = x + 1 := by dsimp [x]; ring
  rw [tH1]
  dsimp only [qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
  apply max_le
  · nlinarith [sq_nonneg ((tH1 2 η Θ T t).L - 1)]
  · apply sub_nonneg.mp
    rw [heq]
    dsimp only [trainingRegularityBase]
    ring_nf
    positivity

lemma tH2_L_step_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T t : ℕ) :
    (tH2 2 η Θ T (t + 1)).L ≤
      trainingRegularityBase η Θ T * (tH2 2 η Θ T t).L ^ 2 := by
  have hL := tH2_L_one_le 2 η Θ T t
  have hB := trainingRegularityBase_one_le η hΘ T
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  let x := (tH2 2 η Θ T t).L - 1
  have hx : 0 ≤ x := sub_nonneg.mpr hL
  have heq : (tH2 2 η Θ T t).L = x + 1 := by dsimp [x]; ring
  rw [tH2]
  dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
  apply max_le
  · nlinarith [sq_nonneg ((tH2 2 η Θ T t).L - 1)]
  · apply sub_nonneg.mp
    rw [heq]
    dsimp only [trainingRegularityBase]
    ring_nf
    positivity

lemma regularity_square_bound {B x : ℝ} {t : ℕ} (hB : 1 ≤ B) (hx0 : 0 ≤ x)
    (hx : x ≤ B ^ (4 ^ t)) : B * x ^ 2 ≤ B ^ (4 ^ (t + 1)) := by
  calc
    B * x ^ 2 ≤ B * (B ^ (4 ^ t)) ^ 2 := by gcongr
    _ = B ^ (1 + 4 ^ t * 2) := by rw [pow_add, pow_mul, pow_one]
    _ ≤ B ^ (4 ^ (t + 1)) := by
      apply pow_le_pow_right₀ hB
      have hpow : 1 ≤ 4 ^ t := Nat.one_le_pow _ _ (by omega)
      rw [pow_succ]
      omega

lemma tH1_L_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T t : ℕ) :
    (tH1 2 η Θ T t).L ≤ trainingRegularityBase η Θ T ^ (4 ^ t) := by
  have hB := trainingRegularityBase_one_le η hΘ T
  induction t with
  | zero => simpa only [tH1, qCoord, pow_zero, pow_one] using hB
  | succ t ih =>
      have hL : 0 ≤ (tH1 2 η Θ T t).L :=
        (by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)
      calc
        (tH1 2 η Θ T (t + 1)).L ≤
            trainingRegularityBase η Θ T * (tH1 2 η Θ T t).L ^ 2 := tH1_L_step_upper η hΘ T t
        _ ≤ trainingRegularityBase η Θ T * (trainingRegularityBase η Θ T ^ (4 ^ t)) ^ 2 := by
          gcongr
        _ = trainingRegularityBase η Θ T ^ (1 + 4 ^ t * 2) := by rw [pow_add, pow_mul, pow_one]
        _ ≤ trainingRegularityBase η Θ T ^ (4 ^ (t + 1)) := by
          apply pow_le_pow_right₀ hB
          have hpow : 1 ≤ 4 ^ t := Nat.one_le_pow _ _ (by omega)
          rw [pow_succ]
          omega

lemma tH2_L_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T t : ℕ) :
    (tH2 2 η Θ T t).L ≤ trainingRegularityBase η Θ T ^ (4 ^ t) := by
  have hB := trainingRegularityBase_one_le η hΘ T
  induction t with
  | zero => simpa only [tH2, qCoord, pow_zero, pow_one] using hB
  | succ t ih =>
      have hL : 0 ≤ (tH2 2 η Θ T t).L :=
        (by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)
      calc
        (tH2 2 η Θ T (t + 1)).L ≤
            trainingRegularityBase η Θ T * (tH2 2 η Θ T t).L ^ 2 := tH2_L_step_upper η hΘ T t
        _ ≤ trainingRegularityBase η Θ T * (trainingRegularityBase η Θ T ^ (4 ^ t)) ^ 2 := by
          gcongr
        _ = trainingRegularityBase η Θ T ^ (1 + 4 ^ t * 2) := by rw [pow_add, pow_mul, pow_one]
        _ ≤ trainingRegularityBase η Θ T ^ (4 ^ (t + 1)) := by
          apply pow_le_pow_right₀ hB
          have hpow : 1 ≤ 4 ^ t := Nat.one_le_pow _ _ (by omega)
          rw [pow_succ]
          omega

lemma trainingRegularityBase_two_le (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    2 ≤ trainingRegularityBase η Θ T := by
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  apply sub_nonneg.mp
  dsimp only [trainingRegularityBase]
  ring_nf
  positivity

lemma tD2_L_preupper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    (tD2 2 η Θ T).L ≤ trainingRegularityBase η Θ T * (tH2 2 η Θ T T).L ^ 2 := by
  have hL := tH2_L_one_le 2 η Θ T T
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  let x := (tH2 2 η Θ T T).L - 1
  have hx : 0 ≤ x := sub_nonneg.mpr hL
  have heq : (tH2 2 η Θ T T).L = x + 1 := by dsimp [x]; ring
  dsimp only [tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
  apply sub_nonneg.mp
  rw [heq]
  dsimp only [trainingRegularityBase]
  ring_nf
  positivity

lemma tD2_L_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    (tD2 2 η Θ T).L ≤ trainingRegularityBase η Θ T ^ (4 ^ (T + 1)) :=
  (tD2_L_preupper η hΘ T).trans (regularity_square_bound
    (trainingRegularityBase_one_le η hΘ T)
    ((by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)) (tH2_L_upper η hΘ T T))

lemma regularity_lip_preupper (η : ℝ) {Θ x : ℝ} (hΘ : 0 ≤ Θ) (hx1 : 1 ≤ x) (T : ℕ) :
    2 * (1 + 2 * x) ≤ trainingRegularityBase η Θ T * x ^ 2 := by
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  let z := x - 1
  have hz : 0 ≤ z := sub_nonneg.mpr hx1
  have heq : x = z + 1 := by dsimp [z]; ring
  apply sub_nonneg.mp
  rw [heq]
  dsimp only [trainingRegularityBase]
  ring_nf
  positivity

/-- An explicit polynomial-in-Θ upper bound on the input certificate, at the actual κ = 2. -/
theorem tPhiC_L_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    (tPhiC 2 η Θ T).L ≤ trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) := by
  have hB := trainingRegularityBase_one_le η hΘ T
  have hp : trainingRegularityBase η Θ T ^ (4 ^ (T + 1)) ≤
      trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) := by
    apply pow_le_pow_right₀ hB
    apply Nat.pow_le_pow_right (by omega)
    omega
  apply max_le (one_le_pow₀ hB)
  apply max_le
  · simpa only [qLip, qComp, zero_add, pow_one, Nat.add_assoc] using
      (regularity_lip_preupper η hΘ (tH1_L_one_le _ _ _ _ _) T).trans
      (regularity_square_bound hB
        ((by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)) (tH1_L_upper η hΘ T (T + 1)))
  · exact (tD2_L_upper η hΘ T).trans hp

lemma regularity_lip_square_preupper (η : ℝ) {Θ x : ℝ} (hΘ : 0 ≤ Θ) (hx1 : 1 ≤ x) (T : ℕ) :
    2 * (2 * (1 + 2 * x)) * (2 * (1 + 2 * x)) ≤ trainingRegularityBase η Θ T * x ^ 2 := by
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  let z := x - 1
  have hz : 0 ≤ z := sub_nonneg.mpr hx1
  have heq : x = z + 1 := by dsimp [z]; ring
  apply sub_nonneg.mp
  rw [heq]
  dsimp only [trainingRegularityBase]
  ring_nf
  positivity

lemma regularity_v_lip_preupper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    (qMul (tV 2 η Θ T (tH2 2 η Θ T T)) (qLip 2 (tH2 2 η Θ T T))).L ≤
      trainingRegularityBase η Θ T * (tH2 2 η Θ T T).L ^ 2 := by
  have hL := tH2_L_one_le 2 η Θ T T
  have he := abs_nonneg η
  have ht : 0 ≤ (T : ℝ) := Nat.cast_nonneg _
  let x := (tH2 2 η Θ T T).L - 1
  have hx : 0 ≤ x := sub_nonneg.mpr hL
  have heq : (tH2 2 η Θ T T).L = x + 1 := by dsimp [x]; ring
  dsimp only [tV, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qCoord]
  apply sub_nonneg.mp
  rw [heq]
  dsimp only [trainingRegularityBase]
  ring_nf
  positivity

/-- An explicit polynomial-in-Θ upper bound on the moment certificate, at the actual κ = 2. -/
theorem tPsiC_L_upper (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    (tPsiC 2 η Θ T).L ≤ trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) := by
  have hB := trainingRegularityBase_one_le η hΘ T
  have hB2 := trainingRegularityBase_two_le η hΘ T
  have hp : trainingRegularityBase η Θ T ^ (4 ^ (T + 1)) ≤
      trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) := by
    apply pow_le_pow_right₀ hB
    apply Nat.pow_le_pow_right (by omega)
    omega
  apply max_le
  · simpa only [qLip, qComp, qMul, zero_add, pow_one, Nat.add_assoc] using
      (regularity_lip_square_preupper η hΘ (tH1_L_one_le _ _ _ _ _) T).trans
      (regularity_square_bound hB
        ((by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)) (tH1_L_upper η hΘ T (T + 1)))
  · apply max_le
    · exact (regularity_v_lip_preupper η hΘ T).trans
        ((regularity_square_bound hB
          ((by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)) (tH2_L_upper η hΘ T T)).trans hp)
    · have hL0 : 0 ≤ (tH2 2 η Θ T T).L :=
        (by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)
      have hD0 : 0 ≤ (tD2 2 η Θ T).L := by
        dsimp only [tD2, tV, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        positivity
      calc
        (qMul (tD2 2 η Θ T) (tD2 2 η Θ T)).L = 2 * (tD2 2 η Θ T).L ^ 2 := by dsimp [qMul]; ring
        _ ≤ trainingRegularityBase η Θ T * (tD2 2 η Θ T).L ^ 2 := by gcongr
        _ ≤ trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) :=
          regularity_square_bound hB hD0 (tD2_L_upper η hΘ T)

#print axioms tPhiC_L_upper
#print axioms tPsiC_L_upper
#print axioms tPhiC_degrees
#print axioms tPsiC_degrees

end TensorEngine.RatesGen
