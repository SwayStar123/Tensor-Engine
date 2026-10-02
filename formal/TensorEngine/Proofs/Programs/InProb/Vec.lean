/- Mean-square closeness of two width-indexed random vectors (`Close X X'`: ms(X − X') → 0 in probability) and its
   calculus: sums, Lipschitz maps (also of several vectors), products with a bounded factor (the unbounded factor's
   ideal version having a bounded fourth moment in probability), random scalar multiples, averages of products,
   and outer averages (1/n) Σ_j Q(R_i, R_j) of a Lipschitz-type Q (`close_outer`: no fourth moments needed, only
   mean squares bounded in probability). Generic in the probability space family `matsLaw M n`. -/
import TensorEngine.Proofs.Programs.InProb.Prob

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab

variable {M : ℕ}

/-- A width-indexed random vector. -/
abbrev RVec (M : ℕ) : Type := (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ

/-- ms(X − X') → 0 in probability. -/
def Close (X X' : RVec M) : Prop := MsToZero fun n Ws i => X n Ws i - X' n Ws i

/-- The mean square is bounded in probability. -/
def MsBdd (X : RVec M) : Prop := BddInProb fun n Ws => ms (X n Ws)

/-- The fourth moment (1/n) Σ_i X_i⁴ is bounded in probability. -/
def Bdd4 (X : RVec M) : Prop := BddInProb fun n Ws => (∑ i, X n Ws i ^ 4) / n

/-! ### Deterministic inequalities -/

section Det

variable {n : ℕ}

lemma ms_eq (v : Fin n → ℝ) : ms v = (∑ i, v i ^ 2) / n := rfl

lemma ms_const_mul (a : ℝ) (v : Fin n → ℝ) : ms (fun i => a * v i) = a ^ 2 * ms v := by
  unfold ms; rw [mul_div_assoc', mul_sum]; congr 1; exact sum_congr rfl fun i _ => by ring

lemma ms_le_of_abs_le {u v : Fin n → ℝ} (h : ∀ i, |u i| ≤ |v i|) : ms u ≤ ms v := by
  unfold ms
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  rw [← sq_abs (u i), ← sq_abs (v i)]
  exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2

lemma ms_add_le' (a b : Fin n → ℝ) : ms (fun i => a i + b i) ≤ 2 * ms a + 2 * ms b := ms_add_le a b

lemma ms_add3_le (a b c : Fin n → ℝ) : ms (fun i => a i + b i + c i) ≤ 3 * ms a + 3 * ms b + 3 * ms c := by
  unfold ms
  rw [mul_div_assoc', mul_div_assoc', mul_div_assoc', ← add_div, ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  nlinarith [sq_nonneg (a i - b i), sq_nonneg (b i - c i), sq_nonneg (a i - c i)]

lemma avg_mul_sq_le (a b : Fin n → ℝ) : ((∑ i, a i * b i) / n) ^ 2 ≤ ms a * ms b := by
  unfold ms
  rw [div_pow, div_mul_div_comm, ← sq]
  exact div_le_div_of_nonneg_right (sum_mul_sq_le_sq_mul_sq _ _ _) (sq_nonneg _)

lemma avg_sq_le (a : Fin n → ℝ) : ((∑ i, a i) / n) ^ 2 ≤ ms a := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp [ms]
  have h := avg_mul_sq_le a (fun _ => 1)
  have h1 : ms (fun _ : Fin n => (1 : ℝ)) = 1 := by
    unfold ms
    simp only [one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_self (Nat.cast_ne_zero.2 hn.ne')
  simpa [h1] using h

lemma ms_nonneg' (v : Fin n → ℝ) : 0 ≤ ms v := ms_nonneg v

end Det

/-! ### The calculus of closeness -/

lemma close_refl (X : RVec M) : Close X X := by
  intro ε hε
  refine tendsto_measure_zero_of_subset' (A := fun _ => ∅) (fun n Ws (hw : ε ≤ ms _) => ?_) (by simp)
  simp [ms] at hw; linarith

lemma close_of_eq {X X' Y Y' : RVec M} (hX : X = Y) (hX' : X' = Y') (h : Close Y Y') : Close X X' := by
  subst hX hX'; exact h

lemma Close.symm {X X' : RVec M} (h : Close X X') : Close X' X := msToZero_comm.1 h

lemma close_add {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') :
    Close (fun n Ws i => X n Ws i + Y n Ws i) (fun n Ws i => X' n Ws i + Y' n Ws i) := by
  have := msToZero_add hX hY
  refine msToZero_of_le (c := 1) (fun n Ws => le_of_eq ?_) this
  rw [one_mul]; congr 1; funext i; simp only [Pi.add_apply]; ring

lemma close_neg {X X' : RVec M} (hX : Close X X') : Close (fun n Ws i => -X n Ws i) (fun n Ws i => -X' n Ws i) := by
  refine msToZero_of_le (c := 1) (fun n Ws => le_of_eq ?_) (msToZero_neg hX)
  rw [one_mul]; congr 1; funext i; simp only [Pi.neg_apply]; ring

lemma close_sub {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') :
    Close (fun n Ws i => X n Ws i - Y n Ws i) (fun n Ws i => X' n Ws i - Y' n Ws i) := by
  have := close_add hX (close_neg hY)
  simpa [sub_eq_add_neg] using this

lemma close_const_mul {X X' : RVec M} (hX : Close X X') (a : ℝ) :
    Close (fun n Ws i => a * X n Ws i) (fun n Ws i => a * X' n Ws i) := by
  refine msToZero_of_le (c := a ^ 2) (fun n Ws => le_of_eq ?_) hX
  rw [← ms_const_mul]; congr 1; funext i; ring

lemma close_lip {X X' : RVec M} (hX : Close X X') {g : ℝ → ℝ} {L : ℝ} (hg : ∀ x y, |g x - g y| ≤ L * |x - y|) :
    Close (fun n Ws i => g (X n Ws i)) (fun n Ws i => g (X' n Ws i)) := by
  refine msToZero_of_le (c := L ^ 2) (fun n Ws => ?_) hX
  rw [← ms_const_mul]
  exact ms_le_of_abs_le fun i => (hg _ _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (le_abs_self L) (abs_nonneg _))

/-- ToZero of the summed mean squares of finitely many close pairs. -/
lemma toZero_sum_ms {t : ℕ} {X X' : Fin t → RVec M} (h : ∀ r, Close (X r) (X' r)) :
    ToZero (M := M) fun n Ws => ∑ r, ms (fun i => X r n Ws i - X' r n Ws i) := by
  intro ε hε
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |∑ r, ms (fun i => X r n Ws i - X' r n Ws i)|) => ?_)
    (sum_msToZero (V := fun r n Ws i => X r n Ws i - X' r n Ws i) h ε hε)
  show ε ≤ ∑ r, ms (fun i => X r n Ws i - X' r n Ws i)
  rwa [abs_of_nonneg (sum_nonneg fun r _ => ms_nonneg _)] at hw

lemma close_vec_lip {t : ℕ} {X X' : Fin t → RVec M} (h : ∀ r, Close (X r) (X' r)) {g : (Fin t → ℝ) → ℝ} {L : ℝ}
    (hg : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) :
    Close (fun n Ws i => g fun r => X r n Ws i) (fun n Ws i => g fun r => X' r n Ws i) := by
  rw [Close, msToZero_iff]
  refine toZero_of_le (fun n Ws => ?_) (toZero_const_mul (toZero_sum_ms h) (L ^ 2))
  rw [abs_of_nonneg (ms_nonneg _)]
  refine le_trans ?_ (le_abs_self _)
  have hpt : ∀ i, (g (fun r => X r n Ws i) - g (fun r => X' r n Ws i)) ^ 2
      ≤ L ^ 2 * ∑ r, (X r n Ws i - X' r n Ws i) ^ 2 := by
    intro i
    have h1 := hg (fun r => X r n Ws i) (fun r => X' r n Ws i)
    have h2 := norm_sq_le_sum_sq ((fun r => X r n Ws i) - (fun r => X' r n Ws i))
    simp only [Pi.sub_apply] at h2
    rw [← sq_abs]
    calc |g _ - g _| ^ 2 ≤ (|L| * ‖(fun r => X r n Ws i) - fun r => X' r n Ws i‖) ^ 2 :=
          pow_le_pow_left₀ (abs_nonneg _) (h1.trans (mul_le_mul_of_nonneg_right (le_abs_self L) (norm_nonneg _))) 2
      _ = L ^ 2 * ‖(fun r => X r n Ws i) - fun r => X' r n Ws i‖ ^ 2 := by rw [mul_pow, sq_abs]
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (sq_nonneg L)
  show (∑ i, (g (fun r => X r n Ws i) - g (fun r => X' r n Ws i)) ^ 2) / n
    ≤ L ^ 2 * ∑ r, (∑ i, (X r n Ws i - X' r n Ws i) ^ 2) / n
  calc (∑ i, (g (fun r => X r n Ws i) - g (fun r => X' r n Ws i)) ^ 2) / n
      ≤ (∑ i, L ^ 2 * ∑ r, (X r n Ws i - X' r n Ws i) ^ 2) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)
    _ = L ^ 2 * ∑ r, (∑ i, (X r n Ws i - X' r n Ws i) ^ 2) / n := by
        rw [← mul_sum, sum_comm, mul_div_assoc, sum_div]

lemma msBdd_of_close {X X' : RVec M} (h : Close X X') (h' : MsBdd X') : MsBdd X := by
  have h0 : BddInProb (M := M) fun n Ws => ms (fun i => X n Ws i - X' n Ws i) :=
    bddInProb_of_tendsto 0 fun ε hε => by
      refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |ms (fun i => X n Ws i - X' n Ws i) - 0|) => ?_) (h ε hε)
      show ε ≤ ms _
      rwa [sub_zero, abs_of_nonneg (ms_nonneg _)] at hw
  refine bddInProb_of_le (fun n Ws => ?_) (bddInProb_add (bddInProb_const_mul h0 (by norm_num : (0 : ℝ) ≤ 2))
    (bddInProb_const_mul h' (by norm_num : (0 : ℝ) ≤ 2)))
  have := ms_add_le' (fun i => X n Ws i - X' n Ws i) (X' n Ws)
  simpa using this

lemma msBdd_of_bound {X : RVec M} {B : ℝ} (h : ∀ n Ws i, |X n Ws i| ≤ B) : MsBdd X := by
  refine bddInProb_of_le (fun n Ws => ?_) (bddInProb_const (B ^ 2))
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp [ms, sq_nonneg]
  unfold ms
  rw [div_le_iff₀ (Nat.cast_pos.2 hn)]
  calc ∑ i, X n Ws i ^ 2 ≤ ∑ _i : Fin n, B ^ 2 := sum_le_sum fun i _ => by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (h n Ws i) 2
    _ = B ^ 2 * n := by simp [mul_comm]

lemma ms_mul_sq_le {n : ℕ} (x d : Fin n → ℝ) {B : ℝ} (hd : ∀ i, |d i| ≤ 2 * B) :
    ms (fun i => x i * d i) ^ 2 ≤ (∑ i, x i ^ 4) / n * (4 * B ^ 2 * ms d) := by
  have h1 := avg_mul_sq_le (fun i => x i ^ 2) (fun i => d i ^ 2)
  have he : ms (fun i => x i * d i) = (∑ i, x i ^ 2 * d i ^ 2) / n := by
    unfold ms; congr 1; exact sum_congr rfl fun i _ => by ring
  have h2 : ms (fun i => x i ^ 2) = (∑ i, x i ^ 4) / n := by
    unfold ms; congr 1; exact sum_congr rfl fun i _ => by ring
  have h3 : ms (fun i => d i ^ 2) ≤ 4 * B ^ 2 * ms d := by
    unfold ms
    rw [mul_div_assoc', mul_sum]
    refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    have h4 : d i ^ 2 ≤ (2 * B) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hd i) 2
    nlinarith [sq_nonneg (d i)]
  have h0 : 0 ≤ ms (fun i => x i ^ 2) := ms_nonneg _
  rw [he]
  calc _ ≤ ms (fun i => x i ^ 2) * ms (fun i => d i ^ 2) := h1
    _ ≤ ms (fun i => x i ^ 2) * (4 * B ^ 2 * ms d) := mul_le_mul_of_nonneg_left h3 h0
    _ = _ := by rw [h2]

/-- Product with a bounded factor; the unbounded factor's second version has a bounded fourth moment. -/
lemma close_mul_bdd {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') {B : ℝ} (hB : 0 ≤ B)
    (hYB : ∀ n Ws i, |Y n Ws i| ≤ B) (hY'B : ∀ n Ws i, |Y' n Ws i| ≤ B) (h4 : Bdd4 X') :
    Close (fun n Ws i => X n Ws i * Y n Ws i) (fun n Ws i => X' n Ws i * Y' n Ws i) := by
  set P : RV M := fun n Ws => ms (fun i => X' n Ws i * (Y n Ws i - Y' n Ws i)) with hPdef
  have hdY := msToZero_iff.1 hY
  have hdX := msToZero_iff.1 hX
  have hP : ToZero P := by
    refine toZero_of_sq_le (W := fun n Ws => ms (fun i => Y n Ws i - Y' n Ws i)
      * (4 * B ^ 2 * ((∑ i, X' n Ws i ^ 4) / n))) ?_ fun n Ws => ?_
    · refine toZero_of_le_mul hdY (bddInProb_const_mul (a := 4 * B ^ 2) h4 (by positivity)) fun n Ws => ?_
      have hA : 0 ≤ (∑ i, X' n Ws i ^ 4) / n :=
        div_nonneg (sum_nonneg fun i _ => by positivity) (Nat.cast_nonneg n)
      rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 4 * B ^ 2 * ((∑ i, X' n Ws i ^ 4) / n))]
    · have := ms_mul_sq_le (X' n Ws) (fun i => Y n Ws i - Y' n Ws i) (B := B)
        (fun i => (abs_sub _ _).trans (by linarith [hYB n Ws i, hY'B n Ws i]))
      rw [hPdef]; linarith
  rw [Close, msToZero_iff]
  refine toZero_of_le (fun n Ws => ?_) (toZero_add (toZero_const_mul hdX (2 * B ^ 2)) (toZero_const_mul hP 2))
  rw [abs_of_nonneg (ms_nonneg _)]
  refine le_trans ?_ (le_abs_self _)
  have he : (fun i => X n Ws i * Y n Ws i - X' n Ws i * Y' n Ws i)
      = fun i => (X n Ws i - X' n Ws i) * Y n Ws i + X' n Ws i * (Y n Ws i - Y' n Ws i) := by
    funext i; ring
  rw [he]
  refine (ms_add_le' _ _).trans ?_
  have h1 : ms (fun i => (X n Ws i - X' n Ws i) * Y n Ws i) ≤ B ^ 2 * ms (fun i => X n Ws i - X' n Ws i) := by
    rw [← ms_const_mul]
    refine ms_le_of_abs_le fun i => ?_
    rw [abs_mul, abs_mul, abs_of_nonneg hB, mul_comm B]
    exact mul_le_mul_of_nonneg_left (hYB n Ws i) (abs_nonneg _)
  show _ ≤ 2 * B ^ 2 * ms (fun i => X n Ws i - X' n Ws i) + 2 * P n Ws
  linarith

/-- A random scalar multiple. -/
lemma close_smul {α α' : RV M} (hα : ToZero fun n Ws => α n Ws - α' n Ws)
    (hα' : BddInProb fun n Ws => |α' n Ws|) {X X' : RVec M} (hX : Close X X') (hX' : MsBdd X') :
    Close (fun n Ws i => α n Ws * X n Ws i) (fun n Ws i => α' n Ws * X' n Ws i) := by
  have hdX := msToZero_iff.1 hX
  have hd : BddInProb (M := M) fun n Ws => |α n Ws - α' n Ws| :=
    bddInProb_of_tendsto 0 fun ε hε => toZero_of_le (fun n Ws => by rw [sub_zero, abs_abs]) hα ε hε
  have hZ1 : BddInProb (M := M) fun n Ws => 2 * (|α' n Ws| + |α n Ws - α' n Ws|) ^ 2 :=
    bddInProb_const_mul (bddInProb_pow (bddInProb_add hα' hd) (fun n Ws => by positivity) 2) (by norm_num)
  have hT1 : ToZero (M := M) fun n Ws => 2 * α n Ws ^ 2 * ms (fun i => X n Ws i - X' n Ws i) := by
    refine toZero_of_le_mul hdX hZ1 fun n Ws => ?_
    have h0 := ms_nonneg (fun i => X n Ws i - X' n Ws i)
    rw [abs_of_nonneg (by positivity), abs_of_nonneg h0]
    have : α n Ws ^ 2 ≤ (|α' n Ws| + |α n Ws - α' n Ws|) ^ 2 := by
      rw [← sq_abs]
      refine pow_le_pow_left₀ (abs_nonneg _) ?_ 2
      have := abs_add_le (α' n Ws) (α n Ws - α' n Ws)
      simpa using this
    nlinarith
  have hT2 : ToZero (M := M) fun n Ws => 2 * (α n Ws - α' n Ws) ^ 2 * ms (X' n Ws) := by
    refine toZero_of_le_mul hα (bddInProb_const_mul (bddInProb_mul hd hX' (fun n Ws => abs_nonneg _)
      (fun n Ws => ms_nonneg _)) (by norm_num : (0 : ℝ) ≤ 2)) fun n Ws => ?_
    have h0 := ms_nonneg (X' n Ws)
    rw [abs_of_nonneg (by positivity), sq, ← abs_mul_abs_self (α n Ws - α' n Ws)]
    nlinarith [abs_nonneg (α n Ws - α' n Ws)]
  rw [Close, msToZero_iff]
  refine toZero_of_le (fun n Ws => ?_) (toZero_add hT1 hT2)
  rw [abs_of_nonneg (ms_nonneg _)]
  refine le_trans ?_ (le_abs_self _)
  have he : (fun i => α n Ws * X n Ws i - α' n Ws * X' n Ws i)
      = fun i => α n Ws * (X n Ws i - X' n Ws i) + (α n Ws - α' n Ws) * X' n Ws i := by
    funext i; ring
  rw [he]
  refine (ms_add_le' _ _).trans ?_
  rw [ms_const_mul, ms_const_mul]
  linarith

lemma ms_le_sq_of_abs_le {n : ℕ} {Y : Fin n → ℝ} {B : ℝ} (h : ∀ i, |Y i| ≤ B) : ms Y ≤ B ^ 2 := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp [ms]; positivity
  unfold ms
  rw [div_le_iff₀ (Nat.cast_pos.2 hn)]
  calc ∑ i, Y i ^ 2 ≤ ∑ _i : Fin n, B ^ 2 := sum_le_sum fun i _ => by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
    _ = B ^ 2 * n := by simp [mul_comm]

/-- Averages of products of close pairs (one factor bounded) are close. -/
lemma avg_close {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') (hX' : MsBdd X') {B : ℝ}
    (hYB : ∀ n Ws i, |Y n Ws i| ≤ B) :
    ToZero fun n Ws => (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n := by
  have hdX := msToZero_iff.1 hX
  have hdY := msToZero_iff.1 hY
  have hT : ToZero (M := M) fun n Ws => 2 * B ^ 2 * ms (fun i => X n Ws i - X' n Ws i)
      + 2 * (ms (fun i => Y n Ws i - Y' n Ws i) * ms (X' n Ws)) :=
    toZero_add (toZero_const_mul hdX _) (toZero_const_mul (toZero_of_le_mul hdY hX' fun n Ws => by
      rw [abs_mul, abs_of_nonneg (ms_nonneg (X' n Ws))]) 2)
  refine toZero_of_sq_le hT fun n Ws => ?_
  have he : (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n
      = (∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n + (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n := by
    rw [← sub_div, ← add_div, ← sum_sub_distrib, ← sum_add_distrib]
    congr 1; exact sum_congr rfl fun i _ => by ring
  rw [he]
  have h1 := avg_mul_sq_le (fun i => X n Ws i - X' n Ws i) (Y n Ws)
  have h2 := avg_mul_sq_le (X' n Ws) (fun i => Y n Ws i - Y' n Ws i)
  have h3 : ms (Y n Ws) ≤ B ^ 2 := ms_le_sq_of_abs_le (hYB n Ws)
  have h0 := ms_nonneg (fun i => X n Ws i - X' n Ws i)
  have h1' : ((∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n) ^ 2 ≤ B ^ 2 * ms (fun i => X n Ws i - X' n Ws i) := by
    refine h1.trans ?_
    rw [mul_comm]; exact mul_le_mul_of_nonneg_right h3 h0
  have h2' : ((∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n) ^ 2
      ≤ ms (fun i => Y n Ws i - Y' n Ws i) * ms (X' n Ws) := by rw [mul_comm]; exact h2
  nlinarith [sq_nonneg ((∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n
    - (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n)]

end TensorEngine.Programs.InProb
