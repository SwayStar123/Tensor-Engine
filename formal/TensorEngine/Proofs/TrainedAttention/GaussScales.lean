/- The Gaussian attention witness, part 3: the hypotheses of the trained attention theorem that do not involve the
   probability of anything -- `Scales` (sizes Θ(N), the engine's init scales and Adam learning rates as upper bounds,
   the lower bounds of the two norm inputs), `Struct`, `AdamNet` (nonzero history of every matrix and gain) and
   `GaussInit` (the init matrices are the scaled Gaussian arrays). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedAttention.Witness
import TensorEngine.Proofs.TrainedAttention.GaussMeas

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

theorem val_w (q : ℚ) : val A r (Attn.width q) = (q : ℝ) := by
  simp [val, A, r, Attn.width, Exp.get]

theorem val_s (q : ℚ) : val A r (Attn.seq q) = 0 := by
  simp [val, A, r, Attn.seq, Exp.get]

theorem val_one' : val A r Exp.one = 0 := by
  simp [val, Exp.one, Exp.get]

theorem D_ge (N : ℝ) : N ≤ (D N : ℝ) := by
  have := Nat.le_ceil N
  simp only [D, Nat.cast_add, Nat.cast_one]
  linarith

theorem D_le (N : ℝ) (hN : 1 ≤ N) : (D N : ℝ) ≤ 3 * N := by
  have := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  simp only [D, Nat.cast_add, Nat.cast_one]
  linarith

theorem D_pos (N : ℝ) : 0 < D N := Nat.succ_pos _

theorem nd_eq (N : ℝ) : nd H D N = Cfg.Hn * D N := by simp [nd, H]

theorem hT_pos : (0 : ℝ) < Cfg.Tn := by have := Cfg.hT; exact_mod_cast (by omega : 0 < Cfg.Tn)
theorem hH_pos : (0 : ℝ) < Cfg.Hn := by have := Cfg.hH; exact_mod_cast (by omega : 0 < Cfg.Hn)

theorem sizeTheta_D : SizeTheta A r D (Attn.width 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_w]
  simp only [Rat.cast_one, Real.rpow_one, one_mul]
  exact ⟨D_ge N, D_le N hN⟩

theorem sizeTheta_nd : SizeTheta A r (nd H D) (Attn.width 1) := by
  refine ⟨Cfg.Hn, 3 * Cfg.Hn, hH_pos, by linarith [hH_pos], fun N hN => ?_⟩
  rw [val_w]
  simp only [Rat.cast_one, Real.rpow_one, nd_eq, Nat.cast_mul]
  have := D_ge N
  have := D_le N hN
  have := hH_pos
  constructor <;> nlinarith

theorem sizeTheta_V : SizeTheta A r V Exp.one := by
  refine ⟨Cfg.Tn, Cfg.Tn, hT_pos, hT_pos, fun N hN => ?_⟩
  simp [V, val_one']

theorem sizeTheta_T : SizeTheta A r T (Attn.seq 1) := by
  refine ⟨Cfg.Tn, Cfg.Tn, hT_pos, hT_pos, fun N hN => ?_⟩
  rw [val_s]
  simp [T]

/-- A bound by a constant gives `Upper` at the unit scale. -/
theorem upper_one' (f : ℝ → ℝ) (C : ℝ) (h : ∀ N : ℝ, 1 ≤ N → f N ≤ C) : Upper A r f Exp.one :=
  ⟨C, fun N hN => by rw [val_one', mul_zero, Real.rpow_zero, mul_one]; exact h N hN⟩

theorem lower_one' (f : ℝ → ℝ) (c : ℝ) (hc : 0 < c) (h : ∀ N : ℝ, 1 ≤ N → c ≤ f N) : Lower A r f Exp.one :=
  ⟨c, hc, fun N hN => by rw [val_one', mul_zero, Real.rpow_zero, mul_one]; exact h N hN⟩

/-- `Upper` at width exponent q: f N ≤ C N^(2 q). -/
theorem upper_width (f : ℝ → ℝ) (q : ℚ) (C : ℝ) (h : ∀ N : ℝ, 1 ≤ N → f N ≤ C * N ^ ((2 * q : ℚ) : ℝ)) :
    Upper A r f (Attn.width q) :=
  ⟨C, fun N hN => by rw [val_w]; push_cast at h ⊢; exact h N hN⟩

theorem ee_eq (N : ℝ) (hN : 1 ≤ N) : ee N = N⁻¹ := by
  unfold ee; exact abs_of_pos (inv_pos.2 (by linarith))

theorem scales : Scales A r p V H D T (Attn.width 1) (Attn.width (-1)) where
  sV := sizeTheta_V
  sD := sizeTheta_D
  sn := sizeTheta_nd
  sT := sizeTheta_T
  ke := upper_one' _ 1 fun N _ => by simp [p]
  keL := lower_one' _ 1 one_pos fun N _ => by simp [p]
  sE := upper_one' _ 1 fun N _ => by simp [p]
  sEL := lower_one' _ 1 one_pos fun N _ => by simp [p]
  aE := upper_one' _ 4 fun N _ => by norm_num [p]
  gE := upper_one' _ 16 fun N _ => by norm_num [p]
  kq := upper_one' _ 1 fun N _ => by simp [p]
  kk := upper_one' _ 1 fun N _ => by simp [p]
  kv := upper_one' _ 1 fun N _ => by simp [p]
  ko := upper_one' _ 1 fun N _ => by simp [p]
  ku := upper_one' _ 1 fun N _ => by simp [p]
  sQ := upper_width _ (-1 / 2) 1 fun N hN => by
    have hN0 : 0 < N := by linarith
    simp only [p, one_mul]
    rw [inv_pow, Real.sq_sqrt hN0.le, show ((2 * (-1 / 2 : ℚ) : ℚ) : ℝ) = -1 by norm_num, Real.rpow_neg_one]
  sK := upper_width _ (-1 / 2) 1 fun N hN => by
    have hN0 : 0 < N := by linarith
    simp only [p, one_mul]
    rw [inv_pow, Real.sq_sqrt hN0.le, show ((2 * (-1 / 2 : ℚ) : ℚ) : ℝ) = -1 by norm_num, Real.rpow_neg_one]
  sV' := upper_width _ (-1 / 2) 1 fun N hN => by
    have hN0 : 0 < N := by linarith
    simp only [p, one_mul]
    rw [inv_pow, Real.sq_sqrt hN0.le, show ((2 * (-1 / 2 : ℚ) : ℚ) : ℝ) = -1 by norm_num, Real.rpow_neg_one]
  sO := upper_width _ (-1 / 2) 1 fun N hN => by
    have hN0 : 0 < N := by linarith
    simp only [p, one_mul]
    rw [inv_pow, Real.sq_sqrt hN0.le, show ((2 * (-1 / 2 : ℚ) : ℚ) : ℝ) = -1 by norm_num, Real.rpow_neg_one]
  sU := upper_width _ (-1) 1 fun N hN => by
    simp only [p, one_mul]
    rw [show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [inv_pow]
  aQ := upper_width _ (-1) 4 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  aK := upper_width _ (-1) 4 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  aV := upper_width _ (-1) 4 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  aO := upper_width _ (-1) 4 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  aU := upper_width _ (-1) 4 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  gQ := upper_width _ (-1) 16 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  gK := upper_width _ (-1) 16 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  gV := upper_width _ (-1) 16 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  gO := upper_width _ (-1) 16 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  gU := upper_width _ (-1) 16 fun N hN => by
    simp only [p]
    rw [ee_eq N hN, show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg (by linarith)]
    norm_num [mul_pow, inv_pow]
  γ := upper_one' _ 1 fun N _ => by simp [p]
  aG := upper_one' _ 4 fun N _ => by norm_num [p]
  γf := upper_one' _ 1 fun N _ => by simp [p]
  aGf := upper_one' _ 4 fun N _ => by norm_num [p]
  κ := upper_width _ (-1) 1 fun N hN => by
    have hN0 : 0 < N := by linarith
    simp only [p, one_mul]
    rw [show ((2 * (-1 : ℚ) : ℚ) : ℝ) = -2 by norm_num, Real.rpow_neg hN0.le]
    show (1 / (D N : ℝ)) ^ 2 ≤ (N ^ (2 : ℝ))⁻¹
    rw [one_div, inv_pow, show (N ^ (2 : ℝ)) = N ^ 2 by norm_cast]
    exact inv_anti₀ (by positivity) (pow_le_pow_left₀ hN0.le (D_ge N) 2)
  xl := lower_one' _ (1 / 2) (by norm_num) fun N _ => by simp [p]
  xlf := lower_one' _ (1 / 16) (by norm_num) fun N _ => by simp [p]
  κD := by
    rw [val_w, val_w]
    norm_num

/-! ### structure, Adam history, Gaussian init -/

theorem struct : Struct net p where
  pos := fun N _ => ⟨by have := Cfg.hT; show 0 < Cfg.Tn; omega, by have := Cfg.hH; show 0 < Cfg.Hn; omega, D_pos N⟩
  mult := fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  eps := fun _ _ _ => ⟨zero_le_one, zero_le_one⟩
  postDivisor := fun _ _ _ => ⟨fun _ _ => add_pos_of_nonneg_of_pos (meanSquare_nonneg _ _) zero_lt_one,
    fun _ => add_pos_of_nonneg_of_pos (meanSquare_nonneg _ _) zero_lt_one⟩
  gains := fun N _ _ => ⟨fun i => by simp [p], fun i => by simp [p]⟩
  xpos := fun _ _ => ⟨by norm_num [p], by norm_num [p]⟩
  last := fun N _ _ k => by
    have hk := k.2
    show k.val ≤ Cfg.Tn - 1
    simp only [T] at hk
    omega

theorem gaussInit : GaussInit net p Ze Zq Zk Zv Zo Zu where
  e := fun _ _ _ _ => rfl
  q := fun _ _ _ _ => rfl
  k := fun _ _ _ _ => rfl
  v := fun _ _ _ _ => rfl
  o := fun _ _ _ _ => rfl
  u := fun _ _ _ _ => rfl

open Witness in
/-- Two Adam steps (β₁ = β₂ = 3/4, ε = 1) of the constant gradient 1 with learning rate c: step and grown part -c/2. -/
theorem adamMat_const {m nn : ℕ} (c : ℝ) (dW G : Fin m → Fin nn → ℝ) (hΔ : ∀ i j, dW i j = -c / 2)
    (hG : ∀ i j, G i j = -c / 2) : AdamMat dW G (3 / 4) (3 / 4) 1 2 (fun _ => c) := by
  refine ⟨fun _ _ _ => 1, fun i j => ?_, fun i j => ?_⟩
  · rw [hΔ, adamDir_one 2 (Or.inr rfl)]; ring
  · rw [hG]
    simp [Finset.sum_Ico_succ_top, adamDir_one 1 (Or.inl rfl)]
    ring

open Witness in
theorem adamVec_const {n : ℕ} (c : ℝ) (dΓ : Fin n → ℝ) (h : ∀ i, dΓ i = -c / 2) :
    AdamVec dΓ (3 / 4) (3 / 4) 1 2 (fun _ => c) :=
  ⟨fun _ _ => 1, fun i => by rw [h, adamDir_one 2 (Or.inr rfl)]; ring⟩

open Witness in
/-- The schedule η ≡ e (e ≥ 0): entry bounds a = 2 e, g = 4 e. -/
def schedConst (e : ℝ → ℝ) (he : ∀ N, 0 ≤ e N) (a g : ℝ → ℝ) (ha : ∀ N, a N = 2 * e N)
    (hg : ∀ N, g N = 4 * e N) : Sched (3 / 4) (3 / 4) 2 a g :=
  ⟨fun _ N => e N, fun N => 2 * e N, fun s _ _ N => by
      rw [abs_of_nonneg (he N)]
      linarith [he N],
    fun N => by simp [ha N, Witness.adamCSMax_val], fun N => by
      rw [hg N, Witness.adamCSMax_val]
      ring⟩

theorem ee_nonneg (N : ℝ) : 0 ≤ ee N := abs_nonneg _

/-- **Every matrix and gain has a nontrivial training history**: two Adam steps (β₁ = β₂ = 3/4, ε = 1) of the
    constant gradient 1; learning rate 1 for the embedding and the gains, 1/N for the hidden and readout matrices. -/
theorem adamNet : AdamNet net p := by
  have hones : ∀ N : ℝ, (0 : ℝ) ≤ 1 := fun _ => zero_le_one
  exact ⟨3 / 4, 3 / 4, 1, 2, by norm_num, by norm_num, by norm_num, by norm_num, zero_le_one, by norm_num,
    ⟨schedConst (fun _ => 1) (fun _ => zero_le_one) _ _ (fun N => by simp [p]) (fun N => by simp [p]),
      fun N ω => adamMat_const (1 : ℝ) _ _ (fun _ _ => by simp [net, inst]) (fun _ _ => by simp [net, inst])⟩,
    ⟨schedConst ee ee_nonneg _ _ (fun N => rfl) (fun N => rfl),
      fun N ω => adamMat_const _ _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨schedConst ee ee_nonneg _ _ (fun N => rfl) (fun N => rfl),
      fun N ω => adamMat_const _ _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨schedConst ee ee_nonneg _ _ (fun N => rfl) (fun N => rfl),
      fun N ω => adamMat_const _ _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨schedConst ee ee_nonneg _ _ (fun N => rfl) (fun N => rfl),
      fun N ω => adamMat_const _ _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨schedConst ee ee_nonneg _ _ (fun N => rfl) (fun N => rfl),
      fun N ω => adamMat_const _ _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨fun _ => 4, schedConst (fun _ => 1) (fun _ => zero_le_one) _ _ (fun N => by simp [p]) (fun N => by simp),
      fun N ω => adamVec_const (1 : ℝ) _ (fun _ => by simp [net, inst])⟩,
    ⟨fun _ => 4, schedConst (fun _ => 1) (fun _ => zero_le_one) _ _ (fun N => by simp [p]) (fun N => by simp),
      fun N ω => adamVec_const (1 : ℝ) _ (fun _ => by simp [net, inst])⟩⟩

end TensorEngine.Rules.TrainedAttn.Gw
