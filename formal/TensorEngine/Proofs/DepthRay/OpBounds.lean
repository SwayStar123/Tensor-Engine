/- Per-block operator-norm bounds for the executed single-matrix pre-norm network (`Programs.PreNorm.netX`, `netDk`).

   `PreNormLimit/OneStep.lean` bounds the stream and the backward signals on the event ‖W_l/√n‖ ≤ 8 for every block. Here
   block l has its own bound R_l (`Stab.OpNormLe (W_l/√n) (R l)`), and only the depth sum enters (Σ R ≤ R̄ L): with
   c = c0/L the products Π(1 + |c| K R_l) ≤ exp(c0 K R̄) are bounded in L. K bounds the norm's gain: its backward at the
   stream (`VjpGain`; |γ|/ρ when r(x_l) ≥ ρ, `nrm_vjp_le_sharp`) and its secant between two streams (|γ|/ρ when both
   have r ≥ ρ, `nrm_nz_sub_le_pair`). Also the comparison of two streams (different weights and embedding): the
   init-weight secant plus the weight difference, and a Gronwall lemma with per-step coefficients. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.PreNormLimit.OneStepScaled

open Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs TensorEngine.Programs.PreNorm
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_le_mul nrm_sub_le
  Bounds nrm_act_le nrm_act_sub_le ms_nonneg')

/-! ### Operator norms of matrices -/

section Mat

variable {n : ℕ}

lemma sum_sq_eq (hn : 0 < n) (y : Fin n → ℝ) : ∑ i, y i ^ 2 = n * Stab.ms y := by
  have : (n : ℝ) ≠ 0 := by positivity
  unfold Stab.ms
  field_simp

/-- ‖A y‖ ≤ |C| ‖y‖ in the root mean square, from `OpNormLe A C`. -/
lemma nrm_mv_le {A : Fin n → Fin n → ℝ} {C : ℝ} (h : Stab.OpNormLe A C) (y : Fin n → ℝ) :
    nrm (mv A y) ≤ |C| * nrm y := by
  have h1 : Stab.ms (mv A y) ≤ (|C| * nrm y) ^ 2 := by
    rw [mul_pow, nrm_sq, sq_abs]
    unfold Stab.ms
    rw [mul_div_assoc']
    exact div_le_div_of_nonneg_right (h y) (Nat.cast_nonneg n)
  unfold nrm
  calc Real.sqrt (Stab.ms (mv A y)) ≤ Real.sqrt ((|C| * nrm y) ^ 2) := Real.sqrt_le_sqrt h1
    _ = |C| * nrm y := Real.sqrt_sq (by have := nrm_nonneg y; positivity)

/-- The converse: a bound in the root mean square is `OpNormLe`. -/
lemma opNormLe_of_nrm (hn : 0 < n) {A : Fin n → Fin n → ℝ} {C : ℝ}
    (h : ∀ y, nrm (mv A y) ≤ C * nrm y) : Stab.OpNormLe A C := by
  intro y
  have h1 : Stab.ms (mv A y) ≤ (C * nrm y) ^ 2 := by
    have := pow_le_pow_left₀ (nrm_nonneg _) (h y) 2
    rwa [nrm_sq] at this
  have e : ∑ i, (∑ j, A i j * y j) ^ 2 = n * Stab.ms (mv A y) := sum_sq_eq hn (mv A y)
  rw [e, mul_pow, nrm_sq] at *
  rw [sum_sq_eq hn y]
  nlinarith [h1]

lemma opNormLe_mono {A : Fin n → Fin n → ℝ} {a b : ℝ} (h : Stab.OpNormLe A a) (ha : 0 ≤ a) (hab : a ≤ b) :
    Stab.OpNormLe A b := fun y =>
  (h y).trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ ha hab 2) (sum_nonneg fun _ _ => sq_nonneg _))

lemma opNormLe_zero : Stab.OpNormLe (fun _ _ : Fin n => (0 : ℝ)) 0 := fun y => by simp

lemma opNormLe_add (hn : 0 < n) {A B : Fin n → Fin n → ℝ} {a b : ℝ} (hA : Stab.OpNormLe A a)
    (hB : Stab.OpNormLe B b) (ha : 0 ≤ a) (hb : 0 ≤ b) : Stab.OpNormLe (fun i j => A i j + B i j) (a + b) := by
  refine opNormLe_of_nrm hn fun y => ?_
  have e : mv (fun i j => A i j + B i j) y = fun i => mv A y i + mv B y i :=
    funext fun i => by simp [mv, add_mul, Finset.sum_add_distrib]
  rw [e]
  have h1 := nrm_mv_le hA y
  have h2 := nrm_mv_le hB y
  rw [abs_of_nonneg ha] at h1
  rw [abs_of_nonneg hb] at h2
  linarith [nrm_add_le (mv A y) (mv B y)]

lemma opNormLe_smul (hn : 0 < n) (s : ℝ) {A : Fin n → Fin n → ℝ} {a : ℝ} (hA : Stab.OpNormLe A a) (ha : 0 ≤ a) :
    Stab.OpNormLe (fun i j => s * A i j) (|s| * a) := by
  refine opNormLe_of_nrm hn fun y => ?_
  have e : mv (fun i j => s * A i j) y = fun i => s * mv A y i :=
    funext fun i => by simp [mv, mul_assoc, Finset.mul_sum]
  rw [e, nrm_smul]
  have := nrm_mv_le hA y
  rw [abs_of_nonneg ha] at this
  calc |s| * nrm (mv A y) ≤ |s| * (a * nrm y) := by gcongr
    _ = |s| * a * nrm y := by ring

lemma opNormLe_sub (hn : 0 < n) {A B : Fin n → Fin n → ℝ} {a b : ℝ} (hA : Stab.OpNormLe A a)
    (hB : Stab.OpNormLe B b) (ha : 0 ≤ a) (hb : 0 ≤ b) : Stab.OpNormLe (fun i j => A i j - B i j) (a + b) := by
  have h := opNormLe_add hn hA (opNormLe_smul hn (-1) hB hb) ha (mul_nonneg (abs_nonneg _) hb)
  simpa [sub_eq_add_neg] using h

/-- The rank-one matrix a bᵀ/n has operator norm at most ‖a‖ ‖b‖ (root mean squares). -/
lemma opNormLe_rankOne (hn : 0 < n) (a b : Fin n → ℝ) :
    Stab.OpNormLe (fun i j => a i * b j / n) (nrm a * nrm b) := by
  refine opNormLe_of_nrm hn fun y => ?_
  set s := (∑ j, b j * y j) / n with hs
  have e : mv (fun i j => a i * b j / n) y = fun i => s * a i := by
    funext i
    simp only [mv, hs, Finset.sum_div, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [e, nrm_smul]
  have h1 : |s| ≤ nrm b * nrm y := abs_avg_le b y
  have := nrm_nonneg a
  calc |s| * nrm a ≤ (nrm b * nrm y) * nrm a := by gcongr
    _ = nrm a * nrm b * nrm y := by ring

lemma linear_eq_mv (W : Fin n → Fin n → ℝ) (y : Fin n → ℝ) :
    Ops.linear (1 / Real.sqrt n) W y = mv (fun i j => W i j / Real.sqrt n) y :=
  funext fun i => by
    simp only [Ops.linear_apply, mv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring

lemma linearT_eq_mv (W : Fin n → Fin n → ℝ) (y : Fin n → ℝ) :
    Ops.linearT (1 / Real.sqrt n) W y = mv (fun j i => W i j / Real.sqrt n) y :=
  funext fun j => by
    simp only [Ops.linearT_apply, mv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- `nrm_linear_le` with the bound R of this block in place of 8. -/
lemma nrm_linear_le_R {W : Fin n → Fin n → ℝ} {R : ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (y : Fin n → ℝ) : nrm (Ops.linear (1 / Real.sqrt n) W y) ≤ |R| * nrm y := by
  rw [linear_eq_mv]
  exact nrm_mv_le hW y

/-- `nrm_linearT_le` with the bound R of this block in place of 8. -/
lemma nrm_linearT_le_R {W : Fin n → Fin n → ℝ} {R : ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (y : Fin n → ℝ) : nrm (Ops.linearT (1 / Real.sqrt n) W y) ≤ |R| * nrm y := by
  rw [linearT_eq_mv]
  exact nrm_mv_le (Stab.opNormLe_transpose hW) y

end Mat

/-! ### The norm backward's gain -/

section Vjp

/-- ms (α g + s x) expanded. -/
lemma ms_lincomb {n : ℕ} (α s : ℝ) (g x : Fin n → ℝ) :
    Stab.ms (fun i => α * g i + s * x i)
      = α ^ 2 * Stab.ms g + 2 * α * s * ((∑ i, g i * x i) / n) + s ^ 2 * Stab.ms x := by
  unfold Stab.ms
  simp only [← mul_div_assoc, ← add_div]
  congr 1
  simp only [Finset.mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- The executed norm backward at a point with r(x) ≥ ρ has gain at most |γ|/ρ: its Jacobian is γ/r times a
    contraction (`nrm_vjp_le_rho` has 2|γ|/ρ). -/
theorem nrm_vjp_le_sharp {n : ℕ} {ε : ℝ} (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (γ : ℝ) (g x : Fin n → ℝ)
    (hxρ : ρ ≤ rr ε x) : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ |γ| / ρ * nrm g := by
  have hr : 0 < rr ε x := lt_of_lt_of_le hρ hxρ
  have hms : Stab.ms x ≤ rr ε x ^ 2 := by rw [rr_sq0 hε]; linarith
  set r := rr ε x with hrdef
  set p := (∑ j, g j * x j) / n with hp
  have e : Ops.rmsnormGainVjp ε (fun _ => γ) g x = fun i => (γ / r) * g i + (-(γ * p / r ^ 3)) * x i :=
    funext (vjp_apply ε γ g x)
  have h1 : Stab.ms (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ (γ / r) ^ 2 * Stab.ms g := by
    rw [e, ms_lincomb]
    have hx0 := ms_nonneg' x
    have hq : 0 ≤ γ ^ 2 * p ^ 2 / r ^ 4 := by positivity
    have : (γ / r) ^ 2 * Stab.ms g + 2 * (γ / r) * (-(γ * p / r ^ 3)) * p + (-(γ * p / r ^ 3)) ^ 2 * Stab.ms x
        = (γ / r) ^ 2 * Stab.ms g - γ ^ 2 * p ^ 2 / r ^ 4 * (2 - Stab.ms x / r ^ 2) := by
      field_simp
      ring
    rw [this]
    have h2 : 1 ≤ 2 - Stab.ms x / r ^ 2 := by
      have : Stab.ms x / r ^ 2 ≤ 1 := (div_le_one (by positivity)).2 hms
      linarith
    nlinarith
  have h3 : nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ |γ| / r * nrm g := by
    unfold nrm
    calc Real.sqrt (Stab.ms (Ops.rmsnormGainVjp ε (fun _ => γ) g x)) ≤ Real.sqrt ((γ / r) ^ 2 * Stab.ms g) :=
          Real.sqrt_le_sqrt h1
      _ = |γ| / r * Real.sqrt (Stab.ms g) := by
          rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs, abs_div, abs_of_pos hr]
  exact h3.trans (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left (abs_nonneg γ) hρ hxρ) (nrm_nonneg g))

/-- The norm's secant between two points with r(x), r(y) ≥ ρ has gain |γ|/ρ: Dunkl–Williams in the ε-augmented space,
    nrm (nz y − nz x) ≤ 2|γ|/(r(x) + r(y)) nrm (y − x) (`nrm_nz_sub_le_rho`, with r(x) ≥ ρ alone, has 2|γ|/ρ). -/
theorem nrm_nz_sub_le_pair {n : ℕ} {ε : ℝ} (hε : 0 ≤ ε) {ρ : ℝ} (hρ : 0 < ρ) (γ : ℝ) (x y : Fin n → ℝ)
    (hx : ρ ≤ rr ε x) (hy : ρ ≤ rr ε y) :
    nrm (fun i => nz ε γ y i - nz ε γ x i) ≤ |γ| / ρ * nrm (fun i => y i - x i) := by
  set a := rr ε x with ha
  set b := rr ε y with hb
  have ha0 : 0 < a := hρ.trans_le hx
  have hb0 : 0 < b := hρ.trans_le hy
  set p := (∑ i, y i * x i) / n with hp
  have hmx : Stab.ms x = a ^ 2 - ε := by rw [ha, rr_sq0 hε]; ring
  have hmy : Stab.ms y = b ^ 2 - ε := by rw [hb, rr_sq0 hε]; ring
  have hpab : -(a * b) ≤ p := by
    have h1 := (abs_avg_le y x).trans (mul_le_mul (nrm_le_rr0 hε y) (nrm_le_rr0 hε x) (nrm_nonneg _) hb0.le)
    linarith [neg_abs_le p, mul_comm a b]
  have e1 : (fun i => nz ε γ y i - nz ε γ x i) = fun i => (γ / b) * y i + (-(γ / a)) * x i :=
    funext fun i => by rw [nz_apply, nz_apply]; ring
  have e2 : (fun i => y i - x i) = fun i => 1 * y i + (-1) * x i := funext fun i => by ring
  have hD : Stab.ms (fun i => y i - x i) = a ^ 2 + b ^ 2 - 2 * ε - 2 * p := by
    rw [e2, ms_lincomb, hmx, hmy]
    ring
  have hE : Stab.ms (fun i => nz ε γ y i - nz ε γ x i)
      = γ ^ 2 * (2 - ε / a ^ 2 - ε / b ^ 2 - 2 * p / (a * b)) := by
    rw [e1, ms_lincomb, hmx, hmy]
    field_simp
    ring
  have hkey : 4 * (a ^ 2 + b ^ 2 - 2 * ε - 2 * p) / (a + b) ^ 2 - (2 - ε / a ^ 2 - ε / b ^ 2 - 2 * p / (a * b))
      = 2 * (a - b) ^ 2 * (a * b + p + ε) / (a * b * (a + b) ^ 2) + ε * (1 / a - 1 / b) ^ 2 := by
    field_simp
    ring
  have hnn : 0 ≤ 2 * (a - b) ^ 2 * (a * b + p + ε) / (a * b * (a + b) ^ 2) + ε * (1 / a - 1 / b) ^ 2 := by
    have : 0 ≤ a * b + p + ε := by linarith
    positivity
  have hρab : 4 / (a + b) ^ 2 ≤ 1 / ρ ^ 2 := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have hD0 : 0 ≤ a ^ 2 + b ^ 2 - 2 * ε - 2 * p := by rw [← hD]; exact ms_nonneg' _
  have hms : Stab.ms (fun i => nz ε γ y i - nz ε γ x i) ≤ (|γ| / ρ * nrm (fun i => y i - x i)) ^ 2 := by
    rw [mul_pow, nrm_sq, hD, hE, div_pow, sq_abs]
    calc γ ^ 2 * (2 - ε / a ^ 2 - ε / b ^ 2 - 2 * p / (a * b))
        ≤ γ ^ 2 * (4 / (a + b) ^ 2 * (a ^ 2 + b ^ 2 - 2 * ε - 2 * p)) := by
          refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg γ)
          have h4 : 4 / (a + b) ^ 2 * (a ^ 2 + b ^ 2 - 2 * ε - 2 * p)
              = 4 * (a ^ 2 + b ^ 2 - 2 * ε - 2 * p) / (a + b) ^ 2 := by ring
          linarith
      _ ≤ γ ^ 2 * (1 / ρ ^ 2 * (a ^ 2 + b ^ 2 - 2 * ε - 2 * p)) := by gcongr
      _ = γ ^ 2 / ρ ^ 2 * (a ^ 2 + b ^ 2 - 2 * ε - 2 * p) := by ring
  calc nrm (fun i => nz ε γ y i - nz ε γ x i) ≤ Real.sqrt ((|γ| / ρ * nrm (fun i => y i - x i)) ^ 2) :=
        Real.sqrt_le_sqrt hms
    _ = |γ| / ρ * nrm (fun i => y i - x i) := Real.sqrt_sq (mul_nonneg (div_nonneg (abs_nonneg γ) hρ.le) (nrm_nonneg _))

end Vjp

/-! ### Gronwall with per-step coefficients -/

lemma gronwall_var {a r κ : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k) (hr : ∀ k, 0 ≤ r k) (hκ : ∀ k, 0 ≤ κ k) (N : ℕ)
    (h : ∀ k < N, a (k + 1) ≤ (1 + r k) * a k + κ k) :
    a N ≤ Real.exp (∑ k ∈ range N, r k) * (a 0 + ∑ k ∈ range N, κ k) := by
  induction N with
  | zero => simp
  | succ N ih =>
      have h1 := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
      have h2 := h N (Nat.lt_succ_self N)
      have hP : 1 ≤ Real.exp (∑ k ∈ range N, r k) := Real.one_le_exp (sum_nonneg fun k _ => hr k)
      have he : 1 + r N ≤ Real.exp (r N) := by linarith [Real.add_one_le_exp (r N)]
      have hQ : 1 ≤ Real.exp (r N) := Real.one_le_exp (hr N)
      have hK : 0 ≤ ∑ k ∈ range N, κ k := sum_nonneg fun k _ => hκ k
      rw [sum_range_succ, sum_range_succ, Real.exp_add]
      set P := Real.exp (∑ k ∈ range N, r k)
      set Q := Real.exp (r N)
      set K := ∑ k ∈ range N, κ k
      have hk := hκ N
      have h3 : κ N ≤ P * Q * κ N := by nlinarith [mul_le_mul hP hQ zero_le_one (by linarith)]
      calc a (N + 1) ≤ (1 + r N) * a N + κ N := h2
        _ ≤ Q * a N + κ N := by gcongr; exact ha N
        _ ≤ Q * (P * (a 0 + K)) + κ N := by gcongr
        _ ≤ P * Q * (a 0 + (K + κ N)) := by nlinarith [ha 0]

/-! ### The network with per-block bounds -/

/-- The norm backward is K-bounded at every block input of the stream (W, u) (the backward half of `BaseGain`). -/
def VjpGain (act : ℝ → ℝ) (ε γ c K : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u : Fin n → ℝ) : Prop :=
  ∀ l < L, ∀ g : Fin n → ℝ, nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g (netX act ε γ c W u l)) ≤ K * nrm g

section Network

variable {act dact dl : ℝ → ℝ} {ε γ c : ℝ} {L n : ℕ} {A Bd Bl : ℝ}
variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (R : ℕ → ℝ)

/-- Forward: nrm x_l ≤ nrm u + |c| A |γ| Σ_{k<l} R_k. -/
theorem nrm_netX_le_R (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hR : ∀ l, 0 ≤ R l)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) :
    ∀ l, l ≤ L → nrm (netX act ε γ c W u l) ≤ nrm u + |c| * A * |γ| * ∑ k ∈ range l, R k := by
  intro l
  induction l with
  | zero => intro _; simp [netX]
  | succ l ih =>
      intro hl
      have h1 := ih (Nat.le_of_succ_le hl)
      have e : netX act ε γ c W u (l + 1) = fun i => netX act ε γ c W u l i
          + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i :=
        funext fun i => netX_succ_apply act ε γ c W u l i
      have h2 := nrm_add_le (netX act ε γ c W u l) (fun i => c * Ops.linear (1 / Real.sqrt n) (W l)
        (fun j => act (nz ε γ (netX act ε γ c W u l) j)) i)
      rw [nrm_smul] at h2
      have h3 := nrm_linear_le_R (hW l (Nat.lt_of_succ_le hl))
        (fun j => act (nz ε γ (netX act ε γ c W u l) j))
      rw [abs_of_nonneg (hR l)] at h3
      have h4 := nrm_branch_le0 (γ := γ) hε hb (netX act ε γ c W u l)
      have hRl := hR l
      rw [e, sum_range_succ]
      calc _ ≤ nrm (netX act ε γ c W u l) + |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l)
              (fun j => act (nz ε γ (netX act ε γ c W u l) j))) := h2
        _ ≤ (nrm u + |c| * A * |γ| * ∑ k ∈ range l, R k) + |c| * (R l * (A * |γ|)) := by
            gcongr
            exact h3.trans (by gcongr)
        _ = nrm u + |c| * A * |γ| * (∑ k ∈ range l, R k + R l) := by ring

/-- The increment of one backward step: the K-bounded norm backward at x of the branch gradient of a block with
    ‖W/√n‖ ≤ R has size at most |c| B_d K R nrm δ. -/
lemma nrm_branchVjp_le {K R : ℝ} (hK : 0 ≤ K) (hR : 0 ≤ R) (hb : Bounds act dact dl A Bd Bl)
    {W : Fin n → Fin n → ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R) (x δ : Fin n → ℝ)
    (hg : ∀ g : Fin n → ℝ, nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ K * nrm g) :
    nrm (Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x)
      ≤ |c| * Bd * K * R * nrm δ := by
  have h3 : nrm (branchGrad dact ε γ c W x δ) ≤ |c| * Bd * nrm (Ops.linearT (1 / Real.sqrt n) W δ) := by
    refine nrm_le_mul (mul_nonneg (abs_nonneg c) hb.hBd) _ _ fun i => ?_
    unfold branchGrad
    rw [abs_mul, abs_mul]
    have := hb.bdd (nz ε γ x i)
    gcongr
  have h4 := nrm_linearT_le_R hW δ
  rw [abs_of_nonneg hR] at h4
  calc _ ≤ K * (|c| * Bd * (R * nrm δ)) :=
        (hg _).trans (mul_le_mul_of_nonneg_left (h3.trans
          (mul_le_mul_of_nonneg_left h4 (mul_nonneg (abs_nonneg c) hb.hBd))) hK)
    _ = _ := by ring

/-- One backward step: the executed norm backward at x, K-bounded, applied to the branch gradient of a block with
    ‖W/√n‖ ≤ R, grows the signal by at most the factor 1 + |c| B_d K R. -/
lemma nrm_netDk_step_le {K R : ℝ} (hK : 0 ≤ K) (hR : 0 ≤ R) (hb : Bounds act dact dl A Bd Bl)
    {W : Fin n → Fin n → ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R) (x δ : Fin n → ℝ)
    (hg : ∀ g : Fin n → ℝ, nrm (Ops.rmsnormGainVjp ε (fun _ => γ) g x) ≤ K * nrm g) :
    nrm (fun i => δ i + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i)
      ≤ (1 + |c| * Bd * K * R) * nrm δ := by
  calc _ ≤ nrm δ + |c| * Bd * K * R * nrm δ :=
        (nrm_add_le δ _).trans (add_le_add le_rfl (nrm_branchVjp_le hK hR hb hW x δ hg))
    _ = (1 + |c| * Bd * K * R) * nrm δ := by ring

/-- Backward: nrm δ_(L-k) ≤ exp(|c| B_d K Σ_{j<k} R_(L-1-j)) B_ℓ nrm v when the norm backward is K-bounded at the stream. -/
theorem nrm_netDk_le_R {K : ℝ} (hK : 0 ≤ K) (hg : VjpGain act ε γ c K L W u) (hb : Bounds act dact dl A Bd Bl)
    (hR : ∀ l, 0 ≤ R l) (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) :
    ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k)
      ≤ Real.exp (|c| * Bd * K * ∑ j ∈ range k, R (L - (j + 1))) * (Bl * nrm v) := by
  intro k
  induction k with
  | zero =>
      intro _
      have : netDk act dact dl ε γ c L W u v 0 = fun i => dl (netOut act ε γ c L W u v) * v i := rfl
      rw [this, nrm_smul]
      simpa using mul_le_mul_of_nonneg_right (hb.bddl _) (nrm_nonneg v)
  | succ k ih =>
      intro hk
      have h1 := ih (Nat.le_of_succ_le hk)
      have hlt : L - (k + 1) < L := by omega
      have e : netDk act dact dl ε γ c L W u v (k + 1) = fun i => netDk act dact dl ε γ c L W u v k i
          + Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (W (L - (k + 1)))
            (netX act ε γ c W u (L - (k + 1))) (netDk act dact dl ε γ c L W u v k))
            (netX act ε γ c W u (L - (k + 1))) i := rfl
      have h2 := nrm_netDk_step_le (c := c) (γ := γ) hK (hR (L - (k + 1))) hb (hW _ hlt)
        (netX act ε γ c W u (L - (k + 1))) (netDk act dact dl ε γ c L W u v k) (hg (L - (k + 1)) hlt)
      have hBd := hb.hBd
      have hBl := hb.hBl
      have hRk := hR (L - (k + 1))
      have hv := nrm_nonneg v
      have hδ0 := nrm_nonneg (netDk act dact dl ε γ c L W u v k)
      rw [e, sum_range_succ, mul_add, Real.exp_add]
      calc _ ≤ (1 + |c| * Bd * K * R (L - (k + 1))) * nrm (netDk act dact dl ε γ c L W u v k) := h2
        _ ≤ Real.exp (|c| * Bd * K * R (L - (k + 1))) * nrm (netDk act dact dl ε γ c L W u v k) := by
            gcongr
            linarith [Real.add_one_le_exp (|c| * Bd * K * R (L - (k + 1)))]
        _ ≤ Real.exp (|c| * Bd * K * R (L - (k + 1)))
              * (Real.exp (|c| * Bd * K * ∑ j ∈ range k, R (L - (j + 1))) * (Bl * nrm v)) := by
            gcongr
        _ = _ := by ring

lemma sum_range_le_sum {m L : ℕ} (hR : ∀ l, 0 ≤ R l) (h : m ≤ L) : ∑ k ∈ range m, R k ≤ ∑ k ∈ range L, R k :=
  sum_le_sum_of_subset_of_nonneg (range_mono h) fun i _ _ => hR i

lemma sum_reflect_le {k L : ℕ} (hR : ∀ l, 0 ≤ R l) (h : k ≤ L) :
    ∑ j ∈ range k, R (L - (j + 1)) ≤ ∑ l ∈ range L, R l := by
  calc ∑ j ∈ range k, R (L - (j + 1)) ≤ ∑ j ∈ range L, R (L - (j + 1)) :=
        sum_le_sum_of_subset_of_nonneg (range_mono h) fun i _ _ => hR _
    _ = ∑ j ∈ range L, R (L - 1 - j) := sum_congr rfl fun j _ => by congr 1; omega
    _ = ∑ l ∈ range L, R l := sum_range_reflect R L

/-- The depth average: |c| L ≤ c0 and Σ_{l<L} R_l ≤ R̄ L give |c| Σ_{k<m} R_k ≤ c0 R̄. -/
lemma abs_mul_sum_le {c c0 Rbar : ℝ} {m L : ℕ} (hR : ∀ l, 0 ≤ R l) (hm : m ≤ L) (hRbar : 0 ≤ Rbar)
    (hcL : |c| * L ≤ c0) (hS : ∑ l ∈ range L, R l ≤ Rbar * L) : |c| * ∑ k ∈ range m, R k ≤ c0 * Rbar := by
  calc |c| * ∑ k ∈ range m, R k ≤ |c| * (Rbar * L) :=
        mul_le_mul_of_nonneg_left ((sum_range_le_sum R hR hm).trans hS) (abs_nonneg c)
    _ = Rbar * (|c| * L) := by ring
    _ ≤ Rbar * c0 := by gcongr
    _ = c0 * Rbar := by ring

/-- Forward on the depth average (Σ R ≤ R̄ L, c = c0/L): nrm x_l ≤ nrm u + c0 A |γ| R̄ for every l ≤ L. -/
theorem nrm_netX_le_avg (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (hR : ∀ l, 0 ≤ R l)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) {c0 Rbar : ℝ} (hRbar : 0 ≤ Rbar)
    (hcL : |c| * L ≤ c0) (hS : ∑ l ∈ range L, R l ≤ Rbar * L) :
    ∀ l, l ≤ L → nrm (netX act ε γ c W u l) ≤ nrm u + c0 * A * |γ| * Rbar := by
  intro l hl
  have h := nrm_netX_le_R (c := c) (γ := γ) W u R hε hb hR hW l hl
  have h1 := abs_mul_sum_le R hR hl hRbar hcL hS
  have hA := hb.hA
  calc nrm (netX act ε γ c W u l) ≤ nrm u + |c| * A * |γ| * ∑ k ∈ range l, R k := h
    _ = nrm u + A * |γ| * (|c| * ∑ k ∈ range l, R k) := by ring
    _ ≤ nrm u + A * |γ| * (c0 * Rbar) := by gcongr
    _ = nrm u + c0 * A * |γ| * Rbar := by ring

/-- Backward on the depth average: nrm δ_(L-k) ≤ exp(c0 B_d K R̄) B_ℓ nrm v for every k ≤ L. -/
theorem nrm_netDk_le_avg {K : ℝ} (hK : 0 ≤ K) (hg : VjpGain act ε γ c K L W u) (hb : Bounds act dact dl A Bd Bl)
    (hR : ∀ l, 0 ≤ R l)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) {c0 Rbar : ℝ} (hRbar : 0 ≤ Rbar)
    (hcL : |c| * L ≤ c0) (hS : ∑ l ∈ range L, R l ≤ Rbar * L) :
    ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k)
      ≤ Real.exp (c0 * Bd * K * Rbar) * (Bl * nrm v) := by
  intro k hk
  have h := nrm_netDk_le_R W u v R hK hg hb hR hW k hk
  have h1 := abs_mul_sum_le R hR (Nat.le_refl L) hRbar hcL hS
  have h2 := sum_reflect_le R hR hk
  have hBd := hb.hBd
  have hBl := hb.hBl
  refine h.trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (mul_nonneg hBl (nrm_nonneg v)))
  calc |c| * Bd * K * ∑ j ∈ range k, R (L - (j + 1))
      ≤ |c| * Bd * K * ∑ l ∈ range L, R l := by gcongr
    _ = Bd * K * (|c| * ∑ l ∈ range L, R l) := by ring
    _ ≤ Bd * K * (c0 * Rbar) := by gcongr
    _ = c0 * Bd * K * Rbar := by ring

/-! ### Two streams -/

variable (W' : ℕ → Fin n → Fin n → ℝ) (u' : Fin n → ℝ)

/-- Exact: x'_(l+1) − x_(l+1) = (x'_l − x_l) + c W_l (z'_l − z_l)/√n + c (W'_l − W_l) z'_l/√n. -/
lemma netX_diff_succ (l : ℕ) (i : Fin n) :
    netX act ε γ c W' u' (l + 1) i - netX act ε γ c W u (l + 1) i
      = (netX act ε γ c W' u' l i - netX act ε γ c W u l i)
        + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c W' u' l) j)
            - act (nz ε γ (netX act ε γ c W u l) j)) i
        + c * Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b)
            (fun j => act (nz ε γ (netX act ε γ c W' u' l) j)) i := by
  rw [netX_succ_apply, netX_succ_apply]
  simp only [Ops.linear_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]
  ring

/-- One block of the comparison of two streams: the secant of the weights W and the difference W' − W. -/
theorem nrm_netX_diff_step {K : ℝ} (hε : 0 ≤ ε) (hb : Bounds act dact dl A Bd Bl) (l : ℕ) {r E : ℝ}
    (hg : nrm (fun i => nz ε γ (netX act ε γ c W' u' l) i - nz ε γ (netX act ε γ c W u l) i)
      ≤ K * nrm (fun i => netX act ε γ c W' u' l i - netX act ε γ c W u l i))
    (hr : 0 ≤ r) (hE : 0 ≤ E)
    (hW : Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) r)
    (hD : Stab.OpNormLe (fun i j => (W' l i j - W l i j) / Real.sqrt n) E) :
    nrm (fun i => netX act ε γ c W' u' (l + 1) i - netX act ε γ c W u (l + 1) i)
      ≤ (1 + |c| * r * A * K) * nrm (fun i => netX act ε γ c W' u' l i - netX act ε γ c W u l i)
        + |c| * E * (A * |γ|) := by
  set x := netX act ε γ c W u l
  set x' := netX act ε γ c W' u' l
  set Δ : Fin n → ℝ := fun i => x' i - x i with hΔ
  have e : (fun i => netX act ε γ c W' u' (l + 1) i - netX act ε γ c W u (l + 1) i)
      = fun i => (Δ i + c * Ops.linear (1 / Real.sqrt n) (W l)
          (fun j => act (nz ε γ x' j) - act (nz ε γ x j)) i)
        + c * Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b) (fun j => act (nz ε γ x' j)) i :=
    funext fun i => netX_diff_succ W u W' u' l i
  have h1 := nrm_add_le (fun i => Δ i + c * Ops.linear (1 / Real.sqrt n) (W l)
    (fun j => act (nz ε γ x' j) - act (nz ε γ x j)) i)
    (fun i => c * Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b) (fun j => act (nz ε γ x' j)) i)
  have h2 := nrm_add_le Δ (fun i => c * Ops.linear (1 / Real.sqrt n) (W l)
    (fun j => act (nz ε γ x' j) - act (nz ε γ x j)) i)
  rw [nrm_smul] at h1 h2
  have h3 := nrm_linear_le_R hW (fun j => act (nz ε γ x' j) - act (nz ε γ x j))
  have h4 := nrm_linear_le_R hD (fun j => act (nz ε γ x' j))
  rw [abs_of_nonneg hr] at h3
  rw [abs_of_nonneg hE] at h4
  have h5 := nrm_act_sub_le hb (nz ε γ x') (nz ε γ x)
  have h6 : nrm (fun i => nz ε γ x' i - nz ε γ x i) ≤ K * nrm Δ := hg
  have h7 := nrm_branch_le0 (γ := γ) hε hb x'
  have hA := hb.hA
  have hc := abs_nonneg c
  rw [e]
  calc _ ≤ nrm (fun i => Δ i + c * Ops.linear (1 / Real.sqrt n) (W l)
            (fun j => act (nz ε γ x' j) - act (nz ε γ x j)) i)
          + |c| * nrm (Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b) (fun j => act (nz ε γ x' j))) := h1
    _ ≤ (nrm Δ + |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l)
            (fun j => act (nz ε γ x' j) - act (nz ε γ x j))))
          + |c| * nrm (Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b) (fun j => act (nz ε γ x' j))) := by
        gcongr
    _ ≤ (nrm Δ + |c| * (r * (A * (K * nrm Δ)))) + |c| * (E * (A * |γ|)) := by
        gcongr
        · exact h3.trans (mul_le_mul_of_nonneg_left (h5.trans (mul_le_mul_of_nonneg_left h6 hA)) hr)
        · exact h4.trans (mul_le_mul_of_nonneg_left h7 hE)
    _ = _ := by ring

/-- The comparison of two streams: for every l ≤ L, if the norm's secant between the two streams has gain K at every
    k < l, nrm (x'_l − x_l) ≤ exp(|c| Σ_{k<l} r_k A K) (nrm (u' − u) + |c| Σ_{k<l} E_k A |γ|), where r_k bounds
    ‖W_k/√n‖ and E_k bounds ‖(W'_k − W_k)/√n‖. -/
theorem nrm_netX_diff_le {K : ℝ} (hε : 0 ≤ ε) (hK : 0 ≤ K)
    (hb : Bounds act dact dl A Bd Bl) (r E : ℕ → ℝ) (hr : ∀ l, 0 ≤ r l)
    (hE : ∀ l, 0 ≤ E l)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (r l))
    (hD : ∀ l < L, Stab.OpNormLe (fun i j => (W' l i j - W l i j) / Real.sqrt n) (E l)) :
    ∀ l, l ≤ L → (∀ k < l, nrm (fun i => nz ε γ (netX act ε γ c W' u' k) i - nz ε γ (netX act ε γ c W u k) i)
      ≤ K * nrm (fun i => netX act ε γ c W' u' k i - netX act ε γ c W u k i)) →
      nrm (fun i => netX act ε γ c W' u' l i - netX act ε γ c W u l i)
      ≤ Real.exp (|c| * (∑ k ∈ range l, r k) * A * K)
        * (nrm (fun i => u' i - u i) + |c| * (∑ k ∈ range l, E k) * (A * |γ|)) := by
  intro l hl hg
  have hA := hb.hA
  have hc := abs_nonneg c
  have h := gronwall_var (a := fun k => nrm (fun i => netX act ε γ c W' u' k i - netX act ε γ c W u k i))
    (r := fun k => |c| * r k * A * K) (κ := fun k => |c| * E k * (A * |γ|))
    (fun k => nrm_nonneg _) (fun k => by have := hr k; positivity) (fun k => by have := hE k; positivity) l
    (fun k hk => nrm_netX_diff_step W u W' u' hε hb k (hg k hk) (hr k) (hE k) (hW k (by omega)) (hD k (by omega)))
  refine h.trans (le_of_eq ?_)
  simp only [← Finset.mul_sum, ← Finset.sum_mul]
  rfl

end Network

end TensorEngine.DepthRay
