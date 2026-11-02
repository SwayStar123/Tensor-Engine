/- Deterministic finite-width first-order expansion in the learning rate of the executed μP tanh MLP trained by
   squared-loss SGD: |f_t − f_0 − t (f_1 − f_0)| ≤ C |η|^{3/2} on GoodInit, with explicit C and radius. -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Defs
import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep
import TensorEngine.Proofs.LearningRateTransferOneStep

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

open Programs Programs.GenX Programs.Stab LearningRateTransferOneStep
open Instance (d d_bounds tanh_lipschitz d_lipschitz)

variable {n : ℕ}

/-! ### Normalized inner products, Frobenius norms and Hölder-type bounds -/

/-- Normalized inner product ⟨x, y⟩_n. -/
def ip (x y : Fin n → ℝ) : ℝ := (∑ i, x i * y i) / n

/-- Squared Frobenius norm. -/
def frob (X : Fin n → Fin n → ℝ) : ℝ := ∑ i, ∑ j, X i j ^ 2

/-- The Hölder-½ modulus min(1, 2|e|) of `d`. -/
def mn (e : ℝ) : ℝ := min 1 (2 * |e|)

lemma frob_nonneg (X : Fin n → Fin n → ℝ) : 0 ≤ frob X :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

lemma le_of_sq_le {a b : ℝ} (hb : 0 ≤ b) (h : a ^ 2 ≤ b ^ 2) : a ≤ b :=
  abs_le_of_sq_le_sq' h hb |>.2

lemma ip_le {x y : Fin n → ℝ} {X Y : ℝ} (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx : ms x ≤ X ^ 2)
    (hy : ms y ≤ Y ^ 2) : |ip x y| ≤ X * Y := by
  have h := (avg_mul_sq_le x y).trans (mul_le_mul hx hy (ms_nonneg y) (sq_nonneg X))
  rw [← mul_pow] at h
  exact abs_le_of_sq_le_sq h (mul_nonneg hX hY)

lemma abs_ip_le {x y x' y' : Fin n → ℝ} {X Y : ℝ} (hxy : ∀ i, |x i * y i| ≤ |x' i * y' i|)
    (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx' : ms x' ≤ X ^ 2) (hy' : ms y' ≤ Y ^ 2) : |ip x y| ≤ X * Y := by
  have hab (z : Fin n → ℝ) : ms (fun i => |z i|) = ms z := by simp only [ms, sq_abs]
  have h : |ip x y| ≤ ip (fun i => |x' i|) (fun i => |y' i|) := by
    unfold ip
    rw [abs_div, Nat.abs_cast]
    refine div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_))
      (Nat.cast_nonneg n)
    rw [← abs_mul]
    exact hxy i
  exact h.trans ((le_abs_self _).trans (ip_le hX hY ((hab x').trans_le hx') ((hab y').trans_le hy')))

lemma ms_add_sq {x y : Fin n → ℝ} {X Y : ℝ} (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx : ms x ≤ X ^ 2)
    (hy : ms y ≤ Y ^ 2) : ms (fun i => x i + y i) ≤ (X + Y) ^ 2 := by
  have he : ms (fun i => x i + y i) = ms x + ms y + 2 * ip x y := by
    simp only [ms, ip, add_sq, sum_add_distrib, mul_assoc, ← mul_sum]
    ring
  have hxy := (le_abs_self _).trans (ip_le hX hY hx hy)
  rw [he]
  nlinarith

lemma frob_add_sq {A B : Fin n → Fin n → ℝ} {X Y : ℝ} (hX : 0 ≤ X) (hY : 0 ≤ Y) (hA : frob A ≤ X ^ 2)
    (hB : frob B ≤ Y ^ 2) : frob (fun i j => A i j + B i j) ≤ (X + Y) ^ 2 := by
  have hcs := sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin n × Fin n)) (fun p => A p.1 p.2)
    (fun p => B p.1 p.2)
  simp only [← Finset.univ_product_univ, Finset.sum_product] at hcs
  have hab : |∑ i, ∑ j, A i j * B i j| ≤ X * Y := by
    refine abs_le_of_sq_le_sq (hcs.trans ?_) (mul_nonneg hX hY)
    rw [mul_pow]
    exact mul_le_mul hA hB (frob_nonneg B) (sq_nonneg X)
  have he : frob (fun i j => A i j + B i j) = frob A + frob B + 2 * ∑ i, ∑ j, A i j * B i j := by
    simp only [frob, add_sq, sum_add_distrib, mul_sum]
    ring_nf
  rw [he]
  nlinarith [le_abs_self (∑ i, ∑ j, A i j * B i j)]

lemma ms_le_one {x : Fin n → ℝ} (h : ∀ i, |x i| ≤ 1) : ms x ≤ 1 := by
  unfold ms
  refine div_le_one_of_le₀ ((sum_le_sum (g := fun _ => (1 : ℝ)) fun i _ => ?_).trans (by simp))
    (Nat.cast_nonneg n)
  exact (sq_le_one_iff_abs_le_one _).mpr (h i)

lemma ms_matvec_frob (X : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    ms (fun i => ∑ j, X i j * x j) ≤ frob X * ms x := by
  unfold ms frob
  rw [mul_div_assoc', sum_mul]
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq _ _ _)
    (Nat.cast_nonneg n)

lemma ms_matvecT_frob (X : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    ms (fun j => ∑ i, X i j * x i) ≤ frob X * ms x := by
  have h := ms_matvec_frob (fun j i => X i j) x
  rwa [show frob (fun j i => X i j) = frob X from sum_comm] at h

lemma ms_matvec_op {A : Fin n → Fin n → ℝ} {K : ℝ} (h : OpNormLe A K) (x : Fin n → ℝ) :
    ms (fun i => ∑ j, A i j * x j) ≤ K ^ 2 * ms x := by
  unfold ms
  rw [mul_div_assoc']
  exact div_le_div_of_nonneg_right (h x) (Nat.cast_nonneg n)

lemma ms_matvecT_op {A : Fin n → Fin n → ℝ} {K : ℝ} (h : OpNormLe A K) (x : Fin n → ℝ) :
    ms (fun j => ∑ i, A i j * x i) ≤ K ^ 2 * ms x :=
  ms_matvec_op (opNormLe_transpose h) x

lemma ms_sq_le_m4 (x : Fin n → ℝ) : ms x ^ 2 ≤ m4 x := by
  have h := avg_mul_sq_le (fun i => x i ^ 2) (fun _ => 1)
  have h1 : ms (fun _ : Fin n => (1 : ℝ)) ≤ 1 := ms_le_one fun _ => by simp
  have hm : ms (fun i => x i ^ 2) = m4 x := by simp only [ms, m4, ← pow_mul]
  have hx : (∑ i, x i ^ 2 * 1) / n = ms x := by simp [ms]
  rw [hx, hm] at h
  have h4 : 0 ≤ m4 x := hm ▸ ms_nonneg _
  nlinarith

lemma ms_le_of_m4 {x : Fin n → ℝ} {B : ℝ} (h : m4 x ≤ B ^ 4) : ms x ≤ (B ^ 2) := by
  refine le_of_sq_le (sq_nonneg B) ((ms_sq_le_m4 x).trans ?_)
  rw [← pow_mul]
  exact h

lemma mn_nonneg (e : ℝ) : 0 ≤ mn e := le_min zero_le_one (by positivity)

lemma mn_le_one (e : ℝ) : mn e ≤ 1 := min_le_left _ _

lemma mn_le (e : ℝ) : mn e ≤ 2 * |e| := min_le_right _ _

lemma ms_mn (e : Fin n → ℝ) {E : ℝ} (h : ms e ≤ E ^ 2) :
    ms (fun i => mn (e i)) ≤ (2 * E) ^ 2 := by
  have h4 : ms (fun i => mn (e i)) ≤ ms (fun i => 2 * e i) := ms_mono fun i => by
    have := mn_le (e i)
    nlinarith [mn_nonneg (e i), sq_abs (e i)]
  rw [ms_mul_const] at h4
  nlinarith

/-- The Hölder step: ‖x ⊙ mn(e)‖₂⁴ ≤ 4 ‖x‖₄⁴ ‖e‖₂². -/
lemma ms_mul_mn_sq (x e : Fin n → ℝ) : ms (fun i => x i * mn (e i)) ^ 2 ≤ 4 * m4 x * ms e := by
  have h := avg_mul_sq_le (fun i => x i ^ 2) (fun i => mn (e i) ^ 2)
  have hm : ms (fun i => x i ^ 2) = m4 x := by simp only [ms, m4, ← pow_mul]
  have hx : (∑ i, x i ^ 2 * mn (e i) ^ 2) / n = ms (fun i => x i * mn (e i)) := by
    simp only [ms, mul_pow]
  have he : ms (fun i => mn (e i) ^ 2) ≤ 4 * ms e := by
    have h2 : ms (fun i => mn (e i) ^ 2) ≤ ms (fun i => 2 * e i) := ms_mono fun i => by
      have h0 := mn_nonneg (e i)
      have h1 := mn_le_one (e i)
      have h2 := mn_le (e i)
      have h3 : mn (e i) ^ 2 ≤ 1 := pow_le_one₀ h0 h1
      nlinarith [sq_abs (e i), mul_le_mul h2 h2 h0 (by positivity)]
    rw [ms_mul_const] at h2
    linarith
  rw [hx, hm] at h
  have h4 : 0 ≤ m4 x := hm ▸ ms_nonneg _
  nlinarith [ms_nonneg (fun i => mn (e i) ^ 2)]

/-- ‖x ⊙ mn(e)‖₂ ≤ S from a fourth-root bound S⁴ ≥ 4 ‖x‖₄⁴ E². -/
lemma ms_mul_mn {x e : Fin n → ℝ} {B E S : ℝ} (hx : m4 x ≤ B) (he : ms e ≤ E ^ 2)
    (hB : 0 ≤ B) (hSE : 4 * B * E ^ 2 ≤ S ^ 4) : ms (fun i => x i * mn (e i)) ≤ S ^ 2 := by
  refine le_of_sq_le (sq_nonneg S) ((ms_mul_mn_sq x e).trans ?_)
  rw [← pow_mul]
  calc 4 * m4 x * ms e ≤ 4 * B * E ^ 2 := by
        have := ms_nonneg e
        have : 0 ≤ m4 x := (sq_nonneg _).trans (ms_sq_le_m4 x)
        gcongr
    _ ≤ S ^ (2 * 2) := hSE

/-! ### Scalar tanh estimates -/

lemma d_diff (x x' : ℝ) : |d x' - d x| ≤ mn (x' - x) := by
  refine le_min ?_ (d_lipschitz x' x)
  have h := d_bounds x
  have h' := d_bounds x'
  exact abs_sub_le_iff.mpr ⟨by linarith, by linarith⟩

lemma tanh_slope {a b : ℝ} (hab : a < b) : ∃ c ∈ Set.Ioo a b, Real.tanh b - Real.tanh a = d c * (b - a) := by
  obtain ⟨c, hc, he⟩ := exists_hasDerivAt_eq_slope Real.tanh d hab
    Instance.continuous_tanh.continuousOn fun x _ => Instance.hasDerivAt_tanh x
  refine ⟨c, hc, ?_⟩
  rw [he, div_mul_cancel₀ _ (sub_ne_zero.mpr hab.ne')]

/-- First-order Taylor of tanh with the Hölder remainder |Δ| min(1, 2|Δ|). -/
lemma tanh_taylor (x x' : ℝ) :
    |Real.tanh x' - Real.tanh x - d x * (x' - x)| ≤ |x' - x| * mn (x' - x) := by
  have key : ∀ c, |c - x| ≤ |x' - x| → Real.tanh x' - Real.tanh x = d c * (x' - x) →
      |Real.tanh x' - Real.tanh x - d x * (x' - x)| ≤ |x' - x| * mn (x' - x) := by
    intro c hc he
    rw [he, ← sub_mul, abs_mul, mul_comm]
    refine mul_le_mul_of_nonneg_left (le_min ?_ ((d_lipschitz c x).trans ?_)) (abs_nonneg _)
    · exact (d_diff x c).trans (mn_le_one _)
    · linarith
  rcases lt_trichotomy x x' with h | h | h
  · obtain ⟨c, hc, he⟩ := tanh_slope h
    refine key c ?_ he
    rw [abs_of_pos (sub_pos.mpr hc.1), abs_of_pos (sub_pos.mpr h)]
    linarith [hc.2]
  · subst h
    simp
  · obtain ⟨c, hc, he⟩ := tanh_slope h
    refine key c ?_ (by linear_combination -he)
    rw [abs_of_neg (sub_neg.mpr hc.2), abs_of_neg (sub_neg.mpr h)]
    linarith [hc.1]

lemma abs_d_le (x : ℝ) : |d x| ≤ 1 := by
  rw [abs_of_nonneg (d_bounds x).1]
  exact (d_bounds x).2

lemma ms_mul_le {x m : Fin n → ℝ} (h : ∀ i, |m i| ≤ 1) : ms (fun i => x i * m i) ≤ ms x := by
  simpa using ms_mul_bounded x m zero_le_one h

/-! ### The network in coordinates u = U(·,0), A = W/√n, a = v -/

/-- Parameters (u, A, a). -/
abbrev St (n : ℕ) := (Fin n → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- h = tanh u. -/
def hOf (θ : St n) (j : Fin n) : ℝ := Real.tanh (θ.1 j)

/-- w = A h. -/
def wOf (θ : St n) (i : Fin n) : ℝ := ∑ j, θ.2.1 i j * hOf θ j

/-- z = tanh w. -/
def zOf (θ : St n) (i : Fin n) : ℝ := Real.tanh (wOf θ i)

/-- f = ⟨a, z⟩_n. -/
def fOf (θ : St n) : ℝ := ip θ.2.2 (zOf θ)

/-- p = a ⊙ d(w). -/
def pOf (θ : St n) (i : Fin n) : ℝ := θ.2.2 i * d (wOf θ i)

/-- b = Aᵀ p. -/
def bOf (θ : St n) (j : Fin n) : ℝ := ∑ i, θ.2.1 i j * pOf θ i

/-- c = b ⊙ d(u). -/
def cOf (θ : St n) (j : Fin n) : ℝ := bOf θ j * d (θ.1 j)

/-- One SGD step on ½(f − y)²: the gradient is (c, p hᵀ/n, z) in the normalized Hilbert structure. -/
def stepOf (y η : ℝ) (θ : St n) : St n :=
  (fun j => θ.1 j - η * (fOf θ - y) * cOf θ j,
   fun i j => θ.2.1 i j - η * (fOf θ - y) * (pOf θ i * hOf θ j / n),
   fun i => θ.2.2 i - η * (fOf θ - y) * zOf θ i)

/-- t SGD steps. -/
def runOf (y η : ℝ) (θ : St n) : ℕ → St n
  | 0 => θ
  | k + 1 => stepOf y η (runOf y η θ k)

@[simp] lemma runOf_zero (y η : ℝ) (θ : St n) : runOf y η θ 0 = θ := rfl

/-- The differential Df(θ₀)[θ − θ₀]. -/
def linOf (θ0 θ : St n) : ℝ :=
  ip (cOf θ0) (fun j => θ.1 j - θ0.1 j) +
    (∑ i, ∑ j, pOf θ0 i * hOf θ0 j * (θ.2.1 i j - θ0.2.1 i j)) / n +
    ip (zOf θ0) (fun i => θ.2.2 i - θ0.2.2 i)

/-- ⟨∇f(θ₀), ∇f(θ)⟩ in the normalized Hilbert structure; K₀ = kerOf θ₀ θ₀. -/
def kerOf (θ0 θ : St n) : ℝ :=
  ip (cOf θ0) (cOf θ) + ip (pOf θ0) (pOf θ) * ip (hOf θ0) (hOf θ) + ip (zOf θ0) (zOf θ)

/-- Each parameter block of θ − θ₀ has normalized norm at most δ. -/
def Close (δ : ℝ) (θ0 θ : St n) : Prop :=
  ms (fun j => θ.1 j - θ0.1 j) ≤ δ ^ 2 ∧ frob (fun i j => θ.2.1 i j - θ0.2.1 i j) ≤ δ ^ 2 ∧
    ms (fun i => θ.2.2 i - θ0.2.2 i) ≤ δ ^ 2

/-- `GoodInit` in coordinates. -/
def Good (M : ℝ) (θ0 : St n) : Prop := OpNormLe θ0.2.1 8 ∧ m4 θ0.2.2 ≤ 16 ∧ m4 (bOf θ0) ≤ M

/-! ### Bounds on the unit neighbourhood -/

lemma ms_h (θ : St n) : ms (hOf θ) ≤ 1 := ms_le_one fun _ => (Real.abs_tanh_lt_one _).le

lemma ms_z (θ : St n) : ms (zOf θ) ≤ 1 := ms_le_one fun _ => (Real.abs_tanh_lt_one _).le

lemma ms_p (θ : St n) : ms (pOf θ) ≤ ms θ.2.2 := ms_mul_le fun _ => abs_d_le _

lemma ms_c (θ : St n) : ms (cOf θ) ≤ ms (bOf θ) := ms_mul_le fun _ => abs_d_le _

section Local

variable {M δ : ℝ} {θ0 θ : St n} (hg : Good M θ0) (hc : Close δ θ0 θ) (hδ : 0 ≤ δ)

include hg in
lemma ms_a0 : ms θ0.2.2 ≤ 2 ^ 2 := ms_le_of_m4 (hg.2.1.trans (by norm_num))

include hg in
lemma ms_b0 : ms (bOf θ0) ≤ 16 ^ 2 := by
  have h : ms (bOf θ0) ≤ 8 ^ 2 * ms (pOf θ0) := ms_matvecT_op hg.1 (pOf θ0)
  nlinarith [ms_p θ0, ms_a0 hg]

include hg in
lemma ms_c0 : ms (cOf θ0) ≤ 16 ^ 2 := (ms_c θ0).trans (ms_b0 hg)

include hg hc hδ in
lemma ms_a (hδ1 : δ ≤ 1) : ms θ.2.2 ≤ 3 ^ 2 := by
  have h := ms_add_sq (by norm_num) hδ (ms_a0 hg) hc.2.2
  have he : (fun i => θ0.2.2 i + (θ.2.2 i - θ0.2.2 i)) = θ.2.2 := funext fun i => by ring
  rw [he] at h
  nlinarith

include hc in
lemma ms_dh : ms (fun j => hOf θ j - hOf θ0 j) ≤ δ ^ 2 :=
  (ms_mono fun _ => sq_le_sq.mpr (tanh_lipschitz _ _)).trans hc.1

lemma dw_eq (θ0 θ : St n) (i : Fin n) : wOf θ i - wOf θ0 i =
    (∑ j, (θ.2.1 i j - θ0.2.1 i j) * hOf θ j) + ∑ j, θ0.2.1 i j * (hOf θ j - hOf θ0 j) := by
  simp only [wOf, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

include hg hc hδ in
lemma ms_dw : ms (fun i => wOf θ i - wOf θ0 i) ≤ (9 * δ) ^ 2 := by
  have h1 : ms (fun i => ∑ j, (θ.2.1 i j - θ0.2.1 i j) * hOf θ j) ≤ δ ^ 2 :=
    (ms_matvec_frob _ _).trans (by nlinarith [ms_h θ, hc.2.1, frob_nonneg (fun i j => θ.2.1 i j - θ0.2.1 i j)])
  have h2 : ms (fun i => ∑ j, θ0.2.1 i j * (hOf θ j - hOf θ0 j)) ≤ (8 * δ) ^ 2 :=
    (ms_matvec_op hg.1 _).trans (by nlinarith [ms_dh hc])
  have h := ms_add_sq hδ (by positivity) h1 h2
  simp only [← dw_eq] at h
  linarith

include hg hc hδ in
lemma ms_dz : ms (fun i => zOf θ i - zOf θ0 i) ≤ (9 * δ) ^ 2 :=
  (ms_mono fun _ => sq_le_sq.mpr (tanh_lipschitz _ _)).trans
    (ms_dw hg hc hδ)

include hg hc hδ in
lemma ms_b (hδ1 : δ ≤ 1) : ms (bOf θ) ≤ 27 ^ 2 := by
  have hp := (ms_p θ).trans (ms_a hg hc hδ hδ1)
  have h1 : ms (fun j => ∑ i, θ0.2.1 i j * pOf θ i) ≤ 24 ^ 2 :=
    (ms_matvecT_op hg.1 _).trans (by nlinarith)
  have h2 : ms (fun j => ∑ i, (θ.2.1 i j - θ0.2.1 i j) * pOf θ i) ≤ 3 ^ 2 :=
    (ms_matvecT_frob _ _).trans (by
      nlinarith [hc.2.1, ms_nonneg (pOf θ), frob_nonneg (fun i j => θ.2.1 i j - θ0.2.1 i j)])
  have h := ms_add_sq (by norm_num) (by norm_num) h1 h2
  have he : (fun j => (∑ i, θ0.2.1 i j * pOf θ i) + ∑ i, (θ.2.1 i j - θ0.2.1 i j) * pOf θ i) = bOf θ :=
    funext fun j => by
      simp only [bOf, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by ring
  rw [he] at h
  linarith

include hg hc hδ in
lemma abs_f (hδ1 : δ ≤ 1) : |fOf θ| ≤ 3 := by
  have h := ip_le (by norm_num) zero_le_one (ms_a hg hc hδ hδ1) (by simpa using ms_z θ)
  rw [mul_one] at h
  exact h

include hg hc hδ in
lemma abs_ker (hδ1 : δ ≤ 1) : |kerOf θ0 θ| ≤ 439 := by
  have h1 := ip_le (by norm_num) (by norm_num) (ms_c0 hg) ((ms_c θ).trans (ms_b hg hc hδ hδ1))
  have h2 := ip_le (by norm_num) (by norm_num) ((ms_p θ0).trans (ms_a0 hg))
    ((ms_p θ).trans (ms_a hg hc hδ hδ1))
  have h3 := ip_le zero_le_one zero_le_one (by simpa using ms_h θ0) (by simpa using ms_h θ)
  have h4 := ip_le zero_le_one zero_le_one (by simpa using ms_z θ0) (by simpa using ms_z θ)
  unfold kerOf
  rw [abs_le] at *
  constructor <;> nlinarith

end Local

/-! ### First-order Taylor expansion of f at θ₀ with a δ^{3/2} remainder -/

/-- f(θ) − f(θ₀) − Df(θ₀)[θ − θ₀] as four remainder terms. -/
lemma taylor_eq (θ0 θ : St n) : fOf θ - fOf θ0 - linOf θ0 θ =
    ip (fun i => θ.2.2 i - θ0.2.2 i) (fun i => zOf θ i - zOf θ0 i) +
    ip θ0.2.2 (fun i => zOf θ i - zOf θ0 i - d (wOf θ0 i) * (wOf θ i - wOf θ0 i)) +
    ip (pOf θ0) (fun i => ∑ j, (θ.2.1 i j - θ0.2.1 i j) * (hOf θ j - hOf θ0 j)) +
    ip (bOf θ0) (fun j => hOf θ j - hOf θ0 j - d (θ0.1 j) * (θ.1 j - θ0.1 j)) := by
  have E1 : ∑ i, θ.2.2 i * zOf θ i - ∑ i, θ0.2.2 i * zOf θ0 i = ∑ i, zOf θ0 i * (θ.2.2 i - θ0.2.2 i) +
      ∑ i, (θ.2.2 i - θ0.2.2 i) * (zOf θ i - zOf θ0 i) + ∑ i, θ0.2.2 i * (zOf θ i - zOf θ0 i) := by
    simp only [← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have E2 : ∑ i, θ0.2.2 i * (zOf θ i - zOf θ0 i - d (wOf θ0 i) * (wOf θ i - wOf θ0 i)) =
      ∑ i, θ0.2.2 i * (zOf θ i - zOf θ0 i) - ∑ i, pOf θ0 i * (wOf θ i - wOf θ0 i) := by
    simp only [← sum_sub_distrib, pOf]
    exact sum_congr rfl fun i _ => by ring
  have E3a : ∑ i, pOf θ0 i * (∑ j, θ0.2.1 i j * (hOf θ j - hOf θ0 j)) =
      ∑ j, bOf θ0 j * (hOf θ j - hOf θ0 j) := by
    simp only [bOf, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
  have E3 : ∑ i, pOf θ0 i * (wOf θ i - wOf θ0 i) =
      ∑ i, ∑ j, pOf θ0 i * hOf θ0 j * (θ.2.1 i j - θ0.2.1 i j) +
      ∑ i, pOf θ0 i * (∑ j, (θ.2.1 i j - θ0.2.1 i j) * (hOf θ j - hOf θ0 j)) +
      ∑ j, bOf θ0 j * (hOf θ j - hOf θ0 j) := by
    rw [← E3a]
    simp only [dw_eq, mul_add, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have E4 : ∑ j, bOf θ0 j * (hOf θ j - hOf θ0 j - d (θ0.1 j) * (θ.1 j - θ0.1 j)) =
      ∑ j, bOf θ0 j * (hOf θ j - hOf θ0 j) - ∑ j, cOf θ0 j * (θ.1 j - θ0.1 j) := by
    simp only [← sum_sub_distrib, cOf]
    exact sum_congr rfl fun j _ => by ring
  simp only [fOf, linOf, ip]
  linear_combination (E1 - E2 + E3 - E4) / (n : ℝ)

lemma abs_add_four (a b c e : ℝ) : |a + b + c + e| ≤ |a| + |b| + |c| + |e| :=
  (abs_add_le _ _).trans (add_le_add_left (abs_add_three _ _ _) _)

lemma ms_a0_mn {M s : ℝ} {θ0 θ : St n} (hg : Good M θ0) (hc : Close (s ^ 2) θ0 θ) :
    ms (fun i => θ0.2.2 i * mn (wOf θ i - wOf θ0 i)) ≤ (9 * s) ^ 2 :=
  ms_mul_mn hg.2.1 (ms_dw hg hc (sq_nonneg s)) (by norm_num) (by nlinarith [pow_two_nonneg (s ^ 2)])

/-- |f(θ) − f(θ₀) − Df(θ₀)[θ − θ₀]| ≤ (93 + M) s³ when θ − θ₀ has block norms at most s². -/
theorem taylor_bound {M s : ℝ} {θ0 θ : St n} (hg : Good M θ0) (hM : 0 ≤ M) (hs : 0 ≤ s) (hs1 : s ≤ 1)
    (hc : Close (s ^ 2) θ0 θ) : |fOf θ - fOf θ0 - linOf θ0 θ| ≤ (93 + M) * s ^ 3 := by
  have hδ : 0 ≤ s ^ 2 := sq_nonneg s
  have hdw := ms_dw hg hc hδ
  have r1 := ip_le hδ (by positivity) hc.2.2 (ms_dz hg hc hδ)
  have hx2 := ms_a0_mn hg hc
  have r2 : |ip θ0.2.2 (fun i => zOf θ i - zOf θ0 i - d (wOf θ0 i) * (wOf θ i - wOf θ0 i))| ≤
      9 * s * (9 * s ^ 2) := by
    refine abs_ip_le (fun i => ?_) (by positivity) (by positivity) hx2 hdw
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (mn_nonneg _), mul_assoc]
    exact mul_le_mul_of_nonneg_left ((tanh_taylor _ _).trans_eq (mul_comm _ _)) (abs_nonneg _)
  have hAh : ms (fun i => ∑ j, (θ.2.1 i j - θ0.2.1 i j) * (hOf θ j - hOf θ0 j)) ≤ (s ^ 2 * s ^ 2) ^ 2 :=
    (ms_matvec_frob _ _).trans (by
      rw [mul_pow]
      exact mul_le_mul hc.2.1 (ms_dh hc) (ms_nonneg _) (sq_nonneg _))
  have r3 := ip_le (by norm_num) (by positivity) ((ms_p θ0).trans (ms_a0 hg)) hAh
  have hx4 : ms (fun j => bOf θ0 j * mn (θ.1 j - θ0.1 j)) ≤ ((1 + M) * s) ^ 2 :=
    ms_mul_mn hg.2.2 hc.1 hM (by
      have h1 : 4 * M ≤ (1 + M) ^ 4 := by nlinarith [sq_nonneg (1 - M), sq_nonneg (1 + M), mul_nonneg hM hM]
      rw [mul_pow, ← pow_mul]
      exact mul_le_mul_of_nonneg_right h1 (pow_nonneg hs _))
  have r4 : |ip (bOf θ0) (fun j => hOf θ j - hOf θ0 j - d (θ0.1 j) * (θ.1 j - θ0.1 j))| ≤
      (1 + M) * s * s ^ 2 := by
    refine abs_ip_le (fun j => ?_) (by positivity) hδ hx4 hc.1
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (mn_nonneg _), mul_assoc]
    exact mul_le_mul_of_nonneg_left ((tanh_taylor _ _).trans_eq (mul_comm _ _)) (abs_nonneg _)
  rw [taylor_eq]
  refine (abs_add_four _ _ _ _).trans ?_
  have h43 : s ^ 4 ≤ s ^ 3 := pow_le_pow_of_le_one hs hs1 (by norm_num)
  nlinarith [pow_nonneg hs 3]

/-! ### Hölder-½ continuity of the tangent kernel at θ₀ -/

/-- kerOf θ₀ θ − K₀ as eight terms, each O(δ) except the last, which is O(√δ). -/
lemma ker_eq (θ0 θ : St n) : kerOf θ0 θ - kerOf θ0 θ0 =
    ip (zOf θ0) (fun i => zOf θ i - zOf θ0 i) +
    ip (pOf θ0) (pOf θ) * ip (hOf θ0) (fun j => hOf θ j - hOf θ0 j) +
    ip (pOf θ0) (fun i => (θ.2.2 i - θ0.2.2 i) * d (wOf θ i)) * ip (hOf θ0) (hOf θ0) +
    ip (pOf θ0) (fun i => θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i))) * ip (hOf θ0) (hOf θ0) +
    ip (cOf θ0) (fun j => bOf θ0 j * (d (θ.1 j) - d (θ0.1 j))) +
    ip (fun j => cOf θ0 j * d (θ.1 j)) (fun j => ∑ i, (θ.2.1 i j - θ0.2.1 i j) * pOf θ i) +
    ip (fun i => ∑ j, θ0.2.1 i j * (cOf θ0 j * d (θ.1 j))) (fun i => (θ.2.2 i - θ0.2.2 i) * d (wOf θ i)) +
    ip (fun i => ∑ j, θ0.2.1 i j * (cOf θ0 j * d (θ.1 j)))
      (fun i => θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i))) := by
  have G1a : ∑ i, (∑ j, θ0.2.1 i j * (cOf θ0 j * d (θ.1 j))) * ((θ.2.2 i - θ0.2.2 i) * d (wOf θ i)) +
      ∑ i, (∑ j, θ0.2.1 i j * (cOf θ0 j * d (θ.1 j))) * (θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i))) =
      ∑ j, cOf θ0 j * d (θ.1 j) * ∑ i, θ0.2.1 i j * (pOf θ i - pOf θ0 i) := by
    simp only [← sum_add_distrib, ← mul_add, sum_mul, mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
    simp only [pOf]
    ring
  have G1b : ∑ j, cOf θ0 j * cOf θ j - ∑ j, cOf θ0 j * cOf θ0 j =
      ∑ j, cOf θ0 j * (bOf θ0 j * (d (θ.1 j) - d (θ0.1 j))) +
      ∑ j, cOf θ0 j * d (θ.1 j) * (∑ i, (θ.2.1 i j - θ0.2.1 i j) * pOf θ i) +
      ∑ j, cOf θ0 j * d (θ.1 j) * ∑ i, θ0.2.1 i j * (pOf θ i - pOf θ0 i) := by
    simp only [← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    have hb : bOf θ j = (∑ i, (θ.2.1 i j - θ0.2.1 i j) * pOf θ i) +
        (∑ i, θ0.2.1 i j * (pOf θ i - pOf θ0 i)) + bOf θ0 j := by
      simp only [bOf, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by ring
    simp only [cOf, hb]
    ring
  have G2 : ∑ i, pOf θ0 i * pOf θ i - ∑ i, pOf θ0 i * pOf θ0 i =
      ∑ i, pOf θ0 i * ((θ.2.2 i - θ0.2.2 i) * d (wOf θ i)) +
      ∑ i, pOf θ0 i * (θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i))) := by
    simp only [← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    simp only [pOf]
    ring
  have G3 : ∑ j, hOf θ0 j * hOf θ j - ∑ j, hOf θ0 j * hOf θ0 j = ∑ j, hOf θ0 j * (hOf θ j - hOf θ0 j) := by
    simp only [← sum_sub_distrib]
    exact sum_congr rfl fun j _ => by ring
  have G4 : ∑ i, zOf θ0 i * zOf θ i - ∑ i, zOf θ0 i * zOf θ0 i = ∑ i, zOf θ0 i * (zOf θ i - zOf θ0 i) := by
    simp only [← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  simp only [kerOf, ip]
  linear_combination (G1b - G1a) / (n : ℝ) + (∑ i, pOf θ0 i * pOf θ i) / n * G3 / n +
    (∑ j, hOf θ0 j * hOf θ0 j) / n * G2 / n + G4 / n

lemma abs_mul_le_mul {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) : |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) ((abs_nonneg _).trans ha)

lemma abs_sq_mul_le {a x m : ℝ} (h : |x| ≤ m) : |a ^ 2 * x| ≤ |a ^ 2 * m| := by
  rw [abs_mul, abs_mul, abs_sq]
  exact mul_le_mul_of_nonneg_left (h.trans (le_abs_self m)) (sq_nonneg a)

lemma abs_d_mul_diff (x y z : ℝ) : |d x * (d y - d z)| ≤ mn (y - z) := by
  rw [abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) (abs_d_le x)).trans (d_diff _ _)

/-- |⟨∇f(θ₀), ∇f(θ)⟩ − K₀| ≤ (1420 + 2M) s when θ − θ₀ has block norms at most s². -/
theorem ker_bound {M s : ℝ} {θ0 θ : St n} (hg : Good M θ0) (hM : 0 ≤ M) (hs : 0 ≤ s) (hs1 : s ≤ 1)
    (hc : Close (s ^ 2) θ0 θ) : |kerOf θ0 θ - kerOf θ0 θ0| ≤ (1420 + 2 * M) * s := by
  have hδ : 0 ≤ s ^ 2 := sq_nonneg s
  have hδ1 : s ^ 2 ≤ 1 := pow_le_one₀ hs hs1
  have hp0 := (ms_p θ0).trans (ms_a0 hg)
  have hp := (ms_p θ).trans (ms_a hg hc hδ hδ1)
  have hh0 : ms (hOf θ0) ≤ 1 ^ 2 := by simpa using ms_h θ0
  have hmw := ms_mn _ (ms_dw hg hc hδ)
  have hda : ms (fun i => (θ.2.2 i - θ0.2.2 i) * d (wOf θ i)) ≤ (s ^ 2) ^ 2 :=
    (ms_mul_le fun _ => abs_d_le _).trans hc.2.2
  have he : ms (fun j => cOf θ0 j * d (θ.1 j)) ≤ 16 ^ 2 :=
    (ms_mul_le fun _ => abs_d_le _).trans (ms_c0 hg)
  have hAe : ms (fun i => ∑ j, θ0.2.1 i j * (cOf θ0 j * d (θ.1 j))) ≤ 128 ^ 2 :=
    (ms_matvec_op hg.1 _).trans (by nlinarith)
  have hAp : ms (fun j => ∑ i, (θ.2.1 i j - θ0.2.1 i j) * pOf θ i) ≤ (3 * s ^ 2) ^ 2 :=
    (ms_matvecT_frob _ _).trans (by
      nlinarith [hc.2.1, ms_nonneg (pOf θ), frob_nonneg (fun i j => θ.2.1 i j - θ0.2.1 i j)])
  have hm4 : ms (fun i => θ0.2.2 i ^ 2) ≤ 4 ^ 2 := by
    simpa only [ms, m4, ← pow_mul] using hg.2.1.trans (by norm_num : (16 : ℝ) ≤ 4 ^ 2)
  have hmb : ms (fun j => bOf θ0 j ^ 2) ≤ (1 + M) ^ 2 := by
    simpa only [ms, m4, ← pow_mul] using hg.2.2.trans (by nlinarith : M ≤ (1 + M) ^ 2)
  have hmu := ms_mn _ hc.1
  have t1 := ip_le zero_le_one (by positivity) (by simpa using ms_z θ0) (ms_dz hg hc hδ)
  have t2 := abs_mul_le_mul (ip_le (by norm_num) (by norm_num) hp0 hp)
    (ip_le zero_le_one hδ hh0 (ms_dh hc))
  have t3 := abs_mul_le_mul (ip_le (by norm_num) hδ hp0 hda) (ip_le zero_le_one zero_le_one hh0 hh0)
  have t4 : |ip (pOf θ0) (fun i => θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i)))| ≤ 4 * (2 * (9 * s ^ 2)) := by
    refine abs_ip_le (fun i => ?_) (by norm_num) (by positivity) hm4 hmw
    have e : pOf θ0 i * (θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i))) =
        θ0.2.2 i ^ 2 * (d (wOf θ0 i) * (d (wOf θ i) - d (wOf θ0 i))) := by
      unfold pOf
      ring
    rw [e]
    exact abs_sq_mul_le (abs_d_mul_diff _ _ _)
  have t4' := abs_mul_le_mul t4 (ip_le zero_le_one zero_le_one hh0 hh0)
  have t5 : |ip (cOf θ0) (fun j => bOf θ0 j * (d (θ.1 j) - d (θ0.1 j)))| ≤ (1 + M) * (2 * s ^ 2) := by
    refine abs_ip_le (fun j => ?_) (by positivity) (by positivity) hmb hmu
    have e : cOf θ0 j * (bOf θ0 j * (d (θ.1 j) - d (θ0.1 j))) =
        bOf θ0 j ^ 2 * (d (θ0.1 j) * (d (θ.1 j) - d (θ0.1 j))) := by
      unfold cOf
      ring
    rw [e]
    exact abs_sq_mul_le (abs_d_mul_diff _ _ _)
  have t6 := ip_le (by norm_num) (by positivity) he hAp
  have t7 := ip_le (by norm_num) hδ hAe hda
  have t8 : |ip (fun i => ∑ j, θ0.2.1 i j * (cOf θ0 j * d (θ.1 j)))
      (fun i => θ0.2.2 i * (d (wOf θ i) - d (wOf θ0 i)))| ≤ 128 * (9 * s) := by
    refine abs_ip_le (fun i => ?_) (by norm_num) (by positivity) hAe (ms_a0_mn hg hc)
    rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg (mn_nonneg _)]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (d_diff _ _) (abs_nonneg _)) (abs_nonneg _)
  rw [ker_eq]
  have hs2 : s ^ 2 ≤ s := by nlinarith
  have hMs : M * s ^ 2 ≤ M * s := mul_le_mul_of_nonneg_left hs2 hM
  rw [abs_le] at t1 t2 t3 t4' t5 t6 t7 t8 ⊢
  constructor <;> nlinarith

/-! ### SGD dynamics: the differential telescopes, the drift is O(t|η|) -/

/-- Df(θ₀)[one SGD step] = −η (f − y) ⟨∇f(θ₀), ∇f(θ)⟩. -/
lemma lin_step (y η : ℝ) (θ0 θ : St n) :
    linOf θ0 (stepOf y η θ) - linOf θ0 θ = -(η * (fOf θ - y) * kerOf θ0 θ) := by
  set r := fOf θ - y
  have L1 : ∑ j, cOf θ0 j * (θ.1 j - η * r * cOf θ j - θ0.1 j) - ∑ j, cOf θ0 j * (θ.1 j - θ0.1 j) =
      -(η * r) * ∑ j, cOf θ0 j * cOf θ j := by
    rw [← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have L2 : ∑ i, ∑ j, pOf θ0 i * hOf θ0 j * (θ.2.1 i j - η * r * (pOf θ i * hOf θ j / n) - θ0.2.1 i j) -
      ∑ i, ∑ j, pOf θ0 i * hOf θ0 j * (θ.2.1 i j - θ0.2.1 i j) =
      -(η * r) / n * ((∑ i, pOf θ0 i * pOf θ i) * ∑ j, hOf θ0 j * hOf θ j) := by
    rw [sum_mul_sum, ← sum_sub_distrib, mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have L3 : ∑ i, zOf θ0 i * (θ.2.2 i - η * r * zOf θ i - θ0.2.2 i) - ∑ i, zOf θ0 i * (θ.2.2 i - θ0.2.2 i) =
      -(η * r) * ∑ i, zOf θ0 i * zOf θ i := by
    rw [← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  simp only [linOf, kerOf, ip, stepOf]
  linear_combination L1 / (n : ℝ) + L2 / n + L3 / n

lemma lin_self (θ0 : St n) : linOf θ0 θ0 = 0 := by
  simp [linOf, ip]

lemma lin_run (y η : ℝ) (θ0 : St n) (k : ℕ) : linOf θ0 (runOf y η θ0 k) =
    ∑ j ∈ range k, -(η * (fOf (runOf y η θ0 j) - y) * kerOf θ0 (runOf y η θ0 j)) := by
  induction k with
  | zero => exact lin_self θ0
  | succ k ih =>
      rw [sum_range_succ, ← ih, ← lin_step]
      simp only [runOf]
      ring

lemma frob_outer (c : ℝ) (p h : Fin n → ℝ) :
    frob (fun i j => c * (p i * h j / n)) = c ^ 2 * (ms p * ms h) := by
  have he : (∑ i, p i ^ 2) / n * ((∑ j, h j ^ 2) / n) = (∑ i, ∑ j, p i ^ 2 * h j ^ 2) / (n * n) := by
    rw [div_mul_div_comm, sum_mul_sum]
  unfold frob
  rw [show ms p * ms h = _ from he, mul_div_assoc', mul_sum, sum_div]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum, sum_div]
  exact sum_congr rfl fun j _ => by ring

lemma close_mono {δ δ' : ℝ} {θ0 θ : St n} (h : Close δ θ0 θ) (hδ : 0 ≤ δ) (hδδ : δ ≤ δ') :
    Close δ' θ0 θ := by
  have h2 : δ ^ 2 ≤ δ' ^ 2 := pow_le_pow_left₀ hδ hδδ 2
  exact ⟨h.1.trans h2, h.2.1.trans h2, h.2.2.trans h2⟩

lemma close_self (θ0 : St n) : Close 0 θ0 θ0 := by
  simp [Close, ms, frob]

/-- One step moves each block by at most 27 (|y| + 3) |η| inside the unit neighbourhood. -/
lemma step_close {M δ y η : ℝ} {θ0 θ : St n} (hg : Good M θ0) (hc : Close δ θ0 θ) (hδ : 0 ≤ δ)
    (hδ1 : δ ≤ 1) :
    Close (δ + 27 * (|y| + 3) * |η|) θ0 (stepOf y η θ) := by
  have hr : (η * (fOf θ - y)) ^ 2 ≤ ((|y| + 3) * |η|) ^ 2 := by
    rw [← sq_abs, abs_mul, mul_comm]
    have := abs_f hg hc hδ hδ1
    have : |fOf θ - y| ≤ |y| + 3 := (abs_sub _ _).trans (by linarith)
    exact pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_right this (abs_nonneg η)) 2
  have hR : 0 ≤ (|y| + 3) * |η| := by positivity
  have hcb := (ms_c θ).trans (ms_b hg hc hδ hδ1)
  have hp := (ms_p θ).trans (ms_a hg hc hδ hδ1)
  have hu : ms (fun j => -(η * (fOf θ - y)) * cOf θ j) ≤ (27 * (|y| + 3) * |η|) ^ 2 := by
    rw [ms_mul_const, neg_sq]
    nlinarith [ms_nonneg (cOf θ), sq_nonneg (η * (fOf θ - y))]
  have hA : frob (fun i j => -(η * (fOf θ - y)) * (pOf θ i * hOf θ j / n)) ≤ (27 * (|y| + 3) * |η|) ^ 2 := by
    rw [frob_outer, neg_sq]
    have := ms_h θ
    nlinarith [ms_nonneg (pOf θ), ms_nonneg (hOf θ), sq_nonneg (η * (fOf θ - y)),
      mul_le_mul hp this (ms_nonneg _) (by norm_num : (0 : ℝ) ≤ 3 ^ 2)]
  have ha : ms (fun i => -(η * (fOf θ - y)) * zOf θ i) ≤ (27 * (|y| + 3) * |η|) ^ 2 := by
    rw [ms_mul_const, neg_sq]
    nlinarith [ms_nonneg (zOf θ), sq_nonneg (η * (fOf θ - y)), ms_z θ]
  have h27 : 0 ≤ 27 * (|y| + 3) * |η| := by positivity
  refine ⟨?_, ?_, ?_⟩
  · have h := ms_add_sq hδ h27 hc.1 hu
    convert h using 3
    simp only [stepOf]
    ring
  · have h := frob_add_sq hδ h27 hc.2.1 hA
    convert h using 4
    simp only [stepOf]
    ring
  · have h := ms_add_sq hδ h27 hc.2.2 ha
    convert h using 3
    simp only [stepOf]
    ring

/-- The drift after k steps: block norms at most 27 (|y| + 3) k |η| while this is at most 1. -/
lemma run_close {M y η : ℝ} {θ0 : St n} (hg : Good M θ0) (k : ℕ) (hk : 27 * (|y| + 3) * k * |η| ≤ 1) :
    Close (27 * (|y| + 3) * k * |η|) θ0 (runOf y η θ0 k) := by
  induction k with
  | zero => simpa [runOf] using close_self θ0
  | succ k ih =>
      change Close _ θ0 (stepOf y η (runOf y η θ0 k))
      have hk' : 27 * (|y| + 3) * k * |η| ≤ 1 := hk.trans' (by
        push_cast
        nlinarith [abs_nonneg η, abs_nonneg y])
      have h := step_close (y := y) (η := η) hg (ih hk') (by positivity) hk'
      convert h using 1
      push_cast
      ring

/-! ### The expansion f_k = f₀ − kη(f₀ − y)K₀ + O((k|η|)^{3/2}) -/

/-- The radius scale 27 (|y| + 3): the expansion holds while `rad y * k * |η| ≤ 1`. -/
def rad (y : ℝ) : ℝ := 27 * (|y| + 3)

/-- The constant of the expansion remainder. -/
def expC (M : ℝ) : ℝ := 50000 + 442 * M

lemma expC_nonneg {M : ℝ} (hM : 0 ≤ M) : 0 ≤ expC M := by
  unfold expC
  positivity

lemma rad_pos (y : ℝ) : 0 < rad y := by
  unfold rad
  positivity

/-- Every iterate up to k stays in the s²-neighbourhood, s² = rad y · k |η|. -/
lemma run_close_le {M y η : ℝ} {θ0 : St n} (hg : Good M θ0) {k j : ℕ} (hjk : j ≤ k)
    (hq : rad y * k * |η| ≤ 1) : Close (Real.sqrt (rad y * k * |η|) ^ 2) θ0 (runOf y η θ0 j) := by
  have hr := rad_pos y
  have hjk' : rad y * j * |η| ≤ rad y * k * |η| := by gcongr
  rw [Real.sq_sqrt (by positivity)]
  exact close_mono (run_close hg j (hjk'.trans hq)) (by positivity) hjk'

lemma abs_lin_run {M y η : ℝ} {θ0 : St n} (hg : Good M θ0) {k j : ℕ} (hjk : j ≤ k)
    (hq : rad y * k * |η| ≤ 1) : |linOf θ0 (runOf y η θ0 j)| ≤ 439 * (k * |η| * (|y| + 3)) := by
  have hs1 : Real.sqrt (rad y * k * |η|) ^ 2 ≤ 1 := by
    rw [Real.sq_sqrt (mul_nonneg (mul_nonneg (rad_pos y).le (Nat.cast_nonneg k)) (abs_nonneg η))]
    exact hq
  rw [lin_run]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum (g := fun _ => |η| * (|y| + 3) * 439)
    fun i hi => ?_).trans ?_)
  · have hik : i ≤ k := (mem_range.mp hi).le.trans hjk
    have hc := run_close_le hg hik hq
    have hf := abs_f hg hc (sq_nonneg _) hs1
    have hr : |fOf (runOf y η θ0 i) - y| ≤ |y| + 3 := (abs_sub _ _).trans (by linarith)
    rw [abs_neg, abs_mul, abs_mul]
    exact mul_le_mul (mul_le_mul_of_nonneg_left hr (abs_nonneg η)) (abs_ker hg hc (sq_nonneg _) hs1)
      (abs_nonneg _) (by positivity)
  · rw [sum_const, card_range, nsmul_eq_mul]
    have : (j : ℝ) ≤ k := by exact_mod_cast hjk
    nlinarith [abs_nonneg η, abs_nonneg y, mul_le_mul_of_nonneg_right this
      (by positivity : (0 : ℝ) ≤ |η| * (|y| + 3))]

/-- (6.5): |f_k − f₀ + kη(f₀ − y)K₀| ≤ expC M · (rad y · k|η|)^{3/2} while rad y · k|η| ≤ 1. -/
theorem expansion {M y η : ℝ} {θ0 : St n} (hg : Good M θ0) (hM : 0 ≤ M) (k : ℕ)
    (hq : rad y * k * |η| ≤ 1) :
    |fOf (runOf y η θ0 k) - fOf θ0 + k * η * (fOf θ0 - y) * kerOf θ0 θ0| ≤
      expC M * Real.sqrt (rad y * k * |η|) ^ 3 := by
  have hr := rad_pos y
  set s := Real.sqrt (rad y * k * |η|) with hs_def
  have hs : 0 ≤ s := Real.sqrt_nonneg _
  have hs2 : s ^ 2 = rad y * k * |η| := Real.sq_sqrt (by positivity)
  have hs1 : s ≤ 1 := Real.sqrt_le_one.mpr hq
  have hsq : s ^ 2 ≤ 1 := pow_le_one₀ hs hs1
  have hss : s ^ 2 ≤ s := by nlinarith
  have hs3 : s ^ 3 ≤ s ^ 2 := pow_le_pow_of_le_one hs hs1 (by norm_num)
  set P := k * |η| * (|y| + 3) with hP_def
  have hP : 27 * P = s ^ 2 := by
    rw [hs2, rad]
    ring
  have hkη : k * |η| ≤ P := le_mul_of_one_le_right (by positivity) (by linarith [abs_nonneg y])
  have hc0 := run_close_le hg (Nat.zero_le k) hq
  rw [runOf_zero] at hc0
  have hr0 : |fOf θ0 - y| ≤ |y| + 3 :=
    (abs_sub _ _).trans (by linarith [abs_f hg hc0 (sq_nonneg _) hsq])
  have hfj (j : ℕ) (hj : j ≤ k) : |fOf (runOf y η θ0 j) - fOf θ0| ≤ (110 + M) * s := by
    have ht := taylor_bound hg hM hs hs1 (run_close_le hg hj hq)
    have hl := abs_lin_run hg hj hq
    have hs3' : s ^ 3 ≤ s := hs3.trans hss
    have hMs : M * s ^ 3 ≤ M * s := mul_le_mul_of_nonneg_left hs3' hM
    rw [abs_le] at ht hl ⊢
    constructor <;> linarith
  set C := 439 * (110 + M) + (|y| + 3) * (1420 + 2 * M)
  have hterm (j : ℕ) (hj : j ∈ range k) : |-(η * (fOf (runOf y η θ0 j) - y) * kerOf θ0 (runOf y η θ0 j)) +
      η * ((fOf θ0 - y) * kerOf θ0 θ0)| ≤ |η| * (C * s) := by
    have hj' := (mem_range.mp hj).le
    have hc := run_close_le hg hj' hq
    rw [show -(η * (fOf (runOf y η θ0 j) - y) * kerOf θ0 (runOf y η θ0 j)) +
      η * ((fOf θ0 - y) * kerOf θ0 θ0) = -η * ((fOf (runOf y η θ0 j) - fOf θ0) * kerOf θ0 (runOf y η θ0 j) +
      (fOf θ0 - y) * (kerOf θ0 (runOf y η θ0 j) - kerOf θ0 θ0)) by ring, abs_mul, abs_neg]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans ?_) (abs_nonneg η)
    have h1 := abs_mul_le_mul (hfj j hj') (abs_ker hg hc (sq_nonneg _) hsq)
    have h2 := abs_mul_le_mul hr0 (ker_bound hg hM hs hs1 hc)
    linarith
  have hsum : fOf (runOf y η θ0 k) - fOf θ0 + k * η * (fOf θ0 - y) * kerOf θ0 θ0 =
      (fOf (runOf y η θ0 k) - fOf θ0 - linOf θ0 (runOf y η θ0 k)) +
      ∑ j ∈ range k, (-(η * (fOf (runOf y η θ0 j) - y) * kerOf θ0 (runOf y η θ0 j)) +
        η * ((fOf θ0 - y) * kerOf θ0 θ0)) := by
    rw [lin_run, sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
    ring
  have hS := (abs_sum_le_sum_abs _ _).trans (sum_le_sum hterm)
  rw [sum_const, card_range, nsmul_eq_mul] at hS
  have ht := taylor_bound hg hM hs hs1 (run_close_le hg le_rfl hq)
  have hk1 : (k : ℝ) * (|η| * (C * s)) ≤ (439 * (110 + M) + (1420 + 2 * M)) * s ^ 3 := by
    have e : (k : ℝ) * (|η| * (C * s)) = k * |η| * (439 * (110 + M) * s) + P * ((1420 + 2 * M) * s) := by
      rw [hP_def]
      ring
    have h1 := mul_le_mul_of_nonneg_right hkη (by positivity : 0 ≤ 439 * (110 + M) * s)
    have hPs : 27 * (P * s) = s ^ 3 := by
      rw [← mul_assoc, hP]
      ring
    have hPMs : 27 * (P * M * s) = M * s ^ 3 := by
      rw [mul_assoc P, mul_comm M, ← mul_assoc, ← hPs]
      ring
    rw [e]
    have hs3 := pow_nonneg hs 3
    have hMs3 := mul_nonneg hM hs3
    linarith
  rw [hsum, expC]
  refine (abs_add_le _ _).trans ?_
  have hs3 := pow_nonneg hs 3
  have hMs3 := mul_nonneg hM hs3
  linarith

/-! ### Combining k = t and k = 1 -/

/-- The learning-rate radius 1 / (27 (|y| + 3) (t + 1)). -/
def etaOne (y : ℝ) (t : ℕ) : ℝ := 1 / (rad y * (t + 1))

/-- The first-order constant 2 · expC M · (27 (|y| + 3) t)^{3/2}. -/
def firstOrderC (y M : ℝ) (t : ℕ) : ℝ := 2 * expC M * (rad y * t) * Real.sqrt (rad y * t)

lemma sqrt_mul_cube {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    Real.sqrt (a * b) ^ 3 = a * Real.sqrt a * (b * Real.sqrt b) := by
  rw [Real.sqrt_mul ha, mul_pow, pow_succ (Real.sqrt a), pow_succ (Real.sqrt b), Real.sq_sqrt ha,
    Real.sq_sqrt hb]

theorem first_order_run {M y η : ℝ} {θ0 : St n} (hg : Good M θ0) (hM : 0 ≤ M) (t : ℕ)
    (hη : |η| ≤ etaOne y t) :
    |fOf (runOf y η θ0 t) - fOf θ0 - t * (fOf (runOf y η θ0 1) - fOf θ0)| ≤
      firstOrderC y M t * |η| * Real.sqrt |η| := by
  rcases Nat.eq_zero_or_pos t with rfl | ht
  · simp [firstOrderC]
  have hr := rad_pos y
  have ht1 : (1 : ℝ) ≤ t := by exact_mod_cast ht
  have hqt : rad y * t * |η| ≤ 1 := by
    have h := mul_le_mul_of_nonneg_left hη (by positivity : 0 ≤ rad y * t)
    rw [etaOne, mul_one_div] at h
    exact h.trans ((div_le_one (by positivity)).mpr (by nlinarith))
  have hq1 : rad y * ((1 : ℕ) : ℝ) * |η| ≤ 1 := by
    push_cast
    nlinarith [abs_nonneg η]
  have Et := expansion hg hM t hqt
  have E1 := expansion hg hM 1 hq1
  have hC0 := expC_nonneg hM
  rw [sqrt_mul_cube (by positivity) (abs_nonneg η)] at Et
  push_cast at E1
  rw [mul_one, sqrt_mul_cube hr.le (abs_nonneg η)] at E1
  have hsq : Real.sqrt (rad y) ≤ Real.sqrt (rad y * t) := Real.sqrt_le_sqrt (by nlinarith)
  have key : (t : ℝ) * (rad y * Real.sqrt (rad y) * (|η| * Real.sqrt |η|)) ≤
      rad y * t * Real.sqrt (rad y * t) * (|η| * Real.sqrt |η|) := by
    have := mul_le_mul_of_nonneg_left hsq (by positivity : 0 ≤ rad y * t * (|η| * Real.sqrt |η|))
    nlinarith
  have he : fOf (runOf y η θ0 t) - fOf θ0 - t * (fOf (runOf y η θ0 1) - fOf θ0) =
      (fOf (runOf y η θ0 t) - fOf θ0 + t * η * (fOf θ0 - y) * kerOf θ0 θ0) -
      t * (fOf (runOf y η θ0 1) - fOf θ0 + 1 * η * (fOf θ0 - y) * kerOf θ0 θ0) := by ring
  rw [he, firstOrderC]
  refine (abs_sub _ _).trans ?_
  rw [abs_mul, Nat.abs_cast]
  have h2 := mul_le_mul_of_nonneg_left E1 (by positivity : (0 : ℝ) ≤ t)
  have h3 := mul_le_mul_of_nonneg_left key hC0
  linarith

/-! ### The executed network in coordinates -/

/-- The executed parameters (U, W, v). -/
abbrev Params (n : ℕ) := (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- (u, A, a) = (U(·,0), W/√n, v). -/
def red (θ : Params n) : St n := (fun i => θ.1 i 0, fun i j => θ.2.1 i j / Real.sqrt n, θ.2.2)

@[simp] lemma red_u (θ : Params n) (i : Fin n) : (red θ).1 i = θ.1 i 0 := rfl

@[simp] lemma red_A (θ : Params n) (i j : Fin n) : (red θ).2.1 i j = θ.2.1 i j / Real.sqrt n := rfl

@[simp] lemma red_a (θ : Params n) : (red θ).2.2 = θ.2.2 := rfl

lemma h1_eq (U : Fin n → Fin 2 → ℝ) (j : Fin n) : netH1 U ![1, 0] j = U j 0 := by
  simp [netH1_apply, Fin.sum_univ_two]

lemma h2_eq (θ : Params n) (i : Fin n) : netH2 Real.tanh θ.2.1 θ.1 ![1, 0] i = wOf (red θ) i := by
  rw [netH2_apply, sum_mul]
  simp only [wOf, hOf, red, h1_eq]
  exact sum_congr rfl fun j _ => by ring

lemma out_eq (θ : Params n) : netOut Real.tanh θ.2.1 θ.1 θ.2.2 ![1, 0] = fOf (red θ) := by
  rw [netOut_apply]
  simp only [fOf, ip, zOf, h2_eq]
  rw [mul_one_div]
  rfl

lemma delta2_eq (g : ℝ → ℝ) (θ : Params n) (i : Fin n) :
    netDelta2 Real.tanh d g θ.2.1 θ.1 θ.2.2 ![1, 0] i = g (fOf (red θ)) * pOf (red θ) i := by
  simp only [netDelta2, out_eq, h2_eq, pOf, red]
  ring

lemma dx1_eq (g : ℝ → ℝ) (θ : Params n) (j : Fin n) :
    netDx1 Real.tanh d g θ.2.1 θ.1 θ.2.2 ![1, 0] j = g (fOf (red θ)) * bOf (red θ) j := by
  rw [netDx1_apply, sum_mul, bOf, mul_sum]
  simp only [delta2_eq, red]
  exact sum_congr rfl fun i _ => by ring

lemma backprop_eq (θ : Params n) : initBackprop θ = bOf (red θ) := by
  funext j
  exact (dx1_eq (fun _ => 1) θ j).trans (one_mul _)

/-- One executed SGD step is `stepOf` in coordinates. -/
lemma red_step (y η : ℝ) (θ : Params n) :
    red (netStepU Real.tanh d (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0],
      netStepW Real.tanh d (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0],
      netStepV Real.tanh (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0]) = stepOf y η (red θ) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Prod.ext (funext fun i => i.elim0) (Prod.ext (funext fun i => i.elim0) (funext fun i => i.elim0))
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)).ne'
  have hss := Real.mul_self_sqrt (Nat.cast_nonneg n)
  refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => funext fun j => ?_) (funext fun i => ?_))
  · simp only [red_u, stepOf, netStepU, netGradU, dx1_eq, h1_eq, cOf]
    simp
    field_simp
  · simp only [red_A, stepOf, netStepW, netGradW, delta2_eq, h1_eq, hOf, red_u]
    field_simp
    linear_combination (η * (fOf (red θ) - y) * pOf (red θ) i * Real.tanh (θ.1 j 0)) * hss
  · simp only [red_a, stepOf, netStepV, netGradV, out_eq, h2_eq, zOf]
    field_simp

lemma red_run (y η : ℝ) (θ : Params n) (t : ℕ) :
    red (sgdRun Real.tanh d (fun f => f - y) η θ t) = runOf y η (red θ) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
      rw [sgdRun, red_step, ih]
      rfl

lemma good_red {M : ℝ} {θ : Params n} (h : GoodInit M θ) : Good M (red θ) :=
  ⟨h.1, h.2.1, backprop_eq θ ▸ h.2.2⟩

/-! ### Headline -/

/-- The executed output f_s after s squared-loss SGD steps on x = (1, 0) with learning rate η n. -/
def sgdOut (y η : ℝ) (θ : Params n) (s : ℕ) : ℝ :=
  netOut Real.tanh (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ s).2.1
    (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ s).1
    (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ s).2.2 ![1, 0]

lemma sgdOut_eq (y η : ℝ) (θ : Params n) (s : ℕ) : sgdOut y η θ s = fOf (runOf y η (red θ) s) := by
  rw [sgdOut, out_eq]
  exact congrArg fOf (red_run y η θ s)

/-- Deterministic first-order expansion with explicit constants: on `GoodInit M`, at every width,
    |f_t − f_0 − t (f_1 − f_0)| ≤ firstOrderC y M t · |η|^{3/2} for |η| ≤ etaOne y t. -/
theorem sgd_first_order_explicit (y : ℝ) {M : ℝ} (hM : 0 ≤ M) (t : ℕ) {n : ℕ} (θ : Params n)
    (hθ : GoodInit M θ) {η : ℝ} (hη : |η| ≤ etaOne y t) :
    |sgdOut y η θ t - sgdOut y η θ 0 - t * (sgdOut y η θ 1 - sgdOut y η θ 0)| ≤
      firstOrderC y M t * |η| * Real.sqrt |η| := by
  simp only [sgdOut_eq, runOf_zero]
  exact first_order_run (good_red hθ) hM t hη

theorem sgd_first_order (y : ℝ) {M : ℝ} (hM : 0 ≤ M) (t : ℕ) :
    ∃ C η₁ : ℝ, 0 < η₁ ∧ 0 ≤ C ∧
      ∀ (n : ℕ) (θ : Params n), GoodInit M θ → ∀ η, |η| ≤ η₁ →
      |sgdOut y η θ t - sgdOut y η θ 0 - t * (sgdOut y η θ 1 - sgdOut y η θ 0)| ≤
        C * |η| * Real.sqrt |η| := by
  have hr := rad_pos y
  have h1 : 0 < etaOne y t := by
    unfold etaOne
    positivity
  refine ⟨firstOrderC y M t, etaOne y t, h1, ?_, fun n θ hθ η hη => sgd_first_order_explicit y hM t θ hθ hη⟩
  have := expC_nonneg hM
  unfold firstOrderC
  positivity

end TensorEngine.LearningRateTransfer.Expansion

#print axioms TensorEngine.LearningRateTransfer.Expansion.sgd_first_order
#print axioms TensorEngine.LearningRateTransfer.Expansion.sgd_first_order_explicit
