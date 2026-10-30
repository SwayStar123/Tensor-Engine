/- W_q's backward through one causal attention row at init: the executed chain
   delta^q = rmsnormGainVjp(q) ∘ contractBackA ∘ causalSoftmaxBackRow applied to the probability cotangent dP. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.AdamPositions.Model
import TensorEngine.Proofs.AttnCond.Norm
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.Composition.Lemmas
import TensorEngine.Proofs.Positivity.Attention
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.SoftmaxMeasurable
import TensorEngine.Proofs.AttnBall.SmallBall

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-- The component of v orthogonal to x (v itself when x = 0). -/
noncomputable def perp {d : ℕ} (x v : Fin d → ℝ) : Fin d → ℝ :=
  fun c => v c - (∑ i, v i * x i) / (∑ i, x i ^ 2) * x c

theorem perp_sq {d : ℕ} (x v : Fin d → ℝ) :
    ∑ c, perp x v c ^ 2 = ∑ c, v c ^ 2 - (∑ i, v i * x i) ^ 2 / ∑ i, x i ^ 2 := by
  by_cases hx : ∑ i, x i ^ 2 = 0
  · simp [perp, hx]
  · set t := (∑ i, v i * x i) / ∑ i, x i ^ 2 with ht
    have hexp : ∑ c, perp x v c ^ 2
        = ∑ c, v c ^ 2 - 2 * t * ∑ i, v i * x i + t ^ 2 * ∑ i, x i ^ 2 := by
      simp only [perp, ← ht, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
      congr 1
      · congr 1
        exact Finset.sum_congr rfl fun c _ => by ring
      · exact Finset.sum_congr rfl fun c _ => by ring
    rw [hexp, ht]
    field_simp
    ring

theorem perp_neg {d : ℕ} (x v : Fin d → ℝ) : perp x (fun c => -v c) = fun c => -perp x v c := by
  funext c
  simp only [perp, neg_mul, Finset.sum_neg_distrib]
  ring

/-- The RMS-norm VJP keeps at least the tangent part of its cotangent: for eps >= 0,
    |perp_x u|^2 / (ms(x) + eps) <= |rmsnormVjp eps u x|^2. -/
theorem rmsnormVjp_perp_sq {n : ℕ} (eps : ℝ) (heps : 0 ≤ eps) (u x : Fin n → ℝ) :
    (∑ i, perp x u i ^ 2) / (meanSquare n x + eps) ≤ ∑ i, rmsnormVjp eps u x i ^ 2 := by
  set r2 := meanSquare n x + eps with hr2
  have hr0 : 0 ≤ r2 := add_nonneg (meanSquare_nonneg n x) heps
  rcases hr0.lt_or_eq with hr | hr
  swap
  · rw [← hr, div_zero]
    exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  set r := Real.sqrt r2 with hrdef
  have hrpos : 0 < r := Real.sqrt_pos.2 hr
  have hrr : r ^ 2 = r2 := Real.sq_sqrt hr.le
  set U := ∑ j, u j * x j with hU
  set X := ∑ j, x j ^ 2 with hX
  have hX0 : 0 ≤ X := Finset.sum_nonneg fun _ _ => sq_nonneg _
  set A := 1 / r
  set B := U / (n * r ^ 3)
  have hδ : ∀ i, rmsnormVjp eps u x i = A * u i - B * x i := by
    intro i
    rw [rmsnormVjp_apply]
    simp only [A, B, ← hr2, ← hrdef, ← hU]
    ring
  have hsum : ∑ i, rmsnormVjp eps u x i ^ 2 = A ^ 2 * ∑ i, u i ^ 2 - 2 * A * B * U + B ^ 2 * X := by
    simp only [hδ, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, hU, hX]
    congr 1
    · congr 1
      · exact Finset.sum_congr rfl fun c _ => by ring
      · exact Finset.sum_congr rfl fun c _ => by ring
    · exact Finset.sum_congr rfl fun c _ => by ring
  rw [perp_sq, hsum, ← hU, ← hX]
  have hA : A ^ 2 = 1 / r2 := by simp only [A]; rw [div_pow, one_pow, hrr]
  rcases hX0.lt_or_eq with hXp | hXz
  · have key : 0 ≤ (A * U - B * X) ^ 2 / X := div_nonneg (sq_nonneg _) hXp.le
    have expand : (A * U - B * X) ^ 2 / X = A ^ 2 * U ^ 2 / X - 2 * A * B * U + B ^ 2 * X := by
      field_simp
      ring
    rw [div_eq_mul_one_div _ r2, ← hA]
    have hsplit : (∑ c, u c ^ 2 - U ^ 2 / X) * A ^ 2 = A ^ 2 * ∑ c, u c ^ 2 - A ^ 2 * U ^ 2 / X := by ring
    linarith [key, expand]
  · rw [← hXz, div_zero, sub_zero, div_eq_mul_one_div _ r2, ← hA]
    have hx : ∀ j, x j = 0 := fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j))).mp hXz.symm j (Finset.mem_univ _)
      exact pow_eq_zero_iff (two_ne_zero) |>.mp this
    have hU0 : U = 0 := by simp [hU, hx]
    rw [hU0]
    ring_nf
    linarith [mul_nonneg (sq_nonneg B) hX0]


/-- The causal softmax backward row is self-adjoint: <J a, w> = <a, J w>. -/
theorem causalSoftmaxBackRow_adjoint {T : ℕ} (q : Fin T) (s a w : Fin T → ℝ) :
    ∑ j, causalSoftmaxBackRow q s a j * w j = ∑ j, a j * causalSoftmaxBackRow q s w j := by
  have h : ∀ a w : Fin T → ℝ, ∑ j, causalSoftmaxBackRow q s a j * w j
      = ∑ j, causalSoftmaxRow q s j * a j * w j
        - (∑ i, a i * causalSoftmaxRow q s i) * ∑ i, w i * causalSoftmaxRow q s i := by
    intro a w
    simp only [causalSoftmaxBackRow, sumFin_eq_sum, mul_sub, sub_mul, Finset.sum_sub_distrib,
      Finset.mul_sum, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  rw [h a w, show ∑ j, a j * causalSoftmaxBackRow q s w j = ∑ j, causalSoftmaxBackRow q s w j * a j from
    Finset.sum_congr rfl fun j _ => mul_comm _ _, h w a]
  rw [mul_comm (∑ i, a i * causalSoftmaxRow q s i)]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

/-- `perp` is linear in the vector. -/
theorem perp_sum {d T : ℕ} (x : Fin d → ℝ) (α : Fin T → ℝ) (v : Fin T → Fin d → ℝ) (c : Fin d) :
    perp x (fun c => ∑ j, α j * v j c) c = ∑ j, α j * perp x (v j) c := by
  simp only [perp, mul_sub, Finset.sum_sub_distrib]
  congr 1
  rw [show (∑ i, (∑ j, α j * v j i) * x i) = ∑ j, α j * ∑ i, v j i * x i by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring]
  rw [Finset.sum_div, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- The query-side matrix of one causal row: entry (c, l) is sigma f (J_p w_c)_l, w_j = perp_q(k̂_j). -/
noncomputable def queryMatrix {d T : ℕ} (sigma f : ℝ) (t : Fin T) (z : Fin T → ℝ) (w : Fin T → Fin d → ℝ) :
    Fin d → Fin T → ℝ :=
  fun c l => sigma * (f * causalSoftmaxBackRow t z (fun j => w j c) l)

/-- The tangent part of the executed contract backward of a softmax backward row is linear in the probability
    cotangent a = sigma g, with matrix `queryMatrix`. -/
theorem perp_contractBack {d T : ℕ} (sigma f : ℝ) (t : Fin T) (z : Fin T → ℝ) (q : Fin d → ℝ)
    (kh : Fin T → Fin d → ℝ) (g : Fin T → ℝ) (c : Fin d) :
    perp q (Ops.contractBackA f (fun _ : Fin 1 => causalSoftmaxBackRow t z fun j => sigma * g j) kh 0) c
      = ∑ l, queryMatrix sigma f t z (fun j => perp q (kh j)) c l * g l := by
  have hy : Ops.contractBackA f (fun _ : Fin 1 => causalSoftmaxBackRow t z fun j => sigma * g j) kh 0
      = fun c => ∑ j, (causalSoftmaxBackRow t z (fun j => sigma * g j) j * f) * kh j c := by
    funext c
    simp [Ops.contractBackA, sumFin_eq_sum]
  rw [hy, perp_sum]
  have := causalSoftmaxBackRow_adjoint t z (fun j => sigma * g j) (fun j => perp q (kh j) c)
  simp only [queryMatrix]
  calc ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * f * perp q (kh j) c
      = f * ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * perp q (kh j) c := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = f * ∑ j, (sigma * g j) * causalSoftmaxBackRow t z (fun j => perp q (kh j) c) j := by rw [this]
    _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring

/-- Executed qk-normed scores are bounded: |f <q̂, k̂_j>| <= |f| d |γq| |γk| (eps >= 0). -/
theorem score_abs_le {d T : ℕ} (eps f γq γk : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) (k : Fin T → Fin d → ℝ)
    (j : Fin T) :
    |Ops.contract f (fun _ : Fin 1 => Ops.rmsnormGain eps (fun _ => γq) q)
        (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0 j| ≤ |f| * d * |γq| * |γk| := by
  set qh := Ops.rmsnormGain eps (fun _ => γq) q
  set kh := Ops.rmsnormGain eps (fun _ => γk) (k j)
  have hsq : ∀ (γ : ℝ) (x : Fin d → ℝ),
      ∑ i, (Ops.rmsnormGain eps (fun _ => γ) x i) ^ 2 ≤ d * γ ^ 2 := by
    intro γ x
    rcases Nat.eq_zero_or_pos d with hd | hd
    · subst hd
      simp
    have h := meanSquare_rmsnormGain_le d eps γ heps x
    rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hd : (0 : ℝ) < d)] at h
    linarith
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ qh kh
  have hprod : (∑ i, qh i ^ 2) * (∑ i, kh i ^ 2) ≤ (d * γq ^ 2) * (d * γk ^ 2) :=
    mul_le_mul (hsq γq q) (hsq γk (k j)) (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
  simp only [contract_apply]
  rw [abs_mul, mul_comm]
  have hdot : |∑ i, qh i * kh i| ≤ d * |γq| * |γk| := by
    apply abs_le_of_sq_le_sq _ (by positivity)
    calc (∑ i, qh i * kh i) ^ 2 ≤ (d * γq ^ 2) * (d * γk ^ 2) := hcs.trans hprod
      _ = (d * |γq| * |γk|) ^ 2 := by
        simp only [mul_pow, sq_abs]
        ring
  calc |f| * |∑ i, qh i * kh i| ≤ |f| * (d * |γq| * |γk|) := mul_le_mul_of_nonneg_left hdot (abs_nonneg f)
    _ = |f| * d * |γq| * |γk| := by ring

/-- The conditional trace on a fixed draw of the scores: sum of the squared `queryMatrix` entries is at least
    sigma^2 f^2 m^2 S, S the centred spread of the visible w_j, m = exp(-2B)/K when every visible |z_j| <= B. -/
theorem queryMatrix_sq_ge {d T : ℕ} (sigma f B : ℝ) (t : Fin T) (z : Fin T → ℝ) (w : Fin T → Fin d → ℝ)
    (hB : ∀ j, j ≤ t → |z j| ≤ B) :
    sigma ^ 2 * f ^ 2 * (Real.exp (-(2 * B)) / (((t : ℕ) : ℝ) + 1)) ^ 2 *
        (∑ c, ∑ j, if j ≤ t then
          (w j c - (∑ i, if i ≤ t then w i c else 0) / (((t : ℕ) : ℝ) + 1)) ^ 2 else 0)
      ≤ ∑ c, ∑ l, queryMatrix sigma f t z w c l ^ 2 := by
  set m := Real.exp (-(2 * B)) / (((t : ℕ) : ℝ) + 1)
  have hm : 0 ≤ m := by positivity
  have hmin : ∀ j, j ≤ t → m ≤ causalSoftmaxRow t z j := fun j hj => Positivity.softmax_entry_lower t z B hB j hj
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun c _ => ?_
  have h := causalSoftmaxBackRow_sq_ge t z (fun j => w j c) m hm hmin
  simp only [queryMatrix]
  calc sigma ^ 2 * f ^ 2 * m ^ 2 * (∑ j, if j ≤ t then
          (w j c - (∑ i, if i ≤ t then w i c else 0) / (((t : ℕ) : ℝ) + 1)) ^ 2 else 0)
      = sigma ^ 2 * f ^ 2 * (m ^ 2 * ∑ j, if j ≤ t then
          (w j c - (∑ i, if i ≤ t then w i c else 0) / (((t : ℕ) : ℝ) + 1)) ^ 2 else 0) := by ring
    _ ≤ sigma ^ 2 * f ^ 2 * ∑ l, causalSoftmaxBackRow t z (fun j => w j c) l ^ 2 :=
        mul_le_mul_of_nonneg_left h (by positivity)
    _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun l _ => by ring


/-! ### The keys: iid centred Gaussian rows through the uniform-gain RMS norm -/

/-- The RMS norm with a uniform gain is odd. -/
theorem rmsnormGain_neg {d : ℕ} (eps γ : ℝ) (x : Fin d → ℝ) :
    Ops.rmsnormGain eps (fun _ => γ) (fun c => -x c) = fun c => -Ops.rmsnormGain eps (fun _ => γ) x c := by
  funext c
  have hms : meanSquare d (fun c => -x c) = meanSquare d x := by
    rw [meanSquare_eq, meanSquare_eq]
    simp
  rw [rmsnormGain_apply, rmsnormGain_apply, hms]
  ring

/-- A normalised key's component orthogonal to the raw query q. -/
noncomputable def keyPerp {d : ℕ} (eps γ : ℝ) (q x : Fin d → ℝ) : Fin d → ℝ :=
  perp q (Ops.rmsnormGain eps (fun _ => γ) x)

theorem keyPerp_neg {d : ℕ} (eps γ : ℝ) (q x : Fin d → ℝ) :
    keyPerp eps γ q (fun c => -x c) = fun c => -keyPerp eps γ q x c := by
  rw [keyPerp, rmsnormGain_neg, perp_neg]
  rfl

theorem sum_perp_sq_le {d : ℕ} (x v : Fin d → ℝ) : ∑ c, perp x v c ^ 2 ≤ ∑ c, v c ^ 2 := by
  rw [perp_sq]
  exact sub_le_self _ (div_nonneg (sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _))

theorem keyPerp_sq_le {d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q x : Fin d → ℝ) (c : Fin d) :
    keyPerp eps γ q x c ^ 2 ≤ d * γ ^ 2 := by
  have h1 : keyPerp eps γ q x c ^ 2 ≤ ∑ c, keyPerp eps γ q x c ^ 2 :=
    Finset.single_le_sum (f := fun c => keyPerp eps γ q x c ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ c)
  have h2 := sum_perp_sq_le q (Ops.rmsnormGain eps (fun _ => γ) x)
  have h3 := meanSquare_rmsnormGain_le d eps γ heps x
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos c
  rw [meanSquare_eq, div_le_iff₀ hd] at h3
  simp only [keyPerp] at h1 ⊢
  linarith

theorem measurable_rmsnormGain_apply {d : ℕ} (eps γ : ℝ) (c : Fin d) :
    Measurable fun x : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) x c :=
  (measurable_pi_apply c).comp (measurable_rmsnormGain d eps γ)

theorem measurable_perp {α : Type*} [MeasurableSpace α] {d : ℕ} {x v : α → Fin d → ℝ}
    (hx : ∀ c, Measurable fun a => x a c) (hv : ∀ c, Measurable fun a => v a c) (c : Fin d) :
    Measurable fun a => perp (x a) (v a) c := by
  simp only [perp]
  refine (hv c).sub (((Finset.measurable_sum _ fun i _ => (hv i).mul (hx i)).div
    (Finset.measurable_sum _ fun i _ => (hx i).pow_const 2)).mul (hx c))

theorem measurable_keyPerp {d : ℕ} (eps γ : ℝ) (q : Fin d → ℝ) (c : Fin d) :
    Measurable fun x : Fin d → ℝ => keyPerp eps γ q x c := by
  show Measurable fun x => perp q (Ops.rmsnormGain eps (fun _ => γ) x) c
  exact measurable_perp (x := fun _ => q) (v := fun x => Ops.rmsnormGain eps (fun _ => γ) x)
    (fun _ => measurable_const) (measurable_rmsnormGain_apply eps γ) c

section Keys

variable {d : ℕ} (v : NNReal)

theorem map_neg_row :
    (Measure.pi fun _ : Fin d => gaussianReal 0 v).map (fun x c => -x c)
      = Measure.pi fun _ : Fin d => gaussianReal 0 v := by
  have h := Measure.pi_map_pi (μ := fun _ : Fin d => gaussianReal 0 v) (f := fun _ (x : ℝ) => -x)
    (fun _ => measurable_neg.aemeasurable)
  refine h.trans ?_
  congr 1
  funext i
  simp [gaussianReal_map_neg]

/-- Negating key j preserves the iid law of the keys. -/
theorem map_flipKey {K : ℕ} (j : Fin K) :
    (Measure.pi fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v).map
        (fun k i => if i = j then (fun c => -k i c) else k i)
      = Measure.pi fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v := by
  have hneg : Measurable fun (x : Fin d → ℝ) c => -x c := by fun_prop
  have h := Measure.pi_map_pi (μ := fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v)
    (f := fun i (x : Fin d → ℝ) => if i = j then (fun c => -x c) else x)
    (fun i => by
      by_cases hi : i = j
      · simpa [hi] using hneg.aemeasurable
      · simpa [hi] using aemeasurable_id')
  refine h.trans ?_
  congr 1
  funext i
  by_cases hi : i = j
  · simp only [hi, ite_true]
    exact map_neg_row v
  · simp [hi]

/-- E |perp_q(k̂)|^2 over one key row: d m - m |q|^2/|q|^2 with m = (1/d) Σ_c E k̂_c^2. -/
theorem keyPerp_energy (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    ∫ x, ∑ c, keyPerp eps γ q x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)
      = (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v))
        - (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v))
          / d * ((∑ i, q i ^ 2) / ∑ i, q i ^ 2) := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  set y := fun x : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) x
  have hy : ∀ c, Measurable fun x => y x c := measurable_rmsnormGain_apply eps γ
  have hbound : ∀ x c, |y x c| ≤ Real.sqrt (d * γ ^ 2) := fun x c =>
    Real.abs_le_sqrt (rmsnormGain_sq_le d eps γ heps x c)
  have hint : ∀ c c', Integrable (fun x => y x c * y x c') μ := fun c c' =>
    Integrable.of_bound ((hy c).mul (hy c')).aestronglyMeasurable (Real.sqrt (d * γ ^ 2) * Real.sqrt (d * γ ^ 2))
      (ae_of_all _ fun x => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul (hbound x c) (hbound x c') (abs_nonneg _) (Real.sqrt_nonneg _))
  have hint2 : ∀ c, Integrable (fun x => y x c ^ 2) μ := fun c => by simpa [sq] using hint c c
  set m := ∑ c, ∫ x, y x c ^ 2 ∂μ
  have hpt : ∀ x, ∑ c, keyPerp eps γ q x c ^ 2
      = ∑ c, y x c ^ 2 - (∑ i, ∑ i', q i * q i' * (y x i * y x i')) / ∑ i, q i ^ 2 := by
    intro x
    rw [keyPerp, perp_sq]
    congr 2
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun i' _ => by ring
  simp_rw [hpt]
  rw [integral_sub (integrable_finsetSum _ fun c _ => hint2 c)
      ((integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ =>
        (hint i i').const_mul (q i * q i')).div_const _),
    integral_finsetSum _ fun c _ => hint2 c, integral_div,
    integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => (hint i i').const_mul (q i * q i')]
  simp_rw [integral_finsetSum _ fun i' _ => (hint _ i').const_mul _, integral_const_mul]
  have hiso : ∀ i i', ∫ x, y x i * y x i' ∂μ = if i = i' then m / d else 0 := fun i i' =>
    rms_gaussian_row_isotropy v eps γ i i'
  simp_rw [hiso, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [← Finset.sum_mul, show (∑ c, ∫ x, y x c ^ 2 ∂μ) = m from rfl]
  simp_rw [← sq]
  ring

variable {K : ℕ}

/-- The iid law of K key rows. -/
noncomputable abbrev keyLaw (d K : ℕ) (v : NNReal) : Measure (Fin K → Fin d → ℝ) :=
  Measure.pi fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v

theorem integrable_keyPerp_mul (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) (j l : Fin K) (c : Fin d) :
    Integrable (fun k : Fin K → Fin d → ℝ => keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c)
      (keyLaw d K v) := by
  have hm : ∀ j, Measurable fun k : Fin K → Fin d → ℝ => keyPerp eps γ q (k j) c := fun j =>
    (measurable_keyPerp eps γ q c).comp (measurable_pi_apply j)
  have hb : ∀ x, |keyPerp eps γ q x c| ≤ Real.sqrt (d * γ ^ 2) := fun x =>
    Real.abs_le_sqrt (keyPerp_sq_le eps γ heps q x c)
  exact Integrable.of_bound ((hm j).mul (hm l)).aestronglyMeasurable
    (Real.sqrt (d * γ ^ 2) * Real.sqrt (d * γ ^ 2)) (ae_of_all _ fun k => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (hb _) (hb _) (abs_nonneg _) (Real.sqrt_nonneg _))

/-- Distinct keys are uncorrelated after the norm and the projection: negating key j negates its term. -/
theorem keyPerp_cross (eps γ : ℝ) (q : Fin d → ℝ) {j l : Fin K} (hjl : j ≠ l) (c : Fin d) :
    ∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v) = 0 := by
  set R := fun (k : Fin K → Fin d → ℝ) i => if i = j then (fun c => -k i c) else k i
  have hR : Measurable R := by
    refine measurable_pi_iff.2 fun i => ?_
    by_cases hi : i = j
    · simp only [R, hi, ite_true]
      fun_prop
    · simpa [R, hi] using measurable_pi_apply i
  have hF : Measurable fun k : Fin K → Fin d → ℝ => keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c :=
    ((measurable_keyPerp eps γ q c).comp (measurable_pi_apply j)).mul
      ((measurable_keyPerp eps γ q c).comp (measurable_pi_apply l))
  have h := integral_map (μ := keyLaw d K v) hR.aemeasurable hF.aestronglyMeasurable
  rw [keyLaw, map_flipKey] at h
  have hflip : ∀ k : Fin K → Fin d → ℝ, keyPerp eps γ q (R k j) c * keyPerp eps γ q (R k l) c
      = -(keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c) := by
    intro k
    simp only [R, ite_true, Ne.symm hjl, ite_false, keyPerp_neg]
    ring
  simp_rw [hflip, integral_neg] at h
  change ∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v)
      = -∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v) at h
  linarith

/-- The projected-key energy of each key is that of one row. -/
theorem keyPerp_marginal (eps γ : ℝ) (q : Fin d → ℝ) (j : Fin K) :
    ∫ k, ∑ c, keyPerp eps γ q (k j) c ^ 2 ∂(keyLaw d K v)
      = ∫ x, ∑ c, keyPerp eps γ q x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  have hF : Measurable fun x : Fin d → ℝ => ∑ c, keyPerp eps γ q x c ^ 2 :=
    Finset.measurable_sum _ fun c _ => (measurable_keyPerp eps γ q c).pow_const 2
  have h := integral_map (μ := keyLaw d K v) (measurable_pi_apply j).aemeasurable hF.aestronglyMeasurable
  rw [keyLaw, (measurePreserving_eval _ j).map_eq] at h
  exact h.symm

/-- E Σ_c (Σ_j w_jc)^2 = Σ_j E |w_j|^2 for the projected normalised keys w_j. -/
theorem keyPerp_sum_sq (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    ∫ k, ∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2 ∂(keyLaw d K v)
      = ∑ j : Fin K, ∫ k, ∑ c, keyPerp eps γ q (k j) c ^ 2 ∂(keyLaw d K v) := by
  have hexp : ∀ k : Fin K → Fin d → ℝ, ∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2
      = ∑ c, ∑ j, ∑ l, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c := fun k =>
    Finset.sum_congr rfl fun c _ => by rw [sq, Finset.sum_mul_sum]
  simp_rw [hexp]
  rw [integral_finsetSum _ fun c _ => integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun l _ =>
    integrable_keyPerp_mul v eps γ heps q j l c]
  simp_rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun l _ =>
    integrable_keyPerp_mul v eps γ heps q j l _]
  simp_rw [integral_finsetSum _ fun l _ => integrable_keyPerp_mul v eps γ heps q _ l _]
  have hdiag : ∀ c j, ∑ l, ∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v)
      = ∫ k, keyPerp eps γ q (k j) c ^ 2 ∂(keyLaw d K v) := by
    intro c j
    rw [Finset.sum_eq_single j (fun l _ hl => keyPerp_cross v eps γ q (Ne.symm hl) c) (by simp)]
    simp_rw [sq]
  simp_rw [hdiag]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_finsetSum _ fun c _ => by simpa [sq] using integrable_keyPerp_mul v eps γ heps q j j c]

end Keys


/-! ### The spread of the projected keys -/

/-- The centred spread: Σ_c Σ_j (v_jc - mean_c)^2 = Σ_j |v_j|^2 - Σ_c (Σ_j v_jc)^2 / K. -/
theorem spread_decomp {K d : ℕ} (v : Fin K → Fin d → ℝ) (hK : 0 < K) :
    (∑ c, ∑ j, (v j c - (∑ i, v i c) / K) ^ 2) = (∑ j, ∑ c, v j c ^ 2) - (∑ c, (∑ j, v j c) ^ 2) / K := by
  have hKr : (K : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hK)
  have hc : ∀ c : Fin d, (∑ j, (v j c - (∑ i, v i c) / K) ^ 2) = (∑ j, v j c ^ 2) - (∑ j, v j c) ^ 2 / K := by
    intro c
    generalize hS : (∑ j, v j c) = S
    simp_rw [sub_sq]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [show (∑ x, 2 * v x c * (S / K)) = 2 * S * (S / K) by
      rw [← Finset.sum_mul]
      rw [show (∑ i, 2 * v i c) = 2 * S by rw [← Finset.mul_sum, hS]]]
    field_simp
    ring
  simp_rw [hc]
  rw [Finset.sum_sub_distrib, Finset.sum_comm]
  simp only [Finset.sum_div]

theorem integrable_spread (v : NNReal) {K d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    Integrable (fun k : Fin K → Fin d → ℝ => ∑ j, ∑ c, keyPerp eps γ q (k j) c ^ 2) (keyLaw d K v) ∧
      Integrable (fun k : Fin K → Fin d → ℝ => ∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2) (keyLaw d K v) := by
  refine ⟨integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun c _ => by
    simpa [sq] using integrable_keyPerp_mul v eps γ heps q j j c, integrable_finsetSum _ fun c _ => ?_⟩
  simp_rw [sq, Finset.sum_mul_sum]
  exact integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun l _ =>
    integrable_keyPerp_mul v eps γ heps q j l c

/-- E over K + 1 iid keys of the centred spread of perp_q(k̂_j): K E_x |perp_q(k̂(x))|^2. -/
theorem keys_spread (v : NNReal) {K d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    ∫ k, ∑ c, ∑ j, (keyPerp eps γ q (k j) c - (∑ i, keyPerp eps γ q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
        ∂(keyLaw d (K + 1) v)
      = K * ∫ x, ∑ c, keyPerp eps γ q x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  simp_rw [spread_decomp _ (Nat.succ_pos K)]
  obtain ⟨hint, hint2⟩ := integrable_spread v (K := K + 1) eps γ heps q
  have hint1 : ∀ j, Integrable (fun k : Fin (K + 1) → Fin d → ℝ => ∑ c, keyPerp eps γ q (k j) c ^ 2)
      (keyLaw d (K + 1) v) := fun j =>
    integrable_finsetSum _ fun c _ => by simpa [sq] using integrable_keyPerp_mul v eps γ heps q j j c
  rw [integral_sub hint (hint2.div_const _), integral_finsetSum _ fun j _ => hint1 j, integral_div,
    keyPerp_sum_sq v eps γ heps q]
  simp_rw [keyPerp_marginal v eps γ q]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  field_simp
  ring

/-- With m the mean square of one normalised key row (m = (1/d) Σ_c E k̂_c^2), the projected spread over K + 1
    keys has expectation at least K (d - 1) m. -/
theorem keys_spread_ge (v : NNReal) {K d : ℕ} (hd : 0 < d) (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2
        ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)) / d)
      ≤ ∫ k, ∑ c, ∑ j, (keyPerp eps γ q (k j) c - (∑ i, keyPerp eps γ q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
        ∂(keyLaw d (K + 1) v) := by
  rw [keys_spread v eps γ heps q, keyPerp_energy v eps γ heps q]
  set m := (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v))
  have hm : 0 ≤ m := Finset.sum_nonneg fun c _ => integral_nonneg fun x => sq_nonneg _
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hr : (∑ i, q i ^ 2) / (∑ i, q i ^ 2) ≤ 1 := div_self_le_one _
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h1 : m / d * ((∑ i, q i ^ 2) / ∑ i, q i ^ 2) ≤ m / d :=
    mul_le_of_le_one_right (div_nonneg hm hdR.le) hr
  have h2 : (d - 1) * (m / d) = m - m / d := by field_simp
  calc K * (d - 1) * (m / d) = K * (m - m / d) := by rw [mul_assoc, h2]
    _ ≤ K * (m - m / d * ((∑ i, q i ^ 2) / ∑ i, q i ^ 2)) :=
        mul_le_mul_of_nonneg_left (by linarith) hK

/-! ### The query: E[1 / (ms(q) + eps)] >= 1 / (v + eps) -/

theorem ofReal_integral_le_lintegral {α : Type*} [MeasurableSpace α] {μ : Measure α} {f : α → ℝ}
    (hf : Integrable f μ) : ENNReal.ofReal (∫ x, f x ∂μ) ≤ ∫⁻ x, ENNReal.ofReal (f x) ∂μ := by
  rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part hf]
  exact (ENNReal.ofReal_le_ofReal (sub_le_self _ ENNReal.toReal_nonneg)).trans ENNReal.ofReal_toReal_le

theorem integral_meanSquare_gaussian {d : ℕ} (hd : 0 < d) (v : NNReal) :
    Integrable (fun q : Fin d → ℝ => meanSquare d q) (Measure.pi fun _ : Fin d => gaussianReal 0 v) ∧
      ∫ q, meanSquare d q ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) = v := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  have hsq : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 v) := by
    simpa using (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  have hcoord : ∀ c : Fin d, Integrable (fun q : Fin d → ℝ => q c ^ 2) μ := fun c =>
    (measurePreserving_eval (fun _ : Fin d => gaussianReal 0 v) c).integrable_comp_of_integrable hsq
  have hval : ∀ c : Fin d, ∫ q, q c ^ 2 ∂μ = v := by
    intro c
    have h := integral_map (μ := μ) (measurable_pi_apply c).aemeasurable
      (f := fun x : ℝ => x ^ 2) (by fun_prop)
    rw [(measurePreserving_eval _ c).map_eq] at h
    rw [← h]
    have hv := variance_eq_integral (μ := gaussianReal 0 v) (X := fun x : ℝ => x) measurable_id.aemeasurable
    rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at hv
    simpa using hv.symm
  have hms : (fun q : Fin d → ℝ => meanSquare d q) = fun q : Fin d → ℝ => (∑ c, q c ^ 2) / d := by
    funext q
    rw [meanSquare_eq]
  rw [hms]
  refine ⟨(integrable_finsetSum _ fun c _ => hcoord c).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun c _ => hcoord c]
  simp_rw [hval]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  field_simp

/-- An iid centred Gaussian row with v > 0 is almost surely nonzero. -/
theorem ae_ne_zero_gaussian {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) :
    ∀ᵐ z ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v), z ≠ 0 := by
  have hnull : (Measure.pi fun _ : Fin d => gaussianReal 0 v) {z | z = 0} = 0 := by
    rw [show {z : Fin d → ℝ | z = 0} = ({0} : Set (Fin d → ℝ)) by ext z; simp]
    rw [Measure.pi_singleton]
    have hn : (gaussianReal 0 v) {0} = 0 :=
      @measure_singleton _ _ _ (nullSingletonClass_gaussianReal (ne_of_gt hv)) 0
    simp [hn, hd.ne']
  rw [ae_iff]
  simpa only [not_ne_iff] using hnull

theorem sum_sq_pos {d : ℕ} {q : Fin d → ℝ} (hq : q ≠ 0) : 0 < ∑ i, q i ^ 2 := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hq
  exact lt_of_lt_of_le (sq_pos_of_ne_zero hi)
    (Finset.single_le_sum (f := fun i => q i ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i))

/-- Jensen through a supporting line: if α + β x <= φ x for every x > 0, then for a Gaussian query
    E[φ(ms(q) + eps)] >= α + β (v + eps). -/
theorem lintegral_supporting_line {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) (eps α β : ℝ) (heps : 0 ≤ eps)
    (φ : ℝ → ℝ) (hφ : ∀ x, 0 < x → α + β * x ≤ φ x) :
    ENNReal.ofReal (α + β * (v + eps)) ≤
      ∫⁻ q, ENNReal.ofReal (φ (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  obtain ⟨hint, hmean⟩ := integral_meanSquare_gaussian hd v
  have hI : Integrable (fun q => α + β * (meanSquare d q + eps)) μ :=
    (integrable_const _).add ((hint.add (integrable_const eps)).const_mul β)
  have hval : ∫ q, α + β * (meanSquare d q + eps) ∂μ = α + β * (v + eps) := by
    have h2 : Integrable (fun q => meanSquare d q + eps) μ := hint.add (integrable_const eps)
    rw [integral_add (f := fun _ => α) (g := fun q => β * (meanSquare d q + eps)) (integrable_const _)
      (h2.const_mul β), integral_const_mul, integral_add (f := fun q => meanSquare d q) (g := fun _ => eps)
      hint (integrable_const eps), hmean]
    simp
  calc ENNReal.ofReal (α + β * (v + eps)) = ENNReal.ofReal (∫ q, α + β * (meanSquare d q + eps) ∂μ) := by
        rw [hval]
    _ ≤ ∫⁻ q, ENNReal.ofReal (α + β * (meanSquare d q + eps)) ∂μ := ofReal_integral_le_lintegral hI
    _ ≤ _ := by
        refine lintegral_mono_ae ((ae_ne_zero_gaussian hd v hv).mono fun q hq => ENNReal.ofReal_le_ofReal ?_)
        refine hφ _ ?_
        rw [meanSquare_eq]
        have := sum_sq_pos hq
        have : (0 : ℝ) < d := by exact_mod_cast hd
        positivity

/-- E[C / (ms(q) + eps)] >= C / (v + eps): the tangent line of 1/x at a = v + eps. -/
theorem inv_meanSquare_lower {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) (eps C : ℝ) (heps : 0 ≤ eps)
    (hC : 0 ≤ C) :
    ENNReal.ofReal (C / (v + eps)) ≤
      ∫⁻ q, ENNReal.ofReal (C / (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  have ha : (0 : ℝ) < v + eps := by positivity
  have h := lintegral_supporting_line hd v hv eps (2 * C / (v + eps)) (-(C / (v + eps) ^ 2)) heps
    (fun x => C / x) fun x hx => by
      have key : 0 ≤ C * (x - (v + eps)) ^ 2 / (x * (v + eps) ^ 2) := by positivity
      have expand : C * (x - (v + eps)) ^ 2 / (x * (v + eps) ^ 2)
          = C / x - (2 * C / (v + eps) + -(C / (v + eps) ^ 2) * x) := by
        field_simp
        ring
      linarith
  refine le_trans (le_of_eq ?_) h
  congr 1
  field_simp
  ring

/-! ### The probability cotangent: an independent centred Gaussian -/

/-- For a fixed matrix M and standard Gaussian g: E[c Σ_c (Σ_l M_cl g_l)^2] = c Σ_cl M_cl^2 (as lintegrals). -/
theorem lintegral_sq_lin {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {d T : ℕ}
    {g : Fin T → Ω → ℝ} (hg : AdamPositions.StdNoise g) (M : Fin d → Fin T → ℝ) (c0 : ℝ) (hc0 : 0 ≤ c0) :
    ∫⁻ ω, ENNReal.ofReal (c0 * ∑ c, (∑ l, M c l * g l ω) ^ 2)
      = ENNReal.ofReal (c0 * ∑ c, ∑ l, M c l ^ 2) := by
  have hint : ∀ c, Integrable (fun ω => AdamPositions.lin (M c) g ω ^ 2) :=
    fun c => (hg.memLp_lin (M c)).integrable_sq
  change ∫⁻ ω, ENNReal.ofReal (c0 * ∑ c, AdamPositions.lin (M c) g ω ^ 2) = _
  rw [← ofReal_integral_eq_lintegral_ofReal
    ((integrable_finsetSum _ fun c _ => hint c).const_mul c0)
    (ae_of_all _ fun ω => mul_nonneg hc0 (Finset.sum_nonneg fun _ _ => sq_nonneg _))]
  congr 1
  rw [integral_const_mul, integral_finsetSum _ fun c _ => hint c]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [hg.integral_sq_lin]
  simp_rw [sq]


/-! ### Assembly over the executed chain -/

theorem perp_mul {d : ℕ} (x v : Fin d → ℝ) (γ : ℝ) (c : Fin d) :
    perp x (fun i => v i * γ) c = perp x v c * γ := by
  simp only [perp]
  rw [show (∑ i, v i * γ * x i) = (∑ i, v i * x i) * γ by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring]
  ring

/-- The executed qk-normed scores of one query against T keys. -/
noncomputable def scores {d T : ℕ} (eps f γq γk : ℝ) (q : Fin d → ℝ) (k : Fin T → Fin d → ℝ) : Fin T → ℝ :=
  Ops.contract f (fun _ : Fin 1 => Ops.rmsnormGain eps (fun _ => γq) q)
    (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0

/-- `queryMatrix` of the last query row against K + 1 keys, as a function of the raw query and keys. -/
noncomputable def lastRowMatrix {d K : ℕ} (eps f sigma γq γk : ℝ) (q : Fin d → ℝ) (k : Fin (K + 1) → Fin d → ℝ) :
    Fin d → Fin (K + 1) → ℝ :=
  queryMatrix sigma f (Fin.last K) (scores eps f γq γk q k) (fun j => keyPerp eps γk q (k j))

theorem measurable_lastRowMatrix {α : Type*} [MeasurableSpace α] {d K : ℕ} (eps f sigma γq γk : ℝ)
    {q : α → Fin d → ℝ} {k : α → Fin (K + 1) → Fin d → ℝ} (hq : ∀ i, Measurable fun a => q a i)
    (hk : ∀ j i, Measurable fun a => k a j i) (c : Fin d) (l : Fin (K + 1)) :
    Measurable fun a => lastRowMatrix eps f sigma γq γk (q a) (k a) c l := by
  have hqn : ∀ i, Measurable fun a => Ops.rmsnormGain eps (fun _ => γq) (q a) i := fun i =>
    (measurable_rmsnormGain_apply eps γq i).comp (measurable_pi_iff.2 hq)
  have hkn : ∀ j i, Measurable fun a => Ops.rmsnormGain eps (fun _ => γk) (k a j) i := fun j i =>
    (measurable_rmsnormGain_apply eps γk i).comp (measurable_pi_iff.2 (hk j))
  have hz : ∀ j, Measurable fun a => scores eps f γq γk (q a) (k a) j := fun j => by
    simp only [scores, contract_apply]
    exact (Finset.measurable_sum _ fun i _ => (hqn i).mul (hkn j i)).mul_const f
  have hw : ∀ j, Measurable fun a => keyPerp eps γk (q a) (k a j) c := fun j =>
    measurable_perp (x := q) (v := fun a => Ops.rmsnormGain eps (fun _ => γk) (k a j)) hq (hkn j) c
  simp only [lastRowMatrix, queryMatrix]
  exact ((measurable_causalSoftmaxBackRow (Fin.last K) hz hw l).const_mul f).const_mul sigma

/-- Pointwise: the executed delta keeps the q-tangent part, linear in the cotangent's noise a with matrix
    `lastRowMatrix`: γq^2/(ms(q)+eps) Σ_c (Σ_l M_cl a_l)^2 <= |delta|^2. -/
theorem tangent_energy_le {d K : ℕ} (eps f sigma γq γk : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ)
    (k : Fin (K + 1) → Fin d → ℝ) (a : Fin (K + 1) → ℝ) :
    γq ^ 2 / (meanSquare d q + eps) * ∑ c, (∑ l, lastRowMatrix eps f sigma γq γk q k c l * a l) ^ 2
      ≤ ∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk q k) (fun j => sigma * a j))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0) q c ^ 2 := by
  have h := rmsnormVjp_perp_sq eps heps (fun i =>
    Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
        (scores eps f γq γk q k) (fun j => sigma * a j))
      (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0 i * γq) q
  simp only [perp_mul, perp_contractBack] at h
  refine le_trans (le_of_eq ?_) h
  simp only [lastRowMatrix, keyPerp, mul_pow, ← Finset.sum_mul]
  ring

theorem measurable_lastRowMatrix_triple {Ω : Type*} [MeasurableSpace Ω] {d K : ℕ} (eps f sigma γq γk : ℝ)
    (c : Fin d) (l : Fin (K + 1)) :
    Measurable fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
      lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l :=
  measurable_lastRowMatrix eps f sigma γq γk
    (q := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) => w.1) (k := fun w => w.2.1)
    (fun i => (measurable_pi_apply i).comp measurable_fst) (fun j i => by fun_prop) c l

theorem measurable_meanSquare_fst {α : Type*} [MeasurableSpace α] {d : ℕ} :
    Measurable fun w : (Fin d → ℝ) × α => meanSquare d w.1 := by
  simp only [meanSquare_eq]
  exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp measurable_fst).pow_const 2).div_const _

/-- Tonelli over μ × (ν × ρ), iterated. -/
theorem lintegral_prod_prod {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (μ : Measure α) (ν : Measure β) (ρ : Measure γ) [SFinite ν] [SFinite ρ] (F : α × (β × γ) → ENNReal)
    (hF : Measurable F) :
    ∫⁻ q, ∫⁻ k, ∫⁻ ω, F (q, (k, ω)) ∂ρ ∂ν ∂μ = ∫⁻ w, F w ∂(μ.prod (ν.prod ρ)) := by
  rw [lintegral_prod _ hF.aemeasurable]
  refine lintegral_congr fun q => ?_
  exact (lintegral_prod (fun y => F (q, y)) (hF.comp measurable_prodMk_left).aemeasurable).symm

/-- E_k[C S] >= C K (d - 1) mk for the projected spread S over K + 1 iid keys. -/
theorem lintegral_spread_lower (vk : NNReal) {K d : ℕ} (hd : 0 < d) (eps γk : ℝ) (heps : 0 ≤ eps)
    (q : Fin d → ℝ) (C : ℝ) (hC : 0 ≤ C) :
    ENNReal.ofReal (C * (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
        ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d)))
      ≤ ∫⁻ k, ENNReal.ofReal (C *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
        ∂(keyLaw d (K + 1) vk) := by
  obtain ⟨hA, hB⟩ := integrable_spread vk (K := K + 1) eps γk heps q
  have hS : Integrable (fun k : Fin (K + 1) → Fin d → ℝ =>
      ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
      (keyLaw d (K + 1) vk) := by
    simp_rw [spread_decomp _ (Nat.succ_pos K)]
    exact hA.sub (hB.div_const _)
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (ofReal_integral_le_lintegral (hS.const_mul C))
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left (keys_spread_ge vk hd eps γk heps q) hC

/-- `attention_query_backward_energy` (lintegral form). -/
theorem query_backward_energy {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K d : ℕ) (vq vk : NNReal) (eps f sigma γq γk : ℝ) (g : Fin (K + 1) → Ω → ℝ)
    (hg : AdamPositions.StdNoise g) (hgm : ∀ j, Measurable (g j)) (hd : 0 < d) (hvq : 0 < vq) (heps : 0 ≤ eps) :
    ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * (Real.exp (-(2 * (|f| * d * |γq| * |γk|))) / ((K : ℝ) + 1)) ^ 2 *
        (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d)) / (vq + eps))
      ≤ ∫⁻ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c ^ 2)
        ∂((Measure.pi fun _ : Fin d => gaussianReal 0 vq).prod ((keyLaw d (K + 1) vk).prod volume)) := by
  set mk := (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
    ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d
  set B := |f| * d * |γq| * |γk|
  set m := Real.exp (-(2 * B)) / ((K : ℝ) + 1)
  set F := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
    ENNReal.ofReal (γq ^ 2 / (meanSquare d w.1 + eps) *
      ∑ c, (∑ l, lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l * g l w.2.2) ^ 2)
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hmk : 0 ≤ mk := div_nonneg (Finset.sum_nonneg fun c _ => integral_nonneg fun x => sq_nonneg _) hdR.le
  have hd1 : (0 : ℝ) ≤ d - 1 := by
    have : (1 : ℝ) ≤ d := by exact_mod_cast hd
    linarith
  have hFm : Measurable F :=
    ENNReal.measurable_ofReal.comp ((measurable_const.div (measurable_meanSquare_fst.add_const eps)).mul
      (Finset.measurable_sum _ fun c _ => (Finset.measurable_sum _ fun l _ =>
        (measurable_lastRowMatrix_triple eps f sigma γq γk c l).mul ((hgm l).comp
          (measurable_snd.comp measurable_snd))).pow_const 2))
  -- given (q, k): the integral over g, then the trace bound on the fixed draw of the scores
  have hinner : ∀ q k, ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * sigma ^ 2 * f ^ 2 * m ^ 2 *
      ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
      ≤ ∫⁻ ω, F (q, (k, ω)) := by
    intro q k
    have hc0 : 0 ≤ γq ^ 2 / (meanSquare d q + eps) :=
      div_nonneg (sq_nonneg _) (add_nonneg (meanSquare_nonneg d q) heps)
    simp only [F]
    rw [lintegral_sq_lin hg (lastRowMatrix eps f sigma γq γk q k) _ hc0]
    refine ENNReal.ofReal_le_ofReal ?_
    have htr := queryMatrix_sq_ge sigma f B (Fin.last K) (scores eps f γq γk q k)
      (fun j => keyPerp eps γk q (k j)) fun j _ => score_abs_le eps f γq γk heps q k j
    simp only [Fin.le_last, ite_true, Fin.val_last] at htr
    have hcast : ((K + 1 : ℕ) : ℝ) = (K : ℝ) + 1 := by push_cast; ring
    rw [hcast]
    calc γq ^ 2 / (meanSquare d q + eps) * sigma ^ 2 * f ^ 2 * m ^ 2 *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K : ℝ) + 1)) ^ 2
        = γq ^ 2 / (meanSquare d q + eps) * (sigma ^ 2 * f ^ 2 * m ^ 2 *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K : ℝ) + 1)) ^ 2) := by
          ring
      _ ≤ γq ^ 2 / (meanSquare d q + eps) * ∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2 :=
          mul_le_mul_of_nonneg_left htr hc0
  calc ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * m ^ 2 * (K * (d - 1) * mk) / (vq + eps))
      ≤ ∫⁻ q, ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * m ^ 2 * (K * (d - 1) * mk) /
          (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) :=
        inv_meanSquare_lower hd vq hvq eps _ heps (by positivity)
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, F (q, (k, ω)) ∂volume ∂(keyLaw d (K + 1) vk)
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) := by
        refine lintegral_mono fun q => le_trans (le_of_eq ?_) ((lintegral_spread_lower vk hd eps γk heps q
          (γq ^ 2 / (meanSquare d q + eps) * sigma ^ 2 * f ^ 2 * m ^ 2)
          (by have := add_nonneg (meanSquare_nonneg d q) heps; positivity)).trans
          (lintegral_mono fun k => hinner q k))
        congr 1
        ring
    _ = _ := lintegral_prod_prod _ _ _ F hFm
    _ ≤ _ := lintegral_mono fun w =>
        ENNReal.ofReal_le_ofReal (tangent_energy_le eps f sigma γq γk heps w.1 w.2.1 fun j => g j w.2.2)

/-! ### Mean absolute value (Adam's E|delta|) -/

theorem sum_keyPerp_sq_le {d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q x : Fin d → ℝ) :
    ∑ c, keyPerp eps γ q x c ^ 2 ≤ d * γ ^ 2 := by
  have h2 := sum_perp_sq_le q (Ops.rmsnormGain eps (fun _ => γ) x)
  have h3 := meanSquare_rmsnormGain_le d eps γ heps x
  rcases Nat.eq_zero_or_pos d with hd | hd
  · subst hd
    simp
  rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hd : (0 : ℝ) < d)] at h3
  simp only [keyPerp]
  linarith

/-- The centred spread of the projected normalised keys is at most K d γ^2. -/
theorem spread_le {d K : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) (k : Fin K → Fin d → ℝ) (hK : 0 < K) :
    ∑ c, ∑ j, (keyPerp eps γ q (k j) c - (∑ i, keyPerp eps γ q (k i) c) / K) ^ 2 ≤ K * (d * γ ^ 2) := by
  rw [spread_decomp _ hK]
  calc (∑ j, ∑ c, keyPerp eps γ q (k j) c ^ 2) - (∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2) / K
      ≤ ∑ j, ∑ c, keyPerp eps γ q (k j) c ^ 2 :=
        sub_le_self _ (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _))
    _ ≤ ∑ _j : Fin K, d * γ ^ 2 := Finset.sum_le_sum fun j _ => sum_keyPerp_sq_le eps γ heps q (k j)
    _ = K * (d * γ ^ 2) := by simp

/-- S / sqrt(Smax) <= sqrt S for 0 <= S <= Smax. -/
theorem div_sqrt_le_sqrt {S Smax : ℝ} (hS : 0 ≤ S) (hSM : S ≤ Smax) : S / Real.sqrt Smax ≤ Real.sqrt S := by
  rcases hS.lt_or_eq with hS | hS
  · have hM : 0 < Real.sqrt Smax := Real.sqrt_pos.2 (hS.trans_le hSM)
    rw [div_le_iff₀ hM]
    calc S = Real.sqrt S * Real.sqrt S := (Real.mul_self_sqrt hS.le).symm
      _ ≤ Real.sqrt S * Real.sqrt Smax := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hSM) (Real.sqrt_nonneg _)
  · rw [← hS]
    simp

/-- E[C / sqrt(ms(q) + eps)] >= C / sqrt(v + eps): the tangent line of x^(-1/2) at a = v + eps. -/
theorem inv_sqrt_meanSquare_lower {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) (eps C : ℝ) (heps : 0 ≤ eps)
    (hC : 0 ≤ C) :
    ENNReal.ofReal (C / Real.sqrt (v + eps)) ≤
      ∫⁻ q, ENNReal.ofReal (C / Real.sqrt (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  set b := Real.sqrt (v + eps)
  have ha : (0 : ℝ) < v + eps := by positivity
  have hb : 0 < b := Real.sqrt_pos.2 ha
  have hbb : b * b = v + eps := Real.mul_self_sqrt ha.le
  have h := lintegral_supporting_line hd v hv eps (3 * C / (2 * b)) (-(C / (2 * (b * b * b)))) heps
    (fun x => C / Real.sqrt x) fun x hx => by
      set s := Real.sqrt x
      have hs : 0 < s := Real.sqrt_pos.2 hx
      have hss : s * s = x := Real.mul_self_sqrt hx.le
      rw [← hss]
      have key : 0 ≤ C * ((s - b) ^ 2 * (s + 2 * b)) / (2 * s * (b * b * b)) := by positivity
      have expand : C * ((s - b) ^ 2 * (s + 2 * b)) / (2 * s * (b * b * b))
          = C / s - (3 * C / (2 * b) + -(C / (2 * (b * b * b))) * (s * s)) := by
        field_simp
        ring
      linarith
  refine le_trans (le_of_eq ?_) h
  rw [← hbb]
  field_simp
  ring_nf

/-- For a fixed matrix M and standard Gaussian g, E[a |Mg|] >= (3/32) a |M|_F (Paley-Zygmund at θ = 1/4,
    `gaussian_matrix_small_ball`). -/
theorem lintegral_norm_lin_lower {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {d T : ℕ} {g : Fin T → Ω → ℝ} (hg : AdamPositions.StdNoise g) (hgm : ∀ j, Measurable (g j)) (M : Fin d → Fin T → ℝ)
    (a : ℝ) (ha : 0 ≤ a) :
    ENNReal.ofReal (3 / 32 * a * Real.sqrt (∑ c, ∑ l, M c l ^ 2))
      ≤ ∫⁻ ω, ENNReal.ofReal (a * Real.sqrt (∑ c, (∑ l, M c l * g l ω) ^ 2)) := by
  set F := ∑ c, ∑ l, M c l ^ 2
  have hF0 : 0 ≤ F := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases hF0.lt_or_eq with hF | hF
  swap
  · rw [← hF]
    simp
  set A : Set Ω := {ω | 1 / 4 * F ≤ ∑ c, (AdamPositions.lin (M c) g ω) ^ 2}
  have hA : MeasurableSet A := measurableSet_le measurable_const
    (Finset.measurable_sum _ fun c _ => (Finset.measurable_sum _ fun l _ =>
      measurable_const.mul (hgm l)).pow_const 2)
  have hP : ENNReal.ofReal (3 / 16) ≤ volume A := by
    have h := gaussian_matrix_small_ball_identity_holds d T M g (1 / 4) hg
      (fun j => (hgm j).stronglyMeasurable) hF (by norm_num) (by norm_num)
    rw [ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)]
    norm_num at h ⊢
    simpa [A] using h
  calc ENNReal.ofReal (3 / 32 * a * Real.sqrt F)
      = ENNReal.ofReal (a * (Real.sqrt F / 2)) * ENNReal.ofReal (3 / 16) := by
        rw [← ENNReal.ofReal_mul (by positivity)]
        ring_nf
    _ ≤ ENNReal.ofReal (a * (Real.sqrt F / 2)) * volume A := by gcongr
    _ = ∫⁻ ω, A.indicator (fun _ => ENNReal.ofReal (a * (Real.sqrt F / 2))) ω := by
        rw [lintegral_indicator_const hA]
    _ ≤ _ := by
        refine lintegral_mono fun ω => ?_
        by_cases hω : ω ∈ A
        · rw [Set.indicator_of_mem hω]
          refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ ha)
          have hω' : 1 / 4 * F ≤ ∑ c, (∑ l, M c l * g l ω) ^ 2 := hω
          calc Real.sqrt F / 2 = Real.sqrt (1 / 4 * F) := by
                rw [Real.sqrt_mul (by norm_num), show Real.sqrt (1 / 4 : ℝ) = 1 / 2 by
                  rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
                ring
            _ ≤ _ := Real.sqrt_le_sqrt hω'
        · rw [Set.indicator_of_notMem hω]
          exact bot_le

/-- `attention_query_backward_abs` (lintegral form). -/
theorem query_backward_abs {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K d : ℕ) (vq vk : NNReal) (eps f sigma γq γk : ℝ) (g : Fin (K + 1) → Ω → ℝ)
    (hg : AdamPositions.StdNoise g) (hgm : ∀ j, Measurable (g j)) (hd : 0 < d) (hvq : 0 < vq) (heps : 0 ≤ eps) :
    ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| *
        (Real.exp (-(2 * (|f| * d * |γq| * |γk|))) / ((K : ℝ) + 1)) *
        (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d)) /
        Real.sqrt (((K + 1 : ℕ) : ℝ) * (d * γk ^ 2)) / Real.sqrt (vq + eps))
      ≤ ∫⁻ w, ENNReal.ofReal (∑ c, |Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c|)
        ∂((Measure.pi fun _ : Fin d => gaussianReal 0 vq).prod ((keyLaw d (K + 1) vk).prod volume)) := by
  set mk := (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
    ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d
  set m := Real.exp (-(2 * (|f| * d * |γq| * |γk|))) / ((K : ℝ) + 1)
  set Smax := ((K + 1 : ℕ) : ℝ) * (d * γk ^ 2)
  set G := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
    ENNReal.ofReal (|γq| / Real.sqrt (meanSquare d w.1 + eps) *
      Real.sqrt (∑ c, (∑ l, lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l * g l w.2.2) ^ 2))
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hmk : 0 ≤ mk := div_nonneg (Finset.sum_nonneg fun c _ => integral_nonneg fun x => sq_nonneg _) hdR.le
  have hm : 0 ≤ m := by positivity
  have hd1 : (0 : ℝ) ≤ d - 1 := by
    have : (1 : ℝ) ≤ d := by exact_mod_cast hd
    linarith
  -- the q-dependent coefficient c(q) = (3/32) |γq| |σ f| m / (sqrt(ms(q) + eps) sqrt Smax)
  set c := fun q : Fin d → ℝ =>
    3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) / Real.sqrt Smax
  have hc : ∀ q, 0 ≤ c q := fun q => by positivity
  -- pointwise: Σ|δ_c| >= |δ| >= |γq| / sqrt(ms + eps) |P⊥y|
  have hpt : ∀ w, G w ≤ ENNReal.ofReal (∑ c, |Ops.rmsnormGainVjp eps (fun _ => γq)
      (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
          (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
        (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c|) := by
    intro w
    refine ENNReal.ofReal_le_ofReal ?_
    have h := tangent_energy_le eps f sigma γq γk heps w.1 w.2.1 fun j => g j w.2.2
    set δ := Ops.rmsnormGainVjp eps (fun _ => γq)
      (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
          (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
        (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1
    have hr : 0 ≤ meanSquare d w.1 + eps := add_nonneg (meanSquare_nonneg d w.1) heps
    have hl1 : Real.sqrt (∑ c, δ c ^ 2) ≤ ∑ c, |δ c| := by
      rw [Real.sqrt_le_left (Finset.sum_nonneg fun _ _ => abs_nonneg _)]
      simpa [sq_abs] using Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ) (f := fun c => |δ c|)
        (fun _ _ => abs_nonneg _)
    refine le_trans ?_ hl1
    rw [show |γq| / Real.sqrt (meanSquare d w.1 + eps) = Real.sqrt (γq ^ 2 / (meanSquare d w.1 + eps)) by
      rw [Real.sqrt_div' _ hr, Real.sqrt_sq_eq_abs], ← Real.sqrt_mul
        (div_nonneg (sq_nonneg _) hr)]
    exact Real.sqrt_le_sqrt h
  have hGm : Measurable G :=
    ENNReal.measurable_ofReal.comp ((measurable_const.div (measurable_meanSquare_fst.add_const eps).sqrt).mul
      (Finset.measurable_sum _ fun c _ => (Finset.measurable_sum _ fun l _ =>
        (measurable_lastRowMatrix_triple eps f sigma γq γk c l).mul ((hgm l).comp
          (measurable_snd.comp measurable_snd))).pow_const 2).sqrt)
  -- given (q, k): E_g|Mg| >= (3/32)|M|_F, then |M|_F >= |σ f| m sqrt S >= |σ f| m S / sqrt Smax
  have hinner : ∀ q k, ENNReal.ofReal (c q *
      ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
      ≤ ∫⁻ ω, G (q, (k, ω)) := by
    intro q k
    have ha : 0 ≤ |γq| / Real.sqrt (meanSquare d q + eps) := by positivity
    refine le_trans ?_ (lintegral_norm_lin_lower hg hgm (lastRowMatrix eps f sigma γq γk q k) _ ha)
    refine ENNReal.ofReal_le_ofReal ?_
    have htr := queryMatrix_sq_ge sigma f (|f| * d * |γq| * |γk|) (Fin.last K) (scores eps f γq γk q k)
      (fun j => keyPerp eps γk q (k j)) fun j _ => score_abs_le eps f γq γk heps q k j
    simp only [Fin.le_last, ite_true, Fin.val_last] at htr
    have hcast : ((K + 1 : ℕ) : ℝ) = (K : ℝ) + 1 := by push_cast; ring
    set S := ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
    have hS0 : 0 ≤ S := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hSle : S ≤ Smax := spread_le eps γk heps q k (Nat.succ_pos K)
    have hfrob : |sigma * f| * m * Real.sqrt S
        ≤ Real.sqrt (∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2) := by
      rw [show |sigma * f| * m = Real.sqrt (sigma ^ 2 * f ^ 2 * m ^ 2) by
        rw [show sigma ^ 2 * f ^ 2 * m ^ 2 = (|sigma * f| * m) ^ 2 by rw [mul_pow, sq_abs]; ring,
          Real.sqrt_sq (by positivity)], ← Real.sqrt_mul (by positivity)]
      refine Real.sqrt_le_sqrt ?_
      simpa [S, hcast, lastRowMatrix] using htr
    have hSq : S / Real.sqrt Smax ≤ Real.sqrt S := div_sqrt_le_sqrt hS0 hSle
    calc c q * S = 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * ((|sigma * f| * m) * (S / Real.sqrt Smax)) := by
          simp only [c]
          ring
      _ ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * ((|sigma * f| * m) * Real.sqrt S) := by gcongr
      _ ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) *
          Real.sqrt (∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2) := by gcongr
  calc ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| * m * (K * (d - 1) * mk) / Real.sqrt Smax /
        Real.sqrt (vq + eps))
      ≤ ∫⁻ q, ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| * m * (K * (d - 1) * mk) / Real.sqrt Smax /
          Real.sqrt (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) :=
        inv_sqrt_meanSquare_lower hd vq hvq eps _ heps (by positivity)
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, G (q, (k, ω)) ∂volume ∂(keyLaw d (K + 1) vk)
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) := by
        refine lintegral_mono fun q => le_trans (le_of_eq ?_)
          ((lintegral_spread_lower vk hd eps γk heps q (c q) (hc q)).trans (lintegral_mono fun k => hinner q k))
        congr 1
        simp only [c]
        ring
    _ = _ := lintegral_prod_prod _ _ _ G hGm
    _ ≤ _ := lintegral_mono hpt

/-! ### Upper bound: E |delta|^2 < ∞ needs E[1 / |q|^2] < ∞, true for d >= 3 -/

/-- The RMS-norm VJP is at most |u| / sqrt(ms(x) + eps) (eps >= 0). -/
theorem rmsnormVjp_sq_le {n : ℕ} (eps : ℝ) (heps : 0 ≤ eps) (u x : Fin n → ℝ) :
    ∑ i, rmsnormVjp eps u x i ^ 2 ≤ (∑ i, u i ^ 2) / (meanSquare n x + eps) := by
  set r2 := meanSquare n x + eps with hr2
  have hr0 : 0 ≤ r2 := add_nonneg (meanSquare_nonneg n x) heps
  rcases hr0.lt_or_eq with hr | hr
  swap
  · have hz : ∀ i, rmsnormVjp eps u x i = 0 := fun i => by
      rw [rmsnormVjp_apply, ← hr2, ← hr]
      simp
    simp [hz, ← hr]
  set r := Real.sqrt r2 with hrdef
  have hrpos : 0 < r := Real.sqrt_pos.2 hr
  have hrr : r ^ 2 = r2 := Real.sq_sqrt hr.le
  set U := ∑ j, u j * x j with hU
  set X := ∑ j, x j ^ 2 with hX
  set A := 1 / r
  set B := U / (n * r ^ 3)
  have hδ : ∀ i, rmsnormVjp eps u x i = A * u i - B * x i := by
    intro i
    rw [rmsnormVjp_apply]
    simp only [A, B, ← hr2, ← hrdef, ← hU]
    ring
  have hsum : ∑ i, rmsnormVjp eps u x i ^ 2 = A ^ 2 * ∑ i, u i ^ 2 - 2 * A * B * U + B ^ 2 * X := by
    simp only [hδ, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, hU, hX]
    congr 1
    · congr 1
      · exact Finset.sum_congr rfl fun c _ => by ring
      · exact Finset.sum_congr rfl fun c _ => by ring
    · exact Finset.sum_congr rfl fun c _ => by ring
  have hA : A ^ 2 = 1 / r2 := by simp only [A]; rw [div_pow, one_pow, hrr]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hXle : X ≤ n * r ^ 2 := by
    have hms : meanSquare n x ≤ r2 := by linarith
    rw [meanSquare_eq, div_le_iff₀ hnR] at hms
    rw [hrr]
    linarith
  have hBB : B ^ 2 * (n * r ^ 2) = A * B * U := by
    simp only [A, B]
    field_simp
  have hABU : 0 ≤ A * B * U := by
    rw [← hBB]
    positivity
  have h1 : B ^ 2 * X ≤ A * B * U := hBB ▸ mul_le_mul_of_nonneg_left hXle (sq_nonneg B)
  rw [hsum, div_eq_mul_one_div _ r2, ← hA]
  nlinarith

/-- The contract backward of a softmax backward row is linear in the cotangent's noise, with `queryMatrix` of the
    keys themselves. -/
theorem contractBack_lin {d T : ℕ} (sigma f : ℝ) (t : Fin T) (z : Fin T → ℝ) (kh : Fin T → Fin d → ℝ)
    (g : Fin T → ℝ) (c : Fin d) :
    Ops.contractBackA f (fun _ : Fin 1 => causalSoftmaxBackRow t z fun j => sigma * g j) kh 0 c
      = ∑ l, queryMatrix sigma f t z kh c l * g l := by
  have := causalSoftmaxBackRow_adjoint t z (fun j => sigma * g j) (fun j => kh j c)
  simp only [Ops.contractBackA, sumFin_eq_sum, queryMatrix]
  calc ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * f * kh j c
      = f * ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * kh j c := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = f * ∑ j, (sigma * g j) * causalSoftmaxBackRow t z (fun j => kh j c) j := by rw [this]
    _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring

/-- Σ_cl (`queryMatrix` of the normalised keys)^2 <= sigma^2 f^2 T d γ^2 (softmax weights at most 1). -/
theorem queryMatrix_sq_le {d K : ℕ} (sigma f eps γ : ℝ) (heps : 0 ≤ eps) (z : Fin (K + 1) → ℝ)
    (k : Fin (K + 1) → Fin d → ℝ) :
    ∑ c, ∑ l, queryMatrix sigma f (Fin.last K) z (fun j => Ops.rmsnormGain eps (fun _ => γ) (k j)) c l ^ 2
      ≤ sigma ^ 2 * f ^ 2 * ((K + 1 : ℕ) * (d * γ ^ 2)) := by
  have hle1 : ∀ l, l ≤ Fin.last K → causalSoftmaxRow (Fin.last K) z l ≤ 1 := fun l _ => by
    have h := Finset.single_le_sum (f := causalSoftmaxRow (Fin.last K) z)
      (fun j _ => causalSoftmaxRow_nonneg _ z j) (Finset.mem_univ l)
    rwa [causalSoftmaxRow_sum] at h
  have hc : ∀ c, ∑ l, queryMatrix sigma f (Fin.last K) z (fun j => Ops.rmsnormGain eps (fun _ => γ) (k j)) c l ^ 2
      ≤ sigma ^ 2 * f ^ 2 * ∑ l, Ops.rmsnormGain eps (fun _ => γ) (k l) c ^ 2 := by
    intro c
    have h := causalSoftmaxBackRow_sq_le (Fin.last K) z (fun j => Ops.rmsnormGain eps (fun _ => γ) (k j) c) 1 hle1
    simp only [Fin.le_last, ite_true, one_pow, one_mul] at h
    simp only [queryMatrix, mul_pow, ← Finset.mul_sum]
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_left h (by positivity)
  calc _ ≤ ∑ c, sigma ^ 2 * f ^ 2 * ∑ l, Ops.rmsnormGain eps (fun _ => γ) (k l) c ^ 2 := Finset.sum_le_sum fun c _ => hc c
    _ = sigma ^ 2 * f ^ 2 * ∑ l, ∑ c, Ops.rmsnormGain eps (fun _ => γ) (k l) c ^ 2 := by
        rw [← Finset.mul_sum, Finset.sum_comm]
    _ ≤ sigma ^ 2 * f ^ 2 * ∑ _l : Fin (K + 1), (d * γ ^ 2) := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l _ => ?_) (by positivity)
        rcases Nat.eq_zero_or_pos d with hd | hd
        · subst hd
          simp
        have h3 := meanSquare_rmsnormGain_le d eps γ heps (k l)
        rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hd : (0 : ℝ) < d)] at h3
        linarith
    _ = _ := by simp

/-- E[1 / |q|^2] <= 1 / (v (d - 2)) for q ~ N(0, v I_d), d >= 3 (1/s = ∫ exp(-ts) dt, the Gaussian Laplace
    transform (1 + 2tv)^(-1/2) per coordinate, and ∫ (1 + 2tv)^(-d/2) dt = 1/(v (d - 2))). -/
theorem lintegral_inv_sumSq {d : ℕ} (hd : 3 ≤ d) (v : NNReal) (hv : 0 < v) :
    ∫⁻ q, ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)
      ≤ ENNReal.ofReal (1 / (v * (d - 2))) := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  have hvR : (0 : ℝ) < v := hv
  have hdR : (3 : ℝ) ≤ d := by exact_mod_cast hd
  -- 1 / s as a Laplace integral
  have hlap : ∀ s : ℝ, 0 < s → ENNReal.ofReal (1 / s) = ∫⁻ t in Set.Ioi 0, ENNReal.ofReal (Real.exp (-s * t)) := by
    intro s hs
    rw [← ofReal_integral_eq_lintegral_ofReal (integrableOn_exp_mul_Ioi (by linarith) 0)
      (ae_of_all _ fun t => (Real.exp_pos _).le), integral_exp_mul_Ioi (by linarith) 0]
    congr 1
    simp only [mul_zero, Real.exp_zero]
    field_simp
  -- the Gaussian Laplace transform of x^2
  have hcoord : ∀ t : ℝ, 0 ≤ t → ∫ x, Real.exp (-t * x ^ 2) ∂(gaussianReal 0 v) = Real.sqrt (1 / (1 + 2 * v * t)) := by
    intro t ht
    rw [integral_gaussianReal_eq_integral_smul (ne_of_gt hv)]
    simp only [gaussianPDFReal, sub_zero, smul_eq_mul]
    have : ∀ x : ℝ, (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.exp (-x ^ 2 / (2 * v)) * Real.exp (-t * x ^ 2)
        = (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.exp (-(1 / (2 * v) + t) * x ^ 2) := fun x => by
      rw [mul_assoc, ← Real.exp_add]
      congr 2
      ring
    simp_rw [this]
    rw [integral_const_mul, integral_gaussian]
    have hb : 0 < 1 / (2 * (v : ℝ)) + t := by positivity
    rw [← Real.sqrt_inv, ← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
  have hprod : ∀ t : ℝ, 0 ≤ t →
      ∫⁻ q, ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t)) ∂μ = ENNReal.ofReal (Real.sqrt (1 / (1 + 2 * v * t)) ^ d) := by
    intro t ht
    have hfac : ∀ q : Fin d → ℝ, Real.exp (-(∑ c, q c ^ 2) * t) = ∏ c, Real.exp (-t * q c ^ 2) := fun q => by
      rw [← Real.exp_sum]
      congr 1
      rw [neg_mul, Finset.sum_mul, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun c _ => by ring
    simp_rw [hfac]
    have hint : Integrable (fun q : Fin d → ℝ => ∏ c, Real.exp (-t * q c ^ 2)) μ :=
      Integrable.fintype_prod (f := fun _ x => Real.exp (-t * x ^ 2)) fun c =>
        Integrable.of_bound (by fun_prop) 1 (ae_of_all _ fun x => by
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
          nlinarith [sq_nonneg x])
    rw [← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ fun q =>
      Finset.prod_nonneg fun c _ => (Real.exp_pos _).le)]
    congr 1
    rw [integral_fintype_prod_eq_prod (f := fun _ x => Real.exp (-t * x ^ 2))]
    simp_rw [hcoord t ht]
    simp
  -- the t-integral, by its antiderivative
  set a : ℝ := -((d : ℝ) / 2)
  have ha : a < -1 := by simp only [a]; linarith
  set F : ℝ → ℝ := fun t => (1 + 2 * v * t) ^ (a + 1) / (2 * v * (a + 1))
  have hpow : ∀ t : ℝ, 0 ≤ t → Real.sqrt (1 / (1 + 2 * v * t)) ^ d = (1 + 2 * v * t) ^ a := by
    intro t ht
    have hpos : 0 < 1 + 2 * (v : ℝ) * t := by positivity
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity), one_div,
      Real.inv_rpow hpos.le, ← Real.rpow_neg hpos.le]
    congr 1
    simp only [a]
    ring
  have hderiv : ∀ t ∈ Set.Ici (0 : ℝ), HasDerivAt F ((1 + 2 * v * t) ^ a) t := by
    intro t ht
    have hpos : 0 < 1 + 2 * (v : ℝ) * t := by
      have : (0 : ℝ) ≤ t := ht
      positivity
    have h1 : HasDerivAt (fun t : ℝ => 1 + 2 * v * t) (2 * v) t := by
      simpa using ((hasDerivAt_id t).const_mul (2 * (v : ℝ))).const_add 1
    have h2 := (h1.rpow_const (p := a + 1) (Or.inl hpos.ne')).div_const (2 * v * (a + 1))
    convert h2 using 1
    have : (a + 1) ≠ 0 := by linarith
    field_simp
    rw [show a + 1 - 1 = a by ring]
  have hlim : Filter.Tendsto F Filter.atTop (nhds 0) := by
    have h1 : Filter.Tendsto (fun t : ℝ => 1 + 2 * v * t) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_add_const_left _ 1 (Filter.Tendsto.const_mul_atTop (by positivity) Filter.tendsto_id)
    have h2 := (tendsto_rpow_neg_atTop (y := -(a + 1)) (by linarith)).comp h1
    simp only [neg_neg] at h2
    simpa [F] using h2.div_const (2 * v * (a + 1))
  have hnonneg : ∀ t ∈ Set.Ioi (0 : ℝ), 0 ≤ (1 + 2 * (v : ℝ) * t) ^ a := fun t ht => by
    have : (0 : ℝ) < t := ht
    positivity
  have hint := integrableOn_Ioi_deriv_of_nonneg' hderiv hnonneg hlim
  have hval := integral_Ioi_of_hasDerivAt_of_tendsto' hderiv hint hlim
  have hF0 : F 0 = -(1 / (v * (d - 2))) := by
    simp only [F, a, mul_zero, add_zero, Real.one_rpow]
    have : (d : ℝ) - 2 ≠ 0 := by linarith
    have : (2 : ℝ) - d ≠ 0 := by linarith
    field_simp
    rw [div_eq_iff (by linarith : -(d : ℝ) + 2 ≠ 0)]
    ring
  -- assemble
  have hae : ∀ᵐ z ∂μ, z ≠ 0 := ae_ne_zero_gaussian (by omega) v hv
  have hmeas : AEMeasurable (Function.uncurry fun (q : Fin d → ℝ) (t : ℝ) =>
      ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t))) (μ.prod (volume.restrict (Set.Ioi 0))) := by
    refine (ENNReal.measurable_ofReal.comp ?_).aemeasurable
    exact Real.measurable_exp.comp ((Finset.measurable_sum _ fun c _ =>
      ((measurable_pi_apply c).comp measurable_fst).pow_const 2).neg.mul measurable_snd)
  calc ∫⁻ q, ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂μ
      = ∫⁻ q, (∫⁻ t in Set.Ioi 0, ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t))) ∂μ := by
        exact lintegral_congr_ae (hae.mono fun q hq => hlap _ (sum_sq_pos hq))
    _ = ∫⁻ t in Set.Ioi 0, ∫⁻ q, ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t)) ∂μ :=
        lintegral_lintegral_swap hmeas
    _ = ∫⁻ t in Set.Ioi 0, ENNReal.ofReal ((1 + 2 * v * t) ^ a) := by
        refine setLIntegral_congr_fun measurableSet_Ioi fun t ht => ?_
        have ht0 : (0 : ℝ) ≤ t := le_of_lt ht
        rw [hprod t ht0, hpow t ht0]
    _ = ENNReal.ofReal (∫ t in Set.Ioi 0, (1 + 2 * v * t) ^ a) :=
        (ofReal_integral_eq_lintegral_ofReal hint (ae_restrict_of_forall_mem measurableSet_Ioi hnonneg)).symm
    _ ≤ ENNReal.ofReal (1 / (v * (d - 2))) := le_of_eq (by rw [hval, hF0]; ring_nf)

/-- `attention_query_backward_energy_upper` (lintegral form). -/
theorem query_backward_energy_upper {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K d : ℕ) (vq vk : NNReal) (eps f sigma γq γk : ℝ) (g : Fin (K + 1) → Ω → ℝ)
    (hg : AdamPositions.StdNoise g) (hd : 3 ≤ d) (hvq : 0 < vq) (heps : 0 ≤ eps) :
    ∫⁻ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c ^ 2)
        ∂((Measure.pi fun _ : Fin d => gaussianReal 0 vq).prod ((keyLaw d (K + 1) vk).prod volume))
      ≤ ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * (((K + 1 : ℕ) : ℝ) * (d * γk ^ 2)) * d / (vq * (d - 2))) := by
  set μQ := Measure.pi fun _ : Fin d => gaussianReal 0 vq
  set μK := keyLaw d (K + 1) vk
  set C1 := sigma ^ 2 * f ^ 2 * (((K + 1 : ℕ) : ℝ) * (d * γk ^ 2))
  have hC1 : 0 ≤ C1 := by positivity
  have hd0 : 0 < d := by omega
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd0
  set Q := fun (q : Fin d → ℝ) (k : Fin (K + 1) → Fin d → ℝ) =>
    queryMatrix sigma f (Fin.last K) (scores eps f γq γk q k) (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j))
  set H := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
    ENNReal.ofReal (γq ^ 2 / (meanSquare d w.1 + eps) * ∑ c, (∑ l, Q w.1 w.2.1 c l * g l w.2.2) ^ 2)
  have hpt : ∀ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c ^ 2) ≤ H w := by
    intro w
    refine ENNReal.ofReal_le_ofReal ?_
    refine (rmsnormVjp_sq_le eps heps _ w.1).trans (le_of_eq ?_)
    simp only [contractBack_lin, mul_pow, ← Finset.sum_mul, Q]
    ring
  have hinner : ∀ q k, ∫⁻ ω, H (q, (k, ω)) ≤ ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * C1) := by
    intro q k
    have hc0 : 0 ≤ γq ^ 2 / (meanSquare d q + eps) :=
      div_nonneg (sq_nonneg _) (add_nonneg (meanSquare_nonneg d q) heps)
    simp only [H]
    rw [lintegral_sq_lin hg (Q q k) _ hc0]
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left
      (queryMatrix_sq_le sigma f eps γk heps (scores eps f γq γk q k) k) hc0)
  have hae : ∀ᵐ z ∂μQ, z ≠ 0 := ae_ne_zero_gaussian hd0 vq hvq
  have hmeasInv : Measurable fun q : Fin d → ℝ => ENNReal.ofReal (1 / ∑ c, q c ^ 2) :=
    ENNReal.measurable_ofReal.comp (measurable_const.div (Finset.measurable_sum _ fun c _ =>
      (measurable_pi_apply c).pow_const 2))
  calc _ ≤ ∫⁻ w, H w ∂(μQ.prod (μK.prod volume)) := lintegral_mono hpt
    _ ≤ ∫⁻ q, ∫⁻ p, H (q, p) ∂(μK.prod volume) ∂μQ := lintegral_prod_le _
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, H (q, (k, ω)) ∂volume ∂μK ∂μQ :=
        lintegral_mono fun q => lintegral_prod_le (fun p => H (q, p))
    _ ≤ ∫⁻ q, ∫⁻ _k, ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * C1) ∂μK ∂μQ :=
        lintegral_mono fun q => lintegral_mono fun k => hinner q k
    _ = ∫⁻ q, ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * C1) ∂μQ := by
        simp [μK, keyLaw]
    _ ≤ ∫⁻ q, ENNReal.ofReal (γq ^ 2 * C1 * d) * ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂μQ := by
        refine lintegral_mono_ae (hae.mono fun q hq => ?_)
        have hpos : 0 < ∑ i, q i ^ 2 := sum_sq_pos hq
        rw [← ENNReal.ofReal_mul (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have hms : meanSquare d q = (∑ i, q i ^ 2) / d := meanSquare_eq d q
        have hms0 : 0 < meanSquare d q := by rw [hms]; positivity
        calc γq ^ 2 / (meanSquare d q + eps) * C1 ≤ γq ^ 2 / meanSquare d q * C1 :=
              mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left (sq_nonneg _) hms0 (by linarith)) hC1
          _ = γq ^ 2 * C1 * d * (1 / ∑ c, q c ^ 2) := by
              rw [hms]
              field_simp
    _ = ENNReal.ofReal (γq ^ 2 * C1 * d) * ∫⁻ q, ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂μQ :=
        lintegral_const_mul _ hmeasInv
    _ ≤ ENNReal.ofReal (γq ^ 2 * C1 * d) * ENNReal.ofReal (1 / (vq * (d - 2))) := by
        gcongr
        exact lintegral_inv_sumSq hd vq hvq
    _ = _ := by
        rw [← ENNReal.ofReal_mul (by positivity)]
        congr 1
        simp only [C1]
        ring

end TensorEngine.AttnQuery
