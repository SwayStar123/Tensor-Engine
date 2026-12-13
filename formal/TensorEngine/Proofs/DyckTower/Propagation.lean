import TensorEngine.Proofs.DyckTower.Chain

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate

namespace Forest

variable {n m : ℕ}

private lemma closePower (x : Row n) (f y : Row m) (w : Row n) :
    ip (close x f y w) (close x f y w) ≤
      ((ratioN m n * ip f y)^2 + ip y y * ip w w) * ip x x := by
  let a := ratioN m n * ip f y
  let b := √(ip x x * ip y y)
  let v := perp x w
  have he : b^2 = ip x x * ip y y := sq_sqrt (mul_nonneg (ip_self_nonneg x) (ip_self_nonneg y))
  have hz : ip v x = 0 := perp_zero .. 
  change ip (fun i => (a • x) i + (b • v) i) (fun i => (a • x) i + (b • v) i) ≤ _
  rw [ip_add_left, ip_add_right, ip_add_right]
  simp only [ip_smul_left, ip_smul_right, ip_comm x v, hz, mul_zero, add_zero, zero_add]
  rw [← mul_assoc b, ← sq, he]
  refine (add_le_add le_rfl (mul_le_mul_of_nonneg_left (perp_le x w)
    (mul_nonneg (ip_self_nonneg x) (ip_self_nonneg y)))).trans_eq (by
      unfold a
      ring)

private lemma closeGain (e x : Row n) (f y : Row m) (w : Row n) :
    √(n:ℝ) * |ip e (close x f y w)| ≤
      |ratioN m n * ip f y| * (√(n:ℝ) * |ip e x|) +
      √(ip x x * ip y y) * (√(n:ℝ) * |ip (perp x e) w|) := by
  let a := ratioN m n * ip f y
  let b := √(ip x x * ip y y)
  change √(n:ℝ) * |ip e (fun i => (a • x) i + (b • perp x w) i)| ≤ _
  rw [ip_add_right, ip_smul_right, ip_smul_right, ← perp_swap]
  apply (mul_le_mul_of_nonneg_left (abs_add_le ..) (sqrt_nonneg _)).trans_eq
  have hb : 0 ≤ b := sqrt_nonneg _
  rw [abs_mul a, abs_mul b, abs_of_nonneg hb]
  unfold a b
  ring

/-- Bounded fluctuations in normalized angle and one-sided energy. -/
def Good (t B M Q : ℝ) (z : Row n × Row n) :=
  ip z.1 z.1 ≤ t ∧ ip z.2 z.2 ≤ t * Q ∧
  √(n:ℝ) * |ip z.1 z.2| ≤ √(n:ℝ) * (t * M) + B

lemma goodMeas (t B M Q : ℝ) : MeasurableSet {z : Row n × Row n | Good t B M Q z} := by
  exact (measurableSet_le (measurable_ip measurable_fst measurable_fst) measurable_const).inter
    ((measurableSet_le (measurable_ip measurable_snd measurable_snd) measurable_const).inter
      (measurableSet_le ((measurable_ip measurable_fst measurable_snd).abs.const_mul _) measurable_const))

variable {t R L B D α M H Q S : ℝ}

private lemma transfer (hn : 0 < n) (hB : 0 ≤ B) (ht : 1 < t) (hM : 0 ≤ M) (hR : M ≤ R)
    (hsize : B ≤ √(n:ℝ)) (hsmall : B * (2*t*R+1) ≤ √(n:ℝ) * (t-1))
    {a : ℝ} (ha : √(n:ℝ) * |a| ≤ √(n:ℝ) * (t*M) + B) :
    |a| ≤ t*R+1 ∧ a^2 ≤ t^2*M^2 + (t-1) := by
  have h₀ : 0 ≤ t := by linarith
  have hu : |a| ≤ t*R+1 := by
    apply le_of_mul_le_mul_left _ (sqrt_pos.mpr (Nat.cast_pos.mpr hn))
    rw [mul_add, mul_one]
    exact ha.trans (add_le_add (by gcongr) hsize)
  refine ⟨hu, ?_⟩
  apply le_of_mul_le_mul_left _ (sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have e : √(n:ℝ) * (|a| - t*M) * (|a| + t*M) ≤ √(n:ℝ) * (t-1) :=
    (mul_le_mul (by linarith : √(n:ℝ) * (|a| - t*M) ≤ B)
      (by nlinarith : |a| + t*M ≤ 2*t*R+1) (by positivity) hB).trans hsmall
  rw [← sq_abs a]
  linarith

private lemma energyStep (ht : 1 < t) (ha : t^4 ≤ α)
    (hQ : 1 ≤ Q) (hS : 1 ≤ S) {a X Y W : ℝ}
    (hx : 0 ≤ X) (hy : 0 ≤ Y) (hw : 0 ≤ W)
    (hx' : X ≤ t*S) (hy' : Y ≤ t*Q) (hw' : W ≤ t)
    (hd : a^2 ≤ t^2*M^2 + (t-1)) :
    (a^2 + Y*W)*X ≤ α*((M^2+Q)*S) := by
  have ht' : 0 < t := by linarith
  have h : t-1 ≤ (t^3-t^2)*Q := by
    apply le_trans _ (le_mul_of_one_le_right (by nlinarith [sq_nonneg t] : 0 ≤ t^3-t^2) hQ)
    nlinarith [mul_nonneg (sub_nonneg.mpr ht.le) (sub_nonneg.mpr (one_le_pow₀ ht.le (n := 2)))]
  have he : Y*W ≤ t*Q*t := mul_le_mul hy' hw' hw (hy.trans hy')
  calc
    _ ≤ t^3*(M^2+Q)*(t*S) := mul_le_mul
      (by linarith [mul_nonneg (by nlinarith : 0 ≤ t^3-t^2) (sq_nonneg M)]) hx' hx
        (mul_nonneg (by positivity) (add_nonneg (sq_nonneg M) (by linarith)))
    _ = t^4*((M^2+Q)*S) := by ring
    _ ≤ _ := by gcongr

lemma propagate (hn : 0 < n) (ht : 1 < t) (ha : t^4 ≤ α)
    (hB : 0 ≤ B) (hD : 0 ≤ D)
    (hQ : 1 ≤ Q) (hS : 1 ≤ S) (hQ' : Q ≤ B) (hS' : S ≤ D)
    (hH : 0 ≤ H) (hH' : H ≤ D) (hM : 0 ≤ M) (hR : ratioN m n * M ≤ R)
    (hsize : B ≤ √(n:ℝ)) (hsmall : B * (2*t*R+1) ≤ √(n:ℝ) * (t-1))
    {x : Row n × Row n} {y : Row m × Row m} {w : Row n}
    (hx : Good t D H S x) (hy : Good t B M Q y)
    (hw : ip w w ≤ t ∧ √(n:ℝ) * |ip (perp x.2 x.1) w| ≤ L) :
    Good α ((t*R+1)*D + B*(t*D) + √(t*D*(t*B))*L) (ratioN m n * M * H)
      (((ratioN m n * M)^2 + Q)*S) (x.1, close x.2 y.1 y.2 w) := by
  let G := ratioN m n * M
  let a := ratioN m n * ip y.1 y.2
  have ht' : 0 ≤ t := by linarith
  have hρ : 0 ≤ ratioN m n := sqrt_nonneg _
  have hg : 0 ≤ G := mul_nonneg hρ hM
  have he : √(n:ℝ) * ratioN m n = √(m:ℝ) := by
    rw [ratioN, sqrt_div (Nat.cast_nonneg _), mul_div_cancel₀ _ (by positivity)]
  have hd : √(n:ℝ) * |a| ≤ √(n:ℝ) * (t*G) + B := by
    unfold a G
    rw [abs_mul, abs_of_nonneg hρ, ← mul_assoc, he, mul_left_comm t, ← mul_assoc, he]
    exact hy.2.2
  obtain ⟨hu,hv⟩ := transfer hn hB ht hg hR hsize hsmall hd
  refine ⟨hx.1.trans ((le_self_pow₀ ht.le (by decide : 4 ≠ 0)).trans ha), ?_, ?_⟩
  · exact (closePower ..).trans (energyStep ht ha hQ hS (ip_self_nonneg _) (ip_self_nonneg _)
      (ip_self_nonneg _) hx.2.1 hy.2.1 hw.1 hv)
  apply (closeGain ..).trans
  rw [← add_assoc]
  refine add_le_add ?_ (mul_le_mul (sqrt_le_sqrt (mul_le_mul
    (hx.2.1.trans (by gcongr : t*S ≤ t*D)) (hy.2.1.trans (by gcongr : t*Q ≤ t*B))
    (ip_self_nonneg _) (by positivity))) hw.2 (by positivity) (by positivity))
  · change |a| * _ ≤ _
    have h₁ := mul_le_mul_of_nonneg_left hx.2.2 (abs_nonneg a)
    have h₂ := mul_le_mul_of_nonneg_right hd (mul_nonneg ht' hH)
    have h₃ : t^2 ≤ α := (pow_le_pow_right₀ ht.le (by decide : 2 ≤ 4)).trans ha
    refine le_trans h₁ (le_trans (b := √(n:ℝ) * (α*(G*H)) + ((t*R+1)*D + B*(t*D))) ?_ le_rfl)
    linarith [mul_le_mul_of_nonneg_right hu hD, mul_le_mul_of_nonneg_left hH' (mul_nonneg hB ht'),
      mul_le_mul_of_nonneg_right h₃ (show 0 ≤ √(n:ℝ)*G*H by positivity)]

end Forest

end TensorEngine.BorelFeedback.VarDim.Tower
