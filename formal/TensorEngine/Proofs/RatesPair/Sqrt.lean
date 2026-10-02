/- Perturbation of the symmetric positive semi-definite square root in the Frobenius norm, with only the LIMIT
   S in the denominator (S ≥ lam I, lam > 0), for ANY positive semi-definite G:
   * `rt_perturb_lin`: ‖√G − √S‖²_F ≤ ‖G − S‖²_F / lam  (Sylvester equation √G X + X √S = G − S, X = √G − √S, and
     √S ≥ √lam I by monotonicity of the square root);
   * `rt_perturb_sqrt`: ‖√G − √S‖²_F ≤ cStar ‖G − S‖_F  (the global growth ‖√G − √S‖²_F ≤ 2 (tr G + tr S)
     combined with the previous bound in two regimes). -/
import TensorEngine.Proofs.RatesPair.Row

open MeasureTheory ProbabilityTheory Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

variable {K : ℕ}

/-! ### Frobenius inner product -/

/-- The Frobenius inner product Σ_ab A_ab B_ab. -/
def ip (A B : Mat K) : ℝ := ∑ a, ∑ b, A a b * B a b

lemma fro2_eq_ip (A : Mat K) : fro2 A = ip A A := by
  simp only [fro2, ip, sq]

lemma fro2_nonneg (A : Mat K) : 0 ≤ fro2 A := by
  unfold fro2
  positivity

lemma ip_sq_le (A B : Mat K) : ip A B ^ 2 ≤ fro2 A * fro2 B := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K × Fin K))
    (fun p => A p.1 p.2) (fun p => B p.1 p.2)
  simp only [ip, fro2, Fintype.sum_prod_type] at h ⊢
  exact h

lemma trace_transpose_mul (A B : Mat K) : Matrix.trace (A.transpose * B) = ip A B := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, ip]
  rw [Finset.sum_comm]

/-! ### √S ≥ √lam I -/

lemma quad_sub_smul_one (S : Mat K) (c : ℝ) (v : Fin K → ℝ) :
    quad (S - c • (1 : Mat K)) v = quad S v - c * ∑ a, v a ^ 2 := by
  simp only [quad, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, sub_mul, mul_sub,
    Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero, ite_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, if_true, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun a _ => ?_
  ring

lemma symm_of_psd {S : Mat K} (hS : S.PosSemidef) (a b : Fin K) : S a b = S b a := by
  have h := hS.isHermitian.apply a b
  simpa using h.symm

/-- **√S ≥ √lam I** when S ≥ lam I (S positive semi-definite). Proof: every eigenvector v (|v| = 1) of
    Q = √S − √lam I is an eigenvector of √S with eigenvalue μ = λ + √lam; μ ≥ 0 (√S is positive semi-definite)
    and μ² = vᵀ S v ≥ lam, hence μ ≥ √lam, i.e. λ ≥ 0. -/
lemma smul_one_le_rt {S : Mat K} (hS : S.PosSemidef) {lam : ℝ} (hlam : 0 < lam)
    (hq : ∀ v, lam * ∑ a, v a ^ 2 ≤ quad S v) :
    (CFC.sqrt S - Real.sqrt lam • (1 : Mat K)).PosSemidef := by
  have ht0 : 0 < Real.sqrt lam := Real.sqrt_pos.mpr hlam
  have ht2 : Real.sqrt lam * Real.sqrt lam = lam := Real.mul_self_sqrt hlam.le
  have hRpsd : (CFC.sqrt S).PosSemidef := rt_psd S
  have hRR : CFC.sqrt S * CFC.sqrt S = S := rt_mul_self hS
  have hQh : (CFC.sqrt S - Real.sqrt lam • (1 : Mat K)).IsHermitian := by
    unfold Matrix.IsHermitian
    ext a b
    simp only [Matrix.conjTranspose_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply,
      star_trivial, smul_eq_mul]
    rw [rt_symm S a b]
    by_cases h : a = b
    · subst h
      rfl
    · simp [h, Ne.symm h]
  refine (hQh.posSemidef_iff_eigenvalues_nonneg).mpr fun i => ?_
  have hQv : (CFC.sqrt S - Real.sqrt lam • (1 : Mat K)) *ᵥ ⇑(hQh.eigenvectorBasis i)
      = hQh.eigenvalues i • ⇑(hQh.eigenvectorBasis i) := by
    simpa using hQh.mulVec_eigenvectorBasis i
  set v : Fin K → ℝ := ⇑(hQh.eigenvectorBasis i) with hv
  obtain ⟨μ, hμ⟩ : ∃ μ : ℝ, μ = hQh.eigenvalues i + Real.sqrt lam := ⟨_, rfl⟩
  have hsum : ∑ a, v a ^ 2 = 1 := by
    have h1 := (hQh.eigenvectorBasis).norm_eq_one i
    have h2 : ‖hQh.eigenvectorBasis i‖ ^ 2 = ∑ a, (hQh.eigenvectorBasis i a) ^ 2 :=
      EuclideanSpace.real_norm_sq_eq _
    rw [h1, one_pow] at h2
    simpa [hv] using h2.symm
  have hvv : v ⬝ᵥ v = 1 := by
    simpa [dotProduct, sq] using hsum
  have hRv : CFC.sqrt S *ᵥ v = μ • v := by
    have h2 : (CFC.sqrt S - Real.sqrt lam • (1 : Mat K)) *ᵥ v = CFC.sqrt S *ᵥ v - Real.sqrt lam • v := by
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
    rw [h2] at hQv
    have : CFC.sqrt S *ᵥ v = hQh.eigenvalues i • v + Real.sqrt lam • v := by
      rw [← hQv]
      abel
    rw [this, hμ, add_smul]
  have hSv : S *ᵥ v = (μ * μ) • v := by
    rw [← hRR, ← Matrix.mulVec_mulVec, hRv, Matrix.mulVec_smul, hRv, smul_smul]
  have hquad : quad S v = μ * μ := by
    have : quad S v = v ⬝ᵥ (S *ᵥ v) := by
      simp [quad, dotProduct, Matrix.mulVec]
    rw [this, hSv, dotProduct_smul, hvv, smul_eq_mul, mul_one]
  have hμ0 : 0 ≤ μ := by
    have := hRpsd.dotProduct_mulVec_nonneg v
    rw [hRv, star_trivial, dotProduct_smul, hvv, smul_eq_mul, mul_one] at this
    exact this
  have hμ2 : lam ≤ μ * μ := by
    have := hq v
    rw [hquad, hsum, mul_one] at this
    exact this
  have hμt : Real.sqrt lam ≤ μ := by
    by_contra hlt
    push Not at hlt
    have := mul_self_lt_mul_self hμ0 hlt
    linarith
  have hfin : (0 : ℝ) ≤ hQh.eigenvalues i := by linarith
  exact hfin

/-! ### The Sylvester argument -/

lemma trace_nonneg_of_psd {M : Mat K} (h : M.PosSemidef) : 0 ≤ Matrix.trace M := h.trace_nonneg

lemma transpose_rt_sub (G S : Mat K) : (CFC.sqrt G - CFC.sqrt S).transpose = CFC.sqrt G - CFC.sqrt S := by
  ext a b
  simp only [Matrix.transpose_apply, Matrix.sub_apply]
  rw [rt_symm G a b, rt_symm S a b]

theorem rt_perturb_lin {S G : Mat K} (hS : S.PosSemidef) (hG : G.PosSemidef) {lam : ℝ} (hlam : 0 < lam)
    (hq : ∀ v, lam * ∑ a, v a ^ 2 ≤ quad S v) :
    fro2 (CFC.sqrt G - CFC.sqrt S) ≤ fro2 (G - S) / lam := by
  set RG := CFC.sqrt G with hRG
  set RS := CFC.sqrt S with hRS
  set X := RG - RS with hX
  set t := Real.sqrt lam with ht
  have ht0 : 0 < t := Real.sqrt_pos.mpr hlam
  have hXT : X.transpose = X := transpose_rt_sub G S
  have syl : RG * X + X * RS = G - S := by
    have e1 := rt_mul_self hG
    have e2 := rt_mul_self hS
    simp only [hX, mul_sub, sub_mul]
    rw [hRG, hRS, e1, e2]
    abel
  -- the two traces
  have t1 : 0 ≤ Matrix.trace (X.transpose * RG * X) := by
    have := (rt_psd G).conjTranspose_mul_mul_same X
    rw [Matrix.conjTranspose_eq_transpose_of_trivial] at this
    exact this.trace_nonneg
  have t2 : 0 ≤ Matrix.trace (X.transpose * (RS - t • (1 : Mat K)) * X) := by
    have := (smul_one_le_rt hS hlam hq).conjTranspose_mul_mul_same X
    rw [Matrix.conjTranspose_eq_transpose_of_trivial] at this
    exact this.trace_nonneg
  have e3 : Matrix.trace (X.transpose * (RS - t • (1 : Mat K)) * X)
      = Matrix.trace (X.transpose * RS * X) - t * Matrix.trace (X.transpose * X) := by
    simp only [mul_sub, sub_mul, Matrix.trace_sub, mul_smul_comm, smul_mul_assoc, mul_one,
      Matrix.trace_smul, smul_eq_mul]
  have e4 : Matrix.trace (X.transpose * (RG * X + X * RS))
      = Matrix.trace (X.transpose * RG * X) + Matrix.trace (X.transpose * RS * X) := by
    rw [mul_add, Matrix.trace_add, ← mul_assoc, ← mul_assoc, hXT]
    congr 1
    -- tr(X X RS) = tr(X RS X)
    rw [mul_assoc X X RS, Matrix.trace_mul_comm X (X * RS)]
  have e5 : Matrix.trace (X.transpose * (RG * X + X * RS)) = ip X (G - S) := by
    rw [syl, trace_transpose_mul]
  have e6 : Matrix.trace (X.transpose * X) = fro2 X := by
    rw [trace_transpose_mul, fro2_eq_ip]
  have key : t * fro2 X ≤ ip X (G - S) := by
    rw [← e6, ← e5, e4]
    linarith
  -- Cauchy-Schwarz
  have hcs := ip_sq_le X (G - S)
  have hf0 := fro2_nonneg X
  have hg0 := fro2_nonneg (G - S)
  rw [le_div_iff₀ hlam]
  have ht2 : t ^ 2 = lam := Real.sq_sqrt hlam.le
  by_cases hz : fro2 X = 0
  · rw [hz, zero_mul]
    exact fro2_nonneg _
  · have hpos : 0 < fro2 X := lt_of_le_of_ne hf0 (Ne.symm hz)
    -- (t f)² ≤ ip² ≤ f g  ⇒  lam f ≤ g
    have h1 : (t * fro2 X) ^ 2 ≤ ip X (G - S) ^ 2 :=
      pow_le_pow_left₀ (by positivity) key 2
    have h2 : t ^ 2 * fro2 X ^ 2 ≤ fro2 X * fro2 (G - S) := by
      calc t ^ 2 * fro2 X ^ 2 = (t * fro2 X) ^ 2 := by ring
        _ ≤ ip X (G - S) ^ 2 := h1
        _ ≤ _ := hcs
    rw [ht2] at h2
    nlinarith

/-! ### The global growth and the two regimes -/

lemma fro2_rt {G : Mat K} (hG : G.PosSemidef) : fro2 (CFC.sqrt G) = trK G := by
  unfold fro2 trK
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← rt_gram hG a a]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [sq, rt_symm G a c]

lemma fro2_sub_le (A B : Mat K) : fro2 (A - B) ≤ 2 * (fro2 A + fro2 B) := by
  unfold fro2
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun a _ => ?_
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun b _ => ?_
  simp only [Matrix.sub_apply]
  nlinarith [sq_nonneg (A a b + B a b)]

lemma trace_diff_sq_le (A B : Mat K) : (trK A - trK B) ^ 2 ≤ K * fro2 (A - B) := by
  unfold trK fro2
  rw [← Finset.sum_sub_distrib]
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K)) (fun _ => (1 : ℝ))
    (fun a => A a a - B a a)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_one] at h
  refine h.trans ?_
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg K)
  refine Finset.sum_le_sum fun a _ => ?_
  have : (A - B) a a ^ 2 ≤ ∑ b, (A - B) a b ^ 2 :=
    Finset.single_le_sum (f := fun b => (A - B) a b ^ 2) (fun b _ => sq_nonneg _) (Finset.mem_univ a)
  simpa [Matrix.sub_apply] using this

/-- The two-regime scalar lemma: e ≤ δ²/t² and e ≤ s² + Q δ give e ≤ (s/t + Q) δ. -/
lemma two_regimes {e δ t s Q : ℝ} (he : 0 ≤ e) (hδ : 0 ≤ δ) (ht : 0 < t) (hs : 0 ≤ s) (hQ : 0 ≤ Q)
    (h1 : e ≤ δ ^ 2 / t ^ 2) (h2 : e ≤ s ^ 2 + Q * δ) : e ≤ (s / t + Q) * δ := by
  rcases le_or_gt δ (s * t) with h | h
  · calc e ≤ δ ^ 2 / t ^ 2 := h1
      _ = δ * (δ / t ^ 2) := by ring
      _ ≤ δ * (s * t / t ^ 2) := by gcongr
      _ = s / t * δ := by field_simp
      _ ≤ (s / t + Q) * δ := by nlinarith [mul_nonneg hQ hδ]
  · have : s ^ 2 ≤ s / t * δ := by
      have h' : s * t ≤ δ := h.le
      have : s ^ 2 = s / t * (s * t) := by field_simp
      rw [this]
      exact mul_le_mul_of_nonneg_left h' (by positivity)
    nlinarith

theorem rt_perturb_sqrt {S G : Mat K} (hS : S.PosSemidef) (hG : G.PosSemidef) {lam : ℝ} (hlam : 0 < lam)
    (hq : ∀ v, lam * ∑ a, v a ^ 2 ≤ quad S v) :
    fro2 (CFC.sqrt G - CFC.sqrt S) ≤ cStar K (trK S) lam * Real.sqrt (fro2 (G - S)) := by
  set X := CFC.sqrt G - CFC.sqrt S
  set δ := Real.sqrt (fro2 (G - S)) with hδ
  have hδ0 : 0 ≤ δ := Real.sqrt_nonneg _
  have hδ2 : δ ^ 2 = fro2 (G - S) := Real.sq_sqrt (fro2_nonneg _)
  have h1 : fro2 X ≤ δ ^ 2 / (Real.sqrt lam) ^ 2 := by
    rw [hδ2, Real.sq_sqrt hlam.le]
    exact rt_perturb_lin hS hG hlam hq
  -- global bound
  have htS : 0 ≤ trK S := by rw [← fro2_rt hS]; exact fro2_nonneg _
  have htG : trK G ≤ trK S + Real.sqrt K * δ := by
    have h := trace_diff_sq_le G S
    have h' : |trK G - trK S| ≤ Real.sqrt K * δ := by
      rw [← Real.sqrt_sq_eq_abs]
      calc Real.sqrt ((trK G - trK S) ^ 2) ≤ Real.sqrt (K * fro2 (G - S)) := Real.sqrt_le_sqrt h
        _ = Real.sqrt K * δ := by rw [Real.sqrt_mul (Nat.cast_nonneg K), hδ]
    linarith [le_abs_self (trK G - trK S)]
  have h2 : fro2 X ≤ (2 * Real.sqrt (trK S)) ^ 2 + (2 * Real.sqrt K) * δ := by
    have h := fro2_sub_le (CFC.sqrt G) (CFC.sqrt S)
    rw [fro2_rt hG, fro2_rt hS] at h
    have : (2 * Real.sqrt (trK S)) ^ 2 = 4 * trK S := by
      rw [mul_pow, Real.sq_sqrt htS]; ring
    rw [this]
    nlinarith
  have := two_regimes (fro2_nonneg X) hδ0 (Real.sqrt_pos.mpr hlam) (by positivity) (by positivity) h1 h2
  refine this.trans (le_of_eq ?_)
  unfold cStar
  rw [Real.sqrt_div htS lam]
  ring

end TensorEngine.RatesPair
