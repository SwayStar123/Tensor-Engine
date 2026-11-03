/- Stability under summable perturbations of uniformly bounded interval products. -/
import TensorEngine.Proofs.HDepth.ForcedResponse
import TensorEngine.Proofs.DiscreteGronwall

open Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

lemma volterra_gronwall {C : ℝ} (hC : 0 ≤ C) (e a : ℕ → ℝ) (L : ℕ)
    (he : ∀ k, 0 ≤ e k) (ha : ∀ k, 0 ≤ a k)
    (h : ∀ m ≤ L, a m ≤ C + ∑ k ∈ range m, e k * a k) :
    a L ≤ Real.exp (∑ k ∈ range L, e k) * C := by
  let b : ℕ → ℝ := fun m => C + ∑ k ∈ range m, e k * a k
  have hb : ∀ k, 0 ≤ b k := fun k => add_nonneg hC (sum_nonneg fun j _ => mul_nonneg (he j) (ha j))
  have hstep : ∀ k < L, b (k + 1) ≤ (1 + e k) * b k + 0 := by
    intro k hk
    have hk' : a k ≤ b k := h k (by omega)
    have hmul := mul_le_mul_of_nonneg_left hk' (he k)
    dsimp only [b]
    rw [sum_range_succ]
    dsimp only [b] at hmul
    nlinarith
  have hg := Rules.gronwall_discrete b e (fun _ => 0) L he (fun _ => le_rfl) (hb 0) hstep L le_rfl
  exact (h L le_rfl).trans (by simpa [b] using hg)

section Operators

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

lemma phi_shift (F : ℕ → V →L[ℝ] V) (s : ℕ) :
    ∀ m j, j ≤ m → HDepth.phi (fun k => F (s + k)) m j = HDepth.phi F (s + m) (s + j) := by
  intro m
  induction m with
  | zero =>
    intro j hj
    obtain rfl : j = 0 := by omega
    simp [HDepth.phi_self]
  | succ m ih =>
    intro j hj
    by_cases he : j = m + 1
    · subst j
      rw [HDepth.phi_self, HDepth.phi_self]
    · have hjm : j ≤ m := by omega
      rw [HDepth.phi_succ _ hjm, Nat.add_succ, HDepth.phi_succ _ (by omega), ih j hjm]

/-- Duhamel and discrete Gronwall control a perturbed product from bounds on every base interval. -/
theorem norm_phi_perturbation_prefix (F E : ℕ → V →L[ℝ] V) (e : ℕ → ℝ) (L : ℕ)
    {M : ℝ} (hM : 0 ≤ M) (he : ∀ k, 0 ≤ e k)
    (hF : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi F m j‖ ≤ M)
    (hE : ∀ k < L, ‖E k‖ ≤ e k) :
    ‖HDepth.phi (fun k => F k + E k) L 0‖ ≤ M * Real.exp (M * ∑ k ∈ range L, e k) := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro y
  let u : ℕ → V := fun k => HDepth.phi (fun j => F j + E j) k 0 y
  have hu0 : u 0 = y := by simp [u, HDepth.phi]
  have hrec : ∀ k < L, u (k + 1) = F k (u k) + E k (u k) := by
    intro k _
    dsimp only [u]
    rw [HDepth.phi_succ _ (Nat.zero_le k)]
    rfl
  have hunroll := HDepth.unroll F (fun k => E k (u k)) u L hrec
  have hvol : ∀ m ≤ L, ‖u m‖ ≤ M * ‖y‖ + ∑ k ∈ range m, (M * e k) * ‖u k‖ := by
    intro m hm
    rw [hunroll m hm, hu0]
    have hfirst : ‖HDepth.phi F m 0 y‖ ≤ M * ‖y‖ :=
      (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right (hF m hm 0 (by omega)) (norm_nonneg y))
    have hsum : ‖∑ k ∈ range m, HDepth.phi F m (k + 1) (E k (u k))‖
        ≤ ∑ k ∈ range m, (M * e k) * ‖u k‖ := by
      refine (norm_sum_le _ _).trans (sum_le_sum fun k hk => ?_)
      have hk' : k < m := mem_range.mp hk
      calc ‖HDepth.phi F m (k + 1) (E k (u k))‖
          ≤ M * ‖E k (u k)‖ := (ContinuousLinearMap.le_opNorm _ _).trans
            (mul_le_mul_of_nonneg_right (hF m hm (k + 1) (by omega)) (norm_nonneg _))
        _ ≤ M * (e k * ‖u k‖) := mul_le_mul_of_nonneg_left
          ((ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right (hE k (by omega)) (norm_nonneg _))) hM
        _ = _ := by ring
    exact (norm_add_le _ _).trans (add_le_add hfirst hsum)
  have hg := volterra_gronwall (mul_nonneg hM (norm_nonneg y)) (fun k => M * e k) (fun k => ‖u k‖) L
    (fun k => mul_nonneg hM (he k)) (fun k => norm_nonneg _) hvol
  change ‖u L‖ ≤ _
  refine hg.trans_eq ?_
  rw [← mul_sum]
  ring

/-- All intervals remain controlled by the total perturbation budget. -/
theorem norm_phi_perturbation (F E : ℕ → V →L[ℝ] V) (e : ℕ → ℝ) (L : ℕ)
    {M : ℝ} (hM : 0 ≤ M) (he : ∀ k, 0 ≤ e k)
    (hF : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi F m j‖ ≤ M)
    (hE : ∀ k < L, ‖E k‖ ≤ e k) :
    ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi (fun k => F k + E k) m j‖
      ≤ M * Real.exp (M * ∑ k ∈ range L, e k) := by
  intro m hm j hj
  have hshift := norm_phi_perturbation_prefix (fun k => F (j + k)) (fun k => E (j + k))
    (fun k => e (j + k)) (m - j) hM (fun k => he (j + k))
    (fun k hk i hi => by rw [phi_shift F j k i hi]; exact hF (j + k) (by omega) (j + i) (by omega))
    (fun k hk => hE (j + k) (by omega))
  rw [phi_shift (fun k => F k + E k) j _ _ (Nat.zero_le _), Nat.add_zero, Nat.add_sub_of_le hj] at hshift
  refine hshift.trans ?_
  have hsum : ∑ k ∈ range (m - j), e (j + k) ≤ ∑ k ∈ range L, e k := by
    have hadd := sum_range_add e j (m - j)
    rw [Nat.add_sub_of_le hj] at hadd
    have hprefix : 0 ≤ ∑ k ∈ range j, e k := sum_nonneg fun k _ => he k
    have hmono : ∑ k ∈ range m, e k ≤ ∑ k ∈ range L, e k :=
      sum_le_sum_of_subset_of_nonneg (range_mono hm) (fun k _ _ => he k)
    linarith
  gcongr

/-- Telescoping two executed products, using interval bounds for the first and prefix bounds for the second. -/
theorem norm_phi_compare (F G : ℕ → V →L[ℝ] V) (r : ℕ → ℝ) (L : ℕ)
    {P Q : ℝ} (hP : 0 ≤ P) (hQ : 0 ≤ Q) (hr : ∀ k, 0 ≤ r k)
    (hF : ∀ j ≤ L, ‖HDepth.phi F L j‖ ≤ P)
    (hG : ∀ k ≤ L, ‖HDepth.phi G k 0‖ ≤ Q)
    (hFG : ∀ k < L, ‖F k - G k‖ ≤ r k) :
    ‖HDepth.phi F L 0 - HDepth.phi G L 0‖ ≤ P * Q * ∑ k ∈ range L, r k := by
  have hsumr : 0 ≤ ∑ k ∈ range L, r k := sum_nonneg fun k _ => hr k
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro y
  let u : ℕ → V := fun k => HDepth.phi F k 0 y - HDepth.phi G k 0 y
  let d : ℕ → V := fun k => (F k - G k) (HDepth.phi G k 0 y)
  have hu0 : u 0 = 0 := by simp [u, HDepth.phi]
  have hrec : ∀ k < L, u (k + 1) = F k (u k) + d k := by
    intro k _
    dsimp only [u, d]
    rw [HDepth.phi_succ _ (Nat.zero_le k), HDepth.phi_succ _ (Nat.zero_le k)]
    simp only [mul_apply_eq_comp, map_sub, sub_apply]
    abel
  have hunroll := HDepth.unroll F d u L hrec L le_rfl
  rw [hu0, map_zero, zero_add] at hunroll
  change ‖u L‖ ≤ _
  rw [hunroll]
  calc ‖∑ k ∈ range L, HDepth.phi F L (k + 1) (d k)‖
      ≤ ∑ k ∈ range L, P * (r k * (Q * ‖y‖)) := by
        refine (norm_sum_le _ _).trans (sum_le_sum fun k hk => ?_)
        have hk' : k < L := mem_range.mp hk
        calc ‖HDepth.phi F L (k + 1) (d k)‖ ≤ P * ‖d k‖ :=
              (ContinuousLinearMap.le_opNorm _ _).trans
                (mul_le_mul_of_nonneg_right (hF (k + 1) (by omega)) (norm_nonneg _))
          _ ≤ P * (r k * (Q * ‖y‖)) := by
            apply mul_le_mul_of_nonneg_left _ hP
            change ‖(F k - G k) (HDepth.phi G k 0 y)‖ ≤ _
            calc _ ≤ r k * ‖HDepth.phi G k 0 y‖ := (ContinuousLinearMap.le_opNorm _ _).trans
                  (mul_le_mul_of_nonneg_right (hFG k hk') (norm_nonneg _))
              _ ≤ _ := mul_le_mul_of_nonneg_left
                ((ContinuousLinearMap.le_opNorm _ _).trans
                  (mul_le_mul_of_nonneg_right (hG k (by omega)) (norm_nonneg y))) (hr k)
    _ = (P * Q * ∑ k ∈ range L, r k) * ‖y‖ := by
        simp only [← mul_sum, ← sum_mul]
        ring

/-- Two summably perturbed versions of the same base product differ by their local discrepancies. -/
theorem norm_phi_two_perturbations (F E T : ℕ → V →L[ℝ] V) (e t r : ℕ → ℝ) (L : ℕ)
    {M : ℝ} (hM : 0 ≤ M) (he : ∀ k, 0 ≤ e k) (ht : ∀ k, 0 ≤ t k) (hr : ∀ k, 0 ≤ r k)
    (hF : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi F m j‖ ≤ M)
    (hE : ∀ k < L, ‖E k‖ ≤ e k) (hT : ∀ k < L, ‖T k‖ ≤ t k)
    (hET : ∀ k < L, ‖E k - T k‖ ≤ r k) :
    ‖HDepth.phi (fun k => F k + E k) L 0 - HDepth.phi (fun k => F k + T k) L 0‖
      ≤ M ^ 2 * Real.exp (M * ((∑ k ∈ range L, e k) + ∑ k ∈ range L, t k)) *
        ∑ k ∈ range L, r k := by
  have hleft := norm_phi_perturbation F E e L hM he hF hE
  have hright := norm_phi_perturbation F T t L hM ht hF hT
  have h := norm_phi_compare (fun k => F k + E k) (fun k => F k + T k) r L
    (by positivity : 0 ≤ M * Real.exp (M * ∑ k ∈ range L, e k))
    (by positivity : 0 ≤ M * Real.exp (M * ∑ k ∈ range L, t k)) hr
    (hleft L le_rfl) (fun k hk => hright k hk 0 (Nat.zero_le _))
    (fun k hk => by simpa only [add_sub_add_left_eq_sub] using hET k hk)
  refine h.trans_eq ?_
  rw [mul_add, Real.exp_add]
  ring

/-- Specialization to retaining or dropping the quadratic within-block SGD remainder. -/
theorem norm_phi_add_remainder (F E R : ℕ → V →L[ℝ] V) (e r : ℕ → ℝ) (L : ℕ)
    {M : ℝ} (hM : 0 ≤ M) (he : ∀ k, 0 ≤ e k) (hr : ∀ k, 0 ≤ r k)
    (hF : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi F m j‖ ≤ M)
    (hE : ∀ k < L, ‖E k‖ ≤ e k) (hR : ∀ k < L, ‖R k‖ ≤ r k) :
    ‖HDepth.phi (fun k => F k + (E k + R k)) L 0 - HDepth.phi (fun k => F k + E k) L 0‖
      ≤ M ^ 2 * Real.exp (M * (2 * (∑ k ∈ range L, e k) + ∑ k ∈ range L, r k)) *
        ∑ k ∈ range L, r k := by
  have h := norm_phi_two_perturbations F (fun k => E k + R k) E
    (fun k => e k + r k) e r L hM (fun k => add_nonneg (he k) (hr k)) he hr hF
    (fun k hk => (norm_add_le _ _).trans (add_le_add (hE k hk) (hR k hk))) hE
    (fun k hk => by simpa using hR k hk)
  refine h.trans_eq ?_
  rw [sum_add_distrib]
  congr 3
  ring

#print axioms norm_phi_perturbation
#print axioms norm_phi_add_remainder

end Operators

end TensorEngine.BlockDepthTwo
