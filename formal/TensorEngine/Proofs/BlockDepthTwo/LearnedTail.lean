/- Polynomial growth envelopes needed to control rare-event contributions to the learned mean. -/
import TensorEngine.Proofs.BlockDepthTwo.LearnedMean
import TensorEngine.Proofs.BlockDepthTwo.GaussianHighMoment

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

lemma nrm_stack_pow {c G : ℝ} (hG : 0 ≤ G) (F : ℕ → Vec n → Vec n) (u : Vec n) (L : ℕ)
    (hF : ∀ l < L, ∀ x, nrm (F l x) ≤ G * nrm x) :
    ∀ l ≤ L, nrm (stack c F u l) ≤ (1 + |c| * G) ^ l * nrm u := by
  intro l
  induction l with
  | zero => simp [stack]
  | succ l ih =>
    intro hl
    have hprev := ih (by omega)
    have hstep := nrm_add_le (stack c F u l) (fun i => c * F l (stack c F u l) i)
    rw [nrm_smul] at hstep
    change nrm (stack c F u (l + 1)) ≤ _ at hstep
    have hbranch := hF l (by omega) (stack c F u l)
    calc nrm (stack c F u (l + 1)) ≤ (1 + |c| * G) * nrm (stack c F u l) := by
          nlinarith [mul_le_mul_of_nonneg_left hbranch (abs_nonneg c)]
      _ ≤ (1 + |c| * G) * ((1 + |c| * G) ^ l * nrm u) := by gcongr
      _ = _ := by rw [pow_succ]; ring

lemma nrm_netX_pow {c R : ℝ} (hR : 0 ≤ R) (A B : ℕ → Mat n) (u : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ l ≤ L, nrm (netX c A B u l) ≤ (1 + |c| * R ^ 2) ^ l * nrm u :=
  nrm_stack_pow (sq_nonneg R) _ u L (fun l hl x => nrm_branch_le hR (hA l hl) (hB l hl) x)

lemma nrm_netD_pow {c R : ℝ} (hR : 0 ≤ R) (A B : ℕ → Mat n) (v : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ k ≤ L, nrm (netD c L A B v k) ≤ (1 + |c| * R ^ 2) ^ k * nrm v := by
  apply nrm_stack_pow (sq_nonneg R)
  intro k hk x
  exact nrm_branch_le hR (Stab.opNormLe_transpose (hB _ (by omega)))
    (Stab.opNormLe_transpose (hA _ (by omega))) x

/-- Retaining finite powers gives a polynomial envelope in the raw Gaussian matrix radius. -/
theorem learned_corr_polynomial_bound {c a χ R K : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hK : 0 ≤ K)
    (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u ≤ K) (hv : nrm v ≤ K) {l : ℕ} (hl : l < L) :
    let D := (1 + |c| * R ^ 2) ^ L * K
    let S := R + |a * χ| * R * D ^ 2
    let A₁ := updatedStackA c a χ L A B u v
    let B₁ := updatedStackB c a χ L A B u v
    |corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)|
      ≤ S ^ 2 * (1 + |c| * S ^ 2) ^ (L - 1) * K ^ 2 := by
  dsimp only
  let D := (1 + |c| * R ^ 2) ^ L * K
  let S := R + |a * χ| * R * D ^ 2
  let A₁ := updatedStackA c a χ L A B u v
  let B₁ := updatedStackB c a χ L A B u v
  have hD : 0 ≤ D := by dsimp [D]; positivity
  have hS : 0 ≤ S := by dsimp [S]; positivity
  have hb : 1 ≤ 1 + |c| * R ^ 2 := by linarith [mul_nonneg (abs_nonneg c) (sq_nonneg R)]
  have hx : ∀ k ≤ L, nrm (netX c A B u k) ≤ D := by
    intro k hk
    exact (nrm_netX_pow hR A B u L hA hB k hk).trans
      (mul_le_mul (pow_le_pow_right₀ hb hk) hu (nrm_nonneg _) (by positivity))
  have hd : ∀ k, nrm (downstream c L A B v k) ≤ D := by
    intro k
    exact (nrm_netD_pow hR A B v L hA hB (L - (k + 1)) (Nat.sub_le _ _)).trans
      (mul_le_mul (pow_le_pow_right₀ hb (Nat.sub_le _ _)) hv (nrm_nonneg _) (by positivity))
  have hA₁ : ∀ k < L, Stab.OpNormLe (A₁ k) S := by
    intro k hk
    exact DepthRay.opNormLe_add hn (hA k hk)
      (opNorm_deltaA hn hR hD (hB k hk) (hx k hk.le) (hd k)) hR (by positivity)
  have hB₁ : ∀ k < L, Stab.OpNormLe (B₁ k) S := by
    intro k hk
    exact DepthRay.opNormLe_add hn (hB k hk)
      (opNorm_deltaB hn hR hD (hA k hk) (hx k hk.le) (hd k)) hR (by positivity)
  have hx₁ := nrm_netX_pow (c := c) hS A₁ B₁ u L hA₁ hB₁ l hl.le
  have hd₁ := nrm_netD_pow (c := c) hS A₁ B₁ v L hA₁ hB₁ (L - (l + 1)) (Nat.sub_le _ _)
  have hxK := hx₁.trans (mul_le_mul_of_nonneg_left hu (by positivity))
  have hdK := hd₁.trans (mul_le_mul_of_nonneg_left hv (by positivity))
  have hc := abs_corr_le hS (hA₁ l hl) (hB₁ l hl)
    (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)
  calc |corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)|
      ≤ S ^ 2 * ((1 + |c| * S ^ 2) ^ l * K) * ((1 + |c| * S ^ 2) ^ (L - (l + 1)) * K) := by
        exact hc.trans (mul_le_mul (mul_le_mul_of_nonneg_left hxK (sq_nonneg S)) hdK
          (nrm_nonneg _) (by positivity))
    _ = S ^ 2 * (1 + |c| * S ^ 2) ^ (L - 1) * K ^ 2 := by
      rw [show S ^ 2 * ((1 + |c| * S ^ 2) ^ l * K) * ((1 + |c| * S ^ 2) ^ (L - (l + 1)) * K) =
        S ^ 2 * ((1 + |c| * S ^ 2) ^ l * (1 + |c| * S ^ 2) ^ (L - (l + 1))) * K ^ 2 by ring,
        ← pow_add, show l + (L - (l + 1)) = L - 1 by omega]

/-- A Frobenius-energy bound is an operator bound without any probabilistic assumptions. -/
lemma opNormLe_of_frobenius {R : ℝ} (A : Mat n)
    (hA : (∑ i, ∑ j, A i j ^ 2) ≤ R ^ 2) : Stab.OpNormLe A R := by
  intro y
  calc (∑ i, (∑ j, A i j * y j) ^ 2)
      ≤ ∑ i, (∑ j, A i j ^ 2) * ∑ j, y j ^ 2 :=
        sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq _ _ _
    _ = (∑ i, ∑ j, A i j ^ 2) * ∑ j, y j ^ 2 := by rw [sum_mul]
    _ ≤ R ^ 2 * ∑ j, y j ^ 2 := mul_le_mul_of_nonneg_right hA (by positivity)

/-- The total raw coordinate energy dominates every normalized Gaussian matrix operator. -/
lemma gaussian_opNormLe_energy {M : ℕ} (hn : 0 < n) (a : Fin M) (Ws : Idx M n → ℝ) :
    Stab.OpNormLe (fun i j => Ws (a, i, j) / Real.sqrt n) (1 + ∑ p, Ws p ^ 2) := by
  apply opNormLe_of_frobenius
  have hnorm : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hm : (∑ i : Fin n, ∑ j : Fin n, Ws (a, i, j) ^ 2) ≤ ∑ p : Idx M n, Ws p ^ 2 := by
    simp only [Fintype.sum_prod_type]
    exact single_le_sum (f := fun k : Fin M => ∑ i : Fin n, ∑ j : Fin n, Ws (k, i, j) ^ 2)
      (fun k _ => by positivity) (mem_univ a)
  have ht : 0 ≤ ∑ p : Idx M n, Ws p ^ 2 := by positivity
  simp only [div_pow, Real.sq_sqrt (Nat.cast_nonneg n), ← sum_div]
  calc (∑ i : Fin n, ∑ j : Fin n, Ws (a, i, j) ^ 2) / n
      ≤ ∑ i : Fin n, ∑ j : Fin n, Ws (a, i, j) ^ 2 := div_le_self (by positivity) hnorm
    _ ≤ ∑ p : Idx M n, Ws p ^ 2 := hm
    _ ≤ (1 + ∑ p : Idx M n, Ws p ^ 2) ^ 2 := by nlinarith

/-- A monomial majorant makes the growing polynomial degree explicit for Gaussian moment estimates. -/
lemma learned_envelope_monomial {c a χ R : ℝ} (hc : |c| ≤ 1) (ha : |a * χ| ≤ 1)
    (hR : 1 ≤ R) (L : ℕ) (hL : 0 < L) :
    let D := (1 + |c| * R ^ 2) ^ L
    let S := R + |a * χ| * R * D ^ 2
    S ^ 2 * (1 + |c| * S ^ 2) ^ (L - 1) ≤ (2 * R) ^ ((8 * L + 3) * L) := by
  dsimp only
  let D := (1 + |c| * R ^ 2) ^ L
  let S := R + |a * χ| * R * D ^ 2
  let Q := 2 * R
  have hR0 : 0 ≤ R := by linarith
  have hQ : 1 ≤ Q := by dsimp [Q]; linarith
  have hD1 : 1 ≤ D := one_le_pow₀ (by nlinarith [mul_nonneg (abs_nonneg c) (sq_nonneg R)])
  have hD : D ≤ Q ^ (2 * L) := by
    rw [pow_mul]
    apply pow_le_pow_left₀ (by positivity)
    dsimp [Q]
    nlinarith [mul_le_mul_of_nonneg_right hc (sq_nonneg R)]
  have hS0 : 0 ≤ S := by dsimp [S]; positivity
  have hS : S ≤ Q ^ (4 * L + 1) := by
    have hs : S ≤ Q * D ^ 2 := by
      dsimp [S, Q]
      have h := mul_le_mul_of_nonneg_right ha (mul_nonneg hR0 (sq_nonneg D))
      nlinarith [sq_nonneg (D - 1), mul_le_mul_of_nonneg_left (show 1 ≤ D ^ 2 by nlinarith) hR0]
    calc S ≤ Q * D ^ 2 := hs
      _ ≤ Q * (Q ^ (2 * L)) ^ 2 := by gcongr
      _ = Q ^ (4 * L + 1) := by
        rw [← pow_mul, show 2 * L * 2 = 4 * L by omega, pow_succ]
        ring
  have hS2 : S ^ 2 ≤ Q ^ (8 * L + 2) := by
    calc S ^ 2 ≤ (Q ^ (4 * L + 1)) ^ 2 := pow_le_pow_left₀ hS0 hS 2
      _ = _ := by rw [← pow_mul]; congr 1; omega
  have hstep : 1 + |c| * S ^ 2 ≤ Q ^ (8 * L + 3) := by
    have hone : 1 ≤ Q ^ (8 * L + 2) := one_le_pow₀ hQ
    calc 1 + |c| * S ^ 2 ≤ 1 + S ^ 2 := by nlinarith [mul_le_mul_of_nonneg_right hc (sq_nonneg S)]
      _ ≤ 2 * Q ^ (8 * L + 2) := by linarith
      _ ≤ Q * Q ^ (8 * L + 2) := by gcongr; dsimp [Q]; linarith
      _ = Q ^ (8 * L + 3) := by rw [show 8 * L + 3 = (8 * L + 2) + 1 by omega, pow_succ]; ring
  calc S ^ 2 * (1 + |c| * S ^ 2) ^ (L - 1)
      ≤ Q ^ (8 * L + 2) * (Q ^ (8 * L + 3)) ^ (L - 1) := by gcongr
    _ = Q ^ ((8 * L + 2) + (8 * L + 3) * (L - 1)) := by rw [← pow_mul, ← pow_add]
    _ ≤ Q ^ ((8 * L + 3) * L) := by
      apply pow_le_pow_right₀ hQ
      have he : L - 1 + 1 = L := by omega
      nlinarith

/-- The first coordinate-defined SGD pairing has controlled finite polynomial growth off the operator event. -/
theorem gauss_sgd_corr_energy_bound {L : ℕ} (hn : 0 < n) {c η χ : ℝ}
    (hc : |c| ≤ 1) (ha : |(η * c) * χ| ≤ 1) (u v : Vec n)
    (hu : nrm u ≤ 1) (hv : nrm v ≤ 1) {l : ℕ} (hl : l < L)
    (Ws : Idx (2 * L) n → ℝ) :
    |learnedCorr c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v l|
      ≤ (2 * (1 + ∑ p, Ws p ^ 2)) ^ ((8 * L + 3) * L) := by
  let R := 1 + ∑ p, Ws p ^ 2
  have hR : 1 ≤ R := by
    dsimp [R]
    have h : 0 ≤ ∑ p, Ws p ^ 2 := by positivity
    linarith
  have hA : ∀ k < L, Stab.OpNormLe (gaussA Ws k) R := by
    intro k hk
    have h := gaussian_opNormLe_energy hn (⟨2 * k, by omega⟩ : Fin (2 * L)) Ws
    have he : gaussA Ws k = fun i j => Ws (⟨2 * k, by omega⟩, i, j) / Real.sqrt n := by
      ext i j
      simp only [gaussA, DepthRay.wOf_apply' (by omega : 2 * k < 2 * L)]
    rw [he]
    exact h
  have hB : ∀ k < L, Stab.OpNormLe (gaussB Ws k) R := by
    intro k hk
    have h := gaussian_opNormLe_energy hn (⟨2 * k + 1, by omega⟩ : Fin (2 * L)) Ws
    have he : gaussB Ws k = fun i j => Ws (⟨2 * k + 1, by omega⟩, i, j) / Real.sqrt n := by
      ext i j
      simp only [gaussB, DepthRay.wOf_apply' (by omega : 2 * k + 1 < 2 * L)]
    rw [he]
    exact h
  have h := learned_corr_polynomial_bound (c := c) (a := η * c) (χ := χ) hn (by linarith : 0 ≤ R)
    (by norm_num : (0 : ℝ) ≤ 1) L (gaussA Ws) (gaussB Ws) u v hA hB hu hv hl
  dsimp only at h
  rw [learned_corr_eq_sgd c η χ L (gaussA Ws) (gaussB Ws) u v hl] at h
  change |learnedCorr c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v l| ≤ _ at h
  refine h.trans ?_
  simpa only [mul_one, one_pow] using learned_envelope_monomial hc ha hR L (by omega)

open MeasureTheory ProbabilityTheory

/-- An explicit second-moment bound, with the dimension and polynomial degree both visible. -/
def learnedCorrSecondMomentBound (L n : ℕ) : ℝ :=
  let d := (8 * L + 3) * L
  2 ^ (2 * d) * (2 * Real.exp (1 / 2) * ((2 * L * n * n : ℕ) + 1 : ℝ) ^ (2 * d) *
    (4 * d : ℝ) ^ (4 * d))

/-- Finite-width polynomial moment control for the actual learned pairing, including rare large matrices. -/
theorem gauss_sgd_corr_sq_le_explicit {L : ℕ} (hn : 0 < n) {c η χ : ℝ}
    (hc : |c| ≤ 1) (ha : |(η * c) * χ| ≤ 1) (u v : Vec n)
    (hu : nrm u ≤ 1) (hv : nrm v ≤ 1) {l : ℕ} (hl : l < L) :
    (∫ Ws, learnedCorr c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v l ^ 2
      ∂matsLaw (2 * L) n) ≤ learnedCorrSecondMomentBound L n := by
  let d := (8 * L + 3) * L
  have hb : ∀ Ws : Idx (2 * L) n → ℝ,
      learnedCorr c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v l ^ 2 ≤
        2 ^ (2 * d) * gaussianEnergy Ws ^ (2 * d) := by
    intro Ws
    have h := pow_le_pow_left₀ (abs_nonneg _)
      (gauss_sgd_corr_energy_bound hn hc ha u v hu hv hl Ws) 2
    rw [sq_abs, ← pow_mul, mul_pow] at h
    simpa only [gaussianEnergy, d, mul_comm 2 ((8 * L + 3) * L)] using h
  have he : (∫ Ws : Idx (2 * L) n → ℝ, gaussianEnergy Ws ^ (2 * d) ∂matsLaw (2 * L) n)
      ≤ 2 * Real.exp (1 / 2) * ((2 * L * n * n : ℕ) + 1 : ℝ) ^ (2 * d) *
        (4 * d : ℝ) ^ (4 * d) := by
    have h := gaussianEnergy_moment_le_pow (I := Idx (2 * L) n) (2 * d)
    simpa only [Programs.stdG_idx, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul,
      Nat.cast_ofNat, mul_assoc, show 2 * (2 * d) = 4 * d by omega,
      show (2 : ℝ) * (2 * (d : ℝ)) = 4 * d by ring] using h
  calc (∫ Ws, learnedCorr c η L (fun z => χ * z) (gaussA Ws) (gaussB Ws) u v l ^ 2
      ∂matsLaw (2 * L) n)
      ≤ ∫ Ws : Idx (2 * L) n → ℝ, 2 ^ (2 * d) * gaussianEnergy Ws ^ (2 * d) ∂matsLaw (2 * L) n := by
        exact integral_mono (mom_gauss_sgd_corr c η χ u v hl).memLp_two.integrable_sq
          ((mom_pow mom_gaussianEnergy (2 * d)).integrable.const_mul _) hb
    _ = 2 ^ (2 * d) * ∫ Ws : Idx (2 * L) n → ℝ, gaussianEnergy Ws ^ (2 * d) ∂matsLaw (2 * L) n :=
      integral_const_mul _ _
    _ ≤ learnedCorrSecondMomentBound L n := mul_le_mul_of_nonneg_left he (by positivity)

/-- A depth-uniform bound on the operator event, for use alongside the off-event polynomial moment. -/
theorem learned_corr_on_op_bound {c η χ R : ℝ} (hn : 0 < n) (hR : 0 ≤ R)
    (ha : |(η * c) * χ| ≤ 1) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n)
    (hA : ∀ k < L, Stab.OpNormLe (A k) R) (hB : ∀ k < L, Stab.OpNormLe (B k) R)
    (hu : nrm u ≤ 1) (hv : nrm v ≤ 1)
    (hbudget : Real.exp (|c| * (5 * R) ^ 2 * L) ≤ 2) {l : ℕ} (hl : l < L) :
    |learnedCorr c η L (fun z => χ * z) A B u v l| ≤ 100 * R ^ 2 := by
  let A₁ := updatedStackA c (η * c) χ L A B u v
  let B₁ := updatedStackB c (η * c) χ L A B u v
  have hu0 := nrm_nonneg u
  have hv0 := nrm_nonneg v
  have hinit : Real.exp (|c| * R ^ 2 * L) ≤ 2 := by
    apply le_trans _ hbudget
    gcongr
    linarith
  have hx : ∀ k ≤ L, nrm (netX c A B u k) ≤ 2 := by
    intro k hk
    refine (nrm_netX_le (c := c) hR A B u L hA hB k hk).trans ?_
    calc Real.exp (|c| * R ^ 2 * k) * nrm u ≤ Real.exp (|c| * R ^ 2 * L) * 1 := by gcongr
      _ ≤ 2 := by simpa using hinit
  have hd : ∀ k, nrm (downstream c L A B v k) ≤ 2 := by
    intro k
    refine (nrm_netD_le (c := c) hR A B v L hA hB (L - (k + 1)) (Nat.sub_le _ _)).trans ?_
    calc Real.exp (|c| * R ^ 2 * ((L - (k + 1) : ℕ) : ℝ)) * nrm v ≤ Real.exp (|c| * R ^ 2 * L) * 1 := by
          gcongr
          exact Nat.sub_le _ _
      _ ≤ 2 := by simpa using hinit
  have hA₁ : ∀ k < L, Stab.OpNormLe (A₁ k) (5 * R) := by
    intro k hk
    have h := DepthRay.opNormLe_add hn (hA k hk)
      (opNorm_deltaA (a := η * c) (χ := χ) hn hR (by norm_num : (0 : ℝ) ≤ 2) (hB k hk) (hx k hk.le) (hd k)) hR (by positivity)
    apply DepthRay.opNormLe_mono h (by positivity)
    have hm := mul_le_mul_of_nonneg_right ha hR
    nlinarith
  have hB₁ : ∀ k < L, Stab.OpNormLe (B₁ k) (5 * R) := by
    intro k hk
    have h := DepthRay.opNormLe_add hn (hB k hk)
      (opNorm_deltaB (a := η * c) (χ := χ) hn hR (by norm_num : (0 : ℝ) ≤ 2) (hA k hk) (hx k hk.le) (hd k)) hR (by positivity)
    apply DepthRay.opNormLe_mono h (by positivity)
    have hm := mul_le_mul_of_nonneg_right ha hR
    nlinarith
  have hx₁ : nrm (netX c A₁ B₁ u l) ≤ 2 := by
    refine (nrm_netX_le (c := c) (by positivity : 0 ≤ 5 * R) A₁ B₁ u L hA₁ hB₁ l hl.le).trans ?_
    calc Real.exp (|c| * (5 * R) ^ 2 * l) * nrm u ≤ Real.exp (|c| * (5 * R) ^ 2 * L) * 1 := by gcongr
      _ ≤ 2 := by simpa using hbudget
  have hd₁ : nrm (downstream c L A₁ B₁ v l) ≤ 2 := by
    refine (nrm_netD_le (c := c) (by positivity : 0 ≤ 5 * R) A₁ B₁ v L hA₁ hB₁
      (L - (l + 1)) (Nat.sub_le _ _)).trans ?_
    calc Real.exp (|c| * (5 * R) ^ 2 * ((L - (l + 1) : ℕ) : ℝ)) * nrm v ≤ Real.exp (|c| * (5 * R) ^ 2 * L) * 1 := by
          gcongr
          exact Nat.sub_le _ _
      _ ≤ 2 := by simpa using hbudget
  have hcorr := abs_corr_le (by positivity : 0 ≤ 5 * R) (hA₁ l hl) (hB₁ l hl)
    (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)
  have hb : |corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ v l)| ≤ 100 * R ^ 2 := by
    calc _ ≤ (5 * R) ^ 2 * 2 * 2 := hcorr.trans
            (mul_le_mul (mul_le_mul_of_nonneg_left hx₁ (sq_nonneg _)) hd₁ (nrm_nonneg _) (by positivity))
      _ = _ := by ring
  rwa [learned_corr_eq_sgd c η χ L A B u v hl] at hb

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.learned_corr_polynomial_bound

#print axioms TensorEngine.BlockDepthTwo.gaussian_opNormLe_energy
#print axioms TensorEngine.BlockDepthTwo.learned_envelope_monomial

#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_energy_bound

#print axioms TensorEngine.BlockDepthTwo.gauss_sgd_corr_sq_le_explicit

#print axioms TensorEngine.BlockDepthTwo.learned_corr_on_op_bound
