/- A deterministic learned-correlation lower bound from initialization events. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStep

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- A residual product stays close to its boundary when its total gain budget is small. -/
lemma nrm_stack_sub_boundary {c G : ℝ} (hG : 0 ≤ G) (F : ℕ → Vec n → Vec n)
    (u : Vec n) (L : ℕ) (hF : ∀ l < L, ∀ x, nrm (F l x) ≤ G * nrm x) :
    ∀ k ≤ L, nrm (fun i => stack c F u k i - u i) ≤
      (Real.exp (|c| * G * k) - 1) * nrm u := by
  intro k
  induction k with
  | zero => simp [stack, nrm, Stab.ms]
  | succ k ih =>
    intro hk
    have hprev := ih (by omega)
    have hnorm := nrm_stack_le (c := c) hG F u L hF k (by omega)
    have hb := hF k (by omega) (stack c F u k)
    have he : (fun i => stack c F u (k + 1) i - u i) =
        fun i => (stack c F u k i - u i) + c * F k (stack c F u k) i := by
      funext i
      simp only [stack]
      ring
    rw [he]
    have htri := nrm_add_le (fun i => stack c F u k i - u i)
      (fun i => c * F k (stack c F u k) i)
    rw [nrm_smul] at htri
    have hgain : (1 + |c| * G) * Real.exp (|c| * G * k) ≤
        Real.exp (|c| * G * (k + 1 : ℕ)) := by
      calc _ ≤ Real.exp (|c| * G) * Real.exp (|c| * G * k) := by
            gcongr
            linarith [Real.add_one_le_exp (|c| * G)]
        _ = _ := by rw [← Real.exp_add]; congr 1; push_cast; ring
    have hb' := hb.trans (mul_le_mul_of_nonneg_left hnorm hG)
    have hg := mul_le_mul_of_nonneg_right hgain (nrm_nonneg u)
    nlinarith [mul_le_mul_of_nonneg_left hb' (abs_nonneg c)]

lemma nrm_netX_sub_boundary {c R : ℝ} (hR : 0 ≤ R)
    (A B : ℕ → Mat n) (u : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ k ≤ L, nrm (fun i => netX c A B u k i - u i) ≤
      (Real.exp (|c| * R ^ 2 * k) - 1) * nrm u :=
  nrm_stack_sub_boundary (sq_nonneg R) _ u L
    (fun l hl x => nrm_branch_le hR (hA l hl) (hB l hl) x)

lemma nrm_netD_sub_boundary {c R : ℝ} (hR : 0 ≤ R)
    (A B : ℕ → Mat n) (u : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ k ≤ L, nrm (fun i => netD c L A B u k i - u i) ≤
      (Real.exp (|c| * R ^ 2 * k) - 1) * nrm u := by
  apply nrm_stack_sub_boundary (sq_nonneg R)
  intro k hk x
  exact nrm_branch_le hR (Stab.opNormLe_transpose (hB _ (by omega)))
    (Stab.opNormLe_transpose (hA _ (by omega))) x

lemma boundary_signal_bounds {c R δ : ℝ} (hR : 0 ≤ R)
    (A B : ℕ → Mat n) (u : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1) (hsmall : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ) :
    (∀ k ≤ L, nrm (fun i => netX c A B u k i - u i) ≤ δ) ∧
    (∀ k < L, nrm (fun i => downstream c L A B u k i - u i) ≤ δ) := by
  constructor
  · intro k hk
    refine (nrm_netX_sub_boundary hR A B u L hA hB k hk).trans ?_
    rw [hu, mul_one]
    apply le_trans _ hsmall
    gcongr
  · intro k hk
    refine (nrm_netD_sub_boundary hR A B u L hA hB (L - (k + 1)) (by omega)).trans ?_
    rw [hu, mul_one]
    apply le_trans _ hsmall
    gcongr
    exact Nat.sub_le _ _

lemma ms_mv_boundary_lower {R δ : ℝ} (hR : 0 ≤ R) (hδ : 0 ≤ δ)
    {A : Mat n} (hA : Stab.OpNormLe A R) (u x : Vec n) (hu : nrm u = 1)
    (hx : nrm (fun i => x i - u i) ≤ δ) :
    Stab.ms (mv A u) - R ^ 2 * (2 * δ + δ ^ 2) ≤ Stab.ms (mv A x) := by
  have h := corr_changed_signals_bound hR (by norm_num : (0 : ℝ) ≤ 1) hδ
    hA (Stab.opNormLe_transpose hA) u u x x hu.le hu.le hx hx
  have h' : |Stab.ms (mv A x) - Stab.ms (mv A u)| ≤ R ^ 2 * (2 * δ + δ ^ 2) := by
    change |dot (mv A x) (mv A x) - dot (mv A u) (mv A u)| ≤ _ at h
    simpa only [dot_self, mul_one] using h
  linarith [(abs_le.mp h').1]

lemma ms_boundary_lower {δ : ℝ} (hδ : δ ≤ 1 / 8) (u x : Vec n)
    (hu : nrm u = 1) (hx : nrm (fun i => x i - u i) ≤ δ) : 3 / 4 ≤ Stab.ms x := by
  have ht := nrm_sub_le x (fun i => x i - u i)
  have he : (fun i => x i - (x i - u i)) = u := by funext i; ring
  rw [he, hu] at ht
  have hn : (7 / 8 : ℝ) ≤ nrm x := by linarith
  have hs := (sq_le_sq₀ (by norm_num : (0 : ℝ) ≤ 7 / 8) (nrm_nonneg x)).mpr hn
  rw [nrm_sq] at hs
  norm_num at hs ⊢
  linarith

/-- The executed local update develops a signed pairing; all signal hypotheses will follow from initial gains. -/
theorem corr_updated_near_boundary {a R S δ r : ℝ} (ha : 0 ≤ a)
    (hR : 0 ≤ R) (hS : 0 ≤ S) (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8)
    (hr : 0 ≤ r) (A B : Mat n) (u x d x₁ d₁ : Vec n)
    (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R)
    (hA₁ : Stab.OpNormLe (updatedA a 1 A B x d) S)
    (hB₁ : Stab.OpNormLe (updatedB a 1 A B x d) S)
    (hu : nrm u = 1) (hx : nrm (fun i => x i - u i) ≤ δ)
    (hd : nrm (fun i => d i - u i) ≤ δ)
    (hx₁ : nrm (fun i => x₁ i - u i) ≤ δ) (hd₁ : nrm (fun i => d₁ i - u i) ≤ δ)
    (hAu : 1 / 16 ≤ Stab.ms (mv A u)) (hBu : 1 / 16 ≤ Stab.ms (mv (trans B) u))
    (hcorr : |corr A B u u| ≤ r)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      S ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    corr (updatedA a 1 A B x d) (updatedB a 1 A B x d) x₁ d₁ ≤ -a / 64 := by
  have hxn : nrm x ≤ 2 := by
    have h := nrm_add_le u (fun i => x i - u i)
    simp only [add_sub_cancel] at h
    rw [hu] at h
    linarith
  have hdn : nrm d ≤ 2 := by
    have h := nrm_add_le u (fun i => d i - u i)
    simp only [add_sub_cancel] at h
    rw [hu] at h
    linarith
  have hxm := ms_boundary_lower hδsmall u x hu hx
  have hdm := ms_boundary_lower hδsmall u d hu hd
  have hAx : (1 / 32 : ℝ) ≤ Stab.ms (mv A x) := by
    have h := ms_mv_boundary_lower hR hδ hA u x hu hx
    linarith
  have hBd : (1 / 32 : ℝ) ≤ Stab.ms (mv (trans B) d) := by
    have h := ms_mv_boundary_lower hR hδ (Stab.opNormLe_transpose hB) u d hu hd
    change Stab.ms (mv (trans B) u) - R ^ 2 * (2 * δ + δ ^ 2) ≤ Stab.ms (mv (trans B) d) at h
    linarith
  have hmass : (3 / 64 : ℝ) ≤ descentMass A B x d := by
    unfold descentMass
    have h1 := mul_le_mul hxm hBd (by norm_num : (0 : ℝ) ≤ 1 / 32) (ms_nonneg' x)
    have h2 := mul_le_mul hAx hdm (by norm_num : (0 : ℝ) ≤ 3 / 4) (ms_nonneg' (mv A x))
    linarith
  have hxm4 : Stab.ms x ≤ 4 := by
    rw [← nrm_sq]
    nlinarith [nrm_nonneg x]
  have hdm4 : Stab.ms d ≤ 4 := by
    rw [← nrm_sq]
    nlinarith [nrm_nonneg d]
  have hcoef : 1 + a ^ 2 * Stab.ms x * Stab.ms d ≤ 1 + 16 * a ^ 2 := by
    have h := mul_le_mul hxm4 hdm4 (ms_nonneg' d) (by norm_num : (0 : ℝ) ≤ 4)
    nlinarith [mul_le_mul_of_nonneg_left h (sq_nonneg a)]
  have hinit : corr A B x d ≤ r + R ^ 2 * (2 * δ + δ ^ 2) := by
    have h := corr_changed_signals_bound hR (by norm_num : (0 : ℝ) ≤ 1) hδ
      hA hB u u x d hu.le hu.le hx hd
    have hc := (abs_le.mp hcorr).2
    simp only [mul_one] at h
    linarith [(abs_le.mp h).2]
  have hfrozen : corr (updatedA a 1 A B x d) (updatedB a 1 A B x d) x d ≤
      (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) - a * (3 / 64) := by
    rw [corr_updated_frozen]
    simp only [one_pow, mul_one]
    have hc0 : 0 ≤ 1 + a ^ 2 * Stab.ms x * Stab.ms d := by
      have := ms_nonneg' x
      have := ms_nonneg' d
      positivity
    have hp := (mul_le_mul_of_nonneg_left hinit hc0).trans
      (mul_le_mul_of_nonneg_right hcoef (by positivity))
    have hm := mul_le_mul_of_nonneg_left hmass ha
    linarith
  have hdx : nrm (fun i => x₁ i - x i) ≤ 2 * δ := by
    have h := nrm_sub_le (fun i => x₁ i - u i) (fun i => x i - u i)
    have he : (fun i => (x₁ i - u i) - (x i - u i)) = fun i => x₁ i - x i := by funext i; ring
    rw [he] at h
    linarith
  have hdd : nrm (fun i => d₁ i - d i) ≤ 2 * δ := by
    have h := nrm_sub_le (fun i => d₁ i - u i) (fun i => d i - u i)
    have he : (fun i => (d₁ i - u i) - (d i - u i)) = fun i => d₁ i - d i := by funext i; ring
    rw [he] at h
    linarith
  have hchange := corr_changed_signals_bound hS (by norm_num : (0 : ℝ) ≤ 2)
    (by positivity : 0 ≤ 2 * δ) hA₁ hB₁ x d x₁ d₁ hxn hdn hdx hdd
  have herr := (abs_le.mp hchange).2
  nlinarith

lemma first_id_sgd_op_bounds {c η a R δ : ℝ} (hn : 0 < n)
    (ha : 0 ≤ a) (hrate : η * c = a) (hR : 0 ≤ R) (hδ : δ ≤ 1 / 8)
    (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1) (hsmall : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ) :
    (∀ l < L, Stab.OpNormLe (sgdMatricesA c η L id A B u u l) (R + 4 * a * R)) ∧
    (∀ l < L, Stab.OpNormLe (sgdMatricesB c η L id A B u u l) (R + 4 * a * R)) := by
  have hnorm := initial_signal_bounds (c := c) hR (by norm_num : (0 : ℝ) ≤ 1)
    A B u u L hA hB hu.le hu.le
  have hx : ∀ k ≤ L, nrm (netX c A B u k) ≤ 2 := by
    intro k hk
    have h := hnorm.1 k hk
    simp only [mul_one] at h
    linarith
  have hd : ∀ k < L, nrm (downstream c L A B u k) ≤ 2 := by
    intro k hk
    have h := hnorm.2 k hk
    simp only [mul_one] at h
    linarith
  constructor
  · intro l hl
    have h := opNorm_sgdMatricesA (c := c) (η := η) hn hR (by norm_num : (0 : ℝ) ≤ 2)
      L id A B u u differentiableAt_id hl (hA l hl) (hB l hl) (hx l hl.le) (hd l hl)
    simpa only [deriv_id, mul_one, hrate, abs_of_nonneg ha, show (2 : ℝ) ^ 2 = 4 by norm_num,
      mul_right_comm a R 4, mul_comm a 4] using h
  · intro l hl
    have h := opNorm_sgdMatricesB (c := c) (η := η) hn hR (by norm_num : (0 : ℝ) ≤ 2)
      L id A B u u differentiableAt_id hl (hA l hl) (hB l hl) (hx l hl.le) (hd l hl)
    simpa only [deriv_id, mul_one, hrate, abs_of_nonneg ha, show (2 : ℝ) ^ 2 = 4 by norm_num,
      mul_right_comm a R 4, mul_comm a 4] using h

/-- Initial operator, energy, and correlation events imply a negative learned pairing after actual SGD. -/
theorem learnedCorr_initial_event_le {c η a R δ r : ℝ} (hn : 0 < n)
    (ha : 0 ≤ a) (hrate : η * c = a) (hR : 0 ≤ R) (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8)
    (hr : 0 ≤ r) (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1) {l : ℕ} (hl : l < L)
    (hAu : 1 / 16 ≤ Stab.ms (mv (A l) u)) (hBu : 1 / 16 ≤ Stab.ms (mv (trans (B l)) u))
    (hcorr : |corr (A l) (B l) u u| ≤ r)
    (hsmall : Real.exp (|c| * (R + 4 * a * R) ^ 2 * L) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    learnedCorr c η L id A B u u l ≤ -a / 64 := by
  let S := R + 4 * a * R
  let A₁ := sgdMatricesA c η L id A B u u
  let B₁ := sgdMatricesB c η L id A B u u
  have hS : 0 ≤ S := by dsimp [S]; positivity
  have hRS : R ≤ S := by dsimp [S]; nlinarith
  have hinit : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ := by
    apply le_trans _ hsmall
    gcongr
  have hfirst := first_id_sgd_op_bounds hn ha hrate hR hδsmall L A B u hA hB hu hinit
  have hA₁ : ∀ k < L, Stab.OpNormLe (A₁ k) S := hfirst.1
  have hB₁ : ∀ k < L, Stab.OpNormLe (B₁ k) S := hfirst.2
  have hboundary := boundary_signal_bounds hR A B u L hA hB hu hinit
  have hboundary₁ := boundary_signal_bounds hS A₁ B₁ u L hA₁ hB₁ hu hsmall
  have hAe : A₁ l = updatedA a 1 (A l) (B l) (netX c A B u l) (downstream c L A B u l) := by
    simpa only [deriv_id, hrate] using sgdMatricesA_eq_updated c η L id A B u u differentiableAt_id hl
  have hBe : B₁ l = updatedB a 1 (A l) (B l) (netX c A B u l) (downstream c L A B u l) := by
    simpa only [deriv_id, hrate] using sgdMatricesB_eq_updated c η L id A B u u differentiableAt_id hl
  have h := corr_updated_near_boundary ha hR hS hδ hδsmall hr (A l) (B l) u
    (netX c A B u l) (downstream c L A B u l)
    (netX c A₁ B₁ u l) (downstream c L A₁ B₁ u l)
    (hA l hl) (hB l hl) (hAe ▸ hA₁ l hl) (hBe ▸ hB₁ l hl) hu
    (hboundary.1 l hl.le) (hboundary.2 l hl) (hboundary₁.1 l hl.le) (hboundary₁.2 l hl)
    hAu hBu hcorr henergy herror
  change corr (A₁ l) (B₁ l) (netX c A₁ B₁ u l) (downstream c L A₁ B₁ u l) ≤ _
  rwa [← hAe, ← hBe] at h

/-- Explicit positive constants satisfy the correlation budget and both updated-network gain budgets. -/
theorem twoStep_witness_constants :
    (Real.exp ((1 / 68719476736 : ℝ) * 200 ^ 2) - 1 ≤ 1 / 1048576) ∧
    ((8 : ℝ) ^ 2 * (2 * (1 / 1048576) + (1 / 1048576) ^ 2) ≤ 1 / 32) ∧
    ((1 + 16 * (1 : ℝ) ^ 2) * (1 / 1024 + 8 ^ 2 * (2 * (1 / 1048576) + (1 / 1048576) ^ 2)) +
      (8 + 4 * 1 * 8) ^ 2 * (8 * (1 / 1048576) + 4 * (1 / 1048576) ^ 2) ≤ 1 / 32) := by
  refine ⟨?_, by norm_num, by norm_num⟩
  have h := Real.exp_bound_div_one_sub_of_interval
    (by norm_num : (0 : ℝ) ≤ (1 / 68719476736) * 200 ^ 2)
    (by norm_num : (1 / 68719476736 : ℝ) * 200 ^ 2 < 1)
  norm_num at h ⊢
  linarith

#print axioms twoStep_witness_constants

#print axioms first_id_sgd_op_bounds
#print axioms learnedCorr_initial_event_le

#print axioms nrm_stack_sub_boundary
#print axioms corr_updated_near_boundary

end TensorEngine.BlockDepthTwo
