/- One executed attention step read from the program: if the weights after t steps have the entry form
     W_t = W_0 − (η/√n) Σ_(s<t) qM(s)   (each of W_Q, W_K, W_V, W_O),   v_t = `vR` t      (`EF`),
   then the executed forward pass is the program's rows, moments and events (`fwd_*`), and for t < T the executed
   backward pass is 1/n times the program's scaled signals and the gradients are the program's rank-S outer products
   scaled by 1/(n√n) (matrices) and 1/n (readout) (`GradId`, `grad_of_ef`). -/
import TensorEngine.Proofs.AttentionAdam.Cols
import TensorEngine.Proofs.AttentionLimit.Grad
import TensorEngine.Proofs.Programs.Adam.Exec

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops AttnNet

/-! ### Width-free algebra -/

/-- The scaled Adam update: width factors C of the gradient and of epsilon cancel. -/
lemma adS_scale (a : AdamMlp.Cfg) {C : ℝ} (hC : 0 < C) {t : ℕ} (g : Fin t → ℝ) :
    AdamMlp.adS { a with ε := a.ε / C } (fun r => g r / C) = AdamMlp.adS a g := by
  have e1 : AdamMlp.ema a.β₁ (fun r => g r / C) = AdamMlp.ema a.β₁ g / C := by
    unfold AdamMlp.ema
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun r _ => by ring
  have e2 : AdamMlp.ema a.β₂ (fun r => g r / C * (g r / C)) = AdamMlp.ema a.β₂ (fun r => g r * g r) / C ^ 2 := by
    unfold AdamMlp.ema
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun r _ => by field_simp
  unfold AdamMlp.adS
  rw [e1, e2]
  exact AdamMlp.adamUpd_scale' _ _ _ _ hC _ _

/-- A matrix run on gradients G/C with epsilon ε/C is the initial matrix minus lr times the Adam updates of G. -/
lemma weight_of_grad (a : AdamMlp.Cfg) {m k t : ℕ} (lr : ℝ) {C : ℝ} (hC : 0 < C) (W : Fin m → Fin k → ℝ)
    (g G : ℕ → Fin m → Fin k → ℝ) (hg : ∀ r < t, ∀ i j, g r i j = G r i j / C) (i : Fin m) (j : Fin k) :
    (matrixRun { a with ε := a.ε / C } lr g W t).weight i j =
      W i j - lr * ∑ s : Fin t, AdamMlp.adS a (fun r : Fin (s + 1) => G r i j) := by
  rw [(matrixRun_invariant _ lr g W t).2.2 i j]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [← adS_scale a hC]
  congr 1
  funext r
  exact hg r (by have := r.isLt; have := s.isLt; omega) i j

variable {n : ℕ}

lemma sqrt_pos_of (i : Fin n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))
lemma cast_pos_of (i : Fin n) : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)

/-- A matrix of entry form W_0 − (η/√n) Q acts by W_0 x/√n − η (1/n) Σ_j Q_ij x_j. -/
lemma act_of_entry (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (x : Fin n → ℝ) (i : Fin n) :
    (∑ j, Wt i j * x j) * (1 / Real.sqrt n) = (∑ j, B i j * x j) * (1 / Real.sqrt n) - η * ((∑ j, Q i j * x j) / n) := by
  have hs : (∑ j, Wt i j * x j) = (∑ j, B i j * x j) - η / Real.sqrt n * ∑ j, Q i j * x j := by
    simp_rw [h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hs, sub_mul, div_eq_mul_one_div (∑ j, Q i j * x j), ← inv_sqrt_mul_inv_sqrt n]
  ring

/-- Its transposed action. -/
lemma actT_of_entry (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (y : Fin n → ℝ) (j : Fin n) :
    (∑ l, y l * Wt l j) * (1 / Real.sqrt n) = (∑ l, y l * B l j) * (1 / Real.sqrt n) - η * ((∑ l, Q l j * y l) / n) := by
  have hs : (∑ l, y l * Wt l j) = (∑ l, y l * B l j) - η / Real.sqrt n * ∑ l, Q l j * y l := by
    simp_rw [h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun l _ => by ring
  rw [hs, sub_mul, div_eq_mul_one_div (∑ l, Q l j * y l), ← inv_sqrt_mul_inv_sqrt n]
  ring

lemma sum_div_mul {ι : Type*} [Fintype ι] (f g : ι → ℝ) (C : ℝ) : ∑ l, f l / C * g l = (∑ l, f l * g l) / C := by
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun l _ => by ring

/-! ### The executed step -/

variable {S d : ℕ} (c : Cfg S d) (T : ℕ) (Ws : Idx (K S d T + 4) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws
local notation "Hh" => Htok c T Ws

/-- The entry form of the weights after t steps. -/
def EF (t : ℕ) : Prop :=
  let W := (exRun c T Ws t).weights
  (∀ i j, W.WQ i j = blk Ws ⟨0, by omega⟩ i j - c.adam.η / Real.sqrt n * ∑ s : Fin t, qM c 0 Aa Zz i j s) ∧
  (∀ i j, W.WK i j = blk Ws ⟨1, by omega⟩ i j - c.adam.η / Real.sqrt n * ∑ s : Fin t, qM c 1 Aa Zz i j s) ∧
  (∀ i j, W.WV i j = blk Ws ⟨2, by omega⟩ i j - c.adam.η / Real.sqrt n * ∑ s : Fin t, qM c 2 Aa Zz i j s) ∧
  (∀ i j, W.WO i j = blk Ws ⟨3, by omega⟩ i j - c.adam.η / Real.sqrt n * ∑ s : Fin t, qM c 3 Aa Zz i j s) ∧
  ∀ i, W.v i = vR c (Aa i) (Zz i) t

/-- The executed gradients at step t are the program's outer products. -/
def GradId (t : ℕ) : Prop :=
  let W := (exRun c T Ws t).weights
  let G := fun (μ : Fin 4) (i j : Fin n) =>
    (∑ p, lft c (Aa i) (Zz i) μ t p * rgt c (Aa j) (Zz j) μ t p) / (n * Real.sqrt n)
  (∀ i j, gWQ c.dl W Hh i j = G 0 i j) ∧ (∀ i j, gWK c.dl W Hh i j = G 1 i j) ∧
  (∀ i j, gWV c.dl W Hh i j = G 2 i j) ∧ (∀ i j, gWO c.dl W Hh i j = G 3 i j) ∧
  ∀ i, gv c.dl W Hh i = gvR c (Aa i) (Zz i) t / n

variable {c T Ws} {t : ℕ}

section Forward

variable (hE : EF c T Ws t)
include hE

local notation "Wt" => State.weights (exRun c T Ws t)

lemma fwd_x (μ : Fin 3) (p : Fin S) (i : Fin n) :
    (∑ j, (![(Wt).WQ, (Wt).WK, (Wt).WV] μ) i j * Hh p j) * (1 / Real.sqrt n) = xR c (Aa i) (Zz i) μ t p := by
  have hent : ∀ i j, (![(Wt).WQ, (Wt).WK, (Wt).WV] μ) i j = blk Ws ⟨μ, by omega⟩ i j
      - c.adam.η / Real.sqrt n * ∑ s : Fin t, qM c μ.castSucc Aa Zz i j s := by
    fin_cases μ
    exacts [hE.1, hE.2.1, hE.2.2.1]
  rw [act_of_entry _ hent, xR, aA_fw, aZ_idx]
  have hr : ∀ j, rgt c (Aa j) (Zz j) μ.castSucc t p = hR c (Aa j) p := fun j => by
    fin_cases μ <;> rfl
  simp only [evSlot, hr]
  rfl

lemma fwd_Q (p : Fin S) (i : Fin n) : nQ Wt Hh p i = xR c (Aa i) (Zz i) 0 t p := by
  rw [nQ_apply]
  exact fwd_x hE 0 p i
lemma fwd_K (p : Fin S) (i : Fin n) : nK Wt Hh p i = xR c (Aa i) (Zz i) 1 t p := by
  rw [nK_apply]
  exact fwd_x hE 1 p i
lemma fwd_V (p : Fin S) (i : Fin n) : nV Wt Hh p i = xR c (Aa i) (Zz i) 2 t p := by
  rw [nV_apply]
  exact fwd_x hE 2 p i

/-- The scores are the program's score moments (the same event at every row). -/
lemma fwd_Sc (p q : Fin S) (i : Fin n) : nSc Wt Hh p q = scR (d := d) (Zz i) t p q := by
  rw [nSc_apply, scR, aZ_idx]
  simp only [evSlot, psiSlot, fwd_Q hE, fwd_K hE]
  ring

lemma fwd_P (p q : Fin S) (i : Fin n) : nP Wt Hh p q = pR (d := d) (Zz i) t p q := by
  rw [nP_apply, pR]
  congr 1
  funext k
  exact fwd_Sc hE p k i

lemma fwd_A (p : Fin S) (j : Fin n) : nA Wt Hh p j = aR c (Aa j) (Zz j) t p := by
  rw [nA_apply, aR]
  simp only [fwd_P hE _ _ j, fwd_V hE]

lemma fwd_Y (ht : t ≤ T) (p : Fin S) (i : Fin n) : nY Wt Hh p i = yR c (Aa i) (Zz i) t p := by
  rw [nY_apply, act_of_entry _ hE.2.2.2.1, yR, aA_fo c T Ws ht, aZ_idx]
  simp only [evSlot, fwd_A hE]
  rfl

/-- The outputs are the program's output moments. -/
lemma fwd_F (ht : t ≤ T) (p : Fin S) (i : Fin n) : nF Wt Hh p = fR (d := d) (Zz i) t p := by
  rw [nF_apply, fR, aZ_idx]
  simp only [evSlot, psiSlot, hE.2.2.2.2, fwd_Y hE ht]
  ring

end Forward

section Backward

variable (hE : EF c T Ws t) (ht : t < T)
include hE ht

local notation "Wt" => State.weights (exRun c T Ws t)

lemma bwd_Y (p : Fin S) (i : Fin n) : bY c.dl Wt Hh p i = gyR c (Aa i) (Zz i) t p / n := by
  unfold bY gyR
  rw [fwd_F hE ht.le p i, hE.2.2.2.2 i]
  ring

lemma bwd_A (p : Fin S) (j : Fin n) : bA c.dl Wt Hh p j = gAR c (Aa j) (Zz j) t p / n := by
  have hb : ∀ i, bY c.dl Wt Hh p i = c.dl p (nF Wt Hh p) / n * (Wt).v i := fun i => rfl
  rw [bA_apply]
  simp only [hb, mul_assoc, ← Finset.mul_sum]
  rw [actT_of_entry _ hE.2.2.2.1 (Wt).v j, gAR, aA_bo c T Ws ht, aZ_idx, fwd_F hE ht.le p j]
  simp only [evSlot, hE.2.2.2.2]
  ring

lemma bwd_V (q : Fin S) (j : Fin n) : bV c.dl Wt Hh q j = gVR c (Aa j) (Zz j) t q / n := by
  rw [bV_apply, gVR, Finset.sum_div]
  exact Finset.sum_congr rfl fun p _ => by rw [bwd_A hE ht, fwd_P hE p q j]; ring

/-- The executed attendBackP is the program's moment ⟨gA_tp, V_tq⟩_n. -/
lemma bwd_Pm (p q : Fin S) (i : Fin n) : bPm c.dl Wt Hh p q = Zz i (idx (.dp t p q : Slot S d)) := by
  rw [bPm_apply, aZ_idx]
  simp only [evSlot, psiSlot, bwd_A hE ht, fwd_V hE, div_mul_eq_mul_div, ← Finset.sum_div]

lemma bwd_Sc (p q : Fin S) (i : Fin n) : bSc c.dl Wt Hh p q = dSR (d := d) (Zz i) t p q := by
  rw [bSc_apply, dSR]
  congr 1
  · funext k
    exact fwd_Sc hE p k i
  · funext k
    exact bwd_Pm hE ht p k i

lemma bwd_Q (p : Fin S) (j : Fin n) : bQ c.dl Wt Hh p j = gQR c (Aa j) (Zz j) t p / n := by
  rw [bQ_apply, gQR, Finset.sum_div]
  exact Finset.sum_congr rfl fun k _ => by rw [bwd_Sc hE ht p k j, fwd_K hE]; ring

lemma bwd_K (q : Fin S) (j : Fin n) : bK c.dl Wt Hh q j = gKR c (Aa j) (Zz j) t q / n := by
  rw [bK_apply, gKR, Finset.sum_div]
  exact Finset.sum_congr rfl fun p _ => by rw [bwd_Sc hE ht p q j, fwd_Q hE]; ring

/-- The executed gradients of step t < T are the program's outer products. -/
theorem grad_of_ef : GradId c T Ws t := by
  dsimp only [GradId]
  refine ⟨fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i => ?_⟩
  · unfold gWQ
    simp only [bwd_Q hE ht, lft_zero, rgt_zero, Finset.sum_div]
    exact Finset.sum_congr rfl fun p _ => by unfold Htok; ring
  · unfold gWK
    simp only [bwd_K hE ht, lft_one, rgt_one, Finset.sum_div]
    exact Finset.sum_congr rfl fun p _ => by unfold Htok; ring
  · unfold gWV
    simp only [bwd_V hE ht, lft_two, rgt_two, Finset.sum_div]
    exact Finset.sum_congr rfl fun p _ => by unfold Htok; ring
  · unfold gWO
    simp only [bwd_Y hE ht, fwd_A hE, lft_three, rgt_three, Finset.sum_div]
    exact Finset.sum_congr rfl fun p _ => by ring
  · unfold gv gvR
    simp only [fwd_F hE ht.le _ i, fwd_Y hE ht.le, Finset.sum_div]
    exact Finset.sum_congr rfl fun p _ => by ring

end Backward

end TensorEngine.Programs.AttentionAdam.Prog
