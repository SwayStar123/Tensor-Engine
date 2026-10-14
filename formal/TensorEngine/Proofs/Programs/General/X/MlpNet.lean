/- The SGD-step program of `MlpStep.lean` IS one SGD step of the executed network (`MlpDefs.lean`, section Net):

   * `netGradV_hasDerivAt`, `netGradW_hasDerivAt`, `netGradU_hasDerivAt`: the backward map is the gradient of
     ℓ ∘ f (coordinate derivatives of the executed forward pass `Ops.linear`; δx1 is `Ops.linearT`), for act
     differentiable with derivative act' and ℓ differentiable with derivative ℓ';
   * `net_step_eq_program`: with the program's arrays read as weights (U = [g0, g1], W = the hidden matrix,
     v = g2), the network's forward pass, its backprop through Wᵀ, and its forward pass on x̄ = (ρ, s) after one
     SGD step (learning rate η n on every weight) are the program's G-vars and moments, at every width and for
     every weight value. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.General.X.MlpDefs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-! ### Coordinates -/

section Coord

variable {act dact dl : ℝ → ℝ} {n : ℕ}

lemma netH1_apply (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i : Fin n) : netH1 U x i = ∑ j, U i j * x j := by
  simp [netH1]

lemma netH2_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netH2 act W U x i = (∑ j, W i j * act (netH1 U x j)) * (1 / Real.sqrt n) := by
  simp [netH2]

lemma netOut_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    netOut act W U v x = (∑ i, v i * act (netH2 act W U x i)) * (1 / (n : ℝ)) := by
  simp [netOut]

lemma netDx1_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netDx1 act dact dl W U v x i = (∑ l, netDelta2 act dact dl W U v x l * W l i) * (1 / Real.sqrt n) := by
  simp [netDx1]

lemma inv_sqrt_mul_inv_sqrt (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

end Coord

/-! ### The backward map is the gradient -/

section Grad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {n : ℕ}

lemma hasDerivAt_affine' (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
theorem netGradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act W U (fun k => v k + if k = i then t else 0) x))
      (netGradV act dl W U v x i) 0 := by
  have hf : (fun t => netOut act W U (fun k => v k + if k = i then t else 0) x)
      = fun t => netOut act W U v x + t * (act (netH2 act W U x i) * (1 / (n : ℝ))) := by
    funext t
    simp only [netOut_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => netOut act W U (fun k => v k + if k = i then t else 0) x)
      (act (netH2 act W U x i) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact hasDerivAt_affine' _ _
  have h := (hℓ (netOut act W U v x)).comp_of_eq 0 hin (by simp)
  unfold netGradV
  exact h.congr_deriv (by ring)

lemma netH2_perturbW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i j k : Fin n) (t : ℝ) :
    netH2 act (fun k' l => W k' l + if k' = i ∧ l = j then t else 0) U x k
      = netH2 act W U x k + if k = i then t * (act (netH1 U x j) * (1 / Real.sqrt n)) else 0 := by
  rw [netH2_apply, netH2_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
    ring
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂W_ij = δh2_i act(h1_j)/(n √n). -/
theorem netGradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (i j : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
      (netGradW act dact dl W U v x i j) 0 := by
  set c := act (netH1 U x j) * (1 / Real.sqrt n) with hc
  have hf : (fun t => netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      = fun t => (∑ k, v k * act (netH2 act W U x k + if k = i then t * c else 0)) * (1 / (n : ℝ)) := by
    funext t
    rw [netOut_apply]
    simp only [netH2_perturbW]
    rfl
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * act (netH2 act W U x k + if k = i then t * c else 0))
        (if k = i then v k * (dact (netH2 act W U x k) * c) else 0) 0 := by
    intro k _
    by_cases hk : k = i
    · simp only [hk, ite_true]
      have ha := (hact (netH2 act W U x i)).comp_of_eq 0 (hasDerivAt_affine' (netH2 act W U x i) c) (by simp)
      exact ha.const_mul (v i)
    · simp only [hk, ite_false, add_zero]
      exact hasDerivAt_const _ _
  have hin : HasDerivAt (fun t => netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      ((∑ k, if k = i then v k * (dact (netH2 act W U x k) * c) else 0) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h0 : netOut act W U v x = (fun t => netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x) 0 := by
    simp
  have h := (hℓ (netOut act W U v x)).comp_of_eq 0 hin h0
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h
  unfold netGradW netDelta2
  exact h.congr_deriv (by rw [hc]; ring)

lemma netH1_perturbU (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i k : Fin n) (j : Fin 2) (t : ℝ) :
    netH1 (fun k' l => U k' l + if k' = i ∧ l = j then t else 0) x k
      = netH1 U x k + if k = i then t * x j else 0 := by
  rw [netH1_apply, netH1_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂U_ij = δx1_i act'(h1_i) x_j / n, δx1 = `Ops.linearT (1/√n) W δh2` (backprop through Wᵀ). -/
theorem netGradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (i : Fin n) (j : Fin 2) :
    HasDerivAt (fun t => ℓ (netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
      (netGradU act dact dl W U v x i j) 0 := by
  set r := 1 / Real.sqrt n with hr
  -- the perturbed first layer, second layer, output
  have hh2 : ∀ l : Fin n, HasDerivAt
      (fun t => (∑ k, W l k * act (netH1 U x k + if k = i then t * x j else 0)) * r)
      (W l i * (dact (netH1 U x i) * x j) * r) 0 := by
    intro l
    have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
        HasDerivAt (fun t => W l k * act (netH1 U x k + if k = i then t * x j else 0))
          (if k = i then W l k * (dact (netH1 U x k) * x j) else 0) 0 := by
      intro k _
      by_cases hk : k = i
      · simp only [hk, ite_true]
        exact ((hact (netH1 U x i)).comp_of_eq 0 (hasDerivAt_affine' (netH1 U x i) (x j)) (by simp)).const_mul _
      · simp only [hk, ite_false, add_zero]
        exact hasDerivAt_const _ _
    have := (HasDerivAt.fun_sum hterm).mul_const r
    simpa only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] using this
  have hf : (fun t => netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      = fun t => (∑ l, v l * act ((∑ k, W l k * act (netH1 U x k + if k = i then t * x j else 0)) * r))
          * (1 / (n : ℝ)) := by
    funext t
    rw [netOut_apply]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [netH2_apply]
    simp only [netH1_perturbU]
    rfl
  have h2eq : ∀ l, (∑ k, W l k * act (netH1 U x k + if k = i then (0 : ℝ) * x j else 0)) * r = netH2 act W U x l := by
    intro l
    rw [netH2_apply, hr]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs <;> simp
  have hin : HasDerivAt (fun t => netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      ((∑ l, v l * (dact (netH2 act W U x l) * (W l i * (dact (netH1 U x i) * x j) * r))) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    refine (HasDerivAt.fun_sum fun l _ => ?_).mul_const _
    have := (hact _).comp_of_eq 0 (hh2 l) rfl
    rw [h2eq l] at this
    exact this.const_mul (v l)
  have h0 : netOut act W U v x = (fun t => netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x) 0 := by
    simp
  have h := (hℓ (netOut act W U v x)).comp_of_eq 0 hin h0
  unfold netGradU
  rw [netDx1_apply]
  refine h.congr_deriv ?_
  unfold netDelta2
  rw [← hr]
  simp only [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  ring

end Grad

/-! ### Columns of the executed program -/

section Cols

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap) {n : ℕ} (Ws : Idx M n → ℝ)

/-- The first k G-vars of the program run to K instructions are the program run to k instructions. -/
lemma gvarsT_restrict {k K : ℕ} (h : k ≤ K) :
    (fun i (c : Fin k) => gvarsT mat tr X n K Ws i (Fin.castLE h c)) = gvarsT mat tr X n k Ws := by
  induction K, h using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
      funext i c
      have hc : ∀ p, (Fin.castLE p c : Fin (K + 1)) = Fin.castSucc (Fin.castLE hK c) := fun p => rfl
      rw [hc]
      show Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr X n K Ws i) _ (Fin.castSucc (Fin.castLE hK c)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun ih i) c

/-- G-var k of the program: the executed op on the input of k. -/
lemma gvarsT_col {k K : ℕ} (hk : k < K) (i : Fin n) :
    gvarsT mat tr X n K Ws i ⟨k, hk⟩
      = (if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) k)
        else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) k)) i := by
  have h : gvarsT mat tr X n K Ws i (Fin.castLE (Nat.succ_le_of_lt hk) (Fin.last k))
      = gvarsT mat tr X n (k + 1) Ws i (Fin.last k) :=
    congrFun (congrFun (gvarsT_restrict mat tr X Ws (Nat.succ_le_of_lt hk)) i) (Fin.last k)
  refine h.trans ?_
  show Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr X n k Ws i) _ (Fin.last k) = _
  rw [Fin.snoc_last]

lemma xin_xM_gvarsT (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k K : ℕ} (h : k ≤ K)
    (j : Fin n) :
    xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k j
      = σ k * φ k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
          (fun c => gvarsT mat tr (xM σ φ ψ) n K Ws j (Fin.castLE h c)) := by
  rw [← gvarsT_restrict mat tr _ Ws h, xin_xM σ φ ψ _ le_rfl j]
  congr 2
  funext b
  exact momF_restrict ψ _ h b b.isLt.le

end Cols

section ProgCols

variable (act dact dl : ℝ → ℝ) (ρ s η : ℝ) {n : ℕ} (Ws : Idx 5 n → ℝ)

local notation "Gp" => mlpG act dact dl ρ s η Ws
local notation "Ψ" => mlpPsi act dact dl ρ s η

lemma mlpG_col3 (i : Fin n) : Gp i 3 = (∑ j, blk Ws 3 i j * act (Gp j 0)) * (1 / Real.sqrt n) := by
  have h := gvarsT_col mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) Ψ) Ws (show 3 < 7 by decide) i
  have hm : mlpMat 3 = 3 := by decide
  have ht : mlpTr 3 = false := rfl
  rw [hm, ht] at h
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [xin_xM_gvarsT mlpMat mlpTr Ws _ _ _ (show 3 ≤ 7 by decide)]
  simp only [mlpPhi, if_pos rfl, eg, dif_pos (show 0 < 3 by decide), one_mul]
  rfl

lemma mlpG_mom4 : momF Ψ (Gp) 4 = (∑ i, Gp i 2 * act (Gp i 3)) / n := by
  rw [momF_eq, dif_pos (show 4 ≤ 7 by decide)]
  congr 1

lemma mlpG_col5 (i : Fin n) :
    Gp i 5 = (∑ l, dl (momF Ψ (Gp) 4) * Gp l 2 * dact (Gp l 3) * blk Ws 3 l i) * (1 / Real.sqrt n) := by
  have h := gvarsT_col mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) Ψ) Ws (show 5 < 7 by decide) i
  have hm : mlpMat 5 = 3 := by decide
  have ht : mlpTr 5 = true := rfl
  rw [hm, ht] at h
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [xin_xM_gvarsT mlpMat mlpTr Ws _ _ _ (show 5 ≤ 7 by decide)]
  simp only [mlpPhi, if_neg (show (5 : ℕ) ≠ 3 by decide), if_pos rfl, eg, dif_pos (show 2 < 5 by decide),
    dif_pos (show 3 < 5 by decide), dif_pos (show 4 < 5 by decide), one_mul]
  rfl

lemma mlpG_mom6 : momF Ψ (Gp) 6
    = (∑ i, act (Gp i 0) * act (hbarNew dact ρ s η (Gp i 0) (Gp i 1) (Gp i 5))) / n := by
  rw [momF_eq, dif_pos (show 6 ≤ 7 by decide)]
  congr 1

lemma mlpG_col6 (i : Fin n) :
    Gp i 6 = (∑ j, blk Ws 3 i j * act (hbarNew dact ρ s η (Gp j 0) (Gp j 1) (Gp j 5))) * (1 / Real.sqrt n) := by
  have h := gvarsT_col mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) Ψ) Ws (show 6 < 7 by decide) i
  have hm : mlpMat 6 = 3 := by decide
  have ht : mlpTr 6 = false := rfl
  rw [hm, ht] at h
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [xin_xM_gvarsT mlpMat mlpTr Ws _ _ _ (show 6 ≤ 7 by decide)]
  simp only [mlpPhi, if_neg (show (6 : ℕ) ≠ 3 by decide), if_neg (show (6 : ℕ) ≠ 5 by decide), if_pos rfl, eg,
    dif_pos (show 0 < 6 by decide), dif_pos (show 1 < 6 by decide), dif_pos (show 5 < 6 by decide), one_mul]
  rfl

lemma mlpG_mom7 : momF Ψ (Gp) 7
    = (∑ i, (Gp i 2 - η * dl (momF Ψ (Gp) 4) * act (Gp i 3))
        * act (Gp i 6 - η * momF Ψ (Gp) 6 * dl (momF Ψ (Gp) 4) * Gp i 2 * dact (Gp i 3))) / n := by
  rw [momF_eq, dif_pos (le_refl 7)]
  congr 1

end ProgCols

/-! ### The program is the SGD step -/

section Step

variable (act dact dl : ℝ → ℝ) (ρ s η : ℝ) {n : ℕ} (Ws : Idx 5 n → ℝ)

local notation "Gp" => mlpG act dact dl ρ s η Ws
local notation "Ψ" => mlpPsi act dact dl ρ s η
local notation "Un" => mlpNetU (mlpG act dact dl ρ s η Ws)
local notation "Vn" => mlpNetV (mlpG act dact dl ρ s η Ws)

lemma n_ne_zero_of (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'

lemma net_h1 (i : Fin n) : netH1 Un ![1, 0] i = Gp i 0 := by
  simp [netH1_apply, mlpNetU, Fin.sum_univ_two]

lemma net_h1bar (i : Fin n) : netH1 Un ![ρ, s] i = ρ * Gp i 0 + s * Gp i 1 := by
  simp [netH1_apply, mlpNetU, Fin.sum_univ_two]
  ring

lemma net_h2 (i : Fin n) : netH2 act (blk Ws 3) Un ![1, 0] i = Gp i 3 := by
  rw [netH2_apply, mlpG_col3]
  simp only [net_h1]

lemma net_out : netOut act (blk Ws 3) Un Vn ![1, 0] = momF Ψ (Gp) 4 := by
  rw [netOut_apply, mlpG_mom4]
  simp only [net_h2, mlpNetV]
  ring

lemma net_delta2 (i : Fin n) :
    netDelta2 act dact dl (blk Ws 3) Un Vn ![1, 0] i = dl (momF Ψ (Gp) 4) * Gp i 2 * dact (Gp i 3) := by
  unfold netDelta2
  rw [net_out, net_h2]
  rfl

lemma net_dx1 (i : Fin n) : netDx1 act dact dl (blk Ws 3) Un Vn ![1, 0] i = Gp i 5 := by
  rw [netDx1_apply, mlpG_col5]
  simp only [net_delta2]

lemma net_h1_after (i : Fin n) :
    netH1 (netStepU act dact dl η (blk Ws 3) Un Vn ![1, 0]) ![ρ, s] i
      = hbarNew dact ρ s η (Gp i 0) (Gp i 1) (Gp i 5) := by
  have hn := n_ne_zero_of i
  simp only [netH1_apply, netStepU, netGradU, Fin.sum_univ_two, net_dx1]
  simp only [mlpNetU, hbarNew, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
  field_simp
  ring

lemma net_h2_after (i : Fin n) :
    netH2 act (netStepW act dact dl η (blk Ws 3) Un Vn ![1, 0]) (netStepU act dact dl η (blk Ws 3) Un Vn ![1, 0])
        ![ρ, s] i
      = Gp i 6 - η * momF Ψ (Gp) 6 * dl (momF Ψ (Gp) 4) * Gp i 2 * dact (Gp i 3) := by
  have hn := n_ne_zero_of i
  have hn1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
  have hr := inv_sqrt_mul_inv_sqrt n
  set r := 1 / Real.sqrt n with hrdef
  set D := dl (momF Ψ (Gp) 4) * Gp i 2 * dact (Gp i 3) with hD
  rw [netH2_apply, mlpG_col6, mlpG_mom6]
  simp only [netStepW, netGradW, net_delta2, net_h1, net_h1_after]
  rw [← hD]
  have key : ∀ j : Fin n, (blk Ws 3 i j - η * n * (1 / (n : ℝ) * D * act (Gp j 0) * r))
      * act (hbarNew dact ρ s η (Gp j 0) (Gp j 1) (Gp j 5))
      = blk Ws 3 i j * act (hbarNew dact ρ s η (Gp j 0) (Gp j 1) (Gp j 5))
        - (η * n * (1 / (n : ℝ)) * D * r) * (act (Gp j 0) * act (hbarNew dact ρ s η (Gp j 0) (Gp j 1) (Gp j 5))) :=
    fun j => by ring
  rw [Finset.sum_congr rfl fun j _ => key j, Finset.sum_sub_distrib, ← Finset.mul_sum]
  set S := ∑ j, act (Gp j 0) * act (hbarNew dact ρ s η (Gp j 0) (Gp j 1) (Gp j 5))
  linear_combination (-(η * D * S * (r * r))) * hn1 + (-(η * D * S)) * hr

theorem net_out_after :
    netOut act (netStepW act dact dl η (blk Ws 3) Un Vn ![1, 0]) (netStepU act dact dl η (blk Ws 3) Un Vn ![1, 0])
        (netStepV act dl η (blk Ws 3) Un Vn ![1, 0]) ![ρ, s] = momF Ψ (Gp) 7 := by
  rw [netOut_apply, mlpG_mom7, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hn := n_ne_zero_of i
  rw [net_h2_after]
  simp only [netStepV, netGradV, net_out, net_h2]
  congr 1
  simp only [mlpNetV]
  field_simp

/-- **The program is one SGD step of the executed network.** With the program's arrays as weights (U = [g0, g1],
    W = the hidden matrix, v = g2), on x = (1, 0) and x̄ = (ρ, s): the forward pass gives g0, g3 and the moment
    f = m4; backprop through Wᵀ gives g5; after one SGD step (learning rate η n on U, W, v) the first layer on x̄ is
    h̄1' = hbarNew(g0, g1, g5) (so h̄1' − h̄1 = −η ρ g5 act'(g0)), the second layer is g6 − η m6 δh2, and the
    output is m7. Every width n, every weight value. -/
theorem net_step_eq_program :
    (∀ i, netH1 Un ![1, 0] i = Gp i 0) ∧ (∀ i, netH1 Un ![ρ, s] i = ρ * Gp i 0 + s * Gp i 1) ∧
    (∀ i, netH2 act (blk Ws 3) Un ![1, 0] i = Gp i 3) ∧
    netOut act (blk Ws 3) Un Vn ![1, 0] = momF Ψ (Gp) 4 ∧
    (∀ i, netDx1 act dact dl (blk Ws 3) Un Vn ![1, 0] i = Gp i 5) ∧
    (∀ i, netH1 (netStepU act dact dl η (blk Ws 3) Un Vn ![1, 0]) ![ρ, s] i
      = hbarNew dact ρ s η (Gp i 0) (Gp i 1) (Gp i 5)) ∧
    (∀ i, netH2 act (netStepW act dact dl η (blk Ws 3) Un Vn ![1, 0])
        (netStepU act dact dl η (blk Ws 3) Un Vn ![1, 0]) ![ρ, s] i
      = Gp i 6 - η * momF Ψ (Gp) 6 * dl (momF Ψ (Gp) 4) * Gp i 2 * dact (Gp i 3)) ∧
    netOut act (netStepW act dact dl η (blk Ws 3) Un Vn ![1, 0]) (netStepU act dact dl η (blk Ws 3) Un Vn ![1, 0])
        (netStepV act dl η (blk Ws 3) Un Vn ![1, 0]) ![ρ, s] = momF Ψ (Gp) 7 :=
  ⟨net_h1 act dact dl ρ s η Ws, net_h1bar act dact dl ρ s η Ws, net_h2 act dact dl ρ s η Ws,
    net_out act dact dl ρ s η Ws, net_dx1 act dact dl ρ s η Ws, net_h1_after act dact dl ρ s η Ws,
    net_h2_after act dact dl ρ s η Ws, net_out_after act dact dl ρ s η Ws⟩

end Step

end TensorEngine.Programs.GenX
