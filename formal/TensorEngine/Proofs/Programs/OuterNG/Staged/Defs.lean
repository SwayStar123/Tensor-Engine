import TensorEngine.Proofs.Programs.OuterAS.Primitive

/-! Prefix slots and dependence of realized rows on their draw. -/

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d : ℕ}

lemma mapSlot_comp {a b e : ℕ} (f : Fin a → Fin b) (g : Fin b → Fin e) (j : Fin (a + a)) :
    mapSlot g (mapSlot f j) = mapSlot (g ∘ f) j := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
    simp only [mapSlot, Fin.addCases_left, Fin.addCases_right, Function.comp_apply]

variable (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n : ℕ}

theorem rows_mapSlot (x : PrimitiveDraw M V n) {k K : ℕ} (h : k ≤ K) (α : Fin n) (j : Fin (k + k)) :
    P.rows K c x α (mapSlot (Fin.castLE h) j) = P.rows k c x α j := by
  induction K, h using Nat.le_induction with
  | base =>
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
      simp only [mapSlot, Fin.addCases_left, Fin.addCases_right, Fin.castLE_rfl, id_eq]
  | succ K hk ih =>
    rw [show mapSlot (Fin.castLE (hk.trans K.le_succ)) j = mapSlot Fin.castSucc (mapSlot (Fin.castLE hk) j) by
      rw [mapSlot_comp]
      rfl, rows_succ, next_mapSlot, ih]

/-- Rows written to the slot of a register: the register of that line. -/
theorem rows_reg_slot (x : PrimitiveDraw M V n) {K : ℕ} (j : Fin K) (α : Fin n) :
    P.rows K c x α (Fin.natAdd K j) = (P.line j).reg c (P.rows j c x) α := by
  have hj : (j : ℕ) + 1 ≤ K := j.isLt
  have hslot : (Fin.natAdd K j : Fin (K + K)) = mapSlot (Fin.castLE hj) (Fin.natAdd (j + 1) (Fin.last j)) := by
    simp only [mapSlot, Fin.addCases_right]
    rfl
  rw [hslot, rows_mapSlot P c x hj, rows_succ, next_last_reg]

/-- Rows read the draw only through the initial vectors and the matrices of the MatMul lines before them. -/
theorem rows_congr_draw {x x' : PrimitiveDraw M V n} {K : ℕ} (h₁ : x.1 = x'.1)
    (h₂ : ∀ k < K, ∀ w t s, P.step k = .matMul w t s → blk x.2 w = blk x'.2 w) : P.rows K c x = P.rows K c x' := by
  induction K with
  | zero => exact funext fun _ => funext fun j => Fin.elim0 j
  | succ K ih =>
    rw [rows_succ, rows_succ, ih fun k hk => h₂ k (hk.trans K.lt_succ_self)]
    have hv (v : Fin n → ℝ) : stepValue (P.step K) x v = stepValue (P.step K) x' v := by
      cases hs : P.step K with
      | register => rfl
      | matMul w t s => simp only [stepValue, h₂ K K.lt_succ_self w t s hs]
      | input u => simp only [stepValue, h₁]
    funext α
    exact congrArg (fun G => Fin.append (Fin.snoc (α := fun _ => ℝ) _ (G α)) _)
      (hv ((P.line K).reg c (P.rows K c x')))

end TensorEngine.Programs.OuterNG
