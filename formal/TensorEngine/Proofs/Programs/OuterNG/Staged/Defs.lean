/- Staged primitive programs (task 136, G10 S7 §2.4): every matrix is used by one run of consecutive MatMul lines in
   one orientation, and each register of a run reads only the slots of the lines before the run. A run has no other
   line inside: Avgs compile to no line (`replayPrefix` keeps every line) and the initial vectors to the first V
   lines, before every MatMul. Rows then read a matrix only if its run starts before them (`Stage.rows_congr`), and a
   run's registers read only the rows at the run's start (`Stage.run_reg_eq`). -/
import Mathlib.Data.Fin.Tuple.Sort
import TensorEngine.Proofs.Programs.OuterAS.Primitive

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d : ℕ}

/-- The slots of a lines inside the slots of k lines (G-vars first, registers second), the slots of lines ≥ a set to
    zero. -/
def pad {a k : ℕ} (R : Fin (a + a) → ℝ) : Fin (k + k) → ℝ :=
  Fin.append (fun j : Fin k => if hj : (j : ℕ) < a then R (Fin.castAdd a ⟨j, hj⟩) else 0)
    (fun j : Fin k => if hj : (j : ℕ) < a then R (Fin.natAdd a ⟨j, hj⟩) else 0)

/-- Runs witnessing that a program is staged below line K: the MatMul lines of matrix w below K are exactly the lines
    start w ≤ k < stop w, all with orientation flag w, and each of their kernels reads only the slots of the lines
    before start w (in its own row and in every summed row; "reads" is semantic, per the s6 referee's M5). -/
structure Stage (P : PrimitiveProgram M V d) (K : ℕ) where
  start : Fin M → ℕ
  stop : Fin M → ℕ
  flag : Fin M → Bool
  stop_le : ∀ w, stop w ≤ K
  run : ∀ w k, start w ≤ k → k < stop w → ∃ s, P.step k = .matMul w (flag w) s
  only : ∀ k < K, ∀ w t s, P.step k = .matMul w t s → start w ≤ k ∧ k < stop w
  masked : ∀ w k (h : start w ≤ k), k < stop w → ∀ c R Rs, P.kernel c k R Rs =
    P.kernel c k (pad (R ∘ mapSlot (Fin.castLE h))) fun l => pad (Rs l ∘ mapSlot (Fin.castLE h))

/-- The class of the vector rate on Setup 2.6.4: one run per matrix, no transposed reuse, acyclic feeding. -/
def PrimitiveProgram.Staged (P : PrimitiveProgram M V d) (K : ℕ) : Prop := Nonempty (Stage P K)

lemma mapSlot_comp {a b e : ℕ} (f : Fin a → Fin b) (g : Fin b → Fin e) (j : Fin (a + a)) :
    mapSlot g (mapSlot f j) = mapSlot (g ∘ f) j := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
    simp only [mapSlot, Fin.addCases_left, Fin.addCases_right, Function.comp_apply]

variable (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n : ℕ}

/-- The rows at line K, read at the slots of line k ≤ K, are the rows at line k. -/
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

namespace Stage

variable {P} {K : ℕ} (S : Stage P K)

/-- Every MatMul line below K has its matrix's orientation. -/
theorem flag_eq {k : ℕ} (hk : k < K) {w : Fin M} {t : Bool} {s : ℝ} (h : P.step k = .matMul w t s) :
    t = S.flag w := by
  obtain ⟨h₁, h₂⟩ := S.only k hk w t s h
  obtain ⟨s', hs'⟩ := S.run w k h₁ h₂
  rw [h] at hs'
  exact (PrimitiveStep.matMul.inj hs').2.1

/-- The rows at line a ≤ K read the draw only through the initial vectors and the matrices whose runs start
    before a. -/
theorem rows_congr {x x' : PrimitiveDraw M V n} {a : ℕ} (ha : a ≤ K) (h₁ : x.1 = x'.1)
    (h₂ : ∀ w, S.start w < a → blk x.2 w = blk x'.2 w) : P.rows a c x = P.rows a c x' :=
  rows_congr_draw P c h₁ fun k hk w t s hs => h₂ w ((S.only k (hk.trans_le ha) w t s hs).1.trans_lt hk)

/-- A run's registers read only the rows at the run's start. -/
theorem run_reg_eq (x : PrimitiveDraw M V n) {w : Fin M} {k : ℕ} (h₁ : S.start w ≤ k) (h₂ : k < S.stop w) :
    (P.line k).reg c (P.rows k c x) = (P.line k).reg c fun α => pad (P.rows (S.start w) c x α) := by
  obtain ⟨s, hs⟩ := S.run w k h₁ h₂
  have hrow (α : Fin n) : P.rows k c x α ∘ mapSlot (Fin.castLE h₁) = P.rows (S.start w) c x α :=
    funext (rows_mapSlot P c x h₁ α)
  funext α
  simp only [Line.reg, PrimitiveProgram.line, hs, stepKernel]
  congr 1
  refine Finset.sum_congr rfl fun β _ => ?_
  rw [S.masked w k h₁ h₂]
  simp only [hrow]

/-- A run line's G-var is the run's matrix, in the run's orientation, applied to a register read from the rows at the
    run's start. -/
theorem rows_run (x : PrimitiveDraw M V n) {w : Fin M} {k : ℕ} (h₁ : S.start w ≤ k) (h₂ : k < S.stop w) :
    ∃ s, ∀ α, P.rows K c x α (Fin.castAdd K ⟨k, h₂.trans_le (S.stop_le w)⟩) =
      stepValue (.matMul w (S.flag w) s) x ((P.line k).reg c fun β => pad (P.rows (S.start w) c x β)) α := by
  obtain ⟨s, hs⟩ := S.run w k h₁ h₂
  have hk : k + 1 ≤ K := h₂.trans_le (S.stop_le w)
  refine ⟨s, fun α => ?_⟩
  have hslot : (Fin.castAdd K ⟨k, hk⟩ : Fin (K + K)) = mapSlot (Fin.castLE hk) (Fin.castAdd (k + 1) (Fin.last k)) := by
    simp only [mapSlot, Fin.addCases_left]
    rfl
  rw [hslot, rows_mapSlot P c x hk, rows_succ, next_last_gvar, ← S.run_reg_eq c x h₁ h₂]
  simp only [PrimitiveProgram.line, hs]

/-- The labels sorted by the start of their runs. -/
def order : Equiv.Perm (Fin M) := Tuple.sort S.start

/-- A label whose run starts earlier comes earlier in `order`. -/
theorem lt_of_start_lt {i j : Fin M} (h : S.start (S.order i) < S.start (S.order j)) : i < j :=
  lt_of_not_ge fun hji => h.not_ge (Tuple.monotone_sort S.start hji)

end Stage

end TensorEngine.Programs.OuterNG
