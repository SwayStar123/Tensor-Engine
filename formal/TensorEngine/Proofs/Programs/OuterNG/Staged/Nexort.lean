/- Staged Def 2.6.1 programs: each matrix's MatMuls are consecutive among the vector instructions (Avgs compile to
   no line, so they may interleave), share one orientation and read only vectors before the first of them.
   Their compiled programs are staged (`staged_prog`), e.g. a 2-layer MLP (`mlp_staged`). -/
import TensorEngine.Proofs.Programs.OuterNG.Interleaved
import TensorEngine.Proofs.Programs.OuterNG.Staged.Defs

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

variable {M V d a b : ℕ}

namespace Nexort

/-- The first line of each matrix's run; the vector count for a matrix not yet used. -/
def first : {a b : ℕ} → Nexort M V d a b → Fin M → ℕ
  | _, _, .init => fun _ => V
  | _, _, .avg N _ => N.first
  | _, _, .matMul (a := a) N W _ _ => fun w => if w ≠ W ∧ N.first w = a then a + 1 else N.first w
  | _, _, .outer (a := a) N _ _ => fun w => if N.first w = a then a + 1 else N.first w

/-- The line after each matrix's run; the vector count for a matrix not yet used. -/
def stop : {a b : ℕ} → Nexort M V d a b → Fin M → ℕ
  | _, _, .init => fun _ => V
  | _, _, .avg N _ => N.stop
  | _, _, .matMul (a := a) N W _ _ => fun w => if w = W ∨ N.first w = a then a + 1 else N.stop w
  | _, _, .outer (a := a) N _ _ => fun w => if N.first w = a then a + 1 else N.stop w

/-- Each matrix's orientation. -/
def flag : {a b : ℕ} → Nexort M V d a b → Fin M → Bool
  | _, _, .init => fun _ => false
  | _, _, .avg N _ => N.flag
  | _, _, .matMul N W t _ => Function.update N.flag W t
  | _, _, .outer N _ _ => N.flag

/-- The staged class: a MatMul by W starts or continues W's run, in its orientation, and reads a vector
    before the run. Backward passes and tied or transposed reuse fail it, and so do uses of one matrix separated by
    another vector instruction even on inputs independent of it (`W x; u = ψ(x); W u`): a limit of this class,
    since such programs can often be reordered. -/
def Staged : {a b : ℕ} → Nexort M V d a b → Prop
  | _, _, .init => True
  | _, _, .avg N _ => N.Staged
  | _, _, .matMul (a := a) N W t x => N.Staged ∧ N.stop W = a ∧ (N.first W < a → N.flag W = t) ∧ x < N.first W
  | _, _, .outer N _ _ => N.Staged

lemma first_le (N : Nexort M V d a b) (w : Fin M) : N.first w ≤ a := by
  induction N with
  | init => exact le_rfl
  | avg N _ ih => exact ih
  | matMul N W t x ih =>
    simp only [first]
    split_ifs <;> omega
  | outer N r ψ ih =>
    simp only [first]
    split_ifs <;> omega

lemma stop_le (N : Nexort M V d a b) (w : Fin M) : N.stop w ≤ a := by
  induction N with
  | init => exact le_rfl
  | avg N _ ih => exact ih
  | matMul N W t x ih =>
    simp only [stop]
    split_ifs <;> omega
  | outer N r ψ ih =>
    simp only [stop]
    split_ifs <;> omega

/-- Vector j sits in line j: its G-var or its register. -/
lemma col_cases (N : Nexort M V d a b) (j : Fin a) : N.col j = Fin.castAdd a j ∨ N.col j = Fin.natAdd a j := by
  induction N with
  | init => exact Or.inl rfl
  | avg N _ ih => exact ih j
  | matMul N W t x ih =>
    refine Fin.lastCases (Or.inl ?_) (fun j => ?_) j
    · simp only [col, Fin.snoc_last]
    · simp only [col, Fin.snoc_castSucc]
      rcases ih j with h | h <;> rw [h] <;>
        simp only [mapSlot, Fin.addCases_left, Fin.addCases_right, true_or, or_true]
  | outer N r ψ ih =>
    refine Fin.lastCases (Or.inr ?_) (fun j => ?_) j
    · simp only [col, Fin.snoc_last]
    · simp only [col, Fin.snoc_castSucc]
      rcases ih j with h | h <;> rw [h] <;>
        simp only [mapSlot, Fin.addCases_left, Fin.addCases_right, true_or, or_true]

private lemma step_setLine {P : PrimitiveProgram M V b} {a k : ℕ} (ℓ : Line M V b a) (hk : k ≠ a) :
    (P.setLine a ℓ).step k = P.step k :=
  congrArg Line.step (setLine_line_of_ne P ℓ hk)

private lemma prog_run (N : Nexort M V d a b) (h : N.PL) (hS : N.Staged) {w : Fin M} {k : ℕ} (h₁ : N.first w ≤ k)
    (h₂ : k < N.stop w) : ∃ s, (N.prog h).step k = .matMul w (N.flag w) s := by
  induction N with
  | init => exact absurd h₂ (not_lt.2 h₁)
  | avg N _ ih => exact ih h hS h₁ h₂
  | @matMul a b N W t x ih =>
    obtain ⟨hS, hstop, hflag, -⟩ := hS
    by_cases hw : w = W
    · subst hw
      simp only [first, stop, ne_eq, not_true_eq_false, false_and, ite_false, true_or, ite_true] at h₁ h₂
      rcases (Nat.lt_succ_iff.1 h₂).lt_or_eq with hk | rfl
      · obtain ⟨s, hs⟩ := ih h hS h₁ (hstop.symm ▸ hk)
        refine ⟨s, ?_⟩
        rw [prog, step_setLine _ hk.ne, hs, hflag (h₁.trans_lt hk), flag, Function.update_self]
      · exact ⟨1, (congrArg Line.step (setLine_line_self _ _ _)).trans (by simp [flag, matMulLine])⟩
    · by_cases ha : N.first w = a
      · simp only [first, ne_eq, hw, not_false_eq_true, ha, and_self, ite_true] at h₁
        simp only [stop, hw, ha, or_true, ite_true] at h₂
        omega
      · simp only [first, ne_eq, hw, not_false_eq_true, ha, and_false, ite_false] at h₁
        simp only [stop, hw, ha, or_self, ite_false] at h₂
        obtain ⟨s, hs⟩ := ih h hS h₁ h₂
        refine ⟨s, ?_⟩
        rw [prog, step_setLine _ (h₂.trans_le (N.stop_le w)).ne, hs, flag, Function.update_of_ne hw]
  | @outer a b N r ψ ih =>
    by_cases ha : N.first w = a
    · simp only [first, ha, ite_true] at h₁
      simp only [stop, ha, ite_true] at h₂
      omega
    · simp only [first, ha, ite_false] at h₁
      simp only [stop, ha, ite_false] at h₂
      obtain ⟨s, hs⟩ := ih h.1 hS h₁ h₂
      exact ⟨s, (step_setLine _ (h₂.trans_le (N.stop_le w)).ne).trans hs⟩

private lemma prog_only (N : Nexort M V d a b) (h : N.PL) {k : ℕ} (hk : k < a) {w : Fin M} {t : Bool} {s : ℝ}
    (hs : (N.prog h).step k = .matMul w t s) : N.first w ≤ k ∧ k < N.stop w := by
  induction N with
  | init =>
    have hi : (initLines (M := M) (V := V) (d := d) k).step = .input ⟨k, hk⟩ := by
      rw [initLines, dite_eq_left hk]
      rfl
    cases hi.symm.trans hs
  | avg N _ ih => exact ih h hk hs
  | @matMul a b N W t' x ih =>
    rcases (Nat.lt_succ_iff.1 hk).lt_or_eq with hk | rfl
    · obtain ⟨h₁, h₂⟩ := ih h hk ((step_setLine _ hk.ne).symm.trans hs)
      have ha : N.first w ≠ a := (h₁.trans_lt hk).ne
      simp only [first, stop, ne_eq, ha, and_false, ite_false]
      exact ⟨h₁, by split_ifs <;> omega⟩
    · have hw : w = W := (PrimitiveStep.matMul.inj
        (hs.symm.trans ((congrArg Line.step (setLine_line_self _ _ _)).trans rfl))).1
      subst hw
      simp only [first, stop, ne_eq, not_true_eq_false, false_and, ite_false, true_or, ite_true]
      exact ⟨N.first_le w, Nat.lt_succ_self _⟩
  | @outer a b N r ψ ih =>
    rcases (Nat.lt_succ_iff.1 hk).lt_or_eq with hk | rfl
    · obtain ⟨h₁, h₂⟩ := ih h.1 hk ((step_setLine _ hk.ne).symm.trans hs)
      have ha : N.first w ≠ a := (h₁.trans_lt hk).ne
      simp only [first, stop, ha, ite_false]
      exact ⟨h₁, h₂⟩
    · cases hs.symm.trans (congrArg Line.step (setLine_line_self _ _ _))

/-- A line's kernel reads only the slots of the lines before s. -/
private def Reads {k : ℕ} (ℓ : Line M V b k) (s : ℕ) : Prop :=
  ∀ (h : s ≤ k) c R Rs, ℓ.kernel c R Rs =
    ℓ.kernel c (pad (R ∘ mapSlot (Fin.castLE h))) fun l => pad (Rs l ∘ mapSlot (Fin.castLE h))

private lemma pad_comp_mapSlot {s k : ℕ} (h : s ≤ k) (R : Fin (k + k) → ℝ) (i : Fin (s + s)) :
    pad (R ∘ mapSlot (Fin.castLE h)) (mapSlot (Fin.castLE h) i) = R (mapSlot (Fin.castLE h) i) := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · simp only [mapSlot, Fin.addCases_left, pad, Fin.append_left]
    rw [dite_eq_left (show (Fin.castLE h i : ℕ) < s from i.isLt), Function.comp_apply, mapSlot, Fin.addCases_left]
    rfl
  · simp only [mapSlot, Fin.addCases_right, pad, Fin.append_right]
    rw [dite_eq_left (show (Fin.castLE h i : ℕ) < s from i.isLt), Function.comp_apply, mapSlot, Fin.addCases_right]
    rfl

private lemma reads_vacuous {k s : ℕ} (ℓ : Line M V b k) (hs : k < s) : Reads ℓ s :=
  fun h => absurd hs (not_lt.2 h)

private lemma prog_reads (N : Nexort M V d a b) (h : N.PL) (hS : N.Staged) {w : Fin M} {k : ℕ}
    (h₂ : k < N.stop w) : Reads ((N.prog h).line k) (N.first w) := by
  induction N with
  | init => exact reads_vacuous _ h₂
  | avg N _ ih => exact fun h₁ c => ih h hS h₂ h₁ (Fin.tail c)
  | @matMul a b N W t x ih =>
    obtain ⟨hS, hstop, -, hx⟩ := hS
    by_cases hw : w = W
    · subst hw
      simp only [first, stop, ne_eq, not_true_eq_false, false_and, ite_false, true_or, ite_true] at h₂ ⊢
      rcases (Nat.lt_succ_iff.1 h₂).lt_or_eq with hk | rfl
      · rw [prog, setLine_line_of_ne _ _ hk.ne]
        exact ih h hS (hstop.symm ▸ hk)
      · rw [prog, setLine_line_self]
        intro h₁ c R Rs
        change R (N.col x) = pad (R ∘ mapSlot (Fin.castLE h₁)) (N.col x)
        rcases N.col_cases x with hc | hc
        · rw [hc, show Fin.castAdd k x = mapSlot (Fin.castLE h₁) (Fin.castAdd _ ⟨x, hx⟩) by
            simp only [mapSlot, Fin.addCases_left]
            rfl, pad_comp_mapSlot]
        · rw [hc, show Fin.natAdd k x = mapSlot (Fin.castLE h₁) (Fin.natAdd _ ⟨x, hx⟩) by
            simp only [mapSlot, Fin.addCases_right]
            rfl, pad_comp_mapSlot]
    · by_cases ha : N.first w = a
      · simp only [first, ne_eq, hw, not_false_eq_true, ha, and_self, ite_true]
        simp only [stop, hw, ha, or_true, ite_true] at h₂
        exact reads_vacuous _ (by omega)
      · simp only [first, ne_eq, hw, not_false_eq_true, ha, and_false, ite_false]
        simp only [stop, hw, ha, or_self, ite_false] at h₂
        rw [prog, setLine_line_of_ne _ _ (h₂.trans_le (N.stop_le w)).ne]
        exact ih h hS h₂
  | @outer a b N r ψ ih =>
    by_cases ha : N.first w = a
    · simp only [first, ha, ite_true]
      simp only [stop, ha, ite_true] at h₂
      exact reads_vacuous _ (by omega)
    · simp only [first, ha, ite_false]
      simp only [stop, ha, ite_false] at h₂
      rw [prog, setLine_line_of_ne _ _ (h₂.trans_le (N.stop_le w)).ne]
      exact ih h.1 hS h₂

/-- A staged program compiles to a staged primitive program, W's run being the lines [first W, stop W). -/
theorem staged_prog (N : Nexort M V d a b) (h : N.PL) (hS : N.Staged) : OuterNG.Staged (N.prog h) a :=
  ⟨{ start := N.first
     stop := N.stop
     flag := N.flag
     stop_le := N.stop_le
     run := fun _ _ h₁ h₂ => prog_run N h hS h₁ h₂
     only := fun _ hk _ _ _ hs => prog_only N h hk hs
     masked := fun _ _ h₁ h₂ => prog_reads N h hS h₂ h₁ }⟩

/-- A 2-layer MLP with scalar feedback and a reused matrix: h₁ = W₀x, the Avg of h₁ appended to the scalars,
    h₂ = ψ(x, h₁; Avg h₁, c), then W₁ᵀ applied to h₂ and to h₁ in turn. -/
def mlp (ψ : (Fin (2 + (d + 1)) → ℝ) → ℝ) : Nexort 2 1 d 5 (d + 1) :=
  ((((Nexort.init.matMul 0 false 0).avg 1).outer 0 ψ).matMul 1 true 2).matMul 1 true 1

/-- The 2-layer MLP is staged, and so is its compiled program. -/
theorem mlp_staged (ψ : (Fin (2 + (d + 1)) → ℝ) → ℝ) :
    (mlp ψ).Staged ∧ ∀ h : (mlp ψ).PL, OuterNG.Staged ((mlp ψ).prog h) 5 := by
  have hS : (mlp ψ).Staged := by
    simp [mlp, Staged, first, stop, flag]
  exact ⟨hS, fun h => staged_prog _ h hS⟩

end Nexort

end TensorEngine.Programs.OuterNG
