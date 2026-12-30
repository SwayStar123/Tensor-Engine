/- The compiler simulates a pass of dense Ops at arbitrary, possibly
   trained, weights. Source execution is by source rank, without tiling. -/
import TensorEngine.Proofs.AdamTile.Compile
import TensorEngine.Proofs.AdamTile.Geometry

noncomputable section

namespace TensorEngine.Programs.AdamTile

open AdamNet Blocks

variable {Tag Mat Vec G : Type} {p q : Mat → ℕ} {n : ℕ}

abbrev Dense (p q : Mat → ℕ) (n : ℕ) := (k : Mat) → Fin (n * p k) → Fin (n * q k) → ℝ

def splitW (W : Dense p q n) (k : Block p q) : Fin n → Fin n → ℝ :=
  tile k.2.1 k.2.2 (W k.1)

abbrev Signal (n : ℕ) := (Fin n → ℝ) × ℝ

def read (r : Tag → Signal n) (w : Vec → Fin n → ℝ) (e : RE Tag Vec) : Fin n → ℝ :=
  fun i => e.eval (fun b => (r b).1 i) (fun b => (r b).2) (fun v => w v i)

def Instr.apply (c : Mat → ℝ) (W : Dense p q n) (x : RE Tag Vec → Fin n → ℝ) :
    Instr p q Tag Vec → Signal n
  | .fwd k a es => (fun i => Ops.linear (c k / Real.sqrt n) (W k)
      (flatIn n (q k) fun j b => x (es b) j) (finProdFinEquiv (i, a)), 0)
  | .bwd k b es => (fun j => Ops.linearT (c k / Real.sqrt n) (W k)
      (flatIn n (p k) fun i a => x (es a) i) (finProdFinEquiv (j, b)), 0)
  | .row e => (x e, 0)
  | .mom e e' => (0, (∑ i, x e i * x e' i) / n)

namespace Rect

variable (R : Rect p q Tag Vec) (W : Dense p q n) (w : Vec → Fin n → ℝ)

def pass (a : Tag) : Signal n :=
  (R.ins a).apply R.gain W (read (fun b =>
    if _h : R.rk b < R.rk a then pass b else 0) w)
termination_by R.rk a

def reW : RE Tag Vec → Fin n → ℝ := read (R.pass W w) w

section Instruction

variable [Fintype G] {A : Net G (Block p q) Vec}

/-- A bundle of square calls and their sum. Proved against any target
    containing the bundle; no assumption on unrelated instructions. -/
theorem instr_eq (ha : A.WF) (c : Mat → ℝ) (f : Tag → G)
    (d : Instr p q Tag Vec) (t : Option (Fin d.arity) → G)
    (ht : ∀ j, A.ins (t j) = d.lower c f t j) (x : RE Tag Vec → Fin n → ℝ)
    (hx : d.All fun e => x e = A.reW (splitW W) w (rename f e)) :
    d.apply c W x = (A.reW (splitW W) w (.row (t none)), A.momW (splitW W) w (t none)) := by
  cases d with
  | fwd k a es =>
    have hh : A.ins (t none) =
        .row (.smul (c k) (.sum fun j : Fin (q k) => .row (t (some j)))) := ht none
    refine Prod.ext (funext fun i => ?_) ?_
    · change Ops.linear _ _ _ _ = A.reW _ _ _ i
      rw [forward, Net.reW_row_row _ _ ha hh]
      change _ = c k * ∑ j : Fin (q k), A.reW _ _ (.row (t (some j))) i
      refine congrArg (c k * ·) (Finset.sum_congr rfl fun b _ => ?_)
      have hb : A.ins (t (some b)) = .fwd ⟨k, a, b⟩ (rename f (es b)) := ht (some b)
      rw [Net.reW_row_fwd _ _ ha hb, hx b]
      rfl
    · change (0 : ℝ) = A.momW _ _ _
      rw [Net.momW, Net.pass_row _ _ hh]
  | bwd k b es =>
    have hh : A.ins (t none) =
        .row (.smul (c k) (.sum fun j : Fin (p k) => .row (t (some j)))) := ht none
    refine Prod.ext (funext fun j => ?_) ?_
    · change Ops.linearT _ _ _ _ = A.reW _ _ _ j
      rw [transpose, Net.reW_row_row _ _ ha hh]
      change _ = c k * ∑ i : Fin (p k), A.reW _ _ (.row (t (some i))) j
      refine congrArg (c k * ·) (Finset.sum_congr rfl fun a _ => ?_)
      have ha' : A.ins (t (some a)) = .bwd ⟨k, a, b⟩ (rename f (es a)) := ht (some a)
      rw [Net.reW_row_bwd _ _ ha ha', hx a]
      rfl
    · change (0 : ℝ) = A.momW _ _ _
      rw [Net.momW, Net.pass_row _ _ hh]
  | row e =>
    have hh : A.ins (t none) = .row (rename f e) := ht none
    refine Prod.ext (funext fun i => ?_) ?_
    · change x e i = A.reW _ _ _ i
      rw [Net.reW_row_row _ _ ha hh]
      exact congrFun hx i
    · change (0 : ℝ) = A.momW _ _ _
      rw [Net.momW, Net.pass_row _ _ hh]
  | mom e e' =>
    have hh : A.ins (t none) = .mom (rename f e) (rename f e') := ht none
    refine Prod.ext (funext fun i => ?_) ?_
    · exact (Net.rowVal_of_mom hh _ _ _).symm
    · change (∑ i, x e i * x e' i) / n = A.momW _ _ _
      rw [Net.momW_mom _ _ ha hh, hx.1, hx.2]

end Instruction

private lemma all_mono {P Q : RE Tag Vec → Prop} (d : Instr p q Tag Vec)
    (h : d.All P) (h' : ∀ e, P e → Q e) : d.All Q := by
  cases d with
  | fwd | bwd => exact fun b => h' _ (h b)
  | row => exact h' _ h
  | mom => exact ⟨h' _ h.1, h' _ h.2⟩

variable [Fintype Tag] {R}

theorem pass_eq (hw : R.WF) (a : Tag) :
    R.pass W w a = (R.compile.reW (splitW W) w (.row (R.main a)),
      R.compile.momW (splitW W) w (R.main a)) := by
  induction hr : R.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rw [pass]
  refine instr_eq W w (compile_wf hw) R.gain R.main (R.ins a) (R.bundle a) (fun _ => rfl) _
    (all_mono _ (hw a) ?_)
  intro e he
  funext i
  unfold read Net.reW Net.ev
  rw [rename_eval]
  refine RE.eval_congr _ (fun b hb => ?_) (fun b hb => ?_) e he
  · simp only [hb, ↓reduceDIte, ih _ (hr ▸ hb) b rfl, Function.comp_apply]
    rfl
  · simp only [hb, ↓reduceDIte, ih _ (hr ▸ hb) b rfl, Function.comp_apply]

theorem reW_eq (hw : R.WF) (e : RE Tag Vec) :
    R.reW W w e = R.compile.reW (splitW W) w (rename R.main e) := by
  funext i
  unfold reW read Net.reW Net.ev
  rw [rename_eval]
  simp only [pass_eq W w hw]
  rfl

end Rect
end TensorEngine.Programs.AdamTile
