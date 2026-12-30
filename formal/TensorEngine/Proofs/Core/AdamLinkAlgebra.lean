/- A compositional compiler into LocalHead.Code. R is a uniform code
   witness; D also enforces that a perturbation cannot escape its row.
   Every constructor below supplies code, not just a regularity claim. -/
import TensorEngine.Core.AdamLinkTerms
import TensorEngine.Proofs.Core.AdamLinkEval
import TensorEngine.Proofs.LocalHead.Ports

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Programs AdamNet LocalHead

abbrev Slot := Option Bool × ℕ × ℕ
abbrev Local := Template Slot

class Scope (W : Type) where
  read : W → Slot → ℝ
  active : W → Bool

variable {W : Type} [Scope W]

def see (w : W) : Env Empty Slot := ⟨Empty.elim, Empty.elim, Scope.read w⟩

def R (x : W → ℝ) : Prop := ∃ e : Local, ∀ w, val (see w) e = x w
def D (x : W → ℝ) : Prop := ∃ e : Local, ∀ w, (if Scope.active w then val (see w) e else 0) = x w

variable {x y : W → ℝ}
theorem R.lit (v : ℝ) : R (fun _ : W => v) := ⟨const v,fun _ => rfl⟩
theorem D.zero : D (fun _ : W => 0) := ⟨const 0,fun _ => by simp⟩

theorem R.add (a : R x) (b : R y) : R (fun w => x w + y w) := by
  obtain ⟨e,he⟩ := a
  obtain ⟨f,hf⟩ := b
  exact ⟨e+f,fun w => by rw [val_add,he,hf]⟩

theorem R.sub (a : R x) (b : R y) : R (fun w => x w - y w) := by
  obtain ⟨e,he⟩ := a
  obtain ⟨f,hf⟩ := b
  exact ⟨e-f,fun w => by rw [val_sub,he,hf]⟩

theorem R.mul (a : R x) (b : R y) : R (fun w => x w * y w) := by
  obtain ⟨e,he⟩ := a
  obtain ⟨f,hf⟩ := b
  exact ⟨e*f,fun w => by rw [val_mul,he,hf]⟩

theorem R.lip (a : R x) {f : ℝ → ℝ} (h : GenX.Lip f) : R (fun w => f (x w)) := by
  obtain ⟨e,he⟩ := a
  exact ⟨applyLip h e,fun w => by rw [val_applyLip,he]⟩

theorem R.max (a : R x) (b : R y) : R (fun w => Max.max (x w) (y w)) := by
  convert (a.sub b).lip GenX.lip_relu |>.add b using 1
  funext w
  simp [Ops.relu_real]
  rw [← max_add_add_right,sub_add_cancel,zero_add]

theorem D.add (a : D x) (b : D y) : D (fun w => x w + y w) := by
  obtain ⟨e,he⟩ := a
  obtain ⟨f,hf⟩ := b
  refine ⟨e+f,fun w => ?_⟩
  dsimp only
  rw [← he,← hf,val_add]
  split <;> simp

theorem R.mulD (a : R x) (b : D y) : D (fun w => x w * y w) := by
  obtain ⟨e,he⟩ := a
  obtain ⟨f,hf⟩ := b
  refine ⟨e*f,fun w => ?_⟩
  dsimp only
  rw [← he,← hf,val_mul]
  split <;> simp

theorem D.mul (a : D x) (b : R y) : D (fun w => x w * y w) := by
  simpa only [mul_comm] using b.mulD a

theorem R.neg (a : R x) : R (fun w => -x w) := by simpa using (R.lit (-1)).mul a
theorem D.neg (a : D x) : D (fun w => -x w) := by simpa using (R.lit (-1)).mulD a
theorem R.div (a : R x) (s : ℝ) : R (fun w => x w / s) := by
  simpa only [div_eq_mul_inv] using a.mul (R.lit s⁻¹)
theorem D.div (a : D x) (s : ℝ) : D (fun w => x w / s) := by
  simpa only [div_eq_mul_inv] using a.mul (R.lit s⁻¹)

theorem R.sum {n : ℕ} (f : Fin n → W → ℝ) (h : ∀ i, R (f i)) :
    R (fun w => ∑ i, f i w) := by
  unfold R at h
  choose e he using h
  exact ⟨total e,fun w => by simp [he]⟩

theorem D.sum {n : ℕ} (f : Fin n → W → ℝ) (h : ∀ i, D (f i)) :
    D (fun w => ∑ i, f i w) := by
  unfold D at h
  choose e he using h
  refine ⟨total e,fun w => ?_⟩
  simp_rw [← he]
  split <;> simp_all

theorem R.invRoot {ε : ℝ} (he : 0 < ε) (a : R x) (hx : ∀ w, ε ≤ x w) :
    R (fun w => 1 / Real.sqrt (x w)) := by
  convert (a.sub (R.lit ε)).lip (NormNet.sN_lip he) using 1
  funext w
  rw [NormNet.sN_of_nonneg _ (sub_nonneg.mpr (hx w)),sub_add_cancel]

def Static (z : W → Jet) (c : ℝ) := ∀ w, z w = ⟨c,0,true⟩

structure Reg (z : W → Jet) : Prop where
  val : R fun w => (z w).x
  der : D fun w => (z w).d
  live : ∀ w, (z w).live = true

structure Visible (z : W → Jet) : Prop where
  val : R fun w => (z w).x
  der : D fun w => (z w).d
  on : ∃ b, ∀ w, (z w).live = b

/-- Store a positive mass in log coordinates, retaining its relative
    tangent. A masked entry contributes exactly zero in both passes. -/
structure Mass (z : W → Jet) : Prop where
  log : (∀ w, (z w).x = 0) ∨ ∃ l, R l ∧ ∀ w, (z w).x = Real.exp (l w)
  der : ∃ l, D l ∧ ∀ w, (z w).d = (z w).x * l w

def Good (ε : ℝ) (z : W → Jet) : Grade → Prop
  | .plain => Reg z
  | .constant => ∃ c, Static z c
  | .positive => ∃ c, 0 < c ∧ Static z c
  | .floor => Static z ε
  | .nn => Reg z ∧ ∀ w, 0 ≤ (z w).x
  | .raised => Reg z ∧ ∀ w, ε ≤ (z w).x
  | .raisedRoot => Reg z ∧ R fun w => 1 / (z w).x
  | .peak => R fun w => (z w).x
  | .hole => ∀ w, z w = ⟨0,0,false⟩
  | .masked => Visible z
  | .mass => Mass z
  | .den => True

variable {ε c : ℝ} {a : Grade} {z : W → Jet}

lemma Static.reg (h : Static z c) : Reg z := by
  rw [show z = fun _ => ⟨c,0,true⟩ from funext h]
  exact ⟨R.lit _,D.zero,fun _ => rfl⟩

theorem Good.reg (h : Good ε z a) (ha : a.reg) : Reg z := by
  cases a <;> simp [Grade.reg,Good] at ha h
  · exact h
  · exact h.choose_spec.reg
  · exact h.choose_spec.2.reg
  · exact h.reg
  all_goals exact h.1

theorem Good.fixed (h : Good ε z a) (ha : a.fixed) : ∃ c, Static z c := by
  cases a <;> simp [Grade.fixed,Good] at ha h
  · exact h
  · exact ⟨_,h.choose_spec.2⟩
  · exact ⟨_,h⟩

theorem Good.visible (h : Good ε z a) (ha : a.visible) : Visible z := by
  simp [Grade.visible] at ha
  rcases ha with hr|rfl
  · have u := h.reg hr
    exact ⟨u.val,u.der,true,u.live⟩
  · exact h

end TensorEngine.Core.AdamCompile.Link
