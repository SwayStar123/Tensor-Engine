/- A fixed bundle of channels is just a family of scalar REs. Keep both the
   instruction's read set and the PL certificate when building such rows. -/
import TensorEngine.Proofs.AdamNet.ProductRows
import TensorEngine.Proofs.Programs.General.X.MlpTanh

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

open GenX

variable {Tag Vec : Type} {P : Tag → Prop} {d : ℕ}

structure Env (Tag Vec : Type) where
  row : Tag → ℝ
  mom : Tag → ℝ
  vec : Vec → ℝ

structure Env.Joint (ρ : (Fin d → ℝ) → Env Tag Vec) : Prop where
  row : ∀ a, Plx fun x => (ρ x).row a
  mom : ∀ a, Plx fun x => (ρ x).mom a
  vec : ∀ v, Plx fun x => (ρ x).vec v

/-- No new IR constructor. P can be the strict rank cut for the next instruction. -/
structure Code {Tag : Type} (P : Tag → Prop) (Vec : Type) where
  expr : RE Tag Vec
  poly : expr.Poly
  reads : expr.Reads P
  regular : ∀ {m : ℕ} {ρ : (Fin m → ℝ) → Env Tag Vec}, Env.Joint ρ →
    Plx fun x => expr.eval (ρ x).row (ρ x).mom (ρ x).vec

def val (ρ : Env Tag Vec) (e : Code P Vec) : ℝ := e.expr.eval ρ.row ρ.mom ρ.vec

/-- Arbitrary joint inputs, including moments and learned vector parameters. -/
theorem Code.pl {ρ : (Fin d → ℝ) → Env Tag Vec} (e : Code P Vec) (h : Env.Joint ρ) :
    ∃ L p, Limits.PseudoLipschitz (fun x => val (ρ x) e) L p :=
  (e.regular h).pl

def const (r : ℝ) : Code P Vec :=
  ⟨.cst r, trivial, trivial, fun _ => plx_const _⟩

def row (a : Tag) (h : P a) : Code P Vec :=
  ⟨.row a, trivial, h, fun hρ => hρ.row a⟩

def vec (v : Vec) : Code P Vec :=
  ⟨.vpar v, trivial, trivial, fun hρ => hρ.vec v⟩

def mom (a : Tag) (h : P a) : Code P Vec :=
  ⟨.scl (fun x : Fin 1 → ℝ => x 0) (fun _ => a) (.cst 1),
    ⟨(plx_coord (0 : Fin 1)).pl, trivial⟩, ⟨fun _ => h, trivial⟩,
    fun hρ => (hρ.mom a).mul (plx_const 1)⟩

def applyLip {f : ℝ → ℝ} (hf : Lip f) (e : Code P Vec) : Code P Vec :=
  ⟨.lip f e.expr, ⟨hf, e.poly⟩, e.reads, fun h => (e.regular h).comp hf⟩

def total (e : Fin d → Code P Vec) : Code P Vec :=
  ⟨.sum fun j => (e j).expr, fun j => (e j).poly, fun j => (e j).reads,
    fun h => AdamMlp.Plx.sum univ fun j _ => (e j).regular h⟩

instance : Add (Code P Vec) := ⟨fun e f => total ![e, f]⟩
instance : Sub (Code P Vec) := ⟨fun e f => e + applyLip lip_neg f⟩
instance : Mul (Code P Vec) :=
  ⟨fun e f => ⟨e.expr.prod f.expr, e.poly.prod f.poly, ⟨e.reads, f.reads⟩, by
    intro m ρ h
    simp only [RE.eval_prod]
    exact (e.regular h).mul (f.regular h)⟩⟩

section
variable (ρ : Env Tag Vec)

@[simp] lemma val_const (r : ℝ) : val ρ (const (P := P) r) = r := rfl
@[simp] lemma val_row (a : Tag) (h : P a) : val ρ (row a h) = ρ.row a := rfl
@[simp] lemma val_vec (v : Vec) : val ρ (vec (P := P) v) = ρ.vec v := rfl
@[simp] lemma val_mom (a : Tag) (h : P a) : val ρ (mom a h) = ρ.mom a := mul_one _
@[simp] lemma val_applyLip {f : ℝ → ℝ} (hf : Lip f) (e : Code P Vec) :
    val ρ (applyLip hf e) = f (val ρ e) := rfl
@[simp] lemma val_total (e : Fin d → Code P Vec) : val ρ (total e) = ∑ j, val ρ (e j) := rfl
@[simp] lemma val_add (e f : Code P Vec) : val ρ (e + f) = val ρ e + val ρ f := by
  change val ρ (total ![e, f]) = _
  rw [val_total, Fin.sum_univ_two]
  rfl
@[simp] lemma val_sub (e f : Code P Vec) : val ρ (e - f) = val ρ e - val ρ f := by
  change val ρ (e + applyLip lip_neg f) = _
  rw [val_add, val_applyLip, sub_eq_add_neg]
@[simp] lemma val_mul (e f : Code P Vec) : val ρ (e * f) = val ρ e * val ρ f :=
  RE.eval_prod _ _ _ _ _

/-- Fixed linear maps, including transposes, projections and permutations. -/
def linear (A : Fin d → ℝ) (x : Fin d → Code P Vec) : Code P Vec :=
  total fun j => const (A j) * x j

@[simp] lemma val_linear (A : Fin d → ℝ) (x : Fin d → Code P Vec) :
    val ρ (linear A x) = ∑ j, A j * val ρ (x j) := by simp [linear]

end

end TensorEngine.Programs.AdamNet.LocalHead
