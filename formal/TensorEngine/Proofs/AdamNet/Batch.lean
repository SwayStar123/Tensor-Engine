/- A finite stream of deterministic passes as one ordinary AdamNet. Copies
   of the instruction DAG share all weights. Extra constant vectors with
   zero gradient and a single erase each select the active outer products.
   They are registers in the proof, NOT extra parameters in the trainer. -/
import TensorEngine.Proofs.AdamNet.ProductRows
import TensorEngine.Proofs.AttentionLimit.Classes

noncomputable section

namespace TensorEngine.Programs.AdamNet

/-- Step t reads panel t, including a possible final probe after T updates.
    Batch sizes and even instruction DAGs may differ. Initialization, clocks
    and hyperparameters are shared. No width or draw argument to `panel`. -/
structure Batch (T : ℕ) (Tag Mat Vec : Type) [Fintype Tag] where
  panel : Fin (T+1) → Net Tag Mat Vec
  shared : ∀ t, (panel t).β₁ = (panel 0).β₁ ∧ (panel t).β₂ = (panel 0).β₂ ∧
    (panel t).mlr = (panel 0).mlr ∧ (panel t).vlr = (panel 0).vlr ∧
    (panel t).meps = (panel 0).meps ∧ (panel t).veps = (panel 0).veps ∧
    (panel t).vinit = (panel 0).vinit
  wf : ∀ t, (panel t).WF
  poly : ∀ t, (panel t).Poly

namespace Batch

variable {T n : ℕ} {Tag Mat Vec : Type}
abbrev Time (T : ℕ) := Fin (T+1)

def index (T t : ℕ) : Time T := ⟨min t T, by omega⟩

abbrev Row (T : ℕ) (Tag Vec : Type) := RE (Time T × Tag) (Vec ⊕ Time T)

def copy (d : Time T) : RE Tag Vec → Row T Tag Vec
  | .row a => .row (d,a)
  | .vpar v => .vpar (.inl v)
  | .cst c => .cst c
  | .sum es => .sum fun j => copy d (es j)
  | .scl σ m e => .scl σ (fun j => (d,m j)) (copy d e)
  | .lip g e => .lip g (copy d e)
  | .bmul p e f => .bmul p (copy d e) (copy d f)
  | .vmul v e => .vmul (.inl v) (copy d e)

lemma copy_poly (d : Time T) {e : RE Tag Vec} (h : e.Poly) : (copy d e).Poly := by
  induction e with
  | row | vpar | cst => trivial
  | sum _ ih => exact fun j => ih j (h j)
  | scl _ _ _ ih | lip _ _ ih => exact ⟨h.1, ih h.2⟩
  | bmul _ _ _ he hf => exact ⟨h.1, he h.2.1, hf h.2.2⟩
  | vmul _ _ ih => exact ih h

private lemma copy_reads (d : Time T) {e : RE Tag Vec} {P : Time T × Tag → Prop}
    (h : e.Reads (fun a => P (d,a))) : (copy d e).Reads P := by
  induction e with
  | row | vpar | cst => exact h
  | sum _ ih => exact fun j => ih j (h j)
  | scl _ _ _ ih => exact ⟨h.1, ih h.2⟩
  | lip _ _ ih | vmul _ _ ih => exact ih h
  | bmul _ _ _ he hf => exact ⟨he h.1, hf h.2⟩

lemma copy_eval (d : Time T) (e : RE Tag Vec) (u m : Time T × Tag → ℝ)
    (w : Vec ⊕ Time T → ℝ) :
    (copy d e).eval u m w = e.eval (fun a => u (d,a)) (fun a => m (d,a)) (fun v => w (.inl v)) := by
  induction e <;> simp only [copy, RE.eval, *]

def line (d : Time T) : Ins Tag Mat Vec → Ins (Time T × Tag) Mat (Vec ⊕ Time T)
  | .row e => .row (copy d e)
  | .mom e f => .mom (copy d e) (copy d f)
  | .fwd k e => .fwd k (copy d e)
  | .bwd k e => .bwd k (copy d e)

/-- Register d is one through step d. Its difference with the previous
    register is exactly the Kronecker delta. -/
def mask (d : Time T) : Row T Tag Vec :=
  .sum (k := 2) fun i => if i.val = 0 then .vpar (.inr d) else
    if h : 0 < d.val then (RE.cst (-1)).prod (.vpar (.inr ⟨d.val-1, by omega⟩)) else .cst 0

private lemma mask_poly (d : Time T) : (mask (Tag := Tag) (Vec := Vec) d).Poly := by
  unfold mask
  rw [RE.Poly]
  intro i
  split
  · trivial
  split
  · exact RE.Poly.prod trivial trivial
  trivial

lemma mask_eval (d : Time T) (t : ℕ) (u m : Time T × Tag → ℝ) (w : Vec ⊕ Time T → ℝ)
    (hw : ∀ j, w (.inr j) = if t ≤ j.val then 1 else 0) :
    (mask d).eval u m w = if d.val = t then 1 else 0 := by
  by_cases hp : 0 < d.val <;>
    simp [mask, Fin.sum_univ_two, RE.eval, RE.eval_prod, hw, hp] <;>
    split_ifs <;> first | omega | norm_num

variable (g : Time T → Outer Tag Vec)

def slots := (Fintype.equivFin (Σ d, Fin (g d).P)).symm

/-- The mask is on just one side of each outer product. Histories
    are updated once from the sum, never once per example. -/
def gather : Outer (Time T × Tag) (Vec ⊕ Time T) where
  P := Fintype.card (Σ d, Fin (g d).P)
  l := fun j => let z := slots g j; (mask z.1).prod (copy z.1 ((g z.1).l z.2))
  r := fun j => let z := slots g j; copy z.1 ((g z.1).r z.2)

private lemma gather_poly (h : ∀ d, (g d).Poly) : (gather g).Poly := by
  intro j
  let z := slots g j
  exact ⟨(mask_poly z.1).prod (copy_poly _ (h z.1 z.2).1), copy_poly _ (h z.1 z.2).2⟩

variable [Fintype Tag] (B : Batch T Tag Mat Vec)

def union : Net (Time T × Tag) Mat (Vec ⊕ Time T) where
  N := AttnNet.Numbering.ofRank fun a => (B.panel a.1).N.rk a.2
  ins := fun a => line a.1 ((B.panel a.1).ins a.2)
  mgrad := fun k => gather fun d => (B.panel d).mgrad k
  vgrad := Sum.elim (fun v => gather fun d => (B.panel d).vgrad v)
    (fun _ => ⟨0, Fin.elim0, Fin.elim0⟩)
  vinit := Sum.elim (B.panel 0).vinit (fun _ => some 1)
  β₁ := (B.panel 0).β₁
  β₂ := (B.panel 0).β₂
  mlr := (B.panel 0).mlr
  meps := (B.panel 0).meps
  vlr := Sum.elim (B.panel 0).vlr (fun _ => 1)
  veps := Sum.elim (B.panel 0).veps (fun _ => 1)

theorem union_wf : B.union.WF := by
  rintro ⟨d,a⟩
  have h := B.wf d a
  change (line d ((B.panel d).ins a)).Reads (fun b => (B.panel b.1).N.rk b.2 < (B.panel d).N.rk a)
  cases he : (B.panel d).ins a <;> rw [he] at h <;> simp only [line, Ins.Reads]
  all_goals first | exact copy_reads _ h | exact ⟨copy_reads _ h.1, copy_reads _ h.2⟩

theorem union_poly : B.union.Poly := by
  have h := B.poly 0
  refine ⟨h.β₁lo, h.β₁hi, h.β₂pos, h.β₂lt, h.meps, ?_, ?_,
    fun k => gather_poly _ (fun d => (B.poly d).mgrad k), ?_⟩
  · rintro (v|d)
    · exact h.veps v
    exact zero_lt_one
  · rintro ⟨d,a⟩
    have hp := (B.poly d).ins a
    change (line d ((B.panel d).ins a)).Poly
    cases he : (B.panel d).ins a <;> rw [he] at hp <;> simp only [line, Ins.Poly]
    all_goals first | exact copy_poly _ hp | exact ⟨copy_poly _ hp.1, copy_poly _ hp.2⟩
  · rintro (v|d)
    · exact gather_poly _ (fun j => (B.poly j).vgrad v)
    exact fun i => Fin.elim0 i

end Batch

end TensorEngine.Programs.AdamNet
