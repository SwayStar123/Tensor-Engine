/- The AdamNet IR: a network trained by the shipped Adam, as data, and its semantics at width n.

   Instructions are labelled by a finite type `Tag`, numbered by an `AttnNet.Numbering` whose rank orders the
   dependencies (`Net.WF`); the same instructions run at every step. An instruction is a use of an n x n matrix
   (W e/√n or Wᵀ e/√n), a named row, or a moment ⟨e, e'⟩_n, where e, e' are row expressions (`RE`). Backward rows are
   n times the network's signals, so every row is Θ(1). The gradient of a matrix is Σ_p l_p ⊗ r_p/(n√n), that of a
   vector parameter (embedding column, readout column, norm gain) Σ_p l_p ⊙ r_p/n. Every group takes one shipped Adam
   step per t (`matrixStep`: bias corrected, ε outside the root) at the Lean gauge's rates: matrices lr η/√n, eps
   ε/(n√n); vectors lr η, eps ε/n (`Net.run`). -/
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.AttentionLimit.LinProg

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam
open Limits (PseudoLipschitz)

/-- Row expressions: the value of a row at one coordinate and one step. -/
inductive RE (Tag Vec : Type) : Type
  /-- The row of instruction a. -/
  | row (a : Tag)
  /-- Vector parameter v. -/
  | vpar (v : Vec)
  | cst (c : ℝ)
  | sum {k : ℕ} (es : Fin k → RE Tag Vec)
  /-- σ of the moments of the instructions ms, times e (softmax weights, norm scales, loss derivatives). -/
  | scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tag) (e : RE Tag Vec)
  /-- g(e) for a Lipschitz g (activations). -/
  | lip (g : ℝ → ℝ) (e : RE Tag Vec)
  /-- g(e) e' for a bounded Lipschitz g (activation derivatives). -/
  | bmul (g : ℝ → ℝ) (e e' : RE Tag Vec)
  /-- A bounded (constant-init) vector parameter times e (norm gains). -/
  | vmul (v : Vec) (e : RE Tag Vec)

/-- Instructions: a matrix use on the row e, forward (W e/√n) or transposed (Wᵀ e/√n); a named row; a moment. -/
inductive Ins (Tag Mat Vec : Type) : Type
  | fwd (k : Mat) (e : RE Tag Vec)
  | bwd (k : Mat) (e : RE Tag Vec)
  | row (e : RE Tag Vec)
  | mom (e e' : RE Tag Vec)

/-- A sum of P outer (matrix) or entrywise (vector) products l_p r_p: a gradient times n√n (matrix) or n (vector). -/
structure Outer (Tag Vec : Type) where
  P : ℕ
  l : Fin P → RE Tag Vec
  r : Fin P → RE Tag Vec

/-- A network: instructions, gradients, vector inits (`some c`: constant c; `none`: iid N(0,1)), Adam's β₁, β₂ and
    per-group base rates and epsilons. -/
structure Net (Tag Mat Vec : Type) [Fintype Tag] where
  N : AttnNet.Numbering Tag
  ins : Tag → Ins Tag Mat Vec
  mgrad : Mat → Outer Tag Vec
  vgrad : Vec → Outer Tag Vec
  vinit : Vec → Option ℝ
  β₁ : ℝ
  β₂ : ℝ
  mlr : Mat → ℝ
  meps : Mat → ℝ
  vlr : Vec → ℝ
  veps : Vec → ℝ

variable {Tag Mat Vec : Type}

namespace RE

/-- The value at rows u, moments m and vector parameters w. -/
def eval (u m : Tag → ℝ) (w : Vec → ℝ) : RE Tag Vec → ℝ
  | row a => u a
  | vpar v => w v
  | cst c => c
  | sum es => ∑ i, (es i).eval u m w
  | scl σ ms e => σ (fun j => m (ms j)) * e.eval u m w
  | lip g e => g (e.eval u m w)
  | bmul g e e' => g (e.eval u m w) * e'.eval u m w
  | vmul v e => w v * e.eval u m w

/-- Every row and moment read is of a tag in P. -/
def Reads (P : Tag → Prop) : RE Tag Vec → Prop
  | row a => P a
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Reads P
  | scl _ ms e => (∀ j, P (ms j)) ∧ e.Reads P
  | lip _ e => e.Reads P
  | bmul _ e e' => e.Reads P ∧ e'.Reads P
  | vmul _ e => e.Reads P

/-- The maps are regular: σ pseudo-Lipschitz, g Lipschitz (and bounded in `bmul`), `vmul` of a bounded parameter. -/
def Reg (bdd : Vec → Prop) : RE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Reg bdd
  | scl σ _ e => (∃ L p, PseudoLipschitz σ L p) ∧ e.Reg bdd
  | lip g e => Lip g ∧ e.Reg bdd
  | bmul g e e' => (∃ B, ∀ x, |g x| ≤ B) ∧ Lip g ∧ e.Reg bdd ∧ e'.Reg bdd
  | vmul v e => bdd v ∧ e.Reg bdd

lemma eval_congr {P : Tag → Prop} {u u' m m' : Tag → ℝ} (w : Vec → ℝ) (hu : ∀ b, P b → u b = u' b)
    (hm : ∀ b, P b → m b = m' b) : ∀ e : RE Tag Vec, e.Reads P → e.eval u m w = e.eval u' m' w
  | row a, h => hu a h
  | vpar _, _ => rfl
  | cst _, _ => rfl
  | sum es, h => Finset.sum_congr rfl fun i _ => eval_congr w hu hm (es i) (h i)
  | scl σ ms e, h => by
      simp only [eval, eval_congr w hu hm e h.2, funext fun j => hm (ms j) (h.1 j)]
  | lip g e, h => by simp only [eval, eval_congr w hu hm e h]
  | bmul g e e', h => by simp only [eval, eval_congr w hu hm e h.1, eval_congr w hu hm e' h.2]
  | vmul v e, h => by simp only [eval, eval_congr w hu hm e h]

end RE

namespace Ins

def Reads (P : Tag → Prop) : Ins Tag Mat Vec → Prop
  | fwd _ e => e.Reads P
  | bwd _ e => e.Reads P
  | row e => e.Reads P
  | mom e e' => e.Reads P ∧ e'.Reads P

def Reg (bdd : Vec → Prop) : Ins Tag Mat Vec → Prop
  | fwd _ e => e.Reg bdd
  | bwd _ e => e.Reg bdd
  | row e => e.Reg bdd
  | mom e e' => e.Reg bdd ∧ e'.Reg bdd

end Ins

def Outer.Reg (bdd : Vec → Prop) (g : Outer Tag Vec) : Prop := ∀ p, (g.l p).Reg bdd ∧ (g.r p).Reg bdd

variable [Fintype Tag] (net : Net Tag Mat Vec)

namespace Net

/-- Every instruction reads rows and moments of strictly smaller rank only. -/
def WF : Prop := ∀ a, (net.ins a).Reads fun b => net.N.rk b < net.N.rk a

/-- The vector parameters with a constant init: Adam keeps them bounded, so `vmul` may multiply by them. -/
def Bdd (v : Vec) : Prop := (net.vinit v).isSome

/-- The regularity hypotheses: 0 ≤ β₁ < 1, 0 < β₂ < 1, every ε > 0, every map of every row expression regular. -/
structure Reg : Prop where
  β₁nonneg : 0 ≤ net.β₁
  β₁lt : net.β₁ < 1
  β₂pos : 0 < net.β₂
  β₂lt : net.β₂ < 1
  meps : ∀ k, 0 < net.meps k
  veps : ∀ v, 0 < net.veps v
  ins : ∀ a, (net.ins a).Reg net.Bdd
  mgrad : ∀ k, (net.mgrad k).Reg net.Bdd
  vgrad : ∀ v, (net.vgrad v).Reg net.Bdd

/-- Group forms supply retention and directions; the program scales their increments by the signed group rates. -/
class EntryPlans (β₁ β₂ : ℝ) (εM : Mat → ℝ) (εV : Vec → ℝ) where
  matrix : Mat → Σ F : MatMap, F.EntryForm
  vector : Vec → Σ f : EntMap, f.EntryForm
  noDecay : Bool
  matrix_keep : noDecay = true → ∀ k, (matrix k).2.c = 1
  vector_keep : noDecay = true → ∀ v, (vector v).2.c = 1

instance (β₁ β₂ : ℝ) (εM : Mat → ℝ) (εV : Vec → ℝ) : EntryPlans β₁ β₂ εM εV where
  matrix k := (AdamMlp.adamPlan ⟨id, id, id, 0, β₁, β₂, εM k⟩).matrix
  vector v := (AdamMlp.adamPlan ⟨id, id, id, 0, β₁, β₂, εV v⟩).readout
  noDecay := true
  matrix_keep := fun _ _ => rfl
  vector_keep := fun _ _ => rfl

abbrev EntryPlan := EntryPlans net.β₁ net.β₂ net.meps net.veps

section Entry

variable [p : net.EntryPlan]

abbrev mCarry (k : Mat) := AdamMlp.carry (p.matrix k).2.c p.noDecay
abbrev vCarry (v : Vec) := AdamMlp.carry (p.vector v).2.c p.noDecay

theorem mCarry_eq (k : Mat) (t : ℕ) (x : ℝ) : net.mCarry k t x = (p.matrix k).2.c ^ t * x :=
  AdamMlp.carry_eq _ _ (fun h => p.matrix_keep h k) _ _

theorem vCarry_eq (v : Vec) (t : ℕ) (x : ℝ) : net.vCarry v t x = (p.vector v).2.c ^ t * x :=
  AdamMlp.carry_eq _ _ (fun h => p.vector_keep h v) _ _

end Entry

/-- Bounded Lipschitz directions and row-language regularity. -/
structure EntryReg [p : net.EntryPlan] : Prop where
  matrix : ∀ k, BddLip (p.matrix k).2.U
  vector : ∀ v, BddLip (p.vector v).2.U
  ins : ∀ a, (net.ins a).Reg net.Bdd
  mgrad : ∀ k, (net.mgrad k).Reg net.Bdd
  vgrad : ∀ v, (net.vgrad v).Reg net.Bdd

/-! ### The rows at one coordinate -/

/-- The rows at one coordinate from the outputs fb of the matrix uses, the moments m and the vector parameters w: a
    row instruction evaluates its expression on the rows of smaller rank, a moment instruction has row 0. -/
def rowVal (fb m : Tag → ℝ) (w : Vec → ℝ) (a : Tag) : ℝ :=
  match net.ins a with
  | .row e => e.eval (fun b => if _h : net.N.rk b < net.N.rk a then rowVal fb m w b else 0) m w
  | .mom _ _ => 0
  | .fwd _ _ => fb a
  | .bwd _ _ => fb a
termination_by net.N.rk a

/-- A row expression at one coordinate. -/
def ev (fb m : Tag → ℝ) (w : Vec → ℝ) (e : RE Tag Vec) : ℝ := e.eval (net.rowVal fb m w) m w

variable {net}

lemma rowVal_of_row {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = e.eval (fun b => if _h : net.N.rk b < net.N.rk a then net.rowVal fb m w b else 0) m w := by
  rw [rowVal]
  simp only [h]

lemma rowVal_of_mom {a : Tag} {e e' : RE Tag Vec} (h : net.ins a = .mom e e') (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = 0 := by
  rw [rowVal]
  simp only [h]

lemma rowVal_of_fwd {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = fb a := by
  rw [rowVal]
  simp only [h]

lemma rowVal_of_bwd {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = fb a := by
  rw [rowVal]
  simp only [h]

/-- Under `WF`, the rows of rank below r read fb and m below rank r only. -/
lemma rowVal_congr (hwf : net.WF) {fb fb' m m' : Tag → ℝ} (w : Vec → ℝ) {r : ℕ}
    (hfb : ∀ b, net.N.rk b < r → fb b = fb' b) (hm : ∀ b, net.N.rk b < r → m b = m' b) :
    ∀ a, net.N.rk a < r → net.rowVal fb m w a = net.rowVal fb' m' w a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  intro ha
  rw [rowVal, rowVal]
  have hR := hwf a
  split
  · next e he =>
      rw [he] at hR
      refine RE.eval_congr w (fun b hb => ?_) (fun b hb => hm b (by omega)) e hR
      simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl (by omega)
  · rfl
  · exact hfb a (h ▸ ha)
  · exact hfb a (h ▸ ha)

lemma ev_congr (hwf : net.WF) {fb fb' m m' : Tag → ℝ} (w : Vec → ℝ) {r : ℕ}
    (hfb : ∀ b, net.N.rk b < r → fb b = fb' b) (hm : ∀ b, net.N.rk b < r → m b = m' b) {e : RE Tag Vec}
    (he : e.Reads fun b => net.N.rk b < r) : net.ev fb m w e = net.ev fb' m' w e :=
  RE.eval_congr w (fun b hb => rowVal_congr hwf w hfb hm b hb) hm e he

/-- A row instruction is its expression. -/
lemma rowVal_row (hwf : net.WF) {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = net.ev fb m w e := by
  have hR := hwf a
  rw [h] at hR
  rw [rowVal_of_row h]
  exact RE.eval_congr w (fun b hb => by simp only [hb, ↓reduceDIte]) (fun _ _ => rfl) e hR

variable (net)

/-! ### Width n -/

variable {n : ℕ}

/-- One forward-backward pass at width n, matrices W, vector parameters w (rank recursion): the output of each
    matrix use and each moment ⟨e, e'⟩_n (0 otherwise). -/
def pass (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (a : Tag) : (Fin n → ℝ) × ℝ :=
  let fb : Tag → Fin n → ℝ := fun b => if _h : net.N.rk b < net.N.rk a then (pass W w b).1 else 0
  let m : Tag → ℝ := fun b => if _h : net.N.rk b < net.N.rk a then (pass W w b).2 else 0
  let x : RE Tag Vec → Fin n → ℝ := fun e i => net.ev (fun b => fb b i) m (fun v => w v i) e
  match net.ins a with
  | .fwd k e => (Ops.linear (1 / Real.sqrt n) (W k) (x e), 0)
  | .bwd k e => (Ops.linearT (1 / Real.sqrt n) (W k) (x e), 0)
  | .row _ => (0, 0)
  | .mom e e' => (0, (∑ i, x e i * x e' i) / n)
termination_by net.N.rk a

/-- The outputs of the matrix uses. -/
def fbW (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (b : Tag) : Fin n → ℝ := (net.pass W w b).1

/-- The moments. -/
def momW (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (b : Tag) : ℝ := (net.pass W w b).2

/-- A row expression at width n. -/
def reW (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (e : RE Tag Vec) : Fin n → ℝ :=
  fun i => net.ev (fun b => net.fbW W w b i) (net.momW W w) (fun v => w v i) e

/-- n√n times the gradient of matrix k: Σ_p l_p ⊗ r_p. -/
def mOuterW (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (k : Mat) (i j : Fin n) : ℝ :=
  ∑ p, net.reW W w ((net.mgrad k).l p) i * net.reW W w ((net.mgrad k).r p) j

/-- n times the gradient of vector parameter v: Σ_p l_p ⊙ r_p. -/
def vOuterW (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (v : Vec) (i : Fin n) : ℝ :=
  ∑ p, net.reW W w ((net.vgrad v).l p) i * net.reW W w ((net.vgrad v).r p) i

variable {net}

section Pass

variable (hwf : net.WF) (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) {a : Tag}
include hwf

/-- The expression of instruction a read inside the pass is its width-n value. -/
lemma pass_x {e : RE Tag Vec} (he : e.Reads fun b => net.N.rk b < net.N.rk a) (i : Fin n) :
    net.ev (fun b => (if _h : net.N.rk b < net.N.rk a then (net.pass W w b).1 else 0) i)
      (fun b => if _h : net.N.rk b < net.N.rk a then (net.pass W w b).2 else 0) (fun v => w v i) e =
      net.reW W w e i :=
  ev_congr hwf _ (fun b hb => by simp only [hb, ↓reduceDIte, fbW]) (fun b hb => by simp only [hb, ↓reduceDIte, momW]) he

lemma pass_fwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) :
    net.pass W w a = (Ops.linear (1 / Real.sqrt n) (W k) (net.reW W w e), 0) := by
  have hR := hwf a
  rw [h] at hR
  rw [pass]
  simp only [h]
  exact congrArg (fun x => (Ops.linear (1 / Real.sqrt n) (W k) x, (0 : ℝ))) (funext (pass_x hwf W w hR))

lemma pass_bwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) :
    net.pass W w a = (Ops.linearT (1 / Real.sqrt n) (W k) (net.reW W w e), 0) := by
  have hR := hwf a
  rw [h] at hR
  rw [pass]
  simp only [h]
  exact congrArg (fun x => (Ops.linearT (1 / Real.sqrt n) (W k) x, (0 : ℝ))) (funext (pass_x hwf W w hR))

lemma pass_mom {e e' : RE Tag Vec} (h : net.ins a = .mom e e') :
    net.pass W w a = (0, (∑ i, net.reW W w e i * net.reW W w e' i) / n) := by
  have hR := hwf a
  rw [h] at hR
  rw [pass]
  simp only [h, pass_x hwf W w hR.1, pass_x hwf W w hR.2]

omit hwf in
lemma pass_row {e : RE Tag Vec} (h : net.ins a = .row e) : net.pass W w a = (0, 0) := by
  rw [pass]
  simp only [h]

end Pass

section Read

variable (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ)

lemma reW_sum {k : ℕ} (es : Fin k → RE Tag Vec) (i : Fin n) :
    net.reW W w (.sum es) i = ∑ j, net.reW W w (es j) i := rfl

lemma reW_sum2 (e₁ e₂ : RE Tag Vec) (i : Fin n) :
    net.reW W w (.sum ![e₁, e₂]) i = net.reW W w e₁ i + net.reW W w e₂ i := by
  rw [reW_sum, Fin.sum_univ_two]
  rfl

lemma reW_sum3 (e₁ e₂ e₃ : RE Tag Vec) (i : Fin n) :
    net.reW W w (.sum ![e₁, e₂, e₃]) i = net.reW W w e₁ i + net.reW W w e₂ i + net.reW W w e₃ i := by
  rw [reW_sum, Fin.sum_univ_three]
  rfl

lemma reW_scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tag) (e : RE Tag Vec) (i : Fin n) :
    net.reW W w (.scl σ ms e) i = σ (fun j => net.momW W w (ms j)) * net.reW W w e i := rfl

lemma reW_bmul (g : ℝ → ℝ) (e e' : RE Tag Vec) (i : Fin n) :
    net.reW W w (.bmul g e e') i = g (net.reW W w e i) * net.reW W w e' i := rfl

lemma reW_vmul (v : Vec) (e : RE Tag Vec) (i : Fin n) : net.reW W w (.vmul v e) i = w v i * net.reW W w e i := rfl

lemma reW_cst (r : ℝ) (i : Fin n) : net.reW W w (.cst r) i = r := rfl

variable (hwf : net.WF) {a : Tag}
include hwf

lemma reW_row_row {e : RE Tag Vec} (h : net.ins a = .row e) (i : Fin n) :
    net.reW W w (.row a) i = net.reW W w e i :=
  rowVal_row hwf h _ _ _

lemma reW_row_fwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) :
    net.reW W w (.row a) = Ops.linear (1 / Real.sqrt n) (W k) (net.reW W w e) := by
  funext i
  show net.rowVal _ _ _ a = _
  rw [rowVal, h]
  show net.fbW W w a i = _
  rw [fbW, pass_fwd hwf W w h]

lemma reW_row_bwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) :
    net.reW W w (.row a) = Ops.linearT (1 / Real.sqrt n) (W k) (net.reW W w e) := by
  funext i
  show net.rowVal _ _ _ a = _
  rw [rowVal, h]
  show net.fbW W w a i = _
  rw [fbW, pass_bwd hwf W w h]

lemma momW_mom {e e' : RE Tag Vec} (h : net.ins a = .mom e e') :
    net.momW W w a = (∑ i, net.reW W w e i * net.reW W w e' i) / n := by
  rw [momW, pass_mom hwf W w h]

end Read

/-! ### Training: the shipped Adam on every group -/

variable (net)

/-- The Adam configuration of a group with epsilon ε (`adS` and `matrixStep` read β₁, β₂, ε only). -/
def acfg (ε : ℝ) : AdamMlp.Cfg := ⟨id, id, id, 0, net.β₁, net.β₂, ε⟩

end Net

/-- Σ_(s<t) adS(g_0, ..., g_s): the accumulated Adam update of a gradient history. -/
def accUpd (c : AdamMlp.Cfg) (t : ℕ) (g : ℕ → ℝ) : ℝ := ∑ s : Fin t, AdamMlp.adS c fun r : Fin (s + 1) => g r

/-- The increments of an entry over a prefix of a gradient stream. -/
def entrySum (d : ℝ) (keep : Bool) (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ) (t : ℕ) (g : ℕ → ℝ) : ℝ :=
  ∑ s : Fin t, AdamMlp.carry d keep (t - 1 - s) (U s (fun r => g r))

lemma entrySum_congr (d : ℝ) (keep : Bool) (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ)
    {t : ℕ} {g g' : ℕ → ℝ} (h : ∀ r < t, g r = g' r) : entrySum d keep U t g = entrySum d keep U t g' :=
  Finset.sum_congr rfl fun s _ => congrArg (AdamMlp.carry d keep (t - 1 - s) ∘ U s)
    (funext fun r => h r (r.isLt.trans_le s.isLt))

namespace Net

section MatrixSum

variable [p : net.EntryPlan]

/-- The accumulated increment of a hidden entry of matrix k. -/
def mAcc (k : Mat) (t : ℕ) (g : ℕ → ℝ) : ℝ :=
  entrySum (p.matrix k).2.c p.noDecay (p.matrix k).2.U t g

/-- The accumulated increment of vector group v. -/
def vAcc (v : Vec) (t : ℕ) (g : ℕ → ℝ) : ℝ :=
  entrySum (p.vector v).2.c p.noDecay (p.vector v).2.U t g

end MatrixSum

@[simp] theorem mAcc_adam (k : Mat) (t : ℕ) (g : ℕ → ℝ) :
    net.mAcc k t g = accUpd (net.acfg (net.meps k)) t g := rfl

@[simp] theorem vAcc_adam (v : Vec) (t : ℕ) (g : ℕ → ℝ) :
    net.vAcc v t g = accUpd (net.acfg (net.veps v)) t g := rfl

@[simp] theorem mCarry_adam (k : Mat) (t : ℕ) (x : ℝ) : net.mCarry k t x = x := rfl
@[simp] theorem vCarry_adam (v : Vec) (t : ℕ) (x : ℝ) : net.vCarry v t x = x := rfl

end Net

lemma accUpd_congr (c : AdamMlp.Cfg) {t : ℕ} {g g' : ℕ → ℝ} (h : ∀ r < t, g r = g' r) : accUpd c t g = accUpd c t g' :=
  Finset.sum_congr rfl fun s _ => congrArg (AdamMlp.adS c) (funext fun r => h r (by omega))

variable (Mat Vec) in
/-- The weights and Adam moments of every group; a vector parameter is an n x 1 matrix. -/
structure State (n : ℕ) where
  mat : Mat → MatrixState n n
  vec : Vec → MatrixState n 1

namespace State

variable {n : ℕ} (S : State Mat Vec n)

def W : Mat → Fin n → Fin n → ℝ := fun k => (S.mat k).weight
def w : Vec → Fin n → ℝ := fun v i => (S.vec v).weight i 0

end State

namespace Net

variable {n : ℕ}

/-- The initial vector parameters: the constant inits, g for the others. -/
def initVec (g : Vec → Fin n → ℝ) (v : Vec) : Fin n → ℝ :=
  match net.vinit v with
  | some c => fun _ => c
  | none => g v

def init (W₀ : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ) : State Mat Vec n where
  mat := fun k => matrixInit (W₀ k)
  vec := fun v => matrixInit fun i _ => net.initVec g v i

/-- One shipped Adam step s on every group: matrices lr η/√n, eps ε/(n√n); vectors lr η, eps ε/n. -/
def step (s : ℕ) (S : State Mat Vec n) : State Mat Vec n where
  mat := fun k => matrixStep (net.acfg (net.meps k / (n * Real.sqrt n))) (net.mlr k / Real.sqrt n) s
    (fun i j => net.mOuterW S.W S.w k i j / (n * Real.sqrt n)) (S.mat k)
  vec := fun v => matrixStep (net.acfg (net.veps v / n)) (net.vlr v) s (fun i _ => net.vOuterW S.W S.w v i / n)
    (S.vec v)

/-- t Adam steps from the matrices W₀ and the free vector inits g. -/
def run (W₀ : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ) : ℕ → State Mat Vec n
  | 0 => net.init W₀ g
  | t + 1 => net.step t (run W₀ g t)

end Net

/-- Check of the semantics: the forward pass of the one-layer network f = ⟨R, act(W E/√n)⟩_n as three instructions
    (gradients omitted) is the `Ops` network. -/
example (act : ℝ → ℝ) {n : ℕ} (W : Unit → Fin n → Fin n → ℝ) (w : Bool → Fin n → ℝ) :
    let net : Net (Fin 3) Unit Bool :=
      { N := ⟨Fin.val, Fin.val, Fin.val_injective, fun a => by simp, fun _ _ h => h⟩
        ins := ![.fwd () (.vpar false), .row (.lip act (.row 0)), .mom (.vpar true) (.row 1)]
        mgrad := fun _ => ⟨0, Fin.elim0, Fin.elim0⟩
        vgrad := fun _ => ⟨0, Fin.elim0, Fin.elim0⟩
        vinit := fun _ => none
        β₁ := 0
        β₂ := 0
        mlr := fun _ => 0
        meps := fun _ => 0
        vlr := fun _ => 0
        veps := fun _ => 0 }
    net.momW W w 2 = (∑ i, w true i * act (Ops.linear (1 / Real.sqrt n) (W ()) (w false) i)) / n := by
  intro net
  have hwf : net.WF := by
    intro a
    fin_cases a <;> simp [net, Ins.Reads, RE.Reads]
  have h0 : net.fbW W w 0 = Ops.linear (1 / Real.sqrt n) (W ()) (w false) := by
    rw [Net.fbW, Net.pass_fwd hwf W w (a := 0) (k := ()) (e := .vpar false) rfl]
    rfl
  have h1 : ∀ i, net.reW W w (.row 1) i = act (Ops.linear (1 / Real.sqrt n) (W ()) (w false) i) := fun i => by
    rw [← h0, Net.reW, Net.ev, RE.eval, Net.rowVal_row hwf (a := 1) (e := .lip act (.row 0)) rfl, Net.ev, RE.eval,
      RE.eval, Net.rowVal]
    rfl
  rw [Net.momW, Net.pass_mom hwf W w (e := .vpar true) (e' := .row 1) rfl]
  simp only [h1]
  rfl

end TensorEngine.Programs.AdamNet
