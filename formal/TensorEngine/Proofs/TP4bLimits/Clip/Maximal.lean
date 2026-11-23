import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TP4bLimits.Clip.Rules
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Tactic.DeriveFintype

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

universe u

open Programs.OuterAS
variable {H d B : ℕ}

/-- Independent width draws put any finite collection of readout limits on one path. -/
private theorem exists_readout_path {m : ℕ} (A : Fin m → Readout H d) :
    ∃ z : (n : ℕ) → Draw H d n, ∀ j,
      Tendsto (fun n => (A j).eval (z n)) atTop (𝓝 (A j).ket) := by
  have h (j : Fin m) : ∀ᵐ z ∂(Measure.infinitePi (fun n => primitiveLaw H (d+1) n)),
      Tendsto (fun n => (A j).eval (z n)) atTop (𝓝 (A j).ket) :=
    Readout.ae (A j) (S := (n : ℕ) → Draw H d n)
      (μ := Measure.infinitePi (fun n => primitiveLaw H (d+1) n)) (fun n z => z n)
      (fun n => measurePreserving_eval_infinitePi (fun n => primitiveLaw H (d+1) n) n)
  exact (ae_all_iff.2 h).exists

abbrev Gains (H : ℕ) := ℕ → Layer H → ℝ

inductive Statistic (H B : ℕ) where
  | logit (a : Fin B)
  | updateEnergy (l : Layer H)
  | inputEnergy
  | outputEnergy

/-- Execute the μ recursion with prescribed layer multipliers, on the very same primitive draw. -/
def frozenStatistic (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (γ : Gains H) (t : ℕ) (s : Statistic H B) {n : ℕ} (z : Draw H d n) : ℝ :=
  let p := AbcdParam.mup (H+1)
  let past := history p φ ξ R (1-ρ) (fun _ u _ _ l => (γ u l)⁻¹) z t
  let W := past (Fin.last t)
  match s with
  | .logit a => logits φ ξ W a
  | .updateEnergy l =>
    layerSum (fun e => rawUpdate p φ ξ R t past e ^ 2) l / (n : ℝ) ^ (2 * NT.countExponent l)
  | .inputEnergy => (∑ i, ∑ j, (W (.input i j)) ^ 2) / n
  | .outputEnergy => (∑ j, ((n : ℝ) * W (.output j)) ^ 2) / n

abbrev KetTable (H d B : ℕ) := Gains H → ℕ → Statistic H B → Readout H d

def Represents (A : KetTable H d B) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) : Prop :=
  ∀ γ t s n, 0 < n → ∀ z : Draw H d n, (A γ t s).eval z = frozenStatistic φ ξ R ρ γ t s z

/-- Addresses in the common forward, backward and probe trace through time t. -/
inductive MuSlot (H d B t m : ℕ) where
  | feature (s : Fin (t+1)) (l : Fin (H+1)) (a : Fin B)
  | adjoint (s : Fin (t+1)) (l : Fin (H+1)) (a : Fin B)
  | signal (s : Fin (t+1)) (a : Fin B)
  | inputWeight (j : Fin d)
  | outputWeight
  | probe (b : Fin m)
  | action (k : Fin H) (b : Fin m)
  deriving Fintype

/-- Read each address on the same finite history, in the units of the μ recursion. -/
def muSlotValue {t m n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (past : Fin (t+1) → Weights H d n) (probes : Fin m → Readout H d) (z : Draw H d n)
    (i : Fin n) : MuSlot H d B t m → ℝ
  | .feature s l a => φ (preact φ ξ (past s) l.val a i)
  | .adjoint s l a => (n : ℝ) * sensitivity φ ξ (past s) l.val a i
  | .signal s a => R.error s.val (logits φ ξ (past s)) a
  | .inputWeight j => past (Fin.last t) (.input i j)
  | .outputWeight => (n : ℝ) * past (Fin.last t) (.output i)
  | .probe b => (probes b).test ((probes b).program.rows (probes b).K 0 z i)
  | .action k b => ∑ j, past (Fin.last t) (.middle k i j) *
      (probes b).test ((probes b).program.rows (probes b).K 0 z j)

private abbrev MuPast {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (z : Draw H d n) (t : ℕ) :=
  history (AbcdParam.mup (H+1)) φ ξ R (1-ρ) (fun _ s _ _ l => (γ s l)⁻¹) z t

private abbrev PairKernel (ι : Type) := (ι → ℝ) → (ι → ℝ) → ℝ

/-- A terminal kernel accepts PL decoders for the anchor and the copied row. -/
def MuKernelPL {ι : Type} (F : (ι → ℝ) → (ι → ℝ) → ℝ) : Prop :=
  ∀ {k : ℕ} (x y : ι → Rows k → ℝ), (∀ a, Blocks.PLx (x a)) → (∀ a, Blocks.PLx (y a)) →
    Blocks.PLx (fun w => F (fun a => x a w) (fun a => y a w))

private def pairMean {n : ℕ} {ι : Type} (x : Fin n → ι → ℝ) (F : PairKernel ι) : ℝ :=
  (∑ i, (∑ j, F (x i) (x j)) / n) / n

/-- An unused copy cancels even at width one. -/
private lemma pairMean_left {n : ℕ} (hn : 0 < n) {ι : Type} (x : Fin n → ι → ℝ)
    (f : (ι → ℝ) → ℝ) : pairMean x (fun a _ => f a) = (∑ i, f (x i)) / n := by
  have h : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [pairMean, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ h]

/-- Summing a square-layer kernel uses the product empirical measure, including collisions. -/
private lemma pairMean_double {n : ℕ} {ι : Type} (x : Fin n → ι → ℝ) (F : PairKernel ι) :
    pairMean x F = (∑ i, ∑ j, F (x i) (x j)) / (n : ℝ) ^ 2 := by
  rw [pairMean, ← Finset.sum_div, div_div, pow_two]

/-- Edge shapes select the two operands of the same optimizer at every source time. -/
private inductive MuEdge (H d : ℕ) where
  | input (a : Fin d)
  | middle (k : Fin H)
  | output

private def MuEdge.atRow {n : ℕ} : MuEdge H d → Fin n → Fin n → Edge H d n
  | .input a, i, _ => .input i a
  | .middle k, i, j => .middle k i j
  | .output, i, _ => .output i

private def MuEdge.layer : MuEdge H d → Layer H
  | .input _ => 0
  | .middle k => k.succ.castSucc
  | .output => Fin.last (H+1)

private def muJac {t m : ℕ} (ξ : Fin B → Fin d → ℝ) (s : Fin (t+1)) (a : Fin B)
    (u : MuEdge H d) (x y : MuSlot H d B t m → ℝ) : ℝ :=
  match u with
  | .input b => x (.adjoint s 0 a) * ξ a b
  | .middle k => x (.adjoint s k.succ a) * y (.feature s k.castSucc a)
  | .output => x (.feature s (Fin.last H) a)

private def muBar {t m : ℕ} (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (u : MuEdge H d) : PairKernel (MuSlot H d B t m) := fun x y =>
  R.Q u.layer t fun s => ∑ a, x (.signal s a) * muJac ξ s a u x y

/-- The gain acts after Q, so the history passed to Q only reads the trained rows. -/
private lemma muBar_pl {t m : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (u : MuEdge H d) : MuKernelPL (muBar (t := t) (m := m) ξ R u) := by
  intro k x y hx hy
  apply Blocks.PLx.comp_pl (hs.optimizer u.layer t)
  intro s
  apply Blocks.PLx.sum Finset.univ
  intro a _
  apply (hx (.signal s a)).mul
  cases u with
  | input b => exact (hx (.adjoint s 0 a)).mul_const (ξ a b)
  | middle l => exact (hx (.adjoint s l.succ a)).mul (hy (.feature s l.castSucc a))
  | output => exact hx (.feature s (Fin.last H) a)

private lemma layer_zero_ne_last : (0 : Layer H) ≠ Fin.last (H+1) := fun h => by
  simpa using congrArg Fin.val h

/-- In μ units the physical Jacobian acquires one width factor on each hidden tensor. -/
private lemma muBar_value {n t m : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (past : Fin (t+1) → Weights H d n) (probes : Fin m → Readout H d)
    (z : Draw H d n) (u : MuEdge H d) (i j : Fin n) :
    muBar ξ R u (muSlotValue φ ξ R past probes z i) (muSlotValue φ ξ R past probes z j) =
      rawUpdate (AbcdParam.mup (H+1)) φ ξ R t past (u.atRow i j) := by
  cases u with
  | input b =>
    apply congrArg (R.Q 0 t)
    funext s
    unfold muJac
    dsimp only [muSlotValue, optimizerInput, MuEdge.atRow, Edge.layer, jacobian]
    have he : (AbcdParam.mup (H+1)).d 0 - (AbcdParam.mup (H+1)).a 0 = 1 := by
      simp only [AbcdParam.mup, AbcdParam.uniform, if_neg layer_zero_ne_last, Fin.val_zero, if_true]
      norm_num
    rw [he, Real.rpow_one, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by
      simp only [Fin.val_zero]
      ring
  | middle k =>
    apply congrArg (R.Q k.succ.castSucc t)
    funext s
    simp only [muSlotValue, muJac, optimizerInput, MuEdge.atRow, Edge.layer, jacobian,
      Fin.val_succ, Fin.val_castSucc]
    have he : (AbcdParam.mup (H+1)).d k.succ.castSucc -
        (AbcdParam.mup (H+1)).a k.succ.castSucc = 1 := by
      norm_num [AbcdParam.mup, AbcdParam.uniform, Fin.castSucc_ne_last]
    rw [he, Real.rpow_one, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by ring
  | output =>
    apply congrArg (R.Q (Fin.last (H+1)) t)
    funext s
    simp [muSlotValue, muJac, optimizerInput, MuEdge.atRow, Edge.layer, jacobian,
      AbcdParam.mup, AbcdParam.uniform]

private structure MuSample (H d p : ℕ) where
  n : ℕ
  pos : 0 < n
  c : Rows p
  z : Draw H d n

private abbrev RowField (H d p : ℕ) :=
  (w : MuSample H d p) → Fin w.n → Fin w.n → ℝ

private def matrixEdge {n : ℕ} (k : Fin H) (tr : Bool) (i j : Fin n) : Edge H d n :=
  if tr then .middle k j i else .middle k i j

/-- A two-row expression can retain a row after summing its other index. -/
private inductive RowExpr {H d p : ℕ} : RowField H d p → Prop where
  | scalar {f : Rows p → ℝ} (h : Blocks.PLx f) : RowExpr (H := H) (d := d) (fun w _ _ => f w.c)
  | input (b : Fin (d+1)) : RowExpr (H := H) (p := p) (d := d) (fun w i _ => w.z.1 i b)
  | probe (a : Readout H d) : RowExpr (p := p) (fun w i _ => a.test (a.program.rows a.K 0 w.z i))
  | map {r : ℕ} {f : Rows r → ℝ} (h : Blocks.PLx f) {v : Fin r → RowField H d p}
      (hv : ∀ b, RowExpr (v b)) : RowExpr (fun w i j => f (fun b => v b w i j))
  | activation {φ : ℝ → ℝ} (hd : Differentiable ℝ φ)
      (h : Blocks.PLx (fun u : Rows 1 => deriv φ (u 0))) {v : RowField H d p} (hv : RowExpr v) :
      RowExpr (fun w i j => φ (v w i j))
  | mul {f g : RowField H d p} (hf : RowExpr f) (hg : RowExpr g) :
      RowExpr (fun w i j => f w i j * g w i j)
  | sub {f g : RowField H d p} (hf : RowExpr f) (hg : RowExpr g) :
      RowExpr (fun w i j => f w i j - g w i j)
  | sum {r : ℕ} {f : Fin r → RowField H d p} (hf : ∀ b, RowExpr (f b)) :
      RowExpr (fun w i j => ∑ b, f b w i j)
  | swap {f : RowField H d p} (hf : RowExpr f) : RowExpr (fun w i j => f w j i)
  | column {f : RowField H d p} (hf : RowExpr f) : RowExpr (fun w _ j => f w j j)
  | mean {f : RowField H d p} (hf : RowExpr f) : RowExpr (fun w i _ => (∑ j, f w i j) / w.n)
  | mat (k : Fin H) (tr : Bool) {v : RowField H d p} (hv : RowExpr v) :
      RowExpr (fun w i _ => ∑ j, ((w.n : ℝ) ^ (-(1/2) : ℝ) *
        (matrixEdge k tr i j : Edge H d w.n).noise w.z) * v w j j)

/-- Change the evaluator of an expression by a finite, pointwise identity. -/
private lemma RowExpr.congr {p : ℕ} {f g : RowField H d p} (hf : RowExpr f)
    (h : ∀ w i j, f w i j = g w i j) : RowExpr g := (funext fun w => funext fun i => funext (h w i)) ▸ hf

private structure RowLine (H d p k : ℕ) where
  step : PrimitiveStep H (d+1)
  order : ℕ
  kernel : Rows p × Slots k order → ℝ
  regular : ∃ L q, Limits.PLn kernel L q

private def RowLine.ofProgram {p : ℕ} (P : PrimitiveProgram H (d+1) p) (k : ℕ) :
    RowLine H d p k :=
  ⟨P.step k, P.order k, fun x => P.kernel x.1 k x.2.1 x.2.2, P.regular k⟩

private def RowLine.register {p k r : ℕ} (f : Rows p × Slots k r → ℝ)
    (hf : ∃ L q, Limits.PLn f L q) : RowLine H d p k := ⟨.register, r, f, hf⟩

private def RowLine.zero {p k : ℕ} : RowLine H d p k :=
  .register (r := 0) (fun _ => 0) ⟨0, 0, fun _ _ => by simp⟩

private def RowLine.regValue {p k : ℕ} (l : RowLine H d p k) (w : MuSample H d p)
    (x : Fin w.n → Rows (k+k)) (i : Fin w.n) : ℝ :=
  (∑ b : Fin l.order → Fin w.n, match l.step with
    | .input _ => (1 : ℝ)
    | _ => l.kernel (w.c, x i, fun a => x (b a))) / (w.n : ℝ) ^ l.order

private def vectorValue {p : ℕ} (s : PrimitiveStep H (d+1)) (w : MuSample H d p)
    (h : Fin w.n → ℝ) : Fin w.n → ℝ :=
  match s with
  | .register => 0
  | .input a => fun i => w.z.1 i a
  | .matMul a tr scale =>
    if tr then Ops.linearT (1 / Real.sqrt w.n) (Programs.blk w.z.2 a) (fun j => scale * h j)
    else Ops.linear (1 / Real.sqrt w.n) (Programs.blk w.z.2 a) (fun j => scale * h j)

private def snocRow {k : ℕ} (x : Rows (k+k)) (g h : ℝ) : Rows ((k+1)+(k+1)) :=
  Fin.append (Fin.snoc (α := fun _ => ℝ) (fun a => x (Fin.castAdd k a)) g)
    (Fin.snoc (α := fun _ => ℝ) (fun a => x (Fin.natAdd k a)) h)

private def RowLine.next {p k : ℕ} (l : RowLine H d p k) (w : MuSample H d p)
    (x : Fin w.n → Rows (k+k)) (i : Fin w.n) : Rows ((k+1)+(k+1)) :=
  let h := l.regValue w x
  snocRow (x i) (vectorValue l.step w h i) (h i)

/-- The primitive evaluator appends one vector coordinate and its companion register. -/
private lemma primitive_rows_succ {p : ℕ} (P : PrimitiveProgram H (d+1) p) (k : ℕ)
    (w : MuSample H d p) : P.rows (k+1) w.c w.z =
      (RowLine.ofProgram P k).next w (P.rows k w.c w.z) := by
  let G := P.gvars w.c w.z k
  let h := Programs.Outer.reg P.order (P.lineKernel w.c) G k
  let g := vectorValue (P.step k) w h
  have hg : P.gvars w.c w.z (k+1) = fun i => Fin.snoc (α := fun _ => ℝ) (G i) (g i) := by
    funext i
    simp only [g, h, G]
    rw [PrimitiveProgram.gvars]
    cases P.step k <;> rfl
  have hh : (RowLine.ofProgram P k).regValue w (P.rows k w.c w.z) = h := by
    funext i
    rw [show h i = _ from Programs.Outer.reg_of_le P.order (P.lineKernel w.c) G le_rfl i] <;>
      cases hs : P.step k <;>
      simp only [RowLine.regValue, RowLine.ofProgram, PrimitiveProgram.lineKernel, hs] <;> rfl
  funext i a
  simp only [RowLine.next, hh]
  change Programs.Outer.row P.order (P.lineKernel w.c) (P.gvars w.c w.z (k+1)) _ le_rfl i a =
    snocRow (P.rows k w.c w.z i) (g i) (h i) a
  rw [hg]
  refine Fin.addCases (fun b => ?_) (fun b => ?_) a
  · refine Fin.lastCases ?_ (fun j => ?_) b
    · simp [Programs.Outer.row, snocRow]
    · simp [Programs.Outer.row, snocRow, PrimitiveProgram.rows, G]
  · have hr (b : ℕ) (hb : b ≤ k) := congrFun
      (Programs.Outer.reg_snoc (r := P.order) (ψ := P.lineKernel w.c) G g b hb) i
    refine Fin.lastCases ?_ (fun j => ?_) b
    · simpa only [Programs.Outer.row, snocRow, Fin.append_right, Fin.snoc_last, Fin.val_last]
        using hr k le_rfl
    · simpa only [Programs.Outer.row, snocRow, Fin.append_right, Fin.snoc_castSucc,
        Fin.val_castSucc, PrimitiveProgram.rows, G] using hr j j.isLt.le

private inductive RowTape (H d p : ℕ) : ℕ → Type where
  | nil : RowTape H d p 0
  | snoc {k : ℕ} (t : RowTape H d p k) (l : RowLine H d p k) : RowTape H d p (k+1)

private def RowTape.run {p : ℕ} (w : MuSample H d p) :
    {k : ℕ} → RowTape H d p k → Fin w.n → Rows (k+k)
  | _, .nil => fun _ => Fin.elim0
  | _, .snoc t l => l.next w (t.run w)

private def RowTape.line {p : ℕ} : {k : ℕ} → RowTape H d p k → (j : ℕ) → RowLine H d p j
  | _, .nil, _ => .zero
  | k+1, .snoc t l, j => if e : k = j then e ▸ l else t.line j

private def RowTape.program {p k : ℕ} (t : RowTape H d p k) : PrimitiveProgram H (d+1) p where
  step j := (t.line j).step
  order j := (t.line j).order
  kernel c j x y := (t.line j).kernel (c, x, y)
  regular j := (t.line j).regular

/-- Unused instructions after a tape have no effect on either half of its executed rows. -/
private lemma RowTape.correct {p k : ℕ} (t : RowTape H d p k) (w : MuSample H d p)
    (P : PrimitiveProgram H (d+1) p)
    (hp : ∀ j < k, RowLine.ofProgram P j = t.line j) : P.rows k w.c w.z = t.run w := by
  induction t with
  | nil =>
    funext i a
    exact Fin.elim0 a
  | @snoc k t l ih =>
    have hl : RowLine.ofProgram P k = l := by simpa [RowTape.line] using hp k (Nat.lt_succ_self k)
    have ht (j : ℕ) (hj : j < k) : RowLine.ofProgram P j = t.line j := by
      simpa only [RowTape.line, dif_neg (Nat.ne_of_gt hj)] using hp j (Nat.lt_succ_of_lt hj)
    change P.rows (k+1) w.c w.z = l.next w (t.run w)
    rw [primitive_rows_succ, hl, ih ht]

private structure RowPrefix (H d p : ℕ) where
  length : ℕ
  tape : RowTape H d p length

private abbrev RowPrefix.Addr {p : ℕ} (S : RowPrefix H d p) := Fin (S.length + S.length)

private abbrev RowPrefix.row {p : ℕ} (S : RowPrefix H d p) (w : MuSample H d p) := S.tape.run w

private def RowPrefix.emit {p : ℕ} (S : RowPrefix H d p) (l : RowLine H d p S.length) :
    RowPrefix H d p := ⟨S.length + 1, .snoc S.tape l⟩

private def RowPrefix.Keeps {p : ℕ} (S T : RowPrefix H d p) : Prop :=
  ∃ e : S.Addr → T.Addr, ∀ w i a, T.row w i (e a) = S.row w i a

/-- A prefix already contains all of its own addresses. -/
private lemma keeps_refl {p : ℕ} (S : RowPrefix H d p) : S.Keeps S := ⟨id, fun _ _ _ => rfl⟩

/-- Compose the address maps of successive extensions. -/
private lemma keeps_trans {p : ℕ} {S T U : RowPrefix H d p} (h : S.Keeps T) (h' : T.Keeps U) :
    S.Keeps U := by
  obtain ⟨a, ha⟩ := h
  obtain ⟨b, hb⟩ := h'
  exact ⟨b ∘ a, fun w i j => (hb w i (a j)).trans (ha w i j)⟩

private def oldAddr {k : ℕ} : Fin (k+k) → Fin ((k+1)+(k+1)) :=
  Fin.addCases (fun j => Fin.castAdd (k+1) j.castSucc) (fun j => Fin.natAdd (k+1) j.castSucc)

private abbrev vecAddr (k : ℕ) := Fin.castAdd (k+1) (Fin.last k)
private abbrev regAddr (k : ℕ) := Fin.natAdd (k+1) (Fin.last k)

/-- Growing the two halves separately preserves both kinds of old coordinates. -/
private lemma snocRow_old {k : ℕ} (x : Rows (k+k)) (g h : ℝ) (a : Fin (k+k)) :
    snocRow x g h (oldAddr a) = x a := by
  exact Fin.addCases (fun j => by simp [oldAddr, snocRow])
    (fun j => by simp only [oldAddr, snocRow, Fin.addCases_right, Fin.append_right, Fin.snoc_castSucc]) a

/-- Emitting a line preserves every previously stored value. -/
private lemma keeps_emit {p : ℕ} (S : RowPrefix H d p) (l : RowLine H d p S.length) :
    S.Keeps (S.emit l) := ⟨oldAddr, fun w i a => snocRow_old (S.row w i) _ _ a⟩

private abbrev BuildRows {p : ℕ} (A : RowPrefix H d p → Prop) :=
  ∀ S : RowPrefix H d p, ∃ T, S.Keeps T ∧ A T

/-- Collect finitely many results, carrying each previous address through subsequent extensions. -/
private lemma collect_rows {p : ℕ} {ι : Type} [Finite ι] (A : ι → RowPrefix H d p → Prop)
    (keep : ∀ a {S T : RowPrefix H d p}, S.Keeps T → A a S → A a T)
    (build : ∀ a, BuildRows (A a)) :
    BuildRows (fun T => ∀ a, A a T) := by
  classical
  letI := Fintype.ofFinite ι
  have aux (s : Finset ι) : BuildRows (fun T => ∀ a ∈ s, A a T) := by
    induction s using Finset.induction_on with
    | empty => exact fun S => ⟨S, keeps_refl S, by simp⟩
    | @insert a s _ ih =>
      intro S
      obtain ⟨T, hST, hT⟩ := ih S
      obtain ⟨U, hTU, ha⟩ := build a T
      refine ⟨U, keeps_trans hST hTU, fun b hb => ?_⟩
      rcases Finset.mem_insert.mp hb with rfl | hb
      · exact ha
      · exact keep b hTU (hT b hb)
  intro S
  obtain ⟨T, hST, hT⟩ := aux Finset.univ S
  exact ⟨T, hST, fun a => hT a (Finset.mem_univ a)⟩

/-- Replay an arbitrary probe kernel on selected host coordinates with its original zero scalars. -/
private def RowLine.replay {p k s : ℕ} (l : RowLine H d 0 s)
    (a : Fin (s+s) → Fin (k+k)) : RowLine H d p k :=
  let pull (x : Rows p × Slots k l.order) : Rows 0 × Slots s l.order :=
    (0, (fun b => x.2.1 (a b)), fun t b => x.2.2 t (a b))
  let A : (Rows p × Slots k l.order) →+ (Rows 0 × Slots s l.order) :=
    { toFun := pull
      map_zero' := rfl
      map_add' := fun _ _ => Prod.ext (Subsingleton.elim _ _) rfl }
  { step := l.step
    order := l.order
    kernel := fun x => l.kernel (pull x)
    regular := by
      obtain ⟨L, q, hl⟩ := l.regular
      refine ⟨|L|, q, hl.comp_hom A (fun x => ?_)⟩
      change max ‖(0 : Rows 0)‖ (max _ _) ≤ ‖x‖
      rw [norm_zero]
      refine max_le (norm_nonneg _) (max_le ?_ ?_)
      · exact (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun b =>
          (norm_le_pi_norm x.2.1 (a b)).trans ((norm_fst_le x.2).trans (norm_snd_le x))
      · apply (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2
        intro j
        exact (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun b =>
          (norm_le_pi_norm (x.2.2 j) (a b)).trans
            ((norm_le_pi_norm x.2.2 j).trans ((norm_snd_le x.2).trans (norm_snd_le x))) }

/-- Extend a projection to the two newly appended coordinates. -/
private def nextAddr {s k : ℕ} (a : Fin (s+s) → Fin (k+k)) :
    Fin ((s+1)+(s+1)) → Fin ((k+1)+(k+1)) :=
  Fin.addCases
    (Fin.lastCases (vecAddr k) (fun j => oldAddr (a (Fin.castAdd s j))))
    (Fin.lastCases (regAddr k) (fun j => oldAddr (a (Fin.natAdd s j))))

/-- The extended projection also selects the new vector and register in their own halves. -/
private lemma snocRow_project {s k : ℕ} (a : Fin (s+s) → Fin (k+k))
    (x : Rows (s+s)) (y : Rows (k+k)) (ha : ∀ j, y (a j) = x j) (g h : ℝ)
    (b : Fin ((s+1)+(s+1))) :
    snocRow y g h (nextAddr a b) = snocRow x g h b := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) b
  · refine Fin.lastCases ?_ (fun u => ?_) j
    · simp [nextAddr, vecAddr, snocRow]
    · simp only [nextAddr, Fin.addCases_left, Fin.lastCases_castSucc, snocRow_old, ha] <;>
        simp only [snocRow, Fin.append_left, Fin.snoc_castSucc]
  · refine Fin.lastCases ?_ (fun u => ?_) j
    · simp only [nextAddr, regAddr, snocRow, Fin.addCases_right, Fin.lastCases_last, Fin.append_right,
        Fin.snoc_last]
    · simp only [nextAddr, Fin.addCases_right, Fin.lastCases_castSucc, snocRow_old, ha] <;>
        simp only [snocRow, Fin.append_right, Fin.snoc_castSucc]

/-- Replay both outputs of every probe line, including registers of arbitrary outer order. -/
private lemma replay_probe {p : ℕ} (Q : PrimitiveProgram H (d+1) 0) (s : ℕ) :
    BuildRows (p := p) (fun T => ∃ a : Fin (s+s) → T.Addr, ∀ w i j,
      T.row w i (a j) = Q.rows s 0 w.z i j) := by
  induction s with
  | zero => exact fun S => ⟨S, keeps_refl S, Fin.elim0, fun _ _ j => Fin.elim0 j⟩
  | succ s ih =>
    intro S
    obtain ⟨T, hST, a, ha⟩ := ih S
    let l := RowLine.ofProgram Q s
    let m : RowLine H d p T.length := l.replay a
    refine ⟨T.emit m, keeps_trans hST (keeps_emit T m), nextAddr a, ?_⟩
    intro w i b
    let w₀ : MuSample H d 0 := ⟨w.n, w.pos, 0, w.z⟩
    let x := Q.rows s 0 w.z
    have hx (j : Fin w.n) : (fun u => T.row w j (a u)) = x j := funext (ha w j)
    have hh : m.regValue w (T.row w) = l.regValue w₀ x := by
      funext j
      cases hs : l.step <;> simp only [m, RowLine.regValue, RowLine.replay, hs, ha w, w₀] <;> rfl
    have hg : vectorValue m.step w (m.regValue w (T.row w)) =
        vectorValue l.step w₀ (l.regValue w₀ x) := by
      change vectorValue l.step w _ = _
      cases l.step <;> simp only [vectorValue, hh] <;> rfl
    rw [primitive_rows_succ Q s w₀]
    change snocRow (T.row w i) (vectorValue m.step w (m.regValue w (T.row w)) i)
        (m.regValue w (T.row w) i) (nextAddr a b) =
      snocRow (x i) (vectorValue l.step w₀ (l.regValue w₀ x) i) (l.regValue w₀ x i) b
    rw [hg, hh]
    exact snocRow_project a (x i) (T.row w i) (ha w i) _ _ b

private def RowPrefix.Decodes {p : ℕ} (S : RowPrefix H d p) (v : RowField H d p) : Prop :=
  ∃ D : PairKernel S.Addr, MuKernelPL D ∧ ∀ w i j, D (S.row w i) (S.row w j) = v w i j

private def RowPrefix.Stores {p : ℕ} (S : RowPrefix H d p)
    (v : (w : MuSample H d p) → Fin w.n → ℝ) : Prop :=
  ∃ b : S.Addr, ∀ w i, S.row w i b = v w i

/-- A decoder reads an extended prefix by composing with the address map on each row. -/
private lemma preserves_decode {p : ℕ} {S T : RowPrefix H d p} {v : RowField H d p}
    (hST : S.Keeps T) (hv : S.Decodes v) : T.Decodes v := by
  obtain ⟨a, ha⟩ := hST
  obtain ⟨D, hD, h⟩ := hv
  refine ⟨fun x y => D (x ∘ a) (y ∘ a), fun x y hx hy =>
    hD (fun j => x (a j)) (fun j => y (a j)) (fun j => hx (a j)) (fun j => hy (a j)), ?_⟩
  have he w i : T.row w i ∘ a = S.row w i := funext (ha w i)
  intro w i j
  simpa only [he] using h w i j

/-- Carry a stored coordinate through an extension. -/
private lemma preserves_store {p : ℕ} {S T : RowPrefix H d p} {v}
    (hST : S.Keeps T) (hv : S.Stores v) : T.Stores v := by
  obtain ⟨a, ha⟩ := hST
  obtain ⟨b, hb⟩ := hv
  exact ⟨a b, fun w i => (ha w i b).trans (hb w i)⟩

/-- A stored row value is decoded by projecting the anchor. -/
private lemma decode_store {p : ℕ} {S : RowPrefix H d p} {v} (hv : S.Stores v) :
    S.Decodes (fun w i _ => v w i) := by
  obtain ⟨b, hb⟩ := hv
  exact ⟨fun x _ => x b, fun _ _ hx _ => hx b, fun w i _ => hb w i⟩

/-- A one-copy kernel reads the anchor and one complete copied row in the product sup norm. -/
private def pairLine {p k : ℕ} (op : Option (Fin H × Bool))
    (D : PairKernel (Fin (k+k))) (hD : MuKernelPL D) : RowLine H d p k where
  step := match op with
    | none => .register
    | some (a, tr) => .matMul a tr 1
  order := 1
  kernel := fun x => D x.2.1 (x.2.2 0)
  regular := by
    let m := k+k
    let A : (Rows p × Slots k 1) →+ Rows (m+m) :=
      { toFun := fun x => Fin.append x.2.1 (x.2.2 0)
        map_zero' := by
          funext a
          exact Fin.addCases (fun j => by simp) (fun j => (Fin.append_right _ _ j).trans rfl) a
        map_add' := fun _ _ => by
          funext a
          exact Fin.addCases (fun j => by simp)
            (fun j => by simp only [Pi.add_apply, Fin.append_right, Prod.snd_add]) a }
    have hA (x : Rows p × Slots k 1) : ‖A x‖ ≤ ‖x‖ := by
      apply (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2
      intro b
      refine Fin.addCases (fun j => ?_) (fun j => ?_) b
      · change ‖Fin.append x.2.1 (x.2.2 0) (Fin.castAdd m j)‖ ≤ ‖x‖
        rw [Fin.append_left]
        exact (norm_le_pi_norm x.2.1 j).trans ((norm_fst_le x.2).trans (norm_snd_le x))
      · change ‖Fin.append x.2.1 (x.2.2 0) (Fin.natAdd m j)‖ ≤ ‖x‖
        rw [Fin.append_right]
        exact (norm_le_pi_norm (x.2.2 0) j).trans
          ((norm_le_pi_norm x.2.2 0).trans ((norm_snd_le x.2).trans (norm_snd_le x)))
    let f (u : Rows (m+m)) := D (fun j => u (Fin.castAdd m j)) (fun j => u (Fin.natAdd m j))
    obtain ⟨L, q, hf⟩ := hD (fun j u => u (Fin.castAdd m j)) (fun j u => u (Fin.natAdd m j))
      (fun j => Blocks.PLx.coord _) (fun j => Blocks.PLx.coord _)
    have hpl : Limits.PLn f L q := hf
    have he (x : Rows p × Slots k 1) : f (A x) = D x.2.1 (x.2.2 0) := by
      change D (fun j => Fin.append x.2.1 (x.2.2 0) (Fin.castAdd m j))
          (fun j => Fin.append x.2.1 (x.2.2 0) (Fin.natAdd m j)) = _
      simp only [m, Fin.append_left, Fin.append_right]
    exact ⟨|L|, q, by simpa only [he] using hpl.comp_hom A hA⟩

/-- Evaluation at the unique copy coordinate reindexes the whole sum, collisions included. -/
private lemma pairLine_reg {p k : ℕ} (op : Option (Fin H × Bool))
    (D : PairKernel (Fin (k+k))) (hD : MuKernelPL D) (w : MuSample H d p)
    (x : Fin w.n → Rows (k+k)) (i : Fin w.n) :
    (pairLine op D hD).regValue w x i = (∑ j, D (x i) (x j)) / w.n := by
  have hs : (∑ b : Fin 1 → Fin w.n, D (x i) (x (b 0))) = ∑ j, D (x i) (x j) :=
    Fintype.sum_equiv (Equiv.funUnique (Fin 1) (Fin w.n)) _ _ fun _ => rfl
  cases op with
  | none =>
    simp only [RowLine.regValue, pairLine, pow_one]
    exact congrArg (· / (w.n : ℝ)) hs
  | some op =>
    obtain ⟨a, tr⟩ := op
    simp only [RowLine.regValue, pairLine, pow_one]
    exact congrArg (· / (w.n : ℝ)) hs

/-- The newest outer register is the last coordinate in the second half. -/
private lemma emit_reg {p : ℕ} (S : RowPrefix H d p) (l : RowLine H d p S.length) :
    (S.emit l).Stores (fun w i => l.regValue w (S.row w) i) := by
  refine ⟨regAddr S.length, fun w i => ?_⟩
  change snocRow _ _ _ (Fin.natAdd (S.length+1) (Fin.last S.length)) = _
  simp only [snocRow, Fin.append_right, Fin.snoc_last]

/-- An input or matrix output occupies the newest coordinate in the first half. -/
private lemma emit_vec {p : ℕ} (S : RowPrefix H d p) (l : RowLine H d p S.length) :
    (S.emit l).Stores (fun w i => vectorValue l.step w (l.regValue w (S.row w)) i) := by
  refine ⟨vecAddr S.length, fun w i => ?_⟩
  change snocRow _ _ _ (Fin.castAdd (S.length+1) (Fin.last S.length)) = _
  simp only [snocRow, Fin.append_left, Fin.snoc_last]

/-- A row mean becomes an address usable by either operand of a later kernel. -/
private lemma store_mean {p : ℕ} (S : RowPrefix H d p) {v : RowField H d p} (hv : S.Decodes v) :
    ∃ T, S.Keeps T ∧ T.Stores (fun w i => (∑ j, v w i j) / w.n) := by
  obtain ⟨D, hD, h⟩ := hv
  let l : RowLine H d p S.length := pairLine none D hD
  obtain ⟨b, hb⟩ := emit_reg S l
  refine ⟨S.emit l, keeps_emit S l, b, fun w i => ?_⟩
  simpa only [l, pairLine_reg, h] using hb w i

/-- At positive width an unused copy leaves the anchor value intact. -/
private lemma mean_const_row {n : ℕ} (hn : 0 < n) (c : ℝ) : (∑ _j : Fin n, c) / n = c := by
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne' : (n : ℝ) ≠ 0)]

/-- A matrix line supplies its diagonal operand to the original labelled matrix in either orientation. -/
private lemma store_mat {p : ℕ} (S : RowPrefix H d p) {v : RowField H d p}
    (hv : S.Decodes v) (a : Fin H) (tr : Bool) :
    ∃ T, S.Keeps T ∧ T.Stores (fun w i => ∑ j, ((w.n : ℝ) ^ (-(1/2) : ℝ) *
      (matrixEdge a tr i j : Edge H d w.n).noise w.z) * v w j j) := by
  obtain ⟨D, hD, h⟩ := hv
  let E : PairKernel S.Addr := fun x _ => D x x
  have hE : MuKernelPL E := fun x _ hx _ => hD x x hx hx
  let l : RowLine H d p S.length := pairLine (some (a, tr)) E hE
  have hr (w : MuSample H d p) (i : Fin w.n) : l.regValue w (S.row w) i = v w i i := by
    rw [pairLine_reg]
    simpa only [E, h] using mean_const_row w.pos (D (S.row w i) (S.row w i))
  obtain ⟨b, hb⟩ := emit_vec S l
  refine ⟨S.emit l, keeps_emit S l, b, fun w i => ?_⟩
  rw [hb]
  have hpow : (w.n : ℝ) ^ (-(1/2) : ℝ) = 1 / Real.sqrt w.n := by
    rw [Real.rpow_neg (Nat.cast_nonneg _), ← Real.sqrt_eq_rpow, one_div]
  change vectorValue (.matMul a tr 1) w (l.regValue w (S.row w)) i = _
  cases tr <;>
    simp only [vectorValue, matrixEdge, Edge.noise, Programs.blk, Bool.false_eq_true, if_false,
      if_pos rfl, if_true, Ops.linear_apply, Ops.linearT_apply, one_mul, hr, hpow, Finset.mul_sum,
      Finset.sum_mul] <;>
    exact Finset.sum_congr rfl fun _ _ => by ring

/-- Polynomial growth of the derivative bounds the slope on the segment between two inputs. -/
private lemma row_activation_pl {φ : ℝ → ℝ} (hd : Differentiable ℝ φ)
    (h : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))) : Blocks.PLx (fun z : Rows 1 => φ (z 0)) := by
  obtain ⟨L, q, h⟩ := h
  have hpl : Limits.PLn (fun z : Rows 1 => deriv φ (z 0)) L q := h
  refine ⟨|deriv φ 0| + |L|, q+1, fun u v => ?_⟩
  let R := ‖u‖ + ‖v‖
  have hR : 0 ≤ R := add_nonneg (norm_nonneg _) (norm_nonneg _)
  have hb (t : ℝ) (ht : t ∈ Set.Icc (-R) R) :
      ‖deriv φ t‖ ≤ (|deriv φ 0| + |L|) * (1 + ‖u‖ + ‖v‖) ^ (q+1) := by
    have ht' : ‖(fun _ : Fin 1 => t)‖ ≤ R :=
      (pi_norm_le_iff_of_nonneg hR).2 fun _ =>
        (Real.norm_eq_abs t).le.trans (abs_le.mpr ht)
    have hbase : 1 + ‖(fun _ : Fin 1 => t)‖ ≤ 1 + ‖u‖ + ‖v‖ := by
      dsimp only [R] at ht'
      linarith only [ht']
    rw [Real.norm_eq_abs]
    exact (hpl.growth (fun _ => t)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase _) (by positivity))
  have hm (z : Rows 1) (hz : ‖z‖ ≤ R) : z 0 ∈ Set.Icc (-R) R := by
    have hz' : |z 0| ≤ ‖z‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm z (0 : Fin 1)
    exact abs_le.mp (hz'.trans hz)
  have hs := (convex_Icc (-R) R).norm_image_sub_le_of_norm_deriv_le (fun x _ => hd x) hb
    (hm v (le_add_of_nonneg_left (norm_nonneg u))) (hm u (le_add_of_nonneg_right (norm_nonneg v)))
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at hs
  exact hs.trans (mul_le_mul_of_nonneg_left
    (by simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u-v) (0 : Fin 1))
    (by positivity))

private abbrev Lowerable {p : ℕ} (v : RowField H d p) :=
  BuildRows (fun S => S.Decodes v)

/-- Binary pointwise operations share the prefix produced for their first operand. -/
private lemma lower_binary {p : ℕ} {f g : RowField H d p} (hf : Lowerable f) (hg : Lowerable g)
    (op : ℝ → ℝ → ℝ) (hop : ∀ {k} {x y : Rows k → ℝ}, Blocks.PLx x → Blocks.PLx y →
      Blocks.PLx (fun w => op (x w) (y w))) : Lowerable (fun w i j => op (f w i j) (g w i j)) := by
  intro S
  obtain ⟨T, hST, hT⟩ := hf S
  obtain ⟨U, hTU, E, hE, he⟩ := hg T
  obtain ⟨D, hD, hd⟩ := preserves_decode hTU hT
  exact ⟨U, keeps_trans hST hTU, fun x y => op (D x y) (E x y),
    fun x y hx hy => hop (hD x y hx hy) (hE x y hx hy), fun w i j => by simp only [hd, he]⟩

/-- Induct on the two-row syntax, retaining both operands until a mean or MatMul consumes one. -/
private lemma lower_row_expr {p : ℕ} {v : RowField H d p} (hv : RowExpr v) : Lowerable v := by
  classical
  induction hv with
  | @scalar f hf =>
    intro S
    obtain ⟨L, q, h⟩ := hf
    have hpl : Limits.PLn f L q := h
    let A : (Rows p × Slots S.length 0) →+ Rows p := AddMonoidHom.fst _ _
    let l : RowLine H d p S.length := .register (r := 0) (fun x => f x.1)
      ⟨|L|, q, hpl.comp_hom A norm_fst_le⟩
    obtain ⟨b, hb⟩ := emit_reg S l
    refine ⟨S.emit l, keeps_emit S l, decode_store (v := fun w _ => f w.c) ⟨b, ?_⟩⟩
    intro w i
    rw [hb w i]
    simp only [l, RowLine.register, RowLine.regValue, pow_zero, div_one]
    exact Fintype.sum_unique (fun _ : Fin 0 → Fin w.n => f w.c)
  | input b =>
    intro S
    let l : RowLine H d p S.length := { (RowLine.zero : RowLine H d p S.length) with step := .input b }
    exact ⟨S.emit l, keeps_emit S l, decode_store (emit_vec S l)⟩
  | probe A =>
    intro S
    obtain ⟨T, hST, a, ha⟩ := replay_probe A.program A.K S
    refine ⟨T, hST, fun x _ => A.test (x ∘ a), fun x _ hx _ =>
      Blocks.PLx.comp_pl A.regular (fun j => hx (a j)), fun w i _ => ?_⟩
    exact congrArg A.test (funext (ha w i))
  | @map r f hf v _ ih =>
    intro S
    obtain ⟨T, hST, hT⟩ := collect_rows (fun b T => T.Decodes (v b))
      (fun _ => preserves_decode) ih S
    choose D hD hd using hT
    refine ⟨T, hST, fun x y => f (fun b => D b x y), fun x y hx hy =>
      Blocks.PLx.comp_pl hf (fun b => hD b x y hx hy), fun w i j => ?_⟩
    exact congrArg f (funext fun b => hd b w i j)
  | @activation φ hd hφ v _ ih =>
    intro S
    obtain ⟨T, hST, D, hD, he⟩ := ih S
    refine ⟨T, hST, fun x y => φ (D x y), ?_, fun w i j => congrArg φ (he w i j)⟩
    intro k x y hx hy
    exact Blocks.PLx.comp_pl (row_activation_pl hd hφ)
      (s := fun _ w => D (fun b => x b w) (fun b => y b w)) (fun _ => hD x y hx hy)
  | mul _ _ ih₁ ih₂ => exact lower_binary ih₁ ih₂ (· * ·) (fun hx hy => hx.mul hy)
  | sub _ _ ih₁ ih₂ => exact lower_binary ih₁ ih₂ (· - ·) (fun hx hy => hx.sub hy)
  | @sum r v _ ih =>
    intro S
    obtain ⟨T, hST, hT⟩ := collect_rows (fun b T => T.Decodes (v b))
      (fun _ => preserves_decode) ih S
    choose D hD hd using hT
    exact ⟨T, hST, fun x y => ∑ b, D b x y, fun x y hx hy =>
      Blocks.PLx.sum Finset.univ (fun b _ => hD b x y hx hy),
      fun w i j => Finset.sum_congr rfl fun b _ => hd b w i j⟩
  | swap _ ih =>
    intro S
    obtain ⟨T, hST, D, hD, he⟩ := ih S
    exact ⟨T, hST, fun x y => D y x, fun x y hx hy => hD y x hy hx, fun w i j => he w j i⟩
  | column _ ih =>
    intro S
    obtain ⟨T, hST, D, hD, he⟩ := ih S
    exact ⟨T, hST, fun _ y => D y y, fun _ y _ hy => hD y y hy hy, fun w _ j => he w j j⟩
  | mean _ ih =>
    intro S
    obtain ⟨T, hST, hd⟩ := ih S
    obtain ⟨U, hTU, hu⟩ := store_mean T hd
    exact ⟨U, keeps_trans hST hTU, decode_store hu⟩
  | mat k tr _ ih =>
    intro S
    obtain ⟨T, hST, hd⟩ := ih S
    obtain ⟨U, hTU, hu⟩ := store_mat T hd k tr
    exact ⟨U, keeps_trans hST hTU, decode_store hu⟩

/-- Materialize a diagonal without introducing any dependence on the copied row. -/
private lemma store_diagonal {p : ℕ} {v : RowField H d p} (hv : RowExpr v) :
    BuildRows (fun S => S.Stores (fun w i => v w i i)) := by
  intro S
  obtain ⟨T, hST, D, hD, hd⟩ := lower_row_expr hv S
  have ht : T.Decodes (fun w i _ => v w i i) :=
    ⟨fun x _ => D x x, fun x _ hx _ => hD x x hx hx, fun w i _ => hd w i i⟩
  obtain ⟨U, hTU, b, hb⟩ := store_mean T ht
  exact ⟨U, keeps_trans hST hTU, b, fun w i => (hb w i).trans (mean_const_row w.pos _)⟩

/-- Lower a finite family of two-row expressions into one primitive program on the original draw. -/
private lemma compile_row_exprs {p : ℕ} {ι : Type} [Finite ι] (v : ι → RowField H d p)
    (hv : ∀ a, RowExpr (v a)) (F : PairKernel ι) (hF : MuKernelPL F) :
    ∃ (P : PrimitiveProgram H (d+1) p) (K : ℕ) (addr : ι → Fin (K+K))
      (result : Fin (K+K)), ∀ (w : MuSample H d p) (i : Fin w.n),
        (∀ a, P.rows K w.c w.z i (addr a) = v a w i i) ∧
          P.rows K w.c w.z i result =
            (∑ j, F (fun a => v a w i i) (fun a => v a w j j)) / w.n := by
  classical
  let S₀ : RowPrefix H d p := ⟨0, .nil⟩
  obtain ⟨S, _, hall⟩ := collect_rows (fun a T => T.Stores (fun w i => v a w i i))
    (fun _ => preserves_store) (fun a => store_diagonal (hv a)) S₀
  choose addr ha using hall
  have hkernel : S.Decodes (fun w i j => F (fun a => v a w i i) (fun a => v a w j j)) := by
    refine ⟨fun x y => F (x ∘ addr) (y ∘ addr), fun x y hx hy =>
      hF (fun a => x (addr a)) (fun a => y (addr a)) (fun a => hx (addr a)) (fun a => hy (addr a)), ?_⟩
    intro w i j
    have he (b : Fin w.n) : S.row w b ∘ addr = fun a => v a w b b := funext fun a => ha a w b
    simp only [he]
  obtain ⟨T, ⟨e, he⟩, b, hb⟩ := store_mean S hkernel
  refine ⟨T.tape.program, T.length, e ∘ addr, b, fun w i => ?_⟩
  rw [T.tape.correct w T.tape.program (fun _ _ => rfl)]
  exact ⟨fun a => (he w i (addr a)).trans (ha a w i), hb w i⟩

private abbrev TensorField (H d p : ℕ) := (w : MuSample H d p) → Weights H d w.n

/-- A trained square weight is represented by its two actions, including on arbitrary probe rows. -/
private structure MuState {H d p : ℕ} (W : TensorField H d p) : Prop where
  input : ∀ b : Fin d, RowExpr (fun w i _ => W w (.input i b))
  output : RowExpr (fun w i _ => (w.n : ℝ) * W w (.output i))
  action : ∀ (k : Fin H) (tr : Bool) (v : RowField H d p), RowExpr v →
    RowExpr (fun w i _ => ∑ j, W w (matrixEdge k tr i j) * v w j j)

/-- Boundary vectors are unscaled Gaussian inputs and square weights use the primitive matrix scale. -/
private lemma mu_initial_state {p : ℕ} :
    MuState (fun w : MuSample H d p => initial (AbcdParam.mup (H+1)) w.z) := by
  constructor
  · intro b
    apply (RowExpr.input b.castSucc).congr
    intro w i j
    norm_num [initial, Edge.layer, Edge.noise, AbcdParam.mup, AbcdParam.uniform, layer_zero_ne_last]
  · apply (RowExpr.input (Fin.last d)).congr
    intro w i j
    have hn : (w.n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr w.pos.ne'
    norm_num [initial, Edge.layer, Edge.noise, AbcdParam.mup, AbcdParam.uniform,
      Real.rpow_neg_one, ← mul_assoc, hn]
  · intro k tr v hv
    apply (RowExpr.mat k tr hv).congr
    intro w i j
    apply Finset.sum_congr rfl
    intro b _
    cases tr <;> norm_num [matrixEdge, initial, Edge.layer, AbcdParam.mup, AbcdParam.uniform,
      Fin.castSucc_ne_last]

/-- Forward and reverse sweeps read the same trained tensors in μ units. -/
private lemma mu_state_slots {p m t : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (past : (w : MuSample H d p) → Fin (t+1) → Weights H d w.n)
    (hW : ∀ s, MuState (fun w => past w s)) (probes : Fin m → Readout H d) (a : MuSlot H d B t m) :
    RowExpr (fun w i _ => muSlotValue φ ξ R (past w) probes w.z i a) := by
  have pre (s : Fin (t+1)) (a : Fin B) (k : ℕ) (hk : k ≤ H) :
      RowExpr (fun w i _ => preact φ ξ (past w s) k a i) := by
    induction k with
    | zero =>
      simpa only [preact, Ops.linear_apply, mul_one] using
        RowExpr.sum (fun b => ((hW s).input b).mul (RowExpr.scalar (Blocks.PLx.const (ξ a b))))
    | succ k ih =>
      have hf := RowExpr.activation hs.diff hs.derivative (ih (Nat.le_of_succ_le hk))
      simpa only [preact, dif_pos (show k < H from hk), Ops.linear_apply, mul_one, matrixEdge,
        Bool.false_eq_true, if_false] using (hW s).action ⟨k,hk⟩ false _ hf
  have act (s : Fin (t+1)) (a : Fin B) (k : Fin (H+1)) :=
    RowExpr.activation hs.diff hs.derivative (pre s a k.val (Nat.le_of_lt_succ k.isLt))
  have der (s : Fin (t+1)) (a : Fin B) (k : ℕ) (hk : k ≤ H) :
      RowExpr (fun w i _ => deriv φ (preact φ ξ (past w s) k a i)) :=
    RowExpr.map hs.derivative (v := fun _ => fun w i _ => preact φ ξ (past w s) k a i)
      (fun _ => pre s a k hk)
  have up (s : Fin (t+1)) (a : Fin B) (k : ℕ) (hk : k ≤ H) :
      RowExpr (fun w i _ => (w.n : ℝ) * upstream φ ξ (past w s) k a i) := by
    induction k with
    | zero => exact (hW s).output
    | succ k ih =>
      have hf := (ih (Nat.le_of_succ_le hk)).mul (der s a (H-k) (Nat.sub_le _ _))
      apply ((hW s).action ⟨H-1-k, by omega⟩ true _ hf).congr
      intro w i j
      simp only [upstream, dif_pos (show k < H from hk), Ops.linearT_apply, mul_one,
        matrixEdge, ↓reduceIte, Finset.mul_sum]
      exact Finset.sum_congr rfl fun b _ => by ring
  cases a with
  | feature s l a => exact act s a l
  | adjoint s l a =>
    apply ((up s a (H-l.val) (Nat.sub_le _ _)).mul (der s a l.val (Nat.le_of_lt_succ l.isLt))).congr
    intro w i j
    simp only [muSlotValue, sensitivity, mul_assoc]
  | signal s a =>
    apply RowExpr.map (hs.signals s.val a) (v := fun b w _ _ => logits φ ξ (past w s) b)
    intro b
    apply (((hW s).output.mul (act s b (Fin.last H))).column.mean).congr
    intro w i j
    have hn : (w.n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr w.pos.ne'
    simp only [logits, Ops.linear_apply, mul_one, Fin.val_last, mul_assoc, ← Finset.mul_sum,
      mul_div_cancel_left₀ _ hn]
  | inputWeight b => exact (hW (Fin.last t)).input b
  | outputWeight => exact (hW (Fin.last t)).output
  | probe b => exact RowExpr.probe (probes b)
  | action k b => exact (hW (Fin.last t)).action k false _ (RowExpr.probe (probes b))

/-- Each time slice of Q sees the same pair of source indices. -/
private lemma mu_bar_expr {p t : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (past : (w : MuSample H d p) → Fin (t+1) → Weights H d w.n)
    (hW : ∀ s, MuState (fun w => past w s)) (u : MuEdge H d) :
    RowExpr (fun w i j => rawUpdate (AbcdParam.mup (H+1)) φ ξ R t (past w) (u.atRow i j)) := by
  let x (w : MuSample H d p) := muSlotValue φ ξ R (past w) (m := 0) Fin.elim0 w.z
  have hx (a : MuSlot H d B t 0) : RowExpr (fun w i _ => x w i a) :=
    mu_state_slots φ ξ R hs past hW Fin.elim0 a
  have hb : RowExpr (fun w i j => muBar ξ R u (x w i) (x w j)) := by
    apply RowExpr.map (hs.optimizer u.layer t)
    intro s
    apply RowExpr.sum
    intro a
    apply (hx (.signal s a)).mul
    cases u with
    | input b => exact (hx (.adjoint s 0 a)).mul (RowExpr.scalar (Blocks.PLx.const (ξ a b)))
    | middle k => exact (hx (.adjoint s k.succ a)).mul (hx (.feature s k.castSucc a)).column
    | output => exact hx (.feature s (Fin.last H) a)
  exact hb.congr fun w i j => muBar_value φ ξ R (past w) Fin.elim0 w.z u i j

/-- A normalized square update acts by one empirical average in either orientation. -/
private lemma mu_history_state {p : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (g : Rows p → Gains H)
    (t : ℕ) (hg : ∀ s < t, ∀ l, Blocks.PLx (fun c => g c s l)) :
    ∀ b : Fin (t+1), MuState (fun w : MuSample H d p => MuPast φ ξ R ρ (g w.c) w.z t b) := by
  induction t with
  | zero => exact fun _ => mu_initial_state
  | succ t ih =>
    let past (w : MuSample H d p) := MuPast φ ξ R ρ (g w.c) w.z t
    let W (w : MuSample H d p) := past w (Fin.last t)
    let U (w : MuSample H d p) := rawUpdate (AbcdParam.mup (H+1)) φ ξ R t (past w)
    let W' (w : MuSample H d p) := MuPast φ ξ R ρ (g w.c) w.z (t+1) (Fin.last (t+1))
    let α (l : Layer H) (w : MuSample H d p) := R.η * g w.c t l
    have hp : ∀ s, MuState (fun w => past w s) :=
      ih (fun s h l => hg s (h.trans (Nat.lt_succ_self t)) l)
    have hw : MuState W := hp (Fin.last t)
    have hu (u : MuEdge H d) : RowExpr (fun w i j => U w (u.atRow i j)) :=
      mu_bar_expr φ ξ R hs past hp u
    have hα (l : Layer H) : RowExpr (fun (w : MuSample H d p) _ _ => α l w) :=
      RowExpr.scalar (Blocks.PLx.const_mul R.η (hg t (Nat.lt_succ_self t) l))
    have hc : RowExpr (fun (_ : MuSample H d p) _ _ => ρ) := RowExpr.scalar (Blocks.PLx.const ρ)
    have step (w : MuSample H d p) (e : Edge H d w.n) :
        W' w e = ρ * W w e - (α e.layer w * U w e) *
          (w.n : ℝ) ^ (-((AbcdParam.mup (H+1)).a e.layer + (AbcdParam.mup (H+1)).c e.layer)) := by
      simp only [W', W, U, α, past, MuPast, history, Fin.snoc_last, div_inv_eq_mul]
      ring
    have hnext : MuState W' := by
      constructor
      · intro b
        apply ((hc.mul (hw.input b)).sub ((hα 0).mul (hu (.input b)))).congr
        intro w i j
        rw [step]
        norm_num [MuEdge.atRow, Edge.layer, AbcdParam.mup, AbcdParam.uniform, layer_zero_ne_last]
      · apply ((hc.mul hw.output).sub ((hα (Fin.last (H+1))).mul (hu .output))).congr
        intro w i j
        rw [step]
        have hn : (w.n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr w.pos.ne'
        norm_num [MuEdge.atRow, Edge.layer, AbcdParam.mup, AbcdParam.uniform, Real.rpow_neg_one]
        <;> field_simp [hn] <;> ring
      · intro k tr v hv
        let l : Layer H := k.succ.castSucc
        have hmat : RowExpr (fun w i j => U w (matrixEdge k tr i j)) := by
          cases tr with
          | false => exact hu (.middle k)
          | true => exact (hu (.middle k)).swap
        apply ((hc.mul (hw.action k tr v hv)).sub ((hα l).mul (hmat.mul hv.column).mean)).congr
        intro w i j
        have hterm (b : Fin w.n) :
            W' w (matrixEdge k tr i b) * v w b b =
            ρ * (W w (matrixEdge k tr i b) * v w b b) -
              (α l w / w.n) * (U w (matrixEdge k tr i b) * v w b b) := by
          rw [step]
          have hl : (matrixEdge k tr i b : Edge H d w.n).layer = l := by cases tr <;> rfl
          rw [hl]
          have he : (AbcdParam.mup (H+1)).a l + (AbcdParam.mup (H+1)).c l = 1 := by
            norm_num [l, AbcdParam.mup, AbcdParam.uniform, Fin.castSucc_ne_last]
          rw [he, Real.rpow_neg_one]
          ring
        simp only [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
        ring
    intro b
    refine Fin.lastCases (motive := fun s => MuState (fun w : MuSample H d p =>
      MuPast φ ξ R ρ (g w.c) w.z (t+1) s)) hnext (fun s => ?_) b
    simpa only [MuPast, history, Fin.snoc_castSucc, past] using hp s

/-- The finite μ history keeps joint row addresses through every update [TP4b:1310–1311,2346–2367]. -/
theorem mu_history_registers {p m : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (t : ℕ) (g : Rows p → Gains H)
    (hg : ∀ s < t, ∀ l, Blocks.PLx (fun c => g c s l)) (probes : Fin m → Readout H d)
    (F : (MuSlot H d B t m → ℝ) → (MuSlot H d B t m → ℝ) → ℝ) (hF : MuKernelPL F) :
    ∃ (P : PrimitiveProgram H (d+1) p) (K : ℕ) (addr : MuSlot H d B t m → Fin (K+K))
      (result : Fin (K+K)), ∀ n, 0 < n → ∀ c z (i : Fin n),
        let x := muSlotValue φ ξ R
          (history (AbcdParam.mup (H+1)) φ ξ R (1-ρ) (fun _ s _ _ l => (g c s l)⁻¹) z t) probes z
        (∀ a, P.rows K c z i (addr a) = x i a) ∧
          P.rows K c z i result = (∑ j, F (x i) (x j)) / n := by
  let past (w : MuSample H d p) := MuPast φ ξ R ρ (g w.c) w.z t
  let v (a : MuSlot H d B t m) : RowField H d p :=
    fun w i _ => muSlotValue φ ξ R (past w) probes w.z i a
  have hv (a : MuSlot H d B t m) : RowExpr (v a) :=
    mu_state_slots φ ξ R hs past (mu_history_state φ ξ R hs ρ g t hg) probes a
  obtain ⟨P, K, addr, b, h⟩ := compile_row_exprs v hv F hF
  exact ⟨P, K, addr, b, fun n hn c z i => h ⟨n, hn, c, z⟩ i⟩

/-- Project the terminal register before taking a limit or specializing the gains. -/
private lemma mu_kernel_program {p m : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (t : ℕ) (g : Rows p → Gains H)
    (hg : ∀ s < t, ∀ l, Blocks.PLx (fun c => g c s l)) (probes : Fin m → Readout H d)
    (F : PairKernel (MuSlot H d B t m)) (hF : MuKernelPL F) :
    ∃ (P : PrimitiveProgram H (d+1) p) (K : ℕ) (f : Rows (K+K) → ℝ), Blocks.PLx f ∧
      ∀ n, 0 < n → ∀ c (z : Draw H d n), P.avg f c z =
        pairMean (muSlotValue φ ξ R (MuPast φ ξ R ρ (g c) z t) probes z) F := by
  obtain ⟨P, K, addr, b, hb⟩ := mu_history_registers φ ξ R hs ρ t g hg probes F hF
  refine ⟨P, K, fun w => w b, Blocks.PLx.coord b, ?_⟩
  intro n hn c z
  exact congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun i _ => (hb n hn c z i).2)

/-- The input coordinate is summed, while a square parameter uses one independent row index. -/
private def layerKernel {ι : Type} (l : Layer H) (F : MuEdge H d → PairKernel ι) : PairKernel ι :=
  if h₀ : l.val = 0 then fun x _ => ∑ b : Fin d, F (.input b) x x
  else if h : l.val ≤ H then F (.middle ⟨l.val-1, by omega⟩)
  else fun x _ => F .output x x

/-- Summing fixed input coordinates preserves joint pseudo-Lipschitz regularity. -/
private lemma layerKernel_pl {ι : Type} (l : Layer H) (F : MuEdge H d → PairKernel ι)
    (hF : ∀ u, MuKernelPL (F u)) : MuKernelPL (layerKernel l F) := by
  intro r x y hx hy
  unfold layerKernel
  split
  · exact Blocks.PLx.sum Finset.univ fun b _ => hF (.input b) x x hx hx
  · split
    · exact hF _ x y hx hy
    · exact hF .output x x hx hx

/-- The two row averages give precisely the denominator selected by the layer exponent. -/
private lemma layerKernel_value {n : ℕ} (hn : 0 < n) {ι : Type} (l : Layer H)
    (x : Fin n → ι → ℝ) (F : MuEdge H d → PairKernel ι) (U : Weights H d n)
    (h : ∀ u i j, F u (x i) (x j) = U (u.atRow i j)) :
    pairMean x (layerKernel l F) = layerSum U l / (n : ℝ) ^ (2 * NT.countExponent l) := by
  by_cases h₀ : l.val = 0
  · have he : 2 * NT.countExponent l = 1 := by norm_num [NT.countExponent, h₀]
    simp only [layerKernel, dif_pos h₀, pairMean_left hn, h, MuEdge.atRow, layerSum, he,
      Real.rpow_one]
  · by_cases hm : l.val ≤ H
    · have hl : l ≠ Fin.last (H+1) := by
        intro e
        rw [e] at hm
        exact (Nat.not_succ_le_self H) hm
      have he : 2 * NT.countExponent l = 2 := by norm_num [NT.countExponent, h₀, hl]
      simp only [layerKernel, dif_neg h₀, dif_pos hm, pairMean_double, h, MuEdge.atRow,
        layerSum, he, Real.rpow_two]
    · have hl : l = Fin.last (H+1) := by
        apply Fin.ext
        have := l.isLt
        change l.val = H+1
        omega
      have he : 2 * NT.countExponent l = 1 := by norm_num [NT.countExponent, hl]
      simp only [layerKernel, dif_neg h₀, dif_neg hm, pairMean_left hn, h, MuEdge.atRow,
        layerSum, he, Real.rpow_one]

/-- The square and both boundary energies are empirical tests in their physical μ units. -/
private def statKernel {t : ℕ} (ξ : Fin B → Fin d → ℝ) (R : Routine H B) :
    Statistic H B → PairKernel (MuSlot H d B t 0)
  | .logit a => fun x _ => x .outputWeight * x (.feature (Fin.last t) (Fin.last H) a)
  | .inputEnergy => fun x _ => ∑ b : Fin d, x (.inputWeight b) ^ 2
  | .outputEnergy => fun x _ => x .outputWeight ^ 2
  | .updateEnergy l => layerKernel l fun u x y => muBar ξ R u x y ^ 2

/-- Squaring an optimizer response is an admissible terminal test. -/
private lemma statKernel_pl {t : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (q : Statistic H B) : MuKernelPL (statKernel (t := t) ξ R q) := by
  cases q with
  | logit a =>
    intro k x y hx hy
    exact (hx .outputWeight).mul (hx (.feature (Fin.last t) (Fin.last H) a))
  | inputEnergy =>
    intro k x y hx hy
    exact Blocks.PLx.sum Finset.univ fun b _ => by
      simpa only [pow_two] using (hx (.inputWeight b)).mul (hx (.inputWeight b))
  | outputEnergy =>
    intro k x y hx hy
    simpa only [statKernel, pow_two] using (hx .outputWeight).mul (hx .outputWeight)
  | updateEnergy l =>
    change MuKernelPL (layerKernel l fun u x y => muBar ξ R u x y ^ 2)
    apply layerKernel_pl
    intro u k x y hx hy
    have hb := muBar_pl φ ξ R hs u x y hx hy
    simpa only [pow_two] using hb.mul hb

/-- Boundary products recover the physical logit and Frobenius readings at every positive width. -/
private lemma statKernel_value {n : ℕ} (hn : 0 < n) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) (γ : Gains H) (t : ℕ) (q : Statistic H B) (z : Draw H d n) :
    pairMean (muSlotValue φ ξ R (MuPast φ ξ R ρ γ z t) (m := 0) Fin.elim0 z)
        (statKernel ξ R q) = frozenStatistic φ ξ R ρ γ t q z := by
  cases q with
  | logit a =>
    have h : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    simp only [statKernel, pairMean_left hn, muSlotValue, frozenStatistic, logits,
      Ops.linear_apply, mul_one, Fin.val_last, mul_assoc, ← Finset.mul_sum]
    exact mul_div_cancel_left₀ _ h
  | inputEnergy =>
    rw [statKernel, pairMean_left hn]
    rfl
  | outputEnergy =>
    rw [statKernel, pairMean_left hn]
    rfl
  | updateEnergy l =>
    let past := MuPast φ ξ R ρ γ z t
    have h := layerKernel_value hn l (muSlotValue φ ξ R past (m := 0) Fin.elim0 z)
      (fun u x y => muBar ξ R u x y ^ 2)
      (fun e => rawUpdate (AbcdParam.mup (H+1)) φ ξ R t past e ^ 2)
      (fun u i j => congrArg (fun a : ℝ => a ^ 2) (muBar_value φ ξ R past Fin.elim0 z u i j))
    exact h

/-- The same finite code works for every value of its scalar inputs. -/
private lemma statistic_program {p : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (t : ℕ) (q : Statistic H B)
    (g : Rows p → Gains H) (hg : ∀ s < t, ∀ l, Blocks.PLx (fun c => g c s l)) :
    ∃ (P : PrimitiveProgram H (d+1) p) (K : ℕ) (f : Rows (K+K) → ℝ), Blocks.PLx f ∧
      ∀ n, 0 < n → ∀ c (z : Draw H d n), P.avg f c z = frozenStatistic φ ξ R ρ (g c) t q z := by
  obtain ⟨P, K, f, hf, he⟩ := mu_kernel_program φ ξ R hs ρ t g hg Fin.elim0 (statKernel ξ R q)
    (statKernel_pl φ ξ R hs q)
  exact ⟨P, K, f, hf, fun n hn c z => (he n hn c z).trans (statKernel_value hn φ ξ R ρ _ t q z)⟩

/-- Unroll the input, transpose, readout and outer updates before taking their kets [eqn:muP_op_update_wd]. -/
theorem frozen_readouts (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) : ∃ A : KetTable H d B, Represents A φ ξ R ρ := by
  have h (γ : Gains H) (t : ℕ) (q : Statistic H B) :
      ∃ a : Readout H d, ∀ n, 0 < n → ∀ z : Draw H d n, a.eval z = frozenStatistic φ ξ R ρ γ t q z := by
    obtain ⟨P, K, f, hf, he⟩ := statistic_program φ ξ R hs ρ t q (fun _ : Rows 0 => γ)
      (fun s _ l => Blocks.PLx.const (γ s l))
    exact ⟨⟨P, K, f, hf⟩, fun n hn z => he n hn 0 z⟩
  choose A hA using h
  exact ⟨A, hA⟩

/-- The ket is intrinsic to the finite observable, independently of its register layout [thm:MasterTheorem]. -/
theorem ket_table_unique (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (A A' : KetTable H d B) (hA : Represents A φ ξ R ρ) (hA' : Represents A' φ ξ R ρ)
    (γ : Gains H) (t : ℕ) (q : Statistic H B) : (A γ t q).ket = (A' γ t q).ket := by
  let F : Fin 2 → Readout H d := Fin.cons (A γ t q) (fun _ => A' γ t q)
  obtain ⟨z, hz⟩ := exists_readout_path F
  have h₀ : Tendsto (fun n => (A γ t q).eval (z n)) atTop (𝓝 (A γ t q).ket) := by
    simpa only [F, Fin.cons_zero] using hz 0
  have h₁ : Tendsto (fun n => (A' γ t q).eval (z n)) atTop (𝓝 (A' γ t q).ket) := by
    simpa only [F, Fin.cons_succ] using hz (Fin.succ (0 : Fin 1))
  refine tendsto_nhds_unique_of_eventuallyEq h₀ h₁ ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact (hA γ t q n hn (z n)).trans (hA' γ t q n hn (z n)).symm

def muDivisor (mode : Rule H) (ρ : ℝ) (A : KetTable H d B) (γ : Gains H) (s : ℕ)
    (l : Layer H) : ℝ :=
  let w := if l.val = 0 then Real.sqrt (A γ s .inputEnergy).ket
    else if l = Fin.last (H+1) then Real.sqrt (A γ s .outputEnergy).ket else |ρ| ^ s
  mode.divisor l (Real.sqrt (A γ s (.updateEnergy l)).ket) w

/-- At time s the tilde divides the bar by a scalar computed from the already trained kets. -/
def muGains (mode : Rule H) (ρ : ℝ) (A : KetTable H d B) : ℕ → Gains H
  | 0 => fun _ _ => 0
  | s+1 =>
    let γ := muGains mode ρ A s
    fun t l => if t = s then (muDivisor mode ρ A γ s l)⁻¹ else γ t l

/-- Pair a physical weight with a test in μ units (one normalized sum for a matrix operator). -/
def weightPair {n : ℕ} (l : Layer H) (W test : Weights H d n) : ℝ :=
  let p := AbcdParam.mup (H+1)
  (n : ℝ) ^ (p.a l + p.c l - 2 * NT.countExponent l) * layerSum (fun e => W e * test e) l

def PairReadings (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (test : (n : ℕ) → Draw H d n → Weights H d n) (before after bar : Readout H d) : Prop :=
  ∀ n, 0 < n → ∀ z : Draw H d n,
    let p := AbcdParam.mup (H+1)
    let ν : Divisor H d := fun _ s _ _ j => (γ s j)⁻¹
    let past := history p φ ξ R (1-ρ) ν z t
    before.eval z = weightPair l (past (Fin.last t)) (test n z) ∧
    after.eval z = weightPair l (trained p φ ξ R (1-ρ) ν (t+1) z) (test n z) ∧
    bar.eval z = layerSum (fun e => rawUpdate p φ ξ R t past e * test n z e) l /
      (n : ℝ) ^ (2 * NT.countExponent l)

/-- A square operator is tested against a product of two executed row-program observables. -/
def productProbe (row col : Readout H d) (v : Fin d → ℝ) (n : ℕ) (z : Draw H d n) :
    Weights H d n :=
  let u := fun i => row.test (row.program.rows row.K 0 z i)
  let x := fun j => col.test (col.program.rows col.K 0 z j)
  fun e => match e with
    | .input i j => u i * v j
    | .middle _ i j => u i * x j
    | .output j => x j

/-- A layer sum reads only edges in the selected physical tensor. -/
private theorem layerSum_eq_on {n : ℕ} (l : Layer H) {f g : Weights H d n}
    (h : ∀ e, e.layer = l → f e = g e) : layerSum f l = layerSum g l := by
  by_cases h₀ : l.val = 0
  · simp only [layerSum, dif_pos h₀]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    exact h (.input i j) (Fin.ext h₀.symm)
  · by_cases hm : l.val ≤ H
    · simp only [layerSum, dif_neg h₀, dif_pos hm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hk : l.val - 1 < H := by omega
      apply h (.middle ⟨l.val - 1, hk⟩ i j)
      apply Fin.ext
      change l.val - 1 + 1 = l.val
      omega
    · simp only [layerSum, dif_neg h₀, dif_neg hm]
      refine Finset.sum_congr rfl fun j _ => h (.output j) ?_
      apply Fin.ext
      have hl := l.isLt
      change H + 1 = l.val
      omega

/-- A weighted difference distributes over the edge sum. -/
private theorem layerSum_scaled_sub {n : ℕ} (l : Layer H) (f g : Weights H d n)
    (a b : ℝ) : layerSum (fun e => a * f e - b * g e) l =
      a * layerSum f l - b * layerSum g l := by
  by_cases h₀ : l.val = 0
  · simp only [layerSum, dif_pos h₀, Finset.sum_sub_distrib, Finset.mul_sum]
  · by_cases hm : l.val ≤ H
    · simp only [layerSum, dif_neg h₀, dif_pos hm, Finset.sum_sub_distrib, Finset.mul_sum]
    · simp only [layerSum, dif_neg h₀, dif_neg hm, Finset.sum_sub_distrib, Finset.mul_sum]

/-- Pairing the finite snoc update cancels the physical learning-rate scale. -/
private theorem finite_pair_equation (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (test : (n : ℕ) → Draw H d n → Weights H d n) (before after bar : Readout H d)
    (h : PairReadings φ ξ R ρ γ t l test before after bar)
    (n : ℕ) (hn : 0 < n) (z : Draw H d n) :
    after.eval z = ρ * before.eval z - R.η * γ t l * bar.eval z := by
  let p := AbcdParam.mup (H+1)
  let ν : Divisor H d := fun _ s _ _ j => (γ s j)⁻¹
  let past := history p φ ξ R (1-ρ) ν z t
  let f : Weights H d n := fun e => past (Fin.last t) e * test n z e
  let g : Weights H d n := fun e => rawUpdate p φ ξ R t past e * test n z e
  let C : ℝ := (n : ℝ) ^ (p.a l + p.c l - 2 * NT.countExponent l)
  let D : ℝ := (n : ℝ) ^ (-(p.a l + p.c l))
  have hρ : 1 - (1 - ρ) = ρ := by ring
  have hnR : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hCD : C * D = ((n : ℝ) ^ (2 * NT.countExponent l))⁻¹ := by
    dsimp only [C, D]
    rw [← Real.rpow_add hnR, ← Real.rpow_neg hnR.le]
    congr 1
    ring
  have hstep : layerSum (fun e => trained p φ ξ R (1-ρ) ν (t+1) z e * test n z e) l =
      layerSum (fun e => ρ * f e - (R.η * D * γ t l) * g e) l := by
    apply layerSum_eq_on l
    intro e he
    have hw : trained p φ ξ R (1-ρ) ν (t+1) z e =
        ρ * past (Fin.last t) e - R.η * D * rawUpdate p φ ξ R t past e * γ t l := by
      simp only [trained, history, Fin.snoc_last, hρ, he, ν, div_inv_eq_mul, D, past]
    rw [hw]
    dsimp only [f, g]
    ring
  obtain ⟨hb, ha, hg⟩ := h n hn z
  calc
    after.eval z = C * (ρ * layerSum f l - (R.η * D * γ t l) * layerSum g l) := by
      rw [ha]
      change C * layerSum _ l = _
      rw [hstep, layerSum_scaled_sub]
    _ = ρ * (C * layerSum f l) - (R.η * γ t l) * ((C * D) * layerSum g l) := by ring
    _ = ρ * before.eval z - R.η * γ t l * bar.eval z := by
      rw [hCD, hb, hg]
      simp only [weightPair, div_eq_mul_inv, C, f, g, past, ν, p] <;> ring

private def probePair (row col : Readout H d) : Fin 2 → Readout H d :=
  Fin.cons row (fun _ => col)

/-- Match the row and column of each probe with the corresponding optimizer operands. -/
private def probeFactor {t : ℕ} (v : Fin d → ℝ) : MuEdge H d → PairKernel (MuSlot H d B t 2)
  | .input b => fun x _ => x (.probe 0) * v b
  | .middle _ => fun x y => x (.probe 0) * y (.probe 1)
  | .output => fun x _ => x (.probe 1)

private def weightKernel {t : ℕ} (l : Layer H) (v : Fin d → ℝ) : PairKernel (MuSlot H d B t 2) :=
  if h₀ : l.val = 0 then fun x _ => ∑ b, x (.inputWeight b) * (x (.probe 0) * v b)
  else if hm : l.val ≤ H then fun x _ => x (.probe 0) * x (.action ⟨l.val-1, by omega⟩ 1)
  else fun x _ => x .outputWeight * x (.probe 1)

/-- Multiplying the executed probe by a boundary weight or matrix action preserves regularity. -/
private lemma weightKernel_pl {t : ℕ} (l : Layer H) (v : Fin d → ℝ) :
    MuKernelPL (weightKernel (t := t) (B := B) l v) := by
  intro k x y hx hy
  unfold weightKernel
  split
  · exact Blocks.PLx.sum Finset.univ fun b _ => (hx (.inputWeight b)).mul ((hx (.probe 0)).mul_const _)
  · split
    · exact (hx (.probe 0)).mul (hx (.action _ 1))
    · exact (hx .outputWeight).mul (hx (.probe 1))

/-- Testing the square physical weight uses its action on the executed column probe. -/
private lemma weightKernel_value {t n : ℕ} (hn : 0 < n) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (past : Fin (t+1) → Weights H d n) (z : Draw H d n) (l : Layer H)
    (row col : Readout H d) (v : Fin d → ℝ) :
    pairMean (muSlotValue φ ξ R past (probePair row col) z) (weightKernel l v) =
      weightPair l (past (Fin.last t)) (productProbe row col v n z) := by
  let p := AbcdParam.mup (H+1)
  change pairMean _ _ = (n : ℝ) ^ (p.a l + p.c l - 2 * NT.countExponent l) * layerSum _ l
  have hp₀ : probePair row col 0 = row := by simp only [probePair, Fin.cons_zero]
  have hp₁ : probePair row col 1 = col := by simp only [probePair, Fin.cons_one]
  by_cases h₀ : l.val = 0
  · have hl : l ≠ Fin.last (H+1) := by
      intro e
      rw [e] at h₀
      exact Nat.succ_ne_zero H h₀
    have hl₀ : l = 0 := Fin.ext h₀
    have he : p.a l + p.c l - 2 * NT.countExponent l = -1 := by
      norm_num [p, AbcdParam.mup, AbcdParam.uniform, NT.countExponent, h₀, hl, hl₀]
    simp only [weightKernel, dif_pos h₀, pairMean_left hn, muSlotValue, weightPair, he,
      Real.rpow_neg_one, layerSum, productProbe, div_eq_inv_mul]
    rfl
  · by_cases hm : l.val ≤ H
    · have hl : l ≠ Fin.last (H+1) := by
        intro e
        rw [e] at hm
        exact (Nat.not_succ_le_self H) hm
      have hl₀ : l ≠ 0 := fun e => h₀ (by simp [e])
      have he : p.a l + p.c l - 2 * NT.countExponent l = -1 := by
        norm_num [p, AbcdParam.mup, AbcdParam.uniform, NT.countExponent, h₀, hl, hl₀]
      simp only [weightKernel, dif_neg h₀, dif_pos hm, pairMean_left hn, muSlotValue,
        weightPair, he, Real.rpow_neg_one, layerSum, productProbe, div_eq_inv_mul]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_left_comm]
      rfl
    · have hl : l = Fin.last (H+1) := by
        apply Fin.ext
        have := l.isLt
        change l.val = H+1
        omega
      have he : p.a l + p.c l - 2 * NT.countExponent l = 0 := by
        norm_num [p, AbcdParam.mup, AbcdParam.uniform, NT.countExponent, hl]
      have h : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      simp only [weightKernel, dif_neg h₀, dif_neg hm, pairMean_left hn, muSlotValue,
        weightPair, he, Real.rpow_zero, one_mul, layerSum, productProbe, hp₁, mul_assoc,
        ← Finset.mul_sum]
      exact mul_div_cancel_left₀ _ h

/-- Specializing scalar inputs to a fixed gain schedule gives an ordinary program readout. -/
private lemma probe_kernel_readout (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (t : ℕ) (row col : Readout H d)
    (F : PairKernel (MuSlot H d B t 2)) (hF : MuKernelPL F) :
    ∃ A : Readout H d, ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      pairMean (muSlotValue φ ξ R (MuPast φ ξ R ρ γ z t) (probePair row col) z) F := by
  obtain ⟨P, K, f, hf, he⟩ := mu_kernel_program φ ξ R hs ρ t (fun _ : Rows 0 => γ)
    (fun s _ l => Blocks.PLx.const (γ s l)) (probePair row col) F hF
  exact ⟨⟨P, K, f, hf⟩, fun n hn z => he n hn 0 z⟩

/-- Both time slices and the raw bar use exactly the same probe programs and draw. -/
private lemma product_probe_readings (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H) (row col : Readout H d)
    (v : Fin d → ℝ) :
    ∃ before after bar, PairReadings φ ξ R ρ γ t l (productProbe row col v) before after bar := by
  have weight (s : ℕ) : ∃ A : Readout H d, ∀ n, 0 < n → ∀ z : Draw H d n,
      A.eval z = weightPair l (MuPast φ ξ R ρ γ z s (Fin.last s)) (productProbe row col v n z) := by
    obtain ⟨a, ha⟩ := probe_kernel_readout φ ξ R hs ρ γ s row col (weightKernel l v) (weightKernel_pl l v)
    exact ⟨a, fun n hn z => (ha n hn z).trans (weightKernel_value hn φ ξ R _ z l row col v)⟩
  let F (u : MuEdge H d) : PairKernel (MuSlot H d B t 2) :=
    fun x y => muBar ξ R u x y * probeFactor v u x y
  have hF (u : MuEdge H d) : MuKernelPL (F u) := by
    intro k x y hx hy
    apply (muBar_pl φ ξ R hs u x y hx hy).mul
    cases u with
    | input b => exact (hx (.probe 0)).mul_const (v b)
    | middle k => exact (hx (.probe 0)).mul (hy (.probe 1))
    | output => exact hx (.probe 1)
  obtain ⟨before, hb⟩ := weight t
  obtain ⟨after, ha⟩ := weight (t+1)
  obtain ⟨bar, hu⟩ := probe_kernel_readout φ ξ R hs ρ γ t row col (layerKernel l F) (layerKernel_pl l F hF)
  refine ⟨before, after, bar, ?_⟩
  intro n hn z
  refine ⟨hb n hn z, ha n hn z, (hu n hn z).trans ?_⟩
  apply layerKernel_value hn
  intro u i j
  dsimp only [F]
  rw [muBar_value]
  apply congrArg (fun x : ℝ => _ * x)
  cases u <;> rfl

/-- The weak bar equation holds for represented probes, which include every executed product probe. -/
theorem mu_weight_equation (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H) :
    (∀ test before after bar, PairReadings φ ξ R ρ γ t l test before after bar →
      after.ket = ρ * before.ket - R.η * γ t l * bar.ket) ∧
    (Smooth φ R → ∀ (row col : Readout H d) (v : Fin d → ℝ),
      ∃ before after bar, PairReadings φ ξ R ρ γ t l (productProbe row col v) before after bar) := by
  constructor
  · intro test before after bar h
    let F : Fin 3 → Readout H d := Fin.cons before (Fin.cons after (fun _ => bar))
    obtain ⟨z, hz⟩ := exists_readout_path F
    have hb : Tendsto (fun n => before.eval (z n)) atTop (𝓝 before.ket) := by
      simpa only [F, Fin.cons_zero] using hz 0
    have ha : Tendsto (fun n => after.eval (z n)) atTop (𝓝 after.ket) := by
      simpa only [F, Fin.cons_succ, Fin.cons_zero] using hz (Fin.succ (0 : Fin 2))
    have hg : Tendsto (fun n => bar.eval (z n)) atTop (𝓝 bar.ket) := by
      simpa only [F, Fin.cons_succ] using hz (Fin.succ (Fin.succ (0 : Fin 1)))
    have he : Tendsto (fun n => ρ * before.eval (z n) - R.η * γ t l * bar.eval (z n))
        atTop (𝓝 (ρ * before.ket - R.η * γ t l * bar.ket)) :=
      (tendsto_const_nhds.mul hb).sub (tendsto_const_nhds.mul hg)
    refine tendsto_nhds_unique_of_eventuallyEq ha he ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact finite_pair_equation φ ξ R ρ γ t l test before after bar h n hn (z n)
  · intro hs row col v
    exact product_probe_readings φ ξ R hs ρ γ t l row col v

def finiteMu (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  let p := AbcdParam.mup (H+1)
  logits φ ξ (trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t z)

/-- Gains after the final snoc cannot change any source weight in the prefix. -/
private lemma muPast_congr {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) (z : Draw H d n) (γ δ : Gains H) (t : ℕ)
    (h : ∀ s < t, γ s = δ s) : MuPast φ ξ R ρ γ z t = MuPast φ ξ R ρ δ z t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have hp := ih (fun s hs => h s (hs.trans (Nat.lt_succ_self t)))
    dsimp only [MuPast] at hp ⊢
    simp only [history, hp, h t (Nat.lt_succ_self t)]

/-- Truncating gains at the observation time also preserves the current raw update. -/
private lemma statistic_congr {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) (z : Draw H d n) (γ δ : Gains H) (t : ℕ) (q : Statistic H B)
    (h : ∀ s < t, γ s = δ s) :
    frozenStatistic φ ξ R ρ γ t q z = frozenStatistic φ ξ R ρ δ t q z := by
  have hp := muPast_congr φ ξ R ρ z γ δ t h
  dsimp only [MuPast] at hp
  cases q <;> simp only [frozenStatistic, hp]

/-- Frozen μ observables tolerate convergent adapted gain prefixes [thm:MasterTheorem, eqn:muP_in_update_gclip]. -/
theorem adapted_readout (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (t : ℕ) (q : Statistic H B) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (γ : ℕ → S → Gains H) (γ₀ : Gains H)
    (hγ : ∀ᵐ ω ∂μ, ∀ s < t, Tendsto (fun n => γ n ω s) atTop (𝓝 (γ₀ s))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => frozenStatistic φ ξ R ρ (γ n ω) t q (Z n ω)) atTop
      (𝓝 (A γ₀ t q).ket) := by
  let e : Fin t × Layer H ≃ Fin (t * ((H+1)+1)) := finProdFinEquiv
  let pack (δ : Gains H) : Rows (t * ((H+1)+1)) := fun b => δ (e.symm b).1.val (e.symm b).2
  let g (c : Rows (t * ((H+1)+1))) : Gains H := fun s l =>
    if h : s < t then c (e (⟨s,h⟩, l)) else γ₀ s l
  have hg (s : ℕ) (hst : s < t) (l : Layer H) : Blocks.PLx (fun c => g c s l) := by
    simpa only [g, dif_pos hst] using Blocks.PLx.coord (e (⟨s,hst⟩, l))
  have hpack (δ : Gains H) (s : ℕ) (hst : s < t) : g (pack δ) s = δ s := by
    funext l
    simp only [g, dif_pos hst, pack, Equiv.symm_apply_apply]
  obtain ⟨P, K, f, ⟨C, r, hf⟩, he⟩ := statistic_program φ ξ R hs ρ t q g hg
  have hread (n : ℕ) (hn : 0 < n) (δ : Gains H) (z : Draw H d n) :
      P.avg f (pack δ) z = frozenStatistic φ ξ R ρ δ t q z :=
    (he n hn (pack δ) z).trans (statistic_congr φ ξ R ρ z _ δ t q (hpack δ))
  have hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => pack (γ n ω)) atTop (𝓝 (pack γ₀)) := by
    filter_upwards [hγ] with ω hw
    apply tendsto_pi_nhds.mpr
    intro b
    exact tendsto_pi_nhds.mp (hw (e.symm b).1.val (e.symm b).1.isLt) (e.symm b).2
  have had := nexort_ae P K hZ (θ := fun n ω => pack (γ n ω)) (c₀ := pack γ₀) hθ
  have hfix := nexort_ae P K hZ (θ := fun _ _ => pack γ₀) (c₀ := pack γ₀)
    (ae_of_all μ fun _ => tendsto_const_nhds)
  filter_upwards [had, hfix, (A γ₀ t q).ae Z hZ] with ω ha hb hc
  have hk : P.encoded.ketAvg f (pack γ₀) = (A γ₀ t q).ket := by
    apply tendsto_nhds_unique_of_eventuallyEq (hb f C r hf) hc
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (hread n hn γ₀ (Z n ω)).trans (hA γ₀ t q n hn (Z n ω)).symm
  rw [← hk]
  apply (ha f C r hf).congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hread n hn (γ n ω) (Z n ω)

/-- The square matrix contributes n² independent squares, giving summable Chebyshev tails. -/
private lemma hidden_noise_energy (k : Fin H) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n =>
      (∑ i, ∑ j, (Z n ω).2 (k, i, j) ^ 2) / (n : ℝ) ^ 2) atTop (𝓝 1) := by
  classical
  let ν := gaussianReal 0 1
  let P (n : ℕ) := Measure.pi fun _ : Fin (n*n) => ν
  let e (n : ℕ) : Fin n × Fin n ≃ Fin (n*n) := finProdFinEquiv
  let ι (n : ℕ) (q : Fin (n*n)) : Programs.Idx H n := (k, (e n).symm q)
  let Y (n : ℕ) (ω : S) (q : Fin (n*n)) := (Z n ω).2 (ι n q)
  have hY (n : ℕ) : MeasurePreserving (Y n) μ (P n) := by
    let f (x : Programs.Idx H n → ℝ) (q : Fin (n*n)) := x (ι n q)
    have hi : Function.Injective (ι n) := fun _ _ h =>
      (e n).symm.injective (congrArg Prod.snd h)
    have hm (q : Fin (n*n)) : Measurable (fun x : Programs.Idx H n → ℝ => f x q) :=
      measurable_pi_apply _
    have hI : iIndepFun (fun (j : Programs.Idx H n) (x : Programs.Idx H n → ℝ) => x j)
        (Programs.matsLaw H n) := iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
    have hf : MeasurePreserving f (Programs.matsLaw H n) (P n) := by
      refine ⟨Measurable.of_eval hm, ?_⟩
      rw [(iIndepFun_iff_map_fun_eq_pi_map (fun q => (hm q).aemeasurable)).1 (hI.precomp hi)]
      unfold P
      congr 1
      funext q
      exact (measurePreserving_eval (fun _ : Programs.Idx H n => ν) (ι n q)).map_eq
    exact hf.comp (measurePreserving_snd.comp (hZ n))
  have hL : MemLp (fun x : ℝ => x ^ 2) 2 ν := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).2
    exact (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun x => by
      dsimp only
      rw [show 4 = 2 * 2 from rfl, pow_mul, sq_abs])
  have hmean : ∫ x : ℝ, x ^ 2 ∂ν = 1 := Limits.gaussAvg_sq 1
  let E (ε : ℝ) (n : ℕ) : Set (Fin (n*n) → ℝ) :=
    {y | ε ≤ |(∑ q, y q ^ 2) / ((n*n : ℕ) : ℝ) - 1|}
  have hbad (ε : ℝ) (hε : 0 < ε) : Rate.InvSqRate (fun n => P n (E ε n)) := by
    let C := Var[fun x : ℝ => x ^ 2; ν] / ε ^ 2
    refine ⟨ENNReal.ofReal C, ENNReal.ofReal_ne_top, fun n hn => ?_⟩
    have hn' : 0 < n := hn
    have h := Programs.lln_pi_gen ν hL (m := n*n) (Nat.mul_pos hn' hn') hε
    rw [hmean] at h
    refine h.trans_eq ?_
    calc
      _ = ENNReal.ofReal (C / (n : ℝ) ^ 2) := by
        congr 1
        simp only [C, Nat.cast_mul, div_div, pow_two (n : ℝ)]
        rw [mul_comm (ε ^ 2)]
      _ = _ := Rate.ofReal_div_sq C hn'.ne'
  have hav := ProgramsAS.ae_tendsto_of_summable (μ := P)
    (X := fun n y => (∑ q, y q ^ 2) / ((n*n : ℕ) : ℝ)) (c := 1)
    (fun ε hε => Rate.invSq_summable (fun _ => prob_le_one) (hbad ε hε)) μ Y
    (fun n => (hY n).measurable) (fun n => (hY n).map_eq)
  refine hav.mono fun ω hω => hω.congr fun n => ?_
  have hsum : (∑ q, Y n ω q ^ 2) = ∑ i, ∑ j, (Z n ω).2 (k, i, j) ^ 2 := by
    rw [← Equiv.sum_comp (e n), Fintype.sum_prod_type]
    simp [Y, ι]
  rw [hsum, Nat.cast_mul, ← pow_two (n : ℝ)]

/-- Squaring the width scale converts a mean energy into a normalized norm. -/
private lemma sqrt_width_energy {n : ℕ} (x : ℝ) (hx : 0 ≤ x) (b : ℝ) :
    Real.sqrt (x / (n : ℝ) ^ (2 * b)) = Real.sqrt x / (n : ℝ) ^ b := by
  rw [Real.sqrt_div hx, mul_comm 2 b, Real.rpow_mul (Nat.cast_nonneg n), Real.rpow_two,
    Real.sqrt_sq (Real.rpow_nonneg (Nat.cast_nonneg n) b)]

open scoped Matrix.Norms.Frobenius in
/-- Square current weights retain the decayed Gaussian Frobenius scale [TP4b:2555–2569]. -/
theorem hidden_weight_norm (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (t : ℕ) (k : Fin H)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (γ : ℕ → S → Gains H) (γ₀ : Gains H)
    (hγ : ∀ᵐ ω ∂μ, ∀ s < t, Tendsto (fun n => γ n ω s) atTop (𝓝 (γ₀ s))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n =>
      let W := trained (AbcdParam.mup (H+1)) φ ξ R (1-ρ)
        (fun _ u _ _ l => (γ n ω u l)⁻¹) t (Z n ω)
      Real.sqrt ((∑ i, ∑ j, W (.middle k i j) ^ 2) / n)) atTop (𝓝 (|ρ| ^ t)) := by
  obtain ⟨A, hA⟩ := frozen_readouts φ ξ R hs ρ
  let p := AbcdParam.mup (H+1)
  let l : Layer H := k.succ.castSucc
  have hkLt := k.isLt
  have h0 : l.val ≠ 0 := by
    change k.val + 1 ≠ 0
    omega
  have hl : l ≠ Fin.last (H+1) := by
    intro he
    have hv : k.val + 1 = H + 1 := congrArg Fin.val he
    omega
  have hm : l.val ≤ H := by
    change k.val + 1 ≤ H
    omega
  have hk : (⟨l.val - 1, by omega⟩ : Fin H) = k := by
    apply Fin.ext
    change k.val + 1 - 1 = k.val
    omega
  have h0' : l ≠ 0 := fun h => h0 (by simp [h])
  have hc : NT.countExponent l = 1 := if_neg (fun h => h.elim h0 hl)
  have hab : p.a l + p.b l = 1/2 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, h0', hl]
  have hac : p.a l + p.c l = 1 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, h0', hl]
  let past (n : ℕ) (ω : S) (s : ℕ) :=
    history p φ ξ R (1-ρ) (fun _ u _ _ j => (γ n ω u j)⁻¹) (Z n ω) s
  let W (n : ℕ) (ω : S) (s : ℕ) : Matrix (Fin n) (Fin n) ℝ := fun i j =>
    past n ω s (Fin.last s) (.middle k i j)
  let U (n : ℕ) (ω : S) (s : ℕ) : Matrix (Fin n) (Fin n) ℝ := fun i j =>
    rawUpdate p φ ξ R s (past n ω s) (.middle k i j)
  let F (n : ℕ) (V : Matrix (Fin n) (Fin n) ℝ) := ‖V‖ / Real.sqrt n
  have hnorm (n : ℕ) (V : Matrix (Fin n) (Fin n) ℝ) :
      ‖V‖ = Real.sqrt (∑ i, ∑ j, V i j ^ 2) := by
    rw [Matrix.frobenius_norm_def, Real.sqrt_eq_rpow]
    simp only [Real.norm_eq_abs, Real.rpow_two, sq_abs]
  have hF (n : ℕ) (V : Matrix (Fin n) (Fin n) ℝ) :
      F n V = Real.sqrt ((∑ i, ∑ j, V i j ^ 2) / n) := by
    have hsq : 0 ≤ ∑ i, ∑ j, V i j ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    calc
      F n V = Real.sqrt (∑ i, ∑ j, V i j ^ 2) / Real.sqrt n :=
        congrArg (fun x => x / Real.sqrt n) (hnorm n V)
      _ = _ := (Real.sqrt_div hsq _).symm
  have hstep (n : ℕ) (ω : S) (s : ℕ) :
      W n ω (s+1) = ρ • W n ω s - (R.η * γ n ω s l / (n : ℝ)) • U n ω s := by
    ext i j
    rw [Matrix.sub_apply, Matrix.smul_apply, Matrix.smul_apply, smul_eq_mul, smul_eq_mul]
    simp only [W, U, past, history, Fin.snoc_last, Edge.layer,
      show k.succ.castSucc = l from rfl, hac, Real.rpow_neg_one, div_eq_mul_inv, inv_inv]
    ring
  have hlim (s : ℕ) (hst : s ≤ t) :
      ∀ᵐ ω ∂μ, Tendsto (fun n => F n (W n ω s)) atTop (𝓝 (|ρ| ^ s)) := by
    induction s with
    | zero =>
      filter_upwards [hidden_noise_energy k Z hZ] with ω hω
      simp only [pow_zero]
      have h := Real.continuous_sqrt.continuousAt.tendsto.comp hω
      rw [Real.sqrt_one] at h
      apply h.congr
      intro n
      rw [hF]
      change Real.sqrt ((∑ i, ∑ j, (Z n ω).2 (k, i, j) ^ 2) / (n : ℝ) ^ 2) =
        Real.sqrt ((∑ i, ∑ j, (W n ω 0) i j ^ 2) / n)
      have hn : (((n : ℝ) ^ (-(1/2) : ℝ)) ^ (2 : ℕ)) = (n : ℝ)⁻¹ := by
        rw [← Real.rpow_two, ← Real.rpow_mul (Nat.cast_nonneg n)]
        norm_num [Real.rpow_neg_one]
      apply congrArg Real.sqrt
      simp only [W, past, history, initial, Edge.layer, show k.succ.castSucc = l from rfl, hab,
        Edge.noise, mul_pow, hn, ← Finset.mul_sum, pow_two (n : ℝ)]
      ring
    | succ s ih =>
      have hs' : s < t := hst
      have hp : ∀ᵐ ω ∂μ, ∀ u < s, Tendsto (fun n => γ n ω u) atTop (𝓝 (γ₀ u)) :=
        hγ.mono fun _ hw u hu => hw u (hu.trans hs')
      filter_upwards [ih hs'.le, adapted_readout φ ξ R hs ρ A hA s (.updateEnergy l) Z hZ γ γ₀ hp,
        hγ] with ω hw hu hg
      have hu' : Tendsto (fun n => ‖U n ω s‖ / (n : ℝ)) atTop
          (𝓝 (Real.sqrt (A γ₀ s (.updateEnergy l)).ket)) := by
        apply (Real.continuous_sqrt.continuousAt.tendsto.comp hu).congr
        intro n
        simp only [Function.comp_apply, frozenStatistic, hc, mul_one, layerSum, dif_neg h0,
          dif_pos hm, hk, hnorm]
        simpa only [mul_one, Real.rpow_one] using
          sqrt_width_energy (n := n) (∑ i, ∑ j, (U n ω s i j) ^ 2)
            (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) 1
      have hg' := (tendsto_pi_nhds.mp (hg s hs')) l
      have hη : Tendsto (fun n => |R.η * γ n ω s l|) atTop (𝓝 (|R.η * γ₀ s l|)) :=
        (hg'.const_mul R.η).abs
      have hwidth : Tendsto (fun n : ℕ => (Real.sqrt (n : ℝ))⁻¹) atTop (𝓝 0) :=
        tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
      have hb := (hη.mul hu').mul hwidth
      rw [mul_zero] at hb
      have hdiff : Tendsto (fun n => F n (W n ω (s+1)) - |ρ| * F n (W n ω s)) atTop (𝓝 0) := by
        apply tendsto_iff_dist_tendsto_zero.2
        refine squeeze_zero (fun _ => dist_nonneg) ?_ hb
        intro n
        rw [Real.dist_eq, sub_zero]
        let X := W n ω (s+1)
        let Y : Matrix (Fin n) (Fin n) ℝ := ρ • W n ω s
        have hXY : X - Y = -((R.η * γ n ω s l / (n : ℝ)) • U n ω s) := by
          change W n ω (s+1) - Y = _
          rw [hstep]
          change Y - _ - Y = _
          abel
        calc
          _ = |‖X‖ - ‖Y‖| / Real.sqrt n := by
            simp only [F, X, Y, norm_smul, Real.norm_eq_abs]
            rw [← mul_div_assoc, ← sub_div, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
          _ ≤ ‖X - Y‖ / Real.sqrt n :=
            div_le_div_of_nonneg_right (abs_norm_sub_norm_le X Y) (Real.sqrt_nonneg _)
          _ = _ := by
            rw [hXY, norm_neg, norm_smul, Real.norm_eq_abs, abs_div, Nat.abs_cast]
            simp only [div_eq_mul_inv]
            ring
      have h := hdiff.add (hw.const_mul (|ρ|))
      rw [zero_add, mul_comm (|ρ|), ← pow_succ] at h
      exact h.congr fun n => sub_add_cancel _ _
  exact (hlim t le_rfl).mono fun ω hw => hw.congr fun n => hF n (W n ω t)

/-- Read the divisor in width-independent units from the executed history. -/
private def observedDivisor (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) {n : ℕ} (z : Draw H d n) (s : ℕ) (l : Layer H) : ℝ :=
  let p := AbcdParam.mup (H+1)
  let past := history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s
  let w : Weights H d n := fun e => (n : ℝ) ^ (p.a e.layer) * past (Fin.last s) e
  let u := rawUpdate p φ ξ R s past
  let scale := (n : ℝ) ^ mode.exponent p l
  mode.divisor l (Real.sqrt (layerSum (fun e => u e ^ 2) l) / scale)
    (Real.sqrt (layerSum (fun e => w e ^ 2) l) / scale)

/-- Freezing the observed divisors reproduces every weight in the executed history. -/
private lemma observed_history (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (s : ℕ) :
    let p := AbcdParam.mup (H+1)
    history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s =
      history p φ ξ R (1-ρ) (fun _ t _ _ l => observedDivisor mode φ ξ R ρ z t l) z s := by
  dsimp only
  let p := AbcdParam.mup (H+1)
  change history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s =
    history p φ ξ R (1-ρ) (fun _ t _ _ l => observedDivisor mode φ ξ R ρ z t l) z s
  induction s with
  | zero => rfl
  | succ s ih =>
    let past := history p φ ξ R (1-ρ)
      (fun _ t _ _ l => observedDivisor mode φ ξ R ρ z t l) z s
    rw [history, history, ih]
    apply congrArg (Fin.snoc (α := fun _ => Weights H d n) past)
    funext e
    let l := e.layer
    let W := past (Fin.last s)
    let u := rawUpdate p φ ξ R s past
    let w : Weights H d n := fun e' => (n : ℝ) ^ (p.a e'.layer) * W e'
    let ν := observedDivisor mode φ ξ R ρ z s l
    change (1 - (1-ρ)) * W e -
        R.η * (n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) * u e /
          mode.finite p n s w u l =
      (1 - (1-ρ)) * W e - R.η * (n : ℝ) ^ (-(p.a l + p.c l)) * u e / ν
    have hν : mode.finite p n s w u l = (n : ℝ) ^ mode.exponent p l * ν := by
      have ih' : history (mode.param (AbcdParam.mup (H+1))) φ ξ R (1-ρ)
          (mode.finite (AbcdParam.mup (H+1))) z s = past := ih
      simp only [ν, observedDivisor, ih', Rule.finite]
      rfl
    rw [hν]
    simpa only [div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using
      congrArg (fun x => (1 - (1-ρ)) * W e - R.η * u e * x)
        (effective_step mode p l n hn ν)

/-- The capped divisor is continuous in the norm it reads. -/
private lemma continuous_cap (θ : Option (Layer H → ℝ)) (l : Layer H) :
    Continuous (cap θ l) := by
  cases θ with
  | none => exact continuous_id
  | some v => exact continuous_id.min continuous_const

/-- Normalize the executed Frobenius readings before taking their ket limits. -/
private lemma observed_divisor_limit (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (s : ℕ) (l : Layer H) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (γ₀ : Gains H)
    (hγ : ∀ᵐ ω ∂μ, ∀ u < s, Tendsto (fun n t => (observedDivisor mode φ ξ R ρ (Z n ω) u t)⁻¹)
      atTop (𝓝 (γ₀ u))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => observedDivisor mode φ ξ R ρ (Z n ω) s l) atTop
      (𝓝 (muDivisor mode ρ A γ₀ s l)) := by
  cases mode with
  | unscaled =>
    exact ae_of_all μ fun _ => tendsto_const_nhds
  | update θ =>
    let γ : ℕ → S → Gains H := fun n ω u j => (observedDivisor (.update θ) φ ξ R ρ (Z n ω) u j)⁻¹
    filter_upwards [adapted_readout φ ξ R hs ρ A hA s (.updateEnergy l) Z hZ γ γ₀ hγ] with ω hω
    have h := (continuous_cap θ l).continuousAt.tendsto.comp
      (Real.continuous_sqrt.continuousAt.tendsto.comp hω)
    apply h.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hh := observed_history (.update θ) φ ξ R ρ hn (Z n ω) s
    simp only [observedDivisor, hh, frozenStatistic, γ, inv_inv, Rule.divisor, Rule.exponent,
      Function.comp_apply]
    apply congrArg (cap θ l)
    apply sqrt_width_energy
    unfold layerSum
    split
    · exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    · split
      · exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
      · exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  | current θ =>
    let p := AbcdParam.mup (H+1)
    let γ : ℕ → S → Gains H := fun n ω u j => (observedDivisor (.current θ) φ ξ R ρ (Z n ω) u j)⁻¹
    have hobs (n : ℕ) (hn : 0 < n) (ω : S) :
        observedDivisor (.current θ) φ ξ R ρ (Z n ω) s l =
          cap θ l (Real.sqrt (layerSum (fun e =>
            ((n : ℝ) ^ (p.a e.layer) *
              trained p φ ξ R (1-ρ) (fun _ u _ _ j => (γ n ω u j)⁻¹) s (Z n ω) e) ^ 2) l) /
            (n : ℝ) ^ (NT.countExponent l - p.b l)) := by
      have hh := observed_history (.current θ) φ ξ R ρ hn (Z n ω) s
      simp only [observedDivisor, hh, Rule.divisor, Rule.exponent, p, trained, γ, inv_inv]
    by_cases h0 : l.val = 0
    · have hl : l ≠ Fin.last (H+1) := by
        intro he
        rw [he] at h0
        change H + 1 = 0 at h0
        omega
      have h0' : l = 0 := Fin.ext h0
      have ha : p.a l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0']
      have hb : p.b l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0']
      have hc : NT.countExponent l = 1/2 := if_pos (Or.inl h0)
      have hi (n : ℕ) (i : Fin n) (j : Fin d) : (Edge.input i j : Edge H d n).layer = l := by
        apply Fin.ext
        simpa only [Edge.layer, Fin.val_zero] using h0.symm
      filter_upwards [adapted_readout φ ξ R hs ρ A hA s .inputEnergy Z hZ γ γ₀ hγ] with ω hω
      have h := (continuous_cap θ l).continuousAt.tendsto.comp
        (Real.continuous_sqrt.continuousAt.tendsto.comp hω)
      rw [muDivisor, if_pos h0, Rule.divisor]
      apply h.congr'
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      rw [hobs n hn ω]
      simp only [Function.comp_apply, frozenStatistic, trained, layerSum, dif_pos h0, hi, ha, hb,
        Real.rpow_zero, one_mul, hc, sub_zero]
      apply congrArg (cap θ l)
      rw [Real.sqrt_div' _ (Nat.cast_nonneg n), Real.sqrt_eq_rpow (n : ℝ)]
    · by_cases hl : l = Fin.last (H+1)
      · have hm : ¬ l.val ≤ H := by
          rw [hl]
          change ¬ H + 1 ≤ H
          omega
        have ha : p.a (Fin.last (H+1)) = 1 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform]
        have hb : p.b l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, hl]
        have hc : NT.countExponent l = 1/2 := if_pos (Or.inr hl)
        filter_upwards [adapted_readout φ ξ R hs ρ A hA s .outputEnergy Z hZ γ γ₀ hγ] with ω hω
        have h := (continuous_cap θ l).continuousAt.tendsto.comp
          (Real.continuous_sqrt.continuousAt.tendsto.comp hω)
        rw [muDivisor, if_neg h0, if_pos hl, Rule.divisor]
        apply h.congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        rw [hobs n hn ω]
        simp only [Function.comp_apply, frozenStatistic, trained, layerSum, dif_neg h0, dif_neg hm,
          Edge.layer, ha, hb, Real.rpow_one, hc, sub_zero]
        apply congrArg (cap θ l)
        rw [Real.sqrt_div' _ (Nat.cast_nonneg n), Real.sqrt_eq_rpow (n : ℝ)]
      · have hne : l.val ≠ H + 1 := fun he => hl (Fin.ext he)
        have hlt := l.isLt
        have hm : l.val ≤ H := by omega
        let k : Fin H := ⟨l.val - 1, by omega⟩
        have hk : (⟨l.val - 1, by omega⟩ : Fin H) = k := rfl
        have hi (n : ℕ) (i j : Fin n) : (Edge.middle k i j : Edge H d n).layer = l := by
          apply Fin.ext
          change l.val - 1 + 1 = l.val
          omega
        have h0' : l ≠ 0 := fun h => h0 (by simp [h])
        have ha : p.a l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, h0', hl]
        have hb : p.b l = 1/2 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, h0', hl]
        have hc : NT.countExponent l = 1 := if_neg (fun h => h.elim h0 hl)
        filter_upwards [hidden_weight_norm φ ξ R hs ρ s k Z hZ γ γ₀ hγ] with ω hω
        have h := (continuous_cap θ l).continuousAt.tendsto.comp hω
        rw [muDivisor, if_neg h0, if_neg hl, Rule.divisor]
        apply h.congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        rw [hobs n hn ω]
        simp only [Function.comp_apply, layerSum, dif_neg h0, dif_pos hm, hk, hi, ha, hb,
          Real.rpow_zero, one_mul, hc, show (1 : ℝ) - 1/2 = 1/2 by norm_num]
        apply congrArg (cap θ l)
        rw [Real.sqrt_div' _ (Nat.cast_nonneg n), Real.sqrt_eq_rpow (n : ℝ)]

/-- Closing the finite scalar feedback gives the three tilted μ updates [eqn:muP_in_update_gclip, eqn:muP_op_update_gclip, eqn:muP_out_update_gclip]. -/
theorem mu_feedback (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (T : ℕ) (hpos : ∀ s < T, ∀ l, 0 < muDivisor mode ρ A (muGains mode ρ A s) s l)
    {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
      (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket)) := by
  let γ : ℕ → S → Gains H := fun n ω u l => (observedDivisor mode φ ξ R ρ (Z n ω) u l)⁻¹
  have hprefix (s : ℕ) (hsT : s ≤ T) :
      ∀ᵐ ω ∂μ, ∀ u < s, Tendsto (fun n => γ n ω u) atTop (𝓝 (muGains mode ρ A s u)) := by
    induction s with
    | zero => exact ae_of_all μ fun _ u hu => (Nat.not_lt_zero u hu).elim
    | succ s ih =>
      have hsT' : s < T := hsT
      have hp := ih (Nat.le_of_lt hsT')
      have hnext : ∀ᵐ ω ∂μ, ∀ l, Tendsto (fun n => γ n ω s l) atTop
          (𝓝 (muDivisor mode ρ A (muGains mode ρ A s) s l)⁻¹) := by
        rw [ae_all_iff]
        intro l
        exact (observed_divisor_limit mode φ ξ R hs ρ A hA s l Z hZ _ hp).mono fun _ hω =>
          (tendsto_inv₀ (ne_of_gt (hpos s hsT' l))).comp hω
      filter_upwards [hp, hnext] with ω hω hn
      intro u hu
      rcases Nat.lt_succ_iff_lt_or_eq.mp hu with hlt | rfl
      · simpa only [muGains, if_neg (Nat.ne_of_lt hlt)] using hω u hlt
      · apply tendsto_pi_nhds.mpr
        intro l
        simpa only [muGains, if_pos rfl] using hn l
  rw [ae_all_iff]
  intro t
  by_cases ht : t ≤ T
  · have hlogs : ∀ᵐ ω ∂μ, ∀ a, Tendsto (fun n => frozenStatistic φ ξ R ρ (γ n ω) t
        (.logit a) (Z n ω)) atTop (𝓝 (A (muGains mode ρ A t) t (.logit a)).ket) := by
      rw [ae_all_iff]
      intro a
      exact adapted_readout φ ξ R hs ρ A hA t (.logit a) Z hZ γ _ (hprefix t ht)
    filter_upwards [hlogs] with ω hω
    intro _
    apply tendsto_pi_nhds.mpr
    intro a
    apply (hω a).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hh := observed_history mode φ ξ R ρ hn (Z n ω) t
    simp only [finiteMu, trained, frozenStatistic, hh, γ, inv_inv]
  · exact ae_of_all μ fun _ h => (ht h).elim

/-- μP with decay and either Frobenius rule on the executed MLP [defn:muPgradclip, defn:muPgradclip2]. -/
theorem clipped_mu_limit (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) :
    ∃ A : KetTable H d B, Represents A φ ξ R ρ ∧ ∀ T : ℕ,
      (∀ s < T, ∀ l, 0 < muDivisor mode ρ A (muGains mode ρ A s) s l) →
      ∀ {S : Type u} [MeasurableSpace S] (μ : Measure S) (Z : (n : ℕ) → S → Draw H d n),
        (∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) →
        ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
          (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket)) := by
  obtain ⟨A,hA⟩ := frozen_readouts φ ξ R hs ρ
  refine ⟨A, hA, ?_⟩
  intro T hp S inst μ Z hZ
  exact mu_feedback mode φ ξ R hs ρ A hA T hp Z hZ

end TensorEngine.TP4bLimits.Clip
