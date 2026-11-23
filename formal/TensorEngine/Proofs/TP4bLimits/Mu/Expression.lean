import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.OuterAS.Copy
import Mathlib.Analysis.Calculus.FDeriv.Basic

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)

/-- Physical matrices include the initialization factor in [TP4b:1875-1892]. -/
structure Weights (M V S n : ℕ) where
  matrix : Fin M → Fin n → Fin n → ℝ
  vector : Fin V → Fin n → ℝ
  scalar : Fin S → ℝ

variable {M V S n : ℕ}

def initial (c : Fin S → ℝ) (x : PrimitiveDraw M V n) : Weights M V S n where
  matrix m i j := x.2 (m, i, j) / Real.sqrt n
  vector v i := x.1 i v
  scalar := c

/-- Expression form of a finite Def. 2.6.1 prefix, with Avg represented by a broadcast. -/
inductive Row (M V S : ℕ) where
  | vector (v : Fin V)
  | scalar (s : Fin S)
  | mul (m : Fin M) (transpose : Bool) (arg : Row M V S)
  | outer {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) (args : Fin k → Row M V S)

namespace Row

def eval (w : Weights M V S n) : Row M V S → Fin n → ℝ
  | .vector v => w.vector v
  | .scalar s => fun _ => w.scalar s
  | .mul m tr e =>
      if tr then Ops.linearT 1 (w.matrix m) (eval w e) else Ops.linear 1 (w.matrix m) (eval w e)
  | .outer (r := r) f es => fun i =>
      (∑ b : Fin r → Fin n, f (fun a j => eval w (es j) (Fin.cases i b a))) / (n : ℝ) ^ r

def point {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row M V S) : Row M V S :=
  .outer (r := 0) (fun z => f (z 0)) es

def const (c : ℝ) : Row M V S := point (fun _ => c) (Fin.elim0 : Fin 0 → _)

def avg (e : Row M V S) : Row M V S := .outer (r := 1) (k := 1) (fun z => z 1 0) (fun _ => e)

def sum {k : ℕ} (es : Fin k → Row M V S) : Row M V S := point (fun z => ∑ j, z j) es

def times (a b : Row M V S) : Row M V S := point (fun z => z 0 * z 1) ![a, b]

def plusScaled (a : Row M V S) (η : ℝ) (b : Row M V S) : Row M V S :=
  point (fun z => z 0 + η * z 1) ![a, b]

end Row

/-- Finite-dimensional sup-norm PL on the separate OuterNonlin slots. -/
def KernelPL {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) : Prop :=
  ∃ (L : ℝ) (p : ℕ), Limits.PLn f L p

def slotPartial {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) (a : Fin (r + 1)) (j : Fin k)
    (x : Fin (r + 1) → Fin k → ℝ) : ℝ :=
  fderiv ℝ f x (fun b l => if b = a ∧ l = j then 1 else 0)

def SmoothKernel {r k : ℕ} (f : (Fin (r + 1) → Fin k → ℝ) → ℝ) : Prop :=
  Differentiable ℝ f ∧ ∀ a j, KernelPL (slotPartial f a j)

def Row.kernels (C : ∀ {r k : ℕ}, ((Fin (r + 1) → Fin k → ℝ) → ℝ) → Prop) :
    Row M V S → Prop
  | .vector _ | .scalar _ => True
  | .mul _ _ e => e.kernels C
  | .outer f es => C f ∧ ∀ j, (es j).kernels C

/-- A common finite G10 trace for a selection of rows, including their shared Gaussian labels. -/
structure Encoding {D : ℕ} (es : Fin D → Row M V S) where
  prog : PrimitiveProgram M V S
  length : ℕ
  slot : Fin D → Fin (length + length)
  correct : ∀ {n} (c : Fin S → ℝ) (x : PrimitiveDraw M V n) (i : Fin n) (j : Fin D),
    prog.rows length c x i (slot j) = (es j).eval (initial c x) i

/-- One instruction with its order and kernel kept together. -/
private structure TraceLine (M V S k : ℕ) where
  step : PrimitiveStep M V
  order : ℕ
  -- The scalar tuple supplies the dimension left undefined at [TP4b:1034] (paper notes §9a#7).
  kernel : (Fin S → ℝ) → (Fin (k + k) → ℝ) → (Fin order → Fin (k + k) → ℝ) → ℝ
  regular : ∃ (L : ℝ) (p : ℕ),
    Limits.PLn (fun x : (Fin S → ℝ) × Slots k order => kernel x.1 x.2.1 x.2.2) L p

private def traceLine (P : PrimitiveProgram M V S) (k : ℕ) : TraceLine M V S k :=
  ⟨P.step k, P.order k, fun c => P.kernel c k, P.regular k⟩

private def traceProgram (lines : (k : ℕ) → TraceLine M V S k) : PrimitiveProgram M V S where
  step k := (lines k).step
  order k := (lines k).order
  kernel c k := (lines k).kernel c
  regular k := (lines k).regular

private def emptyLine (step : PrimitiveStep M V) (cst : ℝ) (k : ℕ) : TraceLine M V S k :=
  ⟨step, 0, fun _ _ _ => cst, ⟨0, 0, fun x y => by simp⟩⟩

/-- Keep the G-vars and companion registers in their respective halves. -/
private def mapSlot {k l : ℕ} (f : Fin k → Fin l) : Fin (k + k) → Fin (l + l) :=
  Fin.addCases (fun j => Fin.castAdd l (f j)) (fun j => Fin.natAdd l (f j))

/-- An unshifted block retains its slot numbering. -/
private lemma mapSlot_id (k : ℕ) : mapSlot (id : Fin k → Fin k) = id := by
  funext j
  refine Fin.addCases (fun a => ?_) (fun a => ?_) j
  · simp only [mapSlot, Fin.addCases_left, id_eq]
  · simp only [mapSlot, Fin.addCases_right, id_eq]

/-- Successive embeddings act independently on each half of the row. -/
private lemma mapSlot_comp {k l m : ℕ} (f : Fin k → Fin l) (g : Fin l → Fin m)
    (j : Fin (k + k)) : mapSlot g (mapSlot f j) = mapSlot (g ∘ f) j := by
  refine Fin.addCases (fun a => ?_) (fun a => ?_) j
  · simp only [mapSlot, Fin.addCases_left, Function.comp_apply]
  · simp only [mapSlot, Fin.addCases_right, Function.comp_apply]

/-- Gathering coordinates contracts the joint norm, including the scalar tuple. -/
private def gatherSlots {k l r : ℕ} (e : Fin (k + k) → Fin (l + l)) :
    ((Fin S → ℝ) × Slots l r) →+ ((Fin S → ℝ) × Slots k r) where
  toFun x := (x.1, (fun j => x.2.1 (e j), fun b j => x.2.2 b (e j)))
  map_zero' := rfl
  map_add' _ _ := rfl

/-- Each gathered coordinate is bounded by the norm of the original joint input. -/
private lemma gatherSlots_norm {k l r : ℕ} (e : Fin (k + k) → Fin (l + l))
    (x : (Fin S → ℝ) × Slots l r) : ‖gatherSlots e x‖ ≤ ‖x‖ := by
  change ‖(x.1, (fun j => x.2.1 (e j), fun b j => x.2.2 b (e j)))‖ ≤ ‖x‖
  simp only [Prod.norm_mk] at ⊢
  refine max_le (norm_fst_le x) (max_le ?_ ?_)
  · refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun j => ?_
    exact (norm_le_pi_norm x.2.1 (e j)).trans ((norm_fst_le x.2).trans (norm_snd_le x))
  · refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun b =>
      (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun j => ?_
    exact (norm_le_pi_norm (x.2.2 b) (e j)).trans
      ((norm_le_pi_norm x.2.2 b).trans ((norm_snd_le x.2).trans (norm_snd_le x)))

private def TraceLine.gather {k l : ℕ} (L : TraceLine M V S k)
    (e : Fin (k + k) → Fin (l + l)) : TraceLine M V S l where
  step := L.step
  order := L.order
  kernel c u v := L.kernel c (fun j => u (e j)) (fun b j => v b (e j))
  regular := by
    obtain ⟨C, p, h⟩ := L.regular
    exact ⟨|C|, p, h.comp_hom (gatherSlots e) (gatherSlots_norm e)⟩

/-- The identity embedding keeps the original instruction. -/
private lemma TraceLine.gather_id {k : ℕ} (L : TraceLine M V S k) : L.gather id = L := by
  cases L
  rfl

private def TraceLine.eval {k : ℕ} (L : TraceLine M V S k) (c : Fin S → ℝ)
    (R : Fin n → Fin (k + k) → ℝ) (i : Fin n) : ℝ :=
  (∑ b : Fin L.order → Fin n,
    match L.step with
    | .input _ => 1
    | _ => L.kernel c (R i) (fun a => R (b a))) / (n : ℝ) ^ L.order

/-- Gathering slot coordinates commutes with the outer average. -/
private lemma TraceLine.eval_gather {k l : ℕ} (L : TraceLine M V S k)
    (e : Fin (k + k) → Fin (l + l)) (c : Fin S → ℝ)
    (R : Fin n → Fin (l + l) → ℝ) (i : Fin n) :
    (L.gather e).eval c R i = L.eval c (fun a j => R a (e j)) i := by
  cases h : L.step <;> simp only [TraceLine.eval, TraceLine.gather, h] <;> rfl

/-- The next companion needs only the executed prefix and its own instruction. -/
private lemma reg_current (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (k : ℕ) (i : Fin n) :
    Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k i =
      (traceLine P k).eval c (P.rows k c x) i := by
  rw [Outer.reg_of_le _ _ _ le_rfl i]
  cases h : P.step k <;> simp only [TraceLine.eval, traceLine, PrimitiveProgram.lineKernel, h] <;> rfl

private def stepValue (step : PrimitiveStep M V) (x : PrimitiveDraw M V n) (h : Fin n → ℝ) :
    Fin n → ℝ :=
  match step with
  | .register => 0
  | .input v => fun i => x.1 i v
  | .matMul m tr s =>
      if tr then Ops.linearT (1 / Real.sqrt n) (blk x.2 m) (fun i => s * h i)
      else Ops.linear (1 / Real.sqrt n) (blk x.2 m) (fun i => s * h i)

/-- Isolate the new G-var from the unchanged prefix. -/
private lemma gvars_snoc (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (k : ℕ) :
    P.gvars c x (k + 1) = fun i => Fin.snoc (α := fun _ => ℝ) (P.gvars c x k i)
      (stepValue (P.step k) x (Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k) i) := by
  rw [PrimitiveProgram.gvars] <;> rfl

/-- Read the G-var half of the combined row. -/
private lemma row_gvar (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) {k : ℕ} (i : Fin n) (j : Fin k) :
    P.rows k c x i (Fin.castAdd k j) = P.gvars c x k i j := by
  simp only [PrimitiveProgram.rows, Outer.row, Fin.append_left] <;> rfl

/-- Read the companion half of the combined row. -/
private lemma row_reg (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) {k : ℕ} (i : Fin n) (j : Fin k) :
    P.rows k c x i (Fin.natAdd k j) = Outer.reg P.order (P.lineKernel c) (P.gvars c x k) j i := by
  simp only [PrimitiveProgram.rows, Outer.row, Fin.append_right]

/-- A later instruction leaves old coordinates intact in both halves. -/
private lemma row_old (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) {k : ℕ} (i : Fin n) (j : Fin (k + k)) :
    P.rows (k + 1) c x i (mapSlot Fin.castSucc j) = P.rows k c x i j := by
  refine Fin.addCases (fun a => ?_) (fun a => ?_) j
  · simp only [mapSlot, Fin.addCases_left, row_gvar, gvars_snoc, Fin.snoc_castSucc]
  · simp only [mapSlot, Fin.addCases_right, row_reg, gvars_snoc]
    exact congrFun (Outer.reg_snoc (r := P.order) (ψ := P.lineKernel c) _ _ a a.isLt.le) i

/-- The new G-var comes from the step applied to its companion. -/
private lemma row_last_gvar (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (k : ℕ) (i : Fin n) :
    P.rows (k + 1) c x i (Fin.castAdd (k + 1) (Fin.last k)) =
      stepValue (P.step k) x (Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k) i := by
  simp only [row_gvar, gvars_snoc, Fin.snoc_last]

/-- The new companion is already determined before the G-var is appended. -/
private lemma row_last_reg (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (k : ℕ) (i : Fin n) :
    P.rows (k + 1) c x i (Fin.natAdd (k + 1) (Fin.last k)) =
      Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k i := by
  simp only [row_reg, gvars_snoc, Fin.val_last]
  exact congrFun (Outer.reg_snoc (r := P.order) (ψ := P.lineKernel c) _ _ k le_rfl) i

/-- The next instruction preserves a block embedding and appends its two outputs. -/
private lemma rows_succ_map (P Q : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) {k l : ℕ} {f : Fin k → Fin l} {f' : Fin (k + 1) → Fin (l + 1)}
    (hcast : ∀ j : Fin k, f' j.castSucc = (f j).castSucc) (hlast : f' (Fin.last k) = Fin.last l)
    (hold : ∀ i j, Q.rows l c x i (mapSlot f j) = P.rows k c x i j)
    (hline : traceLine Q l = (traceLine P k).gather (mapSlot f)) :
    ∀ i j, Q.rows (l + 1) c x i (mapSlot f' j) = P.rows (k + 1) c x i j := by
  have hrows : (fun i j => Q.rows l c x i (mapSlot f j)) = P.rows k c x :=
    funext fun i => funext (hold i)
  have hreg : Outer.reg Q.order (Q.lineKernel c) (Q.gvars c x l) l =
      Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k := by
    funext i
    rw [reg_current Q c x l i, reg_current P c x k i, hline, TraceLine.eval_gather, hrows]
  have hstep : Q.step l = P.step k := congrArg TraceLine.step hline
  have hmap : f' ∘ Fin.castSucc = Fin.castSucc ∘ f := funext hcast
  have hprev (i : Fin n) (j : Fin (k + k)) :
      Q.rows (l + 1) c x i (mapSlot f' (mapSlot Fin.castSucc j)) =
        P.rows (k + 1) c x i (mapSlot Fin.castSucc j) := by
    rw [mapSlot_comp, hmap, ← mapSlot_comp]
    exact (row_old Q c x i _).trans ((hold i j).trans (row_old P c x i j).symm)
  intro i j
  refine Fin.addCases (fun a => ?_) (fun a => ?_) j
  · refine Fin.lastCases ?_ (fun a => ?_) a
    · simp only [mapSlot, Fin.addCases_left, hlast, row_last_gvar, hstep, hreg]
    · simpa only [mapSlot, Fin.addCases_left] using hprev i (Fin.castAdd k a)
  · refine Fin.lastCases ?_ (fun a => ?_) a
    · simp only [mapSlot, Fin.addCases_right, hlast, row_last_reg, hreg]
    · simpa only [mapSlot, Fin.addCases_right] using hprev i (Fin.natAdd k a)

/-- Instructions beyond the readout horizon play no role in its execution. -/
private lemma rows_eq_prefix (P Q : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (k : ℕ) (h : ∀ j < k, traceLine Q j = traceLine P j) :
    ∀ i j, Q.rows k c x i j = P.rows k c x i j := by
  induction k with
  | zero => exact fun _ j => Fin.elim0 j
  | succ k ih =>
    have he := rows_succ_map P Q c x (k := k) (l := k) (f := id) (f' := id) (fun _ => rfl) rfl
      (fun i j => by
        simpa only [mapSlot_id, id_eq] using ih (fun a ha => h a (Nat.lt.step ha)) i j)
      (by simpa only [mapSlot_id, TraceLine.gather_id] using h k (Nat.lt_succ_self k))
    simpa only [mapSlot_id, id_eq] using he

/-- Read an earlier prefix from an extended execution. -/
private lemma rows_castAdd (P : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (a b : ℕ) (i : Fin n) (j : Fin (a + a)) :
    P.rows (a + b) c x i (mapSlot (Fin.castAdd b) j) = P.rows a c x i j := by
  induction b with
  | zero =>
    have h : Fin.castAdd 0 = (id : Fin a → Fin a) := funext fun _ => rfl
    rw [h, mapSlot_id] <;> rfl
  | succ b ih =>
    have h : Fin.castAdd (b + 1) = (Fin.castSucc : Fin (a + b) → Fin (a + b + 1)) ∘
        (Fin.castAdd b : Fin a → Fin (a + b)) := funext fun _ => rfl
    rw [h, ← mapSlot_comp]
    exact (row_old P c x i _).trans ih

/-- Shift a block past the existing prefix, retaining its original labels. -/
private def shiftedLine (P : PrimitiveProgram M V S) (a k : ℕ) (ha : a ≤ k) : TraceLine M V S k :=
  (show a + (k - a) = k by omega) ▸ (traceLine P (k - a)).gather (mapSlot (Fin.natAdd a))

private def appendProgram (P Q : PrimitiveProgram M V S) (a : ℕ) : PrimitiveProgram M V S :=
  traceProgram fun k => if h : k < a then traceLine P k else shiftedLine Q a k (by omega)

/-- The first block keeps its original instructions. -/
private lemma appendProgram_left (P Q : PrimitiveProgram M V S) {a k : ℕ} (hk : k < a) :
    traceLine (appendProgram P Q a) k = traceLine P k := by
  change (if h : k < a then traceLine P k else shiftedLine Q a k (by omega)) = traceLine P k
  rw [dif_pos hk]

/-- The second block gathers its inputs after the shift. -/
private lemma appendProgram_right (P Q : PrimitiveProgram M V S) (a k : ℕ) :
    traceLine (appendProgram P Q a) (a + k) = (traceLine Q k).gather (mapSlot (Fin.natAdd a)) := by
  change (if h : a + k < a then traceLine P (a + k)
    else shiftedLine Q a (a + k) (by omega)) = _
  rw [dif_neg (show ¬ a + k < a by omega)]
  have he (b : ℕ) (hb : a + b = a + k) :
      (hb ▸ (traceLine Q b).gather (mapSlot (Fin.natAdd a))) =
        (traceLine Q k).gather (mapSlot (Fin.natAdd a)) := by
    have : b = k := by omega
    subst b
    rfl
  exact he _ _

/-- The shifted block reproduces its rows on the common draw. -/
private lemma rows_append_right (P Q : PrimitiveProgram M V S) (c : Fin S → ℝ)
    (x : PrimitiveDraw M V n) (a k : ℕ) :
    ∀ i j, (appendProgram P Q a).rows (a + k) c x i (mapSlot (Fin.natAdd a) j) = Q.rows k c x i j := by
  induction k with
  | zero => exact fun _ j => Fin.elim0 j
  | succ k ih =>
    exact rows_succ_map Q (appendProgram P Q a) c x (f := Fin.natAdd a) (f' := Fin.natAdd a)
      (fun _ => rfl) rfl ih (appendProgram_right P Q a k)

/-- Primitive prefixes may be concatenated without resampling any input [TP4b:1020-1046]. -/
theorem encode_family {D : ℕ} {es : Fin D → Row M V S}
    (h : ∀ j, Nonempty (Encoding (fun _ : Fin 1 => es j))) : Nonempty (Encoding es) := by
  induction D with
  | zero =>
    refine ⟨⟨traceProgram (emptyLine .register 0), 0, Fin.elim0, ?_⟩⟩
    intro n c x i j
    exact Fin.elim0 j
  | succ D ih =>
    obtain ⟨A⟩ := @ih (fun j => es j.castSucc) (fun j => h j.castSucc)
    obtain ⟨B⟩ := h (Fin.last D)
    let P := appendProgram A.prog B.prog A.length
    refine ⟨⟨P, A.length + B.length,
      Fin.lastCases (mapSlot (Fin.natAdd A.length) (B.slot 0))
        (fun j => mapSlot (Fin.castAdd B.length) (A.slot j)), ?_⟩⟩
    intro n c x i j
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simpa only [Fin.lastCases_last] using
        (rows_append_right A.prog B.prog c x A.length B.length i (B.slot 0)).trans
          (B.correct c x i 0)
    · simpa only [Fin.lastCases_castSucc] using
        (rows_castAdd P c x A.length B.length i (A.slot j)).trans
          ((rows_eq_prefix A.prog P c x A.length (fun _ hk => appendProgram_left A.prog B.prog hk)
            i (A.slot j)).trans (A.correct c x i j))

/-- Install one instruction at the end of a prefix. -/
private def appendLine (P : PrimitiveProgram M V S) {k : ℕ} (L : TraceLine M V S k) :
    PrimitiveProgram M V S :=
  traceProgram fun j => if h : j = k then h.symm ▸ L else traceLine P j

/-- Identify the instruction at the installation point. -/
private lemma appendLine_last (P : PrimitiveProgram M V S) {k : ℕ} (L : TraceLine M V S k) :
    traceLine (appendLine P L) k = L := by
  change (if h : k = k then h.symm ▸ L else traceLine P k) = L
  rw [dif_pos rfl]

/-- An appended kernel reads the original program's prefix rows. -/
private lemma appendLine_reg (P : PrimitiveProgram M V S) {k : ℕ} (L : TraceLine M V S k)
    (c : Fin S → ℝ) (x : PrimitiveDraw M V n) (i : Fin n) :
    Outer.reg (appendLine P L).order ((appendLine P L).lineKernel c)
      ((appendLine P L).gvars c x k) k i = L.eval c (P.rows k c x) i := by
  have hprefix : (appendLine P L).rows k c x = P.rows k c x := by
    refine funext fun a => funext (rows_eq_prefix P (appendLine P L) c x k ?_ a)
    intro j hj
    change (if h : j = k then h.symm ▸ L else traceLine P j) = traceLine P j
    rw [dif_neg hj.ne]
  rw [reg_current, appendLine_last, hprefix]

/-- Put the anchor and each inner row into the slots of the source kernel. -/
private def outerCoords {k r d : ℕ} (slot : Fin d → Fin (k + k)) :
    ((Fin S → ℝ) × Slots k r) →+ (Fin (r + 1) → Fin d → ℝ) where
  toFun x := Fin.cases (fun j => x.2.1 (slot j)) (fun a j => x.2.2 a (slot j))
  map_zero' := by
    funext a j
    refine Fin.cases ?_ (fun _ => ?_) a <;> rfl
  map_add' x y := by
    funext a j
    refine Fin.cases ?_ (fun _ => ?_) a <;> rfl

/-- The sup norm bounds each selected child even when slots are repeated. -/
private lemma outerCoords_norm {k r d : ℕ} (slot : Fin d → Fin (k + k))
    (z : (Fin S → ℝ) × Slots k r) : ‖outerCoords slot z‖ ≤ ‖z‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun a =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j => ?_
  change ‖Fin.cases (motive := fun _ => Fin d → ℝ) (fun j => z.2.1 (slot j)) (fun b j => z.2.2 b (slot j)) a j‖ ≤ ‖z‖
  rcases Fin.eq_zero_or_eq_succ a with rfl | ⟨b, rfl⟩
  · simpa only [Fin.cases_zero] using
      (norm_le_pi_norm z.2.1 (slot j)).trans ((norm_fst_le z.2).trans (norm_snd_le z))
  · simpa only [Fin.cases_succ] using
      (norm_le_pi_norm (z.2.2 b) (slot j)).trans
        ((norm_le_pi_norm z.2.2 b).trans ((norm_snd_le z.2).trans (norm_snd_le z)))

/-- A well-formed expression lowers to its vector or companion register [TP4b:1020-1049]. -/
theorem encode_row (e : Row M V S) (h : e.kernels KernelPL) :
    Nonempty (Encoding (fun _ : Fin 1 => e)) := by
  induction e with
  | vector v =>
    let P : PrimitiveProgram M V S := traceProgram (emptyLine (.input v) 0)
    refine ⟨⟨P, 1, fun _ => Fin.castAdd 1 (Fin.last 0), ?_⟩⟩
    intro n c x i j
    exact (row_last_gvar P c x 0 i).trans (by rfl)
  | scalar s =>
    let P := copyProgram M V s
    refine ⟨⟨P, 1, fun _ => Fin.natAdd 1 (Fin.last 0), ?_⟩⟩
    intro n c x i j
    rw [row_last_reg P c x 0 i, reg_current P c x 0 i]
    change (∑ _ : Fin 0 → Fin n, c s) / (n : ℝ) ^ 0 = c s
    rw [Fintype.sum_unique, pow_zero, div_one]
  | mul m tr e ih =>
    change e.kernels KernelPL at h
    obtain ⟨A⟩ := ih h
    let L : TraceLine M V S A.length :=
      ⟨.matMul m tr 1, 0, fun _ u _ => u (A.slot 0), ⟨1, 0, fun u v => by
        simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
          (norm_le_pi_norm (u.2.1 - v.2.1) (A.slot 0)).trans
            ((norm_fst_le (u.2 - v.2)).trans (norm_snd_le (u - v)))⟩⟩
    let P := appendLine A.prog L
    refine ⟨⟨P, A.length + 1, fun _ => Fin.castAdd (A.length + 1) (Fin.last A.length), ?_⟩⟩
    intro n c x i j
    let y : Fin n → ℝ := e.eval (initial c x)
    have hy : Outer.reg P.order (P.lineKernel c) (P.gvars c x A.length) A.length = y := by
      funext a
      rw [appendLine_reg A.prog L c x a]
      change (∑ _ : Fin 0 → Fin n, A.prog.rows A.length c x a (A.slot 0)) / (n : ℝ) ^ 0 = y a
      rw [Fintype.sum_unique, pow_zero, div_one]
      exact A.correct c x a 0
    rw [row_last_gvar P c x A.length i, hy]
    have hs : P.step A.length = .matMul m tr 1 := congrArg TraceLine.step (appendLine_last A.prog L)
    rw [hs]
    cases tr
    · simp only [stepValue, Row.eval, Bool.false_eq_true, if_false, one_mul, Ops.linear_apply,
        mul_one, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro a _
      change x.2 (m, i, a) * y a * (1 / Real.sqrt n) = (x.2 (m, i, a) / Real.sqrt n) * y a
      simp only [div_eq_mul_inv, one_mul]
      ring
    · simp only [stepValue, Row.eval, ↓reduceIte, one_mul, Ops.linearT_apply, mul_one, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro a _
      change y a * x.2 (m, a, i) * (1 / Real.sqrt n) = y a * (x.2 (m, a, i) / Real.sqrt n)
      simp only [div_eq_mul_inv, one_mul]
      ring
  | @outer r k f es ih =>
    change KernelPL f ∧ ∀ j, (es j).kernels KernelPL at h
    obtain ⟨C, p, hf⟩ := h.1
    obtain ⟨A⟩ := encode_family (fun j => ih j (h.2 j))
    let L : TraceLine M V S A.length :=
      ⟨.register, r, fun c u v => f (outerCoords A.slot (c, (u, v))),
        ⟨|C|, p, hf.comp_hom (outerCoords A.slot) (outerCoords_norm A.slot)⟩⟩
    let P := appendLine A.prog L
    refine ⟨⟨P, A.length + 1, fun _ => Fin.natAdd (A.length + 1) (Fin.last A.length), ?_⟩⟩
    intro n c x i j
    rw [row_last_reg P c x A.length i, appendLine_reg A.prog L c x i]
    change (∑ b : Fin r → Fin n, f (outerCoords A.slot
      (c, (A.prog.rows A.length c x i, fun a => A.prog.rows A.length c x (b a))))) / (n : ℝ) ^ r =
      (∑ b : Fin r → Fin n, f (fun a j => (es j).eval (initial c x) (Fin.cases i b a))) / (n : ℝ) ^ r
    apply congrArg (fun t : ℝ => t / (n : ℝ) ^ r)
    apply Finset.sum_congr rfl
    intro b _
    apply congrArg f
    funext a j
    change Fin.cases (fun j => A.prog.rows A.length c x i (A.slot j))
      (fun l j => A.prog.rows A.length c x (b l) (A.slot j)) a j =
        (es j).eval (initial c x) (Fin.cases i b a)
    refine Fin.cases ?_ (fun l => ?_) a
    · simpa only [Fin.cases_zero] using A.correct c x i j
    · simpa only [Fin.cases_succ] using A.correct c x (b l) j

end TensorEngine.Programs.Mu
