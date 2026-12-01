/- Def 2.6.1's interleaved NE⊗OR⊤ programs [TP4b:1020-1046] and their compilation: one primitive line per vector and
   one `ScalarHistory` entry per Avg, whose prefix replays every earlier line on the same draw (`replayPrefix`).
   `compile_exec` proves the encoding pathwise at every width, draw and scalar input. -/
import TensorEngine.Proofs.Programs.OuterNG.ScalarHistory
import TensorEngine.Proofs.Programs.Univ.PolySmooth

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M V r k : ℕ}

/-- One primitive line with its order and scalar-reading kernel kept together. -/
structure Line (M V r k : ℕ) where
  step : PrimitiveStep M V
  order : ℕ
  kernel : (Fin r → ℝ) → (Fin (k + k) → ℝ) → (Fin order → Fin (k + k) → ℝ) → ℝ
  regular : ∃ (L : ℝ) (p : ℕ),
    Limits.PLn (fun z : (Fin r → ℝ) × Slots k order => kernel z.1 z.2.1 z.2.2) L p

def PrimitiveProgram.line (P : PrimitiveProgram M V r) (k : ℕ) : Line M V r k :=
  ⟨P.step k, P.order k, fun c => P.kernel c k, P.regular k⟩

def ofLines (T : (k : ℕ) → Line M V r k) : PrimitiveProgram M V r where
  step k := (T k).step
  order k := (T k).order
  kernel c k := (T k).kernel c
  regular k := (T k).regular

/-- Overwrite line a and keep every other line. -/
def PrimitiveProgram.setLine (P : PrimitiveProgram M V r) (a : ℕ) (ℓ : Line M V r a) :
    PrimitiveProgram M V r :=
  ofLines fun k => if h : k = a then h ▸ ℓ else P.line k

lemma setLine_line_self (P : PrimitiveProgram M V r) (a : ℕ) (ℓ : Line M V r a) :
    (P.setLine a ℓ).line a = ℓ :=
  dite_eq_left rfl

lemma setLine_line_of_ne (P : PrimitiveProgram M V r) {a k : ℕ} (ℓ : Line M V r a) (h : k ≠ a) :
    (P.setLine a ℓ).line k = P.line k :=
  dite_eq_right h

/-- The executed kernel: the constant one on an input line. -/
def Line.lineKernel (ℓ : Line M V r k) (c : Fin r → ℝ) :
    (Fin (k + k) → ℝ) → (Fin ℓ.order → Fin (k + k) → ℝ) → ℝ :=
  match ℓ.step with
  | .input _ => fun _ _ => 1
  | _ => ℓ.kernel c

lemma lineKernel_line (P : PrimitiveProgram M V r) (c : Fin r → ℝ) (k : ℕ) :
    P.lineKernel c k = (P.line k).lineKernel c := by
  cases h : P.step k <;>
    simp only [PrimitiveProgram.lineKernel, Line.lineKernel, PrimitiveProgram.line, h]

/-- The G-var a step produces from its register. -/
def stepValue (s : PrimitiveStep M V) {n : ℕ} (x : PrimitiveDraw M V n) (h : Fin n → ℝ) : Fin n → ℝ :=
  match s with
  | .register => 0
  | .input v => fun i => x.1 i v
  | .matMul w t s =>
    if t then Ops.linearT (1 / Real.sqrt n) (blk x.2 w) (fun i => s * h i)
    else Ops.linear (1 / Real.sqrt n) (blk x.2 w) (fun i => s * h i)

/-- The register of a line on the rows before it. -/
def Line.reg (ℓ : Line M V r k) (c : Fin r → ℝ) {n : ℕ} (X : Fin n → Fin (k + k) → ℝ) (α : Fin n) : ℝ :=
  (∑ β : Fin ℓ.order → Fin n, ℓ.lineKernel c (X α) fun l => X (β l)) / (n : ℝ) ^ ℓ.order

/-- The rows after one more line: its G-var and register join the two halves. -/
def Line.next (ℓ : Line M V r k) (c : Fin r → ℝ) {n : ℕ} (x : PrimitiveDraw M V n)
    (X : Fin n → Fin (k + k) → ℝ) (α : Fin n) : Fin ((k + 1) + (k + 1)) → ℝ :=
  Fin.append (Fin.snoc (α := fun _ => ℝ) (fun j => X α (Fin.castAdd k j)) (stepValue ℓ.step x (ℓ.reg c X) α))
    (Fin.snoc (α := fun _ => ℝ) (fun j => X α (Fin.natAdd k j)) (ℓ.reg c X α))

theorem rows_succ (P : PrimitiveProgram M V r) (c : Fin r → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) (k : ℕ) :
    P.rows (k + 1) c x = (P.line k).next c x (P.rows k c x) := by
  let G := P.gvars c x k
  have hreg : Outer.reg P.order (P.lineKernel c) G k = (P.line k).reg c (P.rows k c x) := by
    funext α
    rw [Outer.reg_of_le _ _ _ le_rfl, lineKernel_line]
    rfl
  have hG : P.gvars c x (k + 1) = fun i => Fin.snoc (α := fun _ => ℝ) (G i)
      (stepValue (P.step k) x ((P.line k).reg c (P.rows k c x)) i) := by
    rw [← hreg, PrimitiveProgram.gvars]
    rfl
  funext α j
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · simp only [PrimitiveProgram.rows, Outer.row, Line.next, Fin.append_left, hG]
    rfl
  · simp only [PrimitiveProgram.rows, Outer.row, Line.next, Fin.append_right]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Fin.snoc_last, ← hreg, hG, Fin.val_last]
      exact congrFun (Outer.reg_snoc G _ k le_rfl) α
    · rw [Fin.snoc_castSucc, hG, Fin.val_castSucc]
      exact congrFun (Outer.reg_snoc G _ j j.isLt.le) α

/-- Rows depend only on the lines before them. -/
theorem rows_congr {P Q : PrimitiveProgram M V r} {K : ℕ} (h : ∀ k < K, P.line k = Q.line k)
    (c : Fin r → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) : P.rows K c x = Q.rows K c x := by
  induction K with
  | zero => exact funext fun _ => funext fun j => Fin.elim0 j
  | succ K ih =>
    rw [rows_succ, rows_succ, h K K.lt_succ_self, ih fun k hk => h k (hk.trans K.lt_succ_self)]

theorem rows_setLine (P : PrimitiveProgram M V r) (a : ℕ) (ℓ : Line M V r a) (c : Fin r → ℝ) {n : ℕ}
    (x : PrimitiveDraw M V n) : (P.setLine a ℓ).rows (a + 1) c x = ℓ.next c x (P.rows a c x) := by
  rw [rows_succ, setLine_line_self, rows_congr fun k hk => setLine_line_of_ne P ℓ hk.ne]

/-- An old G-var or register slot after one more line. -/
def liftSlot {k : ℕ} : Fin (k + k) → Fin ((k + 1) + (k + 1)) :=
  Fin.addCases (fun j => Fin.castAdd (k + 1) j.castSucc) (fun j => Fin.natAdd (k + 1) j.castSucc)

@[simp] lemma next_liftSlot (ℓ : Line M V r k) (c : Fin r → ℝ) {n : ℕ} (x : PrimitiveDraw M V n)
    (X : Fin n → Fin (k + k) → ℝ) (α : Fin n) (j : Fin (k + k)) : ℓ.next c x X α (liftSlot j) = X α j := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
    simp only [liftSlot, Line.next, Fin.addCases_left, Fin.addCases_right, Fin.append_left, Fin.append_right,
      Fin.snoc_castSucc]

open OuterNG (KernelIndex SmoothPrefix flatKernel)

/-- Split a flattened kernel argument into scalars, anchor row and summed rows, as `flatKernel` does. -/
def unflatten (r k m : ℕ) : (Fin (Fintype.card (KernelIndex r k m)) → ℝ) →ₗ[ℝ] (Fin r → ℝ) × Slots k m where
  toFun u :=
    let v := fun i => u (Fintype.equivFin _ i)
    (fun i => v (.inl i), fun j => v (.inr (none, j)), fun t j => v (.inr (some t, j)))
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- Setup 2.6.4 (4*) for one executed line, jointly in its scalar and row arguments. -/
def Line.Smooth (ℓ : Line M V r k) : Prop :=
  Univ.PolySmooth fun u =>
    ℓ.lineKernel (unflatten r k ℓ.order u).1 (unflatten r k ℓ.order u).2.1 (unflatten r k ℓ.order u).2.2

theorem smoothPrefix_iff (P : PrimitiveProgram M V r) (K : ℕ) :
    SmoothPrefix P.encoded K ↔ ∀ k < K, (P.line k).Smooth := by
  refine forall₂_congr fun k _ => ?_
  have h : flatKernel P.encoded.toScalarKernels k = fun u =>
      (P.line k).lineKernel (unflatten r k (P.order k) u).1 (unflatten r k (P.order k) u).2.1
        (unflatten r k (P.order k) u).2.2 := by
    funext u
    change P.lineKernel _ k _ _ = _
    rw [lineKernel_line]
    rfl
  rw [h]
  rfl

end TensorEngine.Programs.OuterAS

namespace TensorEngine.Programs.OuterNG

open OuterAS

/-- A Def 2.6.1 program [TP4b:1020-1046] with `a` vectors (the V initial ones, then one per MatMul or OuterNonlin)
    and `b` scalars (each Avg is consed in front, the d initial ones are last). ψ reads the r + 1 rows
    x_α, x_β₁, …, x_β_r of all current vectors and then all current scalars: the arity |x|(r + 1) + |c|
    (tp4b 9a#7). -/
inductive Nexort (M V d : ℕ) : ℕ → ℕ → Type where
  | init : Nexort M V d V d
  | avg {a b : ℕ} (N : Nexort M V d a b) (x : Fin a) : Nexort M V d a (b + 1)
  | matMul {a b : ℕ} (N : Nexort M V d a b) (W : Fin M) (transpose : Bool) (x : Fin a) :
      Nexort M V d (a + 1) b
  | outer {a b : ℕ} (N : Nexort M V d a b) (r : ℕ) (ψ : (Fin ((r + 1) * a + b) → ℝ) → ℝ) :
      Nexort M V d (a + 1) b

variable {d a b : ℕ}

/-- ψ's argument (x_α; x_β₁; …; x_β_r; c): block t holds row t, the scalars follow. -/
def outerArg (rows : Fin (r + 1) → Fin a → ℝ) (c : Fin b → ℝ) : Fin ((r + 1) * a + b) → ℝ :=
  Fin.append (fun t => rows (finProdFinEquiv.symm t).1 (finProdFinEquiv.symm t).2) c

namespace Nexort

/-- Def 2.6.1 at width n: rows of all vectors and the scalar tuple, with matrices G/√n and initial vectors read
    from the draw and initial scalars c. -/
def exec {n : ℕ} (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
    {a b : ℕ} → Nexort M V d a b → (Fin n → Fin a → ℝ) × (Fin b → ℝ)
  | _, _, .init => (x.1, c)
  | _, _, .avg N j =>
    let e := exec x c N
    (e.1, Fin.cons ((∑ α, e.1 α j) / n) e.2)
  | _, _, .matMul N W t j =>
    let e := exec x c N
    (fun α => Fin.snoc (α := fun _ => ℝ) (e.1 α) (if t then (∑ β, x.2 (W, β, α) * e.1 β j) / Real.sqrt n
      else (∑ β, x.2 (W, α, β) * e.1 β j) / Real.sqrt n), e.2)
  | _, _, .outer (a := a) N r ψ =>
    let e := exec x c N
    (fun α => Fin.snoc (α := fun _ => ℝ) (e.1 α) ((∑ β : Fin r → Fin n,
      ψ (outerArg (Fin.cons (α := fun _ => Fin a → ℝ) (e.1 α) fun l => e.1 (β l)) e.2)) / (n : ℝ) ^ r), e.2)

/-- Setup 2.6.3 (4): every OuterNonlin is pseudo-Lipschitz [TP4b:1058-1071]. -/
def PL : {a b : ℕ} → Nexort M V d a b → Prop
  | _, _, .init => True
  | _, _, .avg N _ => N.PL
  | _, _, .matMul N _ _ _ => N.PL
  | _, _, .outer N _ ψ => N.PL ∧ ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p

/-- Setup 2.6.4 (4*): every OuterNonlin is polynomially smooth [TP4b:1073-1090]. -/
def Smooth : {a b : ℕ} → Nexort M V d a b → Prop
  | _, _, .init => True
  | _, _, .avg N _ => N.Smooth
  | _, _, .matMul N _ _ _ => N.Smooth
  | _, _, .outer N _ ψ => N.Smooth ∧ Univ.PolySmooth ψ

theorem Smooth.pl {N : Nexort M V d a b} (h : N.Smooth) : N.PL := by
  induction N with
  | init => trivial
  | avg N _ ih => exact ih h
  | matMul N _ _ _ ih => exact ih h
  | outer N _ ψ ih => exact ⟨ih h.1, Univ.polySmooth_pseudoLipschitz h.2⟩

end Nexort

/-- A line with no kernel: an initial vector, or an empty register after the program. -/
def constLine (s : PrimitiveStep M V) : Line M V r k :=
  ⟨s, 0, fun _ _ _ => 0, 0, 0, fun _ _ => by simp⟩

/-- Line k < V reads initial vector k [TP4b:1058-1071]. -/
def initLines (k : ℕ) : Line M V d k :=
  if h : k < V then constLine (.input ⟨k, h⟩) else constLine .register

/-- MatMul: the register copies slot i and the matrix multiplies it. -/
def matMulLine (W : Fin M) (t : Bool) (i : Fin (k + k)) : Line M V r k :=
  ⟨.matMul W t 1, 0, fun _ R _ => R i, 1, 0, fun z z' => by
    simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm (z.2.1 - z'.2.1) i).trans ((norm_fst_le (z.2 - z'.2)).trans (norm_snd_le (z - z')))⟩

/-- ψ's argument read from the scalars and the vector slots `col` of the anchor and summed rows. -/
def gather (col : Fin a → Fin (k + k)) :
    ((Fin b → ℝ) × Slots k r) →ₗ[ℝ] (Fin ((r + 1) * a + b) → ℝ) where
  toFun z := outerArg (fun t j => Fin.cons (α := fun _ => Fin (k + k) → ℝ) z.2.1 z.2.2 t (col j)) z.1
  map_add' z z' := by
    funext i
    refine Fin.addCases (fun t => ?_) (fun i => ?_) i
    · simp only [outerArg, Fin.append_left, Pi.add_apply]
      obtain ⟨s, j⟩ := finProdFinEquiv.symm t
      exact Fin.cases rfl (fun _ => rfl) s
    · simp only [outerArg, Fin.append_right, Pi.add_apply, Prod.fst_add]
  map_smul' a z := by
    funext i
    refine Fin.addCases (fun t => ?_) (fun i => ?_) i
    · simp only [outerArg, Fin.append_left, Pi.smul_apply, RingHom.id_apply]
      obtain ⟨s, j⟩ := finProdFinEquiv.symm t
      exact Fin.cases rfl (fun _ => rfl) s
    · simp only [outerArg, Fin.append_right, Pi.smul_apply, Prod.smul_fst, RingHom.id_apply]

lemma gather_apply (col : Fin a → Fin (k + k)) (z : (Fin b → ℝ) × Slots k r) :
    gather col z = outerArg (fun t j => Fin.cons (α := fun _ => Fin (k + k) → ℝ) z.2.1 z.2.2 t (col j)) z.1 :=
  rfl

lemma norm_gather_le (col : Fin a → Fin (k + k)) (z : (Fin b → ℝ) × Slots k r) : ‖gather col z‖ ≤ ‖z‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun i => ?_
  refine Fin.addCases (fun t => ?_) (fun i => ?_) i
  · simp only [gather_apply, outerArg, Fin.append_left]
    obtain ⟨s, j⟩ := finProdFinEquiv.symm t
    refine Fin.cases ?_ (fun l => ?_) s
    · simpa only [Fin.cons_zero] using
        (norm_le_pi_norm z.2.1 (col j)).trans ((norm_fst_le z.2).trans (norm_snd_le z))
    · simpa only [Fin.cons_succ] using (norm_le_pi_norm (z.2.2 l) (col j)).trans
        ((norm_le_pi_norm z.2.2 l).trans ((norm_snd_le z.2).trans (norm_snd_le z)))
  · simpa only [gather_apply, outerArg, Fin.append_right] using
      (norm_le_pi_norm z.1 i).trans (norm_fst_le z)

/-- OuterNonlin: the register applies ψ to the gathered rows and scalars. -/
def outerLine (col : Fin a → Fin (k + k)) (ψ : (Fin ((r + 1) * a + b) → ℝ) → ℝ)
    (hψ : ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p) : Line M V b k :=
  ⟨.register, r, fun c R Rs => ψ (gather col (c, R, Rs)), by
    obtain ⟨L, p, h⟩ := hψ
    exact ⟨|L|, p, Limits.PLn.comp_hom h (gather col).toAddMonoidHom (norm_gather_le col)⟩⟩

namespace Nexort

/-- The slot of each vector in the compiled rows: the G-var of its line, the register for an OuterNonlin. -/
def col : {a b : ℕ} → Nexort M V d a b → Fin a → Fin (a + a)
  | _, _, .init => Fin.castAdd V
  | _, _, .avg N _ => N.col
  | _, _, .matMul (a := a) N _ _ _ =>
    Fin.snoc (α := fun _ => Fin ((a + 1) + (a + 1))) (fun j => liftSlot (N.col j)) (Fin.castAdd (a + 1) (Fin.last a))
  | _, _, .outer (a := a) N _ _ =>
    Fin.snoc (α := fun _ => Fin ((a + 1) + (a + 1))) (fun j => liftSlot (N.col j)) (Fin.natAdd (a + 1) (Fin.last a))

/-- The primitive program executing every vector line, reading the current scalar tuple. -/
def prog : {a b : ℕ} → (N : Nexort M V d a b) → N.PL → PrimitiveProgram M V b
  | _, _, .init, _ => ofLines initLines
  | _, _, .avg N _, h => replayPrefix (N.prog h)
  | _, _, .matMul (a := a) N W t j, h => (N.prog h).setLine a (matMulLine W t (N.col j))
  | _, _, .outer (a := a) N _ ψ, h => (N.prog h.1).setLine a (outerLine N.col ψ h.2)

/-- Each Avg reads its vector from the program executed so far, on the same draw. -/
def hist : {a b : ℕ} → (N : Nexort M V d a b) → N.PL → ScalarHistory M V d b
  | _, _, .init, _ => .inputs
  | _, _, .avg (a := a) N j, h => .avg (K := a) (N.hist h) (N.prog h) (N.col j)
  | _, _, .matMul N _ _ _, h => N.hist h
  | _, _, .outer N _ _, h => N.hist h.1

/-- The first k lines read the first k initial vectors. -/
lemma init_rows (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) (k : ℕ) (hk : k ≤ V) (α : Fin n) (j : Fin k) :
    (ofLines (initLines (M := M) (V := V) (d := d))).rows k c x α (Fin.castAdd k j) = x.1 α (Fin.castLE hk j) := by
  induction k with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    have hl : (ofLines (initLines (M := M) (V := V) (d := d))).line k = constLine (.input ⟨k, hk⟩) :=
      dite_eq_left hk
    rw [rows_succ, hl]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [Line.next, Fin.append_left, Fin.snoc_last, stepValue, constLine]
      rfl
    · simp only [Line.next, Fin.append_left, Fin.snoc_castSucc]
      exact ih (Nat.le_of_succ_le hk) j

/-- Def 2.6.1's execution is the compiled history and program, pathwise at every width, draw and scalar input. -/
theorem compile_exec (N : Nexort M V d a b) (h : N.PL) {n : ℕ} (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
    (N.exec x c).2 = (N.hist h).eval x c ∧
      (N.exec x c).1 = fun α j => (N.prog h).rows a ((N.hist h).eval x c) x α (N.col j) := by
  induction N with
  | init => exact ⟨rfl, funext fun α => funext fun j => (init_rows c x V le_rfl α j).symm⟩
  | @avg a b N j ih =>
    obtain ⟨hs, hv⟩ := ih h
    let s := (N.hist h).eval x c
    let y := (N.prog h).avg (fun u => u (N.col j)) s x
    have hrow := (replayPrefix_agrees (N.prog h) a y s).1 n x
    refine ⟨?_, ?_⟩
    · change Fin.cons ((∑ α, (N.exec x c).1 α j) / n) (N.exec x c).2 = Fin.cons (α := fun _ => ℝ) y s
      rw [hs, hv]
      rfl
    · change (N.exec x c).1 = fun α i =>
        (replayPrefix (N.prog h)).rows a (Fin.cons (α := fun _ => ℝ) y s) x α (N.col i)
      rw [hrow, hv]
  | @matMul a b N W t j ih =>
    obtain ⟨hs, hv⟩ := ih h
    let s := (N.hist h).eval x c
    have hreg : (matMulLine (r := b) W t (N.col j) : Line M V b a).reg s ((N.prog h).rows a s x) =
        fun β => (N.prog h).rows a s x β (N.col j) := by
      funext β
      change (∑ _ : Fin 0 → Fin n, (N.prog h).rows a s x β (N.col j)) / (n : ℝ) ^ 0 = _
      simp only [Fintype.sum_unique, pow_zero, div_one]
    refine ⟨hs, ?_⟩
    change (fun α => Fin.snoc (α := fun _ => ℝ) ((N.exec x c).1 α) _) =
      fun α i => ((N.prog h).setLine a (matMulLine W t (N.col j))).rows (a + 1) s x α (col _ i)
    rw [rows_setLine, hv]
    funext α i
    refine Fin.lastCases ?_ (fun i => ?_) i
    · simp only [Fin.snoc_last, col, Line.next, Fin.append_left]
      rw [hreg]
      cases t <;> simp only [matMulLine, stepValue, Bool.false_eq_true, ite_false, ite_true, Ops.linear_apply,
        Ops.linearT_apply, blk, one_mul, ← div_eq_mul_one_div]
      · rfl
      · congr 1
        exact Finset.sum_congr rfl fun β _ => mul_comm _ _
    · simp only [Fin.snoc_castSucc, col, next_liftSlot]
      rfl
  | @outer a b N r ψ ih =>
    obtain ⟨hs, hv⟩ := ih h.1
    let s := (N.hist h.1).eval x c
    refine ⟨hs, ?_⟩
    change (fun α => Fin.snoc (α := fun _ => ℝ) ((N.exec x c).1 α) _) =
      fun α i => ((N.prog h.1).setLine a (outerLine N.col ψ h.2)).rows (a + 1) s x α (col _ i)
    rw [rows_setLine, hv, hs]
    funext α i
    refine Fin.lastCases ?_ (fun i => ?_) i
    · simp only [Fin.snoc_last, col, Line.next, Fin.append_right, Line.reg, outerLine, Line.lineKernel]
      congr 1
      refine Finset.sum_congr rfl fun β _ => congrArg ψ ?_
      rw [gather_apply]
      congr 1
      funext t i
      exact Fin.cases rfl (fun _ => rfl) t
    · simp only [Fin.snoc_castSucc, col, next_liftSlot]
      rfl

/-- Setup 2.6.4's smoothness reaches every compiled line of the program. -/
theorem prog_smooth (N : Nexort M V d a b) (hs : N.Smooth) (h : N.PL) : SmoothPrefix (N.prog h).encoded a := by
  induction N with
  | init =>
    refine (smoothPrefix_iff _ _).2 fun k hk => ?_
    change (initLines k).Smooth
    rw [initLines, dite_eq_left hk]
    exact Univ.polySmooth_const 1
  | avg N _ ih => exact replayPrefix_smooth _ (ih hs h)
  | @matMul a b N W t j ih =>
    refine (smoothPrefix_iff ((N.prog h).setLine a (matMulLine W t (N.col j))) _).2 fun k hk => ?_
    rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
    · rw [setLine_line_of_ne _ _ hk.ne]
      exact (smoothPrefix_iff _ _).1 (ih hs h) k hk
    · rw [setLine_line_self]
      exact Univ.polySmooth_coord (Fintype.equivFin (KernelIndex b k 0) (.inr (none, N.col j)))
  | @outer a b N r ψ ih =>
    refine (smoothPrefix_iff ((N.prog h.1).setLine a (outerLine N.col ψ h.2)) _).2 fun k hk => ?_
    rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
    · rw [setLine_line_of_ne _ _ hk.ne]
      exact (smoothPrefix_iff _ _).1 (ih hs.1 h.1) k hk
    · rw [setLine_line_self]
      exact Blocks.polySmooth_comp_linear hs.2
        ⟨gather N.col ∘ₗ unflatten b k r, LinearMap.continuous_of_finiteDimensional _⟩

theorem hist_smooth (N : Nexort M V d a b) (hs : N.Smooth) (h : N.PL) : (N.hist h).Smooth := by
  induction N with
  | init => trivial
  | avg N _ ih => exact ⟨ih hs h, prog_smooth N hs h⟩
  | matMul N _ _ _ ih => exact ih hs h
  | outer N _ _ ih => exact ih hs.1 h.1

end Nexort

end TensorEngine.Programs.OuterNG
