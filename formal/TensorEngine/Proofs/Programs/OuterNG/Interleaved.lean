/- Def 2.6.1's interleaved NE⊗OR⊤ programs [TP4b:1020-1046] and their compilation: one primitive line per vector and
   one `ScalarHistory` entry per Avg, whose prefix replays every earlier line on the same draw (`replayPrefix`).
   `compile_exec` proves the encoding pathwise at every width, draw and scalar input. -/
import TensorEngine.Proofs.Programs.OuterNG.ScalarHistory
import TensorEngine.Proofs.Programs.Univ.PolySmooth

noncomputable section

namespace TensorEngine.Programs.OuterAS

open OuterNG (KernelIndex SmoothPrefix unflatten)

variable {M V r k : ℕ}

/-- Setup 2.6.4 (4*) for one line, jointly in its scalar and row arguments, as `SmoothPrefix` reads it. -/
def Line.Smooth (ℓ : Line M V r k) : Prop :=
  Univ.PolySmooth fun u : Fin (Fintype.card (KernelIndex r k ℓ.order)) → ℝ =>
    stepKernel ℓ.step (ℓ.kernel (unflatten u).1) (unflatten u).2.1 (unflatten u).2.2

theorem smoothPrefix_iff (P : PrimitiveProgram M V r) (K : ℕ) :
    SmoothPrefix P.encoded K ↔ ∀ k < K, (P.line k).Smooth :=
  Iff.rfl

end TensorEngine.Programs.OuterAS

namespace TensorEngine.Programs.OuterNG

open OuterAS

/-- A Def 2.6.1 program [TP4b:1020-1046]: `a` vectors, `b` scalars (newest first), ψ of arity |x|(r + 1) + |c|. -/
inductive Nexort (M V d : ℕ) : ℕ → ℕ → Type where
  | init : Nexort M V d V d
  | avg {a b : ℕ} (N : Nexort M V d a b) (x : Fin a) : Nexort M V d a (b + 1)
  | matMul {a b : ℕ} (N : Nexort M V d a b) (W : Fin M) (transpose : Bool) (x : Fin a) :
      Nexort M V d (a + 1) b
  | outer {a b : ℕ} (N : Nexort M V d a b) (r : ℕ) (ψ : (Fin ((r + 1) * a + b) → ℝ) → ℝ) :
      Nexort M V d (a + 1) b

variable {M V r k d a b : ℕ}

/-- Row blocks then the scalars; an OuterNonlin reads (x_α; x_β₁; …; x_β_r; c). -/
def outerArg (rows : Fin r → Fin a → ℝ) (c : Fin b → ℝ) : Fin (r * a + b) → ℝ :=
  Fin.append (fun t => rows (finProdFinEquiv.symm t).1 (finProdFinEquiv.symm t).2) c

namespace Nexort

/-- Def 2.6.1 at width n: all vector rows and the scalars, from the draw and initial scalars c. -/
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

/-- Def 2.6.1 programs of one shape (instructions, matrices, transposes, read vectors, arities), labelled by `t`, whose
    OuterNonlins share one smoothness profile (nongaussian_tp Def J.1(3b)). -/
inductive SmoothFam {τ : Type} : {a b : ℕ} → (τ → Nexort M V d a b) → Prop
  | init : SmoothFam fun _ => .init
  | avg {a b : ℕ} {N : τ → Nexort M V d a b} (x : Fin a) : SmoothFam N → SmoothFam fun t => .avg (N t) x
  | matMul {a b : ℕ} {N : τ → Nexort M V d a b} (W : Fin M) (transpose : Bool) (x : Fin a) :
      SmoothFam N → SmoothFam fun t => .matMul (N t) W transpose x
  | outer {a b : ℕ} {N : τ → Nexort M V d a b} (r : ℕ) {ψ : τ → (Fin ((r + 1) * a + b) → ℝ) → ℝ} :
      SmoothFam N → Univ.PolySmoothFam ψ → SmoothFam fun t => .outer (N t) r (ψ t)

/-- One smooth program is a family with one label. -/
theorem Smooth.fam {N : Nexort M V d a b} (h : N.Smooth) : SmoothFam fun _ : Unit => N := by
  induction N with
  | init => exact .init
  | avg N x ih => exact .avg x (ih h)
  | matMul N W t x ih => exact .matMul W t x (ih h)
  | outer N r ψ ih => exact .outer r (ih h.1) (h.2.fam Unit)

end Nexort

/-- Line k < V reads initial vector k [TP4b:1058-1071]. -/
def initLines (k : ℕ) : Line M V d k :=
  if h : k < V then constLine (.input ⟨k, h⟩) else constLine .register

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

lemma norm_gather_le (col : Fin a → Fin (k + k)) (z : (Fin b → ℝ) × Slots k r) :
    ‖gather col z‖ ≤ ‖z‖ := by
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
    Fin.snoc (α := fun _ => Fin ((a + 1) + (a + 1))) (fun j => mapSlot Fin.castSucc (N.col j))
      (Fin.castAdd (a + 1) (Fin.last a))
  | _, _, .outer (a := a) N _ _ =>
    Fin.snoc (α := fun _ => Fin ((a + 1) + (a + 1))) (fun j => mapSlot Fin.castSucc (N.col j))
      (Fin.natAdd (a + 1) (Fin.last a))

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
lemma init_rows (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) (k : ℕ) (hk : k ≤ V) (α : Fin n)
    (j : Fin k) :
    (ofLines (initLines (M := M) (V := V) (d := d))).rows k c x α (Fin.castAdd k j) =
      x.1 α (Fin.castLE hk j) := by
  induction k with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    have hl : (ofLines (initLines (M := M) (V := V) (d := d))).line k = constLine (.input ⟨k, hk⟩) :=
      dite_eq_left hk
    rw [rows_succ, hl]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [next_last_gvar, constLine, stepValue]
      rfl
    · have hs : Fin.castAdd (k + 1) j.castSucc = mapSlot Fin.castSucc (Fin.castAdd k j) := by
        simp only [mapSlot, Fin.addCases_left]
      rw [hs, next_mapSlot]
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
    have hreg : (matMulLine (d := b) W t (N.col j) : Line M V b a).reg s ((N.prog h).rows a s x) =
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
    · simp only [Fin.snoc_last, col, next_last_gvar]
      rw [hreg]
      cases t <;> simp only [matMulLine, stepValue, Bool.false_eq_true, ite_false, ite_true, Ops.linear_apply,
        Ops.linearT_apply, blk, one_mul, ← div_eq_mul_one_div]
      · rfl
      · congr 1
        exact Finset.sum_congr rfl fun β _ => mul_comm _ _
    · simp only [Fin.snoc_castSucc, col, next_mapSlot]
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
    · simp only [Fin.snoc_last, col, next_last_reg, Line.reg, outerLine, stepKernel]
      congr 1
      refine Finset.sum_congr rfl fun β _ => congrArg ψ ?_
      rw [gather_apply]
      congr 1
      funext t i
      exact Fin.cases rfl (fun _ => rfl) t
    · simp only [Fin.snoc_castSucc, col, next_mapSlot]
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
      let split : (Fin (Fintype.card (KernelIndex b k r)) → ℝ) →ₗ[ℝ] (Fin b → ℝ) × Slots k r :=
        ⟨⟨unflatten, fun _ _ => rfl⟩, fun _ _ => rfl⟩
      exact Blocks.polySmooth_comp_linear hs.2
        ⟨gather N.col ∘ₗ split, LinearMap.continuous_of_finiteDimensional _⟩

theorem hist_smooth (N : Nexort M V d a b) (hs : N.Smooth) (h : N.PL) : (N.hist h).Smooth := by
  induction N with
  | init => trivial
  | avg N _ ih => exact ⟨ih hs h, prog_smooth N hs h⟩
  | matMul N _ _ _ ih => exact ih hs h
  | outer N _ _ ih => exact ih hs.1 h.1

end Nexort

end TensorEngine.Programs.OuterNG
