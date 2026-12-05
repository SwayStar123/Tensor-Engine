import Mathlib.Data.Matrix.ColumnRowPartitioned
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.OuterAS.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterAS

/-- A register can stand alone, supply a MatMul, or accompany an initial Gaussian vector. -/
inductive PrimitiveStep (M V : ℕ) where
  | register
  | matMul (label : Fin M) (transpose : Bool) (scale : ℝ)
  | input (label : Fin V)

structure PrimitiveProgram (M V d : ℕ) extends ScalarKernels d where
  step : ℕ → PrimitiveStep M V

abbrev PrimitiveDraw (M V n : ℕ) := (Fin n → Fin V → ℝ) × (Idx M n → ℝ)

/-- Setup 2.6.3 before the MatMul normalization by √n [TP4b:1058-1071]. -/
abbrev primitiveLaw (M V n : ℕ) : Measure (PrimitiveDraw M V n) :=
  (Measure.pi fun _ : Fin n => stdPi V).prod (matsLaw M n)

variable {M V d : ℕ} (P : PrimitiveProgram M V d)

/-- The kernel a step executes: the companion register of an initial vector is the constant one. -/
@[simp] def stepKernel {X Y : Type*} (s : PrimitiveStep M V) (κ : X → Y → ℝ) : X → Y → ℝ :=
  match s with
  | .register => κ
  | .matMul _ _ _ => κ
  | .input _ => fun _ _ => 1

def PrimitiveProgram.lineKernel (c : Fin d → ℝ) : Outer.Kern P.order := fun k =>
  stepKernel (P.step k) (P.kernel c k)

/-- The extra matrix has scale zero on register-only lines. -/
def PrimitiveProgram.encoded : ScalarProgram ((M + 1) + V) d where
  mat k := match P.step k with
    | .register => Fin.castAdd V (Fin.last M)
    | .matMul w _ _ => Fin.castAdd V w.castSucc
    | .input v => Fin.natAdd (M + 1) v
  tr k := match P.step k with
    | .matMul _ t _ => t
    | _ => false
  scale k := match P.step k with
    | .register => 0
    | .matMul _ _ s => s
    | .input _ => 1
  order := P.order
  kernel := P.lineKernel
  regular k := by
    cases h : P.step k with
    | register => simpa only [PrimitiveProgram.lineKernel, stepKernel, h] using P.regular k
    | matMul w t s => simpa only [PrimitiveProgram.lineKernel, stepKernel, h] using P.regular k
    | input v => exact ⟨0, 0, fun x y => by simp [PrimitiveProgram.lineKernel, h]⟩

/-- The G-var a step produces from its register. -/
@[simp] def stepValue (s : PrimitiveStep M V) {n : ℕ} (x : PrimitiveDraw M V n) (h : Fin n → ℝ) : Fin n → ℝ :=
  match s with
  | .register => 0
  | .input v => fun i => x.1 i v
  | .matMul w t s =>
    if t then Ops.linearT (1 / Real.sqrt n) (blk x.2 w) (fun i => s * h i)
    else Ops.linear (1 / Real.sqrt n) (blk x.2 w) (fun i => s * h i)

/-- Execute each MatMul on the supplied matrix and read each initial vector from the draw. -/
def PrimitiveProgram.gvars (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    (k : ℕ) → Fin n → Fin k → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 =>
    let G := PrimitiveProgram.gvars P c x k
    fun i => Fin.snoc (α := fun _ => ℝ) (G i) (stepValue (P.step k) x (Outer.reg P.order (P.lineKernel c) G k) i)

abbrev PrimitiveProgram.rows (K : ℕ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :=
  Outer.row P.order (P.lineKernel c) (P.gvars c x K) K le_rfl

def PrimitiveProgram.avg {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ) (c : Fin d → ℝ)
    {n : ℕ} (x : PrimitiveDraw M V n) : ℝ := (∑ i, f (P.rows K c x i)) / n

/-- One line with its order and scalar-reading kernel kept together. -/
structure Line (M V d k : ℕ) where
  step : PrimitiveStep M V
  order : ℕ
  kernel : (Fin d → ℝ) → (Fin (k + k) → ℝ) → (Fin order → Fin (k + k) → ℝ) → ℝ
  regular : ∃ (L : ℝ) (p : ℕ),
    Limits.PLn (fun z : (Fin d → ℝ) × Slots k order => kernel z.1 z.2.1 z.2.2) L p

def PrimitiveProgram.line (k : ℕ) : Line M V d k := ⟨P.step k, P.order k, fun c => P.kernel c k, P.regular k⟩

def ofLines (T : (k : ℕ) → Line M V d k) : PrimitiveProgram M V d where
  step k := (T k).step
  order k := (T k).order
  kernel c k := (T k).kernel c
  regular k := (T k).regular

/-- A line without kernel: an initial vector, or an empty register. -/
def constLine {k : ℕ} (s : PrimitiveStep M V) : Line M V d k :=
  ⟨s, 0, fun _ _ _ => 0, 0, 0, fun _ _ => by simp⟩

/-- A MatMul whose register copies slot i. -/
def matMulLine {k : ℕ} (W : Fin M) (t : Bool) (i : Fin (k + k)) : Line M V d k :=
  ⟨.matMul W t 1, 0, fun _ R _ => R i, 1, 0, fun z z' => by
    simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm (z.2.1 - z'.2.1) i).trans ((norm_fst_le (z.2 - z'.2)).trans (norm_snd_le (z - z')))⟩

/-- Overwrite line a and keep every other line. -/
def PrimitiveProgram.setLine (a : ℕ) (ℓ : Line M V d a) : PrimitiveProgram M V d :=
  ofLines fun k => if h : k = a then h ▸ ℓ else P.line k

lemma setLine_line_self (a : ℕ) (ℓ : Line M V d a) : (P.setLine a ℓ).line a = ℓ :=
  dite_eq_left rfl

lemma setLine_line_of_ne {a k : ℕ} (ℓ : Line M V d a) (h : k ≠ a) : (P.setLine a ℓ).line k = P.line k :=
  dite_eq_right h

/-- `Outer.reg` at a line's own stage, read from the rows before it (`reg_line`). -/
def Line.reg {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ} (X : Fin n → Fin (k + k) → ℝ)
    (α : Fin n) : ℝ :=
  (∑ β : Fin ℓ.order → Fin n, stepKernel ℓ.step (ℓ.kernel c) (X α) fun l => X (β l)) /
    (n : ℝ) ^ ℓ.order

lemma reg_line (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) (k : ℕ) :
    Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k = (P.line k).reg c (P.rows k c x) :=
  funext fun α => Outer.reg_of_le _ _ _ le_rfl α

/-- The rows after one more line: its G-var and register join the two halves. -/
def Line.next {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n)
    (X : Fin n → Fin (k + k) → ℝ) (α : Fin n) : Fin ((k + 1) + (k + 1)) → ℝ :=
  Fin.append (Fin.snoc (α := fun _ => ℝ) (fun j => X α (Fin.castAdd k j)) (stepValue ℓ.step x (ℓ.reg c X) α))
    (Fin.snoc (α := fun _ => ℝ) (fun j => X α (Fin.natAdd k j)) (ℓ.reg c X α))

theorem rows_succ (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) (k : ℕ) :
    P.rows (k + 1) c x = (P.line k).next c x (P.rows k c x) := by
  let G := P.gvars c x k
  have hG : P.gvars c x (k + 1) = fun i => Fin.snoc (α := fun _ => ℝ) (G i)
      (stepValue (P.step k) x ((P.line k).reg c (P.rows k c x)) i) := by
    rw [← reg_line]
    rfl
  funext α j
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · simp only [PrimitiveProgram.rows, Outer.row, Line.next, Fin.append_left, hG]
    rfl
  · simp only [PrimitiveProgram.rows, Outer.row, Line.next, Fin.append_right]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Fin.snoc_last, ← reg_line, hG, Fin.val_last]
      exact congrFun (Outer.reg_snoc G _ k le_rfl) α
    · rw [Fin.snoc_castSucc, hG, Fin.val_castSucc]
      exact congrFun (Outer.reg_snoc G _ j j.isLt.le) α

/-- Rows depend only on the lines before them. -/
theorem rows_congr {P Q : PrimitiveProgram M V d} {K : ℕ} (h : ∀ k < K, P.line k = Q.line k)
    (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) : P.rows K c x = Q.rows K c x := by
  induction K with
  | zero => exact funext fun _ => funext fun j => Fin.elim0 j
  | succ K ih =>
    rw [rows_succ, rows_succ, h K K.lt_succ_self, ih fun k hk => h k (hk.trans K.lt_succ_self)]

theorem rows_setLine (a : ℕ) (ℓ : Line M V d a) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    (P.setLine a ℓ).rows (a + 1) c x = ℓ.next c x (P.rows a c x) := by
  rw [rows_succ, setLine_line_self, rows_congr fun k hk => setLine_line_of_ne P ℓ hk.ne]

/-- Slots of the first k lines inside l lines: G-vars and registers stay in their halves. -/
def mapSlot {k l : ℕ} (f : Fin k → Fin l) : Fin (k + k) → Fin (l + l) :=
  Fin.addCases (fun j => Fin.castAdd l (f j)) (fun j => Fin.natAdd l (f j))

section Next

variable {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n)
  (X : Fin n → Fin (k + k) → ℝ) (α : Fin n)

@[simp] lemma next_mapSlot (j : Fin (k + k)) : ℓ.next c x X α (mapSlot Fin.castSucc j) = X α j := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
    simp only [mapSlot, Line.next, Fin.addCases_left, Fin.addCases_right, Fin.append_left, Fin.append_right,
      Fin.snoc_castSucc]

@[simp] lemma next_last_gvar :
    ℓ.next c x X α (Fin.castAdd (k + 1) (Fin.last k)) = stepValue ℓ.step x (ℓ.reg c X) α := by
  simp only [Line.next, Fin.append_left, Fin.snoc_last]

@[simp] lemma next_last_reg : ℓ.next c x X α (Fin.natAdd (k + 1) (Fin.last k)) = ℓ.reg c X α := by
  simp only [Line.next, Fin.append_right, Fin.snoc_last]

end Next

/-- The completion keeps the original matrices and has the prescribed normalized vector row sums. -/
structure Completes {n : ℕ} (W : Idx ((M + 1) + V) n → ℝ) (x : PrimitiveDraw M V n) : Prop where
  matrices : ∀ e : Idx M n, W (Fin.castAdd V e.1.castSucc, e.2) = x.2 e
  vectors : IV.xiOf (M := M + 1) W = x.1

open Matrix ProbabilityTheory

private lemma join_completion_blocks (M V n : ℕ) :
    ∃ join : (Idx M n → ℝ) × (Idx (V + 1) n → ℝ) → Idx ((M + 1) + V) n → ℝ,
      MeasurePreserving join ((matsLaw M n).prod (matsLaw (V + 1) n)) (matsLaw ((M + 1) + V) n) ∧
      ∀ p (a : Idx M n), join p (Fin.castAdd V a.1.castSucc, a.2) = p.1 a := by
  -- Concatenate block labels, leaving the two within-block coordinates in place.
  let labels : Fin M ⊕ Fin (V + 1) ≃ Fin ((M + 1) + V) :=
    finSumFinEquiv.trans (finCongr (by omega))
  let e : Idx M n ⊕ Idx (V + 1) n ≃ Idx ((M + 1) + V) n :=
    (Equiv.sumProdDistrib _ _ _).symm.trans (labels.prodCongr (Equiv.refl _))
  let append := (MeasurableEquiv.sumPiEquivProdPi (fun _ : Idx M n ⊕ Idx (V + 1) n => ℝ)).symm
  let reindex := MeasurableEquiv.piCongrLeft (fun _ : Idx ((M + 1) + V) n => ℝ) e
  refine ⟨(fun p => reindex (append p)), ?_, ?_⟩
  · exact (measurePreserving_piCongrLeft (fun _ => gaussianReal 0 1) e).comp
      (measurePreserving_sumPiEquivProdPi_symm (X := fun _ : Idx M n ⊕ Idx (V + 1) n => ℝ)
        (fun _ => gaussianReal 0 1))
  · intro p a
    have ha : e (.inl a) = (Fin.castAdd V a.1.castSucc, a.2) := Prod.ext (Fin.ext rfl) rfl
    rw [← ha]
    exact MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ => ℝ) e (append p) (.inl a)

private lemma gaussian_projection_law {N V n : ℕ} (Q : Matrix (Fin n × Fin V) (Idx N n) ℝ)
    (hQ : Q * Qᵀ = 1) :
    MeasurePreserving (fun x : PrimitiveDraw N V n =>
      x.2 + Qᵀ *ᵥ ((fun b : Fin n × Fin V => x.1 b.1 b.2) - Q *ᵥ x.2))
      (primitiveLaw N V n) (matsLaw N n) := by
  classical
  let F (x : PrimitiveDraw N V n) :=
    x.2 + Qᵀ *ᵥ ((fun b : Fin n × Fin V => x.1 b.1 b.2) - Q *ᵥ x.2)
  have hv : Continuous (fun x : PrimitiveDraw N V n => fun b : Fin n × Fin V => x.1 b.1 b.2) := by
    fun_prop
  have hm : Measurable F :=
    (continuous_snd.add ((LinearMap.continuous_of_finiteDimensional (Qᵀ).mulVecLin).comp
      (hv.sub ((LinearMap.continuous_of_finiteDimensional Q.mulVecLin).comp continuous_snd)))).measurable
  -- On the flat Gaussian family, F has blocks Qᵀ and the complementary projection.
  let C := Matrix.fromCols Qᵀ (1 - Qᵀ * Q)
  have hF : F ∘ IV.splitE = (C.mulVecLin : _ → _) := by
    funext z
    change (z ∘ Sum.inr) + Qᵀ *ᵥ ((z ∘ Sum.inl) - Q *ᵥ (z ∘ Sum.inr)) = C *ᵥ z
    simp only [C, Matrix.fromCols_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub,
      Matrix.mulVec_mulVec]
    abel
  -- The two blocks contribute complementary projections to the output covariance.
  have hproj : (Qᵀ * Q) * (Qᵀ * Q) = Qᵀ * Q := by
    calc
      _ = Qᵀ * (Q * Qᵀ) * Q := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hQ, Matrix.mul_one]
  have hC : C * Cᵀ = 1 := by
    simp only [C, Matrix.transpose_fromCols, Matrix.fromCols_mul_fromRows, Matrix.transpose_sub,
      Matrix.transpose_one, Matrix.transpose_mul, Matrix.transpose_transpose]
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hproj, sub_self, sub_zero]
    abel
  refine ⟨hm, ?_⟩
  change ((Measure.pi fun _ : Fin n => stdPi V).prod (matsLaw N n)).map F = matsLaw N n
  rw [← IV.map_splitE, Measure.map_map hm IV.measurable_splitE, hF]
  apply map_linear_orthonormal C.mulVecLin
  intro i j
  simp only [coefOf, Matrix.mulVecLin_apply, Matrix.mulVec_single_one, Matrix.col_apply]
  simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using congrFun (congrFun hC i) j

/-- Independent Gaussian row residuals complete each original vector to a full Gaussian block. -/
theorem gaussian_completion (M V n : ℕ) :
    ∃ lift : PrimitiveDraw M V n × (Idx (V + 1) n → ℝ) → Idx ((M + 1) + V) n → ℝ,
      MeasurePreserving lift ((primitiveLaw M V n).prod (matsLaw (V + 1) n)) (matsLaw ((M + 1) + V) n) ∧
      ∀ x z, Completes (lift (x, z)) x := by
  classical
  obtain ⟨join, hjoin, hkeep⟩ := join_completion_blocks M V n
  let base (p : PrimitiveDraw M V n × (Idx (V + 1) n → ℝ)) : PrimitiveDraw ((M + 1) + V) V n :=
    (p.1.1, join (p.1.2, p.2))
  have hbase : MeasurePreserving base ((primitiveLaw M V n).prod (matsLaw (V + 1) n))
      (primitiveLaw ((M + 1) + V) V n) :=
    ((MeasurePreserving.id (Measure.pi fun _ : Fin n => stdPi V)).prod hjoin).comp
      (measurePreserving_prodAssoc _ _ _)
  -- Select the normalized vector rows of the existing encoding's linear map.
  let Q : Matrix (Fin n × Fin V) (Idx ((M + 1) + V) n) ℝ := fun b =>
    coefOf (IV.splitLin (M := M + 1) (d := V) (n := n)) (.inl b)
  have hQ : Q * Qᵀ = 1 := by
    funext b b'
    -- Each entry is the inner product of the two selected rows of splitLin.
    change (∑ a : Idx ((M + 1) + V) n, Q b a * Q b' a) = (if b = b' then 1 else 0)
    simpa only [Q, Sum.inl.injEq] using
      IV.splitLin_orthonormal (M := M + 1) (d := V) (n := n) (.inl b) (.inl b')
  have hread (W : Idx ((M + 1) + V) n → ℝ) (i : Fin n) (v : Fin V) :
      IV.xiOf (M := M + 1) W i v = (Q *ᵥ W) (i, v) :=
    linear_eq_sum (IV.splitLin (M := M + 1) (d := V)) W (.inl (i, v))
  refine ⟨_, (gaussian_projection_law Q hQ).comp hbase, ?_⟩
  intro x z
  let W := join (x.2, z)
  let u (b : Fin n × Fin V) := x.1 b.1 b.2
  change Completes (W + Qᵀ *ᵥ (u - Q *ᵥ W)) x
  constructor
  · intro e
    -- Every vector-row coefficient vanishes on an original matrix entry.
    have hz (b : Fin n × Fin V) : Q b (Fin.castAdd V e.1.castSucc, e.2) = 0 := by
      change coefOf (IV.splitLin (M := M + 1) (d := V)) (.inl (b.1, b.2)) _ = 0
      rw [IV.coefOf_splitLin_inl]
      exact if_neg fun h => IV.natAdd_ne_castAdd b.2 e.1.castSucc h.1.symm
    simp only [Pi.add_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply, hz, zero_mul,
      Finset.sum_const_zero, add_zero]
    exact hkeep (x.2, z) e
  · -- Multiplying the correction by Q restores the prescribed vector exactly.
    have hu : Q *ᵥ (W + Qᵀ *ᵥ (u - Q *ᵥ W)) = u := by
      rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]
      abel
    funext i v
    exact (hread _ i v).trans (congrFun hu (i, v))

/-- Agreement holds for every scalar value and every completion of the original draw. -/
theorem rows_of_completion {n : ℕ} {W : Idx ((M + 1) + V) n → ℝ} {x : PrimitiveDraw M V n}
    (h : Completes W x) (K : ℕ) (c : Fin d → ℝ) : P.encoded.rows K c n W = P.rows K c x := by
  -- Matching the whole prefix gives identical register inputs at the next instruction.
  have hg (k : ℕ) : GenX.gvarsT P.encoded.mat P.encoded.tr
      (Outer.xO P.order (P.lineKernel c) P.encoded.scale) n k W = P.gvars c x k := by
    induction k with
    | zero => rfl
    | succ k ih =>
      funext i
      rw [GenX.gvarsT, PrimitiveProgram.gvars]
      -- Reduce the successor lambdas so the induction hypothesis matches the prefix at W.
      dsimp only
      rw [ih, Outer.xin_xO (r := P.order) (ψ := P.lineKernel c) P.encoded.scale (P.gvars c x k) le_rfl]
      apply congrArg (Fin.snoc (α := fun _ => ℝ) (P.gvars c x k i))
      cases hs : P.step k with
      | register =>
        simp [PrimitiveProgram.encoded, hs, Ops.linear_apply]
      | matMul w t s =>
        have hw : blk W (Fin.castAdd V w.castSucc) = blk x.2 w := by
          funext a b
          exact h.matrices (w, a, b)
        simp only [PrimitiveProgram.encoded, stepValue, hs, hw]
      | input v =>
        -- The normalized sum of the constant kernel is one at every existing row.
        have hone (j : Fin n) : Outer.reg P.order (P.lineKernel c) (P.gvars c x k) k j = 1 := by
          have hn : (n : ℝ) ≠ 0 := by exact_mod_cast j.pos.ne'
          rw [Outer.reg_of_le _ _ _ le_rfl]
          simp only [PrimitiveProgram.lineKernel, stepKernel, hs, Finset.sum_const, Finset.card_univ,
            Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul, mul_one, Nat.cast_pow]
          exact div_self (pow_ne_zero _ hn)
        simpa only [PrimitiveProgram.encoded, stepValue, hs, Bool.false_eq_true, if_false, hone, one_mul,
          IV.xiOf] using congrFun (congrFun h.vectors i) v
  exact congrArg (fun G => Outer.row P.order (P.lineKernel c) G K le_rfl) (hg K)

lemma avg_of_completion {n : ℕ} {W : Idx ((M + 1) + V) n → ℝ}
    {x : PrimitiveDraw M V n} (h : Completes W x) {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ)
    (c : Fin d → ℝ) : P.encoded.avg f c n W = P.avg f c x := by
  unfold ScalarProgram.avg PrimitiveProgram.avg
  rw [rows_of_completion P h]

end TensorEngine.Programs.OuterAS
