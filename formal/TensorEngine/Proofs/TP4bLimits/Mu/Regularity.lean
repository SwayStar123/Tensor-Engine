import TensorEngine.Proofs.TP4bLimits.Mu.Training
import TensorEngine.Proofs.Programs.Adam.Defs
import TensorEngine.Proofs.Programs.NonSmooth.Reg
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Programs.Master
import Mathlib.Analysis.Normed.Lp.PiLp

noncomputable section

namespace TensorEngine.Programs.Mu

open Limits (PLn PseudoLipschitz)

variable {M V S B : ℕ}

def PairKernel.Regular (p : PairKernel (Row M V S)) : Prop :=
  (∀ j, (p.rows j).kernels KernelPL) ∧
  ∃ L d, PLn (fun z : (Fin p.arity → ℝ) × (Fin p.arity → ℝ) => p.value z.1 z.2) L d

def Fields.Regular (A : Fields M V S) : Prop :=
  (∀ m, (A.matrix m).Regular) ∧ (∀ v, (A.vector v).kernels KernelPL) ∧
  (∀ s, (A.scalar s).kernels KernelPL)

/-- Expand the derivative along the coordinates of every slot. -/
private lemma fderiv_eq_sum_slots {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    (x u : Fin (r+1) → Fin k → ℝ) :
    fderiv ℝ f x u = ∑ a, ∑ j, u a j * slotPartial f a j x := by
  let dir (a : Fin (r+1)) (j : Fin k) : Fin (r+1) → Fin k → ℝ :=
    fun b l => if b = a ∧ l = j then 1 else 0
  have hu : u = ∑ a, ∑ j, u a j • dir a j := by
    funext b l
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, dir]
    rw [Finset.sum_eq_single b]
    · rw [Finset.sum_eq_single l]
      · simp
      · intro j _ hj
        simp [Ne.symm hj]
      · simp
    · intro a _ ha
      simp [Ne.symm ha]
    · simp
  conv_lhs => rw [hu]
  simp only [map_sum, map_smul, smul_eq_mul, slotPartial, dir]

/-- A PL derivative has polynomial growth, giving the PL kernel required by Setup 2.6.3. -/
theorem smooth_kernel_pl {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    (hf : SmoothKernel f) : KernelPL f := by
  obtain ⟨hdiff, hpartial⟩ := hf
  change ∀ a j, ∃ L d, PLn (slotPartial f a j) L d at hpartial
  choose L d hpl using hpartial
  let c (a : Fin (r+1)) (j : Fin k) := |slotPartial f a j 0| + |L a j|
  let C : ℝ := ∑ a, ∑ j, c a j
  let D : ℕ := ∑ a, ∑ j, (d a j + 1)
  have hc (a : Fin (r+1)) (j : Fin k) : 0 ≤ c a j := add_nonneg (abs_nonneg _) (abs_nonneg _)
  have hC : 0 ≤ C := Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun j _ => hc a j
  have hD (a : Fin (r+1)) (j : Fin k) : d a j + 1 ≤ D :=
    (Finset.single_le_sum (f := fun l => d a l + 1) (fun _ _ => Nat.zero_le _)
      (Finset.mem_univ j)).trans
      (Finset.single_le_sum (f := fun b => ∑ l, (d b l + 1)) (fun _ _ => Nat.zero_le _)
        (Finset.mem_univ a))
  refine ⟨C, D, fun x y => ?_⟩
  let R := ‖x‖ + ‖y‖
  have hx : x ∈ Metric.closedBall 0 R := by simp [R]
  have hy : y ∈ Metric.closedBall 0 R := by simp [R]
  have hbound : ∀ v ∈ Metric.closedBall 0 R, ‖fderiv ℝ f v‖ ≤ C * (1 + R) ^ D := by
    intro v hv
    have hvR : ‖v‖ ≤ R := by simpa using hv
    have hR : 1 ≤ 1 + R := by
      dsimp [R]
      linarith [norm_nonneg x, norm_nonneg y]
    have hslot (a : Fin (r+1)) (j : Fin k) :
        |slotPartial f a j v| ≤ c a j * (1 + R) ^ D :=
      ((hpl a j).growth v).trans (mul_le_mul_of_nonneg_left
        ((pow_le_pow_left₀ (by positivity) (by linarith) _).trans
          (pow_le_pow_right₀ hR (hD a j))) (hc a j))
    refine (fderiv ℝ f v).opNorm_le_bound (mul_nonneg hC (by positivity)) fun u => ?_
    rw [Real.norm_eq_abs, fderiv_eq_sum_slots]
    calc |∑ a, ∑ j, u a j * slotPartial f a j v| ≤ ∑ a, ∑ j, |u a j * slotPartial f a j v| :=
          (Finset.abs_sum_le_sum_abs _ _).trans
            (Finset.sum_le_sum fun a _ => Finset.abs_sum_le_sum_abs _ _)
      _ ≤ ∑ a, ∑ j, (c a j * (1 + R) ^ D) * ‖u‖ := by
        refine Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun j _ => ?_
        have hu : |u a j| ≤ ‖u‖ := by
          simpa only [Real.norm_eq_abs] using (norm_le_pi_norm (u a) j).trans (norm_le_pi_norm u a)
        rw [abs_mul, mul_comm |u a j| |slotPartial f a j v|]
        exact mul_le_mul (hslot a j) hu (abs_nonneg _) (by positivity)
      _ = C * (1 + R) ^ D * ‖u‖ := by simp only [C, Finset.sum_mul]
  have h := (convex_closedBall (0 : Fin (r+1) → Fin k → ℝ) R).norm_image_sub_le_of_norm_fderiv_le
    (fun v _ => hdiff v) hbound hy hx
  simpa only [Real.norm_eq_abs, R, add_assoc] using h

/-- Gathering the coordinates of a row and a column contracts the sup norm. -/
private lemma pln_pair_gather {n k : ℕ} {f : ((Fin k → ℝ) × (Fin k → ℝ)) → ℝ}
    {L : ℝ} {d : ℕ} (hf : PLn f L d) (row col : Fin k → Fin n) :
    PseudoLipschitz (fun z => f (fun i => z (row i), fun i => z (col i))) |L| d := by
  let gather : (Fin n → ℝ) →+ ((Fin k → ℝ) × (Fin k → ℝ)) :=
    { toFun := fun z => (fun i => z (row i), fun i => z (col i))
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  refine PLn.comp_hom hf gather fun z => ?_
  change max ‖(fun i => z (row i))‖ ‖(fun i => z (col i))‖ ≤ ‖z‖
  exact max_le ((pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun i => norm_le_pi_norm z (row i))
    ((pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun i => norm_le_pi_norm z (col i))

/-- A flat pseudo-Lipschitz kernel also acts on the two separate blocks. -/
private lemma pln_append {a b : ℕ} {f : (Fin (a+b) → ℝ) → ℝ} {L : ℝ} {d : ℕ}
    (hf : PseudoLipschitz f L d) :
    PLn (fun z : (Fin a → ℝ) × (Fin b → ℝ) => f (Fin.append z.1 z.2)) |L| d := by
  let join : ((Fin a → ℝ) × (Fin b → ℝ)) →+ (Fin (a+b) → ℝ) :=
    { toFun := fun z => Fin.append z.1 z.2
      map_zero' := by
        funext i
        refine Fin.addCases (fun l => ?_) (fun l => ?_) i
        · exact Fin.append_left _ _ l
        · exact Fin.append_right _ _ l
      map_add' := by
        intro x y
        funext i
        change Fin.append (x.1 + y.1) (x.2 + y.2) i =
          Fin.append x.1 x.2 i + Fin.append y.1 y.2 i
        refine Fin.addCases (fun l => ?_) (fun l => ?_) i
        · simp only [Fin.append_left, Pi.add_apply]
        · simp only [Fin.append_right, Pi.add_apply] }
  refine PLn.comp_hom (show PLn f L d from hf) join fun z =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun i => ?_
  change ‖Fin.append z.1 z.2 i‖ ≤ ‖z‖
  refine Fin.addCases (fun l => ?_) (fun l => ?_) i
  · rw [Fin.append_left]
    exact (norm_le_pi_norm z.1 l).trans (norm_fst_le z)
  · rw [Fin.append_right]
    exact (norm_le_pi_norm z.2 l).trans (norm_snd_le z)

theorem pair_point_regular {k : ℕ} (f : (Fin k → ℝ) → ℝ) (hf : ∃ L p, PseudoLipschitz f L p)
    (xs : Fin k → PairKernel (Row M V S)) (hx : ∀ j, (xs j).Regular) :
    (PairKernel.point f xs).Regular := by
  let I := (j : Fin k) × Fin (xs j).arity
  let n := Fintype.card I
  let ix : I ≃ Fin n := Fintype.equivFin I
  refine ⟨fun i => (hx (ix.symm i).1).1 (ix.symm i).2, ?_⟩
  let Z (z : Fin (n+n) → ℝ) (j : Fin k) : ℝ :=
    (xs j).value (fun l => z (Fin.castAdd n (ix ⟨j, l⟩))) (fun l => z (Fin.natAdd n (ix ⟨j, l⟩)))
  have hz (j : Fin k) : ∃ L d, PseudoLipschitz (fun z => Z z j) L d := by
    obtain ⟨L, d, h⟩ := (hx j).2
    exact ⟨|L|, d, pln_pair_gather h (fun l => Fin.castAdd n (ix ⟨j, l⟩))
      (fun l => Fin.natAdd n (ix ⟨j, l⟩))⟩
  obtain ⟨L, d, h⟩ := hf
  obtain ⟨L', d', h'⟩ := StableDeg.pl_comp_Z (Z := Z) hz h
  refine ⟨|L'|, d', ?_⟩
  change PLn (fun z : (Fin n → ℝ) × (Fin n → ℝ) =>
    f (fun j => (xs j).value (fun l => z.1 (ix ⟨j, l⟩)) (fun l => z.2 (ix ⟨j, l⟩)))) |L'| d'
  simpa only [Z, Fin.append_left, Fin.append_right] using pln_append (a := n) (b := n) h'

theorem matVec_regular {A : Fields M V S} (ha : A.Regular) (m : Fin M) (tr : Bool)
    (e : Row M V S) (he : e.kernels KernelPL) : (A.matVec m tr e).kernels KernelPL := by
  let p := A.matrix m
  have hcorrection : (p.applyTo tr e).kernels KernelPL := by
    let q := p.arity + 1
    change KernelPL (fun z : Fin 2 → Fin q → ℝ =>
      (if tr then p.value (fun i => z 1 i.castSucc) (fun i => z 0 i.castSucc)
        else p.value (fun i => z 0 i.castSucc) (fun i => z 1 i.castSucc)) * z 1 (Fin.last p.arity)) ∧
      ∀ j : Fin q, (Fin.snoc (α := fun _ => Row M V S) p.rows e j).kernels KernelPL
    constructor
    · obtain ⟨L, d, hp⟩ := (ha.1 m).2
      let row (i : Fin p.arity) : Fin (q+q) :=
        if tr then Fin.natAdd q i.castSucc else Fin.castAdd q i.castSucc
      let col (i : Fin p.arity) : Fin (q+q) :=
        if tr then Fin.castAdd q i.castSucc else Fin.natAdd q i.castSucc
      have hpair := pln_pair_gather hp row col
      have hoperand := Outer.pl_coord (Fin.natAdd q (Fin.last p.arity))
      obtain ⟨K, s, hproduct⟩ : ∃ (K : ℝ) (s : ℕ), PseudoLipschitz (fun z : Fin (q+q) → ℝ =>
          p.value (fun i => z (row i)) (fun i => z (col i)) * z (Fin.natAdd q (Fin.last p.arity))) K s :=
        ⟨_, _, TensorEngine.Programs.PseudoLipschitz.mul' hpair hoperand⟩
      let slots : (Fin 2 → Fin q → ℝ) →+ ((Fin q → ℝ) × (Fin q → ℝ)) :=
        { toFun := fun z => (z 0, z 1)
          map_zero' := rfl
          map_add' := fun _ _ => rfl }
      have hslots (z : Fin 2 → Fin q → ℝ) : ‖slots z‖ ≤ ‖z‖ := by
        change max ‖z 0‖ ‖z 1‖ ≤ ‖z‖
        exact max_le (norm_le_pi_norm z 0) (norm_le_pi_norm z 1)
      have h := (pln_append (a := q) (b := q) hproduct).comp_hom slots hslots
      refine ⟨|K|, s, ?_⟩
      cases tr <;>
        simpa [slots, row, col, Fin.append_left, Fin.append_right, -Fin.natAdd_eq_addNat, -Fin.natAdd_last] using h
    · intro j
      refine Fin.lastCases ?_ (fun i => ?_) j
      · simpa only [Fin.snoc_last] using he
      · simpa only [Fin.snoc_castSucc] using (ha.1 m).1 i
  change KernelPL (fun z : Fin 1 → Fin 2 → ℝ => z 0 0 + 1 * z 0 1) ∧
    ∀ j : Fin 2, ((![Row.mul m tr e, p.applyTo tr e] : Fin 2 → Row M V S) j).kernels KernelPL
  constructor
  · let anchor : (Fin 1 → Fin 2 → ℝ) →+ (Fin 2 → ℝ) :=
      { toFun := fun z => z 0
        map_zero' := rfl
        map_add' := fun _ _ => rfl }
    have hadd : PLn (fun z : Fin 2 → ℝ => z 0 + z 1) 2 0 := GenX.NonSmooth.pl_add2
    have h := hadd.comp_hom anchor (fun z => norm_le_pi_norm z 0)
    change PLn (fun z : Fin 1 → Fin 2 → ℝ => z 0 0 + z 0 1) |(2 : ℝ)| 0 at h
    exact ⟨|(2 : ℝ)|, 0, by simpa only [one_mul] using h⟩
  · intro j
    fin_cases j
    · exact he
    · exact hcorrection

theorem subst_regular {A : Fields M V S} (ha : A.Regular) (e : Row M V S) (he : e.kernels KernelPL) :
    (A.subst e).kernels KernelPL := by
  induction e with
  | vector v => simpa only [Fields.subst] using ha.2.1 v
  | scalar s => simpa only [Fields.subst] using ha.2.2 s
  | mul m tr e ih =>
      simpa only [Fields.subst] using matVec_regular ha m tr (A.subst e) (ih he)
  | outer f es ih =>
      rw [Fields.subst]
      exact ⟨he.1, fun j => ih j (he.2 j)⟩

/-- The anchor projection gives an order-zero kernel. -/
private theorem point_regular {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Blocks.PLx f)
    {es : Fin k → Row M V S} (hs : ∀ j, (es j).kernels KernelPL) :
    (Row.point f es).kernels KernelPL := by
  obtain ⟨L, p, h⟩ := hf
  let anchor : (Fin 1 → Fin k → ℝ) →+ (Fin k → ℝ) :=
    { toFun := fun z => z 0
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  exact ⟨⟨|L|, p, (show PLn f L p from h).comp_hom anchor
    (fun z => norm_le_pi_norm z 0)⟩, hs⟩

/-- The average reads the only coordinate at its inner slot. -/
private theorem avg_regular {e : Row M V S} (he : e.kernels KernelPL) :
    e.avg.kernels KernelPL := by
  refine ⟨⟨1, 0, ?_⟩, fun _ => he⟩
  intro x y
  simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
    (norm_le_pi_norm ((x - y) (1 : Fin 2)) (0 : Fin 1)).trans (norm_le_pi_norm (x - y) 1)

/-- A zero correction uses a constant kernel on the empty tuple. -/
private theorem pair_zero_regular : (PairKernel.zero : PairKernel (Row M V S)).Regular := by
  refine ⟨fun j => Fin.elim0 j, 0, 0, ?_⟩
  intro x y
  change |(0 : ℝ) - 0| ≤ 0 * (1 + ‖x‖ + ‖y‖) ^ (0 : ℕ) * ‖x - y‖
  simp only [sub_self, abs_zero, zero_mul, le_refl]

/-- Unused vector and scalar parameters have constant-zero adjoints. -/
private theorem fields_zero_regular : (Fields.zero : Fields M V S).Regular :=
  ⟨fun _ => pair_zero_regular, fun _ => point_regular (Blocks.PLx.const 0) (fun j => Fin.elim0 j),
    fun _ => point_regular (Blocks.PLx.const 0) (fun j => Fin.elim0 j)⟩

/-- Coordinatewise combinations use the same PL map for every parameter. -/
private theorem combine_regular {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Blocks.PLx f)
    {xs : Fin k → Fields M V S} (hx : ∀ j, (xs j).Regular) :
    (Fields.combine f xs).Regular :=
  ⟨fun m => pair_point_regular f hf _ (fun j => (hx j).1 m),
    fun v => point_regular hf (fun j => (hx j).2.1 v),
    fun s => point_regular hf (fun j => (hx j).2.2 s)⟩

/-- Summing finitely many slot or batch contributions preserves PL. -/
private theorem sum_pl (k : ℕ) : Blocks.PLx (fun z : Fin k → ℝ => ∑ j, z j) :=
  Blocks.PLx.sum Finset.univ (fun j _ => Blocks.PLx.coord j)

/-- An outer product reads one coordinate from each row. -/
private theorem tensor_regular {a b : Row M V S} (ha : a.kernels KernelPL)
    (hb : b.kernels KernelPL) : (PairKernel.tensor a b).Regular := by
  let gather : ((Fin 2 → ℝ) × (Fin 2 → ℝ)) →+ (Fin 2 → ℝ) :=
    { toFun := fun z => ![z.1 0, z.2 1]
      map_zero' := by
        funext j
        fin_cases j <;> rfl
      map_add' := by
        intro x y
        funext j
        fin_cases j <;> rfl }
  have hg (z : (Fin 2 → ℝ) × (Fin 2 → ℝ)) : ‖gather z‖ ≤ ‖z‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j => ?_
    fin_cases j
    · exact (norm_le_pi_norm z.1 0).trans (norm_fst_le z)
    · exact (norm_le_pi_norm z.2 1).trans (norm_snd_le z)
  have hmul : Blocks.PLx (fun z : Fin 2 → ℝ => z 0 * z 1) :=
    (Blocks.PLx.coord 0).mul (Blocks.PLx.coord 1)
  obtain ⟨L, p, h⟩ := hmul
  have hpl : PLn (fun z : Fin 2 → ℝ => z 0 * z 1) L p := h
  refine ⟨?_, |L|, p, hpl.comp_hom gather hg⟩
  intro j
  fin_cases j
  · exact ha
  · exact hb

/-- Smooth source rows may be substituted into a PL assignment. -/
private theorem smooth_row_pl (e : Row M V S) (he : e.kernels SmoothKernel) :
    e.kernels KernelPL := by
  induction e with
  | vector _ => trivial
  | scalar _ => trivial
  | mul _ _ _ ih => exact ih he
  | outer f es ih => exact ⟨smooth_kernel_pl he.1, fun j => ih j (he.2 j)⟩

/-- A slot permutation only gathers coordinates, so its weighted partial stays PL. -/
private theorem outerAdjoint_regular {r k : ℕ} {f : (Fin (r + 1) → Fin k → ℝ) → ℝ}
    {es : Fin k → Row M V S} {bar : Row M V S} (hf : SmoothKernel f)
    (hs : ∀ l, (es l).kernels KernelPL) (hb : bar.kernels KernelPL) (j : Fin k) :
    (outerAdjoint f es bar j).kernels KernelPL := by
  let I := Fin (r + 1) × Fin (k + 1)
  let ix := Fintype.equivFin I
  let flatten : (Fin (r + 1) → Fin (k + 1) → ℝ) →+ (Fin (Fintype.card I) → ℝ) :=
    { toFun := fun z l => z (ix.symm l).1 (ix.symm l).2
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hflatten (z : Fin (r + 1) → Fin (k + 1) → ℝ) : ‖flatten z‖ ≤ ‖z‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun l => ?_
    exact (norm_le_pi_norm (z (ix.symm l).1) (ix.symm l).2).trans
      (norm_le_pi_norm z (ix.symm l).1)
  let perm (a : Fin (r + 1)) := Equiv.swap 0 a
  let head (a : Fin (r + 1)) := ix (perm a 0, Fin.last k)
  let gather (a : Fin (r + 1)) : (Fin (Fintype.card I) → ℝ) →+ (Fin (r + 1) → Fin k → ℝ) :=
    { toFun := fun z b l => z (ix (perm a b, l.castSucc))
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hg (a : Fin (r + 1)) (z : Fin (Fintype.card I) → ℝ) : ‖gather a z‖ ≤ ‖z‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun b => ?_
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun l => ?_
    exact norm_le_pi_norm z (ix (perm a b, l.castSucc))
  let term (a : Fin (r + 1)) (z : Fin (Fintype.card I) → ℝ) :=
    z (head a) * slotPartial f a j (gather a z)
  have ht (a : Fin (r + 1)) : Blocks.PLx (term a) := by
    obtain ⟨L, p, h⟩ := hf.2 a j
    exact (Blocks.PLx.coord (head a)).mul ⟨|L|, p, h.comp_hom (gather a) (hg a)⟩
  have hsum : Blocks.PLx (fun z => ∑ a, term a z) :=
    Blocks.PLx.sum Finset.univ (fun a _ => ht a)
  obtain ⟨L, p, h⟩ := hsum
  refine ⟨⟨|L|, p, ?_⟩, ?_⟩
  · have hpl : PLn (fun z => ∑ a, term a z) L p := h
    have hflat := hpl.comp_hom flatten hflatten
    change PLn (fun z => ∑ a, term a (flatten z)) |L| p at hflat
    simpa only [term, head, gather, flatten, perm, AddMonoidHom.coe_mk, ZeroHom.coe_mk,
      Equiv.symm_apply_apply] using hflat
  · intro l
    refine Fin.lastCases ?_ (fun i => ?_) l
    · simpa only [Fin.snoc_last] using hb
    · simpa only [Fin.snoc_castSucc] using hs i

theorem pull_regular {A : Fields M V S} (ha : A.Regular) (e bar : Row M V S)
    (he : e.kernels SmoothKernel) (hb : bar.kernels KernelPL) : (pull A e bar).Regular := by
  revert he hb
  induction e generalizing bar with
  | vector v =>
      intro _ hb
      rw [pull]
      have hz : (Fields.zero : Fields M V S).Regular := fields_zero_regular
      refine ⟨hz.1, fun j => ?_, hz.2.2⟩
      change (if j = v then bar else Row.const 0).kernels KernelPL
      split
      · exact hb
      · exact hz.2.1 j
  | scalar s =>
      intro _ hb
      rw [pull]
      have hz : (Fields.zero : Fields M V S).Regular := fields_zero_regular
      refine ⟨hz.1, hz.2.1, fun j => ?_⟩
      change (if j = s then bar.avg else Row.const 0).kernels KernelPL
      split
      · exact avg_regular hb
      · exact hz.2.2 j
  | mul m tr e ih =>
      intro he hb
      rw [pull]
      have hx := subst_regular ha e (smooth_row_pl e he)
      have hlocal : ({ Fields.zero with matrix := fun j =>
          if j = m then (if tr then .tensor (A.subst e) bar else .tensor bar (A.subst e))
          else .zero } : Fields M V S).Regular := by
        refine ⟨fun j => ?_, fields_zero_regular.2⟩
        change (if j = m then (if tr then .tensor (A.subst e) bar else .tensor bar (A.subst e))
          else .zero : PairKernel (Row M V S)).Regular
        split
        · cases tr
          · exact tensor_regular hb hx
          · exact tensor_regular hx hb
        · exact pair_zero_regular
      have hchild := ih (A.matVec m (!tr) bar) he (matVec_regular ha m (!tr) bar hb)
      apply combine_regular ((Blocks.PLx.coord (0 : Fin 2)).add (Blocks.PLx.coord 1))
      intro j
      fin_cases j
      · exact hlocal
      · exact hchild
  | outer f es ih =>
      intro he hb
      rw [pull]
      apply combine_regular (sum_pl _)
      intro j
      exact ih j _ (he.2 j) (outerAdjoint_regular he.1
        (fun l => subst_regular ha (es l) (smooth_row_pl (es l) (he.2 l))) hb j)

/-- Initial Gaussian vectors and scalar broadcasts have no nonlinear kernels. -/
private theorem init_regular : (Fields.init : Fields M V S).Regular :=
  ⟨fun _ => pair_zero_regular, fun _ => trivial, fun _ => trivial⟩

/-- Batch errors act as cotangents at the current scalar readouts. -/
private theorem reverseBatch_regular (u : Routine M V S B) (hu : u.Regular) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) {A : Fields M V S} (ha : A.Regular) :
    (reverseBatch u o t A).Regular := by
  rw [reverseBatch]
  apply combine_regular (sum_pl B)
  intro b
  exact pull_regular ha (o b) _ (ho b) (point_regular (hu.1 t b)
    (fun l => avg_regular (subst_regular ha (o l) (smooth_row_pl (o l) (ho l)))))

/-- Each entrywise update composes its PL rule with the chronological fields. -/
private theorem update_regular (u : Routine M V S B) (hu : u.Regular) (t : ℕ)
    {A : Fields M V S} (ha : A.Regular) {gs : Fin (t + 1) → Fields M V S}
    (hg : ∀ j, (gs j).Regular) : (update u t A gs).Regular := by
  have hsub : Blocks.PLx (fun z : Fin 2 → ℝ => z 0 - u.eta * z 1) :=
    (Blocks.PLx.coord 0).sub (Blocks.PLx.const_mul u.eta (Blocks.PLx.coord 1))
  have hadd : Blocks.PLx (fun z : Fin 2 → ℝ => z 0 + (-u.eta) * z 1) :=
    (Blocks.PLx.coord 0).add (Blocks.PLx.const_mul (-u.eta) (Blocks.PLx.coord 1))
  simp only [update, Fields.Regular, Row.plusScaled]
  refine ⟨fun m => ?_, fun v => ?_, fun s => ?_⟩
  · apply pair_point_regular _ hsub
    intro j
    fin_cases j
    · exact ha.1 m
    · exact pair_point_regular _ (hu.2.1 m t) _ (fun i => (hg i).1 m)
  · apply point_regular hadd
    intro j
    fin_cases j
    · exact ha.2.1 v
    · exact point_regular (hu.2.2.1 v t) (fun i => (hg i).2.1 v)
  · apply point_regular hadd
    intro j
    fin_cases j
    · exact ha.2.2 s
    · exact point_regular (hu.2.2.2 s t) (fun i => (hg i).2.2 s)

/-- Assumptions 2.3.2 and 2.9.17 suffice at each finite horizon, with time-dependent degrees. -/
theorem assignments_regular (u : Routine M V S B) (hu : u.Regular) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) :
    (assignments u o t).1.Regular ∧ ∀ j, ((assignments u o t).2 j).Regular := by
  induction t with
  | zero => exact ⟨init_regular, fun j => Fin.elim0 j⟩
  | succ t ih =>
      cases h : assignments u o t with
      | mk A past =>
          have hA : A.Regular ∧ ∀ j, (past j).Regular := by simpa only [h] using ih
          let gs : Fin (t + 1) → Fields M V S :=
            Fin.snoc (α := fun _ => Fields M V S) past (reverseBatch u o t A)
          have hg (j : Fin (t + 1)) : (gs j).Regular := by
            refine Fin.lastCases ?_ (fun i => ?_) j
            · simpa only [gs, Fin.snoc_last] using reverseBatch_regular u hu o ho t hA.1
            · simpa only [gs, Fin.snoc_castSucc] using hA.2 i
          rw [assignments, h]
          exact ⟨update_regular u hu t hA.1 hg, hg⟩

/-- The two damping positions share the bias-corrected EMA history [eqn:Adam, TP4b:478-493]. -/
def dampedAdam (β₁ β₂ inside outside : ℝ) : HistoryMap := fun t g =>
  let m := AdamMlp.ema β₁ g / (1 - β₁^(t+1))
  let v := AdamMlp.ema β₂ (fun j => g j * g j) / (1 - β₂^(t+1))
  m / (Real.sqrt (v + inside^2) + outside)

/-- Reverse triangle inequality for the padded history norm, allowing zero weights. -/
private theorem weighted_history_norm_lip {k : ℕ} (d : Fin k → ℝ) (hd : ∀ j, 0 ≤ d j)
    (a : ℝ) (x y : Fin k → ℝ) :
    |Real.sqrt ((∑ j, d j * x j ^ 2) + a ^ 2) - Real.sqrt ((∑ j, d j * y j ^ 2) + a ^ 2)| ≤
      Real.sqrt (∑ j, d j) * ‖x - y‖ := by
  let z (g : Fin k → ℝ) : PiLp 2 (fun _ : Fin (k + 1) => ℝ) :=
    WithLp.toLp 2 (Fin.cons a (fun j => Real.sqrt (d j) * g j))
  have hsqrt (j : Fin k) : Real.sqrt (d j) ^ 2 = d j := Real.sq_sqrt (hd j)
  have hz (g : Fin k → ℝ) : ‖z g‖ = Real.sqrt ((∑ j, d j * g j ^ 2) + a ^ 2) := by
    simp only [z, PiLp.norm_eq_of_L2, Fin.sum_univ_succ, PiLp.toLp_apply, Fin.cons_zero,
      Fin.cons_succ, Real.norm_eq_abs, sq_abs, mul_pow, hsqrt]
    rw [add_comm (a ^ 2)]
  rw [← hz x, ← hz y]
  refine (abs_norm_sub_norm_le (z x) (z y)).trans ?_
  simp only [z, PiLp.norm_eq_of_L2, Fin.sum_univ_succ, PiLp.sub_apply, PiLp.toLp_apply,
    Fin.cons_zero, Fin.cons_succ, sub_self, norm_zero, zero_pow two_ne_zero, zero_add,
    Real.norm_eq_abs, abs_zero, sq_abs, ← mul_sub, mul_pow, hsqrt]
  calc
    Real.sqrt (∑ j, d j * (x j - y j) ^ 2) ≤ Real.sqrt (∑ j, d j * ‖x - y‖ ^ 2) := by
      apply Real.sqrt_le_sqrt
      refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hd j)
      have hcoord : |x j - y j| ≤ ‖x - y‖ := by
        rw [← Real.norm_eq_abs, ← Pi.sub_apply]
        exact norm_le_pi_norm (x - y) j
      rw [← sq_abs (x j - y j)]
      exact pow_le_pow_left₀ (abs_nonneg _) hcoord 2
    _ = Real.sqrt (∑ j, d j) * ‖x - y‖ := by
      rw [← Finset.sum_mul, Real.sqrt_mul (Finset.sum_nonneg fun j _ => hd j),
        Real.sqrt_sq (norm_nonneg _)]

/-- The denominator stays positive even when some history weights vanish at β₂ = 0. -/
theorem damped_adam_regular {β₁ β₂ a b : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : 0 < a + b) : RegularQ (dampedAdam β₁ β₂ a b) := by
  -- The TP4b footnote [TP4b:480] says “However, \cref{eqn:Qexample} is differentiable at
  -- $v = 0$, satisfying our smoothness assumption \cref{assm:MLPsmooth} while the alternative is not.”
  -- Assumption 2.3.2 asks for a PL history map, including the outside-root case proved with a = 0.
  intro t
  let w (β : ℝ) (j : Fin (t + 1)) : ℝ :=
    (1 - β) * β ^ (t + 1 - 1 - (j : ℕ)) / (1 - β ^ (t + 1))
  have hema (β : ℝ) (g : Fin (t + 1) → ℝ) :
      AdamMlp.ema β g / (1 - β ^ (t + 1)) = ∑ j, w β j * g j := by
    rw [AdamMlp.ema, Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by
      dsimp [w]
      ring
  have hw (j : Fin (t + 1)) : 0 ≤ w β₂ j :=
    div_nonneg (mul_nonneg (sub_nonneg.mpr h₂'.le) (pow_nonneg h₂ _))
      (sub_nonneg.mpr (pow_lt_one₀ h₂ h₂' (Nat.succ_ne_zero t)).le)
  let m (g : Fin (t + 1) → ℝ) : ℝ := ∑ j, w β₁ j * g j
  let D (g : Fin (t + 1) → ℝ) : ℝ := Real.sqrt ((∑ j, w β₂ j * g j ^ 2) + a ^ 2) + b
  have hm : PseudoLipschitz m (∑ j, |w β₁ j|) 0 := by
    intro x y
    simp only [m, pow_zero, mul_one]
    rw [← Finset.sum_sub_distrib, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [← mul_sub, abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]
    exact norm_le_pi_norm (x - y) j
  have hfloor (g : Fin (t + 1) → ℝ) : a + b ≤ D g := by
    have hs : a ≤ Real.sqrt ((∑ j, w β₂ j * g j ^ 2) + a ^ 2) := by
      calc
        a = Real.sqrt (a ^ 2) := (Real.sqrt_sq ha).symm
        _ ≤ _ := Real.sqrt_le_sqrt (le_add_of_nonneg_left
          (Finset.sum_nonneg fun j _ => mul_nonneg (hw j) (sq_nonneg _)))
    dsimp only [D]
    linarith
  have hinv : PseudoLipschitz (fun g => (D g)⁻¹) (Real.sqrt (∑ j, w β₂ j) / (a + b) ^ 2) 0 := by
    intro x y
    have hx : 0 < D x := h.trans_le (hfloor x)
    have hy : 0 < D y := h.trans_le (hfloor y)
    have hcancel (u v : ℝ) : (u + b) - (v + b) = u - v := by ring
    have hD : |D x - D y| ≤ Real.sqrt (∑ j, w β₂ j) * ‖x - y‖ := by
      simpa only [D, hcancel] using weighted_history_norm_lip (w β₂) hw a x y
    have hprod : (a + b) ^ 2 ≤ D x * D y := by
      rw [pow_two]
      exact mul_le_mul (hfloor x) (hfloor y) h.le (add_nonneg (Real.sqrt_nonneg _) hb)
    change |(D x)⁻¹ - (D y)⁻¹| ≤ _
    rw [inv_sub_inv hx.ne' hy.ne', abs_div, abs_of_pos (mul_pos hx hy), abs_sub_comm (D y) (D x),
      pow_zero, mul_one]
    calc
      |D x - D y| / (D x * D y) ≤ (Real.sqrt (∑ j, w β₂ j) * ‖x - y‖) / (a + b) ^ 2 :=
        div_le_div₀ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)) hD (pow_pos h 2) hprod
      _ = _ := by ring
  have hAdam : dampedAdam β₁ β₂ a b t = fun g => m g * (D g)⁻¹ := by
    funext g
    have hquot : dampedAdam β₁ β₂ a b t g = m g / D g := by
      simp only [dampedAdam, hema, m, D, pow_two]
    rw [hquot, div_eq_mul_inv]
  rw [hAdam]
  exact ⟨_, 1, TensorEngine.Programs.PseudoLipschitz.mul' hm hinv⟩

/-- The paper puts the positive damping inside the root [eqn:Adam]. -/
def paperAdam (β₁ β₂ ε : ℝ) : HistoryMap := dampedAdam β₁ β₂ ε 0

theorem paper_adam_regular {β₁ β₂ ε : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (hε : 0 < ε) : RegularQ (paperAdam β₁ β₂ ε) :=
  damped_adam_regular h₂ h₂' hε.le le_rfl (by simpa using hε)

/-- Positive outside-root damping suffices for the executed update at each finite horizon. -/
theorem shipped_adam_regular (c : AdamMlp.Cfg) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (hε : 0 < c.ε) :
    RegularQ (fun _ g => AdamMlp.adS c g) := by
  have h := damped_adam_regular (β₁ := c.β₁) h₂ h₂' (a := 0) le_rfl hε.le (by simpa using hε)
  unfold dampedAdam at h
  simpa only [AdamMlp.adS, Training.adamUpd, zero_pow two_ne_zero, add_zero] using h

end TensorEngine.Programs.Mu
