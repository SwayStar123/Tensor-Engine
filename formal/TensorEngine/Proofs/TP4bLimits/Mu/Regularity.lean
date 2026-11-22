import TensorEngine.Proofs.TP4bLimits.Mu.Training
import TensorEngine.Proofs.Programs.Adam.Defs
import TensorEngine.Proofs.Programs.NonSmooth.Reg
import Mathlib.Analysis.Calculus.MeanValue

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
        ((pow_le_pow_left₀ (by positivity) (add_le_add_left hvR 1) _).trans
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
      by_cases htr : tr = true <;>
        simpa [slots, row, col, htr, Fin.append_left, Fin.append_right] using h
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
  sorry

theorem pull_regular {A : Fields M V S} (ha : A.Regular) (e bar : Row M V S)
    (he : e.kernels SmoothKernel) (hb : bar.kernels KernelPL) : (pull A e bar).Regular := by
  sorry

/-- Assumptions 2.3.2 and 2.9.17 suffice at each finite horizon, with time-dependent degrees. -/
theorem assignments_regular (u : Routine M V S B) (hu : u.Regular) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) :
    (assignments u o t).1.Regular ∧ ∀ j, ((assignments u o t).2 j).Regular := by
  sorry

/-- The two damping positions share the bias-corrected EMA history [eqn:Adam, TP4b:478-493]. -/
def dampedAdam (β₁ β₂ inside outside : ℝ) : HistoryMap := fun t g =>
  let m := AdamMlp.ema β₁ g / (1 - β₁^(t+1))
  let v := AdamMlp.ema β₂ (fun j => g j * g j) / (1 - β₂^(t+1))
  m / (Real.sqrt (v + inside^2) + outside)

/-- The denominator stays positive even when some history weights vanish at β₂ = 0. -/
theorem damped_adam_regular {β₁ β₂ a b : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : 0 < a + b) : RegularQ (dampedAdam β₁ β₂ a b) := by
  sorry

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
