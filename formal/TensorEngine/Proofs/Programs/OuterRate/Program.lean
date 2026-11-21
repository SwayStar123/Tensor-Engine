import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Outer.Master
import TensorEngine.Proofs.Programs.OuterRate.Complete

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

abbrev Rows (n k : ℕ) := Fin n → Fin k → ℝ
abbrev Input (M d n : ℕ) := (Idx M n → ℝ) × (Fin d → ℝ)

/-- An Outer program whose kernels can also read the finite tuple of initial scalars. -/
structure ScalarProgram (M d : ℕ) where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  order : ℕ → ℕ
  kernel : (Fin d → ℝ) → Outer.Kern order
  kernel_pl : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PLn
    (fun q : (Fin d → ℝ) × ((Fin (k + k) → ℝ) × Rows (order k) (k + k)) =>
      kernel q.1 k q.2.1 q.2.2) L p

variable {M d : ℕ} (P : ScalarProgram M d)

/-- The Gaussian matrix marginal leaves the joint law of the initial scalars unrestricted. -/
def GaussianInputs (μ : ∀ n, Measure (Input M d n)) : Prop :=
  ∀ n, (μ n).map Prod.fst = matsLaw M n

abbrev ScalarProgram.executedRows (k n : ℕ) (x : Input M d n) :=
  Outer.exRows P.mat P.tr P.σ P.order (P.kernel x.2) k n x.1

abbrev ScalarProgram.shadowRows (K k n : ℕ) (x : Input M d n) :=
  Outer.frRows P.mat P.tr P.σ P.order (P.kernel 0) K k n x.1

abbrev ScalarProgram.ketRow (K k : ℕ) :=
  Outer.ket P.mat P.tr P.σ P.order (P.kernel 0) K k

/-- One array of innovations drives every prefix of the same joint ket trace. -/
def ScalarProgram.ketPrefix {K k n : ℕ} (hk : k ≤ K) (E : Rows n K) : Rows n (k + k) :=
  fun i => P.ketRow K k (fun j => E i (Fin.castLE hk j))

abbrev CoupledInput (M d K n : ℕ) := Input M d n × Rows n K

/-- Both marginals of a coupling of the original input and a Gaussian innovation array. -/
structure DriverCoupling {K : ℕ} (μ : ∀ n, Measure (Input M d n))
    (γ : ∀ n, Measure (CoupledInput M d K n)) : Prop where
  input : ∀ n, (γ n).map Prod.fst = μ n
  driver : ∀ n, (γ n).map Prod.snd = Limits.weightLaw n K

/-- Fixing the initial scalar tuple at its ket value gives the repo's frozen-program hypothesis. -/
theorem ScalarProgram.zeroKernPL : Outer.KernPL P.order (P.kernel 0) := by
  intro k
  obtain ⟨L, p, h⟩ := P.kernel_pl k
  refine ⟨L, p, fun x y => ?_⟩
  have hn (v : (Fin (k + k) → ℝ) × Rows (P.order k) (k + k)) :
      ‖((0 : Fin d → ℝ), v)‖ = ‖v‖ := by
    rw [Prod.norm_def, norm_zero, max_eq_right (norm_nonneg v)]
  have hd : ((0 : Fin d → ℝ), x) - (0, y) = (0, x - y) := Prod.ext (sub_self _) rfl
  simpa only [hd, hn] using h (0, x) (0, y)

private lemma measurable_scalar_row {a b n : ℕ} (h : b ≤ a)
    (hreg : ∀ c : Fin b, Measurable fun v : (Fin d → ℝ) × Rows n a =>
      Outer.reg P.order (P.kernel v.1) v.2 c) (i : Fin n) :
    Measurable fun v : (Fin d → ℝ) × Rows n a => Outer.row P.order (P.kernel v.1) v.2 b h i := by
  -- The first half reads G-vars and the second half reads earlier registers.
  refine measurable_pi_iff.2 fun t => Fin.addCases (fun c => ?_) (fun c => ?_) t
  · simp only [Outer.row, Fin.append_left]
    exact (measurable_pi_apply (Fin.castLE h c)).comp ((measurable_pi_apply i).comp measurable_snd)
  · simp only [Outer.row, Fin.append_right]
    exact (measurable_pi_apply i).comp (hreg c)

/-- Keep the scalar argument measurable while descending through earlier registers. -/
theorem ScalarProgram.measurable_scalar_reg (a b n : ℕ) :
    Measurable (fun v : (Fin d → ℝ) × Rows n a => Outer.reg P.order (P.kernel v.1) v.2 b) := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    by_cases h : b ≤ a
    · have hrow := measurable_scalar_row P (n := n) h (fun c => ih c c.isLt)
      obtain ⟨_, _, hkernel⟩ := P.kernel_pl b
      -- Each summand uses the same scalar tuple at its anchor and all its sampled rows.
      simp only [Outer.reg_eq, dif_pos h]
      refine measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun β _ => ?_).div_const _
      exact hkernel.continuous.measurable.comp
        (measurable_fst.prodMk ((hrow i).prodMk (measurable_pi_iff.2 fun l => hrow (β l))))
    · simp only [Outer.reg_eq, dif_neg h]
      exact measurable_const

/-- Joint measurability also covers scalar inputs dependent on the matrices. -/
theorem ScalarProgram.measurable_executedRows (k n : ℕ) : Measurable (P.executedRows k n) := by
  let G (s : ℕ) (x : Input M d n) : Rows n s :=
    Outer.exG P.mat P.tr P.σ P.order (P.kernel x.2) n s x.1
  have hG (s : ℕ) : Measurable (G s) := by
    induction s with
    | zero => exact measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun c => c.elim0
    | succ s ih =>
      -- Evaluate the matrix input using the realized scalars and the measured prefix.
      have hr : Measurable fun x : Input M d n => Outer.reg P.order (P.kernel x.2) (G s x) s :=
        (P.measurable_scalar_reg s s n).comp (measurable_snd.prodMk ih)
      have hx (j : Fin n) : Measurable fun x : Input M d n =>
          P.σ s * Outer.reg P.order (P.kernel x.2) (G s x) s j :=
        measurable_const.mul ((measurable_pi_apply j).comp hr)
      let col (x : Input M d n) := ClipMom.act P.mat P.tr x.1 s
        (GenX.xin (Outer.xO P.order (P.kernel x.2) P.σ) (G s x) s)
      -- The two orientations read opposite entries of the same matrix block.
      have hcol : Measurable col := by
        refine measurable_pi_iff.2 fun i => ?_
        simp only [col, ClipMom.act, ClipMom.xin_self, Outer.xO]
        split_ifs
        · simp only [Ops.linearT_apply, blk]
          refine (Finset.measurable_sum _ fun j _ => ?_).mul_const _
          exact (hx j).mul ((measurable_pi_apply (P.mat s, j, i)).comp measurable_fst)
        · simp only [Ops.linear_apply, blk]
          refine (Finset.measurable_sum _ fun j _ => ?_).mul_const _
          exact ((measurable_pi_apply (P.mat s, i, j)).comp measurable_fst).mul (hx j)
      exact (measurable_snocCol n s).comp (ih.prodMk hcol)
  -- Append every register read from the completed G-var prefix.
  refine measurable_pi_iff.2 fun i => ?_
  exact (measurable_scalar_row P (a := k) (b := k) le_rfl
    (fun c => P.measurable_scalar_reg k c n) i).comp (measurable_snd.prodMk (hG k))

end TensorEngine.Programs.OuterRate
