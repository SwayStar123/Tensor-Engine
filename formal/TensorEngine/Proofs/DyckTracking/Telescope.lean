/- Telescoping the local errors of one sample along its prefixes, at the empirical parameters. -/
import TensorEngine.Proofs.DyckTracking.LocalEvent

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward Matrix GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L} {a : C}

omit [DecidableEq C] [Nonempty C] in
lemma push_prev (y : Sample U K R (k+1)) : push y.prev (lastCol y.e) = y := by
  obtain ⟨i, e⟩ := y
  simp only [push, Sample.prev]
  congr 1
  funext l
  exact Fin.snoc_init_self (α := fun _ => ℝ) (e l)

lemma rows_prev (y : Sample U K R (k+1)) (i) :
    rows y i = append (rows y.prev i) (colOf (rows y) k i) := by
  obtain ⟨i0, e⟩ := y
  have h := rows_next (⟨i0, initCol e⟩ : Sample U K R k) (lastCol e) i
  simp only [rows, push, Sample.prev] at h ⊢
  rw [show snocCol (initCol e, lastCol e) = e from funext fun l => Fin.snoc_init_self _] at h
  exact h

lemma emp_zero (x : Sample U K R 0) (a : C) (g : Row 0 → ℝ) : emp x a g = g 0 := by
  unfold emp
  rw [winAvg_congr (width x.i a) (h := fun _ => g 0) (fun j _ => congrArg g (Subsingleton.elim _ _))]
  exact winAvg_const (x.i.val.property a) (le_outerWidth _ _) _

/-- The error of one empirical step: the average after the step against the fitted kernel before it. -/
def localErr (a : C) (t : ℕ) (y : Sample U K R (k+1)) (g : Row (k+1) → ℝ) : ℝ :=
  emp y a g - emp y.prev a (smoothed U t (thetaHat y.prev) (slopeHat y.prev t) (scaleHat y.prev) g)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- A kernel of a step of another class leaves a test reading class `a` unchanged, whatever its mean and scale. -/
lemma kernel_inactive {f : Row (k+1) → ℝ} (hr : Reads U a f) (hc : U.skeleton.outputClass k ≠ a)
    (m : Row k → ℝ) (s : ℝ) :
    kernel m s f = fun u => f (append u 0) := by
  funext u
  have hg (v : ℝ) : f (append u v) = f (append u 0) := by
    refine hr _ _ fun j hj => ?_
    cases j using Fin.lastCases with
    | last => exact absurd hj hc
    | cast i => simp [append]
  simp [kernel, hg]

/-- A step of another class changes no average of a test reading class
`a`, regardless of how its kernel was fitted. -/
lemma emp_inactive {y : Sample U K R (k+1)} {f : Row (k+1) → ℝ} (hr : Reads U a f)
    (hc : U.skeleton.outputClass k ≠ a) (m : Row k → ℝ) (s : ℝ) :
    emp y a f = emp y.prev a (kernel m s f) := by
  rw [kernel_inactive hr hc]
  exact winAvg_congr _ fun j _ => by
    rw [rows_prev]
    apply hr
    intro l
    cases l using Fin.lastCases with
    | last => exact fun hl => absurd hl hc
    | cast => simp [append]

lemma localErr_inactive {y : Sample U K R (k+1)} {g : Row (k+1) → ℝ} (hr : Reads U a g)
    (hc : U.skeleton.outputClass k ≠ a) : localErr a t y g = 0 :=
  sub_eq_zero.mpr (emp_inactive hr hc _ _)

/-- Test-chain consistency for an arbitrary fitted kernel at each prefix. -/
def KernelFits (κ : ∀ j, Sample U K R j → (Row (j+1) → ℝ) → Row j → ℝ)
    (G : ∀ j, Row j → ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | j+1, x => κ j x.prev (G (j+1)) = G j ∧ KernelFits κ G x.prev

/-- Prefix-local error bounds telescope at any single choice of a consistent
chain. The error budget can depend on the profile but not on the new column. -/
lemma kernel_telescope (a : C) (κ : ∀ j, Sample U K R j → (Row (j+1) → ℝ) → Row j → ℝ)
    (G : ∀ j, Row j → ℝ) (η : Region U K R → ℕ → ℝ) (H : ∀ j, Sample U K R j → Prop)
    (step : ∀ j (y : Sample U K R (j+1)), H (j+1) y → H j y.prev ∧
      |emp y a (G (j+1)) - emp y.prev a (κ j y.prev (G (j+1)))| ≤ η y.i j)
    (x : Sample U K R k) (hm : KernelFits κ G x) (hx : H k x) :
    |emp x a (G k) - G 0 0| ≤ ∑ j ∈ range k, η x.i j := by
  induction k with
  | zero => simp [emp_zero]
  | succ k ih =>
    obtain ⟨he, ht⟩ := hm
    obtain ⟨hp, hb⟩ := step k x hx
    rw [he] at hb
    rw [sum_range_succ, add_comm (∑ j ∈ range k, η x.i j)]
    exact (abs_sub_le _ _ _).trans (add_le_add hb (ih x.prev ht hp))

/-- The test chain is the fitted simple-use kernel of every prefix. -/
abbrev Fits (tt : ℕ → ℕ) (Gs : ∀ j, Row j → ℝ) {k : ℕ} (x : Sample U K R k) :=
  KernelFits (fun j y => smoothed U (tt j) (thetaHat y) (slopeHat y (tt j)) (scaleHat y)) Gs x

/-- Every prefix has local error at most `η` against the test chain of every parameter of the cube. -/
def Bounded (a : C) (tt : ℕ → ℕ) (G : ∀ j, Row j → Jet p) (η : ℕ → ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (∀ z, inside z → |localErr a (tt k) x (fun u => G (k+1) u (base p) z)| ≤ η k) ∧
      Bounded a tt G η x.prev

/-- Telescoping: at any parameter that reproduces the empirical kernels, the empirical average of the terminal
test equals the composed integral up to the sum of the local errors. -/
theorem telescope {p : ℕ} (tt : ℕ → ℕ) (G : ∀ j, Row j → Jet p) (η : ℕ → ℝ) {z : Param p} (hz : inside z) :
    ∀ {k} (x : Sample U K R k), Fits tt (fun j u => G j u (base p) z) x → Bounded a tt G η x →
      |emp x a (fun u => G k u (base p) z) - G 0 0 (base p) z| ≤ ∑ j ∈ range k, η j := by
  intro k x hf hb
  exact kernel_telescope a (fun j y => smoothed U (tt j) (thetaHat y) (slopeHat y (tt j)) (scaleHat y))
    (fun j u => G j u (base p) z) (fun _ => η) (fun _ y => Bounded a tt G η y)
    (fun _ _ h => ⟨h.2, h.1 z hz⟩) x hf hb

omit [DecidableEq C] [Nonempty C] in
lemma prev_push (x : Sample U K R k) (z) : (push x z).prev = x := by
  obtain ⟨i, e⟩ := x
  simp [push, Sample.prev, initCol_snocCol]

/-- Off the bad event of `local_floor`, the local error of every parameter is the CLT floor plus the leverage gap. -/
theorem local_ok {p q : ℕ} {A : ℝ} {F : Row (k+1) → Jet p}
    (ht : Link U k t) (ha : Admissible U K) (hk : k < K) {x : Sample U K R k}
    (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U (U.skeleton.outputClass k) fun u => F u a y)
    (hlev : ∀ j, proj x t j j ≤ 1/2) {z : Row (Width x.i.val)} {thr ε : ℝ}
    (hz : ¬ thr ≤ ⨆ y : {y : Param p // inside y},
      |emp (push x z) (U.skeleton.outputClass k) (fun u => F u (base p) y) -
        predict x t (fun u => F u (base p) y)|)
    (hc : ∀ y, inside y → |predict x t (fun u => F u (base p) y) - common x t (fun u => F u (base p) y)| ≤ ε)
    (y : Param p) (hy : inside y) :
    |localErr (U.skeleton.outputClass k) t (push x z) (fun u => F u (base p) y)| ≤ thr + ε := by
  have hA := hF.nonneg
  have hN := le_outerWidth x.i.val.val (U.skeleton.outputClass k)
  have heq (y : {y : Param p // inside y}) :
      |emp (push x z) (U.skeleton.outputClass k) (fun u => F u (base p) y) -
        predict x t (fun u => F u (base p) y)| =
      |fieldAvg (proj x t) (branch x t F) (fun i => z (Fin.castLE hN i)) (base p) y| :=
    congrArg abs (centered_fiber ht ha hk hlev (hr (base p) y y.2) z)
  have hbdd : BddAbove (Set.range fun y : {y : Param p // inside y} =>
      |emp (push x z) (U.skeleton.outputClass k) (fun u => F u (base p) y) -
        predict x t (fun u => F u (base p) y)|) := by
    rw [show (fun y : {y : Param p // inside y} => |emp (push x z) (U.skeleton.outputClass k)
      (fun u => F u (base p) y) - predict x t (fun u => F u (base p) y)|) = _ from funext heq]
    exact fieldAvg_bdd (fun j => family_branch (t := t) x hF hr j)
      (fun j => (conditional_lp (dom_test hA) x t j 2).integrable (by norm_num)) _
  have h1 := (le_ciSup hbdd ⟨y, hy⟩).trans (not_le.mp hz).le
  have e : localErr (U.skeleton.outputClass k) t (push x z) (fun u => F u (base p) y) =
      (emp (push x z) (U.skeleton.outputClass k) (fun u => F u (base p) y) -
        predict x t (fun u => F u (base p) y)) +
      (predict x t (fun u => F u (base p) y) - common x t (fun u => F u (base p) y)) := by
    unfold localErr common
    rw [prev_push]
    ring
  rw [e]
  exact (abs_add_le _ _).trans (add_le_add h1 (hc y hy))

end TensorEngine.DyckTracking
