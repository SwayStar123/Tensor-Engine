/- P484 Lemma 10.1: telescoping the local errors of one sample along its prefixes, at the empirical parameters. -/
import TensorEngine.Proofs.DyckTracking.LocalEvent

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward Matrix GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M} {a : C}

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
  emp y a g - emp y.prev a (smoothed U t (slopeHat y.prev t) (scaleHat y.prev) g)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- A kernel of a step of another class leaves a test reading class `a` unchanged, whatever its mean and scale. -/
lemma kernel_inactive {f : Row (k+1) → ℝ} (hr : Reads U a f) (hc : U.skeleton.outputClass k ≠ a) (m : Row k → ℝ) (s : ℝ) :
    kernel m s f = fun u => f (append u 0) := by
  funext u
  have hg (v : ℝ) : f (append u v) = f (append u 0) := by
    refine hr _ _ fun j hj => ?_
    cases j using Fin.lastCases with
    | last => exact absurd hj hc
    | cast i => simp [append]
  simp [kernel, hg]

/-- A step of another class changes no average of a test reading class `a`: its local error vanishes. -/
lemma localErr_inactive {y : Sample U K R (k+1)} {g : Row (k+1) → ℝ} (hr : Reads U a g)
    (hc : U.skeleton.outputClass k ≠ a) : localErr a t y g = 0 := by
  have hg (u : Row k) (v : ℝ) : g (append u v) = g (append u 0) := by
    refine hr _ _ fun j hj => ?_
    cases j using Fin.lastCases with
    | last => exact absurd hj hc
    | cast i => simp [append]
  unfold localErr
  rw [show smoothed U t (slopeHat y.prev t) (scaleHat y.prev) g = fun u => g (append u 0) from
    kernel_inactive hr hc _ _, sub_eq_zero]
  unfold emp
  refine winAvg_congr _ fun j _ => ?_
  rw [rows_prev, hg]

/-- The test chain is the fitted kernel of every prefix of the sample. -/
def Fits (tt : ℕ → ℕ) (Gs : ∀ j, Row j → ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => smoothed U (tt k) (slopeHat x.prev (tt k)) (scaleHat x.prev) (Gs (k+1)) = Gs k ∧ Fits tt Gs x.prev

/-- Every prefix has local error at most `η` against the test chain of every parameter of the cube. -/
def Bounded (a : C) (tt : ℕ → ℕ) (G : ∀ j, Row j → Jet p) (η : ℕ → ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (∀ z, inside z → |localErr a (tt k) x (fun u => G (k+1) u (base p) z)| ≤ η k) ∧
      Bounded a tt G η x.prev

/-- Lemma 10.1: at any parameter that reproduces the empirical kernels, the empirical average of the terminal
test equals the composed integral up to the sum of the local errors. -/
theorem telescope {p : ℕ} (tt : ℕ → ℕ) (G : ∀ j, Row j → Jet p) (η : ℕ → ℝ) {z : Param p} (hz : inside z) :
    ∀ {k} (x : Sample U K R k), Fits tt (fun j u => G j u (base p) z) x → Bounded a tt G η x →
      |emp x a (fun u => G k u (base p) z) - G 0 0 (base p) z| ≤ ∑ j ∈ range k, η j := by
  intro k
  induction k with
  | zero =>
    intro x _ _
    rw [emp_zero]
    simp
  | succ k ih =>
    intro x hf hb
    obtain ⟨h1, h2⟩ := hf
    obtain ⟨h3, h4⟩ := hb
    have e : emp x a (fun u => G (k+1) u (base p) z) - G 0 0 (base p) z =
        localErr a (tt k) x (fun u => G (k+1) u (base p) z) +
          (emp x.prev a (fun u => G k u (base p) z) - G 0 0 (base p) z) := by
      unfold localErr
      rw [h1]
      ring
    rw [e, sum_range_succ, add_comm]
    exact (abs_add_le _ _).trans (add_le_add (ih x.prev h2 h4) (h3 z hz))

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

/-- The leverage gap of a parametrised test, uniformly on the cube, from raw bounds on the fit and the empirical energy. -/
lemma leverage_gap_cube {p q d : ℕ} {A V α S l ς D : ℝ} {F : Row (k+1) → Jet p}
    (ht : Link U k t) {x : Sample U K R k} (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U (U.skeleton.outputClass k) fun u => F u a y)
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖)^d) (hsl : |slopeHat x t| ≤ α)
    (hl : 0 < l) (hsc : 2*l ≤ scaleHat x) (hS : scaleHat x ≤ S) (hς : ς ≤ 1/2) (hp : ∀ j, proj x t j j ≤ ς)
    (hD : emp x (U.skeleton.outputClass k) (energy U (U.skeleton.outputClass k) (d*(q+1))) ≤ D)
    (y : Param p) (hy : inside y) :
    |predict x t (fun u => F u (base p) y) - common x t (fun u => F u (base p) y)| ≤
      lipRaw A α V S l q * S * D * ς :=
  leverage_gap ht hF.nonneg ⟨hr _ _ hy, (hF.meas _).comp (measurable_id.prodMk measurable_const),
    fun u => hF.growth u _ y hy⟩ hd hV hv hsl hl hsc hS hς hp hD

end TensorEngine.DyckTracking
