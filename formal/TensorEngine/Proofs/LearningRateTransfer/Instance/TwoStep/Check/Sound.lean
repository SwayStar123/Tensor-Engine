import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Jet4Sound
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Quad4
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Quadrature

/-! Soundness of the two-step certificate's checker: a channel whose Bool checks pass encloses the Gaussian
expectations of the integrands its program computes, for every parameter vector in the box. -/

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- The main part's real parameters at original parameters ρ: the prelude's outputs (its input x read as 0), then
`ys`. -/
def Split.args (sp : Split) (ρ : ℕ → ℝ) (ys : List ℝ) : ℕ → ℝ :=
  params (sp.preOuts.map (fun k => denote sp.pre k ρ 0) ++ ys)

/-- Slots ks of p compute the integrands gs times φ(x)φ(y), with x the input and y the parameter vector `ρ y`. -/
def Computes2 (p : List Instr) (ks : List ℕ) (ρ : ℝ → ℕ → ℝ) (gs : List (ℝ × ℝ → ℝ)) : Prop :=
  List.Forall₂ (fun k (g : ℝ × ℝ → ℝ) => ∀ x y, denote p k (ρ y) x =
    g (x, y) * (gaussianPDFReal 0 1 x * gaussianPDFReal 0 1 y)) ks gs

/-- A channel over [0, 8] certified by `chunkOk1` encloses ∫ g dγ for every parameter vector ρ in the box and all
even continuous g with |g x| ≤ 32 (1 + x²) whose products with φ the main part's output slots compute at the
prelude's outputs (the tail 2^−32 of `gauss2`). -/
def ChannelSound : Prop :=
  ∀ (sp : Split) (box : List Ival) (ch : Channel), Channel.Ok4 sp box ch → ∀ ρ : ℕ → ℝ, InBox box ρ →
    ∀ gs : List (ℝ → ℝ), (∀ g ∈ gs, Continuous g ∧ (∀ x, g (-x) = g x) ∧ ∀ x, |g x| ≤ 32 * (1 + x ^ 2)) →
      Computes sp.main sp.outs (sp.args ρ []) gs →
      List.Forall₂ (fun g (I : Ival) => I.Mem (∫ x, g x ∂γ)) gs ch.total

/-- A channel of the plane certified by `chunkOk2` encloses ∫ g d(γ ⊗ γ) for every parameter vector ρ in the box
and all continuous g with g(−w) = g(w) and |g(x, y)| ≤ 32 (1 + x² + y²) whose products with φ(x)φ(y) the main
part's output slots compute, x its input and y its parameter after the prelude's outputs. -/
def Channel2Sound : Prop :=
  ∀ (sp : Split) (box : List Ival) (ch : Channel2), ch.Ok sp box → ∀ ρ : ℕ → ℝ, InBox box ρ →
    ∀ gs : List (ℝ × ℝ → ℝ),
      (∀ g ∈ gs, Continuous g ∧ (∀ w, g (-w) = g w) ∧ ∀ w, |g w| ≤ 32 * (1 + w.1 ^ 2 + w.2 ^ 2)) →
      Computes2 sp.main sp.outs (fun y => sp.args ρ [y]) gs →
      List.Forall₂ (fun g (I : Ival) => I.Mem (∫ w, g w ∂(γ.prod γ))) gs ch.total


/-! ### Grid points and Gauss nodes -/

/-- The grid point a·2^−G. -/
def pt (a : ℤ) : ℝ := a / 2 ^ Window.Check.G

lemma step_div : (step : ℝ) / 2 ^ P = 1 / 2 ^ Window.Check.G := by
  norm_num [step, Ival.pow2_eq, P, Window.Check.G]

lemma halfStep_div : ((step / 2 : ℤ) : ℝ) / 2 ^ P = 1 / 2 ^ Window.Check.G / 2 := by
  norm_num [step, Ival.pow2, P, Window.Check.G]

lemma gridPow_eq (k : ℕ) : (gridPow k : ℝ) = (2 ^ Window.Check.G) ^ k := by
  rw [gridPow, Ival.pow2_eq, ← pow_mul, mul_comm]
  push_cast
  rfl

lemma mem_span {a b : ℤ} {x : ℝ} : (spanAt a b).Mem x ↔ x ∈ Icc (pt a) (pt b) := by
  simp only [Ival.MemAt, spanAt, Int.cast_mul, mul_div_assoc, step_div, pt, mem_Icc]
  ring_nf

lemma mem_exact {n : ℤ} : Ival.Mem ⟨n * (step / 2), n * (step / 2)⟩ (n / 2 ^ Window.Check.G / 2) := by
  have h : ((n * (step / 2) : ℤ) : ℝ) / 2 ^ P = n / 2 ^ Window.Check.G / 2 := by
    rw [Int.cast_mul, mul_div_assoc, halfStep_div]
    ring
  exact ⟨h.le, h.ge⟩

lemma mem_rt3 : rt3.Mem (Real.sqrt 3)⁻¹ := by
  have e : (Real.sqrt 3)⁻¹ = Real.sqrt (1 / 3) := by rw [Real.sqrt_div' 1 (by norm_num : (0 : ℝ) ≤ 3)]; simp
  rw [e]
  constructor
  · exact Real.le_sqrt_of_sq_le (by norm_num [rt3, P])
  · exact Real.sqrt_le_iff.mpr ⟨by norm_num [rt3, P], by norm_num [rt3, P]⟩

/-- The lower Gauss node of [l, r]. -/
def nodeLo (l r : ℝ) : ℝ := (l + r) / 2 - (r - l) / (2 * Real.sqrt 3)

/-- The upper Gauss node. -/
def nodeHi (l r : ℝ) : ℝ := (l + r) / 2 + (r - l) / (2 * Real.sqrt 3)

lemma mem_glOff (a b : ℤ) : (glOff (b - a)).Mem ((pt b - pt a) / (2 * Real.sqrt 3)) := by
  have e : (pt b - pt a) / (2 * Real.sqrt 3) = ((b - a : ℤ) : ℝ) / 2 ^ Window.Check.G / 2 * (Real.sqrt 3)⁻¹ := by
    unfold pt
    push_cast
    field_simp
  rw [e]
  exact Ival.mem_mul mem_exact mem_rt3

lemma mem_midAt (a b : ℤ) : (midAt a b).Mem ((pt a + pt b) / 2) := by
  have e : (pt a + pt b) / 2 = ((a + b : ℤ) : ℝ) / 2 ^ Window.Check.G / 2 := by
    unfold pt
    push_cast
    ring
  rw [e]
  exact mem_exact

lemma mem_glLo (a b : ℤ) : (glLo a b).Mem (nodeLo (pt a) (pt b)) := Ival.memAt_sub (mem_midAt a b) (mem_glOff a b)

lemma mem_glHi (a b : ℤ) : (glHi a b).Mem (nodeHi (pt a) (pt b)) := Ival.memAt_add (mem_midAt a b) (mem_glOff a b)

lemma width_eq (a b : ℤ) : pt b - pt a = ((b - a : ℤ) : ℝ) / 2 ^ Window.Check.G := by
  unfold pt
  push_cast
  ring

/-! ### Cells -/

/-- A jet over [l, r] bounds the fourth derivative by 24 times its last coefficient's magnitude. -/
lemma Jet4Rel.deriv4Bound {X : Ival} {f : ℝ → ℝ} {A : J4} (h : Jet4Rel X.Mem f A) {l r : ℝ}
    (hX : ∀ x ∈ Icc l r, X.Mem x) : Deriv4Bound f l r (24 * ((A.d4.mag : ℝ) / 2 ^ P)) := by
  obtain ⟨c₁, c₂, c₃, c₄, hc⟩ := h
  refine ⟨c₁, fun x => 2 * c₂ x, fun x => 6 * c₃ x, fun x => 24 * c₄ x, fun x hx => (hc x (hX x hx)).2.1,
    fun x hx => (hc x (hX x hx)).2.2.1, fun x hx => ((hc x (hX x hx)).2.2.2.1.const_mul 2).congr_deriv (by ring),
    fun x hx => ((hc x (hX x hx)).2.2.2.2.const_mul 6).congr_deriv (by ring), fun x hx => ?_⟩
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 24)]
  exact mul_le_mul_of_nonneg_left (Ival.abs_le_mag (hc x (hX x hx)).1.2.2.2.2) (by norm_num)

/-- An enclosure of κ·s rounded outwards to ⟨L, U⟩ and widened by e encloses what lies within E ≤ e of κ·s. -/
lemma widen_mem {S : Ival} {s κ v E : ℝ} {L U e : ℤ} (hS : S.Mem s) (hκ : 0 ≤ κ) (hL : (L : ℝ) ≤ S.lo * κ)
    (hU : (S.hi : ℝ) * κ ≤ U) (he : E ≤ e / 2 ^ P) (hv : |v - κ * s| ≤ E) : Ival.Mem ⟨L - e, U + e⟩ v := by
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  have h1 : (L : ℝ) / 2 ^ P ≤ κ * s := by
    rw [div_le_iff₀ hp]
    nlinarith [mul_le_mul_of_nonneg_left ((div_le_iff₀ hp).mp hS.1) hκ]
  have h2 : κ * s ≤ (U : ℝ) / 2 ^ P := by
    rw [le_div_iff₀ hp]
    nlinarith [mul_le_mul_of_nonneg_left ((le_div_iff₀ hp).mp hS.2) hκ]
  obtain ⟨hv1, hv2⟩ := abs_le.mp hv
  constructor
  · simp only [Int.cast_sub, sub_div]
    linarith
  · simp only [Int.cast_add, add_div]
    linarith

/-- The two-point Gauss–Legendre cell, S enclosing f at the nodes and A the jet of f over the cell. -/
theorem glOf_mem {f : ℝ → ℝ} {a b : ℤ} (hab : a ≤ b) {S : Ival} {A : J4}
    (hS : S.Mem (f (nodeLo (pt a) (pt b)) + f (nodeHi (pt a) (pt b)))) (hA : Jet4Rel (spanAt a b).Mem f A) :
    (glOf (b - a) S A).Mem (∫ x in pt a..pt b, f x) := by
  have hw : (0 : ℝ) ≤ ((b - a : ℤ) : ℝ) := by exact_mod_cast sub_nonneg.mpr hab
  have hlr : pt a ≤ pt b := by linarith [width_eq a b, div_nonneg hw (Ival.two_pow_pos Window.Check.G).le]
  have herr := gaussLegendre.err hlr (hA.deriv4Bound fun x hx => mem_span.mpr hx)
  simp only [gaussLegendre, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at herr
  have hG := Ival.two_pow_pos Window.Check.G
  have hD : (0 : ℤ) < 2 * gridPow 1 := by
    rw [gridPow, Ival.pow2_eq]
    positivity
  have hD5 : (0 : ℤ) < 180 * gridPow 5 := by
    rw [gridPow, Ival.pow2_eq]
    positivity
  refine widen_mem (κ := (pt b - pt a) / 2) hS (by linarith) ?_ ?_ ?_ (E := 1 / 4320 * (pt b - pt a) ^ 5 *
    (24 * ((A.d4.mag : ℝ) / 2 ^ P))) ?_
  · refine (Ival.ediv_le _ _ hD).trans_eq ?_
    unfold pt
    push_cast
    rw [gridPow_eq]
    ring
  · refine le_trans (le_of_eq ?_) (Ival.le_cdiv _ _ hD)
    unfold pt
    push_cast
    rw [gridPow_eq]
    ring
  · refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right (Ival.le_cdiv _ _ hD5) (Ival.two_pow_pos P).le)
    unfold pt
    push_cast
    rw [gridPow_eq]
    ring
  · convert herr using 3
    simp only [nodeLo, nodeHi]
    ring

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
