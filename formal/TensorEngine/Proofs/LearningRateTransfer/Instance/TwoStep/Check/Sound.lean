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


/-! ### Cells of the plane -/

/-- The integral of f over a cell, iterated (x outer). -/
def rectInt (f : ℝ → ℝ → ℝ) (r : Rect) : ℝ := ∫ x in pt r.a..pt r.b, ∫ y in pt r.c..pt r.d, f x y

lemma integrableOn_rect {f : ℝ → ℝ → ℝ} (hf : Continuous (Function.uncurry f)) (a b c d : ℝ) :
    IntegrableOn (fun w : ℝ × ℝ => f w.1 w.2) (Icc a b ×ˢ Icc c d) :=
  hf.continuousOn.integrableOn_compact (isCompact_Icc.prod isCompact_Icc)

/-- The set integral over a rectangle as the iterated interval integral. -/
lemma setIntegral_rect {f : ℝ → ℝ → ℝ} (hf : Continuous (Function.uncurry f)) {a b c d : ℝ} (hab : a ≤ b)
    (hcd : c ≤ d) : ∫ w in Icc a b ×ˢ Icc c d, f w.1 w.2 = ∫ x in a..b, ∫ y in c..d, f x y := by
  have hIcc : ∀ {l r : ℝ} (g : ℝ → ℝ), l ≤ r → ∫ y in Icc l r, g y = ∫ y in l..r, g y := fun g hlr => by
    rw [intervalIntegral.integral_of_le hlr, integral_Icc_eq_integral_Ioc]
  rw [Measure.volume_eq_prod, setIntegral_prod _ (integrableOn_rect hf a b c d), hIcc _ hab]
  simp only [hIcc _ hcd]

lemma rectInt_split {f : ℝ → ℝ → ℝ} (hf : Continuous (Function.uncurry f)) (r : Rect) (sx : Bool) :
    rectInt f r = rectInt f (r.lo sx) + rectInt f (r.hi sx) := by
  have hc : ∀ c d : ℝ, Continuous fun x => ∫ y in c..d, f x y := fun c d =>
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hf c d
  cases sx
  · simp only [rectInt, Rect.lo, Rect.hi, Bool.cond_false]
    rw [← intervalIntegral.integral_add ((hc _ _).intervalIntegrable _ _) ((hc _ _).intervalIntegrable _ _)]
    refine intervalIntegral.integral_congr fun x _ => ?_
    exact (intervalIntegral.integral_add_adjacent_intervals ((hf.uncurry_left x).intervalIntegrable _ _)
      ((hf.uncurry_left x).intervalIntegrable _ _)).symm
  · simp only [rectInt, Rect.lo, Rect.hi, Bool.cond_true]
    exact (intervalIntegral.integral_add_adjacent_intervals ((hc _ _).intervalIntegrable _ _)
      ((hc _ _).intervalIntegrable _ _)).symm

/-- The tensor-product Gauss–Legendre cell, S enclosing the sum of f at the four nodes and A the x- and y-jets of f
over the cell. -/
theorem gl2Of_mem {f : ℝ → ℝ → ℝ} (hf : Continuous (Function.uncurry f)) {r : Rect} (hab : r.a ≤ r.b)
    (hcd : r.c ≤ r.d) {S : Ival} {A : J4 × J4}
    (hS : S.Mem ((f (nodeLo (pt r.a) (pt r.b)) (nodeLo (pt r.c) (pt r.d)) +
      f (nodeLo (pt r.a) (pt r.b)) (nodeHi (pt r.c) (pt r.d))) + (f (nodeHi (pt r.a) (pt r.b))
      (nodeLo (pt r.c) (pt r.d)) + f (nodeHi (pt r.a) (pt r.b)) (nodeHi (pt r.c) (pt r.d)))))
    (hA : Jet2Rel (spanAt r.a r.b) (spanAt r.c r.d) (fun w => f w.1 w.2) A) :
    (gl2Of (r.b - r.a) (r.d - r.c) S A).Mem (rectInt f r) := by
  have hG := Ival.two_pow_pos Window.Check.G
  have hx : (0 : ℝ) ≤ ((r.b - r.a : ℤ) : ℝ) := by exact_mod_cast sub_nonneg.mpr hab
  have hy : (0 : ℝ) ≤ ((r.d - r.c : ℤ) : ℝ) := by exact_mod_cast sub_nonneg.mpr hcd
  have hlr : pt r.a ≤ pt r.b := by linarith [width_eq r.a r.b, div_nonneg hx hG.le]
  have hcd' : pt r.c ≤ pt r.d := by linarith [width_eq r.c r.d, div_nonneg hy hG.le]
  have herr := gauss_legendre_rule₂ hlr hcd' (integrableOn_rect hf _ _ _ _)
    (fun y hy => (hA.1 y (mem_span.mpr hy)).deriv4Bound fun x hx => mem_span.mpr hx)
    (fun x hx => (hA.2 x (mem_span.mpr hx)).deriv4Bound fun y hy => mem_span.mpr hy)
  rw [setIntegral_rect hf hlr hcd'] at herr
  simp only [gaussLegendre, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at herr
  have hD : (0 : ℤ) < 4 * gridPow 2 := by
    rw [gridPow, Ival.pow2_eq]
    positivity
  have hD6 : (0 : ℤ) < 180 * gridPow 6 := by
    rw [gridPow, Ival.pow2_eq]
    positivity
  refine widen_mem (κ := (pt r.b - pt r.a) / 2 * ((pt r.d - pt r.c) / 2)) hS (by positivity) ?_ ?_ ?_
    (E := (pt r.b - pt r.a) * (pt r.d - pt r.c) * (24 * ((A.1.d4.mag : ℝ) / 2 ^ P) * (pt r.b - pt r.a) ^ 4 +
      24 * ((A.2.d4.mag : ℝ) / 2 ^ P) * (pt r.d - pt r.c) ^ 4) / 4320) ?_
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
  · refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right (Ival.le_cdiv _ _ hD6) (Ival.two_pow_pos P).le)
    unfold pt
    push_cast
    rw [gridPow_eq]
    ring
  · refine le_of_eq_of_le ?_ (herr.trans_eq (by ring))
    unfold rectInt nodeLo nodeHi
    ring_nf

/-- The flat rule on a cell, I enclosing f over it. -/
theorem flat2Of_mem {f : ℝ → ℝ → ℝ} (hf : Continuous (Function.uncurry f)) {r : Rect} (hab : r.a ≤ r.b)
    (hcd : r.c ≤ r.d) {I : Ival} (hI : ∀ x ∈ Icc (pt r.a) (pt r.b), ∀ y ∈ Icc (pt r.c) (pt r.d), I.Mem (f x y)) :
    (flat2Of (r.b - r.a) (r.d - r.c) I).Mem (rectInt f r) := by
  have hG := Ival.two_pow_pos Window.Check.G
  have hp := Ival.two_pow_pos P
  have hx : (0 : ℝ) ≤ ((r.b - r.a : ℤ) : ℝ) := by exact_mod_cast sub_nonneg.mpr hab
  have hy : (0 : ℝ) ≤ ((r.d - r.c : ℤ) : ℝ) := by exact_mod_cast sub_nonneg.mpr hcd
  have hlr : pt r.a ≤ pt r.b := by linarith [width_eq r.a r.b, div_nonneg hx hG.le]
  have hcd' : pt r.c ≤ pt r.d := by linarith [width_eq r.c r.d, div_nonneg hy hG.le]
  have hD : (0 : ℤ) < gridPow 2 := by
    rw [gridPow, Ival.pow2_eq]
    positivity
  have h := flat_rule₂ (v := ((I.lo : ℝ) / 2 ^ P + I.hi / 2 ^ P) / 2) (ρ := ((I.hi : ℝ) / 2 ^ P - I.lo / 2 ^ P) / 2)
    hlr hcd' (integrableOn_rect hf _ _ _ _) fun w hw => by
      obtain ⟨h1, h2⟩ := hI w.1 hw.1 w.2 hw.2
      rw [abs_le]
      constructor <;> linarith
  rw [setIntegral_rect hf hlr hcd', abs_le] at h
  have harea : 0 ≤ (pt r.b - pt r.a) * (pt r.d - pt r.c) := mul_nonneg (by linarith) (by linarith)
  have e : ∀ n : ℤ, (n : ℝ) / 2 ^ P * ((pt r.b - pt r.a) * (pt r.d - pt r.c)) =
      ((n * (r.b - r.a) * (r.d - r.c) : ℤ) : ℝ) / (gridPow 2 : ℤ) / 2 ^ P := fun n => by
    unfold pt
    push_cast
    rw [gridPow_eq]
    field_simp
  unfold rectInt
  constructor
  · refine (div_le_div_of_nonneg_right (Ival.ediv_le _ _ hD) hp.le).trans ?_
    rw [← e]
    nlinarith [h.1]
  · refine le_trans ?_ (div_le_div_of_nonneg_right (Ival.le_cdiv _ _ hD) hp.le)
    rw [← e]
    nlinarith [h.2]


/-! ### Lists -/

lemma forall₂_forall {α β γ : Type} {R : γ → α → β → Prop} {S : γ → Prop} :
    ∀ {as : List α} {bs : List β}, as.length = bs.length → (∀ y, S y → List.Forall₂ (R y) as bs) →
      List.Forall₂ (fun a b => ∀ y, S y → R y a b) as bs
  | [], [], _, _ => .nil
  | _ :: _, _ :: _, hl, h => .cons (fun y hy => (List.forall₂_cons.mp (h y hy)).1)
    (forall₂_forall (by simpa using hl) fun y hy => (List.forall₂_cons.mp (h y hy)).2)
  | [], _ :: _, hl, _ => absurd hl (by simp)
  | _ :: _, [], hl, _ => absurd hl (by simp)

lemma forall₂_imp {α β : Type} {R S : α → β → Prop} :
    ∀ {as : List α} {bs : List β}, List.Forall₂ R as bs → (∀ a ∈ as, ∀ b, R a b → S a b) → List.Forall₂ S as bs
  | _, _, .nil, _ => .nil
  | _, _, .cons h t, H => .cons (H _ List.mem_cons_self _ h) (forall₂_imp t fun a ha => H a (List.mem_cons_of_mem _ ha))

/-- Interval evaluation over X encloses each output slot at every x in X. -/
lemma ival_forall₂ {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {p : List Instr} {ks : List ℕ} {Is : List Ival}
    (hρ : InBox box ρ) (h : (ivalOps box X).outs p ks = some Is) :
    List.Forall₂ (fun k (I : Ival) => ∀ x, X.Mem x → I.Mem (denote p k ρ x)) ks Is := by
  obtain ⟨F, rfl, hF⟩ := ival_mem hρ h
  exact forall₂_map_same.mpr hF

/-! ### Chunks over [0, 8] -/

lemma pt_nat (a : ℕ) : pt a = (a : ℝ) / 2 ^ Window.Check.G := by
  simp [pt]

/-- The cell enclosures of the output slots contain their integrals over the cell. -/
theorem cell4Bound_mem {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ} (hρ : InBox box ρ)
    (hc : ∀ k ∈ ks, Continuous (denote p k ρ)) {flat : Bool} {a b : ℕ} {Is : List Ival}
    (h : cell4Bound box p ks flat a b = some Is) :
    List.Forall₂ (fun k (I : Ival) => I.Mem (∫ x in pt a..pt b, denote p k ρ x)) ks Is := by
  unfold cell4Bound at h
  split_ifs at h with hab
  cases flat with
  | true =>
    obtain ⟨Js, hJs, rfl⟩ := Option.map_eq_some_iff.mp h
    refine List.forall₂_map_right_iff.mpr (forall₂_imp (ival_forall₂ hρ hJs) fun k hk I hI => ?_)
    rw [pt_nat, pt_nat]
    exact flatOf_mem (hc k hk) hab fun x hx => hI x (mem_span.mpr (by simpa [pt_nat] using hx))
  | false =>
    obtain ⟨V1, hV1, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨V2, hV2, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨As, hAs, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨H, rfl, hH⟩ := jet4_mem hρ hAs
    refine forall₂_zipWith (fun k hk S A hS hA => glOf_mem (by omega) hS hA)
      (forall₂_zipWith (fun k _ V W hV hW => Ival.memAt_add (hV _ (mem_glLo a b)) (hW _ (mem_glHi a b)))
        (ival_forall₂ hρ hV1) (ival_forall₂ hρ hV2)) (forall₂_map_same.mpr hH)


/-- A chunk sum contains the integrals over the chunk. -/
theorem chunk4Sum_mem {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ} (hρ : InBox box ρ)
    (hc : ∀ k ∈ ks, Continuous (denote p k ρ)) {flat : Bool} :
    ∀ (pts : List ℕ) (a : ℕ) {Is : List Ival}, chunk4Sum box p ks flat a pts = some Is →
      List.Forall₂ (fun k (I : Ival) => I.Mem (∫ x in pt a..pt (lastPt a pts), denote p k ρ x)) ks Is
  | [], a, Is, h => by
    obtain rfl := (Option.some_inj.mp h).symm
    exact forall₂_map_same.mpr fun k _ => by simpa [lastPt] using Ival.mem_zero
  | b :: pts, a, Is, h => by
    obtain ⟨J, hJ, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp h
    refine forall₂_zipWith (fun k hk I J hI hJ => ?_) (cell4Bound_mem hρ hc hJ) (chunk4Sum_mem hρ hc pts b hK)
    rw [lastPt, ← intervalIntegral.integral_add_adjacent_intervals ((hc k hk).intervalIntegrable _ _)
      ((hc k hk).intervalIntegrable _ _)]
    exact Ival.memAt_add hI hJ

/-- Contiguous chunks whose claims enclose their integrals: the claims sum to enclosures of the integrals from a
to 8. -/
theorem chainSum_mem {ks : List ℕ} {f : ℕ → ℝ → ℝ} (hc : ∀ k ∈ ks, Continuous (f k)) :
    ∀ (cs : List Chunk) (a : ℕ) {Is : List Ival}, chainSum ks a cs = some Is →
      (∀ c ∈ cs, List.Forall₂ (fun k (J : Ival) => J.Mem (∫ x in pt c.start..pt (lastPt c.start c.pts), f k x))
        ks c.claim) →
      List.Forall₂ (fun k (I : Ival) => I.Mem (∫ x in pt a..8, f k x)) ks Is
  | [], a, Is, h, _ => by
    simp only [chainSum] at h
    split_ifs at h with ha
    obtain rfl := (Option.some_inj.mp h).symm
    have h8 : pt a = 8 := by
      rw [pt_nat, ha]
      norm_num [Window.Check.G]
    refine forall₂_map_same.mpr fun k _ => ?_
    rw [h8, intervalIntegral.integral_same]
    exact Ival.mem_zero
  | c :: cs, a, Is, h, hcs => by
    simp only [chainSum] at h
    split_ifs at h with ha
    obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp h
    have hrest := chainSum_mem hc cs _ hK fun c' hc' => hcs c' (List.mem_cons_of_mem _ hc')
    rw [← ha]
    refine forall₂_zipWith (fun k hk I J hI hJ => ?_) (hcs c List.mem_cons_self) hrest
    rw [← intervalIntegral.integral_add_adjacent_intervals ((hc k hk).intervalIntegrable _ _)
      ((hc k hk).intervalIntegrable _ _)]
    exact Ival.memAt_add hI hJ

/-- The Gaussian expectation from an enclosure of twice the half-domain integral and the tail 2^−32. -/
lemma mem_gauss2 {I : Ival} {v E : ℝ} (hI : I.Mem v) (hE : |E - 2 * v| ≤ 2 ^ (-32 : ℤ)) : (gauss2 I).Mem E := by
  have h32 : (Ival.pow2 (P - 32) : ℝ) / 2 ^ P = 2 ^ (-32 : ℤ) := by
    simp only [Ival.pow2_eq, P]
    norm_num
  obtain ⟨h1, h2⟩ := abs_le.mp hE
  constructor
  · simp only [gauss2, Int.cast_sub, Int.cast_mul, sub_div, h32]
    have := hI.1
    push_cast
    rw [mul_div_assoc]
    generalize (2 : ℝ) ^ (-32 : ℤ) = c at h1 ⊢
    generalize (I.lo : ℝ) / 2 ^ P = l at this ⊢
    linarith
  · simp only [gauss2, Int.cast_add, Int.cast_mul, add_div, h32]
    have := hI.2
    push_cast
    rw [mul_div_assoc]
    generalize (2 : ℝ) ^ (-32 : ℤ) = c at h2 ⊢
    generalize (I.hi : ℝ) / 2 ^ P = u at this ⊢
    linarith

/-! ### The main part's parameters -/

lemma Split.box_mem {sp : Split} {box B : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) (h : sp.box box = some B) :
    List.Forall₂ (fun I x => Ival.Mem I x) B (sp.preOuts.map fun k => denote sp.pre k ρ 0) := by
  obtain ⟨F, rfl, hF⟩ := ival_mem hρ h
  rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff, List.forall₂_same]
  exact fun k hk => hF k hk 0 Ival.mem_zero

lemma Split.inBox {sp : Split} {box B : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) (h : sp.box box = some B) :
    InBox B (sp.args ρ []) := by
  simpa [Split.args] using inBox_params (sp.box_mem hρ h)


lemma continuous_gaussianPDF : Continuous (gaussianPDFReal 0 1) := by
  unfold gaussianPDFReal
  fun_prop

/-! ### The channels -/

/-- A certified channel over [0, 8] encloses the Gaussian expectations of the integrands it computes. -/
theorem channelSound : ChannelSound := by
  intro sp box ch hok ρ hρ gs hg hden
  obtain ⟨hchain, hchunks⟩ := hok
  have hcont : ∀ k ∈ sp.outs, Continuous (denote sp.main k (sp.args ρ [])) := fun k hk => by
    obtain ⟨g, hgm, hkg⟩ := forall₂_exists hden k hk
    rw [show denote sp.main k (sp.args ρ []) = fun x => g x * gaussianPDFReal 0 1 x from funext hkg]
    exact (hg g hgm).1.mul continuous_gaussianPDF
  have hclaims : ∀ c ∈ ch.chunks, List.Forall₂ (fun k (J : Ival) =>
      J.Mem (∫ x in pt c.start..pt (lastPt c.start c.pts), denote sp.main k (sp.args ρ []) x)) sp.outs c.claim :=
    fun c hc => by
      have h := hchunks c hc
      cases hB : sp.box box with
      | none => simp [chunkOk1, hB] at h
      | some B =>
        cases hI : chunk4Sum B sp.main sp.outs c.flat c.start c.pts with
        | none => simp [chunkOk1, hB, hI] at h
        | some I =>
          simp only [chunkOk1, hB, hI] at h
          exact boxSub_forall₂ (chunk4Sum_mem (sp.inBox hρ hB) hcont c.pts c.start hI) h
  unfold Channel.chain4Ok at hchain
  split at hchain
  case h_2 => exact absurd hchain (by decide)
  rename_i I hI
  refine boxSub_forall₂ (f := fun g : ℝ → ℝ => ∫ x, g x ∂γ) (List.forall₂_map_right_iff.mpr (forall₂_comb
    (fun k g hgm J hkg hJ => ?_) hden (chainSum_mem hcont ch.chunks 0 hI hclaims))) hchain
  rw [show denote sp.main k (sp.args ρ []) = fun x => g x * gaussianPDFReal 0 1 x from funext hkg] at hJ
  refine mem_gauss2 (by simpa [pt] using hJ) ((gaussian_tail_poly (hg g hgm).1 (hg g hgm).2.1 (hg g hgm).2.2
    (by norm_num)).trans tail_poly_eight_le)

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
