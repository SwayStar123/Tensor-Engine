/- A tape's coordinate map (`Core/Tape.lean`'s `Term`) over ℝ, as `Ops` computes it, and its regularity:
   every map is Borel with polynomial growth near the limit moments, continuous wherever no relu VJP reads 0
   (`Term.Kinked`). So a row map is `LocalRegAt` at the limit wherever the limit law puts no mass on a kink, as the
   master theorem's class 𝒜 asks (`Programs/Resampling/Spec.lean`). -/
import TensorEngine.Core.Tape
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.Programs.Resampling.Spec

open MeasureTheory

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs.GenX.ParamControlled

def Kernel.fn : Kernel → ℝ → ℝ
  | .relu => Ops.relu
  | .tanh => Ops.tanhAct
  | .silu => Ops.silu

def Kernel.vjp : Kernel → ℝ → ℝ → ℝ
  | .relu => Ops.reluVjp
  | .tanh => Ops.tanhVjp
  | .silu => Ops.siluVjp

def ScalarMap.fn : ScalarMap → ℝ → ℝ
  | .rsqrt ε _ => fun x => 1 / Real.sqrt (max x 0 + (ε : ℝ))

theorem ScalarMap.fn_continuous (f : ScalarMap) : Continuous f.fn := by
  obtain ⟨ε, h⟩ := f
  have hε : (0 : ℝ) < ε := by exact_mod_cast h
  refine continuous_const.div (Real.continuous_sqrt.comp (continuous_id.max continuous_const |>.add continuous_const))
    fun x => (Real.sqrt_pos.2 ?_).ne'
  have := le_max_right x 0
  show 0 < max x 0 + (ε : ℝ)
  linarith

theorem ScalarMap.fn_abs (f : ScalarMap) : ∃ C, ∀ x, |f.fn x| ≤ C := by
  obtain ⟨ε, h⟩ := f
  have hε : (0 : ℝ) < ε := by exact_mod_cast h
  refine ⟨1 / Real.sqrt ε, fun x => ?_⟩
  have h1 : 0 < Real.sqrt ε := Real.sqrt_pos.2 hε
  have h2 : Real.sqrt ε ≤ Real.sqrt (max x 0 + ε) := Real.sqrt_le_sqrt (by linarith [le_max_right x 0])
  show |1 / Real.sqrt (max x 0 + ε)| ≤ _
  rw [abs_of_nonneg (by positivity)]
  exact one_div_le_one_div_of_le h1 h2

theorem Kernel.fn_continuous (k : Kernel) : Continuous k.fn := by
  cases k
  · exact continuous_id.max continuous_const
  · exact ActLower.continuous_tanh
  · exact (continuous_id.mul _root_.continuous_sigmoid).congr fun x => (Ops.silu_real x).symm

theorem Kernel.fn_abs (k : Kernel) (x : ℝ) : |k.fn x| ≤ 1 + |x| := by
  have hx := abs_nonneg x
  cases k
  · simp only [Kernel.fn, Ops.relu_real]
    rw [abs_le]
    constructor <;> cases abs_cases x <;> simp [max_def] <;> split_ifs <;> linarith [neg_abs_le x, le_abs_self x]
  · simp only [Kernel.fn, Ops.tanhAct_real]
    linarith [Real.abs_tanh_lt_one x]
  · simp only [Kernel.fn, Ops.silu_real]
    rw [abs_mul, abs_of_pos (Real.sigmoid_pos x)]
    nlinarith [Real.sigmoid_lt_one x, Real.sigmoid_pos x]

theorem Kernel.fn_one_ne (k : Kernel) : k.fn 1 ≠ 0 := by
  cases k
  · simp [Kernel.fn]
  · simp only [Kernel.fn, Ops.tanhAct_real]
    rw [Real.tanh_eq_sinh_div_cosh]
    exact (div_pos (Real.sinh_pos_iff.2 one_pos) (Real.cosh_pos 1)).ne'
  · simp only [Kernel.fn, Ops.silu_real]
    exact mul_ne_zero one_ne_zero (Real.sigmoid_pos 1).ne'

theorem Kernel.vjp_abs (k : Kernel) (dy x : ℝ) : |k.vjp dy x| ≤ |dy| * (1 + |x|) := by
  have hd := abs_nonneg dy
  have hx := abs_nonneg x
  have hle : |dy| ≤ |dy| * (1 + |x|) := by nlinarith [mul_nonneg hd hx]
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp_real]
    split_ifs
    · exact hle
    · simpa using mul_nonneg hd (by linarith)
  · simp only [Kernel.vjp, Ops.tanhVjp_real]
    rw [abs_mul]
    have h1 : |1 - Real.tanh x * Real.tanh x| ≤ 1 := by
      have := Real.tanh_sq_lt_one x
      rw [abs_le]
      constructor <;> nlinarith [mul_self_nonneg (Real.tanh x)]
    nlinarith [abs_nonneg (1 - Real.tanh x * Real.tanh x)]
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    have h0 := Real.sigmoid_pos x
    have h1 := Real.sigmoid_lt_one x
    rw [abs_mul, abs_mul, abs_of_pos h0]
    have h2 : |1 + x * (1 - Real.sigmoid x)| ≤ 1 + |x| := by
      calc |1 + x * (1 - Real.sigmoid x)| ≤ |1| + |x * (1 - Real.sigmoid x)| := abs_add_le _ _
        _ ≤ 1 + |x| := by
          rw [abs_mul, abs_of_pos (by linarith : 0 < 1 - Real.sigmoid x), abs_one]
          nlinarith [abs_nonneg x]
    nlinarith [mul_nonneg hd (abs_nonneg (1 + x * (1 - Real.sigmoid x))), mul_nonneg hd hx]

theorem Kernel.vjp_measurable (k : Kernel) : Measurable (fun q : ℝ × ℝ => k.vjp q.1 q.2) := by
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp_real]
    exact Measurable.ite (measurableSet_lt measurable_const measurable_snd) measurable_fst measurable_const
  · simp only [Kernel.vjp, Ops.tanhVjp_real]
    have : Measurable fun q : ℝ × ℝ => Real.tanh q.2 := ActLower.continuous_tanh.measurable.comp measurable_snd
    fun_prop
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    have : Measurable fun q : ℝ × ℝ => Real.sigmoid q.2 := _root_.continuous_sigmoid.measurable.comp measurable_snd
    fun_prop

theorem Kernel.vjp_continuousAt (k : Kernel) (dy x : ℝ) (h : k = .relu → x ≠ 0) :
    ContinuousAt (fun q : ℝ × ℝ => k.vjp q.1 q.2) (dy, x) := by
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp_real]
    rcases lt_or_gt_of_ne (h rfl) with hx | hx
    · refine (continuousAt_const (y := (0 : ℝ))).congr ?_
      filter_upwards [continuousAt_snd.eventually (eventually_lt_nhds hx)] with q hq
      simp [not_lt.mpr hq.le]
    · refine continuousAt_fst.congr ?_
      filter_upwards [continuousAt_snd.eventually (eventually_gt_nhds hx)] with q hq
      simp [hq]
  · simp only [Kernel.vjp, Ops.tanhVjp_real]
    have : Continuous fun q : ℝ × ℝ => Real.tanh q.2 := ActLower.continuous_tanh.comp continuous_snd
    fun_prop
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    have : Continuous fun q : ℝ × ℝ => Real.sigmoid q.2 := _root_.continuous_sigmoid.comp continuous_snd
    fun_prop

section Growth

variable {P : Type*} [NormedAddCommGroup P] {k : ℕ}

/-- `F` has polynomial growth in the row, uniformly for parameters near `p₀`. -/
def Growth (F : P → (Fin k → ℝ) → ℝ) (p₀ : P) : Prop :=
  ∃ δ > 0, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - p₀‖ ≤ δ → |F m u| ≤ C * (1 + ‖u‖) ^ q

theorem Growth.of_le {F H : P → (Fin k → ℝ) → ℝ} {p₀ : P} (hF : Growth F p₀) (h : ∀ m u, |H m u| ≤ |F m u|) :
    Growth H p₀ := by
  obtain ⟨δ, hδ, C, q, hC, hb⟩ := hF
  exact ⟨δ, hδ, C, q, hC, fun m u hm => (h m u).trans (hb m u hm)⟩

theorem Growth.const (c : ℝ) (p₀ : P) : Growth (fun (_ : P) (_ : Fin k → ℝ) => c) p₀ :=
  ⟨1, one_pos, |c|, 0, abs_nonneg c, fun _ _ _ => by simp⟩

theorem Growth.abs {F : P → (Fin k → ℝ) → ℝ} {p₀ : P} (hF : Growth F p₀) : Growth (fun m u => |F m u|) p₀ :=
  hF.of_le fun _ _ => (abs_abs _).le

theorem Growth.add {F G : P → (Fin k → ℝ) → ℝ} {p₀ : P} (hF : Growth F p₀) (hG : Growth G p₀) :
    Growth (fun m u => F m u + G m u) p₀ := by
  obtain ⟨δ₁, h₁, C₁, q₁, hC₁, hb₁⟩ := hF
  obtain ⟨δ₂, h₂, C₂, q₂, hC₂, hb₂⟩ := hG
  refine ⟨min δ₁ δ₂, lt_min h₁ h₂, C₁ + C₂, q₁ + q₂, add_nonneg hC₁ hC₂, fun m u hm => ?_⟩
  have hw : 1 ≤ 1 + ‖u‖ := by linarith [norm_nonneg u]
  have e₁ := hb₁ m u (hm.trans (min_le_left _ _))
  have e₂ := hb₂ m u (hm.trans (min_le_right _ _))
  have p₁ : (1 + ‖u‖) ^ q₁ ≤ (1 + ‖u‖) ^ (q₁ + q₂) := pow_le_pow_right₀ hw (by omega)
  have p₂ : (1 + ‖u‖) ^ q₂ ≤ (1 + ‖u‖) ^ (q₁ + q₂) := pow_le_pow_right₀ hw (by omega)
  calc |F m u + G m u| ≤ |F m u| + |G m u| := abs_add_le _ _
    _ ≤ C₁ * (1 + ‖u‖) ^ q₁ + C₂ * (1 + ‖u‖) ^ q₂ := add_le_add e₁ e₂
    _ ≤ (C₁ + C₂) * (1 + ‖u‖) ^ (q₁ + q₂) := by nlinarith [mul_le_mul_of_nonneg_left p₁ hC₁, mul_le_mul_of_nonneg_left p₂ hC₂]

theorem Growth.mul {F G : P → (Fin k → ℝ) → ℝ} {p₀ : P} (hF : Growth F p₀) (hG : Growth G p₀) :
    Growth (fun m u => F m u * G m u) p₀ := by
  obtain ⟨δ₁, h₁, C₁, q₁, hC₁, hb₁⟩ := hF
  obtain ⟨δ₂, h₂, C₂, q₂, hC₂, hb₂⟩ := hG
  refine ⟨min δ₁ δ₂, lt_min h₁ h₂, C₁ * C₂, q₁ + q₂, mul_nonneg hC₁ hC₂, fun m u hm => ?_⟩
  rw [abs_mul, pow_add, mul_mul_mul_comm]
  exact mul_le_mul (hb₁ m u (hm.trans (min_le_left _ _))) (hb₂ m u (hm.trans (min_le_right _ _)))
    (abs_nonneg _) (mul_nonneg hC₁ (by positivity))

theorem Growth.sum {ι : Type*} (s : Finset ι) {F : ι → P → (Fin k → ℝ) → ℝ} {p₀ : P} (h : ∀ i ∈ s, Growth (F i) p₀) :
    Growth (fun m u => ∑ i ∈ s, F i m u) p₀ := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using Growth.const (k := k) 0 p₀
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (h a (Finset.mem_insert_self a s)).add (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

end Growth

/-- A fixed input at one example and position, conditioned on before sampling the program.
    The input layer's effective base constant includes its Euclidean norm. -/
structure Feature where
  dim : ℕ
  value : ℕ → ℝ
  nonzero : ∑ j ∈ Finset.range dim, value j ^ 2 ≠ 0

/-- What a program leaves free: base constants κ, learning-rate constants η, the readout's width and ℓ', the loss
    gradient at the readout. -/
structure Model where
  κ : ℕ → ℝ
  η : ℕ → ℝ
  dOut : ℕ
  loss : (Fin dOut → ℝ) → Fin dOut → ℝ
  feature : String → Feature := fun _ => ⟨1, fun _ => 1, by simp⟩
  /-- Free coordinates of the table perpendicular to the input, in effective-scale units. -/
  table : String → ℕ → ℕ → ℝ := fun _ _ _ => 0

/-- Coordinate `i` of `u`, `0` outside. -/
def coord {k : ℕ} (u : Fin k → ℝ) (i : ℕ) : ℝ := if h : i < k then u ⟨i, h⟩ else 0

variable (μ : Model)

/-- `e` at readout coordinate `r`, from its stages' rows `u` and moments `m`. -/
def Term.eval (u m : ℕ → ℝ) (r : ℕ) : Term → ℝ
  | .row a => u a
  | .rowR a => u (a + r)
  | .mom b => m b
  | .momR b => m (b + r)
  | .c p => μ.κ p
  | .lr p => μ.η p
  | .act k e => k.fn (e.eval u m r)
  | .vjp k dy x => k.vjp (dy.eval u m r) (x.eval u m r)
  | .add a b => a.eval u m r + b.eval u m r
  | .mul a b => a.eval u m r * b.eval u m r
  | .neg a => -a.eval u m r
  | .lit q => (q : ℝ)
  | .smap f e => f.fn (e.eval u m r)
  | .sum e => ∑ r' : Fin μ.dOut, e.eval u m r'
  | .loss y => if h : r < μ.dOut then μ.loss (fun r' => y.eval (fun _ => 0) m r') ⟨r, h⟩ else 0

/-- `e` reads a relu VJP at 0, its one discontinuity. -/
def Term.Kinked (u m : ℕ → ℝ) (r : ℕ) : Term → Prop
  | .act _ e | .neg e | .smap _ e => e.Kinked u m r
  | .vjp k dy x => dy.Kinked u m r ∨ x.Kinked u m r ∨ (k = .relu ∧ x.eval μ u m r = 0)
  | .add a b | .mul a b => a.Kinked u m r ∨ b.Kinked u m r
  | .sum e => ∃ r' : Fin μ.dOut, e.Kinked u m r'
  | .loss y => ∃ r' : Fin μ.dOut, y.Kinked (fun _ => 0) m r'
  | _ => False

theorem continuous_coord {k : ℕ} (i : ℕ) : Continuous fun u : Fin k → ℝ => coord u i := by
  unfold coord
  split_ifs
  · exact continuous_apply _
  · exact continuous_const

theorem abs_coord_le {k : ℕ} (u : Fin k → ℝ) (i : ℕ) : |coord u i| ≤ ‖u‖ := by
  unfold coord
  split_ifs with h
  · simpa [Real.norm_eq_abs] using norm_le_pi_norm u ⟨i, h⟩
  · simp

theorem coord_zero {k : ℕ} : coord (0 : Fin k → ℝ) = fun _ => 0 := by
  funext i
  unfold coord
  split_ifs <;> rfl

theorem localRegAt_const {a k : ℕ} (c : ℝ) (p₀ : Fin a → ℝ) (z : (Fin k → ℝ) → Fin k → ℝ) :
    LocalRegAt (fun (_ : Fin a → ℝ) (_ : Fin k → ℝ) => c) p₀ z :=
  ⟨measurable_const, ae_of_all _ fun _ => continuousAt_const, Growth.const c p₀⟩

variable {a k : ℕ}

theorem growth_row (i : ℕ) (p₀ : Fin a → ℝ) : Growth (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => coord u i) p₀ :=
  ⟨1, one_pos, 1, 1, zero_le_one, fun _ u _ => by
    simpa using (abs_coord_le u i).trans (by linarith [norm_nonneg u])⟩

theorem growth_mom (i : ℕ) (p₀ : Fin a → ℝ) : Growth (fun (m : Fin a → ℝ) (_ : Fin k → ℝ) => coord m i) p₀ := by
  refine ⟨1, one_pos, ‖p₀‖ + 1, 0, by positivity, fun m _ hm => ?_⟩
  have := norm_le_norm_add_norm_sub' m p₀
  simpa using (abs_coord_le m i).trans (by linarith)

/-- A term is Borel with polynomial row growth near `p₀`, and continuous wherever it reads no kink. -/
theorem Term.regular (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (p₀ : Fin a → ℝ) (e : Term) (r : ℕ) :
    Measurable (Function.uncurry fun (m : Fin a → ℝ) (u : Fin k → ℝ) => e.eval μ (coord u) (coord m) r) ∧
    Growth (fun (m : Fin a → ℝ) (u : Fin k → ℝ) => e.eval μ (coord u) (coord m) r) p₀ ∧
    ∀ m u, ¬ e.Kinked μ (coord u) (coord m) r →
      ContinuousAt (Function.uncurry fun (m : Fin a → ℝ) (u : Fin k → ℝ) => e.eval μ (coord u) (coord m) r) (m, u) := by
  induction e generalizing r with
  | row i =>
    have hc := (continuous_coord (k := k) i).comp (continuous_snd (X := Fin a → ℝ))
    exact ⟨hc.measurable, growth_row _ p₀, fun _ _ _ => hc.continuousAt⟩
  | rowR i =>
    have hc := (continuous_coord (k := k) (i + r)).comp (continuous_snd (X := Fin a → ℝ))
    exact ⟨hc.measurable, growth_row _ p₀, fun _ _ _ => hc.continuousAt⟩
  | mom i =>
    have hc := (continuous_coord (k := a) i).comp (continuous_fst (Y := Fin k → ℝ))
    exact ⟨hc.measurable, growth_mom _ p₀, fun _ _ _ => hc.continuousAt⟩
  | momR i =>
    have hc := (continuous_coord (k := a) (i + r)).comp (continuous_fst (Y := Fin k → ℝ))
    exact ⟨hc.measurable, growth_mom _ p₀, fun _ _ _ => hc.continuousAt⟩
  | c q | lr q => exact ⟨measurable_const, Growth.const _ _, fun _ _ _ => continuousAt_const⟩
  | lit q => exact ⟨measurable_const, Growth.const _ _, fun _ _ _ => continuousAt_const⟩
  | smap f e ih =>
    obtain ⟨h1, h2, h3⟩ := ih r
    obtain ⟨C, hC⟩ := f.fn_abs
    exact ⟨f.fn_continuous.measurable.comp h1, (Growth.const C p₀).of_le fun m u => (hC _).trans (le_abs_self C),
      fun m u hk => f.fn_continuous.continuousAt.comp (h3 m u hk)⟩
  | act f e ih =>
    obtain ⟨h1, h2, h3⟩ := ih r
    refine ⟨f.fn_continuous.measurable.comp h1, ?_, fun m u hk => f.fn_continuous.continuousAt.comp (h3 m u hk)⟩
    exact ((Growth.const 1 p₀).add h2.abs).of_le fun m u => (f.fn_abs _).trans (le_abs_self _)
  | vjp f dy x ihd ihx =>
    obtain ⟨d1, d2, d3⟩ := ihd r
    obtain ⟨x1, x2, x3⟩ := ihx r
    refine ⟨f.vjp_measurable.comp (d1.prodMk x1), ?_, fun m u hk => ?_⟩
    · exact (d2.mul ((Growth.const 1 p₀).add x2.abs)).of_le fun m u =>
        (f.vjp_abs _ _).trans (by rw [abs_mul, abs_of_nonneg (by positivity : (0:ℝ) ≤ 1 + |_|)])
    · simp only [Term.Kinked, not_or, not_and] at hk
      exact (f.vjp_continuousAt _ _ hk.2.2).comp_of_eq ((d3 m u hk.1).prodMk (x3 m u hk.2.1)) rfl
  | add x y ihx ihy =>
    obtain ⟨x1, x2, x3⟩ := ihx r
    obtain ⟨y1, y2, y3⟩ := ihy r
    refine ⟨x1.add y1, x2.add y2, fun m u hk => ?_⟩
    simp only [Term.Kinked, not_or] at hk
    exact (x3 m u hk.1).add (y3 m u hk.2)
  | mul x y ihx ihy =>
    obtain ⟨x1, x2, x3⟩ := ihx r
    obtain ⟨y1, y2, y3⟩ := ihy r
    refine ⟨x1.mul y1, x2.mul y2, fun m u hk => ?_⟩
    simp only [Term.Kinked, not_or] at hk
    exact (x3 m u hk.1).mul (y3 m u hk.2)
  | neg x ih =>
    obtain ⟨x1, x2, x3⟩ := ih r
    exact ⟨x1.neg, x2.abs.of_le fun m u => by simp [Term.eval], fun m u hk => (x3 m u hk).neg⟩
  | sum e ih =>
    have hs : (Function.uncurry fun (m : Fin a → ℝ) (u : Fin k → ℝ) => (Term.sum e).eval μ (coord u) (coord m) r) =
        fun q => ∑ r' : Fin μ.dOut, Function.uncurry (fun (m : Fin a → ℝ) (u : Fin k → ℝ) =>
          e.eval μ (coord u) (coord m) r') q := rfl
    refine ⟨?_, Growth.sum _ fun r' _ => (ih r').2.1, fun m u hk => ?_⟩
    · rw [hs]
      exact Finset.measurable_sum _ fun r' _ => (ih r').1
    · simp only [Term.Kinked, not_exists] at hk
      rw [hs]
      exact tendsto_finset_sum _ fun r' _ => (ih r').2.2 m u (hk r')
  | loss y ih =>
    simp only [Term.eval, Term.Kinked]
    split_ifs with hr
    swap
    · exact ⟨measurable_const, Growth.const _ _, fun _ _ _ => continuousAt_const⟩
    let Y (r' : Fin μ.dOut) := Function.uncurry fun (m : Fin a → ℝ) (u : Fin k → ℝ) => y.eval μ (coord u) (coord m) r'
    have hz : Continuous fun q : (Fin a → ℝ) × (Fin k → ℝ) => (q.1, (0 : Fin k → ℝ)) :=
      continuous_fst.prodMk continuous_const
    have hv : (fun q : (Fin a → ℝ) × (Fin k → ℝ) => fun r' : Fin μ.dOut => y.eval μ (fun _ => 0) (coord q.1) r') =
        fun q r' => Y r' (q.1, 0) := by
      funext q r'
      simp [Y, coord_zero]
    have hm : Measurable fun q : (Fin a → ℝ) × (Fin k → ℝ) =>
        fun r' : Fin μ.dOut => y.eval μ (fun _ => 0) (coord q.1) r' := by
      rw [hv]
      exact measurable_pi_iff.2 fun (r' : Fin μ.dOut) => (ih r').1.comp hz.measurable
    refine ⟨(measurable_pi_apply _).comp (hℓ.measurable.comp hm), ?_, fun m u hk => ?_⟩
    · obtain ⟨δ, hδ, C, q, hC, hb⟩ := Growth.sum Finset.univ fun (r' : Fin μ.dOut) _ => (ih r').2.1.abs
      have hball : ∀ m : Fin a → ℝ, ‖m - p₀‖ ≤ δ →
          (fun r' : Fin μ.dOut => y.eval μ (fun _ => 0) (coord m) r') ∈ Metric.closedBall 0 C := by
        intro m hm
        rw [mem_closedBall_zero_iff]
        refine (pi_norm_le_iff_of_nonneg hC).2 fun r' => ?_
        have h0 := hb m 0 hm
        simp only [norm_zero, add_zero, one_pow, mul_one, coord_zero] at h0
        rw [Real.norm_eq_abs]
        exact (Finset.single_le_sum (f := fun r'' : Fin μ.dOut => |y.eval μ (fun _ => 0) (coord m) r''|)
          (fun _ _ => abs_nonneg _) (Finset.mem_univ r')).trans ((le_abs_self _).trans h0)
      obtain ⟨B, hB⟩ := (isCompact_closedBall (0 : Fin μ.dOut → ℝ) C).exists_bound_of_continuousOn
        hℓ.continuousOn
      refine ⟨δ, hδ, B, 0, (norm_nonneg _).trans (hB 0 (Metric.mem_closedBall_self hC)), fun m u hm => ?_⟩
      rw [pow_zero, mul_one]
      exact (norm_le_pi_norm _ _).trans (hB _ (hball m hm))
    · simp only [not_exists] at hk
      refine ((continuous_apply _).comp hℓ).continuousAt.comp (continuousAt_pi.2 fun r' => ?_)
      have h := ((ih r').2.2 m 0 (by simpa [coord_zero] using hk r')).comp (x := (m, u)) hz.continuousAt
      simpa [Function.comp_def, Function.uncurry, coord_zero] using h

/-- A term is `LocalRegAt` at `(p₀, z)` when, for almost every `ξ`, it reads no kink at `(p₀, z ξ)`. -/
theorem Term.localRegAt (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (e : Term) (r : ℕ) (p₀ : Fin a → ℝ)
    {z : (Fin k → ℝ) → Fin k → ℝ}
    (hz : ∀ᵐ ξ ∂(TensorEngine.Programs.stdPi k), ¬ e.Kinked μ (coord (z ξ)) (coord p₀) r) :
    LocalRegAt (fun m u => e.eval μ (coord u) (coord m) r) p₀ z := by
  obtain ⟨hm, hg, hc⟩ := e.regular μ hℓ p₀ r
  exact ⟨hm, by filter_upwards [hz] with ξ hξ using hc p₀ (z ξ) hξ, hg⟩

theorem Kernel.vjp_mul (k : Kernel) (dy x : ℝ) : k.vjp dy x = dy * k.vjp 1 x := by
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp_real]
    split_ifs <;> simp
  · simp only [Kernel.vjp, Ops.tanhVjp_real]
    ring
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    ring

/-- Each VJP's derivative factor is nonzero on an open set holding 1. -/
theorem Kernel.gate_open (k : Kernel) : ∃ U : Set ℝ, IsOpen U ∧ (1 : ℝ) ∈ U ∧ ∀ x ∈ U, k.vjp 1 x ≠ 0 := by
  cases k
  · refine ⟨Set.Ioi 0, isOpen_Ioi, by simp, fun x hx => ?_⟩
    simp only [Kernel.vjp, Ops.reluVjp_real]
    rw [ite_eq_left_iff.2 (fun h => absurd (show 0 < x from hx) h)]
    exact one_ne_zero
  · refine ⟨Set.univ, isOpen_univ, trivial, fun x _ => ?_⟩
    simp only [Kernel.vjp, Ops.tanhVjp_real]
    have := Real.tanh_sq_lt_one x
    nlinarith
  · have hc : Continuous fun x : ℝ => (Kernel.silu).vjp 1 x := by
      simp only [Kernel.vjp, Ops.siluVjp_real]
      exact (((continuous_const.mul _root_.continuous_sigmoid).mul
        (continuous_const.add (continuous_id.mul (continuous_const.sub _root_.continuous_sigmoid)))))
    refine ⟨{x | (Kernel.silu).vjp 1 x ≠ 0}, isOpen_ne_fun hc continuous_const, ?_, fun x hx => hx⟩
    simp only [Kernel.vjp, Ops.siluVjp_real, Set.mem_ofPred_eq]
    have h0 := Real.sigmoid_pos 1
    have h1 := Real.sigmoid_lt_one 1
    have : 0 < 1 * Real.sigmoid 1 * (1 + 1 * (1 - Real.sigmoid 1)) := by nlinarith
    exact this.ne'

end TensorEngine.Core.Netsor
