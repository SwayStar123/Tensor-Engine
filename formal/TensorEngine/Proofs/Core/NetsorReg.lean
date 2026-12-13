/- A compiled row's coordinate map (`Core/Netsor.lean`'s `Expr`) over ℝ, as `Ops` computes it, and its regularity:
   every map is Borel with polynomial growth near the limit moments, continuous wherever no relu VJP reads 0
   (`Expr.Kinked`). So a row map is `LocalRegAt` at the limit wherever the limit law puts no mass on a kink, as the
   master theorem's class 𝒜 asks (`Programs/Resampling/Spec.lean`). -/
import TensorEngine.Core.Netsor
import TensorEngine.OpsReal.Elementwise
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

/-- `e`'s value from its leaves' values: G-vars `g`, initial vectors `v`, base constants `c` and the seed `s`. -/
def Expr.eval (g v c : ℕ → ℝ) (s : ℝ) : Expr → ℝ
  | .g j => g j
  | .v i => v i
  | .c p => c p
  | .act k e => k.fn (e.eval g v c s)
  | .vjp k dy x => k.vjp (dy.eval g v c s) (x.eval g v c s)
  | .add a b => a.eval g v c s + b.eval g v c s
  | .mul a b => a.eval g v c s * b.eval g v c s
  | .seed => s

/-- `e` reads a relu VJP at 0, its one discontinuity. -/
def Expr.Kinked (g v c : ℕ → ℝ) (s : ℝ) : Expr → Prop
  | .act _ e => e.Kinked g v c s
  | .vjp k dy x => dy.Kinked g v c s ∨ x.Kinked g v c s ∨ (k = .relu ∧ x.eval g v c s = 0)
  | .add a b | .mul a b => a.Kinked g v c s ∨ b.Kinked g v c s
  | _ => False

theorem continuous_sigmoid : Continuous Real.sigmoid := by
  rw [show Real.sigmoid = fun x => (1 + Real.exp (-x))⁻¹ from funext Real.sigmoid_def]
  exact (continuous_const.add (Real.continuous_exp.comp continuous_neg)).inv₀ fun x => (add_pos one_pos (Real.exp_pos _)).ne'

theorem continuous_tanh : Continuous Real.tanh := by
  rw [show Real.tanh = fun x => Real.sinh x / Real.cosh x from funext Real.tanh_eq_sinh_div_cosh]
  exact Real.continuous_sinh.div Real.continuous_cosh fun x => (Real.cosh_pos x).ne'

theorem Kernel.fn_continuous (k : Kernel) : Continuous k.fn := by
  cases k
  · exact continuous_id.max continuous_const
  · exact continuous_tanh
  · exact (continuous_id.mul continuous_sigmoid).congr fun x => (Ops.silu_real x).symm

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
    have : Measurable fun q : ℝ × ℝ => Real.tanh q.2 := continuous_tanh.measurable.comp measurable_snd
    fun_prop
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    have : Measurable fun q : ℝ × ℝ => Real.sigmoid q.2 := continuous_sigmoid.measurable.comp measurable_snd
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
    have : Continuous fun q : ℝ × ℝ => Real.tanh q.2 := continuous_tanh.comp continuous_snd
    fun_prop
  · simp only [Kernel.vjp, Ops.siluVjp_real]
    have : Continuous fun q : ℝ × ℝ => Real.sigmoid q.2 := continuous_sigmoid.comp continuous_snd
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

end Growth

variable {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] [BorelSpace P] [SecondCountableTopology P] {k : ℕ}

/-- A leaf of a row map: Borel, continuous, with polynomial growth in the row uniformly near `p₀`. -/
structure Leaf (f : P → (Fin k → ℝ) → ℝ) (p₀ : P) : Prop where
  measurable : Measurable (Function.uncurry f)
  continuous : Continuous (Function.uncurry f)
  growth : ∃ δ > 0, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - p₀‖ ≤ δ → |f m u| ≤ C * (1 + ‖u‖) ^ q

/-- A row map whose leaves are leaves is `LocalRegAt` at `(p₀, z)` when, for almost every `ξ`, it reads no kink at
    `(p₀, z ξ)`. -/
theorem Expr.localRegAt (e : Expr) {g v : ℕ → P → (Fin k → ℝ) → ℝ} {s : P → (Fin k → ℝ) → ℝ} (c : ℕ → ℝ)
    {p₀ : P} {z : (Fin k → ℝ) → Fin k → ℝ} (hg : ∀ j, Leaf (g j) p₀) (hv : ∀ i, Leaf (v i) p₀) (hs : Leaf s p₀)
    (hz : ∀ᵐ ξ ∂(TensorEngine.Programs.stdPi k),
      ¬ e.Kinked (fun j => g j p₀ (z ξ)) (fun i => v i p₀ (z ξ)) c (s p₀ (z ξ))) :
    LocalRegAt (fun m u => e.eval (fun j => g j m u) (fun i => v i m u) c (s m u)) p₀ z := by
  have key : ∀ e : Expr, Measurable (Function.uncurry fun m u => e.eval (fun j => g j m u) (fun i => v i m u) c (s m u)) ∧
      Growth (fun m u => e.eval (fun j => g j m u) (fun i => v i m u) c (s m u)) p₀ ∧
      ∀ m u, ¬ e.Kinked (fun j => g j m u) (fun i => v i m u) c (s m u) →
        ContinuousAt (Function.uncurry fun m u => e.eval (fun j => g j m u) (fun i => v i m u) c (s m u)) (m, u) := by
    intro e
    induction e with
    | g j => exact ⟨(hg j).measurable, (hg j).growth, fun m u _ => (hg j).continuous.continuousAt⟩
    | v i => exact ⟨(hv i).measurable, (hv i).growth, fun m u _ => (hv i).continuous.continuousAt⟩
    | c p => exact ⟨measurable_const, Growth.const _ _, fun m u _ => continuousAt_const⟩
    | seed => exact ⟨hs.measurable, hs.growth, fun m u _ => hs.continuous.continuousAt⟩
    | act k e ih =>
      refine ⟨k.fn_continuous.measurable.comp ih.1, ?_, fun m u hk => ?_⟩
      · exact ((Growth.const 1 p₀).add ih.2.1.abs).of_le fun m u =>
          (k.fn_abs _).trans (le_abs_self _)
      · exact k.fn_continuous.continuousAt.comp (ih.2.2 m u hk)
    | vjp k dy x ihd ihx =>
      refine ⟨k.vjp_measurable.comp (ihd.1.prodMk ihx.1), ?_, fun m u hk => ?_⟩
      · exact (ihd.2.1.mul ((Growth.const 1 p₀).add ihx.2.1.abs)).of_le fun m u =>
          (k.vjp_abs _ _).trans (by rw [abs_mul, abs_of_nonneg (by positivity : (0:ℝ) ≤ 1 + |_|)])
      · simp only [Expr.Kinked, not_or, not_and] at hk
        exact (k.vjp_continuousAt _ _ hk.2.2).comp_of_eq ((ihd.2.2 m u hk.1).prodMk (ihx.2.2 m u hk.2.1)) rfl
    | add a b iha ihb =>
      refine ⟨iha.1.add ihb.1, iha.2.1.add ihb.2.1, fun m u hk => ?_⟩
      simp only [Expr.Kinked, not_or] at hk
      exact (iha.2.2 m u hk.1).add (ihb.2.2 m u hk.2)
    | mul a b iha ihb =>
      refine ⟨iha.1.mul ihb.1, iha.2.1.mul ihb.2.1, fun m u hk => ?_⟩
      simp only [Expr.Kinked, not_or] at hk
      exact (iha.2.2 m u hk.1).mul (ihb.2.2 m u hk.2)
  obtain ⟨hm, hgr, hc⟩ := key e
  exact ⟨hm, by filter_upwards [hz] with ξ hξ using hc p₀ (z ξ) hξ, hgr⟩

end TensorEngine.Core.Netsor
