/- NETSOR⊤+ at real width ratios, by freezing, for pseudo-Lipschitz moment feedback and a degree-1 pseudo-Lipschitz
   test: every moment read by an input is replaced by its deterministic limit α_b, computed causally from the
   real-ratio recursion of the frozen (moment-free) program. Covered (`FeedbackProgram`): inputs satisfying
   `InputFeedback` (ℓ¹-Lipschitz in the history with a constant affine in the moments) and moment maps satisfying
   `MomentFeedback` (jointly degree-1 pseudo-Lipschitz). Proved members: (1 + μ_a) u_j (`inputFeedback_one_add_mul`),
   RMSNorm u_j g(μ_b) and LayerNorm (u_j - μ_a) g(μ_b) for bounded Lipschitz g (`inputFeedback_scale`,
   `inputFeedback_centre_scale`; g = 1 / √(max μ 0 + ε), ε > 0, by `invSqrt_abs_le`, `invSqrt_lipschitz`), u_j²,
   (u_j - μ_a)² and Σ u_j² (`momentFeedback_coord_sq`, `momentFeedback_centred_sq`, `momentFeedback_sum_sq`).
   The actual and frozen programs run on the same weights at the same widths; on the operator event their gaps obey
   a causal recursion quadratic in the running gap, forced by the frozen moment fluctuations, which vanish by the
   moment-free master theorem; a bootstrap closes it while they are small.
   Not covered: inputs pseudo-Lipschitz in the history (e.g. u²), since the ℓ² norm of (1 + |h_i|) Δ_i is not
   controlled by class energies without a uniform-moment bound for the finite executions; normalisation without ε. -/
import TensorEngine.Proofs.VardimReal.Identified

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- The frozen program: each input reads the scalars α in place of its moments. -/
def Spec.freeze (α : ℕ → ℝ) : Spec C := { S with φ := fun k _ u => S.φ k (fun t => α t) u }

/-- An input map f(μ, u) is ℓ¹-Lipschitz in the history with a constant affine in the moments, and in the moments
    with a weight affine in moments and history. -/
def InputFeedback {k : ℕ} (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (L : ℝ) : Prop :=
  ∀ μ μ' u v, |f μ u - f μ' v| ≤
    L * (1 + ∑ b, |μ b| + ∑ b, |μ' b|) * ∑ j, |u j - v j| +
      L * (1 + ∑ b, |μ b| + ∑ b, |μ' b| + ∑ j, |v j|) * ∑ b, |μ b - μ' b|

/-- A moment map g(μ, u) is jointly pseudo-Lipschitz of degree 1. -/
def MomentFeedback {b : ℕ} (g : (Fin b → ℝ) → (Fin b → ℝ) → ℝ) (L : ℝ) : Prop :=
  ∀ μ μ' u v, |g μ u - g μ' v| ≤
    L * (1 + ∑ t, |μ t| + ∑ t, |μ' t| + ∑ j, |u j| + ∑ j, |v j|) * (∑ t, |μ t - μ' t| + ∑ j, |u j - v j|)

/-- Pseudo-Lipschitz moment feedback: every input σ_k φ_k is `InputFeedback`, every moment map `MomentFeedback`. -/
structure FeedbackProgram (T : ℕ) (L : ℝ) : Prop where
  L_nonneg : 0 ≤ L
  input : ∀ k < T, InputFeedback (fun μ u => S.σ k * S.φ k μ u) L
  moment : ∀ b < T, MomentFeedback (S.ψ b) L

section FeedbackClass

variable {k : ℕ}

theorem InputFeedback.mono {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L L' : ℝ} (h : InputFeedback f L)
    (hL : L ≤ L') : InputFeedback f L' := fun μ μ' u v => (h μ μ' u v).trans (by gcongr)

theorem MomentFeedback.mono {g : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L L' : ℝ} (h : MomentFeedback g L)
    (hL : L ≤ L') : MomentFeedback g L' := fun μ μ' u v => (h μ μ' u v).trans (by gcongr)

theorem InputFeedback.const_mul {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} (h : InputFeedback f L) (c : ℝ) :
    InputFeedback (fun μ u => c * f μ u) (|c| * L) := fun μ μ' u v => by
  rw [← mul_sub, abs_mul]
  exact (mul_le_mul_of_nonneg_left (h μ μ' u v) (abs_nonneg c)).trans_eq (by ring)

/-- (1 + μ_a) u_j. -/
theorem inputFeedback_one_add_mul (a j : Fin k) : InputFeedback (fun μ u => (1 + μ a) * u j) 1 :=
  fun μ μ' u v => by
  have hu := single_le_sum (f := fun j => |u j - v j|) (fun j _ => abs_nonneg _) (mem_univ j)
  have hm := single_le_sum (f := fun b => |μ b - μ' b|) (fun b _ => abs_nonneg _) (mem_univ a)
  have ha := single_le_sum (f := fun b => |μ b|) (fun b _ => abs_nonneg _) (mem_univ a)
  have hv := single_le_sum (f := fun j => |v j|) (fun j _ => abs_nonneg _) (mem_univ j)
  have hA := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b)
  have h' := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ' b)
  have hV := sum_nonneg fun i (_ : i ∈ univ) => abs_nonneg (v i)
  have he : (1 + μ a) * u j - (1 + μ' a) * v j = (1 + μ a) * (u j - v j) + v j * (μ a - μ' a) := by ring
  have h1 : |1 + μ a| ≤ 1 + ∑ b, |μ b| + ∑ b, |μ' b| := by
    have h := abs_add_le (1 : ℝ) (μ a)
    rw [abs_one] at h
    linarith
  rw [he, one_mul, one_mul]
  calc _ ≤ |1 + μ a| * |u j - v j| + |v j| * |μ a - μ' a| := by
        rw [← abs_mul, ← abs_mul]
        exact abs_add_le _ _
    _ ≤ _ := add_le_add (mul_le_mul h1 hu (abs_nonneg _) (by linarith))
      (mul_le_mul (by linarith) hm (abs_nonneg _) (by linarith))

/-- h(μ, u) g(μ_b) for h ℓ¹-1-Lipschitz in (history, moments) with h(0, 0) = 0 and g bounded by B and
    Lg-Lipschitz. -/
theorem inputFeedback_mul_bounded {h : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {g : ℝ → ℝ} {B Lg : ℝ} (b : Fin k)
    (hh : ∀ μ μ' u v, |h μ u - h μ' v| ≤ ∑ j, |u j - v j| + ∑ t, |μ t - μ' t|) (h0 : h 0 0 = 0)
    (hB : ∀ x, |g x| ≤ B) (hg : ∀ x y, |g x - g y| ≤ Lg * |x - y|) :
    InputFeedback (fun μ u => h μ u * g (μ b)) (B + Lg) := fun μ μ' u v => by
  have hD := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hM := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ t - μ' t)
  have hA := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ t)
  have hA' := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ' t)
  have hV := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (v j)
  have hmb := single_le_sum (f := fun t => |μ t - μ' t|) (fun t _ => abs_nonneg _) (mem_univ b)
  have hB0 := (abs_nonneg _).trans (hB 0)
  have hL0 : 0 ≤ Lg := by simpa using (abs_nonneg _).trans (hg 1 0)
  have hhv : |h μ' v| ≤ ∑ j, |v j| + ∑ t, |μ' t| := by simpa [h0] using hh μ' 0 v 0
  have he : h μ u * g (μ b) - h μ' v * g (μ' b) =
      (h μ u - h μ' v) * g (μ b) + h μ' v * (g (μ b) - g (μ' b)) := by ring
  have h1 : |h μ u * g (μ b) - h μ' v * g (μ' b)| ≤
      (∑ j, |u j - v j| + ∑ t, |μ t - μ' t|) * B + (∑ j, |v j| + ∑ t, |μ' t|) * (Lg * ∑ t, |μ t - μ' t|) := by
    rw [he]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul]
      exact mul_le_mul (hh μ μ' u v) (hB _) (abs_nonneg _) (add_nonneg hD hM)
    · rw [abs_mul]
      exact mul_le_mul hhv ((hg _ _).trans (mul_le_mul_of_nonneg_left hmb hL0)) (abs_nonneg _)
        (add_nonneg hV hA')
  refine h1.trans ?_
  nlinarith [mul_nonneg hL0 hD, mul_nonneg (add_nonneg hB0 hL0) (mul_nonneg (add_nonneg hA hA') hD),
    mul_nonneg hB0 (mul_nonneg (add_nonneg (add_nonneg hA hA') hV) hM), mul_nonneg hL0 (mul_nonneg hA hM),
    mul_nonneg hL0 hM]

private theorem coord_lipschitz (j : Fin k) (μ μ' u v : Fin k → ℝ) :
    |u j - v j| ≤ ∑ i, |u i - v i| + ∑ t, |μ t - μ' t| :=
  le_add_of_le_of_nonneg (single_le_sum (f := fun i => |u i - v i|) (fun _ _ => abs_nonneg _) (mem_univ j))
    (sum_nonneg fun _ _ => abs_nonneg _)

private theorem centred_lipschitz (j a : Fin k) (μ μ' u v : Fin k → ℝ) :
    |u j - μ a - (v j - μ' a)| ≤ ∑ i, |u i - v i| + ∑ t, |μ t - μ' t| := by
  have hu := single_le_sum (f := fun i => |u i - v i|) (fun i _ => abs_nonneg _) (mem_univ j)
  have hm := single_le_sum (f := fun t => |μ t - μ' t|) (fun t _ => abs_nonneg _) (mem_univ a)
  have he : u j - μ a - (v j - μ' a) = (u j - v j) - (μ a - μ' a) := by ring
  rw [he]
  exact (abs_sub _ _).trans (add_le_add hu hm)

/-- RMSNorm-type input u_j g(μ_b), e.g. g = `invSqrt` bounds below. -/
theorem inputFeedback_scale {g : ℝ → ℝ} {B Lg : ℝ} (j b : Fin k) (hB : ∀ x, |g x| ≤ B)
    (hg : ∀ x y, |g x - g y| ≤ Lg * |x - y|) : InputFeedback (fun μ u => u j * g (μ b)) (B + Lg) :=
  inputFeedback_mul_bounded b (fun μ μ' u v => coord_lipschitz j μ μ' u v) rfl hB hg

/-- LayerNorm-type input (u_j - μ_a) g(μ_b). -/
theorem inputFeedback_centre_scale {g : ℝ → ℝ} {B Lg : ℝ} (j a b : Fin k) (hB : ∀ x, |g x| ≤ B)
    (hg : ∀ x y, |g x - g y| ≤ Lg * |x - y|) : InputFeedback (fun μ u => (u j - μ a) * g (μ b)) (B + Lg) :=
  inputFeedback_mul_bounded b (centred_lipschitz j a) (sub_self 0) hB hg

/-- The normalisation x ↦ 1 / √(max x 0 + ε) is bounded by 1 / √ε. -/
theorem invSqrt_abs_le {ε : ℝ} (hε : 0 < ε) (x : ℝ) : |1 / Real.sqrt (max x 0 + ε)| ≤ 1 / Real.sqrt ε := by
  rw [abs_of_nonneg (by positivity)]
  exact one_div_le_one_div_of_le (Real.sqrt_pos.2 hε)
    (Real.sqrt_le_sqrt (by linarith [le_max_right x 0]))

/-- The normalisation x ↦ 1 / √(max x 0 + ε) is Lipschitz with constant 1 / (2 ε √ε). -/
theorem invSqrt_lipschitz {ε : ℝ} (hε : 0 < ε) (x y : ℝ) :
    |1 / Real.sqrt (max x 0 + ε) - 1 / Real.sqrt (max y 0 + ε)| ≤ 1 / (2 * ε * Real.sqrt ε) * |x - y| := by
  have hx : 0 ≤ max x 0 + ε := by linarith [le_max_right x 0]
  have hy : 0 ≤ max y 0 + ε := by linarith [le_max_right y 0]
  have he := Real.sqrt_pos.2 hε
  have hs : Real.sqrt ε ≤ Real.sqrt (max x 0 + ε) := Real.sqrt_le_sqrt (by linarith [le_max_right x 0])
  have ht : Real.sqrt ε ≤ Real.sqrt (max y 0 + ε) := Real.sqrt_le_sqrt (by linarith [le_max_right y 0])
  set s := Real.sqrt (max x 0 + ε)
  set t := Real.sqrt (max y 0 + ε)
  have hs0 : 0 < s := he.trans_le hs
  have ht0 : 0 < t := he.trans_le ht
  have hsq : t ^ 2 - s ^ 2 = max y 0 - max x 0 := by
    rw [Real.sq_sqrt hx, Real.sq_sqrt hy]
    ring
  have key : 1 / s - 1 / t = (t ^ 2 - s ^ 2) / (s * t * (s + t)) := by
    field_simp
    ring
  have hst : 2 * ε * Real.sqrt ε ≤ s * t * (s + t) := by
    have h1 : ε ≤ s * t := by
      calc ε = Real.sqrt ε * Real.sqrt ε := (Real.mul_self_sqrt hε.le).symm
        _ ≤ s * t := mul_le_mul hs ht he.le hs0.le
    calc 2 * ε * Real.sqrt ε = ε * (2 * Real.sqrt ε) := by ring
      _ ≤ s * t * (s + t) := mul_le_mul h1 (by linarith) (by positivity) (mul_pos hs0 ht0).le
  have hm : |max y 0 - max x 0| ≤ |x - y| := (abs_max_sub_max_le_abs y x 0).trans_eq (abs_sub_comm y x)
  have hD : 0 < s * t * (s + t) := mul_pos (mul_pos hs0 ht0) (add_pos hs0 ht0)
  rw [key, hsq, abs_div, abs_of_pos hD, one_div_mul_eq_div]
  exact div_le_div₀ (abs_nonneg _) hm (mul_pos (mul_pos two_pos hε) he) hst

/-- h(μ, u)² for h ℓ¹-1-Lipschitz with h(0, 0) = 0. -/
theorem momentFeedback_sq {h : (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hh : ∀ μ μ' u v, |h μ u - h μ' v| ≤ ∑ j, |u j - v j| + ∑ t, |μ t - μ' t|) (h0 : h 0 0 = 0) :
    MomentFeedback (fun μ u => h μ u ^ 2) 1 := fun μ μ' u v => by
  have hD := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hM := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ t - μ' t)
  have hhu : |h μ u| ≤ ∑ j, |u j| + ∑ t, |μ t| := by simpa [h0] using hh μ 0 u 0
  have hhv : |h μ' v| ≤ ∑ j, |v j| + ∑ t, |μ' t| := by simpa [h0] using hh μ' 0 v 0
  have he : h μ u ^ 2 - h μ' v ^ 2 = (h μ u - h μ' v) * (h μ u + h μ' v) := by ring
  rw [he, abs_mul, one_mul]
  calc _ ≤ (∑ j, |u j - v j| + ∑ t, |μ t - μ' t|) * (|h μ u| + |h μ' v|) :=
        mul_le_mul (hh μ μ' u v) (abs_add_le _ _) (abs_nonneg _) (add_nonneg hD hM)
    _ ≤ _ := by
      rw [mul_comm, add_comm (∑ j, |u j - v j|)]
      exact mul_le_mul_of_nonneg_right (by linarith) (add_nonneg hM hD)

/-- Squared coordinate u_j². -/
theorem momentFeedback_coord_sq (j : Fin k) : MomentFeedback (fun _ u => u j ^ 2) 1 :=
  momentFeedback_sq (h := fun _ u => u j) (coord_lipschitz j) rfl

/-- Centred square (u_j - μ_a)². -/
theorem momentFeedback_centred_sq (j a : Fin k) : MomentFeedback (fun μ u => (u j - μ a) ^ 2) 1 :=
  momentFeedback_sq (h := fun μ u => u j - μ a) (centred_lipschitz j a) (sub_self 0)

/-- Mean square Σ_j u_j². -/
theorem momentFeedback_sum_sq : MomentFeedback (fun _ u : Fin k → ℝ => ∑ j, u j ^ 2) 1 := fun μ μ' u v => by
  have hD := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hμ := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ t - μ' t)
  have h1 := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ t)
  have h2 := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ' t)
  have h3 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j)
  have h4 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (v j)
  have hsq : |∑ j, u j ^ 2 - ∑ j, v j ^ 2| ≤ (∑ j, |u j - v j|) * (∑ j, |u j| + ∑ j, |v j|) := by
    rw [← sum_sub_distrib, mul_add, mul_sum, mul_sum, ← sum_add_distrib]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
    have hj := single_le_sum (f := fun j => |u j - v j|) (fun j _ => abs_nonneg _) (mem_univ j)
    have he : u j ^ 2 - v j ^ 2 = (u j - v j) * (u j + v j) := by ring
    rw [he, abs_mul, ← mul_add]
    exact mul_le_mul hj (abs_add_le _ _) (abs_nonneg _) hD
  rw [one_mul]
  nlinarith [mul_nonneg (add_nonneg h1 h2) hD, mul_nonneg (add_nonneg (add_nonneg (add_nonneg h1 h2) h3) h4) hμ]

end FeedbackClass

private theorem sum_fin_le_range {f : ℕ → ℝ} {k T : ℕ} (hk : k ≤ T) (hf : ∀ j < T, 0 ≤ f j) :
    ∑ j : Fin k, f j ≤ ∑ j ∈ range T, f j := by
  rw [Fin.sum_univ_eq_sum_range f k]
  exact sum_le_sum_of_subset_of_nonneg (range_mono hk) fun j hj _ => hf j (mem_range.1 hj)

omit [DecidableEq C] in
variable {S} in
/-- Frozen at α, the program is ℓ¹-Lipschitz with constant L (1 + 2 Σ_{b<T} |α_b|). -/
theorem FeedbackProgram.freeze {T : ℕ} {L : ℝ} (J : FeedbackProgram S T L) (α : ℕ → ℝ) :
    LipschitzProgram (S.freeze α) T (L * (1 + 2 * ∑ b ∈ range T, |α b|)) := by
  have hA := sum_nonneg fun b (_ : b ∈ range T) => abs_nonneg (α b)
  refine ⟨mul_nonneg J.L_nonneg (by linarith), fun _ _ _ _ _ => rfl, fun k hk u v => ?_⟩
  have h := J.input k hk (fun t => α t) (fun t => α t) u v
  simp only [sub_self, abs_zero, sum_const_zero, mul_zero, add_zero] at h
  have hk' := sum_fin_le_range (f := fun b => |α b|) hk.le fun b _ => abs_nonneg _
  calc _ ≤ _ := h
    _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (by linarith) J.L_nonneg)
      (sum_nonneg fun j _ => abs_nonneg _)

omit [DecidableEq C] in
variable {S} in
/-- A frozen moment map ψ_b(a; ·) is pseudo-Lipschitz of degree 1. -/
theorem FeedbackProgram.moment_frozen {T : ℕ} {L : ℝ} (J : FeedbackProgram S T L) {b : ℕ} (hb : b < T)
    (a : Fin b → ℝ) : Limits.PseudoLipschitz (S.ψ b a) (L * (1 + 2 * ∑ t, |a t| + b) * b) 1 := fun u v => by
  have h := J.moment b hb a a u v
  simp only [sub_self, abs_zero, sum_const_zero, zero_add] at h
  have hu := Limits.sum_abs_comp_le id u 0
  have hv := Limits.sum_abs_comp_le id v 0
  have hd := Limits.sum_abs_comp_le id u v
  simp only [id, Pi.zero_apply, sub_zero] at hu hv hd
  have hA := sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (a t)
  have hb0 : (0 : ℝ) ≤ b := Nat.cast_nonneg b
  have hw : 1 + ∑ t, |a t| + ∑ t, |a t| + ∑ j, |u j| + ∑ j, |v j| ≤
      (1 + 2 * ∑ t, |a t| + b) * (1 + ‖u‖ + ‖v‖) := by
    nlinarith [norm_nonneg u, norm_nonneg v, mul_nonneg hA (norm_nonneg u), mul_nonneg hA (norm_nonneg v)]
  rw [pow_one]
  calc _ ≤ _ := h
    _ ≤ L * ((1 + 2 * ∑ t, |a t| + b) * (1 + ‖u‖ + ‖v‖)) * (b * ‖u - v‖) :=
      mul_le_mul (mul_le_mul_of_nonneg_left hw J.L_nonneg) hd (sum_nonneg fun j _ => abs_nonneg _)
        (mul_nonneg J.L_nonneg (by positivity))
    _ = _ := by ring

/-- The limit scalars: α_b = E ψ_b(α_{<b}; Z) under the real-ratio recursion of the program frozen at α_{<b}. -/
def Spec.alpha (ρ : C → ℝ) (b : ℕ) : ℝ :=
  (S.freeze fun t => if t < b then Spec.alpha ρ t else 0).realLimit ρ (S.momentClass b)
    (S.ψ b fun t : Fin b => Spec.alpha ρ t)
termination_by b
decreasing_by
  all_goals simp_wf
  all_goals omega

/-- The frozen program's summed history-size budget on the operator event. -/
def freezeBudget (α : ℕ → ℝ) (T : ℕ) (K L R : ℝ) : ℝ :=
  ∑ j : Fin T, normBudget (S.freeze α) T K (L * (1 + 2 * ∑ b ∈ range T, |α b|)) R j

/-- A moment reads only the first b vectors. -/
theorem moments_congr (n : C → ℕ) {a a' : ℕ} (G : Fin a → ℕ → ℝ) (G' : Fin a' → ℕ → ℝ) (b : ℕ)
    (hb : b ≤ a) (hb' : b ≤ a') (h : ∀ t : Fin b, G (Fin.castLE hb t) = G' (Fin.castLE hb' t)) :
    moments S n G b = moments S n G' b := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    rw [moments, moments, dite_eq_left hb, dite_eq_left hb']
    have hm : (fun t : Fin b => moments S n G t) = fun t : Fin b => moments S n G' t := funext fun t =>
      ih t t.isLt (t.isLt.le.trans hb) (t.isLt.le.trans hb') fun s => h (Fin.castLE t.isLt.le s)
    have hh : (fun t => G (Fin.castLE hb t)) = fun t => G' (Fin.castLE hb' t) := funext h
    rw [hm, hh]

theorem moments_execute (n : C → ℕ) (W : WIdx S n → ℝ) {b k : ℕ} (hb : b ≤ k) :
    moments S n (execute S n W k) b = moments S n (execute S n W b) b :=
  moments_congr S n _ _ b hb le_rfl fun t => by
    rw [execute_at, execute_at]
    rfl

private theorem moments_self (n : C → ℕ) {b : ℕ} (G : Fin b → ℕ → ℝ) :
    moments S n G b = empiricalAverage S n G (S.momentClass b) (S.ψ b fun t => moments S n G t) := by
  rw [moments, dite_eq_left le_rfl]
  rfl

/-- The frozen execution up to b reads α only below b. -/
theorem execute_freeze_congr (n : C → ℕ) (W : WIdx S n → ℝ) {α β : ℕ → ℝ} {b : ℕ}
    (h : ∀ t < b, α t = β t) : ∀ k ≤ b, execute (S.freeze α) n W k = execute (S.freeze β) n W k := by
  intro k hk
  induction k with
  | zero => rfl
  | succ k ih =>
    have hφ : (fun t : Fin k => α t) = fun t : Fin k => β t := funext fun t => h t (by omega)
    simp only [execute, ih (by omega)]
    congr 1
    simp only [next, input, Spec.freeze, hφ]
    rfl

/-- A vector dominated coordinatewise by c + Σ_j (p |x_j| + q |y_j|) has norm at most c √d + Σ_j (p ‖x_j‖ + q ‖y_j‖). -/
private theorem norm_le_affine {d k : ℕ} (f : Vec d) (x y : Fin k → Vec d) {c p q : ℝ} (hc : 0 ≤ c)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hf : ∀ i, |f i| ≤ c + ∑ j, (p * |x j i| + q * |y j i|)) :
    ‖f‖ ≤ c * Real.sqrt d + ∑ j, (p * ‖x j‖ + q * ‖y j‖) := by
  let g : Fin (k + 1) → Vec d := Fin.cons (WithLp.toLp 2 fun _ => c)
    fun j => p • (WithLp.toLp 2 fun i => |x j i|) + q • (WithLp.toLp 2 fun i => |y j i|)
  have hg : ∀ j i, |g j.succ i| = p * |x j i| + q * |y j i| := fun j i => by
    simp only [g, Fin.cons_succ, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    exact abs_of_nonneg (add_nonneg (mul_nonneg hp (abs_nonneg _)) (mul_nonneg hq (abs_nonneg _)))
  have habs : ∀ z : Vec d, ‖(WithLp.toLp 2 fun i => |z i|)‖ = ‖z‖ := fun z => by
    simp [EuclideanSpace.norm_eq]
  have h := norm_le_sum f g zero_le_one fun i => by
    rw [one_mul, Fin.sum_univ_succ]
    simp only [hg]
    simpa [g, abs_of_nonneg hc] using hf i
  rw [one_mul, Fin.sum_univ_succ] at h
  refine h.trans ?_
  simp only [g, Fin.cons_zero, Fin.cons_succ, norm_const_vec, abs_of_nonneg hc]
  gcongr with j
  calc _ ≤ _ := norm_add_le _ _
    _ = _ := by rw [norm_smul, norm_smul, habs, habs, Real.norm_of_nonneg hp, Real.norm_of_nonneg hq]

/-- Cauchy–Schwarz for coordinate products. -/
private theorem sum_mul_le_norm_mul_norm {d : ℕ} (p q : Fin d → ℝ) :
    ∑ i, p i * q i ≤ ‖(WithLp.toLp 2 p : Vec d)‖ * ‖(WithLp.toLp 2 q : Vec d)‖ := by
  simpa [PiLp.inner_apply, mul_comm] using real_inner_le_norm (WithLp.toLp 2 p : Vec d) (WithLp.toLp 2 q)

/-- Bootstrap for a recursion quadratic in the running sum: while the forcing is small the running sum stays ≤ 1,
    so the recursion is linear. -/
theorem sum_recursion_bound_quadratic {e r : ℕ → ℝ} {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) {T : ℕ}
    (he : ∀ k < T, 0 ≤ e k) (hr0 : ∀ k < T, 0 ≤ r k)
    (hr : ∀ k < T, e k ≤ (a + b * ∑ j ∈ range k, e j) * ∑ j ∈ range k, e j + r k)
    (hsmall : (1 + a + b) ^ T * ∑ j ∈ range T, r j ≤ 1) :
    ∑ j ∈ range T, e j ≤ (1 + a + b) ^ T * ∑ j ∈ range T, r j := by
  have hR : ∀ k ≤ T, ∑ j ∈ range k, r j ≤ ∑ j ∈ range T, r j := fun k hk =>
    sum_le_sum_of_subset_of_nonneg (range_mono hk) fun j hj _ => hr0 j (mem_range.1 hj)
  have key : ∀ k ≤ T, ∑ j ∈ range k, e j ≤ (1 + a + b) ^ k * ∑ j ∈ range k, r j := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      intro hk
      have hkT : k < T := Nat.lt_of_succ_le hk
      have hi := ih hkT.le
      have hS0 : 0 ≤ ∑ j ∈ range k, e j := sum_nonneg fun j hj => he j ((mem_range.1 hj).trans hkT)
      have hR0 : 0 ≤ ∑ j ∈ range k, r j := sum_nonneg fun j hj => hr0 j ((mem_range.1 hj).trans hkT)
      have hpow : (1 + a + b) ^ k ≤ (1 + a + b) ^ T := pow_le_pow_right₀ (by linarith) hkT.le
      have hS1 : ∑ j ∈ range k, e j ≤ 1 :=
        hi.trans ((mul_le_mul hpow (hR k hkT.le) hR0 (by positivity)).trans hsmall)
      have hq : (a + b * ∑ j ∈ range k, e j) * ∑ j ∈ range k, e j ≤ (a + b) * ∑ j ∈ range k, e j :=
        mul_le_mul_of_nonneg_right (by nlinarith) hS0
      have hp : 1 ≤ (1 + a + b) ^ (k + 1) := one_le_pow₀ (by linarith)
      have hm := mul_le_mul_of_nonneg_left hi (show 0 ≤ 1 + a + b by linarith)
      rw [sum_range_succ, sum_range_succ, pow_succ] at *
      have hh := mul_nonneg (sub_nonneg.2 hp) (hr0 k hkT)
      nlinarith [hr k hkT]
  exact key T le_rfl

section Path

variable (n : C → ℕ) (W : WIdx S n → ℝ) (α : ℕ → ℝ)

/-- Normalised gap between the actual and the frozen vector k. -/
def vectorGap (k : ℕ) : ℝ :=
  ‖(WithLp.toLp 2 fun i : Fin (n (S.outputClass k)) =>
    next S n W (execute S n W k) i - next (S.freeze α) n W (execute (S.freeze α) n W k) i)‖ /
    Real.sqrt (n (S.outputClass k))

/-- Gap between the actual moment b and α_b. -/
def momentGap (b : ℕ) : ℝ := |moments S n (execute S n W b) b - α b|

/-- Fluctuation of the frozen moment b around α_b: the forcing of the gap recursion. -/
def frozenGap (b : ℕ) : ℝ :=
  |empiricalAverage S n (execute (S.freeze α) n W b) (S.momentClass b) (S.ψ b fun t => α t) - α b|

/-- The gap bound of input k: moment and vector gaps below k, weighted by the moments and frozen history sizes. -/
private def inputBound (k : ℕ) : ℝ :=
  (1 + 2 * ∑ b : Fin k, |α b| + ∑ b : Fin k, momentGap S n W α b) *
      (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j) +
    (∑ b : Fin k, momentGap S n W α b) * ∑ j : Fin k, historySize S n (execute (S.freeze α) n W k) j

/-- The gap bound of moment b before its frozen fluctuation. -/
private def momentBound (b : ℕ) : ℝ :=
  (1 + 2 * ∑ t : Fin b, |α t| + 2 * ∑ j : Fin b, historySize S n (execute (S.freeze α) n W b) j +
      ∑ t : Fin b, momentGap S n W α t + ∑ j : Fin b, vectorGap S n W α j) *
    (∑ t : Fin b, momentGap S n W α t + ∑ j : Fin b, vectorGap S n W α j)

variable {S n}

private theorem vectorGap_nonneg (k : ℕ) : 0 ≤ vectorGap S n W α k :=
  div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)

theorem error_eq_vectorGap {k : ℕ} (j : Fin k) :
    error S n n (execute S n W k) (execute (S.freeze α) n W k) j = vectorGap S n W α j := by
  rw [error_self]
  simp only [execute_at S, execute_at (S.freeze α) n W j]
  rfl

private theorem history_gap (hn : ∀ c, 0 < n c) {k : ℕ} (c : C) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (n c) =>
      history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j)‖ ≤
      Real.sqrt (n c) * vectorGap S n W α j := by
  let D : Fin k → ℕ → ℝ := fun j i => execute S n W k j i - execute (S.freeze α) n W k j i
  have hD : (WithLp.toLp 2 fun i : Fin (n c) =>
      history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j) =
      WithLp.toLp 2 fun i : Fin (n c) => history S c D i j := by
    ext i
    by_cases hc : S.outputClass j = c
    all_goals simp [history, hc, D]
  rw [hD, ← error_eq_vectorGap, error_self]
  exact history_norm_le S hn D c j

/-- The moment gaps below k: Σ |μ_b - α_b| and Σ |μ_b| ≤ Σ |α_b| + Σ |μ_b - α_b|. -/
private theorem moments_gap (k : ℕ) :
    ∑ b : Fin k, |moments S n (execute S n W k) b - α b| = ∑ b : Fin k, momentGap S n W α b ∧
      ∑ b : Fin k, |moments S n (execute S n W k) b| ≤
        ∑ b : Fin k, |α b| + ∑ b : Fin k, momentGap S n W α b := by
  have hmom : ∑ b : Fin k, |moments S n (execute S n W k) b - α b| = ∑ b : Fin k, momentGap S n W α b :=
    sum_congr rfl fun b _ => by rw [moments_execute S n W b.isLt.le, momentGap]
  refine ⟨hmom, ?_⟩
  rw [← hmom, ← sum_add_distrib]
  exact sum_le_sum fun b _ => by linarith [abs_sub_abs_le_abs_sub (moments S n (execute S n W k) b) (α b)]

/-- The input gap: history gaps weighted by the moments, moment gaps by the frozen history sizes. -/
private theorem input_gap {T : ℕ} {L : ℝ} (J : FeedbackProgram S T L) (hn : ∀ c, 0 < n c) {k : ℕ}
    (hk : k < T) :
    ‖(WithLp.toLp 2 fun i : Fin (n (S.inputClass k)) =>
      input S n (execute S n W k) i - input (S.freeze α) n (execute (S.freeze α) n W k) i)‖ ≤
      L * Real.sqrt (n (S.inputClass k)) * inputBound S n W α k := by
  let c := S.inputClass k
  let G := execute S n W k
  let H := execute (S.freeze α) n W k
  let A := ∑ b : Fin k, |α b|
  let M := ∑ b : Fin k, momentGap S n W α b
  let w := 1 + 2 * A + M
  have hA : 0 ≤ A := sum_nonneg fun b _ => abs_nonneg _
  have hM : 0 ≤ M := sum_nonneg fun b _ => abs_nonneg _
  have hw : 0 ≤ w := by linarith
  have hL := J.L_nonneg
  obtain ⟨hmom, hμ⟩ := moments_gap W α k
  have hf := norm_le_affine (WithLp.toLp 2 fun i : Fin (n c) => input S n G i - input (S.freeze α) n H i)
    (fun j => WithLp.toLp 2 fun i => history S c G i j - history S c H i j)
    (fun j => WithLp.toLp 2 fun i => history S c H i j)
    (mul_nonneg (mul_nonneg hL hw) hM) (mul_nonneg hL hw) (mul_nonneg hL hM) fun i => by
      have h := J.input k hk (fun b => moments S n G b) (fun t => α t) (history S c G i) (history S c H i)
      have hd := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (history S c G i j - history S c H i j)
      have ha := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (history S c H i j)
      rw [hmom] at h
      show |S.σ k * S.φ k (fun b => moments S n G b) (history S c G i) -
        S.σ k * S.φ k (fun t => α t) (history S c H i)| ≤
        L * w * M + ∑ j, (L * w * |history S c G i j - history S c H i j| + L * M * |history S c H i j|)
      rw [sum_add_distrib, ← mul_sum, ← mul_sum]
      calc _ ≤ _ := h
        _ ≤ L * w * ∑ j, |history S c G i j - history S c H i j| + L * (w + ∑ j, |history S c H i j|) * M := by
          gcongr
          · linarith
          · linarith
        _ = _ := by ring
  have hU : ∀ j : Fin k, 0 ≤ historySize S n H j := fun j => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  calc _ ≤ _ := hf
    _ ≤ L * w * M * Real.sqrt (n c) + ∑ j : Fin k, (L * w * (Real.sqrt (n c) * vectorGap S n W α j) +
          L * M * (Real.sqrt (n c) * historySize S n H j)) :=
      add_le_add le_rfl (sum_le_sum fun j _ => add_le_add
        (mul_le_mul_of_nonneg_left (history_gap W α hn c j) (mul_nonneg hL hw))
        (mul_le_mul_of_nonneg_left (history_norm_le S hn H c j) (mul_nonneg hL hM)))
    _ = _ := by
      simp only [inputBound, sum_add_distrib, ← mul_sum]
      ring

/-- The vector gap is the executed matrix applied to the input gap. -/
private theorem next_gap {k : ℕ} {K : ℝ} (hK0 : 0 ≤ K)
    (hK : ∀ v, ‖linearE (factor S n (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖)
    (G H : Fin k → ℕ → ℝ) :
    ‖(WithLp.toLp 2 fun i : Fin (n (S.outputClass k)) => next S n W G i - next (S.freeze α) n W H i)‖ ≤
      K * ‖(WithLp.toLp 2 fun i : Fin (n (S.inputClass k)) => input S n G i - input (S.freeze α) n H i)‖ := by
  convert oriented_operator_bound S W k (fun i => input S n G i - input (S.freeze α) n H i) hK0 hK using 3
  ext i
  generalize (i : ℕ) = j
  clear i
  dsimp only [next, Spec.freeze]
  by_cases ht : S.tr k
  all_goals simp only [ht, extend, Bool.false_eq_true, ite_true, ite_false]
  all_goals split_ifs
  all_goals simp [mul_sub, sub_mul, sum_sub_distrib]
  all_goals rfl

/-- One instruction: the vector gap is controlled by the input gap bound. -/
private theorem vector_step {T : ℕ} {L K R : ℝ} (J : FeedbackProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hK : W ∈ operatorEvent S n K) {k : ℕ} (hk : k < T)
    (hR : Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k))) :
    vectorGap S n W α k ≤ K * R * L * inputBound S n W α k := by
  have hM : 0 ≤ ∑ b : Fin k, momentGap S n W α b := sum_nonneg fun b _ => abs_nonneg _
  have hV : 0 ≤ ∑ j : Fin k, vectorGap S n W α j := sum_nonneg fun j _ => vectorGap_nonneg W α j
  have hU : 0 ≤ ∑ j : Fin k, historySize S n (execute (S.freeze α) n W k) j :=
    sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have hA := sum_nonneg fun b (_ : b ∈ (univ : Finset (Fin k))) => abs_nonneg (α b)
  have hs : 0 ≤ inputBound S n W α k :=
    add_nonneg (mul_nonneg (by linarith) (add_nonneg hM hV)) (mul_nonneg hM hU)
  have hd : 0 < Real.sqrt (n (S.outputClass k)) := Real.sqrt_pos.2 (by exact_mod_cast hn _)
  rw [vectorGap, div_le_iff₀ hd]
  calc _ ≤ _ := next_gap W α hK0 (hK (S.mat k)) (execute S n W k) (execute (S.freeze α) n W k)
    _ ≤ K * (L * Real.sqrt (n (S.inputClass k)) * inputBound S n W α k) :=
      mul_le_mul_of_nonneg_left (input_gap W α J hn hk) hK0
    _ ≤ K * (L * (R * Real.sqrt (n (S.outputClass k))) * inputBound S n W α k) := by
      have hL := J.L_nonneg
      gcongr
    _ = _ := by ring

/-- One moment: its gap is the moment gap bound plus its frozen fluctuation (Cauchy–Schwarz over the class). -/
private theorem moment_step {T : ℕ} {L : ℝ} (J : FeedbackProgram S T L) (hn : ∀ c, 0 < n c) {b : ℕ}
    (hb : b < T) : momentGap S n W α b ≤ L * momentBound S n W α b + frozenGap S n W α b := by
  let G := execute S n W b
  let H := execute (S.freeze α) n W b
  let c := S.momentClass b
  let μ := fun t : Fin b => moments S n G t
  let a := fun t : Fin b => α t
  let A := ∑ t : Fin b, |α t|
  let M := ∑ t : Fin b, momentGap S n W α t
  let V := ∑ j : Fin b, vectorGap S n W α j
  let U := ∑ j : Fin b, historySize S n H j
  let w := 1 + 2 * A + M
  let P := fun i : Fin (n c) =>
    w + ∑ j, (2 * |history S c H i j| + 1 * |history S c G i j - history S c H i j|)
  let Q := fun i : Fin (n c) => M + ∑ j, |history S c G i j - history S c H i j|
  have hc : (0 : ℝ) < n c := by exact_mod_cast hn c
  have hA : 0 ≤ A := sum_nonneg fun t _ => abs_nonneg _
  have hM : 0 ≤ M := sum_nonneg fun t _ => abs_nonneg _
  have hV : 0 ≤ V := sum_nonneg fun j _ => vectorGap_nonneg W α j
  have hU : 0 ≤ U := sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have hw : 0 ≤ w := by linarith
  have hL := J.L_nonneg
  obtain ⟨hmom, hμ⟩ := moments_gap W α b
  have hd : ∀ i : Fin (n c), 0 ≤ ∑ j, |history S c G i j - history S c H i j| := fun i =>
    sum_nonneg fun j _ => abs_nonneg _
  have hpt : ∀ i : Fin (n c), |S.ψ b μ (history S c G i) - S.ψ b a (history S c H i)| ≤ L * (P i * Q i) := fun i => by
    have h := J.moment b hb μ a (history S c G i) (history S c H i)
    rw [hmom] at h
    have hG : ∑ j, |history S c G i j| ≤
        ∑ j, |history S c H i j| + ∑ j, |history S c G i j - history S c H i j| := by
      rw [← sum_add_distrib]
      exact sum_le_sum fun j _ => by
        linarith [abs_sub_abs_le_abs_sub (history S c G i j) (history S c H i j)]
    have hP : 1 + ∑ t, |μ t| + ∑ t, |a t| + ∑ j, |history S c G i j| + ∑ j, |history S c H i j| ≤ P i := by
      simp only [P, sum_add_distrib, ← mul_sum, one_mul]
      linarith
    calc _ ≤ _ := h
      _ ≤ L * P i * Q i := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hP hL) (add_nonneg hM (hd i))
      _ = _ := mul_assoc _ _ _
  have hsq : Real.sqrt (n c) * Real.sqrt (n c) = n c := Real.mul_self_sqrt hc.le
  have hPn : ‖(WithLp.toLp 2 P : Vec (n c))‖ ≤ Real.sqrt (n c) * (w + 2 * U + V) := by
    have h := norm_le_affine (WithLp.toLp 2 P) (fun j => WithLp.toLp 2 fun i => history S c H i j)
      (fun j => WithLp.toLp 2 fun i => history S c G i j - history S c H i j) hw (by norm_num) zero_le_one
      fun i => (abs_of_nonneg (add_nonneg hw (sum_nonneg fun j _ =>
        add_nonneg (mul_nonneg (by norm_num) (abs_nonneg _)) (mul_nonneg zero_le_one (abs_nonneg _))))).le
    refine h.trans ?_
    calc _ ≤ w * Real.sqrt (n c) + ∑ j : Fin b, (2 * (Real.sqrt (n c) * historySize S n H j) +
          1 * (Real.sqrt (n c) * vectorGap S n W α j)) :=
        add_le_add le_rfl (sum_le_sum fun j _ => add_le_add
          (mul_le_mul_of_nonneg_left (history_norm_le S hn H c j) (by norm_num))
          (mul_le_mul_of_nonneg_left (history_gap W α hn c j) zero_le_one))
      _ = _ := by
        simp only [sum_add_distrib, ← mul_sum]
        ring
  have hQn : ‖(WithLp.toLp 2 Q : Vec (n c))‖ ≤ Real.sqrt (n c) * (M + V) := by
    have h := norm_le_affine (WithLp.toLp 2 Q) (fun j => WithLp.toLp 2 fun i => history S c G i j - history S c H i j)
      (fun j => WithLp.toLp 2 fun i => history S c G i j - history S c H i j) hM zero_le_one le_rfl
      fun i => by
        rw [abs_of_nonneg (add_nonneg hM (hd i))]
        simp
    refine h.trans ?_
    calc _ ≤ M * Real.sqrt (n c) + ∑ j : Fin b, (1 * (Real.sqrt (n c) * vectorGap S n W α j) +
          0 * (Real.sqrt (n c) * vectorGap S n W α j)) :=
        add_le_add le_rfl (sum_le_sum fun j _ => add_le_add
          (mul_le_mul_of_nonneg_left (history_gap W α hn c j) zero_le_one)
          (mul_le_mul_of_nonneg_left (history_gap W α hn c j) le_rfl))
      _ = _ := by
        simp only [zero_mul, add_zero, one_mul, ← mul_sum]
        ring
  have hPQ : ∑ i, P i * Q i ≤ n c * ((w + 2 * U + V) * (M + V)) := by
    refine (sum_mul_le_norm_mul_norm P Q).trans ?_
    calc _ ≤ Real.sqrt (n c) * (w + 2 * U + V) * (Real.sqrt (n c) * (M + V)) :=
          mul_le_mul hPn hQn (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (by linarith))
      _ = _ := by rw [mul_mul_mul_comm, hsq]
  have h1 : |moments S n G b - empiricalAverage S n H c (S.ψ b a)| ≤ L * ((w + 2 * U + V) * (M + V)) := by
    rw [moments_self]
    unfold empiricalAverage
    rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hc, div_le_iff₀ hc]
    calc _ ≤ ∑ i : Fin (n c), |S.ψ b μ (history S c G i) - S.ψ b a (history S c H i)| :=
          abs_sum_le_sum_abs _ _
      _ ≤ ∑ i : Fin (n c), L * (P i * Q i) := sum_le_sum fun i _ => hpt i
      _ ≤ L * (n c * ((w + 2 * U + V) * (M + V))) := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left hPQ hL
      _ = _ := by ring
  have h2 := abs_sub_le (moments S n G b) (empiricalAverage S n H c (S.ψ b a)) (α b)
  have he : L * momentBound S n W α b = L * ((w + 2 * U + V) * (M + V)) := by
    unfold momentBound
    ring
  rw [momentGap, he]
  unfold frozenGap
  linarith

/-- The pathwise gap recursion, quadratic in the running sum of vector and moment gaps. -/
private theorem gap_recursion {T : ℕ} {L K R U : ℝ} (J : FeedbackProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hR0 : 0 ≤ R) (hK : W ∈ operatorEvent S n K)
    (hR : ∀ k < T, Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k)))
    (hU : ∀ k < T, ∑ j : Fin k, historySize S n (execute (S.freeze α) n W k) j ≤ U) {k : ℕ} (hk : k < T) :
    vectorGap S n W α k + momentGap S n W α k ≤
      ((K * R * L + L) * (1 + 2 * ∑ b ∈ range T, |α b| + 2 * U) +
          (K * R * L + L) * ∑ j ∈ range k, (vectorGap S n W α j + momentGap S n W α j)) *
        ∑ j ∈ range k, (vectorGap S n W α j + momentGap S n W α j) + frozenGap S n W α k := by
  have hv := vector_step W α J hn hK0 hK hk (hR k hk)
  have hm := moment_step W α J hn hk
  have hA := sum_fin_le_range (f := fun b => |α b|) hk.le fun b _ => abs_nonneg _
  have hUk := hU k hk
  have hUk0 : 0 ≤ ∑ j : Fin k, historySize S n (execute (S.freeze α) n W k) j :=
    sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have hAk0 := sum_nonneg fun b (_ : b ∈ (univ : Finset (Fin k))) => abs_nonneg (α b)
  unfold inputBound at hv
  unfold momentBound at hm
  simp only [Fin.sum_univ_eq_sum_range (momentGap S n W α), Fin.sum_univ_eq_sum_range (vectorGap S n W α)]
    at hv hm
  rw [sum_add_distrib]
  have hM : 0 ≤ ∑ j ∈ range k, momentGap S n W α j := sum_nonneg fun j _ => abs_nonneg _
  have hV : 0 ≤ ∑ j ∈ range k, vectorGap S n W α j := sum_nonneg fun j _ => vectorGap_nonneg W α j
  set M := ∑ j ∈ range k, momentGap S n W α j
  set V := ∑ j ∈ range k, vectorGap S n W α j
  set Uk := ∑ j : Fin k, historySize S n (execute (S.freeze α) n W k) j
  set Ak := ∑ b : Fin k, |α b|
  set A := ∑ b ∈ range T, |α b|
  have hU0 : 0 ≤ U := hUk0.trans hUk
  have hKRL : 0 ≤ K * R * L := mul_nonneg (mul_nonneg hK0 hR0) J.L_nonneg
  have h1 : (1 + 2 * Ak + M) * (M + V) + M * Uk ≤ (1 + 2 * A + 2 * U + (V + M)) * (V + M) := by
    nlinarith [mul_nonneg (sub_nonneg.2 hA) (add_nonneg hM hV), mul_le_mul_of_nonneg_left hUk hM,
      mul_nonneg hU0 (add_nonneg hM hV), mul_nonneg hV (add_nonneg hM hV)]
  have h2 : (1 + 2 * Ak + 2 * Uk + M + V) * (M + V) ≤ (1 + 2 * A + 2 * U + (V + M)) * (V + M) := by
    nlinarith [mul_nonneg (sub_nonneg.2 hA) (add_nonneg hM hV), mul_le_mul_of_nonneg_right hUk (add_nonneg hM hV)]
  calc _ ≤ K * R * L * ((1 + 2 * Ak + M) * (M + V) + M * Uk) +
        (L * ((1 + 2 * Ak + 2 * Uk + M + V) * (M + V)) + frozenGap S n W α k) := add_le_add hv hm
    _ ≤ K * R * L * ((1 + 2 * A + 2 * U + (V + M)) * (V + M)) +
        (L * ((1 + 2 * A + 2 * U + (V + M)) * (V + M)) + frozenGap S n W α k) :=
      add_le_add (mul_le_mul_of_nonneg_left h1 hKRL)
        (add_le_add (mul_le_mul_of_nonneg_left h2 J.L_nonneg) le_rfl)
    _ = _ := by ring

omit [DecidableEq C] in
private theorem one_sub_div_self_nonpos (hn : ∀ c, 0 < n c) (c : C) : 1 - (n c : ℝ) / n c ≤ 0 := by
  rw [div_self (Nat.cast_ne_zero.2 (hn c).ne'), sub_self]

/-- On the operator event the frozen history sizes are within the moment-free norm budget. -/
private theorem frozen_history_le {T : ℕ} {L K R : ℝ} (J : FeedbackProgram S T L) (hn : ∀ c, 0 < n c)
    (hK : W ∈ operatorEvent S n K)
    (hR : ∀ k < T, Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k))) {k : ℕ} (hk : k ≤ T)
    (j : Fin k) : historySize S n (execute (S.freeze α) n W k) j ≤
      normBudget (S.freeze α) T K (L * (1 + 2 * ∑ b ∈ range T, |α b|)) R j := by
  let P : PropagationAssumptions (S.freeze α) n n W T K (L * (1 + 2 * ∑ b ∈ range T, |α b|)) R 0 :=
    ⟨J.freeze α, fun _ => le_rfl, hn, one_sub_div_self_nonpos hn, by norm_num, hR, hK⟩
  refine le_of_eq_of_le ?_ (execution_norm_bound (S.freeze α) P (j.isLt.trans_le hk))
  simp only [historySize, execute_at (S.freeze α) n W j]
  rfl

/-- On the operator event, while the frozen fluctuations are small, the combined gaps are at most a fixed multiple
    of the frozen fluctuations. -/
theorem freeze_error_bound {T : ℕ} {L K R : ℝ} (J : FeedbackProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hR0 : 0 ≤ R) (hK : W ∈ operatorEvent S n K)
    (hR : ∀ k < T, Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k)))
    (hsmall : (1 + (K * R * L + L) * (1 + 2 * ∑ b ∈ range T, |α b| + 2 * freezeBudget S α T K L R) +
      (K * R * L + L)) ^ T * ∑ j ∈ range T, frozenGap S n W α j ≤ 1) :
    ∑ j ∈ range T, (vectorGap S n W α j + momentGap S n W α j) ≤
      (1 + (K * R * L + L) * (1 + 2 * ∑ b ∈ range T, |α b| + 2 * freezeBudget S α T K L R) +
        (K * R * L + L)) ^ T * ∑ j ∈ range T, frozenGap S n W α j := by
  have hb : ∀ j < T, 0 ≤ normBudget (S.freeze α) T K (L * (1 + 2 * ∑ b ∈ range T, |α b|)) R j := fun j hj =>
    (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)).trans (frozen_history_le W α J hn hK hR le_rfl ⟨j, hj⟩)
  have hU : ∀ k < T, ∑ j : Fin k, historySize S n (execute (S.freeze α) n W k) j ≤
      freezeBudget S α T K L R := fun k hk =>
    (sum_le_sum fun j _ => frozen_history_le W α J hn hK hR hk.le j).trans ((sum_fin_le_range hk.le hb).trans
      (Fin.sum_univ_eq_sum_range _ T).symm.le)
  have hU0 : 0 ≤ freezeBudget S α T K L R := sum_nonneg fun j _ => hb j j.isLt
  have hA : 0 ≤ ∑ b ∈ range T, |α b| := sum_nonneg fun _ _ => abs_nonneg _
  have hB : 0 ≤ K * R * L + L := add_nonneg (mul_nonneg (mul_nonneg hK0 hR0) J.L_nonneg) J.L_nonneg
  exact sum_recursion_bound_quadratic (mul_nonneg hB (by linarith)) hB
    (fun j _ => add_nonneg (vectorGap_nonneg W α j) (abs_nonneg _)) (fun _ _ => abs_nonneg _)
    (fun _ hk => gap_recursion W α J hn hK0 hR0 hK hR hU hk) hsmall

end Path

omit [DecidableEq C] in
/-- Widths with n_c(m) / m → ρ_c > 0 grow and have eventually bounded ratios. -/
theorem widths_of_ratio [Fintype C] {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    (∀ c, Tendsto (fun m => n m c) atTop atTop) ∧
      ∀ᶠ m in atTop, ∀ c d, (n m c : ℝ) / n m d ≤ ∑ c, ∑ d, (ρ c / ρ d + 1) := by
  have hnn : ∀ c d, 0 ≤ ρ c / ρ d + 1 := fun c d => add_nonneg (div_pos (hρ c) (hρ d)).le zero_le_one
  refine ⟨fun c => tendsto_natCast_atTop_iff.1 (Tendsto.num tendsto_natCast_atTop_atTop (hρ c) (hn c)),
    eventually_all.2 fun c => eventually_all.2 fun d => ?_⟩
  have hr : Tendsto (fun m => (n m c : ℝ) / n m d) atTop (𝓝 (ρ c / ρ d)) :=
    ((hn c).div (hn d) (hρ d).ne').congr' ((eventually_gt_atTop 0).mono fun m hm =>
      div_div_div_cancel_right₀ (Nat.cast_pos.2 hm).ne' _ _)
  have hle : ρ c / ρ d + 1 ≤ ∑ c, ∑ d, (ρ c / ρ d + 1) :=
    (single_le_sum (fun d _ => hnn c d) (mem_univ d)).trans
      (single_le_sum (fun c _ => sum_nonneg fun d _ => hnn c d) (mem_univ c))
  filter_upwards [hr.eventually (gt_mem_nhds (lt_add_one _))] with m hm
  exact hm.le.trans hle

/-- The frozen fluctuations vanish: the moment-free master theorem at horizon b, with α frozen below b. -/
theorem frozenGap_cvp [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L : ℝ}
    (J : FeedbackProgram S T L) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    {b : ℕ} (hb : b < T) : CvP (fun m => law S (n m)) (fun m W => frozenGap S (n m) W (S.alpha ρ) b) 0 := by
  let β := fun t => if t < b then S.alpha ρ t else 0
  have h := (netsor_master_vardim_real_deg1_test (S.freeze β) ρ hρ ((J.freeze β).mono hb.le)
    (S.momentClass b) (S.ψ b fun t : Fin b => S.alpha ρ t) (J.moment_frozen hb _) n hn).congr_lim
    (Spec.alpha.eq_1 S ρ b).symm
  have he : ∀ m (W : WIdx S (n m) → ℝ), empiricalAverage (S.freeze β) (n m) (execute (S.freeze β) (n m) W b)
      (S.momentClass b) (S.ψ b fun t : Fin b => S.alpha ρ t) =
      empiricalAverage S (n m) (execute (S.freeze (S.alpha ρ)) (n m) W b) (S.momentClass b)
        (S.ψ b fun t : Fin b => S.alpha ρ t) := fun m W => by
    rw [execute_freeze_congr S (n m) W (β := S.alpha ρ) (fun t ht => by simp [β, ht]) b le_rfl]
    rfl
  have hc := (h.congr he).comp (fun x => |x - S.alpha ρ b|)
    (continuous_abs.comp (continuous_sub_right _)).continuousAt
  rw [sub_self, abs_zero] at hc
  exact hc

/-- **NETSOR⊤+ master theorem at real ratios, by freezing.** For pseudo-Lipschitz moment feedback
    (`FeedbackProgram`, no rank hypothesis; proved members, listed in the header: mean squares, centred squares,
    RMSNorm / LayerNorm with ε > 0, (1 + μ) u), a degree-1 pseudo-Lipschitz test ψ and widths n_c(m) / m → ρ_c > 0,
    the class average of ψ converges in probability to E ψ(Z_ρ) of the program frozen at the limit scalars α, and
    every moment b < T converges in probability to α_b. Not covered: inputs pseudo-Lipschitz in the history. -/
theorem netsor_plus_master_vardim_real_pl [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {T : ℕ} {L Lψ : ℝ} (J : FeedbackProgram S T L) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : Limits.PseudoLipschitz ψ Lψ 1) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c ψ) ∧
    ∀ b < T, CvP (fun m => law S (n m)) (fun m W => moments S (n m) (execute S (n m) W T) b) (S.alpha ρ b) := by
  obtain ⟨hg, hQ⟩ := widths_of_ratio hρ hn
  let Q := ∑ c, ∑ d, (ρ c / ρ d + 1)
  let K := 8 * Real.sqrt (1 + Q)
  let R := Real.sqrt Q
  let α := S.alpha ρ
  let U := freezeBudget S α T K L R
  let Γ := (1 + (K * R * L + L) * (1 + 2 * ∑ b ∈ range T, |α b| + 2 * U) + (K * R * L + L)) ^ T
  let Z := fun m (W : WIdx S (n m) → ℝ) => Γ * ∑ b ∈ range T, frozenGap S (n m) W α b
  let G := fun m => operatorEvent S (n m) K ∩ {W | Z m W ≤ 1}
  have hpos : ∀ᶠ m in atTop, ∀ c, 0 < n m c := eventually_all.2 fun c => (hg c).eventually_gt_atTop 0
  have hop := operator_event_probability S n hpos (hQ.mono fun m hm w => hm _ _)
    fun w => tendsto_atTop_mono (fun m => Nat.le_add_right _ _) (hg (S.source w))
  have hZ : CvP (fun m => law S (n m)) Z 0 := by
    have h := CvP.finset_sum (range T) fun b hb => frozenGap_cvp S ρ hρ J hn (mem_range.1 hb)
    simpa using h.comp (fun x => Γ * x) (continuous_const_mul Γ).continuousAt
  have hG : Tendsto (fun m => law S (n m) (G m)ᶜ) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using hop.add (hZ 1 one_pos))
      (fun _ => zero_le) fun m => (measure_mono fun W hW => ?_).trans (measure_union_le _ _)
    simp only [G, Set.compl_inter, Set.mem_union, Set.mem_compl_iff, Set.mem_ofPred_eq, not_le] at hW ⊢
    exact hW.imp id fun h => h.le.trans (le_abs_self _)
  have hR : ∀ᶠ m in atTop, ∀ k < T,
      Real.sqrt (n m (S.inputClass k)) ≤ R * Real.sqrt (n m (S.outputClass k)) := by
    filter_upwards [hpos, hQ] with m hm hmQ k _
    have hd : (0 : ℝ) < n m (S.outputClass k) := by exact_mod_cast hm _
    rw [← div_le_iff₀ (Real.sqrt_pos.2 hd), ← Real.sqrt_div (Nat.cast_nonneg _)]
    exact Real.sqrt_le_sqrt (hmQ _ _)
  have hbound : ∀ᶠ m in atTop, ∀ W ∈ G m,
      ∑ j ∈ range T, (vectorGap S (n m) W α j + momentGap S (n m) W α j) ≤ Z m W := by
    filter_upwards [hpos, hR] with m hm hmR W hW
    exact freeze_error_bound W α J hm (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _) hW.1
      hmR hW.2
  constructor
  · have hd : CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ -
        empiricalAverage S (n m) (execute (S.freeze α) (n m) W T) c ψ) 0 := by
      have hZ' := hZ.comp (fun x => 2 * |Lψ| * (1 + 2 * U + x) * x) (by fun_prop)
      simp only [add_zero, mul_zero] at hZ'
      refine cvp_zero_of_le_on hZ' hG ((hbound.and (hpos.and hR)).mono fun m hm W hW => ?_)
      obtain ⟨hb, hm, hmR⟩ := hm
      have hcmp := empirical_comparison S (fun _ => le_rfl) hm hm (execute S (n m) W T)
        (execute (S.freeze α) (n m) W T) c ψ hψ (one_sub_div_self_nonpos hm c) (by norm_num)
      have hU : ∑ j, historySize S (n m) (execute (S.freeze α) (n m) W T) j ≤ U :=
        sum_le_sum fun j _ => frozen_history_le W α J hm hW.1 hmR le_rfl j
      have hE : ∑ j, error S (n m) (n m) (execute S (n m) W T) (execute (S.freeze α) (n m) W T) j ≤ Z m W := by
        simp only [error_eq_vectorGap, Fin.sum_univ_eq_sum_range (vectorGap S (n m) W α)]
        exact (sum_le_sum fun j _ => le_add_of_nonneg_right (abs_nonneg _)).trans (hb W hW)
      have hE0 : 0 ≤ ∑ j, error S (n m) (n m) (execute S (n m) W T) (execute (S.freeze α) (n m) W T) j :=
        sum_nonneg fun j _ => by
          rw [error_eq_vectorGap]
          exact vectorGap_nonneg W α j
      have hU0 : 0 ≤ ∑ j, historySize S (n m) (execute (S.freeze α) (n m) W T) j :=
        sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
      simp only [mul_zero, zero_mul, add_zero] at hcmp
      have h1 : 1 + 2 * ∑ j, historySize S (n m) (execute (S.freeze α) (n m) W T) j +
          ∑ j, error S (n m) (n m) (execute S (n m) W T) (execute (S.freeze α) (n m) W T) j ≤
          1 + 2 * U + Z m W := by linarith
      exact hcmp.trans (mul_le_mul (mul_le_mul_of_nonneg_left h1 (by positivity)) hE hE0
        (mul_nonneg (by positivity) (by linarith)))
    have hF := netsor_master_vardim_real_deg1_test (S.freeze α) ρ hρ (J.freeze α) c ψ hψ n hn
    exact ((hd.add hF).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)
  · intro b hb
    have hd : CvP (fun m => law S (n m)) (fun m W => moments S (n m) (execute S (n m) W T) b - α b) 0 := by
      refine cvp_zero_of_le_on hZ hG (hbound.mono fun m hm W hW => ?_)
      rw [moments_execute S (n m) W hb.le]
      refine le_trans ?_ (hm W hW)
      exact (le_add_of_nonneg_left (vectorGap_nonneg W α b)).trans
        (single_le_sum (f := fun j => vectorGap S (n m) W α j + momentGap S (n m) W α j)
          (fun j _ => add_nonneg (vectorGap_nonneg W α j) (abs_nonneg _)) (mem_range.2 hb))
    exact ((hd.add (CvP.const (α b))).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)

section Witness

/-- Mean-square moment feedback through a fresh matrix: A·tanh 1 twice, then Bᵀ applied to the constant vector μ_1,
    where moment 1 is the class-true mean square of u_0. -/
def feedbackSpec : Spec Bool where
  M := 2
  source := fun _ => false
  target := fun _ => true
  mat := fun k => if k = 2 then 1 else 0
  tr := fun k => decide (k = 2)
  σ := fun _ => 1
  φ := fun k μ _ => if h : 1 < k then μ ⟨1, h⟩ else Real.tanh 1
  ψ := fun _ _ u => ∑ j, u j ^ 2
  momentClass := fun _ => true

private theorem feedbackSpec_feedback (T : ℕ) : FeedbackProgram feedbackSpec T 1 := by
  refine ⟨zero_le_one, fun k _ μ μ' u v => ?_, fun _ _ => momentFeedback_sum_sq⟩
  have hu := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hμ := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b - μ' b)
  have h1 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b)
  have h2 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ' b)
  have h3 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (v j)
  simp only [feedbackSpec, one_mul]
  split_ifs with h
  · have hs := single_le_sum (f := fun b => |μ b - μ' b|) (fun b _ => abs_nonneg _) (mem_univ ⟨1, h⟩)
    nlinarith [mul_nonneg (add_nonneg (add_nonneg h1 h2) h3) hμ, mul_nonneg (add_nonneg h1 h2) hu]
  · rw [sub_self, abs_zero]
    positivity

/-- Up to instruction 0 the frozen `feedbackSpec` runs the stage recursion of `tanhSpec`. -/
private theorem feedbackSpec_stage_one (ρ : Bool → ℝ) (β : ℕ → ℝ) :
    (feedbackSpec.freeze β).stage ρ 1 = tanhSpec.stage ρ 1 := by
  simp only [Spec.stage, Stage.step]
  congr 1
  · funext i j
    by_cases h : (i = 0 ∧ j ≤ 0) ∨ (j = 0 ∧ i ≤ 0)
    · obtain ⟨rfl, rfl⟩ : i = 0 ∧ j = 0 := by omega
      simp [Stage.input, Spec.rowInput, Spec.freeze, Spec.sameClass, Spec.hatScale, Spec.inputClass, feedbackSpec,
        tanhSpec]
    · simp only [h, ite_false]

private theorem integral_sq_gaussianReal (v : NNReal) : ∫ x, x ^ 2 ∂gaussianReal 0 v = v := by
  have hv := variance_id_gaussianReal (μ := 0) (v := v)
  rw [variance_eq_integral measurable_id.aemeasurable] at hv
  simpa [integral_id_gaussianReal] using hv

/-- α_1 = E H² = tanh² 1 for H ~ N(0, tanh² 1), at every positive ratio. -/
private theorem feedbackSpec_alpha_one (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    feedbackSpec.alpha ρ 1 = Real.tanh 1 ^ 2 := by
  have hi : ∫ x, x ^ 2 ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal = Real.tanh 1 ^ 2 := by
    rw [integral_sq_gaussianReal, Real.coe_toNNReal _ (sq_nonneg _)]
  rw [Spec.alpha.eq_1, ← hi, ← tanh_expect_one ρ hρ _ (continuous_pow 2), Spec.realLimit, Stage.expect,
    feedbackSpec_stage_one]
  congr 1
  funext h
  unfold Spec.realRow
  rw [feedbackSpec_stage_one]
  simp [Spec.row, Spec.freeze, feedbackSpec, Spec.outputClass]
  rfl

/-- Z_2 has no correction (B has no reverse use) and hat variance (ρ_true / ρ_false) α_1², so its class-false
    energy limit is that variance. -/
private theorem feedbackSpec_energy_limit (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit (T := 3) ρ false (fun u => u 2 * u 2) =
      ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 := by
  set S := feedbackSpec.freeze (feedbackSpec.alpha ρ)
  have hcoef : (S.stage ρ 2).coefVec S ρ 2 = 0 := by
    have hb : (S.stage ρ 2).cross S 2 = 0 := funext fun i => by
      fin_cases i
      all_goals simp [Stage.cross, Spec.reverse, S, Spec.freeze, feedbackSpec]
    rw [Stage.coefVec, hb, Matrix.mulVec_zero, smul_zero]
  have hrow : ∀ h : EuclideanSpace ℝ (Fin 3), S.realRow ρ 3 false h 2 = h 2 := fun h => by
    have ho : S.outputClass (2 : Fin 3) = false := by simp [Spec.outputClass, S, Spec.freeze, feedbackSpec]
    simp only [Spec.realRow, ho, ↓reduceIte]
    change S.row _ _ 3 (Fin.last 2) = _
    rw [Spec.row, Fin.snoc_last]
    simp [Spec.stage_succ_coef, hcoef, padHats]
  have hcov : (S.stage ρ 3).hatCov 3 2 2 = ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 := by
    change (S.stage ρ (2 + 1)).cov 2 2 = _
    rw [S.stage_succ_cov_new ρ 2 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Stage.expect, Stage.input, Spec.rowInput, Spec.sameClass, Spec.hatScale, Spec.inputClass, S, Spec.freeze,
      feedbackSpec, sq]
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) (i := 2)
    (S.stage_posSemidef ρ ((feedbackSpec_feedback 3).freeze _) hρ (k := 3) le_rfl)
  have hm := integral_map (μ := multivariateGaussian 0 ((S.stage ρ 3).hatCov 3)) hmp.measurable.aemeasurable
    (f := fun x : ℝ => x ^ 2) (continuous_pow 2).aestronglyMeasurable
  simp only [hmp.map_eq, WithLp.ofLp_zero, Pi.zero_apply] at hm
  have hnn : 0 ≤ (S.stage ρ 3).hatCov 3 2 2 := by
    rw [hcov]
    exact mul_nonneg (div_pos (hρ true) (hρ false)).le (sq_nonneg _)
  simp only [Spec.realLimit, hrow, ← sq]
  rw [← hcov, ← hm, integral_sq_gaussianReal, Real.coe_toNNReal _ hnn]

/-- **Mean-square moment feedback at real ratios.** At (ρ_false, ρ_true) = (√2, 1) moment 1 of `feedbackSpec` is
    the class mean square of Z_0, input 2 is that moment alone and is multiplied by a fresh Bᵀ: the class-false energy
    of Z_2 converges in probability to (ρ_true / ρ_false) α_1² = tanh⁴ 1 / √2 > 0. -/
theorem moment_feedback_real_ratio_instance (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (tanhRatio c))) :
    CvP (fun m => law feedbackSpec (n m))
      (fun m W => empiricalAverage feedbackSpec (n m) (execute feedbackSpec (n m) W 3) false fun u => u 2 ^ 2)
      (Real.tanh 1 ^ 4 / Real.sqrt 2) ∧ 0 < Real.tanh 1 ^ 4 / Real.sqrt 2 := by
  have ht : 0 < Real.tanh 1 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_pos (Real.sinh_pos_iff.2 one_pos) (Real.cosh_pos 1)
  refine ⟨?_, div_pos (pow_pos ht 4) (Real.sqrt_pos.2 two_pos)⟩
  have h := (netsor_plus_master_vardim_real_pl feedbackSpec tanhRatio tanhRatio_pos
    (feedbackSpec_feedback 3) false _ (pseudoLipschitz_mul_coord 2 2) n hn).1
  rw [feedbackSpec_energy_limit tanhRatio tanhRatio_pos, feedbackSpec_alpha_one tanhRatio tanhRatio_pos] at h
  simp_rw [sq] at h ⊢
  convert h using 1
  simp only [tanhRatio, ite_true, Bool.false_eq_true, ite_false]
  ring

end Witness

#print axioms FeedbackProgram.freeze
#print axioms FeedbackProgram.moment_frozen
#print axioms moments_congr
#print axioms moments_execute
#print axioms execute_freeze_congr
#print axioms sum_recursion_bound_quadratic
#print axioms freeze_error_bound
#print axioms widths_of_ratio
#print axioms frozenGap_cvp
#print axioms netsor_plus_master_vardim_real_pl
#print axioms error_eq_vectorGap
#print axioms moment_feedback_real_ratio_instance
#print axioms InputFeedback.mono
#print axioms MomentFeedback.mono
#print axioms InputFeedback.const_mul
#print axioms inputFeedback_one_add_mul
#print axioms inputFeedback_mul_bounded
#print axioms inputFeedback_scale
#print axioms inputFeedback_centre_scale
#print axioms invSqrt_abs_le
#print axioms invSqrt_lipschitz
#print axioms momentFeedback_sq
#print axioms momentFeedback_coord_sq
#print axioms momentFeedback_centred_sq
#print axioms momentFeedback_sum_sq

end TensorEngine.VardimReal
