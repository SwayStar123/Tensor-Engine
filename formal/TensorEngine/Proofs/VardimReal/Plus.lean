/- NETSOR⊤+ at real width ratios, by freezing: every moment read by an input is replaced by its deterministic limit
   α_b (`Spec.alpha`), computed causally from the real-ratio recursion of the frozen (moment-free) program; the
   master theorem is `netsor_plus_master_vardim_real_feedback_pl` (VardimPL/PlusMaster.lean). The ℓ¹ feedback class
   `FeedbackProgram` (inputs `InputFeedback`, moment maps `MomentFeedback`) is jointly pseudo-Lipschitz of degree 1
   (`FeedbackProgram.toPL`); its proved members: (1 + μ_a) u_j (`inputFeedback_one_add_mul`), RMSNorm u_j g(μ_b) and
   LayerNorm (u_j - μ_a) g(μ_b) for bounded Lipschitz g (`inputFeedback_scale`, `inputFeedback_centre_scale`;
   g = 1 / √(max μ 0 + ε), ε > 0, by `invSqrt_abs_le`, `invSqrt_lipschitz`), u_j², (u_j - μ_a)² and Σ u_j²
   (`momentFeedback_coord_sq`, `momentFeedback_centred_sq`, `momentFeedback_sum_sq`). -/
import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimReal.RealRecursion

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

/-- Pseudo-Lipschitz moment feedback: every input σ_k φ_k is `InputFeedback`, every moment map `MomentFeedback`.
Jointly pseudo-Lipschitz of degree 1 (`FeedbackProgram.toPL`). -/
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
  inputFeedback_mul_bounded b (coord_lipschitz j) rfl hB hg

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

/-- A `MomentFeedback` map is jointly pseudo-Lipschitz of degree 1, constant `2 L k (1 + 2k)`. -/
theorem MomentFeedback.toPL {k : ℕ} {g : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} (h : MomentFeedback g L)
    (hL : 0 ≤ L) : Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      g (fun b => v (Fin.castAdd k b)) (fun c => v (Fin.natAdd k c))) (2 * L * k * (1 + 2 * k)) 1 := fun v v' => by
  have hs : ∀ (e : Fin k → Fin (k + k)) (w : Fin (k + k) → ℝ), ∑ j, |w (e j)| ≤ k * ‖w‖ := fun e w => by
    simpa using Limits.sum_abs_comp_le e w 0
  have h1 := hs (Fin.castAdd k) v
  have h2 := hs (Fin.castAdd k) v'
  have h3 := hs (Fin.natAdd k) v
  have h4 := hs (Fin.natAdd k) v'
  have h5 := Limits.sum_abs_comp_le (Fin.castAdd k) v v'
  have h6 := Limits.sum_abs_comp_le (Fin.natAdd k) v v'
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hw : 1 + ∑ t, |v (Fin.castAdd k t)| + ∑ t, |v' (Fin.castAdd k t)| + ∑ j, |v (Fin.natAdd k j)| +
      ∑ j, |v' (Fin.natAdd k j)| ≤ (1 + 2 * k) * (1 + ‖v‖ + ‖v'‖) := by
    nlinarith [norm_nonneg v, norm_nonneg v', mul_nonneg hk (norm_nonneg v), mul_nonneg hk (norm_nonneg v')]
  have hd : 0 ≤ ∑ t, |v (Fin.castAdd k t) - v' (Fin.castAdd k t)| + ∑ j, |v (Fin.natAdd k j) - v' (Fin.natAdd k j)| :=
    by positivity
  calc _ ≤ _ := h _ _ _ _
    _ ≤ L * ((1 + 2 * k) * (1 + ‖v‖ + ‖v'‖)) * (2 * k * ‖v - v'‖) := by
      gcongr
      linarith
    _ = _ := by ring

/-- An `InputFeedback` map is a `MomentFeedback` map with the same constant. -/
theorem InputFeedback.momentFeedback {k : ℕ} {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} (h : InputFeedback f L)
    (hL : 0 ≤ L) : MomentFeedback f L := fun μ μ' u v => by
  have h1 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b)
  have h2 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ' b)
  have h3 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j)
  have h4 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (v j)
  have hd := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hm := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b - μ' b)
  refine (h μ μ' u v).trans ?_
  nlinarith [mul_nonneg hL (mul_nonneg (add_nonneg h3 h4) hd), mul_nonneg hL (mul_nonneg h3 hm),
    mul_nonneg hL (mul_nonneg (add_nonneg (add_nonneg h1 h2) h4) hd)]

omit [DecidableEq C] in
variable {S} in
/-- The ℓ¹ feedback class is jointly pseudo-Lipschitz of degree 1, constant `2 L T (1 + 2T)`. -/
theorem FeedbackProgram.toPL {T : ℕ} {L : ℝ} (J : FeedbackProgram S T L) :
    FeedbackPLProgram S T (2 * L * T * (1 + 2 * T)) 1 := by
  have hL := J.L_nonneg
  have hmono : ∀ k < T, |2 * L * k * (1 + 2 * k)| ≤ 2 * L * T * (1 + 2 * T) := fun k hk => by
    have hk : (k : ℝ) ≤ T := by exact_mod_cast hk.le
    rw [abs_of_nonneg (by positivity)]
    gcongr
  exact ⟨by positivity, fun k hk => Limits.PseudoLipschitz.mono
      (((J.input k hk).momentFeedback hL).toPL hL) (hmono k hk) le_rfl,
    fun b hb => Limits.PseudoLipschitz.mono ((J.moment b hb).toPL hL) (hmono b hb) le_rfl⟩

/-- The limit scalars: α_b = E ψ_b(α_{<b}; Z) under the real-ratio recursion of the program frozen at α_{<b}. -/
def Spec.alpha (ρ : C → ℝ) (b : ℕ) : ℝ :=
  (S.freeze fun t => if t < b then Spec.alpha ρ t else 0).realLimit ρ (S.momentClass b)
    (S.ψ b fun t : Fin b => Spec.alpha ρ t)
termination_by b
decreasing_by
  all_goals simp_wf
  all_goals omega

#print axioms FeedbackProgram.toPL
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
