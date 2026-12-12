import TensorEngine.Proofs.ParamControlled.ExternalOsc
import TensorEngine.Proofs.Programs.NonSmooth.ClassA

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth Finset

/-- Polynomial bounds and measurability are preserved by composition. -/
lemma pb_comp_pb {k d : ℕ} {f : Fin d → (Fin k → ℝ) → ℝ} {g : (Fin d → ℝ) → ℝ}
    (hf : ∀ i, PB (f i)) (hg : PB g) : PB (fun ξ => g (fun i => f i ξ)) := by
  choose hm C q hC hb using hf
  obtain ⟨hg, B, r, hB, hbg⟩ := hg
  let A := ∑ i, C i
  let Q := ∑ i, q i
  have hA : 0 ≤ A := sum_nonneg fun i _ => hC i
  refine ⟨hg.comp (measurable_pi_iff.2 hm), B * (1 + A)^r, Q * r, by positivity, fun ξ => ?_⟩
  have hv : ‖fun i => f i ξ‖ ≤ A * (1 + ‖ξ‖)^Q :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i)
        (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  have h1 : 1 + ‖fun i => f i ξ‖ ≤ (1 + A) * (1 + ‖ξ‖)^Q := by
    have : (1 : ℝ) ≤ (1 + ‖ξ‖)^Q := one_le_pow₀ (one_le_one_add_norm ξ)
    linarith
  calc
    |g fun i => f i ξ| ≤ B * (1 + ‖fun i => f i ξ‖)^r := hbg _
    _ ≤ B * ((1 + A) * (1 + ‖ξ‖)^Q)^r := by gcongr
    _ = B * (1 + A)^r * (1 + ‖ξ‖)^(Q * r) := by rw [mul_pow, ← pow_mul, mul_assoc]

/-- TP III parameter control and regularity at the limit parameter imply joint local regularity and polynomial row growth. -/
theorem localRegAt_of_paramControl {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    {m₀ : Fin a → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ}
    (hm : Measurable (Function.uncurry f)) (hctrl : ParamControl f m₀)
    (hF : RegAt (f m₀) z) : LocalRegAt f m₀ z := by
  obtain ⟨g, C, q, hg0, hg, hC, hdom⟩ := hctrl
  obtain ⟨⟨B, r, hB, hbound⟩, hcont⟩ := hF
  refine ⟨hm, ?_, ?_⟩
  · have happ : Continuous fun p : (Fin a → ℝ) × (Fin a → ℝ) => Fin.append p.1 p.2 := by
      refine continuous_pi fun i => Fin.addCases (fun b => ?_) (fun c => ?_) i
      · simpa only [Function.comp_def, Fin.append_left] using (continuous_apply b).comp continuous_fst
      · simpa only [Function.comp_def, Fin.append_right] using (continuous_apply c).comp continuous_snd
    filter_upwards [hcont] with ξ hξ
    have hs := continuousAt_stacked_of_paramCtrl hg0 hg
      (fun u => show |C * (1 + ‖u‖)^q| ≤ C * (1 + ‖u‖)^q by rw [abs_of_nonneg (by positivity)])
      hdom hξ
    have heq : (stacked f ∘ fun p : (Fin a → ℝ) × (Fin a → ℝ) => Fin.append p.1 p.2)
        = Function.uncurry f := by
      funext p
      exact stacked_append f p.1 p.2
    rw [← heq]
    exact hs.comp (x := (m₀, z ξ)) happ.continuousAt
  · have hgsmall : ∀ᶠ m in 𝓝 m₀, |g m| < 1 := by
      exact hg.abs.eventually_lt continuousAt_const (by simp [hg0])
    obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff.1 (hdom.and hgsmall)
    refine ⟨δ / 2, by positivity, C + B, max q r, by positivity, ?_⟩
    intro m u hu
    have hnear : dist m m₀ < δ := by rw [dist_eq_norm]; linarith
    obtain ⟨hd, hs⟩ := hball hnear
    have hg1 : g m ≤ 1 := (le_abs_self _).trans hs.le
    have hdiff := (hd u).trans (mul_le_of_le_one_left (by positivity) hg1)
    calc
      |f m u| ≤ |f m u - f m₀ u| + |f m₀ u| := by
        simpa only [sub_add_cancel] using abs_add_le (f m u - f m₀ u) (f m₀ u)
      _ ≤ C * (1 + ‖u‖)^q + B * (1 + ‖u‖)^r := add_le_add hdiff (hbound u)
      _ ≤ (C + B) * (1 + ‖u‖)^(max q r) := by
        rw [add_mul]
        exact add_le_add (bnd_mono u hC le_rfl (le_max_left _ _))
          (bnd_mono u hB le_rfl (le_max_right _ _))

/-- Programs with jointly pseudo-Lipschitz input and moment maps belong to global class A. -/
theorem classA_of_jointPL {M : ℕ} (p : Spec M) (hφ : JointPL p.φ) (hψ : JointPL p.ψ) :
    p.Global := by
  have reg {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPL f) (a : ℕ) :
      Measurable (stacked (f a)) ∧ ∀ pt : (Fin a → ℝ) → Fin (a + a) → ℝ, RegAt (stacked (f a)) pt := by
    obtain ⟨L, q, h⟩ := hf a
    exact ⟨h.continuous.measurable, fun pt => ⟨(PB.of_pl h).2, ae_of_all _ fun _ => h.continuous.continuousAt⟩⟩
  exact ⟨fun a => (reg hφ a).1, fun b => (reg hψ b).1,
    fun a _ => (reg hφ a).2 _, fun b _ => (reg hψ b).2 _⟩

end TensorEngine.Programs.GenX.ParamControlled
