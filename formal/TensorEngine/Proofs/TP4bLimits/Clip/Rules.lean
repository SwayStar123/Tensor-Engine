import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.SchedulesWd

open scoped BigOperators
open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

variable {H d B : ℕ}

/-- The optional threshold caps the divisor in the printed TP4b rule [eq:update_eqn_grad_clip]. -/
inductive Rule (H : ℕ) where
  | unscaled
  | update (threshold : Option (Layer H → ℝ))
  | current (threshold : Option (Layer H → ℝ))

def cap (θ : Option (Layer H → ℝ)) (l : Layer H) (r : ℝ) : ℝ :=
  match θ with
  | none => r
  | some v => min r (v l)

def Rule.exponent (mode : Rule H) (p : AbcdParam (H+1)) (l : Layer H) : ℝ :=
  match mode with
  | .unscaled => 0
  | .update _ => NT.countExponent l
  | .current _ => NT.countExponent l - p.b l

def Rule.param (mode : Rule H) (p : AbcdParam (H+1)) : AbcdParam (H+1) :=
  { p with c := fun l => p.c l - mode.exponent p l }

def Rule.divisor (mode : Rule H) (l : Layer H) (updateNorm weightNorm : ℝ) : ℝ :=
  match mode with
  | .unscaled => 1
  | .update θ => cap θ l updateNorm
  | .current θ => cap θ l weightNorm

/-- Both Frobenius norms are measured on the actual finite tensors [TP4b:2410–2417,2549–2555]. -/
def Rule.finite (mode : Rule H) (p : AbcdParam (H+1)) : Divisor H d :=
  fun n _ w u l =>
    let scale := (n : ℝ) ^ mode.exponent p l
    scale * mode.divisor l (Real.sqrt (layerSum (fun e => u e ^ 2) l) / scale)
      (Real.sqrt (layerSum (fun e => w e ^ 2) l) / scale)

/-- Adding the norm exponent recovers the original physical learning rate [defn:NTPgradclip, defn:muPgradclip, defn:muPgradclip2]. -/
theorem effective_step (mode : Rule H) (p : AbcdParam (H+1)) (l : Layer H)
    (n : ℕ) (hn : 0 < n) (ν : ℝ) :
    (n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) /
        ((n : ℝ) ^ mode.exponent p l * ν) =
      (n : ℝ) ^ (-(p.a l + p.c l)) / ν := by
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hexp : -((mode.param p).a l + (mode.param p).c l) =
      mode.exponent p l + -(p.a l + p.c l) := by
    change -(p.a l + (p.c l - mode.exponent p l)) = _
    ring
  rw [hexp, Real.rpow_add hn']
  exact mul_div_mul_left _ _ (ne_of_gt (Real.rpow_pos_of_pos hn' (mode.exponent p l)))

/-- Converting the optimizer group's decay coefficient gives the TP4b per-step shrink [TP4b:2341]. -/
theorem coupled_decay_scale (c : ℝ) (n : ℕ) (hn : 0 < n) (η lwd : ℝ) (hη : η ≠ 0) :
    (η * (n : ℝ) ^ (-c)) * (lwd / η * (n : ℝ) ^ c) = lwd := by
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hc : (n : ℝ) ^ c ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos hn' c)
  rw [Real.rpow_neg hn'.le c]
  calc
    _ = (lwd / η * η) * ((n : ℝ) ^ c * ((n : ℝ) ^ c)⁻¹) := by ring
    _ = lwd := by rw [div_mul_cancel₀ _ hη, mul_inv_cancel₀ hc, mul_one]

/-- The engine's default radius sets q = 0 in its certified coupled decay exponent [TP4b:2336–2344]. -/
theorem default_decay_exponent (N c : ℝ) (hN : 0 < N) :
    (N ^ (0 : ℝ)) ^ 2 / N ^ (-c) = N ^ c := by
  simpa using SchedWd.scaling N 0 (-c) hN

/-- The whole-tensor RMS multiplier used by Clipped.execute in update_norms.py. -/
def engineMultiplier (threshold rms : ℝ) : ℝ := (max 1 (rms / threshold))⁻¹

/-- Only the input layer has an entry-count factor independent of width. -/
private theorem layer_entry_count {n : ℕ} (l : Layer H) :
    layerSum (d := d) (n := n) (fun _ => 1) l =
      (n : ℝ) ^ (2 * NT.countExponent l) * (if l.val = 0 then (d : ℝ) else 1) := by
  have hhalf : (2 : ℝ) * (1 / 2) = 1 := by norm_num
  by_cases h₀ : l.val = 0
  · rw [layerSum, dif_pos h₀, NT.countExponent, if_pos (Or.inl h₀), if_pos h₀,
      hhalf, Real.rpow_one]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  by_cases hm : l.val ≤ H
  · have hlast : l ≠ Fin.last (H+1) := by
      intro heq
      have hv : l.val = H+1 := congrArg Fin.val heq
      omega
    have hboundary : ¬ (l.val = 0 ∨ l = Fin.last (H+1)) := fun h => h.elim h₀ hlast
    rw [layerSum, dif_neg h₀, dif_pos hm, NT.countExponent, if_neg hboundary, if_neg h₀,
      mul_one (2 : ℝ), Real.rpow_two, pow_two]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  · have hlast : l = Fin.last (H+1) := by
      apply Fin.ext
      change l.val = H+1
      have hlt : l.val < H+1+1 := l.isLt
      omega
    rw [layerSum, dif_neg h₀, dif_neg hm, NT.countExponent, if_pos (Or.inr hlast), if_neg h₀,
      hhalf, Real.rpow_one, mul_one]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]

/-- The frozen NT update supplies the actual entrywise RMS in the Clipped.execute multiplier. -/
theorem engine_clip_limit {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : Fin (T+1)) (χ : Fin (s.val+1) → Rows B)
    (l : Layer H) (θ : ℝ) (hθ : 0 < θ)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (Programs.OuterAS.primitiveLaw H (d+1) n)) :
    let q := Real.sqrt ((∫ v, NT.response R.Q l s.val χ v ^ 2 ∂NT.tangent H T φ ξ ρ l) /
      (if l.val = 0 then (d : ℝ) else 1))
    (∀ᵐ ω ∂μ, Tendsto (fun n => engineMultiplier θ (Real.sqrt (layerMeanSq
      (fun e => NT.response R.Q l s.val χ (NT.baseTangent (T := T) φ ξ ρ (Z n ω) e)) l)))
      atTop (𝓝 (engineMultiplier θ q))) ∧
      (q ≤ θ → engineMultiplier θ q = 1) ∧ (θ < q → engineMultiplier θ q = θ / q) := by
  intro q
  refine ⟨?_, ?_, ?_⟩
  · let F : NT.SiteValues T B → ℝ := fun v => NT.response R.Q l s.val χ v ^ 2
    have hF : NT.SitePL F := (NT.response_tests (T := T) R l s.val (hs.optimizer l s.val) χ).2
    obtain ⟨A, hA⟩ := NT.jacobian_readout φ ξ R hs ρ l F hF
    have hket := NT.jacobian_ket φ ξ R hs ρ l F hF A hA
    have hcont : Continuous (engineMultiplier θ) := by
      have hmax : Continuous (fun r : ℝ => max 1 (r / θ)) :=
        continuous_const.max (continuous_id.div_const θ)
      exact hmax.inv₀ fun r => ne_of_gt (lt_of_lt_of_le zero_lt_one (le_max_left 1 (r / θ)))
    let k : ℝ := if l.val = 0 then (d : ℝ) else 1
    filter_upwards [A.ae Z hZ] with ω hw
    have henergy : Tendsto (fun n => layerMeanSq
        (fun e => NT.response R.Q l s.val χ (NT.baseTangent (T := T) φ ξ ρ (Z n ω) e)) l)
        atTop (𝓝 (A.ket / k)) := by
      apply (hw.div_const k).congr'
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      rw [hA n hn (Z n ω), layerMeanSq, div_div, layer_entry_count]
    rw [hket] at henergy
    exact (hcont.tendsto q).comp henergy.sqrt
  · intro hq
    have hr : q / θ ≤ 1 := (div_le_iff₀ hθ).2 (by simpa only [one_mul] using hq)
    rw [engineMultiplier, max_eq_left hr, inv_one]
  · intro hq
    have hr : 1 < q / θ := (lt_div_iff₀ hθ).2 (by simpa only [one_mul] using hq)
    rw [engineMultiplier, max_eq_right hr.le, inv_div]

end TensorEngine.TP4bLimits.Clip
