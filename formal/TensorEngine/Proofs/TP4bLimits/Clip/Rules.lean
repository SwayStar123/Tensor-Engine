import TensorEngine.Proofs.TP4bLimits.NT.Limit

open scoped BigOperators
open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

variable {H d B : ℕ}

abbrev Threshold (H : ℕ) := Layer H → {θ : ℝ // 0 < θ}

/-- The optional threshold is expressed in width-normalized Frobenius units. -/
inductive Rule (H : ℕ) where
  | unscaled
  | update (threshold : Option (Threshold H))
  | current (threshold : Option (Threshold H))

def normDivisor (θ : Option (Threshold H)) (l : Layer H) (r : ℝ) : ℝ :=
  match θ with
  | none => r
  | some v => max r (v l).val / (v l).val

theorem continuous_normDivisor (θ : Option (Threshold H)) (l : Layer H) :
    Continuous (normDivisor θ l) := by
  cases θ with
  | none => exact continuous_id
  | some v => exact (continuous_id.max continuous_const).div_const (v l).val

theorem clip_divisor_pos (θ : Threshold H) (l : Layer H) (r : ℝ) :
    0 < normDivisor (some θ) l r :=
  div_pos ((θ l).property.trans_le (le_max_right r (θ l).val)) (θ l).property

/-- The clipped update has exactly the smaller of its original norm and the threshold. -/
theorem clipped_norm (θ : Threshold H) (l : Layer H) (r : ℝ) :
    r / normDivisor (some θ) l r = min r (θ l).val := by
  change r / (max r (θ l).val / (θ l).val) = _
  rcases le_total r (θ l).val with h | h
  · rw [max_eq_right h, div_self (θ l).property.ne', div_one, min_eq_left h]
  · rw [max_eq_left h, min_eq_right h]
    have hr := (θ l).property.trans_le h
    field_simp [hr.ne', (θ l).property.ne'] <;> ring

/- [TP4b:2410–2417] “if we are doing update clipping, then calculate additionally
$\nu \gets \min(\nu, \theta^l)$ where $\theta^l$ is a threshold hyperparameter for layer $l$.”
Take width and input dimension one, Gaussian weights, identity activation, constant PL update Q = 2,
unit rate, zero decay and threshold 1. On every draw the one-entry update has Frobenius norm 2. -/
theorem printed_clip_exceeds_threshold : (2 : ℝ) / min 2 1 > 1 := by norm_num [min_def]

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
  | .update θ => normDivisor θ l updateNorm
  | .current θ => normDivisor θ l weightNorm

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

/-- Scalar multiplier for clipping in RMS units. -/
def engineMultiplier (threshold rms : ℝ) : ℝ := threshold / max rms threshold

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

/-- The RMS multiplier for one frozen NT tensor converges at fixed error history. -/
theorem engine_clip_limit {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : Fin (T+1)) (χ : Fin (s.val+1) → Rows B)
    (l : Layer H) (θ : ℝ) (hθ : 0 < θ)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (Programs.OuterAS.primitiveLaw H (d+1) n)) :
    let q := Real.sqrt ((∫ v, NT.response R.Q l s.val χ v ^ 2 ∂NT.tangent H T φ ξ ρ l) /
      (if l.val = 0 then (d : ℝ) else 1))
    ∀ᵐ ω ∂μ, Tendsto (fun n => engineMultiplier θ (Real.sqrt (layerMeanSq
      (fun e => NT.response R.Q l s.val χ (NT.baseTangent (T := T) φ ξ ρ (Z n ω) e)) l)))
      atTop (𝓝 (engineMultiplier θ q)) := by
  intro q
  let F : NT.SiteValues T B → ℝ := fun v => NT.response R.Q l s.val χ v ^ 2
  have hF : NT.SitePL F := (NT.response_tests (T := T) R l s.val (hs.optimizer l s.val) χ).2
  have hsum := NT.jacobian_ket φ ξ hs.diff hs.derivative ρ l F hF Z hZ
  have hcont : Continuous (engineMultiplier θ) :=
    continuous_const.div (continuous_id.max continuous_const) fun r =>
      (hθ.trans_le (le_max_right r θ)).ne'
  let k : ℝ := if l.val = 0 then (d : ℝ) else 1
  filter_upwards [hsum] with ω hw
  have henergy : Tendsto (fun n => layerMeanSq
      (fun e => NT.response R.Q l s.val χ (NT.baseTangent (T := T) φ ξ ρ (Z n ω) e)) l)
      atTop (𝓝 ((∫ v, F v ∂NT.tangent H T φ ξ ρ l) / k)) := by
    apply (hw.div_const k).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    rw [layerMeanSq, div_div, layer_entry_count]
  exact (hcont.tendsto q).comp henergy.sqrt

end TensorEngine.TP4bLimits.Clip
