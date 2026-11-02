/- The probabilistic side for the iid network law `netLawD 2`: the initialization event of p8 (1.5) fails with
   probability at most an explicit O(1/n) bound, hence → 0 (p8 Lemma 1, from UniformInTime's event pieces via the
   law of the coordinates), the initial output → 0, and the fixed-time Adam limit (`adam_out_limit_netLaw` at
   horizon T = t) for the squared loss. -/
import TensorEngine.Proofs.NetLaw.Adam
import TensorEngine.Proofs.UniformInTime.Adam.Update
import TensorEngine.Proofs.UniformInTime.OrderOneEvent

open MeasureTheory Filter
open scoped Topology Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh TensorEngine.Programs TensorEngine.Programs.GenX

/-- The fixed-time Adam limit of the executed output at step t (`adam_out_limit_netLaw` at horizon T = t). -/
def adamLimit (c : AdamMlp.Cfg) (t : ℕ) : ℝ :=
  ∫ ξ, AdamMlp.vv c (AdamMlp.uStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ)
      (AdamMlp.zStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ) t
    * c.act (AdamMlp.h2 c (AdamMlp.uStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ)
      (AdamMlp.zStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ) t) ∂(stdPi (AdamMlp.K t))

/-- The squared loss satisfies the regularity of the fixed-time Adam limit. -/
lemma reg_cfg {η β₁ β₂ ε y : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (hε : 0 < ε) : AdamMlp.Reg (cfg η β₁ β₂ ε y) where
  act := lip_tanh
  dact := lip_dtanh
  dl := loss_lip y
  actB := ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩
  dactB := ⟨1, fun x => by
    have h1 := tanh_sq_le_one x
    have h2 := sq_nonneg (Real.tanh x)
    show |1 - Real.tanh x ^ 2| ≤ 1
    rw [abs_le]
    constructor <;> linarith⟩
  β₂pos := hβ₂
  β₂lt := hβ₂'
  εpos := hε

/-- The executed output converges to `adamLimit` at every fixed step. -/
theorem fixed_time {η β₁ β₂ ε y : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (t : ℕ) :
    CvP (fun n => netLawD 2 n) (fun _ θ₀ => out (traj η β₁ β₂ ε y θ₀ t))
      (adamLimit (cfg η β₁ β₂ ε y) t) := by
  intro δ hδ
  have hc := reg_cfg (η := η) (β₁ := β₁) (y := y) hβ₂ hβ₂' hε
  refine (AdamMlp.adam_out_limit_netLaw hc.regA hc.dactB hc.dact (T := t) le_rfl δ hδ).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  simp only [traj_out hn, adamLimit]
  rfl

/-! ### The law of the initial coordinates -/

variable {n : ℕ}

/-- The independent samples read by the initial coordinates: U's first column, W, v. -/
private def samplesOf (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : Samples n :=
  (fun i => θ₀.1 i 0, fun ij => θ₀.2.1 ij.1 ij.2, θ₀.2.2)

private lemma measurePreserving_samplesOf (n : ℕ) :
    MeasurePreserving (samplesOf (n := n)) (netLawD 2 n) (samplesLaw n) := by
  have hU : MeasurePreserving (fun (U : Fin n → Fin 2 → ℝ) i => U i 0) (Limits.weightLaw n 2) (stdPi n) :=
    measurePreserving_pi _ (fun _ : Fin n => ProbabilityTheory.gaussianReal 0 1) fun _ =>
      measurePreserving_eval (fun _ : Fin 2 => ProbabilityTheory.gaussianReal 0 1) 0
  have hc : Measurable (fun (x : Fin n × Fin n → ℝ) (i j : Fin n) => x (i, j)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply _
  have hu : Measurable (fun (W : Fin n → Fin n → ℝ) (ij : Fin n × Fin n) => W ij.1 ij.2) :=
    measurable_pi_iff.2 fun ij => (measurable_pi_apply ij.2).comp (measurable_pi_apply ij.1)
  have hW : MeasurePreserving (fun (W : Fin n → Fin n → ℝ) (ij : Fin n × Fin n) => W ij.1 ij.2)
      (Limits.weightLaw n n) (stdG (Fin n × Fin n)) := by
    refine ⟨hu, ?_⟩
    rw [← Blocks.stdG_nested, Measure.map_map hu hc]
    exact Measure.map_id
  exact hU.prod (hW.prod (MeasurePreserving.id _))

/-- The coordinates only read U's first column. -/
private lemma coordinates_samplesOf
    (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    coordinates (ofSeed (samplesSeed (samplesOf θ₀))) = coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩ := by
  have hh : netH1 (ofSeed (samplesSeed (samplesOf θ₀))).U input = netH1 θ₀.1 input := by
    funext i
    simp [netH1, input, ofSeed, samplesSeed, samplesOf, Fin.sum_univ_two]
  simp only [coordinates, hh]
  rfl

/-- A failure of the initial coordinates under `netLawD 2` is at most its probability under `weightsLaw`. -/
private lemma netLaw_le (P : State n → Prop) :
    netLawD 2 n {θ₀ | P (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)} ≤ weightsLaw n
      {w | P (coordinates w)} := by
  set S := {w : Weights n | P (coordinates w)}
  have hg : Measurable (ofSeed ∘ samplesSeed ∘ samplesOf (n := n)) :=
    ((measurable_ofSeed n).comp (measurable_samplesSeed n)).comp (measurePreserving_samplesOf n).measurable
  have hset : {θ₀ | P (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)} = (ofSeed ∘ samplesSeed ∘ samplesOf)
    ⁻¹' S := by
    ext θ₀
    simp [S, coordinates_samplesOf]
  have hlaw : weightsLaw n = (netLawD 2 n).map (ofSeed ∘ samplesSeed ∘ samplesOf) := by
    rw [weightsLaw_eq_samples, ← (measurePreserving_samplesOf n).map_eq,
      Measure.map_map ((measurable_ofSeed n).comp (measurable_samplesSeed n))
        (measurePreserving_samplesOf n).measurable]
    rfl
  calc netLawD 2 n {θ₀ | P (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)}
      ≤ netLawD 2 n ((ofSeed ∘ samplesSeed ∘ samplesOf) ⁻¹' toMeasurable (weightsLaw n) S) := by
        rw [hset]
        exact measure_mono (Set.preimage_mono (subset_toMeasurable _ _))
    _ = weightsLaw n S := by
        rw [← Measure.map_apply hg (measurableSet_toMeasurable _ _), ← hlaw, measure_toMeasurable]

/-- The executed run starts at the coordinates of its weights. -/
private lemma traj_zero (η β₁ β₂ ε y : ℝ)
    (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    traj η β₁ β₂ ε y θ₀ 0 = coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩ := rfl

/-- p8 Lemma 1 at width n: the initialization event fails with probability at most the sum of its five
    component bounds. -/
theorem event_bad_le {ε Y : ℝ} (hε : 0 < ε) (hY : 1 ≤ Y) (η β₁ β₂ y : ℝ) {n : ℕ} (hn : 0 < n) :
    netLawD 2 n {θ₀ | ¬ InitEvent ε Y (traj η β₁ β₂ ε y θ₀ 0)} ≤
      ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) + ENNReal.ofReal (512 / (81 * n)) +
        ENNReal.ofReal (96 / (169 * n)) + ENNReal.ofReal (268500992 / n) +
        ENNReal.ofReal (16 / (n * alpha ε Y ^ 2)) := by
  have hα : 0 < alpha ε Y / 4 := by
    unfold alpha Ds Rc
    have : 0 < ε + (Y + 1) := by linarith
    positivity
  have ho : ENNReal.ofReal (1 / (n * (alpha ε Y / 4) ^ 2)) = ENNReal.ofReal (16 / (n * alpha ε Y ^ 2)) := by
    congr 1
    ring
  simp only [traj_zero]
  refine (measure_five_failures_le (netLawD 2 n)
    (fun θ₀ => ‖A (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)‖ ≤ 8)
    (fun θ₀ => norm₂ (a (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)) ≤ 5 / 4)
    (fun θ₀ => norm₄ (a (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)) ≤ 2)
    (fun θ₀ => (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)) ^ 2)
    (fun θ₀ => |out (coordinates ⟨θ₀.1, θ₀.2.1, θ₀.2.2⟩)| ≤ alpha ε Y / 4) _
    fun θ₀ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩).trans ?_
  rw [← ho]
  exact add_le_add (add_le_add (add_le_add (add_le_add
    ((netLaw_le fun θ => ¬ ‖A θ‖ ≤ 8).trans (operator_bad_le n))
    ((netLaw_le fun θ => ¬ norm₂ (a θ) ≤ 5 / 4).trans (readout_norm_bad_le hn)))
    ((netLaw_le fun θ => ¬ norm₄ (a θ) ≤ 2).trans (readout_bad_le hn)))
    ((netLaw_le fun θ => ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z θ) ^ 2).trans (second_feature_bad_le hn)))
    ((netLaw_le fun θ => ¬ |out θ| ≤ alpha ε Y / 4).trans (output_bad_le hn hα))

/-- p8 Lemma 1: the initialization event fails with probability → 0. -/
theorem event_bad_tendsto {ε Y : ℝ} (hε : 0 < ε) (hY : 1 ≤ Y) (η β₁ β₂ y : ℝ) :
    Tendsto (fun n => netLawD 2 n {θ₀ | ¬ InitEvent ε Y (traj η β₁ β₂ ε y θ₀ 0)}) atTop (𝓝 0) := by
  have hgeo : Tendsto (fun n : ℕ => ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero] using
      ENNReal.tendsto_ofReal (tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity) Stab.eighty_one_exp_lt_one)
  have ho : (fun n : ℕ => ENNReal.ofReal (16 / (n * alpha ε Y ^ 2))) =
      fun n : ℕ => ENNReal.ofReal (16 / alpha ε Y ^ 2 / n) := by
    funext n
    congr 1
    ring
  have hsum := (((hgeo.add (by simpa only [div_div] using tendsto_ofReal_div_width (512 / 81))).add
    (by simpa only [div_div] using tendsto_ofReal_div_width (96 / 169))).add
    (tendsto_ofReal_div_width 268500992)).add (ho ▸ tendsto_ofReal_div_width (16 / alpha ε Y ^ 2))
  simp only [add_zero] at hsum
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum (Eventually.of_forall fun _ => zero_le)
    (eventually_atTop.mpr ⟨1, fun n hn => event_bad_le hε hY η β₁ β₂ y (by omega)⟩)

/-- The initial output converges to 0 in probability. -/
theorem out0_tendsto (η β₁ β₂ ε y : ℝ) {β : ℝ} (hβ : 0 < β) :
    Tendsto (fun n => netLawD 2 n {θ₀ | β ≤ |out (traj η β₁ β₂ ε y θ₀ 0)|}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (output_bad_tendsto (half_pos hβ))
    (fun _ => zero_le) fun n => le_trans (measure_mono fun θ₀ h => ?_) (netLaw_le fun θ => ¬ |out θ| ≤ β / 2)
  simp only [Set.mem_ofPred_eq, traj_zero] at h ⊢
  linarith

end TensorEngine.UniformInTime.Adam
