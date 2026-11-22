import TensorEngine.Proofs.CLT.GramLaw
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.TPCor.TP2b.InitialMoment
import TensorEngine.Proofs.TPCor.TP2b.Stability

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs

variable {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
local notation "I" => Parameters d e v M
local notation "AtWidths" => CompleteLimit (ι := I)

def featureGram {n : ℕ} (u : I n → ℝ) := CLT.gram n (fun a => feature N u (x a))

/-- The frozen NTK is identified on the executed network before the first SGD step [T:577-579]. -/
structure InitialLimits (G Θ : Matrix (Fin b) (Fin b) ℝ) : Prop where
  gp_psd : G.PosSemidef
  ntk_psd : Θ.PosSemidef
  feature_limit : ∀ a a', AtWidths (fun _ w => featureGram N x w a a') (G a a')
  tangent_limit : ∀ a a', AtWidths (fun _ w => initNTK N w (x a) (x a')) (Θ a a')

theorem feature_encoding (hN : N.Regular) (a a' : Fin b) :
    Nonempty (MomentEncoding (fun n (u : I n → ℝ) => featureGram N x u a a')) := by
  sorry

/-- At init the reverse pass has seed v, so its row and Moment instructions do not need the random output. -/
theorem tangent_encoding (hN : N.Regular) (a a' : Fin b) :
    Nonempty (MomentEncoding (fun n (u : I n → ℝ) => initNTK N u (x a) (x a'))) := by
  obtain ⟨E, he⟩ := mixed_ntk_encoding N hN (x a) (x a')
  have h := diagonal_encoding E
  simpa only [he, mixedNTK, initNTK] using h

theorem initial_feature_limit (hN : N.Regular) :
    ∃ G : Matrix (Fin b) (Fin b) ℝ, G.PosSemidef ∧
      ∀ a a', AtWidths (fun _ w => featureGram N x w a a') (G a a') :=
  encoded_gram_limit (fun n (w : I n → ℝ) => featureGram N x w)
    (fun n w => CLT.gram_posSemidef n (fun a => feature N w (x a))) (feature_encoding N x hN)

theorem initial_tangent_limit (hN : N.Regular) :
    ∃ Θ : Matrix (Fin b) (Fin b) ℝ, Θ.PosSemidef ∧
      ∀ a a', AtWidths (fun _ w => initNTK N w (x a) (x a')) (Θ a a') := by
  apply encoded_gram_limit (fun n (w : I n → ℝ) a a' => initNTK N w (x a) (x a'))
  · intro n w
    exact Blocks.posSemidef_mul_transpose (Matrix.of fun a j => direction N w (x a) j)
  · exact tangent_encoding N x hN

abbrev Noise (d e v M b : ℕ) := (∀ n, Parameters d e v M n → ℝ) × (Fin b → ℝ)

def noiseLaw (d e v M b : ℕ) : Measure (Noise d e v M b) :=
  (Measure.infinitePi fun n => stdG (Parameters d e v M n)).prod (stdPi b)

instance (d e v M b : ℕ) : IsProbabilityMeasure (noiseLaw d e v M b) := by
  unfold noiseLaw
  infer_instance

local notation "ν₀" => noiseLaw d e v M b
local notation "Ξ" => Noise d e v M b

/-- Share the Gaussian innovation for the initial outputs, including singular embedding Grams [T:1159-1185]. -/
theorem coupled_initial_readout (hN : N.Regular) {G Θ : Matrix (Fin b) (Fin b) ℝ}
    (h : InitialLimits N x G Θ) :
    ∃ u : ∀ n, Ξ → I n → ℝ, (∀ n, MeasurePreserving (u n) ν₀ (stdG (I n))) ∧
      ∀ᵐ ω ∂ν₀, ∀ a, Tendsto (fun n => output N (u n ω) (x a)) atTop (𝓝 ((CFC.sqrt G *ᵥ ω.2) a)) := by
  sorry

/-- TP2b [T:593-602,1159-1185] on any given coupling on which the initial outputs converge jointly a.s. -/
theorem training_on_coupling (hN : N.Regular) {G Θ : Matrix (Fin b) (Fin b) ℝ}
    (hi : InitialLimits N x G Θ) {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n)))
    (z : Ω → Fin b → ℝ) (h₀ : ∀ᵐ ω ∂ν, ∀ a, Tendsto (fun n => output N (u n ω) (x a)) atTop (𝓝 (z ω a)))
    (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ) (hc : ∀ t, Continuous (slope t)) :
    ∀ᵐ ω ∂ν, ∀ t a, Tendsto (fun n => output N (iterate N (u n ω) (x ∘ sample) slope t) (x a))
      atTop (𝓝 (kernelIterate Θ sample slope (z ω) t a)) := by
  have hk := ae_all_iff.2 fun a : Fin b => ae_all_iff.2 fun a' : Fin b =>
    ProgramsAS.ae_tendsto_of_summable (hi.tangent_limit a a') ν u
      (fun n => (hu n).measurable) (fun n => (hu n).map_eq)
  filter_upwards [h₀, hk, gradient_ball_limit N x hN ν u hu] with ω hω hK hs
  exact sgd_path_limit N x hN (fun n => u n ω) (z ω) Θ hω hK hs sample slope hc

/-- Corrected TP2b `thm:main`, `eq:ntkdynamics` [T:593-602], on a coupling carrying the initial GP. -/
theorem ntk_training_dynamics (hN : N.Regular) :
    ∃ G Θ : Matrix (Fin b) (Fin b) ℝ, InitialLimits N x G Θ ∧
      ∃ u : ∀ n, Ξ → I n → ℝ, (∀ n, MeasurePreserving (u n) ν₀ (stdG (I n))) ∧
        ∀ (sample : ℕ → Fin b) (loss slope : ℕ → ℝ → ℝ),
          (∀ t y, HasDerivAt (loss t) (slope t y) y) → (∀ t, Continuous (slope t)) →
          ∀ᵐ ω ∂ν₀, ∀ t a, Tendsto
            (fun n => output N (iterate N (u n ω) (x ∘ sample) slope t) (x a))
            atTop (𝓝 (kernelIterate Θ sample slope (CFC.sqrt G *ᵥ ω.2) t a)) := by
  obtain ⟨G, hG, hg⟩ := initial_feature_limit N x hN
  obtain ⟨Θ, hΘ, ht⟩ := initial_tangent_limit N x hN
  have hi : InitialLimits N x G Θ := ⟨hG, hΘ, hg, ht⟩
  obtain ⟨u, hu, h₀⟩ := coupled_initial_readout N x hN hi
  refine ⟨G, Θ, hi, u, hu, ?_⟩
  intro sample loss slope _ hc
  exact training_on_coupling N x hN hi ν₀ u hu (fun ω => CFC.sqrt G *ᵥ ω.2) h₀ sample slope hc

theorem trajectory_measurable (hN : N.Regular) (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ)
    (hc : ∀ t, Continuous (slope t)) (n T : ℕ) :
    Measurable (fun w : I n → ℝ => fun t : Fin (T + 1) => fun a : Fin b =>
      output N (iterate N w (x ∘ sample) slope t) (x a)) := by
  sorry

/-- Coupling-free finite trajectory law for TP2b `thm:main` [T:593-602]. -/
theorem ntk_trajectory_in_distribution (hN : N.Regular) :
    ∃ G Θ : Matrix (Fin b) (Fin b) ℝ, InitialLimits N x G Θ ∧
      ∀ (sample : ℕ → Fin b) (loss slope : ℕ → ℝ → ℝ),
        (∀ t y, HasDerivAt (loss t) (slope t y) y) → (∀ t, Continuous (slope t)) → ∀ T : ℕ,
        TendstoInDistribution
          (fun n (w : I n → ℝ) (t : Fin (T + 1)) a => output N (iterate N w (x ∘ sample) slope t) (x a))
          atTop (fun (ω : Ξ) (t : Fin (T + 1)) => kernelIterate Θ sample slope (CFC.sqrt G *ᵥ ω.2) t)
          (fun n => stdG (I n)) ν₀ := by
  obtain ⟨G, Θ, hi, u, hu, ht⟩ := ntk_training_dynamics N x hN
  refine ⟨G, Θ, hi, ?_⟩
  intro sample loss slope hder hc T
  let Y := fun n (w : I n → ℝ) (t : Fin (T + 1)) a => output N (iterate N w (x ∘ sample) slope t) (x a)
  have hY (n : ℕ) : Measurable (Y n) := trajectory_measurable N x hN sample slope hc n T
  have hpath := ht sample loss slope hder hc
  have hlim : ∀ᵐ ω ∂ν₀, Tendsto (fun n => Y n (u n ω)) atTop
      (𝓝 (fun t : Fin (T + 1) => kernelIterate Θ sample slope (CFC.sqrt G *ᵥ ω.2) t)) := by
    filter_upwards [hpath] with ω hω
    exact tendsto_pi_nhds.2 fun t => tendsto_pi_nhds.2 fun a => hω t a
  have hm (n : ℕ) := ((hY n).comp (hu n).measurable).aemeasurable
  have hZ := aemeasurable_of_tendsto_metrizable_ae atTop hm hlim
  exact CLT.tendstoInDistribution_of_map_eq (tendstoInDistribution_of_ae_tendsto hm hZ hlim)
    (fun n => (hY n).aemeasurable) (fun n => by
      change (stdG (I n)).map (Y n) = ν₀.map (Y n ∘ u n)
      rw [← Measure.map_map (hY n) (hu n).measurable, (hu n).map_eq])

end TensorEngine.TPCor.TP2b
