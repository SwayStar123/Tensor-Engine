/- The claim `vardim_initial_scalars_as` (`tensor_engine/claims/vardim_pl.py`): VarDim⁺ with Gaussian initial
   vectors and random initial scalars, a.s. Proof: `encoded_setScalars` masks the registers below `D`, then
   `classAverage_random_scalars` and `moment_random_scalars` apply to `E.encoded`. -/
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimAS
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimWitness
import TensorEngine.Proofs.VardimPL.ScalarsAS

open MeasureTheory Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T r : ℕ}

namespace ClassSeeds

variable (E : ClassSeeds S D T)

/-- The same input seeds for the program reading the registers `c`. -/
def setScalars (c : Fin r → ℝ) : ClassSeeds (S.setScalars c) D T := { E with }

variable (D) in
/-- Registers on input slots read as the slots' zero moments. -/
private def inputMask (c : Fin r → ℝ) : Fin r → ℝ := fun b => if (b : ℕ) < D then 0 else c b

/-- P71 Theorem 1's frozen limit of a joint class test, read through the decoded row. -/
def frozenLimit [Fintype C] (ρ : C → ℝ) (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h))
    ∂(E.encoded.feedbackHats ρ T)

/-- Registers of the user program are the encoded program's registers masked below `D`. -/
private theorem encoded_setScalars (c : Fin r → ℝ) :
    (E.setScalars c).encoded = E.encoded.setScalars (inputMask D c) := by
  have hψ : (E.setScalars c).encoded.ψ = (E.encoded.setScalars (inputMask D c)).ψ := by
    funext k μ u
    simp only [encoded, body, setScalars, Spec.setScalars, inputMask]
    split_ifs <;> rfl
  exact congrArg (fun ψ => { E.encoded with ψ := ψ }) hψ

omit [DecidableEq C] in
/-- The same holds before encoding. -/
private theorem body_setScalars (c : Fin r → ℝ) : (E.setScalars c).body = E.body.setScalars (inputMask D c) := by
  have hψ : (E.setScalars c).body.ψ = (E.body.setScalars (inputMask D c)).ψ := by
    funext k μ u
    simp only [body, Spec.setScalars, inputMask]
    split_ifs <;> rfl
  exact congrArg (fun ψ => { E.body with ψ := ψ }) hψ

omit [DecidableEq C] in
/-- Registers keep the joint PL constants and the final read's regularity, so `cdc_plus_initial_master_as`,
    `cdc_bplike_plus_master_as` and `class_zdot_identification` apply at `E.setScalars c₀`. -/
theorem feedbackPL_setScalars {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (c : Fin r → ℝ) : FeedbackPLProgram (E.setScalars c).body T L p ∧ (E.setScalars c).body.MomentPL T := by
  rw [E.body_setScalars c]
  refine ⟨P.setScalars _, ?_⟩
  by_cases h : T < r
  · refine ⟨1, 0, fun v w => ?_⟩
    simp only [Spec.setScalars, dite_eq_left h, sub_self, abs_zero]
    positivity
  · simpa only [Spec.MomentPL, Spec.setScalars, dite_eq_right h] using hT

/-- Input slots do not read moments, so the sampled inputs do not depend on the registers. -/
private theorem sample_setScalars (c : Fin r → ℝ) (N : C → ℕ) (W : WIdx S N → ℝ) :
    (E.setScalars c).sample N W = E.sample N W := by
  have h : (E.setScalars c).rawRows N W = E.rawRows N W := by
    funext a j i
    have hj : (j : ℕ) < N (S.target (S.mat (E.slot ⟨a, i⟩))) := by
      rw [E.target_eq, Equiv.symm_apply_apply]
      exact j.isLt
    exact ((E.setScalars c).execute_seed N W (E.slot ⟨a, i⟩) j hj).trans
      (E.execute_seed N W (E.slot ⟨a, i⟩) j hj).symm
  unfold sample
  rw [h]
  rfl

/-- A class average with registers is the encoded program's with the masked registers. -/
private theorem average_setScalars (c : Fin r → ℝ) (N : C → ℕ) (W : WIdx S N → ℝ) (cl : C)
    (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    (E.setScalars c).average N (E.sample N W) cl f =
      (E.encoded.setScalars (inputMask D c)).feedbackAverage N W T cl (fun μ u => f μ (E.decode cl u)) := by
  rw [← E.sample_setScalars c]
  refine ((E.setScalars c).average_sample N W cl f).trans ?_
  change Spec.feedbackAverage { E.encoded.setScalars (inputMask D c) with ψ := (E.setScalars c).encoded.ψ } N W T
    cl (fun μ u => f μ (E.decode cl u)) = _
  rw [congrArg Spec.ψ (E.encoded_setScalars c)]

/-- So is a moment with registers. -/
private theorem moment_setScalars (c : Fin r → ℝ) (N : C → ℕ) (W : WIdx S N → ℝ) {b : ℕ} (hb : b ≤ T) :
    (E.setScalars c).moment N (E.sample N W) b = outMoment (E.encoded.setScalars (inputMask D c)) N W b := by
  rw [← E.sample_setScalars c]
  refine (((E.setScalars c).execute_decode N W).2 b hb).trans ?_
  change outMoment { E.encoded.setScalars (inputMask D c) with ψ := (E.setScalars c).encoded.ψ } N W b = _
  rw [congrArg Spec.ψ (E.encoded_setScalars c)]

variable [Fintype C] (ρ : C → ℝ) {L : ℝ} {p : ℕ} {n : ℕ → C → ℕ}

/-- **VarDim⁺ with initial vectors and random initial scalars** (TP2 [F:577-636] under [F:298-301], TP3
    [A:366-379] with [A:31]), proportional schedules, a.s. under every coupling of the seed. -/
theorem random_scalars_as (P : FeedbackPLProgram E.body T L p) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) (c₀ : Fin r → ℝ) {Ω : Type*}
    [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, Pr.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) :
    (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), JointRowPL f →
      ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f) atTop
        (𝓝 ((E.setScalars c₀).frozenLimit ρ c f))) ∧
    (∀ᵐ ω ∂Pr, ∀ b < T,
      Tendsto (fun m => (E.setScalars (θ m ω)).moment (n m) (E.sample (n m) (W m ω)) b) atTop
        (𝓝 ((E.setScalars c₀).encoded.alpha ρ b))) ∧
    ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
      (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
      ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), ParamRowPL f →
        ∀ᵐ ω ∂Pr, Tendsto
          (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c (f (Θ m ω)))
          atTop (𝓝 ((E.setScalars c₀).frozenLimit ρ c (f Θ₀))) := by
  obtain ⟨L', p', PE⟩ := E.encoded_feedback_pl P
  have hmask : Continuous (inputMask (r := r) D) := continuous_pi fun b : Fin r => by
    by_cases hb : (b : ℕ) < D
    · simpa only [inputMask, hb, ite_true] using continuous_const
    · simpa only [inputMask, hb, ite_false] using continuous_apply b
  have hθm : ∀ᵐ ω ∂Pr, Tendsto (fun m => inputMask D (θ m ω)) atTop (𝓝 (inputMask D c₀)) :=
    hθ.mono fun ω h => (hmask.tendsto c₀).comp h
  have hE₀ := E.encoded_setScalars c₀
  have havg (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
      ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f) atTop
        (𝓝 ((E.setScalars c₀).frozenLimit ρ c f)) := by
    obtain ⟨Lg, pg, hg⟩ := E.decode_test c f hf
    filter_upwards [classAverage_random_scalars PE hρ hn (inputMask D c₀) Pr W hW hlaw _ hθm c hg] with ω hω
    rw [frozenLimit, hE₀, ← classRowModel_feedbackHats (S := E.encoded.setScalars (inputMask D c₀)) ρ c n
      (fun μ u => f μ ((E.setScalars c₀).decode c u))]
    exact hω.congr fun m => (classRowModel_average (S := E.encoded.setScalars (inputMask D (θ m ω))) ρ c n
      (fun μ u => f μ (E.decode c u)) m (W m ω)).trans (E.average_setScalars (θ m ω) (n m) (W m ω) c f).symm
  refine ⟨havg, ?_, fun Θ Θ₀ hΘ c f hf => ?_⟩
  · filter_upwards [moment_random_scalars PE hρ hn (inputMask D c₀) Pr W hW hlaw _ hθm] with ω hω b hb
    rw [hE₀]
    exact (hω ⟨b, hb⟩).congr fun m => (E.moment_setScalars (θ m ω) (n m) (W m ω) hb.le).symm
  -- The target does not move, so it is bounded.
  filter_upwards [ParamRowPL.ae_tendsto
    (A := fun m ω => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c)
    (fun m ω _ _ _ _ h => (E.setScalars (θ m ω)).average_sub_le _ _ c h)
    (fun _ f => (E.setScalars c₀).frozenLimit ρ c f) (fun _ _ => isBoundedUnder_const)
    (fun f hf => (havg c f hf).mono fun _ h => tendsto_sub_nhds_zero_iff.2 h) Θ Θ₀ hΘ hf] with ω h
  exact tendsto_sub_nhds_zero_iff.1 h

end ClassSeeds

namespace VarDimWitness

/-- The headline on `seeds`: the encoded instruction 3 reads register 2, which replaces moment 2, and the class-0
    input has mean 1; widths `n = m`, the independent coupling, registers moved by `1 / (m + 1)` on any set. -/
theorem random_scalars (c₀ : Fin 3 → ℝ) (A : Set (∀ m : ℕ, WIdx spec (fun _ => m) → ℝ)) (c : Fin 2)
    {f : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} (hf : JointRowPL f) :
    (∀ i, seeds.mean 0 i = 1) ∧ (∀ (x : Fin 3 → ℝ) μ u, (seeds.setScalars x).encoded.ψ 2 μ u = x 2) ∧
      (∀ (x : Fin 3 → ℝ) μ u, (seeds.setScalars x).encoded.φ 3 μ u = (1 + μ 2) * u 1 * u 2) ∧
      ∀ᵐ ω ∂Measure.infinitePi fun m : ℕ => law spec fun _ => m, Tendsto (fun m : ℕ =>
        (seeds.setScalars fun b => c₀ b + A.indicator (fun _ => (1 : ℝ)) ω / (m + 1)).average (fun _ => m)
          (seeds.sample (fun _ => m) (ω m)) c f) atTop
        (𝓝 ((seeds.setScalars c₀).frozenLimit (fun _ => 1) c f)) := by
  refine ⟨fun _ => by simp [seeds], fun x μ u => rfl, fun x μ u => ?_, ?_⟩
  · -- The class-1 input coordinate decodes to itself: mean 0, covariance 1.
    have h1 : seeds.decode 1 u 1 = u 1 := by
      let z : Fin (seeds.dim 1) := ⟨0, Nat.one_pos⟩
      have hc : seeds.cov 1 = 1 := rfl
      show (if (1 : Fin 2) = 1 then seeds.mean 1 z +
        ∑ l, CFC.sqrt (seeds.cov 1) z l * eg u (seeds.slot ⟨1, l⟩) else 0) = u 1
      rw [hc, CFC.sqrt_one]
      change (if (1 : Fin 2) = 1 then (if (1 : Fin 2) = 0 then (1 : ℝ) else 0) +
        ∑ l : Fin 1, (1 : Matrix (Fin 1) (Fin 1) ℝ) 0 l * eg u 1 else 0) = u 1
      simp [eg]
    have h2 : seeds.decode 1 u 2 = u 2 := by simp [ClassSeeds.decode]
    change (if 3 < 2 then 1 else (1 + μ 2) * seeds.decode 1 u 1 * seeds.decode 1 u 2) = _
    rw [h1, h2]
    simp
  obtain ⟨⟨L, p, P⟩, -⟩ := regular
  have hn : ∀ a : Fin 2,
      Tendsto (fun m : ℕ => (((fun m _ => m : ℕ → Fin 2 → ℕ) m a : ℕ) : ℝ) / m) atTop (𝓝 1) :=
    fun _ => tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun m hm =>
      (div_self (Nat.cast_ne_zero.2 hm)).symm)
  refine (seeds.random_scalars_as (fun _ => 1) P (fun _ => one_pos) hn c₀ _
    (fun m (ω : ∀ m : ℕ, WIdx spec (fun _ => m) → ℝ) => ω m) (fun m => measurable_pi_apply m)
    (fun m => Measure.infinitePi_map_eval _ m) _ (ae_of_all _ fun ω => tendsto_pi_nhds.2 fun b => ?_)).1
    c f hf
  have h := tendsto_const_nhds (x := c₀ b) |>.add
    (tendsto_one_div_add_atTop_nhds_zero_nat.const_mul (A.indicator (fun _ => (1 : ℝ)) ω))
  rw [mul_zero, add_zero] at h
  exact h.congr fun m => by rw [mul_one_div]

end VarDimWitness

end TensorEngine.VardimReal
