import TensorEngine.Proofs.CLT.GaussianMoments
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimFeedback
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimWitness
import TensorEngine.Proofs.VardimPL.PlusWitness

open Filter Topology MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.VarDimWitness

open Programs VardimRate

/-- Only the target-class seed v is a readout, and it is centered and uncorrelated with x. -/
theorem bplike : seeds.BPLike rd := by
  refine seeds.bplike_of_signed rd (fun _ => false) ?_ ?_ ?_ signed
  · intro c i
    -- The slot is the class index, so only class 1 carries a readout.
    change rd (spec.mat c.val) = true → (if c = 0 then (1 : ℝ) else 0) = 0
    fin_cases c
    · intro h
      change false = true at h
      cases h
    · exact fun _ => rfl
  · intro c i j h
    -- Both coordinates in a class have the same readout label.
    change rd (spec.mat c.val) ≠ rd (spec.mat c.val) at h
    exact (h rfl).elim
  · intro k hk hd
    interval_cases k <;> decide

/-- At target/source ratio r: θ → 2, forward variance 2, transpose variance 18 r, and class-0 energy 18 r. -/
theorem population (r : ℝ) (hr : 0 < r) :
    let ρ : Fin 2 → ℝ := ![1, r]
    seeds.Covariance ρ ∧ seeds.encoded.alpha ρ 2 = 2 ∧ seeds.rowCov ρ 1 2 2 = 2 ∧
      seeds.rowCov ρ 0 3 3 = 18 * r ∧ seeds.encoded.alpha ρ 4 = 18 * r ∧
      (∫ u, u 3 ^ 2 ∂(seeds.rowLaw ρ 0)) = 18 * r := by
  obtain ⟨⟨L, p, P⟩, hT⟩ := regular
  let ρ : Fin 2 → ℝ := ![1, r]
  have hρ (c : Fin 2) : 0 < ρ c := by
    fin_cases c
    · exact zero_lt_one
    · exact hr
  -- Rounded widths realize both ratios in the population clauses of the master theorem.
  obtain ⟨hc, hm, _⟩ := cdc_bplike_plus_master_real_ratios seeds ρ P hT hρ rd bplike
    (fun m c => ⌊ρ c * m⌋₊) id tendsto_id
    (fun c => (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop)
  let γ (c : Fin 2) := multivariateGaussian (WithLp.toLp 2 (seeds.rowMean c)) (seeds.rowCov ρ c)
  -- The native row law drops the Euclidean norm wrapper from this same Gaussian.
  have hread (c : Fin 2) (f : (Fin 4 → ℝ) → ℝ) (hf : Measurable f) :
      (∫ u, f u ∂(seeds.rowLaw ρ c)) = ∫ z, f z.ofLp ∂(γ c) :=
    integral_map (μ := γ c) (WithLp.measurable_ofLp 2 (Fin 4 → ℝ)).aemeasurable hf.aestronglyMeasurable
  have hsq (c : Fin 2) (i : Fin 4) :
      (∫ z, z i ^ 2 ∂(γ c)) = seeds.rowCov ρ c i i + seeds.rowMean c i ^ 2 :=
    CLT.gaussian_coord_second_moment (WithLp.toLp 2 (seeds.rowMean c)) (hc.psd c) i
  have hrowSq (c : Fin 2) (i : Fin 4) :
      (∫ u, u i ^ 2 ∂(seeds.rowLaw ρ c)) = seeds.rowCov ρ c i i + seeds.rowMean c i ^ 2 :=
    (hread c (fun u => u i ^ 2) (by fun_prop)).trans (hsq c i)
  -- Each class has one seed, placed at its class index in the four-slot row.
  let s : Fin 1 := 0
  have hseedVar (c : Fin 2) :
      seeds.rowCov ρ c (Fin.castLE seeds.prefix_le c) (Fin.castLE seeds.prefix_le c) = 1 := calc
    _ = (1 : Matrix (Fin 1) (Fin 1) ℝ) s s := hc.inputs c s s
    _ = 1 := Matrix.one_apply_eq s
  have hxMean : seeds.rowMean 0 0 = 1 := hc.mean_inputs 0 0 s
  have hxVar : seeds.rowCov ρ 0 0 0 = 1 := hseedVar 0
  have hx : (∫ u, u 0 ^ 2 ∂(seeds.rowLaw ρ 0)) = 2 := by
    norm_num only [hrowSq 0 0, hxMean, hxVar]
  -- Both register 2 and the forward variance use the uncentered second moment of x.
  have hθ : seeds.encoded.alpha ρ 2 = 2 := (hm 2 (by decide)).trans hx
  -- On the output-class diagonal the covariance recursion integrates a squared input.
  have hdiag (i : Fin 4) (hi : 2 ≤ i.val) :
      seeds.rowCov ρ (spec.outputClass i) i i = spec.hatScale ρ i *
        ∫ u, (spec.σ i * spec.φ i (fun b => seeds.encoded.alpha ρ b)
          (fun t => u (Fin.castLE i.isLt.le t))) ^ 2 ∂(seeds.rowLaw ρ (spec.inputClass i)) := by
    have hclass : spec.outputClass i = spec.outputClass i ∧ spec.sameClass i i := ⟨rfl, rfl, rfl⟩
    simpa only [pow_two] using (hc.matmuls (spec.outputClass i) i i hi hi).trans (ite_eq_left hclass)
  have hfwd : seeds.rowCov ρ 1 2 2 = 2 := calc
    _ = (1 / 1 : ℝ) * (∫ u, (1 * u 0) ^ 2 ∂(seeds.rowLaw ρ 0)) := hdiag 2 (by decide)
    _ = 2 := by simpa only [div_one, one_mul] using hx
  have hvMean : seeds.rowMean 1 1 = 0 := hc.mean_inputs 1 1 s
  have hvVar : seeds.rowCov ρ 1 1 1 = 1 := hseedVar 1
  have hmixed : seeds.rowCov ρ 1 1 2 = 0 := hc.mixed 1 s 2 (by decide)
  -- The two class-1 coordinates form a Gaussian pair with zero covariance.
  have hpair : HasGaussianLaw (fun z : EuclideanSpace ℝ (Fin 4) => (z 1, z 2)) (γ 1) :=
    IsGaussian.hasGaussianLaw_id.map_fun
      ((EuclideanSpace.proj (𝕜 := ℝ) (1 : Fin 4)).prod (EuclideanSpace.proj (2 : Fin 4)))
  have hind := hpair.indepFun_of_covariance_eq_zero
    ((covariance_eval_multivariateGaussian (μ := WithLp.toLp 2 (seeds.rowMean 1))
      (hc.psd 1) 1 2).trans hmixed)
  have hindSq : IndepFun (fun z : EuclideanSpace ℝ (Fin 4) => z 1 ^ 2) (fun z => z 2 ^ 2) (γ 1) :=
    hind.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop) (by fun_prop)
  have hprod : (∫ u, u 1 ^ 2 * u 2 ^ 2 ∂(seeds.rowLaw ρ 1)) = 2 := by
    rw [hread 1 (fun u => u 1 ^ 2 * u 2 ^ 2) (by fun_prop)]
    change (∫ z, z 1 ^ 2 * z 2 ^ 2 ∂(γ 1)) = 2
    rw [hindSq.integral_fun_mul_eq_mul_integral (by fun_prop) (by fun_prop)]
    norm_num only [hsq 1 1, hsq 1 2, hvVar, hvMean, hfwd, hc.mean_outputs 1 2 (by decide)]
  -- The transpose reads (1 + θ) v g₀ in class 1 and retains W's original fan-in.
  have hback : seeds.rowCov ρ 0 3 3 = 18 * r := by
    have hfactor (x y : ℝ) :
        ((1 + seeds.encoded.alpha ρ 2) * x * y) ^ 2 = 9 * (x ^ 2 * y ^ 2) := by
      rw [hθ]
      ring
    calc
      _ = (r / 1) * (∫ u, (1 * ((1 + seeds.encoded.alpha ρ 2) * u 1 * u 2)) ^ 2
          ∂(seeds.rowLaw ρ 1)) := hdiag 3 (by decide)
      _ = r * (9 * 2) := by simp only [div_one, one_mul, hfactor, integral_const_mul, hprod]
      _ = 18 * r := by ring
  -- The terminal register is the second moment of the centered transpose output.
  have henergy : (∫ u, u 3 ^ 2 ∂(seeds.rowLaw ρ 0)) = 18 * r := by
    simp only [hrowSq 0 3, hc.mean_outputs 0 3 (by decide), hback, zero_pow (by decide : 2 ≠ 0), add_zero]
  exact ⟨hc, hθ, hfwd, hback, (hm 4 le_rfl).trans henergy, henergy⟩

/-- `altWidths` on the two classes: n_0 = m + 1, and n_1 alternates between m + 1 and 2 (m + 1). -/
def widths (m : ℕ) (c : Fin 2) : ℕ := altWidths m (decide (c = 1))

theorem minDim_widths (m : ℕ) : minDim (widths m) = m + 1 := by
  refine le_antisymm (Finset.inf'_le (widths m) (Finset.mem_univ 0)) (Finset.le_inf' _ _ fun c _ => ?_)
  fin_cases c
  · exact le_rfl
  · exact Nat.le_mul_of_pos_right _ (by omega)

/-- **Gaussian initial vectors with feedback beyond proportional widths.** On `widths`, whose ratio n_1 / n_0
    alternates between 1 and 2, the class-0 energy of the transposed output g₁ = Wᵀ((1 + θ) v g₀), with θ the
    executed mean of x² and x ~ N(1, 1), tracks its moving limit 18 (1 + m mod 2) a.s. under every coupling. -/
theorem initial_alternating_as {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω)
    (q : ∀ m, Ω → seeds.Sample (widths m)) (hq : ∀ m, Measurable (q m))
    (hlaw : ∀ m, Pr.map (q m) = seeds.sampleLaw (widths m)) :
    ∀ᵐ ω ∂Pr, Tendsto (fun m => seeds.average (widths m) (q m ω) 0 (fun _ u => u 3 ^ 2) -
      18 * (1 + m % 2 : ℕ)) atTop (𝓝 0) := by
  obtain ⟨⟨L, p, P⟩, -⟩ := regular
  have hbal (m : ℕ) : Balanced (widths m) 2 (minDim (widths m)) := by
    have h2 : m % 2 ≤ 1 := Nat.lt_succ_iff.1 (Nat.mod_lt m two_pos)
    rw [minDim_widths]
    refine ⟨by simp, by norm_num, fun c => ?_, fun c => ?_⟩ <;> fin_cases c <;> simp [widths, altWidths]
    all_goals nlinarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m), (by exact_mod_cast h2 : ((m % 2 : ℕ) : ℝ) ≤ 1)]
  have hs : (∑' m, ((minDim (widths m) : ℝ≥0∞)⁻¹) ^ 2) ≠ ∞ := by
    simpa only [minDim_widths, Nat.cast_add_one, one_div, ENNReal.inv_pow] using
      Rate.tsum_inv_sq_ne_top ENNReal.one_ne_top
  have hf : JointRowPL (fun (_ u : Fin 4 → ℝ) => u 3 ^ 2) :=
    ⟨1, 1, by simpa only [pow_two] using pseudoLipschitz_mul_coord (Fin.natAdd 4 (3 : Fin 4)) (Fin.natAdd 4 3)⟩
  filter_upwards [(vardim_feedback_initial_as_of_summable seeds P 0 widths hbal hs Pr q hq hlaw).1 _ hf] with ω h
  refine h.congr fun m => congrArg₂ (· - ·) rfl ?_
  -- The normalized ratios are (1, 1 + m mod 2), where TP2's class Gaussian gives energy 18 (1 + m mod 2).
  have hmin : (minDim (widths m) : ℝ) = m + 1 := by rw [minDim_widths, Nat.cast_add_one]
  have hρ : minimumRatios (widths m) = ![1, ((1 + m % 2 : ℕ) : ℝ)] := by
    have hm1 : (m : ℝ) + 1 ≠ 0 := by positivity
    funext c
    fin_cases c <;> simp [minimumRatios, hmin, widths, altWidths, hm1]
  have hpos : ∀ c, 0 < minimumRatios (widths m) c := fun c =>
    div_pos (Nat.cast_pos.2 ((hbal m).pos c)) (zero_lt_one.trans_le (hbal m).one_le)
  rw [(seeds.rowLimit_bplike P hpos rd bplike).2 0 _ hf, hρ]
  exact (population _ (by positivity)).2.2.2.2.2

#print axioms bplike
#print axioms population
#print axioms initial_alternating_as

end TensorEngine.VardimReal.VarDimWitness
