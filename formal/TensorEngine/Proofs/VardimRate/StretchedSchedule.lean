/- P444 Cor 1.4 / Cor T1.9: a stretched rate gives complete convergence, hence a.s. convergence under every coupling,
   on every profile sequence with `Σ exp (-a (min n)^β) < ∞` for every `a > 0`; on a ratio schedule this is
   `Σ exp (-a w^β) < ∞` for every `a > 0`. -/
import TensorEngine.Proofs.VardimRate.BorelTails.Rate

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

/-- A summable exponential cost forces the widths past any cutoff of the upper bound. -/
theorem complete_of_upper {bad : ℕ → ℝ≥0∞} {width : ℕ → ℕ} {K : ℝ} (N : ℕ)
    (cost : ℕ → ℝ) (hc : Monotone cost) (hf : ∀ m, bad m ≠ ∞)
    (hs : Summable fun m => Real.exp (-(cost (width m))))
    (hu : ∀ᶠ m in atTop, N ≤ width m → bad m ≤ ENNReal.ofReal (K * Real.exp (-(cost (width m))))) :
    (∑' m, bad m) ≠ ∞ := by
  refine tsum_ne_top_of_eventually_le (b := fun m => ENNReal.ofReal (K * Real.exp (-(cost (width m)))))
    hf ?_ (hs.mul_left K).tsum_ofReal_ne_top
  filter_upwards [hu, hs.tendsto_atTop_zero.eventually (Iio_mem_nhds (Real.exp_pos (-(cost N))))] with m hm h
  exact hm (le_of_not_gt fun hlt => (Real.exp_lt_exp.mp h).not_ge (neg_le_neg (hc hlt.le)))

variable {C : Type} [Fintype C] [Nonempty C]

/-- A stretched rate is summable along positive profiles whose `exp (-a (min n)^β)` are summable for every `a > 0`. -/
theorem StretchedBound.tsum_ne_top {β : ℝ} {bad : (C → ℕ) → ℝ≥0∞} (hb : StretchedBound β bad) (n : ℕ → C → ℕ)
    (hpos : ∀ m c, 0 < n m c) (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * (minDim (n m) : ℝ) ^ β))) :
    (∑' m, bad (n m)) ≠ ∞ := by
  obtain ⟨a, ha, K, hK⟩ := hb
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum fun m => hK (n m) (hpos m))
  rw [ENNReal.tsum_mul_left]
  exact ENNReal.mul_ne_top ENNReal.coe_ne_top (hw a ha).tsum_ofReal_ne_top

/-- On a ratio schedule `n / w → ρ > 0`, summable `exp (-a w^β)` for every `a > 0` give summable
    `exp (-a (min n)^β)` for every `a > 0` along the eventually positive tail of the schedule. -/
theorem summable_minDim_of_ratio {β : ℝ} (hβ : 0 < β) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ β))) :
    ∃ N : ℕ, (∀ m c, 0 < n (m + N) c) ∧
      ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * (minDim (n (m + N)) : ℝ) ^ β)) := by
  obtain ⟨_, κ, hκ, hev⟩ := eventually_balanced_minDim hρ hn
  obtain ⟨N, hN⟩ := eventually_atTop.1 hev
  refine ⟨N, fun m c => (hN (m + N) (Nat.le_add_left N m)).1.pos c, fun a ha => ?_⟩
  -- Pull back the shifted schedule bound along `κ w ≤ minDim n`.
  have hsum : Summable fun m => Real.exp (-(a * κ ^ β * w (m + N) ^ β)) :=
    (summable_nat_add_iff N).2 (hw (a * κ ^ β) (mul_pos ha (Real.rpow_pos_of_pos hκ β)))
  refine Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le) (fun m => ?_) hsum
  obtain ⟨_, hwm, hmin⟩ := hN (m + N) (Nat.le_add_left N m)
  refine Real.exp_le_exp.2 (neg_le_neg ?_)
  calc
    a * κ ^ β * w (m + N) ^ β = a * (κ * w (m + N)) ^ β := by
      rw [Real.mul_rpow hκ.le hwm.le, mul_assoc]
    _ ≤ a * (minDim (n (m + N)) : ℝ) ^ β :=
      mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (mul_nonneg hκ.le hwm.le) hmin hβ.le) ha.le

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

private lemma pl_growth {k d : ℕ} {f : (Fin k → ℝ) → ℝ} {M : ℝ}
    (h : Limits.PseudoLipschitz f M d) : BorelTails.Growth (d + 1 : ℝ) f := by
  refine ⟨|f 0| + |M| + 1, by positivity, fun u => (h.growth u).trans ?_⟩
  rw [← Nat.cast_one (R := ℝ), ← Nat.cast_add, Real.rpow_natCast]
  exact mul_le_mul_of_nonneg_right (by simp) (by positivity)

/-- The forward PL rate is the Borel rate with growth degrees one above the PL labels. -/
theorem vardim_forward_stretched_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) :
    StretchedBound (forwardExponent T p pψ) fun n =>
      law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - S.realLimit (fun _ => 1) c ψ|} := by
  by_cases hT : T = 0
  · subst T
    refine ⟨1, one_pos, 0, fun n hn => ?_⟩
    have hc : ψ = fun _ => ψ 0 := funext fun u => congrArg ψ (Subsingleton.elim u 0)
    rw [hc]
    simp [empiricalAverage, Spec.realLimit, integral_const, probReal_univ,
      mul_div_cancel_left₀ _ (show (n c : ℝ) ≠ 0 from Nat.cast_ne_zero.mpr (hn c).ne'), hε.not_ge]
  let Q : BorelTails.Observable C := ⟨S, T, c, ψ⟩
  have hp : BorelTails.Polynomial Q (p + 1) (pψ + 1) :=
    ⟨P.toMeas, fun k hk => pl_growth (P.pl k hk), hψ.continuous.measurable, pl_growth hψ⟩
  have hu := BorelTails.vardim_borel_stretched_forward Q _ _ (by simp) (by positivity)
    hp (Nat.one_le_iff_ne_zero.mpr hT) hf ε hε
  dsimp only [Q] at hu
  rw [BorelTails.forwardExponent_eq] at hu
  obtain ⟨K, hK, a, ha, h⟩ := hu
  refine ⟨a, ha, K.toNNReal, fun n hn => ?_⟩
  have ht := h n hn
  rw [ENNReal.ofReal_mul hK.le] at ht
  exact ht

/-- P444 §4 item 4, sufficiency on any profile sequence: forward moment-free programs converge a.s. under every
    coupling when `Σ exp (-a (min n)^β) < ∞` for every `a > 0`, `β` the class-sharp forward exponent. -/
theorem vardim_forward_stretched_as (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (n : ℕ → C → ℕ) (hpos : ∀ m b, 0 < n m b)
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * (minDim (n m) : ℝ) ^ forwardExponent T p pψ)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ)
      atTop (𝓝 (S.realLimit (fun _ => 1) c ψ)) :=
  ProgramsAS.ae_tendsto_of_summable (X := fun m w => empiricalAverage S (n m) (execute S (n m) w T) c ψ)
    (fun ε hε => (vardim_forward_stretched_rate S P hf c ψ hψ ε hε).tsum_ne_top n hpos hw) μ W hW hlaw

/-- The ratio-schedule form: `Σ exp (-a w^β) < ∞` for every `a > 0`, no monotonicity. -/
theorem vardim_forward_stretched_as_of_ratio (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ forwardExponent T p pψ)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ)
      atTop (𝓝 (S.realLimit (fun _ => 1) c ψ)) := by
  obtain ⟨N, hpos, hmin⟩ := summable_minDim_of_ratio (forwardExponent_pos T p pψ) hρ n hn hw
  -- Apply the stretched profile theorem to the eventually positive tail and shift the limit back.
  have hshift := vardim_forward_stretched_as S P hf c ψ hψ (fun m => n (m + N)) hpos hmin μ
    (fun m => W (m + N)) (fun m => hW (m + N)) (fun m => hlaw (m + N))
  filter_upwards [hshift] with ω hω
  exact (Filter.tendsto_add_atTop_iff_nat N).1 hω

end TensorEngine.VardimReal
