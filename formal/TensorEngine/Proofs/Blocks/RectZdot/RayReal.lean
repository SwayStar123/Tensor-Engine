/- Transfer to real class ratios (`class_ray_transfer_real`), bounded Lipschitz nonlinearities and tests. The class
   program and the block program of a rational point d / q within δ of ρ run as two masked square programs on the
   same matrices; with bounded nonlinearities the mismatch rows carry deterministic energy, so the quantitative
   stability theorem (`gvars_msApprox64`) bounds their G-var difference by 64 η T_s, η ~ δ (`gvar_approx`), and the
   class averages differ by Ψ(η) (`avg_prob`). Two such block limits are then within Ψ(δ_a) + Ψ(δ_b) (`gap_le`), so the
   limits along a reference sequence of rational points are Cauchy. -/
import TensorEngine.Proofs.Blocks.RectZdot.RayReal.Modulus

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-! ### Concrete sizes -/

section Concrete

variable (P : CSpec)

lemma cLaw_event_eq (hφm : ∀ k, Measurable (P.φ k)) {w : ℕ} (nn : Fin P.C → ℕ) (hn : ∀ c, nn c ≤ w) {K : ℕ}
    (c : Fin P.C) {f : (Fin K → ℝ) → ℝ} (hf : Continuous f) (r ℓ : ℝ) :
    matsLaw P.M w {Ws | r ≤ |cAvg P nn (cRestrict P nn hn Ws) K c f - ℓ|}
      = cLaw P nn {W | r ≤ |cAvg P nn W K c f - ℓ|} := by
  have hmeas : Measurable (cRestrict P nn hn) := measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hset : MeasurableSet {W : CIdx P nn → ℝ | r ≤ |cAvg P nn W K c f - ℓ|} :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp
      ((measurable_cAvg P hφm nn K c hf).sub measurable_const))
  rw [← cLaw_restrict P nn hn, Measure.map_apply hmeas hset]
  rfl

/-- The ratios n(w / K0)_c / w, eventually min'ed with w, tend to ρ_c / K0. -/
lemma tendsto_n1 {n : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ} (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c)))
    {K0 : ℕ} (hK0 : 0 < K0) (hρK : ∀ c, ρ c < K0) (c : Fin P.C) :
    Tendsto (fun w => ((min (n (w / K0) c) w : ℕ) : ℝ) / w) atTop (𝓝 (ρ c / K0)) := by
  have hN : Tendsto (fun w : ℕ => w / K0) atTop atTop := Nat.tendsto_div_const_atTop hK0.ne'
  have hfl := tendsto_floor_div hK0
  have h1 : Tendsto (fun w : ℕ => (n (w / K0) c : ℝ) / w) atTop (𝓝 (ρ c / K0)) := by
    have := ((hn c).comp hN).mul hfl
    rw [show ρ c * (1 / (K0 : ℝ)) = ρ c / K0 by ring] at this
    refine this.congr' ?_
    filter_upwards [hN.eventually_gt_atTop 0] with w hw
    have : ((w / K0 : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hw.ne'
    simp only [Function.comp]
    field_simp
  have hlt : ∀ᶠ w : ℕ in atTop, (n (w / K0) c : ℝ) / w < 1 :=
    h1.eventually (gt_mem_nhds (by rw [div_lt_one (by exact_mod_cast hK0)]; exact hρK c))
  refine h1.congr' ?_
  filter_upwards [hlt, eventually_gt_atTop 0] with w h hw
  have hw' : (0 : ℝ) < w := by exact_mod_cast hw
  have : n (w / K0) c ≤ w := by
    have := (div_lt_one hw').1 h
    exact_mod_cast this.le
  rw [min_eq_left this]

lemma tendsto_blk {K0 q : ℕ} (hKq : 0 < K0 * q) (dc : ℕ) :
    Tendsto (fun w : ℕ => (((w / (K0 * q)) * dc : ℕ) : ℝ) / w) atTop (𝓝 ((dc : ℝ) / (K0 * q : ℕ))) := by
  have := (tendsto_floor_div hKq).mul_const (dc : ℝ)
  rw [show 1 / ((K0 * q : ℕ) : ℝ) * dc = (dc : ℝ) / (K0 * q : ℕ) by ring] at this
  refine this.congr fun w => ?_
  push_cast
  ring

variable {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

include hD hdD in
/-- **The class average of the class program, at class sizes n(N) with n_c / N → ρ_c, is within Ψ(δ / K0) of the
    limit of the block program of any rational point d / q within δ of ρ** (for the radius ρ0 / (4 K0) of sizes). -/
theorem real_Q (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (L : ℕ → NNReal)
    (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ) (hB : ∀ k u, |P.φ k u| ≤ B k)
    (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c)))
    {ρ0 : ℝ} (hρ0 : 0 < ρ0) (hρ0c : ∀ c, ρ0 ≤ ρ c) {K0 : ℕ} (hK0 : 0 < K0) (hρK : ∀ c, ρ c < K0)
    (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (Bf : ℝ)
    (hfb : ∀ u, |f u| ≤ Bf) {q : ℕ} (hq : 0 < q) (hdq : ∀ c, d c ≤ K0 * q) {δ : ℝ}
    (hδ : δ ≤ ρ0 / 2) (hdev : ∀ c, |ρ c - d c / q| < δ) (ε' : ℝ) (hε' : 0 < ε') :
    Tendsto (fun N => ClsDev P K c f (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f))
      (stabPsi P L B (ρ0 / (4 * K0)) Bf Lf K (δ / K0) + ε') (n N)) atTop (𝓝 0) := by
  have hK0r : (0 : ℝ) < K0 := by exact_mod_cast hK0
  have hqr : (0 : ℝ) < q := by exact_mod_cast hq
  set κ : ℝ := ρ0 / (4 * K0) with hκdef
  have hκ : 0 < κ := by positivity
  have hη : 0 ≤ δ / K0 := div_nonneg ((abs_nonneg _).trans (hdev c).le) hK0r.le
  have hφm : ∀ k, Measurable (P.φ k) := fun k => by
    obtain ⟨L, hL⟩ := hφ k
    exact hL.continuous.measurable
  have hKq : 0 < K0 * q := Nat.mul_pos hK0 hq
  set μ : ℕ → ℕ := fun w => w / (K0 * q) with hμ
  set n1 : ℕ → Fin P.C → ℕ := fun w c => min (n (w / K0) c) w with hn1
  have hr1 : ∀ c, Tendsto (fun w => ((n1 w c : ℕ) : ℝ) / w) atTop (𝓝 (ρ c / K0)) := fun c =>
    tendsto_n1 P hn hK0 hρK c
  have hr2 : ∀ c, Tendsto (fun w => (((μ w * d c : ℕ)) : ℝ) / w) atTop (𝓝 ((d c : ℝ) / (K0 * q : ℕ))) :=
    fun c => tendsto_blk hKq (d c)
  have hdq' : ∀ c, (d c : ℝ) / (K0 * q : ℕ) = (d c / q) / K0 := fun c => by push_cast; field_simp
  have hset : RealSetup P d μ n1 κ (δ / K0) := by
    refine ⟨fun w c => min_le_right _ _, fun w c => ?_, Nat.tendsto_div_const_atTop hKq.ne', hκ, hη, ?_, ?_, ?_⟩
    · show w / (K0 * q) * d c ≤ w
      exact (Nat.mul_le_mul_left _ (hdq c)).trans (Nat.div_mul_le_self _ _)
    · have : ∀ c, ∀ᶠ w : ℕ in atTop, κ < ((n1 w c : ℕ) : ℝ) / w := fun c =>
        (hr1 c).eventually (lt_mem_nhds (by
          rw [hκdef, lt_div_iff₀ hK0r]
          have := hρ0c c
          have : ρ0 / (4 * K0) * K0 = ρ0 / 4 := by field_simp
          linarith))
      filter_upwards [Filter.eventually_all.2 this, eventually_gt_atTop 0] with w h hw c
      have hw' : (0 : ℝ) < w := by exact_mod_cast hw
      exact ((lt_div_iff₀ hw').1 (h c)).le
    · have : ∀ c, ∀ᶠ w : ℕ in atTop, κ < (((μ w * d c : ℕ)) : ℝ) / w := fun c =>
        (hr2 c).eventually (lt_mem_nhds (by
          rw [hdq', hκdef, div_lt_div_iff₀ (by positivity) hK0r]
          have h1 := (abs_lt.1 (hdev c)).2
          have h2 : ρ0 / 2 ≤ (d c : ℝ) / q := by linarith [hρ0c c]
          nlinarith))
      filter_upwards [Filter.eventually_all.2 this, eventually_gt_atTop 0] with w h hw c
      have hw' : (0 : ℝ) < w := by exact_mod_cast hw
      exact ((lt_div_iff₀ hw').1 (h c)).le
    · have : ∀ c, ∀ᶠ w : ℕ in atTop, |((n1 w c : ℕ) : ℝ) / w - (((μ w * d c : ℕ)) : ℝ) / w| < δ / K0 := fun c => by
        have hl := ((hr1 c).sub (hr2 c)).abs
        refine hl.eventually (gt_mem_nhds ?_)
        rw [hdq', ← sub_div, abs_div, abs_of_pos hK0r, div_lt_div_iff_of_pos_right hK0r]
        exact hdev c
      filter_upwards [Filter.eventually_all.2 this, eventually_gt_atTop 0] with w h hw c
      have hw' : (0 : ℝ) < w := by exact_mod_cast hw
      have := (h c).le
      rw [← sub_div, abs_div, abs_of_pos hw', div_le_iff₀ hw'] at this
      exact this
  have hcont : Continuous f := hf.continuous
  have hav := avg_prob hD hdD hφ L hL B hB hset K c f Lf hf Bf hfb ε' hε'
  have h2 : Tendsto (fun w => ClsDev P K c f (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f))
      (stabPsi P L B κ Bf Lf K (δ / K0) + ε') (n1 w)) atTop (𝓝 0) := by
    refine hav.congr fun w => ?_
    exact (cLaw_event_eq P hφm (n1 w) (hset.le1w w) c hcont _ _).symm.symm ▸ rfl
  have hmul : Tendsto (fun N : ℕ => K0 * N) atTop atTop := tendsto_id.const_mul_atTop' hK0
  refine (h2.comp hmul).congr' ?_
  have hle : ∀ c, ∀ᶠ N : ℕ in atTop, n N c ≤ K0 * N := fun c => by
    filter_upwards [(hn c).eventually (gt_mem_nhds (hρK c)), eventually_gt_atTop 0] with N h hN
    have hN' : (0 : ℝ) < N := by exact_mod_cast hN
    have := (div_lt_iff₀ hN').1 h
    exact_mod_cast this.le
  filter_upwards [Filter.eventually_all.2 hle] with N h
  have : n1 (K0 * N) = n N := by
    funext c'
    simp only [hn1, Nat.mul_div_cancel_left _ hK0]
    exact min_eq_left (h c')
  simp only [Function.comp, this]

end Concrete

/-! ### The theorem -/

section Final

/-- A rational point d / q within δ of ρ, with block size bound D. -/
structure Appr (P : CSpec) (ρ : Fin P.C → ℝ) (ρ0 : ℝ) (K0 : ℕ) where
  d : Fin P.C → ℕ
  D : ℕ
  hD : 0 < D
  hdD : ∀ c, d c ≤ D
  q : ℕ
  hq : 0 < q
  hdq : ∀ c, d c ≤ K0 * q
  δ : ℝ
  hδ : δ ≤ ρ0 / 2
  hdev : ∀ c, |ρ c - d c / q| < δ

/-- **Transfer to real class ratios** (bounded Lipschitz nonlinearities, bounded Lipschitz test functions). For class
    sizes with n_c(N) / N → ρ_c > 0 (any reals) the class-c average converges in probability to a deterministic L, and
    L is the limit of the block limits of every rational approximation d_c(j) / q(j) → ρ_c. No witness with nonzero L
    inside these hypotheses yet (todo P0.7.2 item 4). -/
theorem class_ray_transfer_real (P : CSpec) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (hφb : ∀ k, ∃ B : ℝ, ∀ u, |P.φ k u| ≤ B) (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c))) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (hfb : ∃ B : ℝ, ∀ u, |f u| ≤ B) :
    ∃ L : ℝ, (∀ ε : ℝ, 0 < ε →
        Tendsto (fun N => cLaw P (n N) {W | ε ≤ |cAvg P (n N) W K c f - L|}) atTop (𝓝 0)) ∧
      ∀ (D : ℕ → ℕ) (d : ℕ → Fin P.C → ℕ) (q : ℕ → ℕ) (hD : ∀ j, 0 < D j) (hdD : ∀ j c, d j c ≤ D j),
        (∀ c, Tendsto (fun j => (d j c : ℝ) / q j) atTop (𝓝 (ρ c))) →
        Tendsto (fun j => blockLimit (toBlock P (d j) (hD j) (hdD j)) K (classTest P (d j) (hdD j) c f))
          atTop (𝓝 L) := by
  classical
  choose L hL using hφ
  choose B hB using hφb
  obtain ⟨Bf, hBf⟩ := hfb
  have : Nonempty (Fin P.C) := ⟨c⟩
  obtain ⟨c0, hc0⟩ := Finite.exists_min ρ
  obtain ⟨c1, hc1⟩ := Finite.exists_max ρ
  set ρ0 := ρ c0 with hρ0def
  have hρ0 : 0 < ρ0 := hρ c0
  have hρ0c : ∀ c, ρ0 ≤ ρ c := hc0
  set K0 : ℕ := ⌈ρ c1⌉₊ + 2 with hK0def
  have hK0 : 0 < K0 := by omega
  have hK0r : (0 : ℝ) < K0 := by exact_mod_cast hK0
  have hρK : ∀ c, ρ c + 1 ≤ K0 := fun c => by
    have h1 := Nat.le_ceil (ρ c1)
    have h2 := hc1 c
    rw [hK0def]
    push_cast
    linarith
  set κ : ℝ := ρ0 / (4 * K0) with hκdef
  have hκ : 0 < κ := by positivity
  have hBf0 : 0 ≤ Bf := (abs_nonneg _).trans (hBf 0)
  set Ψ : ℝ → ℝ := fun δ => stabPsi P L B κ Bf Lf K (δ / K0) with hΨ
  have hΨ0 : Ψ 0 = 0 := by simp [hΨ, stabPsi_zero]
  have hΨc : Continuous Ψ := (stabPsi_continuous P L B κ Bf Lf K).comp (continuous_id.div_const _)
  have hΨm : Monotone Ψ := fun a b hab => stabPsi_mono P L B hκ hBf0 Lf K (div_le_div_of_nonneg_right hab hK0r.le)
  have hφ' : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k) := fun k => ⟨L k, hL k⟩
  have hρK' : ∀ c, ρ c < K0 := fun c => by linarith [hρK c]
  have : ∀ N, IsProbabilityMeasure (cLaw P (n N)) := fun N => inferInstance
  let ℓ : Appr P ρ ρ0 K0 → ℝ := fun a => blockLimit (toBlock P a.d a.hD a.hdD) K (classTest P a.d a.hdD c f)
  have hQ : ∀ (a : Appr P ρ ρ0 K0) (ε' : ℝ), 0 < ε' →
      Tendsto (fun N => cLaw P (n N) {W | Ψ a.δ + ε' ≤ |cAvg P (n N) W K c f - ℓ a|}) atTop (𝓝 0) :=
    fun a ε' hε' => real_Q P a.d a.hD a.hdD hφ' L hL B hB n ρ hn hρ0 hρ0c hK0 hρK' K c f Lf hf Bf hBf a.hq a.hdq
      a.hδ a.hdev ε' hε'
  have gap : ∀ a b : Appr P ρ ρ0 K0, |ℓ a - ℓ b| ≤ Ψ a.δ + Ψ b.δ := fun a b =>
    gap_le (fun N => cLaw P (n N)) (fun N W => cAvg P (n N) W K c f) (hQ a) (hQ b)
  -- the reference approximants d_j c = ⌊ρ_c m⌋ + 1, q_j = m = j + J + 1, δ_j = 2 / m
  set J : ℕ := ⌈4 / ρ0⌉₊ with hJ
  have hex : ∀ j : ℕ, ∃ a : Appr P ρ ρ0 K0, a.δ = 2 / ((j + J + 1 : ℕ) : ℝ) := by
    intro j
    set m : ℕ := j + J + 1 with hm
    have hmpos : 0 < m := by omega
    have hmr : (0 : ℝ) < m := by exact_mod_cast hmpos
    have hρm : ∀ c, 0 ≤ ρ c * m := fun c => by have := hρ c; positivity
    have hfl1 : ∀ c, ((⌊ρ c * m⌋₊ : ℕ) : ℝ) ≤ ρ c * m := fun c => Nat.floor_le (hρm c)
    have hfl2 : ∀ c, ρ c * m < ((⌊ρ c * m⌋₊ : ℕ) : ℝ) + 1 := fun c => Nat.lt_floor_add_one _
    have hbig : 4 / ρ0 ≤ m := by
      have := Nat.le_ceil (4 / ρ0)
      have h2 : (J : ℝ) ≤ m := by rw [hm]; push_cast; linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
      exact this.trans h2
    refine ⟨⟨fun c => ⌊ρ c * m⌋₊ + 1, Finset.univ.sup (fun c => ⌊ρ c * m⌋₊ + 1),
      lt_of_lt_of_le (Nat.succ_pos _) (Finset.le_sup (f := fun c => ⌊ρ c * m⌋₊ + 1) (Finset.mem_univ c)),
      fun c => Finset.le_sup (f := fun c => ⌊ρ c * m⌋₊ + 1) (Finset.mem_univ c), m, hmpos, fun c => ?_,
      2 / m, ?_, fun c => ?_⟩, rfl⟩
    · have h1 : ((⌊ρ c * m⌋₊ + 1 : ℕ) : ℝ) ≤ K0 * m := by
        push_cast
        have h3 := mul_le_mul_of_nonneg_right (hρK c) hmr.le
        have h4 : (1 : ℝ) ≤ m := by exact_mod_cast hmpos
        linarith [hfl1 c]
      exact_mod_cast h1
    · rw [div_le_div_iff₀ hmr (by norm_num)]
      have := (div_le_iff₀ hρ0).1 hbig
      linarith
    · have h1 : ρ c < ((⌊ρ c * m⌋₊ + 1 : ℕ) : ℝ) / m := by
        rw [lt_div_iff₀ hmr]
        push_cast
        linarith [hfl2 c]
      have h2 : ((⌊ρ c * m⌋₊ + 1 : ℕ) : ℝ) / m ≤ ρ c + 1 / m := by
        rw [div_le_iff₀ hmr]
        push_cast
        have : (ρ c + 1 / m) * m = ρ c * m + 1 := by field_simp
        linarith [hfl1 c]
      rw [abs_sub_comm, abs_of_pos (by linarith)]
      have : 1 / (m : ℝ) < 2 / m := by gcongr; norm_num
      linarith
  choose ref href using hex
  have hδlim : Tendsto (fun j => (ref j).δ) atTop (𝓝 0) := by
    simp only [href]
    refine tendsto_const_nhds.div_atTop ?_
    exact tendsto_natCast_atTop_atTop.comp (tendsto_atTop_mono (fun j => by show j ≤ j + J + 1; omega) tendsto_id)
  have hδanti : ∀ i j, i ≤ j → (ref j).δ ≤ (ref i).δ := fun i j hij => by
    rw [href, href]
    have : (0 : ℝ) < ((i + J + 1 : ℕ) : ℝ) := by positivity
    exact div_le_div_of_nonneg_left (by norm_num) this (by exact_mod_cast (by omega : i + J + 1 ≤ j + J + 1))
  have hΨlim : Tendsto (fun j => Ψ (ref j).δ) atTop (𝓝 0) := by
    have := (hΨc.tendsto 0).comp hδlim
    rwa [hΨ0] at this
  have hcau : CauchySeq (fun j => ℓ (ref j)) := by
    refine cauchySeq_of_le_tendsto_0 (fun N => 2 * Ψ (ref N).δ) (fun i j N hi hj => ?_) (by simpa using hΨlim.const_mul 2)
    rw [Real.dist_eq]
    refine (gap (ref i) (ref j)).trans ?_
    have := hΨm (hδanti N i hi)
    have := hΨm (hδanti N j hj)
    linarith
  obtain ⟨Ls, hLs⟩ := cauchySeq_tendsto_of_complete hcau
  have hbL : ∀ b : Appr P ρ ρ0 K0, |ℓ b - Ls| ≤ Ψ b.δ := fun b => by
    have h1 : Tendsto (fun j => |ℓ b - ℓ (ref j)|) atTop (𝓝 |ℓ b - Ls|) := (tendsto_const_nhds.sub hLs).abs
    have h2 : Tendsto (fun j => Ψ b.δ + Ψ (ref j).δ) atTop (𝓝 (Ψ b.δ + 0)) := tendsto_const_nhds.add hΨlim
    rw [add_zero] at h2
    exact le_of_tendsto_of_tendsto h1 h2 (Eventually.of_forall fun j => gap b (ref j))
  refine ⟨Ls, fun ε hε => ?_, fun D d q hD hdD hdr => ?_⟩
  · obtain ⟨j, hj⟩ := (hΨlim.eventually (gt_mem_nhds (by positivity : (0 : ℝ) < ε / 4))).exists
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hQ (ref j) (ε / 2) (half_pos hε))
      (fun N => zero_le) (fun N => measure_mono fun W (hW : ε ≤ |cAvg P (n N) W K c f - Ls|) => ?_)
    show Ψ (ref j).δ + ε / 2 ≤ |cAvg P (n N) W K c f - ℓ (ref j)|
    have h1 := hbL (ref j)
    have h2 := abs_sub_le (cAvg P (n N) W K c f) (ℓ (ref j)) Ls
    linarith
  · have hq0 : ∀ᶠ j in atTop, ∀ c, 0 < d j c ∧ 0 < q j ∧ d j c ≤ K0 * q j := by
      have h1 : ∀ c, ∀ᶠ j in atTop, 0 < (d j c : ℝ) / q j := fun c => (hdr c).eventually (lt_mem_nhds (hρ c))
      have h2 : ∀ c, ∀ᶠ j in atTop, (d j c : ℝ) / q j < K0 := fun c => (hdr c).eventually (gt_mem_nhds (hρK' c))
      filter_upwards [Filter.eventually_all.2 h1, Filter.eventually_all.2 h2] with j hj1 hj2 c
      have hq : 0 < q j := by
        rcases Nat.eq_zero_or_pos (q j) with h | h
        · have := hj1 c
          simp [h] at this
        · exact h
      have hqr : (0 : ℝ) < q j := by exact_mod_cast hq
      refine ⟨?_, hq, ?_⟩
      · have := (div_pos_iff_of_pos_right hqr).1 (hj1 c)
        exact_mod_cast this
      · have := ((div_lt_iff₀ hqr).1 (hj2 c)).le
        exact_mod_cast this
    set e : ℕ → ℝ := fun j => (∑ c' : Fin P.C, |ρ c' - (d j c' : ℝ) / q j|) + 1 / ((j : ℝ) + 1) with he
    have helim : Tendsto e atTop (𝓝 0) := by
      have h1 : Tendsto (fun j => ∑ c' : Fin P.C, |ρ c' - (d j c' : ℝ) / q j|) atTop (𝓝 0) := by
        simpa using tendsto_finsetSum (Finset.univ : Finset (Fin P.C)) fun c' _ =>
          ((tendsto_const_nhds (x := ρ c')).sub (hdr c')).abs
      have h2 : Tendsto (fun j : ℕ => 1 / ((j : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
      have := h1.add h2
      rw [add_zero] at this
      exact this
    have hΨe : Tendsto (fun j => Ψ (e j)) atTop (𝓝 0) := by
      have := (hΨc.tendsto 0).comp helim
      rwa [hΨ0] at this
    have hsmall : ∀ᶠ j in atTop, e j ≤ ρ0 / 2 := helim.eventually (ge_mem_nhds (by positivity))
    refine (tendsto_iff_dist_tendsto_zero.2 (squeeze_zero' (Eventually.of_forall fun j => dist_nonneg) ?_ hΨe))
    filter_upwards [hq0, hsmall] with j hj hs
    rw [Real.dist_eq]
    exact hbL ⟨d j, D j, hD j, hdD j, q j, (hj c).2.1, fun c' => (hj c').2.2, e j, hs, fun c' => by
      have h1 : |ρ c' - (d j c' : ℝ) / q j| ≤ ∑ c'' : Fin P.C, |ρ c'' - (d j c'' : ℝ) / q j| :=
        Finset.single_le_sum (f := fun c'' => |ρ c'' - (d j c'' : ℝ) / q j|) (fun _ _ => abs_nonneg _)
          (Finset.mem_univ c')
      have h2 : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
      simp only [he]
      linarith⟩

end Final

end TensorEngine.Blocks
