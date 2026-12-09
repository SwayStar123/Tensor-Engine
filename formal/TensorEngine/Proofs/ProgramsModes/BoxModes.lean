import TensorEngine.Proofs.ProgramsModes.RatioModes
import TensorEngine.Proofs.VardimRate.Summability

/-! P444 T2(ii): TP3's modes uniformly over a balanced box as the minimum width grows, each profile centred at the
    limit at its own ratios. -/

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal VardimRate

universe u

variable {C : Type} [DecidableEq C] [Fintype C] [Nonempty C]

/-- The profiles of the balanced box with ratio bound R. -/
abbrev BoxProfile (C : Type) [Fintype C] [Nonempty C] (R : ℝ) := {N : C → ℕ // Balanced N R (minDim N)}

/-- One profile's class-c rows, with the limit row frozen at the profile's own ratios. -/
abbrev profileRowModel (S : Spec C) (T : ℕ) (c : C) (N : C → ℕ) :=
  classRowModel S T c (minimumRatios N) fun _ => N

/-- TP3's modes uniformly over the box B_R (empty unless R ≥ 1) as min n → ∞, centred at `classRowLimit` at each profile's ratios. -/
structure BoxModes (S : Spec C) (T : ℕ) (c : C) (R : ℝ) : Prop where
  exchangeable : ∀ N : C → ℕ, Blocks.Exchangeable ((law S N).map (classRows S T c N))
  real_means : ∀ f ∈ plTests (T + T), ∀ r : ℝ, 1 ≤ r → ∀ ε > 0, ∃ N₀ : ℕ, ∀ N : BoxProfile C R,
    N₀ ≤ minDim N.val →
      let Y := fun W => classAverage S T c N.val f W - S.classRowLimit T (minimumRatios N.val) c f
      MemLp Y (ENNReal.ofReal r) (law S N.val) ∧ lpNorm Y (ENNReal.ofReal r) (law S N.val) < ε
  mean : ∀ f ∈ plTests (T + T), ∀ ε > 0, ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val →
    ∀ i : Fin (N.val c), Integrable (fun W => f (classRows S T c N.val W i)) (law S N.val) ∧
      |∫ W, f (classRows S T c N.val W i) ∂law S N.val - S.classRowLimit T (minimumRatios N.val) c f| < ε
  conditionalL1 : ∀ f ∈ plTests (T + T), ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ N : BoxProfile C R, Ω → WIdx S N.val → ℝ),
    (∀ N, MeasurePreserving (W N) P (law S N.val)) → ∀ B : BoxProfile C R → MeasurableSpace Ω, (∀ N, B N ≤ mΩ) →
      ∀ ε > 0, ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val →
        ∫ ω, |condExp (B N) P (classAverage S T c N.val f ∘ W N) ω -
          S.classRowLimit T (minimumRatios N.val) c f| ∂P < ε
  distinct : ∀ (r : ℕ) (F : BoundedContinuousFunction (Fin r → Fin (T + T) → ℝ) ℝ), ∀ ε > 0, ∃ N₀ : ℕ,
    ∀ N : BoxProfile C R, N₀ ≤ minDim N.val → ∀ β : Fin r ↪ Fin (N.val c),
      |∫ W, F (fun i => classRows S T c N.val W (β i)) ∂law S N.val -
        ∫ ξ, F (fun i => (profileRowModel S T c N.val).limitRow (ξ i))
          ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c N.val).noise)| < ε

/-- One draw per box profile: under every coupling and every family of sub-σ-algebras, a.s. the conditional means
    track the moving centre uniformly in the minimum width (P72 Proposition 19 for conditional means). -/
def BoxConditionalAS (S : Spec C) (T : ℕ) (c : C) (R : ℝ) : Prop :=
  ∀ f ∈ plTests (T + T), ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (W : ∀ N : BoxProfile C R, Ω → WIdx S N.val → ℝ), (∀ N, MeasurePreserving (W N) P (law S N.val)) →
    ∀ B : BoxProfile C R → MeasurableSpace Ω, (∀ N, B N ≤ mΩ) →
      ∀ᵐ ω ∂P, ∀ ε > (0 : ℝ), ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val →
        |condExp (B N) P (classAverage S T c N.val f ∘ W N) ω - S.classRowLimit T (minimumRatios N.val) c f| < ε

omit [DecidableEq C] in
/-- Any sequence of balanced profiles with diverging minimum width has a subsequence with positive limiting ratios. -/
private lemma extract_box_ratios {R : ℝ} (N : ℕ → BoxProfile C R)
    (hmin : Tendsto (fun k => minDim (N k).val) atTop atTop) :
    ∃ (φ : ℕ → ℕ) (ρ : C → ℝ), StrictMono φ ∧ (∀ a, 0 < ρ a) ∧
      (∀ a, Tendsto (fun k => ((N (φ k)).val a : ℝ) / (minDim (N (φ k)).val : ℝ)) atTop (𝓝 (ρ a))) ∧
      Tendsto (fun k => (minDim (N (φ k)).val : ℝ)) atTop atTop := by
  let box : Set (C → ℝ) := Set.Icc (fun _ : C => (1 : ℝ)) (fun _ : C => R)
  have hcompact : IsCompact box := isCompact_Icc
  have hmem : ∀ k, minimumRatios (N k).val ∈ box := by
    intro k
    have hb := (N k).property
    have hpos : (0 : ℝ) < minDim (N k).val := lt_of_lt_of_le zero_lt_one hb.one_le
    exact ⟨fun a => (one_le_div₀ hpos).2 (hb.lower a),
      fun a => (div_le_iff₀ hpos).2 (hb.upper a)⟩
  obtain ⟨ρ, hρ, φ, hφ, hr⟩ := hcompact.tendsto_subseq hmem
  have hpos : ∀ a, 0 < ρ a := fun a => lt_of_lt_of_le zero_lt_one (hρ.1 a)
  exact ⟨φ, ρ, hφ, hpos, fun a => tendsto_pi_nhds.1 hr a,
    tendsto_natCast_atTop_atTop.comp (hmin.comp hφ.tendsto_atTop)⟩

variable {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)

include P

/-- The independent limit-row tuple integral varies continuously along converging positive ratios. -/
private lemma distinct_limit_tendsto (c : C) {n : ℕ → C → ℕ} {ρ : C → ℝ}
    (hpos : ∀ k a, 0 < n k a) (hmin : ∀ k, 0 < minDim (n k)) (hρ : ∀ a, 0 < ρ a)
    (hn : ∀ a, Tendsto (fun k => (n k a : ℝ) / (minDim (n k) : ℝ)) atTop (𝓝 (ρ a)))
    (hw : Tendsto (fun k => (minDim (n k) : ℝ)) atTop atTop)
    (r : ℕ) (F : BoundedContinuousFunction (Fin r → Fin (T + T) → ℝ) ℝ) :
    Tendsto (fun k => ∫ ξ, F (fun i => (profileRowModel S T c (n k)).limitRow (ξ i))
        ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c (n k)).noise)) atTop
      (𝓝 (∫ ξ, F (fun i => (classRowModel S T c ρ n).limitRow (ξ i))
        ∂Measure.pi (fun _ : Fin r => (classRowModel S T c ρ n).noise))) := by
  -- Scale each profile along a ray of fixed ratios to approximate its own limit tuple integral.
  let scaled (k m : ℕ) (a : C) : ℕ := (m + 1) * n k a
  let wScaled (k m : ℕ) : ℝ := ((m + 1 : ℕ) : ℝ) * (minDim (n k) : ℝ)
  have hρk (k : ℕ) (a : C) : 0 < minimumRatios (n k) a :=
    div_pos (Nat.cast_pos.2 (hpos k a)) (Nat.cast_pos.2 (hmin k))
  have hrScaled (k : ℕ) (a : C) :
      Tendsto (fun m => (scaled k m a : ℝ) / wScaled k m) atTop (𝓝 (minimumRatios (n k) a)) := by
    refine tendsto_const_nhds.congr fun m => ?_
    have hm0 : (((m + 1 : ℕ) : ℝ)) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero m)
    dsimp only [scaled, wScaled, minimumRatios]
    rw [Nat.cast_mul, mul_div_mul_left _ _ hm0]
  have hwScaled (k : ℕ) : Tendsto (wScaled k) atTop atTop := by
    refine tendsto_atTop_mono (fun m => ?_) tendsto_natCast_atTop_atTop
    have hm1 : (m : ℝ) ≤ ((m + 1 : ℕ) : ℝ) := Nat.cast_le.2 (Nat.le_succ m)
    have hmin1 : (1 : ℝ) ≤ (minDim (n k) : ℝ) := by exact_mod_cast Nat.succ_le_of_lt (hmin k)
    exact hm1.trans (le_mul_of_one_le_right (Nat.cast_nonneg (m + 1)) hmin1)
  have hchoose (k : ℕ) : ∃ m : ℕ, r ≤ (m + 1) * n k c ∧
      ∀ β : Fin r ↪ Fin ((m + 1) * n k c),
        |∫ W, F (fun i => classRows S T c (scaled k m) W (β i)) ∂law S (scaled k m) -
          ∫ ξ, F (fun i => (profileRowModel S T c (n k)).limitRow (ξ i))
            ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c (n k)).noise)| <
          1 / ((k : ℝ) + 1) := by
    have hpos_k : (0 : ℝ) < 1 / ((k : ℝ) + 1) := by positivity
    have hdist := (vardim_ratio_modes.{0} P (hρk k) (hrScaled k) (hwScaled k) c).distinct r F
      (1 / ((k : ℝ) + 1)) hpos_k
    obtain ⟨m, hmr, hm⟩ := ((eventually_ge_atTop r).and hdist).exists
    exact ⟨m, (hmr.trans (Nat.le_succ m)).trans (Nat.le_mul_of_pos_right (m + 1) (hpos k c)), hm⟩
  choose mk hfit hclose using hchoose
  -- Collect the chosen scaled profiles into a diagonal schedule whose ratios still tend to ρ.
  let diag (k : ℕ) (a : C) : ℕ := scaled k (mk k) a
  let wDiag (k : ℕ) : ℝ := wScaled k (mk k)
  have hrDiag (a : C) : Tendsto (fun k => (diag k a : ℝ) / wDiag k) atTop (𝓝 (ρ a)) := by
    refine (hn a).congr fun k => ?_
    have hm0 : (((mk k + 1 : ℕ) : ℝ)) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero (mk k))
    dsimp only [diag, scaled, wDiag, wScaled]
    rw [Nat.cast_mul, mul_div_mul_left _ _ hm0]
  have hwDiag : Tendsto wDiag atTop atTop := by
    refine tendsto_atTop_mono (fun k => ?_) hw
    have hm1 : (1 : ℝ) ≤ ((mk k + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_add_left 1 (mk k)
    exact le_mul_of_one_le_left (Nat.cast_nonneg (minDim (n k))) hm1
  refine Metric.tendsto_nhds.2 fun ε hε => ?_
  have hdiag := (vardim_ratio_modes.{0} P hρ hrDiag hwDiag c).distinct r F (ε / 2) (half_pos hε)
  obtain ⟨K, hK⟩ := exists_nat_one_div_lt (half_pos hε)
  filter_upwards [hdiag, eventually_ge_atTop K] with k hdk hkK
  let β : Fin r ↪ Fin (diag k c) := Fin.castLEEmb (hfit k)
  let L_k := ∫ ξ, F (fun i => (profileRowModel S T c (n k)).limitRow (ξ i))
    ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c (n k)).noise)
  let L_star := ∫ ξ, F (fun i => (classRowModel S T c ρ n).limitRow (ξ i))
    ∂Measure.pi (fun _ : Fin r => (classRowModel S T c ρ n).noise)
  let I_k := ∫ W, F (fun i => classRows S T c (diag k) W (β i)) ∂law S (diag k)
  have h1 : |I_k - L_k| < 1 / ((k : ℝ) + 1) := hclose k β
  have h2 : |I_k - L_star| < ε / 2 := hdk β
  have hKpos : (0 : ℝ) < (K : ℝ) + 1 := by positivity
  have hKk : (K : ℝ) + 1 ≤ (k : ℝ) + 1 := add_le_add (Nat.cast_le.2 hkK) le_rfl
  have h3 : 1 / ((k : ℝ) + 1) < ε / 2 := (one_div_le_one_div_of_le hKpos hKk).trans_lt hK
  rw [Real.dist_eq]
  calc
    |L_k - L_star| ≤ |L_k - I_k| + |I_k - L_star| := abs_sub_le L_k I_k L_star
    _ = |I_k - L_k| + |I_k - L_star| := by rw [abs_sub_comm L_k I_k]
    _ < ε / 2 + ε / 2 := add_lt_add (h1.trans h3) h2
    _ = ε := add_halves ε

/-- Along balanced profiles with diverging minimum, compactness of the ratio box and continuity of the limit in ρ
    reduce every mode to `vardim_ratio_modes` at a limit ratio. -/
theorem vardim_box_modes.{v} (c : C) (R : ℝ) : BoxModes.{v} S T c R := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro N
    exact (classRows_symmetric (ρ := minimumRatios N) (n := fun _ => N) c P).exchangeable 0
  · intro f hf r hr ε hε
    obtain ⟨Lf, pf, hfl⟩ := hf
    by_contra hnot
    have hex : ∀ k : ℕ, ∃ N : BoxProfile C R, k ≤ minDim N.val ∧
        ¬ (MemLp (fun W => classAverage S T c N.val f W - S.classRowLimit T (minimumRatios N.val) c f)
            (ENNReal.ofReal r) (law S N.val) ∧
          lpNorm (fun W => classAverage S T c N.val f W - S.classRowLimit T (minimumRatios N.val) c f)
            (ENNReal.ofReal r) (law S N.val) < ε) := by
      intro k
      by_contra hk
      exact hnot ⟨k, fun N hN => Classical.byContradiction fun h => hk ⟨N, hN, h⟩⟩
    choose N hmin hfail using hex
    obtain ⟨φ, ρ, -, hρ, hn, hw⟩ := extract_box_ratios N (tendsto_atTop_mono hmin tendsto_id)
    let n := fun k => (N (φ k)).val
    have hreal := (vardim_ratio_modes.{0} P hρ hn hw c).averages_real f ⟨Lf, pf, hfl⟩ r hr
    have hctr := classRowLimit_minimumRatios_tendsto S P hfl c hρ n hn
    obtain ⟨k, hmemk, hnormk, hctrk⟩ := (hreal.1.and
      (((tendsto_order.1 hreal.2).2 (ε / 2) (half_pos hε)).and
        (Metric.tendsto_nhds.1 hctr (ε / 2) (half_pos hε)))).exists
    have hmemk' : MemLp (fun W => classAverage S T c (n k) f W - S.classRowLimit T ρ c f)
        (ENNReal.ofReal r) (law S (n k)) := hmemk
    have hnormk' : lpNorm (fun W => classAverage S T c (n k) f W - S.classRowLimit T ρ c f)
        (ENNReal.ofReal r) (law S (n k)) < ε / 2 := hnormk
    have hfun : (fun W => classAverage S T c (n k) f W - S.classRowLimit T (minimumRatios (n k)) c f) =
        (fun W => classAverage S T c (n k) f W - S.classRowLimit T ρ c f) +
        (fun _ => S.classRowLimit T ρ c f - S.classRowLimit T (minimumRatios (n k)) c f) :=
      funext fun W => by
        dsimp only [Pi.add_apply]
        ring
    have hp1 : (1 : ℝ≥0∞) ≤ ENNReal.ofReal r := ENNReal.one_le_ofReal.2 hr
    have hp0 : ENNReal.ofReal r ≠ 0 := (zero_lt_one.trans_le hp1).ne'
    have hmem : MemLp (fun W => classAverage S T c (n k) f W - S.classRowLimit T (minimumRatios (n k)) c f)
        (ENNReal.ofReal r) (law S (n k)) := by
      rw [hfun]
      exact hmemk'.add (memLp_const _)
    have hlt : lpNorm (fun W => classAverage S T c (n k) f W - S.classRowLimit T (minimumRatios (n k)) c f)
        (ENNReal.ofReal r) (law S (n k)) < ε := by
      rw [Real.dist_eq, abs_sub_comm] at hctrk
      rw [hfun]
      calc
        _ ≤ lpNorm (fun W => classAverage S T c (n k) f W - S.classRowLimit T ρ c f)
                (ENNReal.ofReal r) (law S (n k)) +
              lpNorm (fun _ : WIdx S (n k) → ℝ =>
                S.classRowLimit T ρ c f - S.classRowLimit T (minimumRatios (n k)) c f)
                (ENNReal.ofReal r) (law S (n k)) := lpNorm_add_le hmemk' hp1
        _ = lpNorm (fun W => classAverage S T c (n k) f W - S.classRowLimit T ρ c f)
                (ENNReal.ofReal r) (law S (n k)) +
              |S.classRowLimit T ρ c f - S.classRowLimit T (minimumRatios (n k)) c f| := by
            rw [lpNorm_const' hp0 ENNReal.ofReal_ne_top
              (S.classRowLimit T ρ c f - S.classRowLimit T (minimumRatios (n k)) c f),
              probReal_univ, Real.one_rpow, mul_one, Real.norm_eq_abs]
        _ < ε / 2 + ε / 2 := add_lt_add hnormk' hctrk
        _ = ε := add_halves ε
    exact hfail (φ k) ⟨hmem, hlt⟩
  · intro f hf ε hε
    obtain ⟨Lf, pf, hfl⟩ := hf
    suffices h : ∃ N₀ : ℕ, ∀ N : BoxProfile C R, N₀ ≤ minDim N.val → ∀ i : Fin (N.val c),
        |∫ W, f (classRows S T c N.val W i) ∂law S N.val -
          S.classRowLimit T (minimumRatios N.val) c f| < ε by
      obtain ⟨N₀, hN₀⟩ := h
      exact ⟨N₀, fun N hN i =>
        ⟨classRows_integrable (ρ := minimumRatios N.val) (n := fun _ => N.val) c P f ⟨Lf, pf, hfl⟩ 0 i,
          hN₀ N hN i⟩⟩
    by_contra hnot
    have hex : ∀ k : ℕ, ∃ N : BoxProfile C R, k ≤ minDim N.val ∧
        ∃ i : Fin (N.val c), ε ≤ |∫ W, f (classRows S T c N.val W i) ∂law S N.val -
          S.classRowLimit T (minimumRatios N.val) c f| := by
      intro k
      by_contra hk
      refine hnot ⟨k, fun N hN i => ?_⟩
      by_contra hge
      exact hk ⟨N, hN, i, not_lt.1 hge⟩
    choose N hmin hfail using hex
    choose idx hidx using hfail
    obtain ⟨φ, ρ, -, hρ, hn, hw⟩ := extract_box_ratios N (tendsto_atTop_mono hmin tendsto_id)
    let n := fun k => (N (φ k)).val
    have hmean_ev := ((vardim_ratio_modes.{0} P hρ hn hw c).mean f ⟨Lf, pf, hfl⟩).2 (ε / 2) (half_pos hε)
    have hctr_ev := Metric.tendsto_nhds.1 (classRowLimit_minimumRatios_tendsto S P hfl c hρ n hn)
      (ε / 2) (half_pos hε)
    obtain ⟨k, hmk, hck⟩ := (hmean_ev.and hctr_ev).exists
    have h1 : |∫ W, f (classRows S T c (n k) W (idx (φ k))) ∂law S (n k) - S.classRowLimit T ρ c f| < ε / 2 :=
      hmk (idx (φ k))
    rw [Real.dist_eq, abs_sub_comm] at hck
    have hlt : |∫ W, f (classRows S T c (n k) W (idx (φ k))) ∂law S (n k) -
        S.classRowLimit T (minimumRatios (n k)) c f| < ε := by
      calc
        _ ≤ |∫ W, f (classRows S T c (n k) W (idx (φ k))) ∂law S (n k) - S.classRowLimit T ρ c f| +
            |S.classRowLimit T ρ c f - S.classRowLimit T (minimumRatios (n k)) c f| :=
              abs_sub_le _ _ _
        _ < ε / 2 + ε / 2 := add_lt_add h1 hck
        _ = ε := add_halves ε
    exact (not_lt_of_ge (hidx (φ k))) hlt
  · intro f hf Ω mΩ μ hμ W hW B hB ε hε
    obtain ⟨Lf, pf, hfl⟩ := hf
    by_contra hnot
    have hex : ∀ k : ℕ, ∃ N : BoxProfile C R, k ≤ minDim N.val ∧
        ε ≤ ∫ ω, |condExp (B N) μ (classAverage S T c N.val f ∘ W N) ω -
          S.classRowLimit T (minimumRatios N.val) c f| ∂μ := by
      intro k
      by_contra hk
      refine hnot ⟨k, fun N hN => ?_⟩
      by_contra hge
      exact hk ⟨N, hN, not_lt.1 hge⟩
    choose N hmin hfail using hex
    obtain ⟨φ, ρ, -, hρ, hn, hw⟩ := extract_box_ratios N (tendsto_atTop_mono hmin tendsto_id)
    let n := fun k => (N (φ k)).val
    have hL1 := (vardim_ratio_modes.{v} P hρ hn hw c).conditionalL1 f ⟨Lf, pf, hfl⟩ μ
      (fun k => W (N (φ k))) (fun k => hW (N (φ k))) (fun k => B (N (φ k))) (fun k => hB (N (φ k)))
    have hL1_ev := (tendsto_order.1 hL1).2 (ε / 2) (half_pos hε)
    have hctr_ev := Metric.tendsto_nhds.1 (classRowLimit_minimumRatios_tendsto S P hfl c hρ n hn)
      (ε / 2) (half_pos hε)
    obtain ⟨k, hL1k, hctrk⟩ := (hL1_ev.and hctr_ev).exists
    rw [Real.dist_eq, abs_sub_comm] at hctrk
    let g := condExp (B (N (φ k))) μ (classAverage S T c (n k) f ∘ W (N (φ k)))
    let ℓ := S.classRowLimit T (minimumRatios (n k)) c f
    let ℓstar := S.classRowLimit T ρ c f
    have hgi : Integrable g μ := integrable_condExp
    have hgi_ℓ : Integrable (fun ω => |g ω - ℓ|) μ := (hgi.sub' (integrable_const ℓ)).abs
    have hgi_star : Integrable (fun ω => |g ω - ℓstar|) μ := (hgi.sub' (integrable_const ℓstar)).abs
    have hL1k' : ∫ ω, |g ω - ℓstar| ∂μ < ε / 2 := hL1k
    have hlt : ∫ ω, |g ω - ℓ| ∂μ < ε := calc
      ∫ ω, |g ω - ℓ| ∂μ
          ≤ ∫ ω, (|g ω - ℓstar| + |ℓstar - ℓ|) ∂μ :=
            integral_mono hgi_ℓ (hgi_star.add (integrable_const |ℓstar - ℓ|))
              fun ω => abs_sub_le (g ω) ℓstar ℓ
      _ = (∫ ω, |g ω - ℓstar| ∂μ) + |ℓstar - ℓ| := by
            rw [integral_add hgi_star (integrable_const |ℓstar - ℓ|),
              integral_const, probReal_univ, one_smul]
      _ < ε / 2 + ε / 2 := add_lt_add hL1k' hctrk
      _ = ε := add_halves ε
    exact (not_lt_of_ge (hfail (φ k))) hlt
  · intro r F ε hε
    by_contra hnot
    have hex : ∀ k : ℕ, ∃ N : BoxProfile C R, k ≤ minDim N.val ∧
        ∃ β : Fin r ↪ Fin (N.val c),
          ε ≤ |∫ W, F (fun i => classRows S T c N.val W (β i)) ∂law S N.val -
            ∫ ξ, F (fun i => (profileRowModel S T c N.val).limitRow (ξ i))
              ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c N.val).noise)| := by
      intro k
      by_contra hk
      refine hnot ⟨k, fun N hN β => ?_⟩
      by_contra hge
      exact hk ⟨N, hN, β, not_lt.1 hge⟩
    choose N hmin hfail using hex
    choose β hβ using hfail
    obtain ⟨φ, ρ, -, hρ, hn, hw⟩ := extract_box_ratios N (tendsto_atTop_mono hmin tendsto_id)
    let n := fun k => (N (φ k)).val
    have hpos : ∀ k a, 0 < n k a := fun k a => (N (φ k)).property.pos a
    have hmin_pos : ∀ k, 0 < minDim (n k) := fun k => by
      exact_mod_cast (zero_lt_one.trans_le (N (φ k)).property.one_le)
    have hdist_ev := (vardim_ratio_modes.{0} P hρ hn hw c).distinct r F (ε / 2) (half_pos hε)
    have hlim_ev := Metric.tendsto_nhds.1
      (distinct_limit_tendsto P c hpos hmin_pos hρ hn hw r F) (ε / 2) (half_pos hε)
    obtain ⟨k, hdk, hlk⟩ := (hdist_ev.and hlim_ev).exists
    rw [Real.dist_eq, abs_sub_comm] at hlk
    let I_k := ∫ W, F (fun i => classRows S T c (n k) W (β (φ k) i)) ∂law S (n k)
    let L_k := ∫ ξ, F (fun i => (profileRowModel S T c (n k)).limitRow (ξ i))
      ∂Measure.pi (fun _ : Fin r => (profileRowModel S T c (n k)).noise)
    let L_star := ∫ ξ, F (fun i => (classRowModel S T c ρ n).limitRow (ξ i))
      ∂Measure.pi (fun _ : Fin r => (classRowModel S T c ρ n).noise)
    have h1 : |I_k - L_star| < ε / 2 := hdk (β (φ k))
    have h2 : |L_star - L_k| < ε / 2 := hlk
    have hlt : |I_k - L_k| < ε := calc
      |I_k - L_k| ≤ |I_k - L_star| + |L_star - L_k| := abs_sub_le I_k L_star L_k
      _ < ε / 2 + ε / 2 := add_lt_add h1 h2
      _ = ε := add_halves ε
    exact (not_lt_of_ge (hβ (φ k))) hlt

/-- The centred second moment of a class average around its moving limit is uniformly bounded on a balanced box. -/
private lemma box_centered_sq_bound (c : C) (R : ℝ) {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}
    (hf : Limits.PseudoLipschitz f Lf pf) :
    ∃ V : ℝ, 0 ≤ V ∧ ∀ N : BoxProfile C R,
      MemLp (classAverage S T c N.val f) 2 (law S N.val) ∧
      ∫ W, |classAverage S T c N.val f W - S.classRowLimit T (minimumRatios N.val) c f| ^ 2
        ∂law S N.val ≤ V := by
  -- Continuity of the moving limit on the compact ratio box bounds it uniformly.
  let box : Set (C → ℝ) := Set.Icc (fun _ : C => (1 : ℝ)) (fun _ : C => R)
  have hcompact : IsCompact box := isCompact_Icc
  have hcont : ContinuousOn (fun ρ => S.classRowLimit T ρ c f) box := fun ρ hρ =>
    (P.classRowLimit_continuousAt hf c (fun a => lt_of_lt_of_le zero_lt_one (hρ.1 a))).continuousWithinAt
  obtain ⟨M₀, hM₀⟩ := hcompact.exists_bound_of_continuousOn hcont
  let M : ℝ := max M₀ 0
  have hM : ∀ N : BoxProfile C R, |S.classRowLimit T (minimumRatios N.val) c f| ≤ M := by
    intro N
    have hb := N.property
    have hpos : (0 : ℝ) < minDim N.val := lt_of_lt_of_le zero_lt_one hb.one_le
    have hmem : minimumRatios N.val ∈ box :=
      ⟨fun a => (one_le_div₀ hpos).2 (hb.lower a), fun a => (div_le_iff₀ hpos).2 (hb.upper a)⟩
    rw [← Real.norm_eq_abs]
    exact (hM₀ _ hmem).trans (le_max_left _ _)
  obtain ⟨V₀, hV₀⟩ := classAverage_moment_bound c P R hf 0 1
  have h2 : (0 : ℝ) ≤ 2 := by norm_num
  let V : ℝ := 2 * max V₀ 0 + 2 * M ^ 2
  have hV_nonneg : 0 ≤ V := add_nonneg (mul_nonneg h2 (le_max_right V₀ 0)) (mul_nonneg h2 (sq_nonneg M))
  refine ⟨V, hV_nonneg, fun N => ?_⟩
  let A := classAverage S T c N.val f
  let ℓ := S.classRowLimit T (minimumRatios N.val) c f
  have hAc : Continuous A := continuous_classAverage c (fun _ h => P.continuous_input h)
    (fun _ h => P.continuous_moment h) N.val hf.continuous
  obtain ⟨hAi, hAV⟩ := hV₀ N.val (minDim N.val) N.property
  simp only [sub_zero, one_add_one_eq_two, sq_abs] at hAi hAV
  have hAi' : Integrable (fun W => A W ^ 2) (law S N.val) := hAi
  have hA2 : MemLp A 2 (law S N.val) := (memLp_two_iff_integrable_sq hAc.aestronglyMeasurable).2 hAi'
  refine ⟨hA2, ?_⟩
  have hpt (W : WIdx S N.val → ℝ) : |A W - ℓ| ^ 2 ≤ 2 * A W ^ 2 + 2 * M ^ 2 := by
    have hℓ2 : ℓ ^ 2 ≤ M ^ 2 := by
      rw [← sq_abs ℓ]
      exact pow_le_pow_left₀ (abs_nonneg ℓ) (hM N) 2
    have hid : (A W - ℓ) ^ 2 + (A W + ℓ) ^ 2 = 2 * A W ^ 2 + 2 * ℓ ^ 2 := by ring
    have h0 : 0 ≤ (A W + ℓ) ^ 2 := sq_nonneg _
    rw [sq_abs]
    linarith
  calc
    ∫ W, |A W - ℓ| ^ 2 ∂law S N.val
        ≤ ∫ W, (2 * A W ^ 2 + 2 * M ^ 2) ∂law S N.val :=
          integral_mono_of_nonneg (ae_of_all _ fun W => sq_nonneg _)
            ((hAi'.const_mul 2).add (integrable_const (2 * M ^ 2))) (ae_of_all _ hpt)
    _ = 2 * (∫ W, A W ^ 2 ∂law S N.val) + 2 * M ^ 2 := by
          rw [integral_add (hAi'.const_mul 2) (integrable_const (2 * M ^ 2)),
            integral_const_mul, integral_const, probReal_univ, one_smul]
    _ ≤ 2 * max V₀ 0 + 2 * M ^ 2 :=
          add_le_add (mul_le_mul_of_nonneg_left (hAV.trans (le_max_left V₀ 0)) h2) le_rfl

/-- (G1) at order 2(|C| + 1), (UM) and conditional Markov make the conditional tails summable over the box. -/
theorem vardim_box_conditional_as.{v} (c : C) (R : ℝ) : BoxConditionalAS.{v} S T c R := by
  intro f hf Ω mΩ μ hμ W hW B hB
  by_cases hR : 1 ≤ R
  swap
  · exact ae_of_all μ fun _ _ _ => ⟨0, fun N _ => absurd N.property.R_one_le hR⟩
  obtain ⟨Lf, pf, hfl⟩ := hf
  let s : ℕ := Fintype.card C + 1
  let error (N : BoxProfile C R) (ω : Ω) : ℝ :=
    |condExp (B N) μ (classAverage S T c N.val f ∘ W N) ω -
      S.classRowLimit T (minimumRatios N.val) c f|
  refine ae_uniform_of_profile_tails (balanced_profile_sum R hR s (Nat.lt_succ_self _)) μ error
    fun ε hε => ?_
  obtain ⟨V, hV0, hV⟩ := box_centered_sq_bound P c R hfl
  obtain ⟨K, hK, htail⟩ := vardim_feedback_balanced_rate (R := R) S P hfl c (half_pos hε) (2 * s)
  have h2 : (0 : ℝ) ≤ 2 := by norm_num
  let K' : ℝ := 2 / ε * K ^ (1 / 2 : ℝ) * V ^ (1 / 2 : ℝ)
  have hK' : 0 ≤ K' := mul_nonneg (mul_nonneg (div_nonneg h2 hε.le)
    (Real.rpow_nonneg hK _)) (Real.rpow_nonneg hV0 _)
  refine ⟨ENNReal.ofReal K', ENNReal.ofReal_ne_top, fun N => ?_⟩
  let A := classAverage S T c N.val f
  let ℓ := S.classRowLimit T (minimumRatios N.val) c f
  have hpos : (0 : ℝ) < minDim N.val := zero_lt_one.trans_le N.property.one_le
  have hAc : Continuous A := continuous_classAverage c (fun _ h => P.continuous_input h)
    (fun _ h => P.continuous_moment h) N.val hfl.continuous
  obtain ⟨hA2, hmomA⟩ := hV N
  have hAWm : Measurable[mΩ] (A ∘ W N) := hAc.measurable.comp (hW N).measurable
  have hAW2 : MemLp (A ∘ W N) 2 μ := hA2.comp_measurePreserving (hW N)
  -- Pull both the deviation tail and the centred second moment back to the Gaussian seed law.
  let E : Set (WIdx S N.val → ℝ) := {w | ε / 2 ≤ |A w - ℓ|}
  have hE : MeasurableSet E := measurableSet_le measurable_const ((hAc.sub continuous_const).abs).measurable
  have hprob_eq : μ.real {ω | ε / 2 ≤ |(A ∘ W N) ω - ℓ|} = (law S N.val).real E :=
    (map_measureReal_apply (μ := μ) (hW N).measurable hE).symm.trans
      (congrArg (fun ν : Measure (WIdx S N.val → ℝ) => ν.real E) (hW N).map_eq)
  have hprob_le : (law S N.val).real E ≤ K * (minDim N.val : ℝ) ^ (-((2 * s : ℕ) : ℤ)) :=
    ENNReal.toReal_le_of_le_ofReal (mul_nonneg hK (zpow_nonneg hpos.le _)) (htail N.val N.property)
  have hpow : ((minDim N.val : ℝ) ^ (-((2 * s : ℕ) : ℤ))) ^ (1 / 2 : ℝ) =
      (minDim N.val : ℝ) ^ (-(s : ℤ)) := by
    have hexp : (((-((2 * s : ℕ) : ℤ) : ℤ) : ℝ) * (1 / 2 : ℝ)) = (((-(s : ℤ)) : ℤ) : ℝ) := by
      push_cast
      ring
    rw [← Real.rpow_intCast_mul hpos.le, hexp, Real.rpow_intCast]
  have hprob_sqrt : μ.real {ω | ε / 2 ≤ |(A ∘ W N) ω - ℓ|} ^ (1 / 2 : ℝ) ≤
      K ^ (1 / 2 : ℝ) * (minDim N.val : ℝ) ^ (-(s : ℤ)) := by
    rw [hprob_eq]
    calc
      (law S N.val).real E ^ (1 / 2 : ℝ)
          ≤ (K * (minDim N.val : ℝ) ^ (-((2 * s : ℕ) : ℤ))) ^ (1 / 2 : ℝ) :=
            Real.rpow_le_rpow measureReal_nonneg hprob_le (by norm_num)
      _ = K ^ (1 / 2 : ℝ) * ((minDim N.val : ℝ) ^ (-((2 * s : ℕ) : ℤ))) ^ (1 / 2 : ℝ) :=
            Real.mul_rpow hK (zpow_nonneg hpos.le _)
      _ = K ^ (1 / 2 : ℝ) * (minDim N.val : ℝ) ^ (-(s : ℤ)) := by rw [hpow]
  have hcont_sq : Continuous (fun w => |A w - ℓ| ^ 2) := ((hAc.sub continuous_const).abs).pow 2
  have hmom_eq : (∫ ω, |(A ∘ W N) ω - ℓ| ^ 2 ∂μ) = ∫ w, |A w - ℓ| ^ 2 ∂law S N.val :=
    (integral_map (μ := μ) (hW N).measurable.aemeasurable hcont_sq.aestronglyMeasurable).symm.trans
      (congrArg (fun ν : Measure (WIdx S N.val → ℝ) => ∫ w, |A w - ℓ| ^ 2 ∂ν) (hW N).map_eq)
  have hmom_sqrt : (∫ ω, |(A ∘ W N) ω - ℓ| ^ 2 ∂μ) ^ (1 / 2 : ℝ) ≤ V ^ (1 / 2 : ℝ) := by
    rw [hmom_eq]
    exact Real.rpow_le_rpow (integral_nonneg fun _ => sq_nonneg _) hmomA (by norm_num)
  have hreal : μ.real {ω | ε ≤ error N ω} ≤ K' * (minDim N.val : ℝ) ^ (-(s : ℤ)) := calc
    μ.real {ω | ε ≤ error N ω}
        ≤ 2 / ε * μ.real {ω | ε / 2 ≤ |(A ∘ W N) ω - ℓ|} ^ (1 / 2 : ℝ) *
            (∫ ω, |(A ∘ W N) ω - ℓ| ^ 2 ∂μ) ^ (1 / 2 : ℝ) :=
          condMean_deviation_le_sqrt_tail (hB N) hAWm hAW2 ℓ hε
    _ ≤ 2 / ε * (K ^ (1 / 2 : ℝ) * (minDim N.val : ℝ) ^ (-(s : ℤ))) * V ^ (1 / 2 : ℝ) := by
          refine mul_le_mul ?_ hmom_sqrt (Real.rpow_nonneg (integral_nonneg fun _ => sq_nonneg _) _) ?_
          · exact mul_le_mul_of_nonneg_left hprob_sqrt (div_nonneg h2 hε.le)
          · exact mul_nonneg (div_nonneg h2 hε.le)
              (mul_nonneg (Real.rpow_nonneg hK _) (zpow_nonneg hpos.le _))
    _ = K' * (minDim N.val : ℝ) ^ (-(s : ℤ)) := by
          dsimp only [K']
          ring
  rw [← ofReal_measureReal (measure_ne_top μ {ω | ε ≤ error N ω})]
  calc
    ENNReal.ofReal (μ.real {ω | ε ≤ error N ω})
        ≤ ENNReal.ofReal (K' * (minDim N.val : ℝ) ^ (-(s : ℤ))) := ENNReal.ofReal_le_ofReal hreal
    _ = ENNReal.ofReal K' * ((minDim N.val : ℝ≥0∞)⁻¹) ^ s := by
          rw [ofReal_mul_zpow_neg hK' hpos s, ENNReal.ofReal_natCast]

#print axioms vardim_box_modes
#print axioms vardim_box_conditional_as

end TensorEngine.ProgramsModes
