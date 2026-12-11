-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.BadRows
import TensorEngine.Proofs.RankFree.ModeRate

open MeasureTheory Finset Filter Topology
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma oscillation_envelope_cutoff (S : Set ℕ) {k q d : ℕ} (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k) {θ₀ : Row d}
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀) :
    ∀ ε > 0, ∃ δ > 0, ∃ D : Row k → ℝ, Measurable D ∧ Measurable.PolyBounded D ∧
      (∫ u, D u ∂P.law k) < ε ∧
      (∀ᵐ u ∂P.law k, ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ → |f (v, a) - f (u, θ₀)| ^ q ≤ D u) := by
  intro ε hε
  obtain ⟨p, ρ, hρ, A, hA, D, hD, hlim, hosc⟩ := hf.2.2
  let μ := P.law k
  have hrad : ∀ᶠ r : ℝ in 𝓝[>] 0, r ∈ Set.Ioc 0 ρ := by
    have hpos : ∀ᶠ r : ℝ in 𝓝[>] 0, 0 < r := self_mem_nhdsWithin
    have hlt : ∀ᶠ r : ℝ in 𝓝[>] 0, r < ρ :=
      nhdsWithin_le_nhds (Iio_mem_nhds hρ)
    exact hpos.mp (hlt.mono fun r hr hpos => ⟨hpos, hr.le⟩)
  rcases hq with rfl | rfl
  · obtain ⟨δ, hδ, hsmall⟩ := (hrad.and (hlim.eventually (Iio_mem_nhds hε))).exists
    refine ⟨δ, hδ.1, D δ, (hD δ hδ).1, ⟨A, p, fun u => ?_⟩, hsmall, ?_⟩
    · rw [abs_of_nonneg ((hD δ hδ).2 u).1]
      exact ((hD δ hδ).2 u).2
    · filter_upwards [hosc] with u hu
      intro v a hv ha
      simpa only [pow_one] using hu δ hδ v a hv ha
  · let B (u : Row k) := A * (1 + ‖u‖) ^ p
    have hB (q : ℕ) : Integrable (fun u => B u ^ q) μ := by
      simpa only [B, mul_pow, ← pow_mul] using (hstats.moments (p * q)).const_mul (A ^ q)
    let C := ∫ u, B u ^ 3 ∂μ
    let T := 2 * |C| / ε + 1
    have hT : 0 < T := by dsimp [T]; positivity
    have hCT : C / T < ε / 2 := by
      apply (div_lt_iff₀ hT).2
      have he : ε * T = 2 * |C| + ε := by
        dsimp [T]
        field_simp [hε.ne'] <;> ring
      nlinarith [le_abs_self C]
    obtain ⟨δ, hδ, hsmall⟩ := (hrad.and
      (hlim.eventually (Iio_mem_nhds (show 0 < ε / (2*T) by positivity)))).exists
    have hd0 u : 0 ≤ D δ u := ((hD δ hδ).2 u).1
    have hdB u : D δ u ≤ B u := ((hD δ hδ).2 u).2
    have hd₁ : Integrable (D δ) μ := by
      have hb₁ : Integrable B μ := by simpa only [pow_one] using hB 1
      refine hb₁.mono' (hD δ hδ).1.aestronglyMeasurable ?_
      exact ae_of_all _ fun u => by rw [Real.norm_eq_abs, abs_of_nonneg (hd0 u)]; exact hdB u
    have hd₂ : Integrable (fun u => D δ u ^ 2) μ := by
      refine (hB 2).mono' ((hD δ hδ).1.pow_const _).aestronglyMeasurable ?_
      exact ae_of_all _ fun u => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact pow_le_pow_left₀ (hd0 u) (hdB u) _
    have hbd u : D δ u ^ 2 ≤ T * D δ u + B u ^ 3 / T := by
      by_cases hh : D δ u ≤ T
      · nlinarith [mul_le_mul_of_nonneg_right hh (hd0 u),
          div_nonneg (pow_nonneg ((hd0 u).trans (hdB u)) 3) hT.le]
      · have htb : T ≤ B u := (lt_of_not_ge hh).le.trans (hdB u)
        have hp : T * D δ u ^ 2 ≤ B u ^ 3 := by
          calc
            _ ≤ B u * B u ^ 2 :=
              mul_le_mul htb (pow_le_pow_left₀ (hd0 u) (hdB u) 2) (sq_nonneg _) ((hd0 u).trans (hdB u))
            _ = _ := by ring
        have hh' := (le_div_iff₀ hT).2 (by simpa only [mul_comm] using hp)
        nlinarith [mul_nonneg hT.le (hd0 u)]
    have hlim₂ : (∫ u, D δ u ^ 2 ∂μ) < ε := by
      have hInt := integral_mono hd₂ ((hd₁.const_mul T).add ((hB 3).div_const T)) hbd
      change (∫ u, D δ u ^ 2 ∂μ) ≤ ∫ u, T * D δ u + B u ^ 3 / T ∂μ at hInt
      rw [integral_add (hd₁.const_mul T) ((hB 3).div_const T), integral_const_mul, integral_div] at hInt
      have hl : T * (∫ u, D δ u ∂μ) < ε / 2 := by
        have hh := mul_lt_mul_of_pos_left hsmall hT
        convert hh using 1
        field_simp [hT.ne']
      linarith [show (∫ u, B u ^ 3 ∂μ) / T < ε / 2 from hCT]
    refine ⟨δ, hδ.1, fun u => D δ u ^ 2, (hD δ hδ).1.pow_const _,
      ⟨A ^ 2, p * 2, fun u => ?_⟩, hlim₂, ?_⟩
    · rw [abs_of_nonneg (sq_nonneg _)]
      simpa only [B, mul_pow, ← pow_mul] using pow_le_pow_left₀ (hd0 u) (hdB u) 2
    · filter_upwards [hosc] with u hu
      intro v a hv ha
      exact pow_le_pow_left₀ (abs_nonneg _) (hu δ hδ v a hv ha) 2

lemma transfer_at_tolerance (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀)
    {ε δ : ℝ} (hε : 0 < ε) (hδ : 0 < δ)
    (D : Row k → ℝ) (hD : Measurable D) (hDpoly : Measurable.PolyBounded D)
    (hmean : (∫ u, D u ∂P.law k) < ε / 2)
    (hgood : ∀ᵐ u ∂P.law k, ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ →
      |f (v, a) - f (u, θ₀)| ^ q ≤ D u)
    (hbad : Conv mode.rate (fun n W => P.badRowError q δ W (θ n W) θ₀ f) 0) :
    mode.rate fun n => matsLaw M n {W | ε ≤
      |(avg fun i => |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) - 0|} := by
  classical
  let μ := P.law k
  let good (u : Row k) : Prop := ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ →
    |f (v, a) - f (u, θ₀)| ^ q ≤ D u
  let N := toMeasurable μ {u | ¬ good u}
  have hN : MeasurableSet N := measurableSet_toMeasurable _ _
  have hN₀ : μ N = 0 := by
    rw [measure_toMeasurable]
    exact ae_iff.mp hgood
  let A (n : ℕ) := {W : Draw M n | ∃ i, P.frozenRows k n W i ∈ N}
  let B (n : ℕ) := {W : Draw M n | δ ≤ ‖θ n W - θ₀‖}
  let C (n : ℕ) := {W : Draw M n | ε / 2 ≤ avg (fun i => D (P.frozenRows k n W i))}
  let E (n : ℕ) := {W : Draw M n | ε / 2 ≤ P.badRowError q δ W (θ n W) θ₀ f}
  have ε₂ : 0 < ε / 2 := by positivity
  have of_fast {a : ℕ → ENNReal} (ha : Rate.FastRate a) : mode.rate a := by
    cases mode with
    | fast => exact ha
    | probability => exact Rate.rateIdeal_invSqRate.null ha.invSqRate
  have hA : mode.rate fun n => matsLaw M n (A n) := of_fast (hstats.nullRows N hN hN₀)
  have hb := mode.cv_map_tuple θ θ₀ hθ (fun v => ‖v - θ₀‖)
    ((continuous_id.sub continuous_const).norm.continuousAt)
  have hB : mode.rate fun n => matsLaw M n (B n) := by
    simpa only [B, sub_self, norm_zero, sub_zero, abs_of_nonneg (norm_nonneg _)] using hb δ hδ
  have hC : mode.rate fun n => matsLaw M n (C n) := by
    have ht := hstats.average D hD hDpoly (ε / 2 - ∫ u, D u ∂μ) (sub_pos.mpr hmean)
    apply of_fast
    refine ht.mono (fun n _ => measure_mono (fun W hW => ?_))
    change ε / 2 ≤ avg (fun i => D (P.frozenRows k n W i)) at hW
    exact (sub_le_sub_right hW _).trans (le_abs_self _)
  have hE : mode.rate fun n => matsLaw M n (E n) :=
    mode.rate_mono (fun n => measure_mono (fun W hW => by
      change ε/2 ≤ P.badRowError q δ W (θ n W) θ₀ f at hW
      change ε/2 ≤ |P.badRowError q δ W (θ n W) θ₀ f - 0|
      rw [sub_zero]
      exact hW.trans (le_abs_self _))) (hbad (ε / 2) ε₂)
  refine mode.rate_mono ?_ (mode.rate_add (mode.rate_add hA hB) (mode.rate_add hC hE))
  intro n
  refine (measure_mono (t := (A n ∪ B n) ∪ (C n ∪ E n)) ?_).trans
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) (measure_union_le _ _)))
  intro W hW
  by_contra hbadW
  simp only [Set.mem_union, not_or] at hbadW
  have hs : ‖θ n W - θ₀‖ ≤ δ := le_of_lt (lt_of_not_ge hbadW.1.2)
  have hg (i : Fin n) : good (P.frozenRows k n W i) :=
    by_contra fun hng => hbadW.1.1 ⟨i, subset_toMeasurable μ _ hng⟩
  let err (i : Fin n) := |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q
  have hbound : avg err ≤ avg (fun i => D (P.frozenRows k n W i)) + P.badRowError q δ W (θ n W) θ₀ f := by
    unfold Program.badRowError avg
    rw [← add_div, ← Finset.sum_add_distrib]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
    apply Finset.sum_le_sum
    intro i _
    by_cases hi : δ < ‖P.rows k n W i - P.frozenRows k n W i‖
    · simp only [ite_eq_left hi]
      have hD₀ : 0 ≤ D (P.frozenRows k n W i) := by
        have hq0 : q ≠ 0 := by omega
        simpa [hq0] using hg i (P.frozenRows k n W i) θ₀ (by simpa using hδ.le) (by simpa using hδ.le)
      exact le_add_of_nonneg_left hD₀
    · simpa only [ite_eq_right hi, add_zero] using
        hg i (P.rows k n W i) (θ n W) (not_lt.mp hi) hs
  change ε ≤ |avg err - 0| at hW
  rw [sub_zero, abs_of_nonneg (by unfold avg err; positivity)] at hW
  have hc : avg (fun i => D (P.frozenRows k n W i)) < ε/2 :=
    lt_of_not_ge hbadW.2.1
  have he : P.badRowError q δ W (θ n W) θ₀ f < ε/2 := lt_of_not_ge hbadW.2.2
  linarith

lemma mixed_transfer_of_cutoff (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀)
    (hcut : ∀ ε > 0, ∃ δ > 0, ∃ D : Row k → ℝ, Measurable D ∧ Measurable.PolyBounded D ∧
      (∫ u, D u ∂P.law k) < ε ∧
      (∀ᵐ u ∂P.law k, ∀ v a, ‖v - u‖ ≤ δ → ‖a - θ₀‖ ≤ δ → |f (v, a) - f (u, θ₀)| ^ q ≤ D u)) :
    Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) 0 := by
  intro ε hε
  obtain ⟨δ, hδ, D, hD, hDpoly, hmean, hgood⟩ := hcut (ε / 2) (by positivity)
  exact transfer_at_tolerance P mode S hk hq hstats hrow hmom θ θ₀ hθ f hf
    hε hδ D hD hDpoly hmean hgood
    (bad_rows_small P mode S hq hstats hrow hmom θ θ₀ hθ f hf.2.1 hδ)

lemma mixed_transfer (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀) :
    Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) 0 := by
  exact mixed_transfer_of_cutoff P mode S hk hq hstats hrow hmom θ θ₀ hθ f hf
    (oscillation_envelope_cutoff P S hq hstats f hf)

lemma frozen_readout_poly {k d : ℕ} (S : Set ℕ) {f : Kernel k d} {θ : Row d}
    (h : MixedGrowth S 1 f θ) : Measurable.PolyBounded (fun u => f (u, θ)) := by
  obtain ⟨ρ, hρ, A, hA, p₁, p₂, α, hα, hα', hf⟩ := h
  refine ⟨3 * A, p₁ + p₂ + 2, fun u => ?_⟩
  let b := 1 + ‖u‖
  have hb : 1 ≤ b := by dsimp [b]; linarith [norm_nonneg u]
  have hS : 1 + ‖mask S u‖ ≤ b := add_le_add le_rfl (mask_norm_le S u)
  have hSc : 1 + ‖mask Sᶜ u‖ ≤ b := add_le_add le_rfl (mask_norm_le Sᶜ u)
  have hpow (k : ℕ) (hk : k ≤ p₁ + p₂ + 2) : b ^ k ≤ b ^ (p₁ + p₂ + 2) :=
    pow_le_pow_right₀ hb hk
  have ha : (1 + ‖mask Sᶜ u‖) ^ α ≤ b ^ 2 := by
    refine (Real.rpow_le_rpow (by positivity) hSc hα).trans ?_
    rw [← Real.rpow_two]
    exact Real.rpow_le_rpow_of_exponent_le hb (by linarith)
  have h₁ : (1 + ‖mask S u‖) ^ p₁ ≤ b ^ (p₁ + p₂ + 2) :=
    (pow_le_pow_left₀ (by positivity) hS _).trans (hpow _ (by omega))
  have h₂ : (1 + ‖mask S u‖) ^ p₂ * (1 + ‖mask Sᶜ u‖) ^ α ≤ b ^ (p₁ + p₂ + 2) := by
    calc
      _ ≤ b ^ p₂ * b ^ 2 := mul_le_mul (pow_le_pow_left₀ (by positivity) hS _) ha (by positivity)
        (pow_nonneg (by linarith) _)
      _ = b ^ (p₂ + 2) := (pow_add _ _ _).symm
      _ ≤ _ := hpow _ (by omega)
  have h₃ : (1 + ‖mask Sᶜ u‖) ^ (2 / ((1 : ℕ) : ℝ)) ≤ b ^ (p₁ + p₂ + 2) := by
    rw [Nat.cast_one, div_one, Real.rpow_two]
    exact (pow_le_pow_left₀ (by positivity) hSc 2).trans (hpow _ (by omega))
  calc
    |f (u, θ)| ≤ _ := hf u θ (by simpa using hρ.le)
    _ ≤ A * (b ^ (p₁ + p₂ + 2) + b ^ (p₁ + p₂ + 2) + b ^ (p₁ + p₂ + 2)) :=
      mul_le_mul_of_nonneg_left (add_le_add (add_le_add h₁ h₂) h₃) hA
    _ = _ := by dsimp [b]; ring

lemma transfer_readout (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K)
    (hstats : P.FrozenStats k)
    (f : Kernel k (count L P.stage k)) (hf : Admissible S 1 f (P.law k) (fun l => P.star k l))
    (hclose : Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, fun l => P.emp (P.rows k n W) l) -
        f (P.frozenRows k n W i, fun l => P.star k l)|) 0) :
    P.testCv mode.rate k f := by
  let θ₀ : Row (count L P.stage k) := fun l => P.star k l
  let X (n : ℕ) (W : Draw M n) := avg fun i =>
    f (P.rows k n W i, fun l => P.emp (P.rows k n W) l)
  let Y (n : ℕ) (W : Draw M n) := avg fun i => f (P.frozenRows k n W i, θ₀)
  let c := ∫ u, f (u, θ₀) ∂P.law k
  have hy : Conv Rate.FastRate Y c :=
    hstats.average (fun u => f (u, θ₀)) (hf.1.comp (measurable_id.prodMk measurable_const))
      (frozen_readout_poly S hf.2.1)
  have hy' : Conv mode.rate Y c := by
    cases mode with
    | fast => exact hy
    | probability =>
      exact fun ε hε => Rate.rateIdeal_invSqRate.null ((hy ε hε).invSqRate)
  have hd : Conv mode.rate (fun n W => X n W - Y n W) 0 := by
    intro ε hε
    refine mode.rate_mono (fun n => ?_) (hclose ε hε)
    apply measure_mono
    intro W hW
    have hb : |X n W - Y n W| ≤ avg (fun i =>
        |f (P.rows k n W i, fun l => P.emp (P.rows k n W) l) - f (P.frozenRows k n W i, θ₀)|) := by
      simp only [X, Y, avg, ← sub_div, ← Finset.sum_sub_distrib]
      rw [abs_div, show |(n : ℝ)| = (n : ℝ) from abs_of_nonneg (Nat.cast_nonneg n)]
      exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)
    change ε ≤ |X n W - Y n W - 0| at hW
    simp only [sub_zero] at hW ⊢
    exact hW.trans (hb.trans (le_abs_self _))
  change Conv mode.rate X c
  simpa only [sub_add_cancel, zero_add] using mode.cv_add hd hy'

end TensorEngine.Programs.RankFree
