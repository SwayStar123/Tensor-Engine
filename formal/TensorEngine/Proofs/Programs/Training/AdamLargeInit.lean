/- The Adam row (batch 1, one repeated input `x ≠ 0`) started at `farRow` (initial pre-activation `R`), for
   `adam_moving_event_iff`: as `R → ∞` the readout tends to `vLim` and the hidden first moments to `mLim` (the readout
   limit under any positive scale, `rsA_one_scaled_readout`, is shared with `adam_moving_event_iff_slow`). -/
import TensorEngine.Proofs.Programs.Training.AdamDrift
import TensorEngine.Proofs.Programs.Training.AdamTail

open Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The initial row with input weights `R c / Σ_k c_k²` (`c = x/√d`, so its pre-activation on `x` is `R`) and
    readout `v₀`. -/
def farRow (x : Fin d → ℝ) (R v₀ : ℝ) : Fin (d + 1) → ℝ :=
  Fin.snoc (fun j => R * (x j * (1 / Real.sqrt d)) / ∑ k, (x k * (1 / Real.sqrt d)) ^ 2) v₀

/-- `c_j = x_j/√d` is nonzero when `x_j` is. -/
lemma coord_ne_zero {x : Fin d → ℝ} {j : Fin d} (h : x j ≠ 0) : x j * (1 / Real.sqrt d) ≠ 0 :=
  mul_ne_zero h (one_div_ne_zero (Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 j.pos)))

/-- The row `farRow x R v₀` starts at pre-activation `R` and readout `v₀`. -/
lemma rsA_one_large_init (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) {x : Fin d → ℝ} (hx : x ≠ 0) (θ : ℕ → ℝ)
    (v₀ R : ℝ) :
    hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ (farRow x R v₀)).u x = R ∧
      (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ (farRow x R v₀)).v = v₀ := by
  obtain ⟨k, hk⟩ := Function.ne_iff.1 hx
  set S := ∑ k, (x k * (1 / Real.sqrt d)) ^ 2
  have hS : 0 < S := Finset.sum_pos' (fun _ _ => sq_nonneg _)
    ⟨k, mem_univ _, (sq_nonneg _).lt_of_ne (pow_ne_zero 2 (coord_ne_zero hk)).symm⟩
  simp only [rsA, farRow, vrow, Fin.init_snoc, Fin.snoc_last, and_true, hu, Finset.sum_mul]
  rw [show ∑ j, R * (x j * (1 / Real.sqrt d)) / S * x j * (1 / Real.sqrt d) = R * S / S by
    rw [Finset.mul_sum, Finset.sum_div]; exact sum_congr rfl fun j _ => by ring]
  exact mul_div_cancel_right₀ R hS.ne'

/-- The pre-activation stays within `η (Σ_j |c_j|) Σ adamC` of `R`. -/
private lemma rsA_one_large_near {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ) (s : ℕ) (R : ℝ) :
    |hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x - R| ≤
      η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range s, adamC β₁ β₂ (q + 1) := by
  have h := (rsA_one_drift φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη s θ (farRow x R v₀)).1
  dsimp only at h
  rwa [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1] at h

/-- A function within a bounded distance of the identity tends to `+∞`. -/
lemma tendsto_atTop_of_abs_sub_le {f : ℝ → ℝ} {C : ℝ} (h : ∀ R, |f R - R| ≤ C) : Tendsto f atTop atTop :=
  tendsto_atTop_mono (fun R => by simp only [id]; linarith [(abs_le.1 (h R)).1])
    (tendsto_atTop_add_const_right _ (-C) tendsto_id)

/-- As `R → ∞` every pre-activation of the row tends to `+∞`. -/
theorem rsA_one_large_preactivation {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ) (s : ℕ) :
    Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x) atTop atTop :=
  tendsto_atTop_of_abs_sub_le (rsA_one_large_near hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ s)

/-- As `R → ∞`, `φ(Z_s) / R → 1`. -/
private lemma rsA_one_large_ratio {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ)
    (hφ : Tendsto (fun z => φ z / z) atTop (𝓝 1)) (s : ℕ) :
    Tendsto (fun R => φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x) / R)
      atTop (𝓝 1) := by
  set Z := fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x
  set C := η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range s, adamC β₁ β₂ (q + 1)
  have hZ := rsA_one_large_preactivation (φ := φ) (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ s
  have hside : ∀ c : ℝ, Tendsto (fun R : ℝ => (R + c) / R) atTop (𝓝 1) := fun c => by
    have h := tendsto_const_nhds (x := (1 : ℝ)).add (tendsto_const_nhds (x := c).div_atTop tendsto_id)
    rw [add_zero] at h
    refine h.congr' ((eventually_gt_atTop 0).mono fun R hR => ?_)
    simp only [id]
    field_simp
  have hZR : Tendsto (fun R => Z R / R) atTop (𝓝 1) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (hside (-C)) (hside C)
      ((eventually_gt_atTop 0).mono fun R hR => ?_) ((eventually_gt_atTop 0).mono fun R hR => ?_)
    all_goals
      have := rsA_one_large_near (φ := φ) (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ s R
      rw [abs_le] at this
      gcongr
      linarith
  have h := (hφ.comp hZ).mul hZR
  rw [one_mul] at h
  refine h.congr' ((hZ.eventually_gt_atTop 0).mono fun R hR => ?_)
  simp only [Function.comp, Z]
  field_simp

/-- As `R → ∞`, if every `φ(Z_j)` over a positive scale `g(R)` tends to `L ≠ 0` and `ε / g(R)` to `ε'`, each readout
    step tends to the Adam direction `tailA ε' L` of θ (`g = R` for a linear tail, `g = 1` for a bounded one; ε' > 0,
    or β₁ = 0 if β₂ = 0, keeps the limit continuous where the second moment vanishes). -/
private lemma rsA_one_scaled_step {φ φ' : ℝ → ℝ} {η ε β₁ β₂ ε' L : ℝ} {x : Fin d → ℝ} (hβ₂ : 0 ≤ β₂)
    (hβ₂' : β₂ < 1) (hβ₁₂ : 0 < ε' ∨ (β₂ = 0 → β₁ = 0)) (θ : ℕ → ℝ) (v₀ : ℝ) {g : ℝ → ℝ} (hg : ∀ᶠ R in atTop, 0 < g R)
    (hεg : Tendsto (fun R => ε / g R) atTop (𝓝 ε')) (hε' : 0 ≤ ε') (hL : L ≠ 0)
    (hF : ∀ j, Tendsto (fun R => φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) j θ (farRow x R v₀)).u x) / g R)
      atTop (𝓝 L)) (q : ℕ) :
    Tendsto (fun R =>
      ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (q + 1) θ (farRow x R v₀)).mv / (1 - β₁ ^ (q + 1))) /
        ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (q + 1) θ (farRow x R v₀)).Nv /
          Real.sqrt (1 - β₂ ^ (q + 1)) + ε)) atTop (𝓝 (tailA β₁ β₂ ε' L θ q)) := by
  set Z : ℕ → ℝ → ℝ := fun j R =>
    hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) j θ (farRow x R v₀)).u x with hZdef
  set F := fun j R => φ (Z j R) / g R with hFdef
  have hM : Tendsto (fun R => ∑ j ∈ range (q + 1), (1 - β₁) * β₁ ^ (q - j) * (θ j * F j R)) atTop
      (𝓝 ((1 - β₁) * (L * tailP β₁ θ q))) := by
    have h := tendsto_finsetSum (range (q + 1)) fun j _ =>
      ((hF j).const_mul (θ j)).const_mul ((1 - β₁) * β₁ ^ (q - j))
    convert h using 2
    simp only [tailP, Finset.mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have hN : Tendsto (fun R => Real.sqrt (∑ j ∈ range (q + 1),
      (1 - β₂) * β₂ ^ (q - j) * (θ j * F j R) ^ 2)) atTop (𝓝 (|L| * Real.sqrt (tailD β₂ θ q))) := by
    have h := (tendsto_finsetSum (range (q + 1)) fun j _ =>
      (((hF j).const_mul (θ j)).pow 2).const_mul ((1 - β₂) * β₂ ^ (q - j))).sqrt
    convert h using 2
    rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sq_nonneg L), tailD, Finset.mul_sum]
    exact congrArg _ (sum_congr rfl fun j _ => by ring)
  have hc := sub_pos.2 hβ₂'
  have hterm : ∀ j, 0 ≤ (1 - β₂) * β₂ ^ (q - j) * θ j ^ 2 := fun j => by positivity
  have hb : 0 < Real.sqrt (1 - β₂ ^ (q + 1)) :=
    Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ hβ₂ hβ₂' q.succ_ne_zero))
  by_cases hpos : 0 < |L| * Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)) + ε'
  swap
  · -- ε' = 0 and every momentum term vanishes (θ j = 0, or β₂ = 0 = β₁ and j < q): the direction is zero
    have hD : 0 = tailD β₂ θ q := (sum_nonneg fun j _ => hterm j : 0 ≤ tailD β₂ θ q).eq_or_lt.resolve_right
      fun hD => hpos (add_pos_of_pos_of_nonneg (div_pos (mul_pos (abs_pos.2 hL) (Real.sqrt_pos.2 hD)) hb) hε')
    have hβ₁₂ := hβ₁₂.resolve_left fun h => hpos (add_pos_of_nonneg_of_pos (by positivity) h)
    have hz : ∀ j ∈ range (q + 1), β₁ ^ (q - j) * θ j = 0 := fun j hj => by
      rcases mul_eq_zero.1 ((sum_eq_zero_iff_of_nonneg fun j _ => hterm j).1 hD.symm j hj) with h | h
      · obtain ⟨h0, hj'⟩ := pow_eq_zero_iff'.1 ((mul_eq_zero.1 h).resolve_left hc.ne')
        rw [hβ₁₂ h0, zero_pow hj', zero_mul]
      · rw [pow_eq_zero_iff two_ne_zero |>.1 h, mul_zero]
    refine tendsto_const_nhds.congr fun R => ?_
    have hm := rsA_one_readout_first_moment φ φ' η ε β₁ β₂ x (q + 1) θ (farRow x R v₀)
    rw [hm, sum_eq_zero fun j hj => by
      rw [Nat.add_sub_cancel, mul_assoc, ← mul_assoc (β₁ ^ (q - j)), hz j hj, zero_mul, mul_zero], tailA,
      show tailP β₁ θ q = 0 from sum_eq_zero hz]
    simp
  have hden := (hN.div_const (Real.sqrt (1 - β₂ ^ (q + 1)))).add hεg
  have h := (hM.div_const (1 - β₁ ^ (q + 1))).div hden hpos.ne'
  refine h.congr' (hg.mono fun R hR => ?_)
  have hm : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (q + 1) θ (farRow x R v₀)).mv =
      ∑ j ∈ range (q + 1), (1 - β₁) * β₁ ^ (q - j) * (θ j * φ (Z j R)) := by
    have := rsA_one_readout_first_moment φ φ' η ε β₁ β₂ x (q + 1) θ (farRow x R v₀)
    simpa only [Nat.add_sub_cancel] using this
  have hn : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (q + 1) θ (farRow x R v₀)).Nv =
      Real.sqrt (∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * (θ j * φ (Z j R)) ^ 2) := by
    have := rsA_one_readout_second_moment_sqrt φ φ' η ε β₁ β₂ x hβ₂ hβ₂' (q + 1) θ (farRow x R v₀)
    simpa only [Nat.add_sub_cancel] using this
  simp only [Pi.div_apply, hm, hn]
  have hnum : ∑ j ∈ range (q + 1), (1 - β₁) * β₁ ^ (q - j) * (θ j * F j R) =
      (∑ j ∈ range (q + 1), (1 - β₁) * β₁ ^ (q - j) * (θ j * φ (Z j R))) / g R := by
    rw [Finset.sum_div]
    exact sum_congr rfl fun j _ => by simp only [F]; ring
  have hsq : ∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * (θ j * F j R) ^ 2 =
      (∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * (θ j * φ (Z j R)) ^ 2) / g R ^ 2 := by
    rw [Finset.sum_div]
    exact sum_congr rfl fun j _ => by simp only [F]; field_simp
  rw [hnum, hsq, Real.sqrt_div' _ (sq_nonneg (g R)), Real.sqrt_sq hR.le]
  set A := ∑ j ∈ range (q + 1), (1 - β₁) * β₁ ^ (q - j) * (θ j * φ (Z j R))
  set B := Real.sqrt (∑ j ∈ range (q + 1), (1 - β₂) * β₂ ^ (q - j) * (θ j * φ (Z j R)) ^ 2)
  rw [show A / g R / (1 - β₁ ^ (q + 1)) = A / (1 - β₁ ^ (q + 1)) / g R by ring,
    show B / g R / Real.sqrt (1 - β₂ ^ (q + 1)) + ε / g R = (B / Real.sqrt (1 - β₂ ^ (q + 1)) + ε) / g R by ring,
    div_div_div_cancel_right₀ hR.ne']

/-- As `R → ∞`, under the scaled readout limit of `rsA_one_scaled_step`, the readout after `s` steps tends to
    `vLim ε' L`. -/
theorem rsA_one_scaled_readout {φ φ' : ℝ → ℝ} {η ε β₁ β₂ ε' L : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₂ : 0 ≤ β₂)
    (hβ₂' : β₂ < 1) (hβ₁₂ : 0 < ε' ∨ (β₂ = 0 → β₁ = 0)) (θ : ℕ → ℝ) (v₀ : ℝ) {g : ℝ → ℝ} (hg : ∀ᶠ R in atTop, 0 < g R)
    (hεg : Tendsto (fun R => ε / g R) atTop (𝓝 ε')) (hε' : 0 ≤ ε') (hL : L ≠ 0)
    (hF : ∀ j, Tendsto (fun R => φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) j θ (farRow x R v₀)).u x) / g R)
      atTop (𝓝 L)) (s : ℕ) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).v) atTop
      (𝓝 (vLim η β₁ β₂ ε' L θ v₀ s)) := by
  have h := tendsto_const_nhds (x := v₀).add (tendsto_finsetSum (range s) fun q _ =>
    (rsA_one_scaled_step hβ₂ hβ₂' hβ₁₂ θ v₀ hg hεg hε' hL hF q).const_mul (-η))
  have e : v₀ + ∑ q ∈ range s, -η * tailA β₁ β₂ ε' L θ q = vLim η β₁ β₂ ε' L θ v₀ s := by
    rw [vLim, ← Finset.mul_sum]
    ring
  rw [e] at h
  refine h.congr fun R => ?_
  have ht := rsA_one_readout_telescope φ φ' η ε β₁ β₂ x s θ (farRow x R v₀)
  dsimp only at ht
  rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).2] at ht
  linarith

/-- As `R → ∞` the readout after `s` steps tends to `vLim 0 1` (ε-free Adam on θ). -/
theorem rsA_one_large_readout {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ)
    (hφ : Tendsto (fun z => φ z / z) atTop (𝓝 1)) (s : ℕ) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).v) atTop
      (𝓝 (vLim η β₁ β₂ 0 1 θ v₀ s)) :=
  rsA_one_scaled_readout hx hβ₂ hβ₂' (Or.inr hβ₁₂) θ v₀ (eventually_gt_atTop 0)
    (tendsto_const_nhds.div_atTop tendsto_id) le_rfl one_ne_zero
    (fun j => rsA_one_large_ratio hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ hφ j) s

/-- As `R → ∞` the hidden first moment of coordinate `j` after `t` steps tends to `mLim` at `c_j = x_j/√d`. -/
theorem rsA_one_large_limit {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ)
    (hφ : Tendsto (fun z => φ z / z) atTop (𝓝 1)) (hφ' : Tendsto φ' atTop (𝓝 1)) (t : ℕ) (j : Fin d) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ (farRow x R v₀)).m j) atTop
      (𝓝 (mLim η β₁ β₂ 0 1 θ (x j * (1 / Real.sqrt d)) v₀ t)) := by
  have h := tendsto_finsetSum (range t) fun s _ =>
    have hv := rsA_one_large_readout (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ hφ s
    have hZ := rsA_one_large_preactivation (φ := φ) (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ s
    (((hv.const_mul (θ s)).mul (hφ'.comp hZ)).mul_const (x j * (1 / Real.sqrt d))).const_mul
      ((1 - β₁) * β₁ ^ (t - 1 - s))
  simp only [mul_one] at h
  exact h.congr fun R => (rsA_one_first_moment φ φ' η ε β₁ β₂ x t θ (farRow x R v₀) j).symm

end TensorEngine.Programs.Training
