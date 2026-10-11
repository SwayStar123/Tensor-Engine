/- T μP Adam steps (bias-corrected EMA moments, ε > 0) on a fixed batch, as a row program.

   * `trajA_rows` (exact, every width, 0 ≤ β₂ ≤ 1): after t steps U_i = u^t, v_i = v^t of the per-row recursion
     `rsA` with rescaled moments m_exec = m / n, w_exec = N² / n² (N = n √w_exec); `chiHatA_eq`.
   * `rsA_moment_bound`: |m| ≤ K_t N for every coordinate (0 ≤ β₁ ≤ 1, 0 < β₂ < 1), which makes the
     update (m/c₁)/(N/√c₂ + ε) Lipschitz in the loss gradients (`LPS.ratio`), although √ is not.
   * `adamT_limit_of_rule`, `adamT_limit` (φ' Lipschitz), `adamT_limit_jump` (relu-type φ', no-atom
     hypothesis): χ_p → χ̊_p = `thetaStarA p`; the output and the feature change after t steps converge. -/
import TensorEngine.Proofs.Programs.Training.Batch

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-! ### The recursion reads only earlier parameters -/

lemma rsA_congr (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) :
    ∀ (t : ℕ) (θ θ' : ℕ → ℝ), (∀ s < t * B, θ s = θ' s) → ∀ r,
      rsA φ φ' η ε β₁ β₂ B ξs t θ r = rsA φ φ' η ε β₁ β₂ B ξs t θ' r
  | 0 => fun _ _ _ _ => rfl
  | t + 1 => fun θ θ' h r => by
      have ih := rsA_congr φ φ' η ε β₁ β₂ B ξs t θ θ' (fun s hs => h s (by nlinarith)) r
      have hθ : ∀ b ∈ Finset.range B, θ (t * B + b) = θ' (t * B + b) := fun b hb =>
        h _ (by rw [Finset.mem_range] at hb; nlinarith)
      have hs1 : ∀ j, ∑ b ∈ Finset.range B, θ (t * B + b) * ((rsA φ φ' η ε β₁ β₂ B ξs t θ' r).v
            * φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ' r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))
          = ∑ b ∈ Finset.range B, θ' (t * B + b) * ((rsA φ φ' η ε β₁ β₂ B ξs t θ' r).v
            * φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ' r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d)) := fun j =>
        Finset.sum_congr rfl fun b hb => by rw [hθ b hb]
      have hs2 : ∑ b ∈ Finset.range B, θ (t * B + b) * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ' r).u (ξs b))
          = ∑ b ∈ Finset.range B, θ' (t * B + b) * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ' r).u (ξs b)) :=
        Finset.sum_congr rfl fun b hb => by rw [hθ b hb]
      simp only [rsA, ih, hs1, hs2]

lemma fRowA_congr (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (p : ℕ) (θ θ' : ℕ → ℝ)
    (h : ∀ s < p, θ s = θ' s) (r : Fin (d + 1) → ℝ) :
    fRowA φ φ' η ε β₁ β₂ B ξs p θ r = fRowA φ φ' η ε β₁ β₂ B ξs p θ' r := by
  unfold fRowA
  rw [rsA_congr φ φ' η ε β₁ β₂ B ξs (p / B) θ θ' (fun s hs => h s (lt_of_lt_of_le hs (Nat.div_mul_le_self p B))) r]

/-! ### Exactly at every width -/

/-- The executed update with moments m/n and N²/n² is the row update with m and N. -/
lemma adamUpd_scale (β₁ β₂ ε : ℝ) (t : ℕ) {n : ℕ} (hn : (n : ℝ) ≠ 0) (m N : ℝ) (hN : 0 ≤ N) :
    adamUpd β₁ β₂ (ε / n) t (m / n) (N ^ 2 / n ^ 2)
      = (m / (1 - β₁ ^ t)) / (N / Real.sqrt (1 - β₂ ^ t) + ε) := by
  unfold adamUpd
  have h1 : N ^ 2 / n ^ 2 / (1 - β₂ ^ t) = (N / n) ^ 2 * (1 - β₂ ^ t)⁻¹ := by
    rw [div_pow, div_eq_mul_inv (N ^ 2 / n ^ 2)]
  have hN' : 0 ≤ N / |(n : ℝ)| := div_nonneg hN (abs_nonneg _)
  rw [h1, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs, Real.sqrt_inv, abs_div, abs_of_nonneg hN]
  rcases lt_or_gt_of_ne hn with hneg | hpos
  · exact absurd hneg (not_lt.2 (Nat.cast_nonneg n))
  rw [abs_of_pos hpos]
  field_simp

theorem trajA_rows {n : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η ε β₁ β₂ : ℝ) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ ≤ 1)
    {B : ℕ} (ξs : ℕ → Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) :
    ∀ (t : ℕ) (i : Fin n),
      let S := trajA φ φ' dloss η ε β₁ β₂ B ξs E t
      let R := rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)
      S.U i = R.u ∧ (∀ j, S.mU i j = R.m j / n) ∧ (∀ j, S.wU i j = R.N j ^ 2 / n ^ 2) ∧ (∀ j, 0 ≤ R.N j) ∧
        S.v i = R.v ∧ S.mv i = R.mv / n ∧ S.wv i = R.Nv ^ 2 / n ^ 2 ∧ 0 ≤ R.Nv
  | 0 => fun i => by
      simp only [trajA, rsA]
      refine ⟨rfl, fun j => by simp, fun j => by simp, fun j => le_rfl, rfl, by simp, by simp, le_rfl⟩
  | t + 1 => fun i => by
      obtain ⟨hU, hm, hw, hN, hv, hmv, hwv, hNv⟩ := trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂ hβ₂' ξs E t i
      have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
      set S := trajA φ φ' dloss η ε β₁ β₂ B ξs E t with hS
      set R := rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i) with hR
      have hχ : ∀ b ∈ Finset.range B, dloss b (out φ (1 / n) S.U S.v (ξs b))
          = chiHatA φ φ' dloss η ε β₁ β₂ B ξs E (t * B + b) := by
        intro b hb
        rw [Finset.mem_range] at hb
        simp only [chiHatA, mul_add_div_self hb, mul_add_mod_self hb, hS]
      have hh : ∀ b, hid S.U (ξs b) i = hu R.u (ξs b) := fun b => by rw [hid_eq_hu, hU]
      set gu : Fin d → ℝ := fun j => (∑ b ∈ Finset.range B, chiHatA φ φ' dloss η ε β₁ β₂ B ξs E (t * B + b)
        * (R.v * φ' (hu R.u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B with hgu
      set gv : ℝ := (∑ b ∈ Finset.range B, chiHatA φ φ' dloss η ε β₁ β₂ B ξs E (t * B + b)
        * φ (hu R.u (ξs b))) / B with hgv
      have hgU : ∀ j, gradUB φ φ' dloss (1 / n) B ξs S.U S.v i j = gu j / n := by
        intro j
        have hterm : ∀ b ∈ Finset.range B,
            gradU φ' (1 / n) (dloss b (out φ (1 / n) S.U S.v (ξs b))) S.U S.v (ξs b) i j
              = (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E (t * B + b) * (R.v * φ' (hu R.u (ξs b)))
                * (ξs b j * (1 / Real.sqrt d))) / n := by
          intro b hb
          simp only [gradU]
          rw [hχ b hb, hh b, hv]
          ring
        simp only [gradUB, hgu]
        rw [Finset.sum_congr rfl hterm, ← Finset.sum_div]
        ring
      have hgV : gradVB φ dloss (1 / n) B ξs S.U S.v i = gv / n := by
        have hterm : ∀ b ∈ Finset.range B,
            gradV φ (1 / n) (dloss b (out φ (1 / n) S.U S.v (ξs b))) S.U (ξs b) i
              = (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E (t * B + b) * φ (hu R.u (ξs b))) / n := by
          intro b hb
          simp only [gradV]
          rw [hχ b hb, hh b]
          ring
        simp only [gradVB, hgv]
        rw [Finset.sum_congr rfl hterm, ← Finset.sum_div]
        ring
      have hrs : rsA φ φ' η ε β₁ β₂ B ξs (t + 1) (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)
          = ⟨fun j => R.u j - η * (((β₁ * R.m j + (1 - β₁) * gu j) / (1 - β₁ ^ (t + 1)))
              / (Real.sqrt (β₂ * R.N j ^ 2 + (1 - β₂) * gu j ^ 2) / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)),
            fun j => β₁ * R.m j + (1 - β₁) * gu j, fun j => Real.sqrt (β₂ * R.N j ^ 2 + (1 - β₂) * gu j ^ 2),
            R.v - η * (((β₁ * R.mv + (1 - β₁) * gv) / (1 - β₁ ^ (t + 1)))
              / (Real.sqrt (β₂ * R.Nv ^ 2 + (1 - β₂) * gv ^ 2) / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)),
            β₁ * R.mv + (1 - β₁) * gv, Real.sqrt (β₂ * R.Nv ^ 2 + (1 - β₂) * gv ^ 2)⟩ := by
        rw [rsA]
      have hq : ∀ N g : ℝ, 0 ≤ β₂ * N ^ 2 + (1 - β₂) * g ^ 2 := fun N g => by
        have : 0 ≤ 1 - β₂ := by linarith
        positivity
      have hmU : ∀ j, β₁ * S.mU i j + (1 - β₁) * gradUB φ φ' dloss (1 / n) B ξs S.U S.v i j
          = (β₁ * R.m j + (1 - β₁) * gu j) / n := fun j => by rw [hm j, hgU j]; ring
      have hwU : ∀ j, β₂ * S.wU i j + (1 - β₂) * (gradUB φ φ' dloss (1 / n) B ξs S.U S.v i j
            * gradUB φ φ' dloss (1 / n) B ξs S.U S.v i j)
          = Real.sqrt (β₂ * R.N j ^ 2 + (1 - β₂) * gu j ^ 2) ^ 2 / n ^ 2 := fun j => by
        rw [hw j, hgU j, Real.sq_sqrt (hq _ _)]
        ring
      have hmv' : β₁ * S.mv i + (1 - β₁) * gradVB φ dloss (1 / n) B ξs S.U S.v i
          = (β₁ * R.mv + (1 - β₁) * gv) / n := by rw [hmv, hgV]; ring
      have hwv' : β₂ * S.wv i + (1 - β₂) * (gradVB φ dloss (1 / n) B ξs S.U S.v i
            * gradVB φ dloss (1 / n) B ξs S.U S.v i)
          = Real.sqrt (β₂ * R.Nv ^ 2 + (1 - β₂) * gv ^ 2) ^ 2 / n ^ 2 := by
        rw [hwv, hgV, Real.sq_sqrt (hq _ _)]
        ring
      rw [hrs]
      simp only [trajA, ← hS]
      refine ⟨?_, fun j => hmU j, fun j => hwU j, fun j => Real.sqrt_nonneg _, ?_, hmv', hwv', Real.sqrt_nonneg _⟩
      · funext j
        rw [hmU j, hwU j, adamUpd_scale β₁ β₂ ε (t + 1) hn _ _ (Real.sqrt_nonneg _), congrFun hU j]
      · rw [hmv', hwv', adamUpd_scale β₁ β₂ ε (t + 1) hn _ _ (Real.sqrt_nonneg _), hv]

theorem out_trajA_eq {n : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η ε β₁ β₂ : ℝ) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ ≤ 1)
    {B : ℕ} (ξs : ℕ → Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (x : Fin d → ℝ) :
    out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x
      = (∑ i, (rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).u x)) / n := by
  rw [out_eq, ← div_eq_mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨h1, -, -, -, h2, -⟩ := trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂ hβ₂' ξs E t i
  rw [hid_eq_hu, h1, h2]

theorem chiHatA_eq {n : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η ε β₁ β₂ : ℝ) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ ≤ 1)
    {B : ℕ} (ξs : ℕ → Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ) :
    chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p
      = dloss (p % B) ((∑ i, fRowA φ φ' η ε β₁ β₂ B ξs p (chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)) / n) := by
  conv_lhs => unfold chiHatA
  rw [out_trajA_eq φ φ' dloss η ε β₁ β₂ hβ₂ hβ₂']
  rfl

/-! ### The moment bound -/

lemma momK_nonneg {β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) : ∀ t, 0 ≤ momK β₁ β₂ t
  | 0 => le_rfl
  | t + 1 => by
      have := momK_nonneg (β₂ := β₂) hβ₁ hβ₁' t
      have : 0 ≤ 1 - β₁ := by linarith
      simp only [momK]
      positivity

/-- One EMA step keeps |m| ≤ K N. -/
lemma ema_bound {β₁ β₂ K m N g : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (hK : 0 ≤ K) (hN : 0 ≤ N) (hm : |m| ≤ K * N) :
    |β₁ * m + (1 - β₁) * g|
      ≤ (β₁ * K / Real.sqrt β₂ + (1 - β₁) / Real.sqrt (1 - β₂)) * Real.sqrt (β₂ * N ^ 2 + (1 - β₂) * g ^ 2) := by
  set N' := Real.sqrt (β₂ * N ^ 2 + (1 - β₂) * g ^ 2)
  have h1 : 0 < 1 - β₂ := by linarith
  have hs2 : 0 < Real.sqrt β₂ := Real.sqrt_pos.2 hβ₂
  have hs1 : 0 < Real.sqrt (1 - β₂) := Real.sqrt_pos.2 h1
  have hA : Real.sqrt β₂ * N ≤ N' := by
    rw [← Real.sqrt_sq hN, ← Real.sqrt_mul hβ₂.le]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg g])
  have hB : Real.sqrt (1 - β₂) * |g| ≤ N' := by
    rw [← Real.sqrt_sq (abs_nonneg g), ← Real.sqrt_mul h1.le, sq_abs]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg N])
  have hN1 : N ≤ N' / Real.sqrt β₂ := by rw [le_div_iff₀ hs2]; linarith
  have hg1 : |g| ≤ N' / Real.sqrt (1 - β₂) := by rw [le_div_iff₀ hs1]; linarith
  have h1b : 0 ≤ 1 - β₁ := by linarith
  calc |β₁ * m + (1 - β₁) * g| ≤ β₁ * |m| + (1 - β₁) * |g| := by
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_mul, abs_mul, abs_of_nonneg hβ₁, abs_of_nonneg h1b]
    _ ≤ β₁ * (K * (N' / Real.sqrt β₂)) + (1 - β₁) * (N' / Real.sqrt (1 - β₂)) := by
        gcongr
        exact hm.trans (mul_le_mul_of_nonneg_left hN1 hK)
    _ = _ := by ring

theorem rsA_moment_bound (φ φ' : ℝ → ℝ) {η ε β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂)
    (hβ₂' : β₂ < 1) (B : ℕ) (ξs : ℕ → Fin d → ℝ) :
    ∀ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ),
      (∀ j, 0 ≤ (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j ∧
        |(rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j| ≤ momK β₁ β₂ t * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) ∧
      0 ≤ (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv ∧
        |(rsA φ φ' η ε β₁ β₂ B ξs t θ r).mv| ≤ momK β₁ β₂ t * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv
  | 0 => fun θ r => by simp [rsA, momK]
  | t + 1 => fun θ r => by
      obtain ⟨hj, hNv, hmv⟩ := rsA_moment_bound φ φ' hβ₁ hβ₁' hβ₂ hβ₂' B ξs t θ r
      have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁' t
      refine ⟨fun j => ⟨Real.sqrt_nonneg _, ?_⟩, Real.sqrt_nonneg _, ?_⟩
      · exact ema_bound hβ₁ hβ₁' hβ₂ hβ₂' hK (hj j).1 (hj j).2
      · exact ema_bound hβ₁ hβ₁' hβ₂ hβ₂' hK hNv hmv

/-! ### The rows are `LPS` -/

/-- √(β x² + (1 − β) y²) is 1-Lipschitz in (x, y) for 0 ≤ β ≤ 1 (Minkowski). -/
lemma emaN_lip {β : ℝ} (hβ : 0 ≤ β) (hβ' : β ≤ 1) (x y x' y' : ℝ) :
    |Real.sqrt (β * x ^ 2 + (1 - β) * y ^ 2) - Real.sqrt (β * x' ^ 2 + (1 - β) * y' ^ 2)|
      ≤ 1 * (|x - x'| + |y - y'|) := by
  have hc : 0 ≤ 1 - β := by linarith
  set A := Real.sqrt (β * x ^ 2 + (1 - β) * y ^ 2)
  set B := Real.sqrt (β * x' ^ 2 + (1 - β) * y' ^ 2)
  set D := Real.sqrt (β * (x - x') ^ 2 + (1 - β) * (y - y') ^ 2)
  have hA0 : 0 ≤ A := Real.sqrt_nonneg _
  have hB0 : 0 ≤ B := Real.sqrt_nonneg _
  have hD0 : 0 ≤ D := Real.sqrt_nonneg _
  have hA2 : A ^ 2 = β * x ^ 2 + (1 - β) * y ^ 2 := Real.sq_sqrt (by positivity)
  have hB2 : B ^ 2 = β * x' ^ 2 + (1 - β) * y' ^ 2 := Real.sq_sqrt (by positivity)
  have hD2 : D ^ 2 = β * (x - x') ^ 2 + (1 - β) * (y - y') ^ 2 := Real.sq_sqrt (by positivity)
  -- Cauchy–Schwarz: |β u w + (1 − β) v z| ≤ √(β u² + (1−β) v²) √(β w² + (1−β) z²)
  have cs : ∀ u v w z : ℝ, |β * u * w + (1 - β) * v * z|
      ≤ Real.sqrt (β * u ^ 2 + (1 - β) * v ^ 2) * Real.sqrt (β * w ^ 2 + (1 - β) * z ^ 2) := by
    intro u v w z
    rw [← Real.sqrt_mul (by positivity)]
    apply Real.abs_le_sqrt
    nlinarith [sq_nonneg (u * z - v * w), mul_nonneg hβ hc]
  have h1 : A ≤ B + D := by
    have := cs x' y' (x - x') (y - y')
    nlinarith [abs_le.1 (le_trans (le_refl _) this)]
  have h2 : B ≤ A + D := by
    have := cs x y (x' - x) (y' - y)
    have hD' : Real.sqrt (β * (x' - x) ^ 2 + (1 - β) * (y' - y) ^ 2) = D := by
      congr 1
      ring
    rw [hD'] at this
    nlinarith [abs_le.1 (le_trans (le_refl _) this)]
  have hD : D ≤ |x - x'| + |y - y'| := by
    rw [show D = Real.sqrt (β * (x - x') ^ 2 + (1 - β) * (y - y') ^ 2) from rfl]
    rw [Real.sqrt_le_left (by positivity)]
    nlinarith [sq_abs (x - x'), sq_abs (y - y'), abs_nonneg (x - x'), abs_nonneg (y - y'),
      mul_nonneg hβ (sq_nonneg (x - x')), mul_nonneg hc (sq_nonneg (y - y')),
      mul_nonneg (abs_nonneg (x - x')) (abs_nonneg (y - y'))]
  rw [one_mul, abs_le]
  constructor <;> linarith

/-- The Adam update in ratio form: (m / c₁) / (N / s + ε) = (m (s / c₁)) / (N + ε s) for s > 0. -/
lemma adam_ratio_form (m N c₁ ε : ℝ) {s : ℝ} (hs : 0 < s) (hN : 0 ≤ N) (hε : 0 < ε) :
    (m / c₁) / (N / s + ε) = (m * (s / c₁)) / (N + ε * s) := by
  have : N / s + ε = (N + ε * s) / s := by field_simp
  rw [this, div_div_eq_mul_div]
  ring

theorem rsA_LPS {φ φ' : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (T : ℕ) (θ0 : ℕ → ℝ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ F, LPS T F θ0 → P F → LPS T (fun θ r => φ' (F θ r)) θ0)
    (hP : ∀ s b, b < B → P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r).u (ξs b))) :
    ∀ t, t * B ≤ T →
      (∀ j, LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u j) θ0 ∧
        LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j) θ0 ∧
        LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) θ0) ∧
      LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).v) θ0 ∧
      LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).mv) θ0 ∧
      LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv) θ0
  | 0, _ => ⟨fun j => ⟨LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans
          (le_one_add_norm r), LPS.const 0, LPS.const 0⟩,
      LPS.of_row measurable_vrow zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (abs_vrow_le r).trans (le_one_add_norm r), LPS.const 0, LPS.const 0⟩
  | t + 1, ht => by
      obtain ⟨hj, hv, hmv, hNv⟩ := rsA_LPS hφ hβ₁ hβ₁' hβ₂ hβ₂' hε B ξs T θ0 P hrule hP t (by nlinarith)
      set S := fun θ r => rsA φ φ' η ε β₁ β₂ B ξs t θ r
      have hh : ∀ b, LPS T (fun θ r => hu (S θ r).u (ξs b)) θ0 := fun b => LPS.hu (fun j => (hj j).1) (ξs b)
      have hc : ∀ b ∈ Finset.range B, LPS (k := d + 1) T (fun θ _ => θ (t * B + b)) θ0 := fun b hb =>
        LPS.coord (by rw [Finset.mem_range] at hb; nlinarith)
      have hgu : ∀ j, LPS T (fun θ r => (∑ b ∈ Finset.range B, θ (t * B + b) * ((S θ r).v
          * φ' (hu (S θ r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B) θ0 := fun j =>
        ((LPS.sum (Finset.range B) fun b hb =>
          ((hc b hb).mul (hv.mul (hrule _ (hh b) (hP t b (Finset.mem_range.1 hb))))).mul
            (LPS.const (ξs b j * (1 / Real.sqrt d)))).mul (LPS.const (1 / (B : ℝ)))).congr fun θ r => by ring
      have hgv : LPS T (fun θ r => (∑ b ∈ Finset.range B, θ (t * B + b) * φ (hu (S θ r).u (ξs b))) / B) θ0 :=
        ((LPS.sum (Finset.range B) fun b hb => (hc b hb).mul ((hh b).comp hφ)).mul
          (LPS.const (1 / (B : ℝ)))).congr fun θ r => by ring
      have hs2 : 0 < Real.sqrt (1 - β₂ ^ (t + 1)) := by
        apply Real.sqrt_pos.2
        have : β₂ ^ (t + 1) < 1 := pow_lt_one₀ hβ₂.le hβ₂' (Nat.succ_ne_zero t)
        linarith
      have hεs : 0 < ε * Real.sqrt (1 - β₂ ^ (t + 1)) := mul_pos hε hs2
      have hKs : 0 ≤ momK β₁ β₂ (t + 1) * (Real.sqrt (1 - β₂ ^ (t + 1)) / |1 - β₁ ^ (t + 1)|) :=
        mul_nonneg (momK_nonneg hβ₁ hβ₁' _) (by positivity)
      -- one coordinate: given LPS of (m, N, g), the new (m', N', update) are LPS
      have step : ∀ (mF NF gF uF : (ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ),
          LPS T mF θ0 → LPS T NF θ0 → LPS T gF θ0 → LPS T uF θ0 →
          (∀ θ r, 0 ≤ NF θ r ∧ |mF θ r| ≤ momK β₁ β₂ t * NF θ r) →
          LPS T (fun θ r => β₁ * mF θ r + (1 - β₁) * gF θ r) θ0 ∧
          LPS T (fun θ r => Real.sqrt (β₂ * NF θ r ^ 2 + (1 - β₂) * gF θ r ^ 2)) θ0 ∧
          LPS T (fun θ r => uF θ r - η * ((β₁ * mF θ r + (1 - β₁) * gF θ r) / (1 - β₁ ^ (t + 1))
            / (Real.sqrt (β₂ * NF θ r ^ 2 + (1 - β₂) * gF θ r ^ 2) / Real.sqrt (1 - β₂ ^ (t + 1)) + ε))) θ0 := by
        intro mF NF gF uF hm hN hg hu' hinv
        have hm' := (hm.const_mul β₁).add (hg.const_mul (1 - β₁))
        have hN' := hN.comp₂ hg (emaN_lip hβ₂.le hβ₂'.le)
        refine ⟨hm', hN', ?_⟩
        have hr := (hm'.mul (LPS.const (Real.sqrt (1 - β₂ ^ (t + 1)) / (1 - β₁ ^ (t + 1))))).ratio hN'
          (fun θ r => Real.sqrt_nonneg _) hKs (fun r => ?_) hεs
        · exact (hu'.sub (hr.const_mul η)).congr fun θ r => by
            rw [adam_ratio_form _ _ _ _ hs2 (Real.sqrt_nonneg _) hε]
        · obtain ⟨hN0, hmb⟩ := hinv θ0 r
          have hb := ema_bound (g := gF θ0 r) hβ₁ hβ₁' hβ₂ hβ₂' (momK_nonneg hβ₁ hβ₁' t) hN0 hmb
          rw [abs_mul, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
          calc |β₁ * mF θ0 r + (1 - β₁) * gF θ0 r| * (Real.sqrt (1 - β₂ ^ (t + 1)) / |1 - β₁ ^ (t + 1)|)
              ≤ momK β₁ β₂ (t + 1) * Real.sqrt (β₂ * NF θ0 r ^ 2 + (1 - β₂) * gF θ0 r ^ 2)
                  * (Real.sqrt (1 - β₂ ^ (t + 1)) / |1 - β₁ ^ (t + 1)|) :=
                mul_le_mul_of_nonneg_right hb (by positivity)
            _ = _ := by ring
      have hinv := rsA_moment_bound φ φ' (η := η) (ε := ε) hβ₁ hβ₁' hβ₂ hβ₂' B ξs t
      refine ⟨fun j => ?_, ?_⟩
      · obtain ⟨h1, h2, h3⟩ := step _ _ _ _ (hj j).2.1 (hj j).2.2 (hgu j) (hj j).1
          (fun θ r => (hinv θ r).1 j)
        exact ⟨h3.congr fun θ r => by simp only [rsA, S], h1.congr fun θ r => by simp only [rsA, S],
          h2.congr fun θ r => by simp only [rsA, S]⟩
      · obtain ⟨h1, h2, h3⟩ := step _ _ _ _ hmv hNv hgv hv (fun θ r => (hinv θ r).2)
        exact ⟨h3.congr fun θ r => by simp only [rsA, S], h1.congr fun θ r => by simp only [rsA, S],
          h2.congr fun θ r => by simp only [rsA, S]⟩

/-! ### The limit -/

theorem adamT_limit_of_rule {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs))
    (hP : ∀ s b, b < B → P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r).u (ξs b))) :
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
        (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1)))) := by
  set θs := thetaStarA φ φ' dloss η ε β₁ β₂ B ξs
  have hrows := fun T => rsA_LPS hφ hβ₁ hβ₁' hβ₂ hβ₂' hε B ξs T θs P (hrule T) hP
  have hchi : ∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
      (θs p) := by
    refine rowProg_limit (fun p => dloss (p % B)) (fRowA φ φ' η ε β₁ β₂ B ξs) (fun p => hℓ _)
      (fRowA_congr φ φ' η ε β₁ β₂ B ξs) (fun p => ?_)
      (fun n E p => chiHatA_eq φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E p)
    obtain ⟨hj, hv, -⟩ := hrows p (p / B) (Nat.div_mul_le_self p B)
    exact hv.mul ((LPS.hu (fun j => (hj j).1) _).comp hφ)
  refine ⟨hchi, fun t x => ?_, fun t x => ?_⟩
  · obtain ⟨hj, hv, -⟩ := hrows (t * B) t le_rfl
    have hL := lln_LPS (hv.mul ((LPS.hu (fun j => (hj j).1) x).comp hφ))
      (θ := fun n E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (fun s _ => hchi s)
    exact CvP.congr (fun n E => (out_trajA_eq φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E t x).symm) hL
  · obtain ⟨hj, -⟩ := hrows (t * B) t le_rfl
    have h0 : LPS (t * B) (fun _ r => hu (Fin.init r) x) θs :=
      LPS.hu (fun j => LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans
          (le_one_add_norm r)) x
    have hu' := LPS.hu (fun j => (hj j).1) x
    have hF : LPS (t * B) (fun θ r => (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u x - hu (Fin.init r) x) ^ 2) θs :=
      ((hu'.sub h0).mul (hu'.sub h0)).congr fun θ r => by ring
    have hL := lln_LPS hF (θ := fun n E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (fun s _ => hchi s)
    refine CvP.congr (fun n E => ?_) hL
    rw [Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hid_eq_hu, hid_eq_hu, (trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E t i).1]
    rfl

/-- **T μP Adam steps, φ' Lipschitz.** -/
theorem adamT_limit {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ Lφ' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ' : ∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ) :
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
        (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1)))) :=
  adamT_limit_of_rule hφ hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs (fun _ => True) (fun _ _ hF _ => hF.comp hφ')
    (fun _ _ _ => trivial)

/-- **T μP Adam steps, relu-type φ'**, assuming no atom at 0 of the limit training pre-activations. -/
theorem adamT_limit_jump {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ M L' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hL' : 0 ≤ L')
    (hpos : ∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (hatom : ∀ s b, b < B → stdPi (d + 1)
      {r | hu (rsA φ φ' η ε β₁ β₂ B ξs s (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0) :
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
        (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1)))) :=
  adamT_limit_of_rule hφ hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs
    (fun F => stdPi (d + 1) {r | F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r = 0} = 0)
    (fun _ _ hF h => hF.jump hφ'm hM hL' hpos hneg h) hatom

/-! ### Two-step non-cancellation -/

/-- Two bias-corrected Adam directions cannot cancel when two scalar gradients have the same weak sign. -/
theorem adam_two_step_noncancel {g₁ g₂ β₁ β₂ ε : ℝ}
    (hg₁ : g₁ ≠ 0) (hsign : 0 ≤ g₁ * g₂) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (_hβ₂ : 0 ≤ β₂) (_hβ₂' : β₂ < 1) (hε : 0 < ε) :
    adamUpd β₁ β₂ ε 1 ((1 - β₁) * g₁) ((1 - β₂) * g₁ ^ 2) +
      adamUpd β₁ β₂ ε 2 (β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂)
        (β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2) ≠ 0 := by
  have hb1 : 0 < 1 - β₁ := by linarith
  have hs1 : 0 ≤ Real.sqrt (((1 - β₂) * g₁ ^ 2) / (1 - β₂)) := Real.sqrt_nonneg _
  have hs2 : 0 ≤ Real.sqrt ((β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2) /
      (1 - β₂ ^ 2)) := Real.sqrt_nonneg _
  have hd1 : 0 < Real.sqrt (((1 - β₂) * g₁ ^ 2) / (1 - β₂)) + ε := by linarith
  have hd2 : 0 < Real.sqrt ((β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2) /
      (1 - β₂ ^ 2)) + ε := by linarith
  have hfirst : 0 < g₁ * adamUpd β₁ β₂ ε 1 ((1 - β₁) * g₁) ((1 - β₂) * g₁ ^ 2) := by
    simp only [adamUpd, pow_one]
    have heq : g₁ * (((1 - β₁) * g₁ / (1 - β₁)) /
        (Real.sqrt ((1 - β₂) * g₁ ^ 2 / (1 - β₂)) + ε)) =
        g₁ ^ 2 / (Real.sqrt ((1 - β₂) * g₁ ^ 2 / (1 - β₂)) + ε) := by
      field_simp
    rw [heq]
    exact div_pos (sq_pos_of_ne_zero hg₁) hd1
  have hn : 0 ≤ g₁ * (β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂) := by
    rw [show g₁ * (β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂) =
      (1 - β₁) * (β₁ * g₁ ^ 2 + g₁ * g₂) by ring]
    positivity
  have hsecond : 0 ≤ g₁ * adamUpd β₁ β₂ ε 2
      (β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂)
      (β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2) := by
    simp only [adamUpd]
    have hc : 0 ≤ 1 - β₁ ^ 2 := by nlinarith [mul_self_nonneg β₁]
    rw [show g₁ * ((β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂) / (1 - β₁ ^ 2) /
        (Real.sqrt ((β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2) / (1 - β₂ ^ 2)) + ε)) =
      (g₁ * (β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂) / (1 - β₁ ^ 2)) /
        (Real.sqrt ((β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2) / (1 - β₂ ^ 2)) + ε) by ring]
    exact div_nonneg (div_nonneg hn hc) hd2.le
  intro hzero
  have : 0 < g₁ * (adamUpd β₁ β₂ ε 1 ((1 - β₁) * g₁) ((1 - β₂) * g₁ ^ 2) +
      adamUpd β₁ β₂ ε 2 (β₁ * ((1 - β₁) * g₁) + (1 - β₁) * g₂)
        (β₂ * ((1 - β₂) * g₁ ^ 2) + (1 - β₂) * g₂ ^ 2)) := by
    nlinarith
  rw [hzero, mul_zero] at this
  exact lt_irrefl 0 this

end TensorEngine.Programs.Training
