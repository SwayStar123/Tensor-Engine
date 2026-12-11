-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Reduction
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Joint pseudo-Lipschitz bound with the scalar arguments restricted to a cube. -/
def LocalPL {k l : ℕ} (p : ℕ) (f : Kernel k l) (θ : Row l) : Prop :=
  Measurable f ∧ ∃ ρ > 0, ∃ C ≥ 0, ∀ u v a b, ‖a - θ‖ ≤ ρ → ‖b - θ‖ ≤ ρ →
    |f (u, a) - f (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖) * (1 + ‖u‖ ^ p + ‖v‖ ^ p)

variable {M K L : ℕ} (P : Program M K L)

/-- Local PL matrix gates of degree at most p. -/
def Program.gatePL (p : ℕ) : Prop :=
  ∀ k < K, LocalPL p (P.φ k) (fun l => P.star k l)

/-- Local PL moments and locally Lipschitz scalar maps. -/
def Program.scalarPL (p : ℕ) : Prop :=
  ∀ l < L, match P.scalar l with
  | .inl f => LocalPL p f (fun a => P.star (P.stage l) a)
  | .inr f => LocalPL 0 (fun w : Row 0 × Row l => f w.2) (fun a => P.star (P.stage l) a)

/-- G9's uniform exponent; D counts matrix multiplications only. -/
def beta (D p out : ℕ) : ℝ :=
  min 1 (min (1 / ((p : ℝ) + 1) ^ (D / 2 : ℕ))
    (2 / (((out : ℝ) + 1) * ((p : ℝ) + 1) ^ ((D - 1) / 2 : ℕ))))

/-- A stretched-exponential upper tail at a specified exponent. -/
def Stretched (β : ℝ) (a : ℕ → ℝ≥0∞) : Prop :=
  ∃ C > 0, ∃ c > 0, ∀ n ≥ 1, a n ≤ ENNReal.ofReal (C * Real.exp (-c * (n : ℝ) ^ β))

/-- Coordinatewise projection onto the scalar cube. -/
def clamp {l : ℕ} (θ : Row l) (ρ : ℝ) (a : Row l) : Row l :=
  fun j => max (θ j - ρ) (min (θ j + ρ) (a j))

/-- The globally regular program obtained by clamping each scalar read. -/
def Program.clamped (ρ : ℝ) : Program M K L :=
  { P with
    φ := fun k w => P.φ k (w.1, clamp (fun l => P.star k l) ρ w.2)
    scalar := fun l => match P.scalar l with
      | .inl f => .inl fun w => f (w.1, clamp (fun a => P.star (P.stage l) a) ρ w.2)
      | .inr f => .inr fun a => f (clamp (fun j => P.star (P.stage l) j) ρ a) }

/-- Globally joint PL for inputs and moments, with scalar maps treated as row-constant moments. -/
def Program.globalPL (p : ℕ) : Prop :=
  (∀ k < K, ∃ C, Limits.PLn (P.φ k) C p) ∧
    ∀ l < L, match P.scalar l with
    | .inl f => ∃ C, Limits.PLn f C p
    | .inr f => ∃ C, Limits.PLn f C p

private lemma local_pl_growth {k l p : ℕ} {f : Kernel k l} {θ : Row l}
    (hf : LocalPL p f θ) : Growth (p + 1) f θ := by
  obtain ⟨_, ρ, hρ, C, hC, h⟩ := hf
  refine ⟨min ρ 1, lt_min hρ zero_lt_one, |f (0, θ)| + 3 * C, by positivity, ?_⟩
  intro u a ha
  have hb := h u 0 a θ (ha.trans (min_le_left ..)) (by simpa using hρ.le)
  simp only [sub_zero] at hb
  have hpow : ‖u‖ ^ p ≤ (1 + ‖u‖) ^ p :=
    pow_le_pow_left₀ (norm_nonneg _) (by linarith) _
  have hunit : (1 : ℝ) ≤ (1 + ‖u‖) ^ p :=
    one_le_pow₀ (by linarith [norm_nonneg u])
  have hnorm : ‖(0 : Row k)‖ ^ p ≤ 1 := by
    rw [norm_zero]
    exact pow_le_one₀ (by norm_num) (by norm_num)
  calc
    |f (u, a)| ≤ |f (0, θ)| + |f (u, a) - f (0, θ)| := by
      have he : f (0, θ) + (f (u, a) - f (0, θ)) = f (u, a) := by ring
      simpa only [he] using abs_add_le (f (0, θ)) (f (u, a) - f (0, θ))
    _ ≤ |f (0, θ)| + C * (‖u‖ + ‖a - θ‖) * (1 + ‖u‖ ^ p + ‖(0 : Row k)‖ ^ p) :=
      add_le_add_right hb _
    _ ≤ |f (0, θ)| + C * (1 + ‖u‖) * (3 * (1 + ‖u‖) ^ p) := by
      apply add_le_add_right
      refine mul_le_mul (mul_le_mul_of_nonneg_left ?_ hC) (by linarith) (by positivity) (by positivity)
      linarith [ha.trans (min_le_right ρ 1)]
    _ ≤ (|f (0, θ)| + 3 * C) * (1 + ‖u‖) ^ (p + 1) := by
      rw [pow_succ]
      nlinarith [mul_nonneg (abs_nonneg (f (0, θ)))
        (show 0 ≤ (1 + ‖u‖) ^ p * (1 + ‖u‖) - 1 by nlinarith [norm_nonneg u])]

lemma local_pl_hcont {k l p : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (_hν : Measurable.PolyMoments ν) (hf : LocalPL p f θ) : HCont (p + 1) f ν θ := by
  obtain ⟨hfmeas, ρ, hρ, C, hC, h⟩ := hf
  let D (r : ℝ) (u : Row k) := r * (6 * C * (2 : ℝ) ^ p * (1 + ‖u‖) ^ (p + 1))
  have ht (r : ℝ) : (∫ u, D r u ∂ν) = r * ∫ u, D 1 u ∂ν := by
    simp [D, integral_const_mul, mul_assoc]
  refine ⟨hfmeas, local_pl_growth ⟨hfmeas, ρ, hρ, C, hC, h⟩,
    min ρ 1, lt_min hρ zero_lt_one, 6 * C * (2 : ℝ) ^ p, by positivity, D, ?_, ?_, ?_⟩
  · intro r hr
    have hr0 := hr.1
    refine ⟨?_, fun u => ⟨?_, ?_⟩⟩
    · dsimp [D]
      fun_prop
    · dsimp [D]
      positivity
    · dsimp [D]
      exact (mul_le_mul_of_nonneg_right (hr.2.trans (min_le_right ρ 1)) (by positivity)).trans_eq
        (one_mul _)
  · conv in (fun r => ∫ u, D r u ∂ν) =>
      ext r
      rw [ht]
    have hc : Continuous (fun r : ℝ => r * ∫ u, D 1 u ∂ν) := by fun_prop
    have h0 : Tendsto (fun r : ℝ => r * ∫ u, D 1 u ∂ν) (𝓝 0) (𝓝 0) := by
      simpa using (hc.continuousAt (x := (0 : ℝ))).tendsto
    exact h0.mono_left nhdsWithin_le_nhds
  · filter_upwards with u r hr v a hv ha
    have hrρ := hr.2.trans (min_le_left ρ 1)
    have hr1 := hr.2.trans (min_le_right ρ 1)
    have hnorm := (norm_sub_norm_le v u).trans hv
    have hpow (x : Row k) (hx : ‖x‖ ≤ 2 * (1 + ‖u‖)) :
        ‖x‖ ^ p ≤ (2 : ℝ) ^ p * (1 + ‖u‖) ^ p := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (norm_nonneg _) hx _
    have hunit : (1 : ℝ) ≤ (2 : ℝ) ^ p * (1 + ‖u‖) ^ p :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by norm_num)) (one_le_pow₀ (by linarith [norm_nonneg u]))
    calc
      |f (v, a) - f (u, θ)| ≤ C * (‖v - u‖ + ‖a - θ‖) * (1 + ‖v‖ ^ p + ‖u‖ ^ p) :=
        h v u a θ (ha.trans hrρ) (by simpa using hρ.le)
      _ ≤ C * (2 * r) * (3 * ((2 : ℝ) ^ p * (1 + ‖u‖) ^ p)) := by
        have hr0 := hr.1
        refine mul_le_mul (mul_le_mul_of_nonneg_left (by linarith) hC) ?_ (by positivity) (by positivity)
        linarith [hpow v (by linarith [norm_nonneg u]), hpow u (by linarith [norm_nonneg u])]
      _ ≤ D r u := by
        dsimp [D]
        rw [pow_succ]
        calc
          _ = (r * (6 * C * (2 : ℝ) ^ p * (1 + ‖u‖) ^ p)) * 1 := by ring
          _ ≤ (r * (6 * C * (2 : ℝ) ^ p * (1 + ‖u‖) ^ p)) * (1 + ‖u‖) := by
            have hr0 := hr.1
            have hnonneg : 0 ≤ r * (6 * C * (2 : ℝ) ^ p * (1 + ‖u‖) ^ p) := by positivity
            exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (norm_nonneg u)) hnonneg
          _ = _ := by ring

private lemma clamp_mem {l : ℕ} (θ : Row l) {ρ : ℝ} (hρ : 0 ≤ ρ) (a : Row l) :
    ‖clamp θ ρ a - θ‖ ≤ ρ := by
  refine (pi_norm_le_iff_of_nonneg hρ).2 fun j => ?_
  change |clamp θ ρ a j - θ j| ≤ ρ
  rw [abs_le]
  unfold clamp
  constructor
  · linarith [le_max_left (θ j - ρ) (min (θ j + ρ) (a j))]
  · have h := max_le (show θ j - ρ ≤ θ j + ρ by linarith) (min_le_left _ (a j))
    linarith

private lemma clamp_eq {l : ℕ} {θ a : Row l} {ρ : ℝ} (hρ : 0 ≤ ρ)
    (ha : ‖a - θ‖ ≤ ρ) : clamp θ ρ a = a := by
  funext j
  have h := (pi_norm_le_iff_of_nonneg hρ).1 ha j
  change |a j - θ j| ≤ ρ at h
  obtain ⟨hl, hu⟩ := abs_le.mp h
  simp [clamp, min_eq_right (show a j ≤ θ j + ρ by linarith),
    max_eq_right (show θ j - ρ ≤ a j by linarith)]

private lemma clamp_dist {l : ℕ} (θ a b : Row l) (ρ : ℝ) :
    ‖clamp θ ρ a - clamp θ ρ b‖ ≤ ‖a - b‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
  change |clamp θ ρ a j - clamp θ ρ b j| ≤ ‖a - b‖
  unfold clamp
  calc
    _ ≤ |min (θ j + ρ) (a j) - min (θ j + ρ) (b j)| := by
      simpa only [max_comm (θ j - ρ)] using abs_max_sub_max_le_abs
        (min (θ j + ρ) (a j)) (min (θ j + ρ) (b j)) (θ j - ρ)
    _ ≤ |a j - b j| := by
      simpa using abs_min_sub_min_le_max (θ j + ρ) (a j) (θ j + ρ) (b j)
    _ ≤ ‖a - b‖ := norm_le_pi_norm (a - b) j

private lemma LocalPL.clamped {k l p : ℕ} {f : Kernel k l} {θ : Row l} {ρ : ℝ}
    (hρ : 0 ≤ ρ)
    (h : ∃ R ≥ ρ, ∃ C ≥ 0, ∀ u v a b, ‖a - θ‖ ≤ R → ‖b - θ‖ ≤ R →
      |f (u, a) - f (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖) * (1 + ‖u‖ ^ p + ‖v‖ ^ p)) :
    ∃ C, Limits.PLn (fun w : Row k × Row l => f (w.1, clamp θ ρ w.2)) C p := by
  obtain ⟨R, hR, C, hC, hf⟩ := h
  refine ⟨6 * C, fun x y => ?_⟩
  have hx : ‖x.1‖ ≤ ‖x‖ := norm_fst_le x
  have hy : ‖y.1‖ ≤ ‖y‖ := norm_fst_le y
  have hxd : ‖x.1 - y.1‖ ≤ ‖x - y‖ := norm_fst_le (x - y)
  have hyd : ‖x.2 - y.2‖ ≤ ‖x - y‖ := norm_snd_le (x - y)
  have ha : ‖x.1 - y.1‖ + ‖clamp θ ρ x.2 - clamp θ ρ y.2‖ ≤ 2 * ‖x - y‖ := by
    linarith [(clamp_dist θ x.2 y.2 ρ).trans hyd]
  have hp (z : ℝ) (hz : 0 ≤ z) (hle : z ≤ 1 + ‖x‖ + ‖y‖) :
      z ^ p ≤ (1 + ‖x‖ + ‖y‖) ^ p := pow_le_pow_left₀ hz hle _
  have hpow : 1 + ‖x.1‖ ^ p + ‖y.1‖ ^ p ≤ 3 * (1 + ‖x‖ + ‖y‖) ^ p := by
    have hone : (1 : ℝ) ≤ (1 + ‖x‖ + ‖y‖) ^ p :=
      one_le_pow₀ (by linarith [norm_nonneg x, norm_nonneg y])
    linarith [hp ‖x.1‖ (norm_nonneg _) (by linarith [norm_nonneg y]),
      hp ‖y.1‖ (norm_nonneg _) (by linarith [norm_nonneg x])]
  calc
    _ ≤ C * (‖x.1 - y.1‖ + ‖clamp θ ρ x.2 - clamp θ ρ y.2‖) *
        (1 + ‖x.1‖ ^ p + ‖y.1‖ ^ p) :=
      hf _ _ _ _ ((clamp_mem θ hρ x.2).trans hR) ((clamp_mem θ hρ y.2).trans hR)
    _ ≤ C * (2 * ‖x - y‖) * (3 * (1 + ‖x‖ + ‖y‖) ^ p) := by gcongr
    _ = _ := by ring

private lemma frozen_gate (k a : ℕ) (ha : a < k) :
    P.frozen k a = fun u => P.φ a (u, fun l => P.star a l) := by
  induction k with
  | zero => omega
  | succ k ih =>
    by_cases e : a = k
    · subst a
      simp [Program.frozen, Program.star, Program.law]
    · simp [Program.frozen, e, ih (by omega)]

private lemma frozen_regular (p : ℕ) (hφ : P.gatePL p) (k : ℕ) (hk : k ≤ K) (a : ℕ) :
    Measurable (P.frozen k a) ∧ Measurable.PolyBounded (P.frozen k a) := by
  by_cases ha : a < k
  · rw [frozen_gate P k a ha]
    have h := hφ a (ha.trans_le hk)
    obtain ⟨ρ, hρ, A, _, hg⟩ := local_pl_growth h
    exact ⟨h.1.comp (measurable_id.prodMk measurable_const),
      ⟨A, p + 1, fun u => hg u _ (by simpa using hρ.le)⟩⟩
  · have heq : P.frozen k a = fun _ => 0 := by
      induction k with
      | zero => rfl
      | succ k ih =>
        rw [Program.frozen]
        simp only [ite_eq_right (show a ≠ k by omega), ih (by omega) (by omega)]
    rw [heq]
    exact ⟨measurable_const, Measurable.PolyBounded.const _⟩

lemma pl_program_hcont (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p)
    :
    P.gateCont (fun _ => p + 1) ∧ P.scalarCont (fun _ => p + 1) := by
  have hm (k : ℕ) (hk : k ≤ K) : Measurable.PolyMoments (P.law k) :=
    Measurable.polyMoments_limLaw (fun a => (frozen_regular P p hφ k hk a).1)
      (fun a => (frozen_regular P p hφ k hk a).2) k
  constructor
  · exact fun k hk => local_pl_hcont (hm k hk.le) (hφ k hk)
  · intro l hl
    have h := hψ l hl
    cases hs : P.scalar l with
    | inl f =>
      rw [hs] at h
      exact local_pl_hcont (hm _ (P.terminal l hl)) h
    | inr f =>
      rw [hs] at h
      obtain ⟨hmeas, ρ, hρ, C, hC, h⟩ := h
      have hmzero : Measurable (fun a : Row l => ((0 : Row 0), a)) :=
        measurable_const.prodMk measurable_id
      refine ⟨hmeas.comp hmzero, ?_⟩
      have hpl := LocalPL.clamped (f := fun w : Row 0 × Row l => f w.2) (p := 0) hρ.le ⟨ρ, le_rfl, C, hC, h⟩
      obtain ⟨c, hc⟩ := hpl
      have hczero : Continuous (fun a : Row l => ((0 : Row 0), a)) :=
        continuous_const.prodMk continuous_id
      have hcont := (hc.continuous.comp hczero).continuousAt
        (x := fun a : Fin l => P.star (P.stage l) a)
      apply (continuousAt_congr (g := fun a => f (clamp _ ρ a)) ?_).2 hcont
      filter_upwards [Metric.ball_mem_nhds _ hρ] with a ha
      rw [clamp_eq hρ.le ((mem_ball_iff_norm.mp ha).le)]

private lemma exists_uniform_radius (N : ℕ) (R : ℕ → ℝ) (hR : ∀ j < N, 0 < R j) :
    ∃ ρ > 0, ∀ j < N, ρ ≤ R j := by
  induction N with
  | zero => exact ⟨1, zero_lt_one, fun j hj => (Nat.not_lt_zero j hj).elim⟩
  | succ N ih =>
    obtain ⟨ρ, hρ, h⟩ := ih (fun j hj => hR j (by omega))
    refine ⟨min ρ (R N), lt_min hρ (hR N (by omega)), fun j hj => ?_⟩
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with hj | rfl
    · exact (min_le_left ..).trans (h j hj)
    · exact min_le_right ..

lemma clamp_global (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p) :
    ∃ ρ > 0, (P.clamped ρ).globalPL p := by
  classical
  choose Rg hg Cg hCg hg' using fun k (hk : k < K) => (hφ k hk).2
  have hs (l : ℕ) (hl : l < L) : ∃ ρ > 0,
      match P.scalar l with
      | .inl f => ∃ C ≥ 0, ∀ (u v : Row (P.stage l)) (a b : Row l),
        ‖a - (fun j : Fin l => P.star (P.stage l) j)‖ ≤ ρ → ‖b - (fun j : Fin l => P.star (P.stage l) j)‖ ≤ ρ →
        |f (u, a) - f (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖) * (1 + ‖u‖ ^ p + ‖v‖ ^ p)
      | .inr f => ∃ C ≥ 0, ∀ (a b : Row l),
        ‖a - (fun j : Fin l => P.star (P.stage l) j)‖ ≤ ρ → ‖b - (fun j : Fin l => P.star (P.stage l) j)‖ ≤ ρ →
        |f a - f b| ≤ C * ‖a - b‖ := by
    have h := hψ l hl
    cases he : P.scalar l with
    | inl f =>
      rw [he] at h
      exact h.2
    | inr f =>
      rw [he] at h
      obtain ⟨_, ρ, hρ, C, hC, h⟩ := h
      exact ⟨ρ, hρ, 3 * C, by positivity, fun a b ha hb => by
        have hb := h 0 0 a b ha hb
        simp only [sub_self, norm_zero, zero_add, pow_zero] at hb
        calc
          _ ≤ C * ‖a - b‖ * (1 + 1 + 1) := hb
          _ = _ := by ring⟩
  choose Rs hspos hs' using hs
  obtain ⟨ρg, hρg, hrg⟩ := exists_uniform_radius K (fun j => if hj : j < K then Rg j hj else 1)
    (fun j hj => by simpa [hj] using hg j hj)
  obtain ⟨ρs, hρs, hrs⟩ := exists_uniform_radius L (fun j => if hj : j < L then Rs j hj else 1)
    (fun j hj => by simpa [hj] using hspos j hj)
  let ρ := min ρg ρs
  have hρ : 0 < ρ := lt_min hρg hρs
  refine ⟨ρ, hρ, ?_, ?_⟩
  · intro k hk
    have hle : ρ ≤ Rg k hk := (min_le_left ..).trans (by simpa [hk] using hrg k hk)
    exact LocalPL.clamped hρ.le ⟨Rg k hk, hle, Cg k hk, hCg k hk, hg' k hk⟩
  · intro l hl
    have hle : ρ ≤ Rs l hl := (min_le_right ..).trans (by simpa [hl] using hrs l hl)
    have h := hs' l hl
    cases he : P.scalar l with
    | inl f =>
      rw [he] at h
      simp only [Program.clamped, he]
      exact (LocalPL.clamped hρ.le ⟨Rs l hl, hle, h⟩ :
        ∃ C, Limits.PLn (fun w : Row (P.stage l) × Row l =>
          f (w.1, clamp (fun j => P.star (P.stage l) j) ρ w.2)) C p)
    | inr f =>
      rw [he] at h
      obtain ⟨C, hC, h⟩ := h
      simp only [Program.clamped, he]
      refine ⟨C, fun a b => ?_⟩
      calc
        _ ≤ C * ‖clamp _ ρ a - clamp _ ρ b‖ :=
          h _ _ ((clamp_mem _ hρ.le a).trans hle) ((clamp_mem _ hρ.le b).trans hle)
        _ ≤ C * ‖a - b‖ := mul_le_mul_of_nonneg_left (clamp_dist _ _ _ _) hC
        _ ≤ _ := by
          have hpow : (1 : ℝ) ≤ (1 + ‖a‖ + ‖b‖) ^ p :=
            one_le_pow₀ (by linarith [norm_nonneg a, norm_nonneg b])
          calc
            C * ‖a - b‖ = C * 1 * ‖a - b‖ := by ring
            _ ≤ _ := by gcongr

private lemma lt_count_iff {k l : ℕ} :
    l < count L P.stage k ↔ l < L ∧ P.stage l ≤ k := by
  classical
  constructor
  · intro hl
    by_contra h
    have hsub : (Finset.range L).filter (fun a => P.stage a ≤ k) ⊆ Finset.range l := by
      intro a ha
      obtain ⟨haL, hak⟩ := Finset.mem_filter.mp ha
      by_contra hn
      have hla : l ≤ a := Nat.le_of_not_lt (fun hlt => hn (Finset.mem_range.mpr hlt))
      exact h ⟨hla.trans_lt (Finset.mem_range.mp haL), (P.ordered hla).trans hak⟩
    have hcard := Finset.card_le_card hsub
    simp only [Finset.card_range] at hcard
    exact (not_lt_of_ge hcard) hl
  · rintro ⟨hl, hk⟩
    have hsub : Finset.range (l + 1) ⊆ (Finset.range L).filter (fun a => P.stage a ≤ k) := by
      intro a ha
      have hal := Nat.le_of_lt_succ (Finset.mem_range.mp ha)
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (hal.trans_lt hl), (P.ordered hal).trans hk⟩
    simpa [count] using Finset.card_le_card hsub

private lemma law_frozen_prefix {j k : ℕ} (h : j ≤ k) :
    Measurable.limLaw P.mat P.tr 1 (P.frozen k) 1 j = P.law j := by
  have hcongr {φ ψ : (a : ℕ) → Row a → ℝ} (m : ℕ) (he : ∀ a < m, φ a = ψ a) :
      Measurable.limLaw P.mat P.tr 1 φ 1 m = Measurable.limLaw P.mat P.tr 1 ψ 1 m := by
    induction m with
    | zero => rfl
    | succ m ih =>
      have hi := ih (fun a ha => he a (Nat.lt_succ_of_lt ha))
      have hinp (a : ℕ) : inp 1 φ m a = inp 1 ψ m a := by
        funext v
        by_cases ha : a ≤ m
        · simp only [inp, dite_eq_left ha, he a (Nat.lt_succ_of_le ha)]
        · simp only [inp, dite_eq_right ha]
      rw [Measurable.limLaw, Measurable.limLaw, hi]
      let ν := Measurable.limLaw P.mat P.tr 1 ψ 1 m
      have hgram : Measurable.popGram 1 φ ν = Measurable.popGram 1 ψ ν := by
        funext a b
        simp only [Measurable.popGram, hinp]
      congr 1
      funext x
      change Measurable.stepRow P.mat P.tr 1 φ 1 ν x = Measurable.stepRow P.mat P.tr 1 ψ 1 ν x
      simp only [Measurable.stepRow, Measurable.meanStar, Measurable.qStar, Measurable.dStar,
        Measurable.resStar, Measurable.cStar, Measurable.retained, hgram, hinp]
  apply hcongr j
  intro a ha
  rw [frozen_gate P k a (ha.trans_le h), frozen_gate P j a ha]

open GenX (restrRow measurable_restrRow stdPi_map_restr) in
private lemma law_map_prefix (p : ℕ) (hφ : P.gatePL p) {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) :
    (P.law k).map (restrRow hjk) = P.law j := by
  have hm a := (frozen_regular P p hφ k hk a).1
  rw [← law_frozen_prefix P hjk]
  change (Measurable.limLaw P.mat P.tr 1 (P.frozen k) 1 k).map _ = _
  rw [Measurable.limLaw_eq_map_zRow hm k, Measurable.limLaw_eq_map_zRow hm j,
    Measure.map_map (measurable_restrRow hjk) (Measurable.measurable_zRow hm k),
    ← stdPi_map_restr hjk,
    Measure.map_map (Measurable.measurable_zRow hm j) (measurable_restrRow hjk)]
  congr 1
  exact funext (Measurable.restrRow_zRow hjk)

open GenX (restrRow measurable_restrRow) in
lemma star_prefix_of_localPL (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p)
    {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) {l : ℕ} (hl : l < count L P.stage j) :
    P.star k l = P.star j l := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    obtain ⟨hL, hs⟩ := (lt_count_iff P).1 hl
    have hlk := (lt_count_iff P).2 ⟨hL, hs.trans hjk⟩
    have he : (fun a : Fin l => P.star k a) = fun a : Fin l => P.star j a :=
      funext fun a => ih a a.isLt (a.isLt.trans hl)
    rw [Program.star, Program.star, Program.scalars, Program.scalars, ite_eq_left hlk, ite_eq_left hl]
    change (match P.scalar l with
      | .inl f => ∫ u, f (read u (P.stage l), fun a => P.star k a) ∂(P.law k)
      | .inr f => f (fun a => P.star k a)) = _
    rw [he]
    have hlocal := hψ l hL
    cases hm : P.scalar l with
    | inr f => rfl
    | inl f =>
      rw [hm] at hlocal
      have hf : Measurable (fun u : Row j => f (read u (P.stage l), fun a => P.star j a)) :=
        hlocal.1.comp ((measurable_pi_iff.2 fun a => Measurable.measurable_eg _ _).prodMk measurable_const)
      have hr (u : Row k) : read (restrRow hjk u) (P.stage l) = read u (P.stage l) := by
        funext a
        simp only [read, restrRow, eg, dite_eq_left (a.isLt.trans_le hs),
          dite_eq_left (a.isLt.trans_le (hs.trans hjk))]
        rfl
      change (∫ u, f (read u (P.stage l), fun a => P.star j a) ∂(P.law k)) =
        ∫ u, f (read u (P.stage l), fun a => P.star j a) ∂(P.law j)
      rw [← law_map_prefix P p hφ hjk hk, integral_map (measurable_restrRow hjk).aemeasurable
        hf.aestronglyMeasurable]
      simp_rw [hr]

private lemma star_eq_of_lt {k l : ℕ} (hl : l < count L P.stage k) :
    P.star k l = match P.scalar l with
      | .inl f => ∫ u, f (read u (P.stage l), fun a : Fin l => P.star k a) ∂(P.law k)
      | .inr f => f (fun a : Fin l => P.star k a) := by
  conv_lhs => rw [Program.star, Program.scalars, ite_eq_left hl]
  rfl

lemma clamp_population (ρ : ℝ) (hρ : 0 < ρ) {p : ℕ} (hφ : P.gatePL p) (hψ : P.scalarPL p) :
    (∀ k ≤ K, (P.clamped ρ).law k = P.law k) ∧
      ∀ k ≤ K, ∀ l, (P.clamped ρ).star k l = P.star k l := by
  have hs (k : ℕ) (hk : k ≤ K) (h : (P.clamped ρ).law k = P.law k) (l : ℕ) :
      (P.clamped ρ).star k l = P.star k l := by
    induction l using Nat.strong_induction_on with
    | h l ih =>
      by_cases hl : l < count L P.stage k
      · obtain ⟨hL, hstage⟩ := (lt_count_iff P).1 hl
        have ht (a : Fin l) : P.star k a = P.star (P.stage l) a :=
          star_prefix_of_localPL P p hφ hψ hstage hk ((lt_count_iff P).2
            ⟨a.isLt.trans hL, P.ordered a.isLt.le⟩)
        have he : (fun a : Fin l => (P.clamped ρ).star k a) =
            fun a : Fin l => P.star (P.stage l) a := funext fun a => (ih a a.isLt).trans (ht a)
        have hp : (fun a : Fin l => P.star k a) = fun a : Fin l => P.star (P.stage l) a := funext ht
        have hh : ‖(fun j : Fin l => P.star (P.stage l) j) -
            (fun j : Fin l => P.star (P.stage l) j)‖ ≤ ρ := by simpa using hρ.le
        have hc := clamp_eq hρ.le hh
        rw [star_eq_of_lt (P.clamped ρ) (show l < count L (P.clamped ρ).stage k from hl),
          star_eq_of_lt P hl, h, he, hp]
        simp only [Program.clamped]
        cases P.scalar l <;> simp only [hc]
      · rw [Program.star, Program.star, Program.scalars, Program.scalars]
        simp [Program.clamped, hl]
  have hf (k : ℕ) (hk : k ≤ K) : (P.clamped ρ).frozen k = P.frozen k := by
    induction k with
    | zero => rfl
    | succ k ih =>
      have hfprev := ih (Nat.le_of_succ_le hk)
      have hlaw : (P.clamped ρ).law k = P.law k :=
        congrArg (fun φ => Measurable.limLaw P.mat P.tr 1 φ 1 k) hfprev
      funext a u
      by_cases ha : a = k
      · subst a
        rw [frozen_gate _ _ _ (Nat.lt_succ_self _), frozen_gate _ _ _ (Nat.lt_succ_self _)]
        change (P.clamped ρ).φ k (u, fun l => (P.clamped ρ).star k l) =
          P.φ k (u, fun l => P.star k l)
        simp only [hs k (Nat.le_of_succ_le hk) hlaw]
        have hh : ‖(fun j : Fin (count L P.stage k) => P.star k j) -
          (fun j : Fin (count L P.stage k) => P.star k j)‖ ≤ ρ := by simpa using hρ.le
        simp only [Program.clamped, clamp_eq hρ.le hh]
      · simp only [Program.frozen, ite_eq_right ha, hfprev]
  have hlaw (k : ℕ) (hk : k ≤ K) : (P.clamped ρ).law k = P.law k :=
    congrArg (fun φ => Measurable.limLaw P.mat P.tr 1 φ 1 k) (hf k hk)
  exact ⟨hlaw, fun k hk l => hs k hk (hlaw k hk) l⟩

end TensorEngine.Programs.RankFree
