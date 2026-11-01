/- The backward contraction sum is small in probability on the quartic ray. -/
import TensorEngine.Proofs.BlockDepthTwo.BackCorr
import TensorEngine.Proofs.BlockDepthTwo.HalfMoment
import TensorEngine.Proofs.BlockDepthTwo.Moment
import TensorEngine.Proofs.DepthRay.OneStepJoint

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet
open Programs.Stab (ms)
open DepthRay.DriftHalf (Mom)

variable {n L : ℕ}

/-- The Gram direction B Bᵀ u of block l, with the block truncated to operator norm R. -/
def gramVec (R : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) (l : ℕ) : Vec n :=
  mv (truncB R W l) (mv (trans (truncB R W l)) u)

/-- The backward contraction sum with the Gram direction truncated. -/
def backCorrTrunc (R c : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) (l : ℕ) : ℝ :=
  ∑ k ∈ Finset.Ico (l + 1) L, |corr (gaussA W k) (gaussB W k) (gramVec R u W l)
    (downstream c L (gaussA W) (gaussB W) u k)|

/-- Coordinates of the Gram direction are measurable in the weights. -/
lemma measurable_gramVec (R : ℝ) (u : Vec n) (l : ℕ) (i : Fin n) :
    Measurable fun W : Idx (2 * L) n → ℝ => gramVec R u W l i := by
  unfold gramVec mv trans
  exact Finset.measurable_sum _ fun a _ => (measurable_truncB R l i a).mul
    (Finset.measurable_sum _ fun b _ => (measurable_truncB R l b a).mul measurable_const)

/-- The Gram direction of block l does not read the weights of any other block k. -/
lemma gramVec_det (R : ℝ) (u : Vec n) {l k : ℕ} (hlk : l ≠ k) (i : Fin n) :
    DepthRay.Det {p : Idx (2 * L) n | (p.1 : ℕ) ≠ 2 * k ∧ (p.1 : ℕ) ≠ 2 * k + 1}
      (fun W => gramVec R u W l i) := by
  intro W W' h
  have := (trunc_pair_congr R k l hlk (fun p h1 h2 => h p ⟨h1, h2⟩)).2
  simp only [gramVec, this]

/-- The Gram direction has energy at most R⁴ ms u. -/
lemma ms_gramVec_le (R : ℝ) (hR : 0 ≤ R) (u : Vec n) (W : Idx (2 * L) n → ℝ) (l : ℕ) :
    ms (gramVec R u W l) ≤ R ^ 4 * ms u := by
  have h := nrm_branch_le hR (Stab.opNormLe_transpose (truncB_bound R W l)) (truncB_bound R W l) u
  have h2 : nrm (gramVec R u W l) ^ 2 ≤ (R ^ 2 * nrm u) ^ 2 :=
    pow_le_pow_left₀ (nrm_nonneg _) h 2
  rw [nrm_sq, mul_pow, nrm_sq] at h2
  calc ms (gramVec R u W l) ≤ (R ^ 2) ^ 2 * ms u := h2
    _ = R ^ 4 * ms u := by ring

/-- A contraction against any causal input with bounded energy: L¹ bound from the exact second moment. -/
lemma corr_term_abs_le (hn : 0 < n) {c c0 X : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2)
    (u : Vec n) {k : ℕ} (hk : k < L) (x : (Idx (2 * L) n → ℝ) → Vec n)
    (hxd : ∀ i, DepthRay.Det {p : Idx (2 * L) n | (p.1 : ℕ) ≠ 2 * k ∧ (p.1 : ℕ) ≠ 2 * k + 1}
      (fun W => x W i))
    (hxm : ∀ i, Measurable fun W => x W i) (hx : ∀ W, ms (x W) ≤ X) :
    MemLp (fun W : Idx (2 * L) n → ℝ => corr (gaussA W k) (gaussB W k) (x W)
      (downstream c L (gaussA W) (gaussB W) u k)) 2 (matsLaw (2 * L) n) ∧
    ∫ W, |corr (gaussA W k) (gaussB W k) (x W)
      (downstream c L (gaussA W) (gaussB W) u k)| ∂matsLaw (2 * L) n
      ≤ Real.sqrt (X * (Real.exp (c0 ^ 2) * ms u) / n) := by
  let a : Fin (2 * L) := ⟨2 * k, by omega⟩
  let b : Fin (2 * L) := ⟨2 * k + 1, by omega⟩
  let d := fun W : Idx (2 * L) n → ℝ => downstream c L (gaussA W) (gaussB W) u k
  have hab : a ≠ b := by
    intro he
    have := congrArg Fin.val he
    simp [a, b] at this
  have hconv : ∀ {W W' : Idx (2 * L) n → ℝ},
      (∀ p ∈ {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b}, W p = W' p) →
      ∀ p : Idx (2 * L) n, (p.1 : ℕ) ≠ 2 * k ∧ (p.1 : ℕ) ≠ 2 * k + 1 → W p = W' p :=
    fun h p hp => h p ⟨fun he => hp.1 (congrArg Fin.val he), fun he => hp.2 (congrArg Fin.val he)⟩
  have hxd' : ∀ i, DepthRay.Det {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b} (fun W => x W i) :=
    fun i W W' h => hxd i W W' (hconv h)
  have hdd : ∀ i, DepthRay.Det {p : Idx (2 * L) n | p.1 ≠ a ∧ p.1 ≠ b} (fun W => d W i) :=
    fun i W W' h => gauss_downstream_det c u hk i W W' (hconv h)
  have hdm : ∀ i, Measurable fun W => d W i :=
    measurable_netD c gaussA gaussB u measurable_gaussA measurable_gaussB _
  have hmd : ∀ i, Mom fun W : Idx (2 * L) n → ℝ => d W i :=
    mom_netD c gaussA gaussB u mom_gaussA mom_gaussB _
  have hprod : ∀ i j, MemLp (fun W => d W i * x W j) 2 (matsLaw (2 * L) n) := by
    intro i j
    refine MemLp.of_le_mul (c := Real.sqrt (n * X)) (mom_memLp (hmd i))
      ((hdm i).mul (hxm j)).aestronglyMeasurable (ae_of_all _ fun W => ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right (DepthRay.abs_le_of_ms hn (hx W) j) (abs_nonneg _)
  have hm := gCorr_moment_of_memLp hn a b hab x d hxd' hdd hxm hdm hprod
  have he : ∀ W : Idx (2 * L) n → ℝ, corr (gaussA W k) (gaussB W k) (x W)
      (downstream c L (gaussA W) (gaussB W) u k) = gCorr a b W (x W) (d W) :=
    fun W => gauss_corr_eq hn hk W _ _
  simp_rw [he]
  refine ⟨hm.1, (integral_abs_le_sqrt_sq hm.1).trans (Real.sqrt_le_sqrt ?_)⟩
  rw [hm.2]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  have hdI : Integrable (fun W : Idx (2 * L) n → ℝ => ms (d W)) (matsLaw (2 * L) n) :=
    mom_integrable (mom_ms _ hmd)
  have hE : ∫ W, ms (d W) ∂matsLaw (2 * L) n = (1 + c ^ 2) ^ (L - (k + 1)) * ms u :=
    gauss_backward_ms hn c u _ (Nat.sub_le _ _)
  have hms : ∀ x : Vec n, 0 ≤ ms x := fun x => by
    unfold ms
    positivity
  have hu : 0 ≤ ms u := hms u
  calc (∫ W, ms (x W) * ms (d W) ∂matsLaw (2 * L) n)
      ≤ ∫ W, X * ms (d W) ∂matsLaw (2 * L) n := by
        refine integral_mono_of_nonneg (ae_of_all _ fun W => ?_) (hdI.const_mul _)
          (ae_of_all _ fun W => ?_)
        · exact mul_nonneg (hms _) (hms _)
        · exact mul_le_mul_of_nonneg_right (hx W) (hms _)
    _ = X * ((1 + c ^ 2) ^ (L - (k + 1)) * ms u) := by rw [integral_const_mul, hE]
    _ ≤ X * (Real.exp (c0 ^ 2) * ms u) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right
          (energy_growth_bounds hc (Nat.sub_le _ _)).2 hu)
          ((hms (x 0)).trans (hx 0))

/-- One backward contraction against a truncated Gram direction: L¹ bound R² √(ms u² e^{c₀²}/n). -/
lemma backCorr_term_abs_le (hn : 0 < n) {c c0 R : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2) (hR : 0 ≤ R)
    (u : Vec n) {l k : ℕ} (hlk : l < k) (hk : k < L) :
    MemLp (fun W : Idx (2 * L) n → ℝ => corr (gaussA W k) (gaussB W k) (gramVec R u W l)
      (downstream c L (gaussA W) (gaussB W) u k)) 2 (matsLaw (2 * L) n) ∧
    ∫ W, |corr (gaussA W k) (gaussB W k) (gramVec R u W l)
      (downstream c L (gaussA W) (gaussB W) u k)| ∂matsLaw (2 * L) n
      ≤ R ^ 2 * Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) := by
  have h := corr_term_abs_le hn hc u hk (fun W => gramVec R u W l)
    (fun i => gramVec_det R u (by omega) i) (measurable_gramVec R u l)
    (fun W => ms_gramVec_le R hR u W l)
  refine ⟨h.1, h.2.trans (le_of_eq ?_)⟩
  rw [show R ^ 4 * ms u * (Real.exp (c0 ^ 2) * ms u) / n
      = (R ^ 2) ^ 2 * (ms u * ms u * Real.exp (c0 ^ 2) / n) by ring,
    Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (sq_nonneg R)]

/-- On the operator-norm event the backward contraction sum equals its truncated version. -/
lemma backCorrSum_eq_trunc {R : ℝ} {W : Idx (2 * L) n → ℝ}
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) (c : ℝ)
    (u : Vec n) (l : ℕ) : backCorrSum c u W l = backCorrTrunc R c u W l := by
  have hB : truncB R W l = gaussB W l := by
    funext i j
    simp [truncB, gaussB, DepthRay.tW, DepthRay.tblk_apply, hW (2 * l + 1)]
  simp only [backCorrSum, backCorrTrunc, gramVec, hB]

/-- The truncated backward contraction sum is integrable with mean at most L R² √(ms u² e^{c₀²}/n). -/
lemma backCorrTrunc_integral_le (hn : 0 < n) {c c0 R : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2) (hR : 0 ≤ R)
    (u : Vec n) {l : ℕ} :
    Integrable (backCorrTrunc R c u (L := L) · l) (matsLaw (2 * L) n) ∧
    ∫ W, backCorrTrunc R c u W l ∂matsLaw (2 * L) n
      ≤ L * (R ^ 2 * Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n)) := by
  have hk : ∀ k ∈ Finset.Ico (l + 1) L, k < L := fun k hk => (mem_Ico.mp hk).2
  have hI : ∀ k ∈ Finset.Ico (l + 1) L, Integrable (fun W : Idx (2 * L) n → ℝ =>
      |corr (gaussA W k) (gaussB W k) (gramVec R u W l)
        (downstream c L (gaussA W) (gaussB W) u k)|) (matsLaw (2 * L) n) := fun k h =>
    ((backCorr_term_abs_le hn hc hR u (mem_Ico.mp h).1 (hk k h)).1.integrable
      (by norm_num)).abs
  refine ⟨integrable_finsetSum _ hI, ?_⟩
  unfold backCorrTrunc
  rw [integral_finsetSum _ hI]
  calc _ ≤ ∑ _k ∈ Finset.Ico (l + 1) L, R ^ 2 * Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) :=
        sum_le_sum fun k h => (backCorr_term_abs_le hn hc hR u (mem_Ico.mp h).1 (hk k h)).2
    _ ≤ _ := by
        rw [sum_const, Nat.card_Ico, nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.sub_le L (l + 1))
          (by positivity)

/-- Markov and a union bound over blocks: the backward contraction sum is small in probability, with an explicit
    bound in L, |c|, R², the energy factor and 1/√n. -/
theorem backCorrSum_probability_le (hn : 0 < n) {c c0 R ε : ℝ}
    (hc : c ^ 2 * L ≤ c0 ^ 2) (hR : 0 ≤ R) (hε : 0 < ε) (u : Vec n) :
    matsLaw (2 * L) n {W | (∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) ∧
      ∃ l < L, ε ≤ |c| * backCorrSum c u W l}
      ≤ ENNReal.ofReal ((L : ℝ) ^ 2 * |c| * R ^ 2 *
        Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) / ε) := by
  let s := Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n)
  have hs : 0 ≤ s := Real.sqrt_nonneg _
  have hmarkov : ∀ l ∈ range L, matsLaw (2 * L) n {W | ε ≤ |c| * backCorrTrunc R c u W l}
      ≤ ENNReal.ofReal (L * (R ^ 2 * s) * |c| / ε) := by
    intro l _
    have hI := backCorrTrunc_integral_le hn hc hR u (l := l)
    refine DepthRay.markov_le (fun W => mul_nonneg (abs_nonneg c)
      (sum_nonneg fun _ _ => abs_nonneg _)) (hI.1.const_mul _) hε ?_
    rw [integral_const_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right hI.2 (abs_nonneg c)
  calc _ ≤ matsLaw (2 * L) n (⋃ l ∈ range L, {W | ε ≤ |c| * backCorrTrunc R c u W l}) := by
        refine measure_mono fun W hW => ?_
        obtain ⟨h1, l, hl, h2⟩ := hW
        refine Set.mem_iUnion₂.2 ⟨l, mem_range.2 hl, ?_⟩
        show ε ≤ |c| * backCorrTrunc R c u W l
        rwa [← backCorrSum_eq_trunc h1]
    _ ≤ ∑ l ∈ range L, matsLaw (2 * L) n {W | ε ≤ |c| * backCorrTrunc R c u W l} :=
        measure_biUnion_finset_le _ _
    _ ≤ ∑ _l ∈ range L, ENNReal.ofReal (L * (R ^ 2 * s) * |c| / ε) := sum_le_sum hmarkov
    _ = ENNReal.ofReal ((L : ℝ) ^ 2 * |c| * R ^ 2 * s / ε) := by
        rw [sum_const, card_range, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
          ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
        congr 1
        ring

/-- The input-direction backward contraction sum is integrable with mean at most L √(ms u² e^{c₀²}/n). -/
lemma uBackCorrSum_integral_le (hn : 0 < n) {c c0 : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2) (u : Vec n) :
    Integrable (uBackCorrSum c u (L := L)) (matsLaw (2 * L) n) ∧
    ∫ W, uBackCorrSum c u W ∂matsLaw (2 * L) n
      ≤ L * Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) := by
  have h : ∀ k ∈ range L, MemLp (fun W : Idx (2 * L) n → ℝ => corr (gaussA W k) (gaussB W k) u
      (downstream c L (gaussA W) (gaussB W) u k)) 2 (matsLaw (2 * L) n) ∧
      ∫ W, |corr (gaussA W k) (gaussB W k) u (downstream c L (gaussA W) (gaussB W) u k)|
        ∂matsLaw (2 * L) n ≤ Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) := fun k hk => by
    have := corr_term_abs_le hn hc u (mem_range.mp hk) (fun _ => u) (fun _ _ _ _ => rfl)
      (fun _ => measurable_const) (fun _ => le_rfl)
    rwa [show ms u * (Real.exp (c0 ^ 2) * ms u) = ms u * ms u * Real.exp (c0 ^ 2) by ring]
      at this
  have hI : ∀ k ∈ range L, Integrable (fun W : Idx (2 * L) n → ℝ =>
      |corr (gaussA W k) (gaussB W k) u (downstream c L (gaussA W) (gaussB W) u k)|)
      (matsLaw (2 * L) n) := fun k hk => ((h k hk).1.integrable (by norm_num)).abs
  refine ⟨integrable_finsetSum _ hI, ?_⟩
  unfold uBackCorrSum
  rw [integral_finsetSum _ hI]
  calc _ ≤ ∑ _k ∈ range L, Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) :=
        sum_le_sum fun k hk => (h k hk).2
    _ = _ := by simp

/-- Markov for the backward contraction sum against the fixed input direction. -/
theorem uBackCorrSum_probability_le (hn : 0 < n) {c c0 ε : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2)
    (hε : 0 < ε) (u : Vec n) :
    matsLaw (2 * L) n {W | ε ≤ |c| * uBackCorrSum c u W}
      ≤ ENNReal.ofReal (L * |c| * Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n) / ε) := by
  have hI := uBackCorrSum_integral_le hn hc u
  refine DepthRay.markov_le (a := L * |c| * Real.sqrt (ms u * ms u * Real.exp (c0 ^ 2) / n))
    (fun W => mul_nonneg (abs_nonneg c) (sum_nonneg fun _ _ => abs_nonneg _))
    (hI.1.const_mul _) hε ?_
  rw [integral_const_mul, mul_comm]
  exact (mul_le_mul_of_nonneg_right hI.2 (abs_nonneg c)).trans_eq (by ring)

/-- √(L⁴) = L². -/
lemma sqrt_quartic (L : ℕ) : Real.sqrt ((L ^ 4 : ℕ) : ℝ) = (L : ℝ) ^ 2 := by
  rw [show (((L ^ 4 : ℕ)) : ℝ) = ((L : ℝ) ^ 2) ^ 2 by
      push_cast
      ring]
  exact Real.sqrt_sq (sq_nonneg _)

/-- The ray c = c₀/√L meets the energy budget c² L ≤ c₀². -/
lemma ray_budget (hL : 0 < L) (c0 : ℝ) : (c0 / Real.sqrt L) ^ 2 * L ≤ c0 ^ 2 := by
  have hLr : (0 : ℝ) < L := Nat.cast_pos.2 hL
  rw [div_pow, Real.sq_sqrt hLr.le]
  exact le_of_eq (by field_simp)

/-- A probability bounded eventually by K/√L tends to zero. -/
lemma tendsto_zero_of_sqrt_bound {f : ℕ → ENNReal} (K : ℝ)
    (h : ∀ᶠ L : ℕ in atTop, f L ≤ ENNReal.ofReal (K / Real.sqrt L)) :
    Tendsto f atTop (𝓝 0) := by
  have hK : Tendsto (fun L : ℕ => K / Real.sqrt L) atTop (𝓝 0) :=
    (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop).const_div_atTop K
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Eventually.of_forall fun _ => zero_le) h
  simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hK

/-- The 1/L slack of a rate tail is absorbed: K/√L · (1/L) ≤ K/√L. -/
lemma rate_slack (hL : 0 < L) {K : ℝ} (hK : 0 ≤ K) : K / Real.sqrt L * (1 / L) ≤ K / Real.sqrt L := by
  have hLr : (0 : ℝ) < L := Nat.cast_pos.2 hL
  calc K / Real.sqrt L * (1 / L) ≤ K / Real.sqrt L * 1 :=
        mul_le_mul_of_nonneg_left (by
          rw [div_le_one hLr]
          exact_mod_cast hL) (by positivity)
    _ = _ := mul_one _

/-- On n = L⁴ with c = c₀/√L the truncated backward contraction sum vanishes in probability. -/
theorem backCorrSum_quartic_ray_tendsto {c0 R : ℝ} (hc0 : 0 < c0) (hR : 0 ≤ R) (ε : ℝ)
    (hε : 0 < ε) (u : (L : ℕ) → Vec (L ^ 4)) (hu : ∀ L, 0 < L → ms (u L) = 1) :
    Tendsto (fun L => matsLaw (2 * L) (L ^ 4) {W |
      (∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt (L ^ 4 : ℕ)) R) ∧
      ∃ l < L, ε ≤ |c0 / Real.sqrt L| * backCorrSum (c0 / Real.sqrt L) (u L) W l})
      atTop (𝓝 0) := by
  refine tendsto_zero_of_sqrt_bound (c0 * R ^ 2 * Real.sqrt (Real.exp (c0 ^ 2)) / ε) ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  refine (backCorrSum_probability_le (pow_pos hL 4) (ray_budget hL c0) hR hε (u L)).trans
    (le_of_eq (congrArg ENNReal.ofReal ?_))
  have hLr : (0 : ℝ) < L := Nat.cast_pos.2 hL
  have hsl : 0 < Real.sqrt L := Real.sqrt_pos.2 hLr
  rw [hu L hL, one_mul, one_mul, Real.sqrt_div' _ (Nat.cast_nonneg _), sqrt_quartic,
    abs_of_pos (div_pos hc0 hsl)]
  field_simp

/-- On n = L⁴ with c = c₀/√L the raw contraction sum, weighted as in the rate, vanishes in probability. -/
theorem rawCorrSum_quartic_ray_tendsto {c0 : ℝ} (hc0 : 0 < c0) (ε : ℝ) (hε : 0 < ε)
    (u : (L : ℕ) → Vec (L ^ 4)) (hu : ∀ L, 0 < L → ms (u L) = 1) :
    Tendsto (fun L => matsLaw (2 * L) (L ^ 4)
      {W | ε ≤ c0 / Real.sqrt L * rawCorrSum (c0 / Real.sqrt L) (u L) (u L) W})
      atTop (𝓝 0) := by
  refine tendsto_zero_of_sqrt_bound (c0 * Real.sqrt (Real.exp (c0 ^ 2)) / ε) ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  have hLr : (0 : ℝ) < L := Nat.cast_pos.2 hL
  have hsl : 0 < Real.sqrt L := Real.sqrt_pos.2 hLr
  have e : c0 / Real.sqrt L = c0 * L / ((L : ℝ) * Real.sqrt L) := by field_simp
  have hm := rawCorrSum_markov (pow_pos hL 4) hL (C := c0 * L) (ε := ε)
    (mul_nonneg hc0.le hLr.le) hε (ray_budget hL c0) (u L) (u L)
  rw [← e] at hm
  refine hm.trans (ENNReal.ofReal_le_ofReal ?_)
  rw [hu L hL, one_mul, one_mul, Real.sqrt_mul (Nat.cast_nonneg _), sqrt_quartic]
  calc c0 * L * Real.sqrt (Real.exp (c0 ^ 2)) / ε / ((L : ℝ) ^ 2 * Real.sqrt L)
      = c0 * Real.sqrt (Real.exp (c0 ^ 2)) / ε / Real.sqrt L * (1 / L) := by
        field_simp
    _ ≤ _ := rate_slack hL (by positivity)

/-- On n = L⁴ with c = c₀/√L the backward contraction sum against the input vanishes in probability. -/
theorem uBackCorrSum_quartic_ray_tendsto {c0 : ℝ} (hc0 : 0 < c0) (ε : ℝ) (hε : 0 < ε)
    (u : (L : ℕ) → Vec (L ^ 4)) (hu : ∀ L, 0 < L → ms (u L) = 1) :
    Tendsto (fun L => matsLaw (2 * L) (L ^ 4)
      {W | ε ≤ c0 / Real.sqrt L * uBackCorrSum (c0 / Real.sqrt L) (u L) W}) atTop (𝓝 0) := by
  refine tendsto_zero_of_sqrt_bound (c0 * Real.sqrt (Real.exp (c0 ^ 2)) / ε) ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  have hLr : (0 : ℝ) < L := Nat.cast_pos.2 hL
  have hsl : 0 < Real.sqrt L := Real.sqrt_pos.2 hLr
  have h := uBackCorrSum_probability_le (pow_pos hL 4) (ray_budget hL c0) hε (u L)
  rw [abs_of_pos (div_pos hc0 hsl)] at h
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  rw [hu L hL, one_mul, one_mul, Real.sqrt_div' _ (Nat.cast_nonneg _), sqrt_quartic]
  calc _ = c0 * Real.sqrt (Real.exp (c0 ^ 2)) / ε / Real.sqrt L * (1 / L) := by field_simp
    _ ≤ _ := rate_slack hL (by positivity)

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.backCorr_term_abs_le
#print axioms TensorEngine.BlockDepthTwo.backCorrSum_probability_le
#print axioms TensorEngine.BlockDepthTwo.backCorrSum_quartic_ray_tendsto
#print axioms TensorEngine.BlockDepthTwo.rawCorrSum_quartic_ray_tendsto
#print axioms TensorEngine.BlockDepthTwo.uBackCorrSum_probability_le
#print axioms TensorEngine.BlockDepthTwo.uBackCorrSum_quartic_ray_tendsto
