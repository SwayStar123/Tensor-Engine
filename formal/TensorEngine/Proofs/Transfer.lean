/- What the width limits are for: hyperparameter transfer. If the loss as a function of the base constants converges
   uniformly, constants tuned at one width are near-optimal at another (`transfer_regret`) and their limit points
   minimise the limit loss, at a rate under a growth condition ψ (`infDist_le_of_growth`); on a finite grid, per-point
   convergence in the `CvI` rate calculus gives the same for the
   limit loss (`grid_transfer`) and between two widths (`grid_transfer_width`). A coefficient being c_q n^(e_q), an
   exponent error δ moves the optimum by exactly δ log n, so at most one exponent vector (modulo gauge) has convergent
   optima; that the engine's vector is one is not proved here. `Proofs/Core/NetsorTransfer.lean` instantiates the grid
   theorems on the traced SGD network. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Topology.Semicontinuity.Basic
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Filter Topology Set
open scoped ENNReal

noncomputable section

namespace TensorEngine.Transfer

variable {α : Type*}

/-! ### Deterministic transfer -/

/-- **Lemma K.** An η-minimiser of `g` is a (2ε + η)-minimiser of any `f` within ε of `g` on `K`. -/
theorem nearMin_of_close {K : Set α} {f g : α → ℝ} {ε η : ℝ} (h : ∀ c ∈ K, |g c - f c| ≤ ε) {x y : α} (hx : x ∈ K)
    (hy : y ∈ K) (hxy : g x ≤ g y + η) : f x ≤ f y + 2 * ε + η := by
  have h1 := abs_le.1 (h x hx)
  have h2 := abs_le.1 (h y hy)
  linarith

/-- **Transfer regret.** Constants `x` tuned to within η on the width-n loss `Ln` over `K` lose at most
    2εn + 2εN + η against any `y ∈ K` on the width-N loss `LN`, both losses within εn, εN of a common `f` on `K`.
    Nothing is asked of `K` or `f`: no compactness, no unique optimum (so a gauge orbit of optima is covered). -/
theorem transfer_regret {K : Set α} {Ln LN f : α → ℝ} {εn εN η : ℝ} (hn : ∀ c ∈ K, |Ln c - f c| ≤ εn)
    (hN : ∀ c ∈ K, |LN c - f c| ≤ εN) {x : α} (hx : x ∈ K) (hmin : ∀ y ∈ K, Ln x ≤ Ln y + η) {y : α} (hy : y ∈ K) :
    LN x ≤ LN y + 2 * εn + 2 * εN + η := by
  have h0 := nearMin_of_close hn hx hy (hmin y hy)
  have h1 := abs_le.1 (hN x hx)
  have h2 := abs_le.1 (hN y hy)
  linarith

/-! ### Convergence of the tuned constants -/

section Limit

variable {ι : Type*} {l : Filter ι} {K : Set α} {f : α → ℝ} {L : ι → α → ℝ} {ε η : ι → ℝ} {c : ι → α}

/-- A cluster point `x` of near-minimisers of losses converging uniformly on `K` to `f`, lower semicontinuous there,
    has f x ≤ f y for every y ∈ K (`x ∈ K` when `K` is closed). -/
theorem isMinOn_of_mapClusterPt [TopologicalSpace α] {x : α} (hf : LowerSemicontinuousWithinAt f K x)
    (hε : Tendsto ε l (𝓝 0)) (hη : Tendsto η l (𝓝 0)) (hL : ∀ᶠ n in l, ∀ a ∈ K, |L n a - f a| ≤ ε n)
    (hc : ∀ᶠ n in l, c n ∈ K) (hmin : ∀ᶠ n in l, ∀ y ∈ K, L n (c n) ≤ L n y + η n) (hx : MapClusterPt x l c) :
    IsMinOn f K x := by
  refine isMinOn_iff.2 fun y hy => ?_
  by_contra hlt
  obtain ⟨a, hya, hax⟩ := exists_between (not_le.1 hlt)
  have ht : Tendsto (fun n => f y + 2 * ε n + η n) l (𝓝 (f y)) := by
    simpa using ((hε.const_mul 2).const_add (f y)).add hη
  have hev : ∀ᶠ n in l, f (c n) < a := by
    filter_upwards [ht.eventually (gt_mem_nhds hya), hL, hc, hmin] with n h1 h2 h3 h4
    exact (nearMin_of_close h2 h3 hy (h4 y hy)).trans_lt h1
  obtain ⟨t, ht, hts⟩ := mem_nhdsWithin_iff_exists_mem_nhds_inter.1 (hf a hax)
  obtain ⟨n, hn, hlt', hK⟩ := ((hx.frequently ht).and_eventually (hev.and hc)).exists
  exact lt_asymm hlt' (hts ⟨hn, hK⟩)

variable [PseudoMetricSpace α]

/-- On a compact `K` the near-minimisers approach the set of minimisers of the limit loss (nonempty when `l` is
    nontrivial: the proof's cluster point lies in it, so the distance is not one to ∅). -/
theorem tendsto_infDist_argmin (hK : IsCompact K) (hf : LowerSemicontinuousOn f K) (hε : Tendsto ε l (𝓝 0))
    (hη : Tendsto η l (𝓝 0)) (hL : ∀ᶠ n in l, ∀ a ∈ K, |L n a - f a| ≤ ε n) (hc : ∀ᶠ n in l, c n ∈ K)
    (hmin : ∀ᶠ n in l, ∀ y ∈ K, L n (c n) ≤ L n y + η n) :
    Tendsto (fun n => Metric.infDist (c n) {x | x ∈ K ∧ IsMinOn f K x}) l (𝓝 0) := by
  rw [Metric.tendsto_nhds]
  intro δ hδ
  by_contra hne
  set S : Set ι := {n | ¬dist (Metric.infDist (c n) {x | x ∈ K ∧ IsMinOn f K x}) 0 < δ}
  have hNe : (l ⊓ 𝓟 S).NeBot := frequently_mem_iff_neBot.1 (not_eventually.1 hne)
  have hle : map c (l ⊓ 𝓟 S) ≤ 𝓟 K := le_principal_iff.2 (mem_map.2 (hc.filter_mono inf_le_left))
  obtain ⟨x, hxK, hx⟩ := hK hle
  have hxm : IsMinOn f K x := isMinOn_of_mapClusterPt (hf x hxK) (hε.mono_left inf_le_left)
    (hη.mono_left inf_le_left) (hL.filter_mono inf_le_left) (hc.filter_mono inf_le_left)
    (hmin.filter_mono inf_le_left) hx
  have hcont : ∀ᶠ y in 𝓝 x, Metric.infDist y {x | x ∈ K ∧ IsMinOn f K x} < δ := by
    have h0 : Metric.infDist x {x | x ∈ K ∧ IsMinOn f K x} < δ := by
      rwa [Metric.infDist_zero_of_mem (show x ∈ {x | x ∈ K ∧ IsMinOn f K x} from ⟨hxK, hxm⟩)]
    exact (Metric.continuous_infDist_pt {x | x ∈ K ∧ IsMinOn f K x}).continuousAt.eventually_lt continuousAt_const h0
  obtain ⟨n, hn, hnS⟩ := ((MapClusterPt.frequently hx hcont).and_eventually
    (mem_inf_of_right (mem_principal_self S))).exists
  refine hnS ?_
  rwa [Real.dist_eq, sub_zero, abs_of_nonneg Metric.infDist_nonneg]

/-- With a unique minimiser of the limit loss on a compact `K`, the tuned constants converge to it. -/
theorem tendsto_of_unique_min (hK : IsCompact K) (hf : LowerSemicontinuousOn f K) (hε : Tendsto ε l (𝓝 0))
    (hη : Tendsto η l (𝓝 0)) (hL : ∀ᶠ n in l, ∀ a ∈ K, |L n a - f a| ≤ ε n) (hc : ∀ᶠ n in l, c n ∈ K)
    (hmin : ∀ᶠ n in l, ∀ y ∈ K, L n (c n) ≤ L n y + η n) {x : α} (hxK : x ∈ K) (hx : IsMinOn f K x)
    (huniq : ∀ y ∈ K, IsMinOn f K y → y = x) : Tendsto c l (𝓝 x) := by
  have h := tendsto_infDist_argmin hK hf hε hη hL hc hmin
  rw [show {y | y ∈ K ∧ IsMinOn f K y} = {x} from
    eq_singleton_iff_unique_mem.2 ⟨⟨hxK, hx⟩, fun y hy => huniq y hy.1 hy.2⟩] at h
  simp only [Metric.infDist_singleton] at h
  exact tendsto_iff_dist_tendsto_zero.2 h

end Limit

/-! ### Growth: a rate for the tuned constants -/

section Growth

variable [PseudoMetricSpace α] {K M : Set α} {f g : α → ℝ} {ψ : ℝ → ℝ} {ε η fs : ℝ} {x xs : α}

/-- Where the limit loss exceeds its optimal value by at least `ψ` of the distance to its set `M` of optima (a point,
    or a gauge orbit of optima), an η-minimiser `x` of a loss within ε of it has ψ(infDist x M) ≤ 2ε + η. -/
theorem psi_infDist_le_of_growth (hg : ∀ c ∈ K, |g c - f c| ≤ ε) (hxs : xs ∈ K) (hfs : f xs = fs) (hx : x ∈ K)
    (hgrow : ψ (Metric.infDist x M) ≤ f x - fs) (hmin : g x ≤ g xs + η) : ψ (Metric.infDist x M) ≤ 2 * ε + η := by
  have h0 := nearMin_of_close hg hx hxs hmin
  linarith

/-- For `ψ` strictly increasing on [0, ∞), `x` lies within `r` of `M` whenever 2ε + η ≤ ψ r (r = ψ⁻¹(2ε + η)). -/
theorem infDist_le_of_growth (hψ : StrictMonoOn ψ (Ici 0)) (hg : ∀ c ∈ K, |g c - f c| ≤ ε) (hxs : xs ∈ K)
    (hfs : f xs = fs) (hx : x ∈ K) (hgrow : ψ (Metric.infDist x M) ≤ f x - fs) (hmin : g x ≤ g xs + η) {r : ℝ}
    (hr0 : 0 ≤ r) (hr : 2 * ε + η ≤ ψ r) : Metric.infDist x M ≤ r :=
  (hψ.le_iff_le Metric.infDist_nonneg hr0).1 ((psi_infDist_le_of_growth hg hxs hfs hx hgrow hmin).trans hr)

/-- Along losses whose gap and tuning slack vanish, the tuned constants approach `M`; no compactness, and no rate of
    `ψ` beyond ψ 0 = 0 and strict monotonicity. -/
theorem tendsto_infDist_of_growth {ι : Type*} {l : Filter ι} {L : ι → α → ℝ} {ε η : ι → ℝ} {c : ι → α}
    (hψ : StrictMonoOn ψ (Ici 0)) (hψ0 : ψ 0 = 0) (hε : Tendsto ε l (𝓝 0)) (hη : Tendsto η l (𝓝 0))
    (hL : ∀ᶠ n in l, ∀ a ∈ K, |L n a - f a| ≤ ε n) (hxs : xs ∈ K) (hfs : f xs = fs) (hc : ∀ᶠ n in l, c n ∈ K)
    (hgrow : ∀ a ∈ K, ψ (Metric.infDist a M) ≤ f a - fs) (hmin : ∀ᶠ n in l, L n (c n) ≤ L n xs + η n) :
    Tendsto (fun n => Metric.infDist (c n) M) l (𝓝 0) := by
  have hlim : Tendsto (fun n => 2 * ε n + η n) l (𝓝 0) := by
    simpa using (hε.const_mul 2).add hη
  rw [Metric.tendsto_nhds]
  intro r hr
  have hpos : 0 < ψ r := hψ0 ▸ hψ self_mem_Ici hr.le hr
  filter_upwards [hlim.eventually (gt_mem_nhds hpos), hL, hc, hmin] with n h1 h2 h3 h4
  rw [Real.dist_eq, sub_zero, abs_of_nonneg Metric.infDist_nonneg]
  exact (hψ.lt_iff_lt Metric.infDist_nonneg hr.le).1
    ((psi_infDist_le_of_growth h2 hxs hfs h3 (hgrow _ h3) h4).trans_lt h1)

/-- The growth hypothesis holds with a set of optima that is not a point: max(|c| - 1, 0) on [-2, 2] has it with
    ψ = id, and both -1 and 1 are optima. -/
theorem growth_plateau :
    (∀ c ∈ Icc (-2 : ℝ) 2, Metric.infDist c {x | x ∈ Icc (-2 : ℝ) 2 ∧ IsMinOn (fun c => max (|c| - 1) 0) (Icc (-2) 2) x}
        ≤ max (|c| - 1) 0 - max (|(1 : ℝ)| - 1) 0) ∧
      (-1 : ℝ) ∈ {x | x ∈ Icc (-2 : ℝ) 2 ∧ IsMinOn (fun c => max (|c| - 1) 0) (Icc (-2) 2) x} ∧
      (1 : ℝ) ∈ {x | x ∈ Icc (-2 : ℝ) 2 ∧ IsMinOn (fun c => max (|c| - 1) 0) (Icc (-2) 2) x} := by
  have hmem : ∀ c : ℝ, c ∈ Icc (-2 : ℝ) 2 → |c| ≤ 1 →
      c ∈ {x | x ∈ Icc (-2 : ℝ) 2 ∧ IsMinOn (fun c => max (|c| - 1) 0) (Icc (-2) 2) x} := fun c hc h =>
    ⟨hc, fun c' _ => show max (|c| - 1) 0 ≤ max (|c'| - 1) 0 from
      (max_eq_right (by linarith)).le.trans (le_max_right _ _)⟩
  have hm1 := hmem (-1) (by constructor <;> norm_num) (by norm_num)
  have h1 := hmem 1 (by constructor <;> norm_num) (by norm_num)
  refine ⟨fun c hc => ?_, hm1, h1⟩
  rw [show max (|(1 : ℝ)| - 1) 0 = 0 by norm_num, sub_zero]
  by_cases h : |c| ≤ 1
  · rw [Metric.infDist_zero_of_mem (hmem c hc h)]
    exact le_max_right _ _
  · rcases le_total 0 c with h0 | h0
    · refine (Metric.infDist_le_dist_of_mem h1).trans ((le_of_eq ?_).trans (le_max_left _ _))
      rw [abs_of_nonneg h0] at h ⊢
      rw [Real.dist_eq, abs_of_nonneg (by linarith)]
    · refine (Metric.infDist_le_dist_of_mem hm1).trans ((le_of_eq ?_).trans (le_max_left _ _))
      rw [abs_of_nonpos h0] at h ⊢
      rw [Real.dist_eq, abs_of_nonpos (by linarith)]
      ring

end Growth

/-- Quadratic growth, ψ r = (m/2) r²: an η-minimiser `x` lies within √(2(2ε + η)/m) of `M`. -/
theorem infDist_le_of_quadratic_growth [PseudoMetricSpace α] {K M : Set α} {f g : α → ℝ} {ε η m fs : ℝ} (hm : 0 < m)
    {x xs : α} (hg : ∀ c ∈ K, |g c - f c| ≤ ε) (hxs : xs ∈ K) (hfs : f xs = fs) (hx : x ∈ K)
    (hgrow : m / 2 * Metric.infDist x M ^ 2 ≤ f x - fs) (hmin : g x ≤ g xs + η) :
    Metric.infDist x M ≤ Real.sqrt (2 * (2 * ε + η) / m) := by
  have hψ : StrictMonoOn (fun r : ℝ => m / 2 * r ^ 2) (Ici 0) := fun a ha b _ hab =>
    mul_lt_mul_of_pos_left (pow_lt_pow_left₀ hab ha two_ne_zero) (half_pos hm)
  have h0 : m / 2 * Metric.infDist x M ^ 2 ≤ 2 * ε + η :=
    psi_infDist_le_of_growth (ψ := fun r => m / 2 * r ^ 2) hg hxs hfs hx hgrow hmin
  have hnn : 0 ≤ 2 * (2 * ε + η) / m :=
    div_nonneg (by linarith [mul_nonneg (half_pos hm).le (sq_nonneg (Metric.infDist x M))]) hm.le
  refine infDist_le_of_growth hψ hg hxs hfs hx hgrow hmin (Real.sqrt_nonneg _) (le_of_eq ?_)
  show 2 * ε + η = m / 2 * Real.sqrt (2 * (2 * ε + η) / m) ^ 2
  rw [Real.sq_sqrt hnn]
  field_simp

/-- An exact minimiser lies within 2√(ε/m). -/
theorem infDist_le_two_sqrt [PseudoMetricSpace α] {K M : Set α} {f g : α → ℝ} {ε m fs : ℝ}
    (hm : 0 < m) {x xs : α} (hg : ∀ c ∈ K, |g c - f c| ≤ ε) (hxs : xs ∈ K) (hfs : f xs = fs) (hx : x ∈ K)
    (hgrow : m / 2 * Metric.infDist x M ^ 2 ≤ f x - fs) (hmin : g x ≤ g xs) :
    Metric.infDist x M ≤ 2 * Real.sqrt (ε / m) := by
  have h := infDist_le_of_quadratic_growth hm hg hxs hfs hx hgrow (η := 0) (by simpa using hmin)
  rwa [show 2 * (2 * ε + 0) / m = 2 ^ 2 * (ε / m) by ring, Real.sqrt_mul (by positivity),
    Real.sqrt_sq zero_le_two] at h

/-- The bound 2√(ε/m) is attained (M = {0}): on ℝ, f = (m/2)x² and a continuous `g` within ε of it with a minimiser
    at 2√(ε/m). -/
theorem infDist_le_two_sqrt_tight {m ε : ℝ} (hm : 0 < m) (hε : 0 ≤ ε) :
    ∃ (f g : ℝ → ℝ) (x : ℝ), Continuous g ∧ (∀ c, |g c - f c| ≤ ε) ∧
      (∀ c, m / 2 * Metric.infDist c {0} ^ 2 ≤ f c - f 0) ∧ (∀ y, g x ≤ g y) ∧
      Metric.infDist x {0} = 2 * Real.sqrt (ε / m) := by
  have hs : Real.sqrt (ε / m) ^ 2 = ε / m := Real.sq_sqrt (div_nonneg hε hm.le)
  have hx0 : m / 2 * (2 * Real.sqrt (ε / m)) ^ 2 = 2 * ε := by
    rw [mul_pow, hs]
    field_simp
  refine ⟨fun c => m / 2 * c ^ 2, fun c => max ε (m / 2 * c ^ 2 - ε), 2 * Real.sqrt (ε / m),
    continuous_const.max (by fun_prop), fun c => ?_, fun c => ?_, fun y => ?_, ?_⟩
  · have hc : 0 ≤ m / 2 * c ^ 2 := by positivity
    dsimp only
    rw [abs_le]
    rcases max_cases ε (m / 2 * c ^ 2 - ε) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> constructor <;> linarith
  · simp [Metric.infDist_singleton]
  · dsimp only
    rw [hx0, show 2 * ε - ε = ε by ring, max_self]
    exact le_max_left _ _
  · rw [Metric.infDist_singleton, Real.dist_eq, sub_zero, abs_of_nonneg (by positivity)]

/-! ### Exponents: coefficient = c_q n^(e_q) -/

section Exponent

variable {Q : Type*}

/-- The coefficients at width `n`: base constant exp(x_q) (`x` the log-constants) times n^(e_q). -/
def coeff (e x : Q → ℝ) (n : ℕ) (q : Q) : ℝ := Real.exp (x q) * (n : ℝ) ^ e q

/-- The width-n loss `L n`, a function of the coefficients, read at exponents `e` as a function of the
    log-constants. -/
def lossAt (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (n : ℕ) (x : Q → ℝ) : ℝ := L n (coeff e x n)

/-- An exponent error δ is a shift of the log-constants by δ log n. -/
theorem coeff_add (e δ x : Q → ℝ) {n : ℕ} (hn : 0 < n) : coeff (e + δ) x n = coeff e (x + Real.log n • δ) n := by
  funext q
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  simp only [coeff, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [Real.rpow_add hn', Real.exp_add, Real.rpow_def_of_pos hn' (δ q)]
  ring

/-- **Identity (I).** L_n^(e+δ)(x) = L_n^e(x + δ log n). -/
theorem lossAt_add (L : ℕ → (Q → ℝ) → ℝ) (e δ x : Q → ℝ) {n : ℕ} (hn : 0 < n) :
    lossAt L (e + δ) n x = lossAt L e n (x + Real.log n • δ) := by
  rw [lossAt, lossAt, coeff_add e δ x hn]

/-- With exponent error δ the optima over `S` are those of the right exponents over the shifted set, each moved by
    exactly -δ log n. -/
theorem isMinOn_shift (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ) {n : ℕ} (hn : 0 < n) (S : Set (Q → ℝ)) (x : Q → ℝ) :
    IsMinOn (lossAt L (e + δ) n) S x ↔
      IsMinOn (lossAt L e n) ((fun y => y + Real.log n • δ) '' S) (x + Real.log n • δ) := by
  simp only [isMinOn_iff, forall_mem_image, lossAt_add L e δ _ hn]

/-- The same for η-minimisers over all log-constants. -/
theorem nearMin_shift (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ) {n : ℕ} (hn : 0 < n) (η : ℝ) (x : Q → ℝ) :
    (∀ z, lossAt L (e + δ) n x ≤ lossAt L (e + δ) n z + η) ↔
      ∀ z, lossAt L e n (x + Real.log n • δ) ≤ lossAt L e n z + η := by
  simp only [lossAt_add L e δ _ hn]
  refine ⟨fun h z => ?_, fun h z => h _⟩
  simpa using h (z - Real.log n • δ)

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Read through a linear map `π` (the identity, or a quotient by gauge directions): if the unconstrained
    η-minimisers at exponents `e` stay in a bounded set, then at exponents `e + δ` with `π δ ≠ 0` they leave every
    bounded set (η = 0: the exact optima, if any exist). -/
theorem eventually_not_mem_of_exponent_error (π : (Q → ℝ) →ₗ[ℝ] F) (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ)
    (hδ : π δ ≠ 0) (η : ℝ) {B₀ : Set F} (hB₀ : Bornology.IsBounded B₀)
    (h : ∀ᶠ n in atTop, ∀ y, (∀ z, lossAt L e n y ≤ lossAt L e n z + η) → π y ∈ B₀) {B : Set F}
    (hB : Bornology.IsBounded B) :
    ∀ᶠ n in atTop, ∀ x, (∀ z, lossAt L (e + δ) n x ≤ lossAt L (e + δ) n z + η) → π x ∉ B := by
  obtain ⟨R₀, hR₀⟩ := isBounded_iff_forall_norm_le.1 hB₀
  obtain ⟨R, hR⟩ := isBounded_iff_forall_norm_le.1 hB
  have hδ' : 0 < ‖π δ‖ := norm_pos_iff.2 hδ
  have hlog := (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop).eventually_gt_atTop ((R + R₀) / ‖π δ‖)
  filter_upwards [h, hlog, eventually_gt_atTop 0] with n hn hlog hpos x hx hxB
  have h1 := hR₀ _ (hn _ ((nearMin_shift L e δ hpos η x).1 hx))
  have h2 := hR _ hxB
  rw [map_add, map_smul] at h1
  have h3 : ‖Real.log n • π δ‖ ≤ ‖π x + Real.log n • π δ‖ + ‖π x‖ := by
    simpa using norm_sub_le (π x + Real.log n • π δ) (π x)
  have hlog0 : 0 ≤ Real.log n := Real.log_natCast_nonneg n
  rw [norm_smul, Real.norm_of_nonneg hlog0] at h3
  rw [Function.comp_apply, div_lt_iff₀ hδ'] at hlog
  linarith

/-- **At most one exponent vector (modulo the directions `π` kills) has convergent optima.** If at exponents `e` the
    exact unconstrained optimum is unique as `π` reads it, and optima at `e` and at `e'` both converge under `π`,
    then `π e' = π e`. Symmetric in the two: it does not say which vector that is. -/
theorem exponent_unique (π : (Q → ℝ) →ₗ[ℝ] F) (L : ℕ → (Q → ℝ) → ℝ) (e e' : Q → ℝ) {x x' : ℕ → Q → ℝ} {a a' : F}
    (huniq : ∀ᶠ n in atTop, ∀ y y', IsMinOn (lossAt L e n) univ y → IsMinOn (lossAt L e n) univ y' → π y = π y')
    (hx : ∀ᶠ n in atTop, IsMinOn (lossAt L e n) univ (x n))
    (hx' : ∀ᶠ n in atTop, IsMinOn (lossAt L e' n) univ (x' n))
    (ha : Tendsto (fun n => π (x n)) atTop (𝓝 a)) (ha' : Tendsto (fun n => π (x' n)) atTop (𝓝 a')) :
    π e' = π e := by
  by_contra hne
  have hδ : 0 < ‖π (e' - e)‖ := norm_pos_iff.2 (by rwa [map_sub, sub_ne_zero])
  have hlog := (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop).eventually_gt_atTop
    ((‖a - a'‖ + 1) / ‖π (e' - e)‖)
  have hlim := (ha.sub ha').norm.eventually (gt_mem_nhds (lt_add_one ‖a - a'‖))
  obtain ⟨n, hu, hn, hn', hlog, hlim, hpos⟩ :=
    (huniq.and (hx.and (hx'.and (hlog.and (hlim.and (eventually_gt_atTop 0)))))).exists
  rw [← add_sub_cancel e e'] at hn'
  have hy := (isMinOn_shift L e (e' - e) hpos univ (x' n)).1 hn'
  rw [image_univ_of_surjective (add_right_surjective _)] at hy
  have h1 := hu _ _ hn hy
  rw [map_add, map_smul] at h1
  have h2 : ‖π (x n) - π (x' n)‖ = Real.log n * ‖π (e' - e)‖ := by
    rw [h1, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (Real.log_natCast_nonneg n)]
  rw [Function.comp_apply, div_lt_iff₀ hδ] at hlog
  linarith

end Exponent

/-! ### Tuning on a finite grid -/

/-- **Grid transfer.** Each grid point's width-n loss `Lhat c` converging to `Linf c` in the rate calculus, the
    probability that a grid point tuned at width `n` to within η (`w`, any selection rule) is γ-suboptimal on the grid
    for the limit loss lies in the rate class, for every γ > η. -/
theorem grid_transfer {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} (hI : Rate.RateClosed I) {Ω : ι → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {C : Type*} (grid : Finset C) {Lhat : C → ∀ n, Ω n → ℝ}
    {Linf : C → ℝ} (h : ∀ c ∈ grid, Rate.CvI I μ (Lhat c) (Linf c)) {γ η : ℝ} (hηγ : η < γ) {w : ∀ n, Ω n → C}
    (hw : ∀ n ω, w n ω ∈ grid) (hmin : ∀ n ω, ∀ c ∈ grid, Lhat (w n ω) n ω ≤ Lhat c n ω + η) :
    I fun n => μ n {ω | ∃ c ∈ grid, Linf c + γ ≤ Linf (w n ω)} := by
  refine hI.subset (fun n ω hω => ?_) (hI.biUnion grid fun c hc => h c hc ((γ - η) / 2) (by linarith))
  obtain ⟨c, hc, hcγ⟩ := hω
  by_contra hne
  simp only [mem_iUnion, mem_ofPred_eq, not_exists, not_le] at hne
  have h1 := abs_lt.1 (hne c hc)
  have h2 := abs_lt.1 (hne _ (hw n ω))
  have h3 := hmin n ω c hc
  linarith

/-- **Grid transfer between two widths.** Under the same convergence there is a family `a` in the rate class with:
    for any coupling `P` of the width-n and width-N draws, the grid point tuned at width `n` is γ-suboptimal on the
    grid for the width-N loss with probability at most a n + a N. -/
theorem grid_transfer_width {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} (hI : Rate.RateClosed I) {Ω : ι → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {C : Type*} (grid : Finset C) {Lhat : C → ∀ n, Ω n → ℝ}
    {Linf : C → ℝ} (h : ∀ c ∈ grid, Rate.CvI I μ (Lhat c) (Linf c)) {γ η : ℝ} (hηγ : η < γ) {w : ∀ n, Ω n → C}
    (hw : ∀ n ω, w n ω ∈ grid) (hmin : ∀ n ω, ∀ c ∈ grid, Lhat (w n ω) n ω ≤ Lhat c n ω + η) :
    ∃ a : ι → ℝ≥0∞, I a ∧ ∀ (n N : ι) (P : Measure (Ω n × Ω N)), P.map Prod.fst = μ n → P.map Prod.snd = μ N →
      P {q | ∃ c ∈ grid, Lhat c N q.2 + γ ≤ Lhat (w n q.1) N q.2} ≤ a n + a N := by
  refine ⟨fun n => μ n (⋃ c ∈ grid, {ω | (γ - η) / 4 ≤ |Lhat c n ω - Linf c|}),
    hI.biUnion grid fun c hc => h c hc ((γ - η) / 4) (by linarith), fun n N P hn hN => ?_⟩
  show _ ≤ μ n _ + μ N _
  rw [← hn, ← hN]
  refine le_trans (measure_mono fun q hq => ?_) ((measure_union_le _ _).trans (add_le_add
    (Measure.le_map_apply measurable_fst.aemeasurable _) (Measure.le_map_apply measurable_snd.aemeasurable _)))
  obtain ⟨c, hc, hcγ⟩ := hq
  by_contra hne
  simp only [mem_union, mem_preimage, mem_iUnion, mem_ofPred_eq, not_or, not_exists, not_le] at hne
  have h1 := abs_lt.1 (hne.1 c hc)
  have h2 := abs_lt.1 (hne.1 _ (hw n q.1))
  have h3 := abs_lt.1 (hne.2 c hc)
  have h4 := abs_lt.1 (hne.2 _ (hw n q.1))
  have h5 := hmin n q.1 c hc
  linarith

end TensorEngine.Transfer
