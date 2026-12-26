import TensorEngine.Proofs.RouteFlips.Crossing
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.PostFilter.CoordShift

/-!
# The top-`k` margin law at a fresh Gaussian read
For `N` iid `N(0, S²)` scores the cutoff gap `G` (k-th minus (k+1)-th largest) has the exact law
`P(G < S h) = Σ_A ∫_{cone A} (1 - exp(-h M_A - h² D / 2))`, `M_A = ⟨d_A, z⟩`, `d_A = 1_A - (k/N) 1`,
`D = k (1 - k/N)` (a Cameron–Martin shift of each top-set cone), hence `h m - h² V ≤ P(G < S h) ≤ h m + h² D / 2`
with `m = E M` the expected top-`k` sum: gap exponent `β = 1` at scale `τ = S / m`. A step of oscillation below
`S h` flips the selection with probability at most `h m + h² D / 2` and replaces in expectation at most
`(h m + h² k (1 - 1/N) / 2) / k` of it.
-/

open MeasureTheory ProbabilityTheory Finset

noncomputable section
namespace TensorEngine.RouteFlips.Gaussian
open TensorEngine.Programs

variable {N k : ℕ}

/-- The candidate top sets: the `k`-subsets. -/
def cells (N k : ℕ) := (univ : Finset (Fin N)).powersetCard k

lemma in_cells {A : Finset (Fin N)} : A ∈ cells N k ↔ A.card = k := by
  simp [cells, Finset.mem_powersetCard]

/-- The closed cone where `A` is a (weak) top-`k` set. -/
def cone (A : Finset (Fin N)) : Set (Fin N → ℝ) :=
  {z | ∀ i ∈ A, ∀ j ∉ A, z j ≤ z i}

lemma cone_meas (A : Finset (Fin N)) : MeasurableSet (cone A) := by
  have e : cone A = ⋂ i ∈ A, ⋂ j ∈ Aᶜ, {z : Fin N → ℝ | z j ≤ z i} := by
    ext z
    simp [cone]
  rw [e]
  exact Finset.measurableSet_biInter A fun i _ =>
    Finset.measurableSet_biInter Aᶜ fun j _ =>
      measurableSet_le (measurable_pi_apply j) (measurable_pi_apply i)

/-- `axis i = e_i - 1/N`; `dir A = 1_A - (|A|/N) 1` widens every cross gap of `A` by one. -/
def axis (i : Fin N) (j : Fin N) : ℝ := (if i = j then 1 else 0) - 1 / (N : ℝ)
def dir (A : Finset (Fin N)) (j : Fin N) : ℝ := ∑ i ∈ A, axis i j
def proj (d z : Fin N → ℝ) : ℝ := ∑ i, d i * z i
def energy (d : Fin N → ℝ) : ℝ := ∑ i, d i ^ 2

lemma dir_apply (A : Finset (Fin N)) (j : Fin N) :
    dir A j = (if j ∈ A then 1 else 0) - A.card / (N : ℝ) := by
  simp [dir, axis, sum_sub_distrib, div_eq_mul_inv]

lemma proj_mem (d : Fin N → ℝ) : MemLp (proj d) 2 (stdPi N) := by
  unfold proj
  exact memLp_finsetSum _ fun j _ => (memLp_coord j).const_mul (d j)

lemma card_split (A : Finset (Fin N)) : (Aᶜ).card + A.card = N := by
  simp [Finset.card_compl_add_card]

lemma proj_dir (A : Finset (Fin N)) (z : Fin N → ℝ) :
    proj (dir A) z = (∑ i ∈ A, z i) - A.card / (N : ℝ) * ∑ i, z i := by
  simp only [proj, dir_apply, sub_mul, ite_mul, one_mul, zero_mul, sum_sub_distrib,
    sum_ite_mem, univ_inter, ← Finset.mul_sum]

lemma proj_cross (A : Finset (Fin N)) (z : Fin N → ℝ) (hN : 0 < N) :
    (N : ℝ) * proj (dir A) z = ∑ i ∈ A, ∑ j ∈ Aᶜ, (z i - z j) := by
  have hn : (0 : ℝ) < N := by exact_mod_cast hN
  have hc : ((Aᶜ).card : ℝ) + A.card = N := by exact_mod_cast card_split A
  have hs := Finset.sum_compl_add_sum A z
  rw [proj_dir]
  simp only [sum_sub_distrib, sum_const, nsmul_eq_mul, ← Finset.mul_sum]
  rw [← hs, show ((Aᶜ).card : ℝ) = N - (A.card : ℝ) by linarith]
  field_simp
  ring

lemma proj_nonneg (A : Finset (Fin N)) (z : Fin N → ℝ)
    (hz : z ∈ cone A) (hN : 0 < N) : 0 ≤ proj (dir A) z := by
  have h : 0 ≤ (N : ℝ) * proj (dir A) z := by
    rw [proj_cross A z hN]
    exact sum_nonneg fun i hi => sum_nonneg fun j hj =>
      sub_nonneg.mpr (hz i hi j (mem_compl.mp hj))
  exact nonneg_of_mul_nonneg_right h (by positivity : (0 : ℝ) < N)

lemma distinct_ae (N : ℕ) : ∀ᵐ z ∂stdPi N, Function.Injective z := by
  have h : ∀ᵐ z ∂stdPi N, ∀ i j, i ≠ j → z i ≠ z j := by
    refine ae_all_iff.2 fun i => ae_all_iff.2 fun j => ?_
    by_cases hij : i = j
    · exact ae_of_all _ fun z hne => (hne hij).elim
    have hnull : stdPi N {z | z i = z j} = 0 := by
      refine GenX.NonSmooth.stdPi_null_of_sections i
        (measurableSet_eq_fun (measurable_pi_apply i) (measurable_pi_apply j)) ?_
      intro z
      have hin : {x : ℝ | Function.update z i x ∈ {y | y i = y j}} = {z j} := by
        ext x
        simp [Function.update_of_ne (Ne.symm hij)]
      rw [hin, Real.volume_singleton]
    have hn : ∀ᵐ z ∂stdPi N, z i ≠ z j := ae_iff.mpr (by simpa using hnull)
    filter_upwards [hn] with z hz _ using hz
  filter_upwards [h] with z hz i j he using by
    by_contra hn
    exact hz i j hn he

lemma cone_unique (A : Finset (Fin N)) (z : Fin N → ℝ) (ha : A ∈ cells N k)
    (hz : Function.Injective z) (hc : z ∈ cone A) : sel N k z = A := by
  apply routeSel_exp_eq_of_strictTopK
  exact ⟨in_cells.mp ha, fun i hi j hj =>
    (hc i hi j hj).lt_of_ne fun e => hj ((hz e).symm ▸ hi)⟩

/-- The shift `z - h d`. -/
def move (d : Fin N → ℝ) (h : ℝ) (z : Fin N → ℝ) : Fin N → ℝ :=
  fun j => z j + (-h) * d j

lemma move_meas (d : Fin N → ℝ) (h : ℝ) : Measurable (move d h) := by
  unfold move
  fun_prop

lemma moved_int (A : Finset (Fin N)) (d : Fin N → ℝ) (h : ℝ) :
    Integrable (fun z => (cone A).indicator (fun _ => (1 : ℝ)) (move d h z))
      (stdPi N) := by
  have e : (fun z => (cone A).indicator (fun _ => (1 : ℝ)) (move d h z)) =
      (move d h ⁻¹' cone A).indicator (fun _ => (1 : ℝ)) := by
    funext z
    by_cases hmem : move d h z ∈ cone A <;> simp [hmem]
  rw [e]
  exact (integrable_const _).indicator (move_meas d h (cone_meas A))

/-- Cone mass lost by the shift: `1` on `cone A` minus `1` after the shift. -/
def lost (A : Finset (Fin N)) (d : Fin N → ℝ) (h : ℝ) (z : Fin N → ℝ) : ℝ :=
  (cone A).indicator (fun _ => (1 : ℝ)) z -
    (cone A).indicator (fun _ => (1 : ℝ)) (move d h z)

/-- The Cameron–Martin density of the shift `-h d`. -/
def tilt (d : Fin N → ℝ) (h : ℝ) (z : Fin N → ℝ) :=
  Real.exp (-h * proj d z - (-h)^2 * energy d / 2)

lemma lost_int (A : Finset (Fin N)) (d : Fin N → ℝ) (h : ℝ) :
    Integrable (lost A d h) (stdPi N) := by
  exact ((integrable_const (1 : ℝ)).indicator (cone_meas A)).sub (moved_int A d h)

lemma tilt_int (d : Fin N → ℝ) (h : ℝ) : Integrable (tilt d h) (stdPi N) := by
  have he : (∫ z, tilt d h z ∂stdPi N) = 1 := by
    have p := AdamSde.integral_shift d (-h) (G := fun _ => (1 : ℝ)) measurable_const
    simpa [tilt, proj, energy, stdPi] using p.symm
  by_contra hn
  exact one_ne_zero (he.symm.trans (integral_undef hn))

lemma lost_eq (A : Finset (Fin N)) (d : Fin N → ℝ) (h : ℝ) :
    (∫ z, lost A d h z ∂stdPi N) =
      ∫ z in cone A, 1 - tilt d h z ∂stdPi N := by
  let g := (cone A).indicator (fun _ => (1 : ℝ))
  have hi : Integrable g (stdPi N) := (integrable_const _).indicator (cone_meas A)
  have hi' : Integrable (fun z => g (move d h z)) (stdPi N) := moved_int A d h
  have he : (∫ z, g (move d h z) ∂stdPi N) =
      ∫ z, g z * tilt d h z ∂stdPi N :=
    AdamSde.integral_shift d (-h) (G := g) (measurable_const.indicator (cone_meas A))
  have hmul : (fun z => g z * tilt d h z) = (cone A).indicator (tilt d h) := by
    funext z
    by_cases hz : z ∈ cone A <;> simp [g, hz]
  change (∫ z, g z - g (move d h z) ∂stdPi N) = _
  rw [integral_sub hi hi', he, hmul]
  unfold g
  rw [integral_indicator (cone_meas A), integral_indicator (cone_meas A),
    integral_sub (integrable_const _) (tilt_int d h).integrableOn]

/-- Per-cone moments: `E[⟨d, z⟩; cone A]`, `E[⟨d_A, z⟩²; cone A]` and `E[|d|² / 2; cone A]`. -/
def first (A : Finset (Fin N)) (d : Fin N → ℝ) :=
  ∫ z in cone A, proj d z ∂stdPi N
def second (A : Finset (Fin N)) :=
  ∫ z in cone A, proj (dir A) z ^ 2 ∂stdPi N
def cost (A : Finset (Fin N)) (d : Fin N → ℝ) :=
  ∫ _z in cone A, energy d / 2 ∂stdPi N

lemma loss_upper (A : Finset (Fin N)) (d : Fin N → ℝ) (h : ℝ) :
    (∫ z, lost A d h z ∂stdPi N) ≤ h * first A d + h^2 * cost A d := by
  have hi : Integrable (proj d) ((stdPi N).restrict (cone A)) :=
    ((proj_mem d).integrable (by norm_num)).integrableOn
  have hc : Integrable (fun _ => energy d / 2) ((stdPi N).restrict (cone A)) :=
    integrable_const _
  rw [lost_eq, first, cost, ← integral_const_mul, ← integral_const_mul,
    ← integral_add (hi.const_mul h) (hc.const_mul (h^2))]
  refine integral_mono ((integrable_const (1 : ℝ)).sub (tilt_int d h).integrableOn)
    ((hi.const_mul h).add (hc.const_mul (h^2))) ?_
  intro z
  simp only [tilt]
  linarith [Real.add_one_le_exp (-h * proj d z - (-h)^2 * energy d / 2)]

lemma exp_lower (x b : ℝ) (hx : 0 ≤ x) (hb : 0 ≤ b) :
    x - x^2 ≤ 1 - Real.exp (-x - b) := by
  have h1 := Real.add_one_le_exp x
  have h2 : Real.exp (-x - b) ≤ (x + 1)⁻¹ := by
    refine (Real.exp_le_exp.mpr (sub_le_self (-x) hb)).trans ?_
    rw [Real.exp_neg]
    simpa only [one_div] using one_div_le_one_div_of_le (by linarith) h1
  have h3 : (x + 1)⁻¹ ≤ 1 - (x - x^2) := by
    rw [inv_eq_one_div, div_le_iff₀ (by linarith : 0 < x + 1)]
    nlinarith [pow_nonneg hx 3]
  linarith

lemma loss_lower (A : Finset (Fin N)) {h : ℝ} (hh : 0 ≤ h) (hn : 0 < N) :
    h * first A (dir A) - h^2 * second A ≤
      ∫ z, lost A (dir A) h z ∂stdPi N := by
  have hp := proj_mem (dir A)
  have hi : Integrable (proj (dir A)) ((stdPi N).restrict (cone A)) :=
    (hp.integrable (by norm_num)).integrableOn
  have hi2 : Integrable (fun z => proj (dir A) z ^ 2) ((stdPi N).restrict (cone A)) :=
    hp.integrable_sq.integrableOn
  rw [lost_eq, first, second, ← integral_const_mul, ← integral_const_mul,
    ← integral_sub (hi.const_mul h) (hi2.const_mul (h^2))]
  refine integral_mono_ae ((hi.const_mul h).sub (hi2.const_mul (h^2)))
    ((integrable_const (1 : ℝ)).sub (tilt_int (dir A) h).integrableOn) ?_
  filter_upwards [ae_restrict_mem (cone_meas A)] with z hz
  have hd : 0 ≤ energy (dir A) := sum_nonneg fun _ _ => sq_nonneg _
  simpa only [Pi.sub_apply, tilt, neg_mul, mul_pow] using
    exp_lower (h * proj (dir A) z) ((-h)^2 * energy (dir A) / 2)
      (mul_nonneg hh (proj_nonneg A z hz hn)) (by positivity)

/-- `m = E M`, `V = E M²`, `D / 2` and `k (1 - 1/N) / 2` (`costs`), and `cdf N k h = P(G < h)` (`gaussian_gap`). -/
def slope (N k : ℕ) := ∑ A ∈ cells N k, first A (dir A)
def curvature (N k : ℕ) := ∑ A ∈ cells N k, second A
def gapCost (N k : ℕ) := ∑ A ∈ cells N k, cost A (dir A)
def swapCost (N k : ℕ) := ∑ A ∈ cells N k, ∑ i ∈ A, cost A (axis i)
def cdf (N k : ℕ) (h : ℝ) :=
  ∑ A ∈ cells N k, ∫ z in cone A, 1 - tilt (dir A) h z ∂stdPi N

lemma energy_dir (A : Finset (Fin N)) (hn : 0 < N) :
    energy (dir A) = (A.card : ℝ) * (1 - A.card / (N : ℝ)) := by
  have hnr : (0 : ℝ) < N := by exact_mod_cast hn
  have hc : ((Aᶜ).card : ℝ) + A.card = N := by exact_mod_cast card_split A
  have e : energy (dir A) = proj (dir A) (dir A) := by simp [energy, proj, sq]
  rw [e]
  apply mul_left_cancel₀ hnr.ne'
  rw [proj_cross A _ hn]
  have ht (i : Fin N) (hi : i ∈ A) :
      (∑ j ∈ Aᶜ, (dir A i - dir A j)) = ((Aᶜ).card : ℝ) := by
    calc
      _ = ∑ _j ∈ Aᶜ, (1 : ℝ) := sum_congr rfl fun j hj => by
        simp only [dir_apply, ite_eq_left hi, ite_eq_right (mem_compl.mp hj)]
        ring
      _ = _ := by simp
  rw [sum_congr rfl ht, sum_const, nsmul_eq_mul,
    show ((Aᶜ).card : ℝ) = N - (A.card : ℝ) by linarith]
  field_simp

lemma cone_partition (hkN : k ≤ N) (c : ℝ) :
    (∑ A ∈ cells N k, ∫ _z in cone A, c ∂stdPi N) = c := by
  let g := fun A : Finset (Fin N) => (cone A).indicator (fun _ => c)
  have hi (A : Finset (Fin N)) : Integrable (g A) (stdPi N) :=
    (integrable_const _).indicator (cone_meas A)
  have he : (fun z => ∑ A ∈ cells N k, g A z) =ᵐ[stdPi N] fun _ => c := by
    filter_upwards [distinct_ae N] with z hz
    have ha : TopK k (sel N k z) z := routeSel_exp_topK z k hkN
    rw [sum_eq_single_of_mem (sel N k z) (in_cells.mpr ha.1)]
    · exact Set.indicator_of_mem (show z ∈ cone (sel N k z) from ha.2) _
    · intro A hA hne
      have hc : z ∉ cone A := fun t => hne (cone_unique A z hA hz t).symm
      exact Set.indicator_of_notMem hc _
  calc
    _ = ∑ A ∈ cells N k, ∫ z, g A z ∂stdPi N :=
      sum_congr rfl fun A _ => (integral_indicator (cone_meas A)).symm
    _ = ∫ z, ∑ A ∈ cells N k, g A z ∂stdPi N :=
      (integral_finsetSum _ (fun A _ => hi A)).symm
    _ = ∫ _z, c ∂stdPi N := integral_congr_ae he
    _ = c := by simp

/-- The quadratic coefficients: `D / 2 = k (1 - k/N) / 2` for the gap, `k (1 - 1/N) / 2` for the swap count. -/
theorem costs (hkN : k ≤ N) (hn : 0 < N) :
    gapCost N k = k * (1 - k / (N : ℝ)) / 2 ∧
    swapCost N k = k * (1 - 1 / (N : ℝ)) / 2 := by
  have he (i : Fin N) : energy (axis i) = 1 - 1 / (N : ℝ) := by
    have h : dir {i} = axis i := by
      funext j
      simp [dir]
    simpa [h] using energy_dir {i} hn
  unfold gapCost swapCost
  constructor
  · refine (sum_congr rfl ?_).trans (cone_partition hkN (k * (1 - k / (N : ℝ)) / 2))
    intro A ha
    rw [cost, energy_dir A hn, in_cells.mp ha]
  · refine (sum_congr rfl ?_).trans (cone_partition hkN (k * (1 - 1 / (N : ℝ)) / 2))
    intro A ha
    simp only [cost, he, sum_const, nsmul_eq_mul, in_cells.mp ha]
    rw [← integral_const_mul]
    congr 1
    funext z
    ring

/-- The two-sided bracket `h m - h² V ≤ P(G < h) ≤ h m + h² D / 2`. -/
theorem cdf_bounds (hk : 0 < k) (hkN : k < N) {h : ℝ} (hh : 0 ≤ h) :
    h * slope N k - h^2 * curvature N k ≤ cdf N k h ∧
    cdf N k h ≤ h * slope N k + h^2 * gapCost N k := by
  unfold cdf slope curvature gapCost
  simp only [← lost_eq, Finset.mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact ⟨sum_le_sum fun A _ => loss_lower A hh (hk.trans hkN),
    sum_le_sum fun A _ => loss_upper A _ h⟩

/-- `m > 0` for `0 < k < N`: the linear term is nondegenerate. -/
theorem slope_pos (hk : 0 < k) (hkN : k < N) : 0 < slope N k := by
  have hn := hk.trans hkN
  have hi (A : Finset (Fin N)) : Integrable ((cone A).indicator (proj (dir A))) (stdPi N) :=
    ((proj_mem _).integrable (by norm_num)).indicator (cone_meas A)
  let f := fun z => ∑ A ∈ cells N k, (cone A).indicator (proj (dir A)) z
  have hfi : Integrable f (stdPi N) := integrable_finsetSum _ fun A _ => hi A
  have hfn : ∀ z, 0 ≤ f z := fun z => sum_nonneg fun A _ =>
    Set.indicator_nonneg (fun t ht => proj_nonneg A t ht hn) z
  have hfe : slope N k = ∫ z, f z ∂stdPi N := by
    unfold f slope first
    rw [integral_finsetSum _ (fun A _ => hi A)]
    exact sum_congr rfl fun A _ => (integral_indicator (cone_meas A)).symm
  rw [hfe]
  refine lt_of_le_of_ne (integral_nonneg hfn) ?_
  intro he
  have hf0 := (integral_eq_zero_iff_of_nonneg hfn hfi).mp he.symm
  obtain ⟨z, hz, hz0⟩ := ((distinct_ae N).and hf0).exists
  let A := sel N k z
  have ha : TopK k A z := routeSel_exp_topK z k hkN.le
  have hap : A.Nonempty := card_pos.mp (ha.1.symm ▸ hk)
  have hbp : (Aᶜ).Nonempty := by
    rw [← card_pos]
    have hcard := card_split A
    rw [ha.1] at hcard
    omega
  have hpos : 0 < (N : ℝ) * proj (dir A) z := by
    rw [proj_cross A z hn]
    refine sum_pos (fun i hi => sum_pos (fun j hj => sub_pos.mpr ?_) hbp) hap
    have hnj := mem_compl.mp hj
    exact (ha.2 i hi j hnj).lt_of_ne fun e => hnj ((hz e).symm ▸ hi)
  have hle : (cone A).indicator (proj (dir A)) z ≤ f z :=
    single_le_sum (f := fun B => (cone B).indicator (proj (dir B)) z)
      (fun B _ => Set.indicator_nonneg (fun t ht => proj_nonneg B t ht hn) z)
      (in_cells.mpr ha.1)
  rw [Set.indicator_of_mem (show z ∈ cone A from ha.2), hz0] at hle
  exact hpos.not_ge (mul_nonpos_of_nonneg_of_nonpos (by positivity) hle)

/-- The cutoff-gap event `G < h` of the executed selection. -/
def small (N k : ℕ) (h : ℝ) : Set (Fin N → ℝ) :=
  {z | CutoffSmallGap (sel N k z) z h}

lemma in_move (A : Finset (Fin N)) (z : Fin N → ℝ) (h : ℝ) :
    move (dir A) h z ∈ cone A ↔ ¬ CutoffSmallGap A z h := by
  simp only [cone, Set.mem_ofPred_eq, CutoffSmallGap]
  push Not
  constructor
  · intro f i hi j hj
    have t := f i hi j hj
    simp only [move, dir_apply, ite_eq_left hi, ite_eq_right hj] at t
    nlinarith
  · intro f i hi j hj
    simp only [move, dir_apply, ite_eq_left hi, ite_eq_right hj]
    nlinarith [f i hi j hj]

lemma small_meas (hkN : k ≤ N) {h : ℝ} (hh : 0 < h) : MeasurableSet (small N k h) := by
  have e : (small N k h)ᶜ =
      ⋃ A ∈ cells N k, move (dir A) h ⁻¹' cone A := by
    ext z
    simp only [small, Set.mem_compl_iff, Set.mem_ofPred_eq, Set.mem_iUnion,
      Set.mem_preimage, in_move]
    constructor
    · exact fun hz => ⟨_, in_cells.mpr (routeSel_exp_topK z k hkN).1, hz⟩
    · rintro ⟨A, ha, hA⟩
      have hs : StrictTopK k A z := by
        refine ⟨in_cells.mp ha, fun i hi j hj => ?_⟩
        have hn : ¬ z i - z j < h := fun hl => hA ⟨i, hi, j, hj, hl⟩
        linarith
      rw [show sel N k z = A from routeSel_exp_eq_of_strictTopK _ _ _ hs]
      exact hA
  have hm : MeasurableSet (small N k h)ᶜ := by
    rw [e]
    exact Finset.measurableSet_biUnion (cells N k) fun A _ =>
      move_meas (dir A) h (cone_meas A)
  simpa using hm.compl

/-- The exact law of the cutoff gap of `N` iid standard normals. -/
theorem gaussian_gap (hkN : k ≤ N) {h : ℝ} (hh : 0 < h) :
    (stdPi N (small N k h)).toReal = cdf N k h := by
  have he : (small N k h).indicator (fun _ => (1 : ℝ)) =ᵐ[stdPi N]
      fun z => ∑ A ∈ cells N k, lost A (dir A) h z := by
    filter_upwards [distinct_ae N] with z hz
    have ha : TopK k (sel N k z) z := routeSel_exp_topK z k hkN
    rw [sum_eq_single_of_mem (sel N k z) (in_cells.mpr ha.1)]
    · have hc : z ∈ cone (sel N k z) := ha.2
      by_cases hs : CutoffSmallGap (sel N k z) z h
      · have hm : move (dir (sel N k z)) h z ∉ cone (sel N k z) := by
          rw [in_move]
          exact not_not.mpr hs
        simp [lost, hc, hm, small, hs]
      · have hm := (in_move (sel N k z) z h).mpr hs
        simp [lost, hc, hm, small, hs]
    · intro A hA hne
      have hc : z ∉ cone A := fun t => hne (cone_unique A z hA hz t).symm
      have hm : move (dir A) h z ∉ cone A := by
        intro hm
        apply hc
        intro i hi j hj
        have hn : ¬ z i - z j < h :=
          fun ht => (in_move A z h).mp hm ⟨i, hi, j, hj, ht⟩
        linarith
      simp [lost, hc, hm]
  change (stdPi N).real (small N k h) = _
  calc
    _ = ∫ z, (small N k h).indicator (fun _ => (1 : ℝ)) z ∂stdPi N :=
      (integral_indicator_one (small_meas hkN hh)).symm
    _ = ∫ z, ∑ A ∈ cells N k, lost A (dir A) h z ∂stdPi N := integral_congr_ae he
    _ = ∑ A ∈ cells N k, ∫ z, lost A (dir A) h z ∂stdPi N :=
      integral_finsetSum _ (fun A _ => lost_int A (dir A) h)
    _ = _ := sum_congr rfl fun A _ => lost_eq A _ h

/-- Scores of standard deviation `S`. -/
def scale (S : ℝ) (z : Fin N → ℝ) : Fin N → ℝ := fun i => S * z i

lemma scale_meas (S : ℝ) : Measurable (scale (N := N) S) := by
  unfold scale
  fun_prop

lemma scale_small (hkN : k ≤ N) {S h : ℝ} (hS : 0 < S) (hh : 0 < h)
    (z : Fin N → ℝ) :
    CutoffSmallGap (sel N k (scale S z)) (scale S z) (S*h) ↔ z ∈ small N k h := by
  have ht (t : Fin N → ℝ) (g : ℝ) (hg : 0 < g) :
      ¬ CutoffSmallGap (sel N k t) t g → StrictTopK k (sel N k t) t := by
    intro hn
    refine ⟨(routeSel_exp_topK t k hkN).1, fun i hi j hj => ?_⟩
    have hn' : ¬ t i - t j < g := fun hl => hn ⟨i, hi, j, hj, hl⟩
    linarith
  apply not_iff_not.mp
  constructor
  · intro hn
    have hs := ht (scale S z) (S*h) (mul_pos hS hh) hn
    have hA : sel N k z = sel N k (scale S z) :=
      routeSel_exp_eq_of_strictTopK _ _ _ ⟨hs.1, fun i hi j hj =>
        (mul_lt_mul_iff_right₀ hS).mp (hs.2 i hi j hj)⟩
    change ¬ CutoffSmallGap (sel N k z) z h
    rw [hA]
    rintro ⟨i, hi, j, hj, hl⟩
    exact hn ⟨i, hi, j, hj, by simpa [scale, mul_sub] using mul_lt_mul_of_pos_left hl hS⟩
  · intro hn
    have hs := ht z h hh hn
    have hA : sel N k (scale S z) = sel N k z :=
      routeSel_exp_eq_of_strictTopK _ _ _ ⟨hs.1, fun i hi j hj =>
        mul_lt_mul_of_pos_left (hs.2 i hi j hj) hS⟩
    rw [hA]
    rintro ⟨i, hi, j, hj, hl⟩
    apply hn
    refine ⟨i, hi, j, hj, ?_⟩
    exact (mul_lt_mul_iff_right₀ hS).mp (by simpa [scale, mul_sub] using hl)

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- `s` is a fresh read: `N` iid `N(0, S²)` scores. -/
def Fresh (μ : Measure Ω) (s : Ω → Fin N → ℝ) (S : ℝ) : Prop :=
  Measurable s ∧ μ.map s = (stdPi N).map (scale S)

/-- A fresh read is a probability space: its pushforward is the Gaussian law. -/
lemma Fresh.prob {s : Ω → Fin N → ℝ} {S : ℝ} (hs : Fresh μ s S) : IsProbabilityMeasure μ := by
  have h := congrArg (fun ν : Measure (Fin N → ℝ) => ν Set.univ) hs.2
  simp only [Measure.map_apply hs.1 MeasurableSet.univ,
    Measure.map_apply (scale_meas S) MeasurableSet.univ, Set.preimage_univ, measure_univ] at h
  exact ⟨h⟩

/-- The exact gap law at a fresh read: `P(G < S h) = cdf N k h`. -/
theorem fresh_gap {s : Ω → Fin N → ℝ} {S h : ℝ} (hs : Fresh μ s S)
    (hkN : k ≤ N) (hS : 0 < S) (hh : 0 < h) :
    (μ {ω | CutoffSmallGap (sel N k (s ω)) (s ω) (S*h)}).toReal = cdf N k h := by
  change (μ (s ⁻¹' small N k (S*h))).toReal = _
  have hm := small_meas hkN (mul_pos hS hh)
  have he : scale S ⁻¹' small N k (S*h) = small N k h := by
    ext z
    exact scale_small hkN hS hh z
  rw [← Measure.map_apply hs.1 hm, hs.2, Measure.map_apply (scale_meas S) hm, he,
    gaussian_gap hkN hh]

/-- A positive radius on which the bracket gives `β = 1` with constants `1/2` and `3/2`. -/
def radius (N k : ℕ) :=
  slope N k ^ 2 / (2 * (1 + |curvature N k| + |gapCost N k|))

/-- The margin law with exponent `β = 1` at scale `τ = S / m`: `x/2 ≤ P(G < τ x) ≤ 3x/2` for `0 < x ≤ radius`. -/
theorem fresh_margin_one {s : Ω → Fin N → ℝ} {S : ℝ} (hs : Fresh μ s S)
    (hk : 0 < k) (hkN : k < N) (hS : 0 < S) :
    0 < radius N k ∧ ∀ x : ℝ, 0 < x → x ≤ radius N k →
    let p := (μ {ω | CutoffSmallGap (sel N k (s ω)) (s ω) (S / slope N k * x)}).toReal
    x / 2 ≤ p ∧ p ≤ 3 * x / 2 := by
  have hm := slope_pos hk hkN
  constructor
  · unfold radius
    positivity
  intro x hx hx0
  dsimp only
  rw [show S / slope N k * x = S * (x / slope N k) by ring,
    fresh_gap hs hkN.le hS (div_pos hx hm)]
  unfold radius at hx0
  have hwin := (le_div_iff₀ (by positivity :
    0 < 2 * (1 + |curvature N k| + |gapCost N k|))).mp hx0
  have err (a : ℝ) (ha : a ≤ 1 + |curvature N k| + |gapCost N k|) :
      (x / slope N k)^2 * a ≤ x/2 := by
    have h1 : 2*x*a ≤ slope N k ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left ha hx.le]
    field_simp
    nlinarith [mul_le_mul_of_nonneg_left h1 hx.le]
  obtain ⟨hl, hu⟩ := cdf_bounds hk hkN (div_pos hx hm).le
  rw [div_mul_cancel₀ x hm.ne'] at hl hu
  constructor
  · linarith [err (curvature N k) (by linarith [le_abs_self (curvature N k), abs_nonneg (gapCost N k)])]
  · linarith [err (gapCost N k) (by linarith [le_abs_self (gapCost N k), abs_nonneg (curvature N k)])]

/-- The executed router read `Ops.linear σ W x` with iid standard normal rows is fresh at `S = σ ‖x‖`. -/
theorem linear_fresh {n : ℕ} (σ : ℝ) (x : Fin n → ℝ) :
    Fresh (Measure.pi fun _ : Fin N => stdPi n) (fun W => Ops.linear σ W x)
      (σ * Real.sqrt (∑ j, x j ^ 2)) := by
  let f (w : Fin n → ℝ) := ∑ j, w j * x j
  have hf : Measurable f := by
    unfold f
    fun_prop
  have he : (fun W : Fin N → Fin n → ℝ => Ops.linear σ W x) =
      scale σ ∘ (fun W i => f (W i)) := by
    funext W i
    simp [Ops.linear_apply, scale, f, mul_comm]
  have hw : Measurable (fun (W : Fin N → Fin n → ℝ) i => f (W i)) :=
    measurable_pi_iff.mpr fun i => hf.comp (measurable_pi_apply i)
  rw [he]
  refine ⟨(scale_meas _).comp hw, ?_⟩
  rw [← Measure.map_map (scale_meas (N := N) σ) hw, Measure.pi_map_pi
    (f := fun _ : Fin N => f) (fun _ => hf.aemeasurable)]
  have hrow : (stdPi n).map f = gaussianReal 0 (∑ j, x j ^ 2).toNNReal :=
    Stab.map_sum_gaussian x
  simp_rw [hrow]
  rw [PostFilter.pi_gaussian_eq_map, Real.coe_toNNReal _ (by positivity)]
  change ((stdPi N).map (scale (Real.sqrt (∑ j, x j ^ 2)))).map (scale σ) = _
  rw [Measure.map_map (scale_meas (N := N) σ) (scale_meas _)]
  congr 1
  funext z i
  simp [scale, mul_assoc]

/-- The number of selected members a step replaces. -/
def excess (s u : Ω → Fin N → ℝ) (k : ℕ) (ω : Ω) : ℝ :=
  ((sel N k (s ω) \ sel N k (s ω + u ω)).card : ℝ)

/-- The step's oscillation reaches `r`. -/
def tail (u : Ω → Fin N → ℝ) (r : ℝ) := {ω | ∃ i j, r ≤ u ω j - u ω i}

lemma entrant {A B : Finset (Fin N)} (ha : A.card = k) (hb : B.card = k)
    (hne : B ≠ A) : ∃ j ∈ B, j ∉ A := by
  by_contra hn
  push Not at hn
  exact hne (eq_of_subset_of_card_le hn (by rw [ha, hb]))

/-- Any flip: `P(flip) ≤ h m + h² D / 2 + P(oscillation ≥ S h)` (ties after the step allowed). -/
theorem fresh_flip {s : Ω → Fin N → ℝ} (u : Ω → Fin N → ℝ) {S h : ℝ}
    (hs : Fresh μ s S) (hk : 0 < k) (hkN : k < N) (hS : 0 < S) (hh : 0 < h) :
    μ.real {ω | sel N k (s ω + u ω) ≠ sel N k (s ω)} ≤
      h * slope N k + h^2 * gapCost N k + μ.real (tail u (S*h)) := by
  have := hs.prob
  let E := {ω | CutoffSmallGap (sel N k (s ω)) (s ω) (S*h)}
  have he : μ.real E ≤ h * slope N k + h^2 * gapCost N k :=
    (fresh_gap hs hkN.le hS hh).le.trans (cdf_bounds hk hkN hh.le).2
  refine le_trans (measureReal_mono ?_) ((measureReal_union_le E (tail u (S*h))).trans
    (add_le_add he le_rfl))
  intro ω hω
  have ha := routeSel_exp_topK (s ω) k hkN.le
  have hb := routeSel_exp_topK (s ω + u ω) k hkN.le
  obtain ⟨j, hj, hj'⟩ := entrant ha.1 hb.1 hω
  obtain ⟨i, hi, hi'⟩ := entrant hb.1 ha.1 (Ne.symm hω)
  by_cases ht : S*h ≤ u ω j - u ω i
  · exact Or.inr ⟨i, j, ht⟩
  have hji := hb.2 j hj i hi'
  simp only [Pi.add_apply] at hji
  exact Or.inl ⟨i, hi, j, hj', by linarith⟩

/-- Any flip under a step of sup norm at most `r < S h / 2`: `P(flip) ≤ h m + h² D / 2`. -/
theorem fresh_flip_sup {s : Ω → Fin N → ℝ} (u : Ω → Fin N → ℝ) {S h r : ℝ}
    (hs : Fresh μ s S) (hk : 0 < k) (hkN : k < N) (hS : 0 < S) (hh : 0 < h)
    (hu : ∀ ω e, |u ω e| ≤ r) (hr : 2 * r < S * h) :
    μ.real {ω | sel N k (s ω + u ω) ≠ sel N k (s ω)} ≤ h * slope N k + h^2 * gapCost N k := by
  have ht : tail u (S*h) = ∅ := Set.eq_empty_of_forall_notMem fun ω ⟨i, j, hij⟩ => by
    linarith [oscillation_le_two_mul_maxAbs (u ω) r (hu ω) i j]
  simpa [ht] using fresh_flip u hs hk hkN hS hh

/-- The swap budget: cone mass lost when one selected score drops by `r`. -/
def budget (k : ℕ) (r : ℝ) (z : Fin N → ℝ) :=
  ∑ A ∈ cells N k, ∑ i ∈ A, lost A (axis i) r z

lemma budget_meas (N k : ℕ) (r : ℝ) : Measurable (budget (N := N) k r) := by
  refine Finset.measurable_sum _ fun A _ => Finset.measurable_sum _ fun i _ => ?_
  have h : Measurable ((cone A).indicator (fun _ => (1 : ℝ))) :=
    measurable_const.indicator (cone_meas A)
  exact h.sub (h.comp (move_meas (axis i) r))

lemma budget_int (N k : ℕ) (h : ℝ) : Integrable (budget (N := N) k h) (stdPi N) :=
  integrable_finsetSum _ fun A _ => integrable_finsetSum _ fun _ _ => lost_int A _ _

lemma lost_nonneg {A : Finset (Fin N)} {i : Fin N} (hi : i ∈ A) (z : Fin N → ℝ)
    {r : ℝ} (hr : 0 ≤ r) : 0 ≤ lost A (axis i) r z := by
  by_cases hm : move (axis i) r z ∈ cone A
  · have hc : z ∈ cone A := by
      intro a ha j hj
      have h := hm a ha j hj
      have hij : i ≠ j := fun e => hj (e ▸ hi)
      simp only [move, axis, ite_eq_right hij] at h
      split_ifs at h <;> nlinarith
    simp [lost, hm, hc]
  · rw [lost, Set.indicator_of_notMem hm, sub_zero]
    exact Set.indicator_nonneg (fun _ _ => zero_le_one) _

/-- A step of oscillation below `r` replaces at most `budget` members. -/
lemma count_le (s u : Fin N → ℝ) {r : ℝ} (hr : 0 ≤ r) (hkN : k ≤ N)
    (hu : ∀ i j, u j - u i < r) :
    ((sel N k s \ sel N k (s + u)).card : ℝ) ≤ budget k r s := by
  let A := sel N k s
  let B := sel N k (s + u)
  have ha : TopK k A s := routeSel_exp_topK _ _ hkN
  have hb : TopK k B (s + u) := routeSel_exp_topK _ _ hkN
  have hp : ∀ i ∈ A \ B, lost A (axis i) r s = 1 := by
    intro i hi
    obtain ⟨hia, hib⟩ := mem_sdiff.mp hi
    obtain ⟨j, hj, hj'⟩ := entrant ha.1 hb.1 (fun e => hib (e.symm ▸ hia))
    have hn : move (axis i) r s ∉ cone A := by
      intro hm
      have h := hm i hia j hj'
      have hji := hb.2 j hj i hib
      have hij : i ≠ j := fun e => hj' (e ▸ hia)
      simp [move, axis, hij] at h
      simp only [Pi.add_apply] at hji
      nlinarith [hu i j]
    simp [lost, hn, show s ∈ cone A from ha.2]
  calc
    ((A \ B).card : ℝ) = ∑ i ∈ A \ B, lost A (axis i) r s := by
      rw [sum_congr rfl hp]
      simp
    _ ≤ ∑ i ∈ A, lost A (axis i) r s :=
      sum_le_sum_of_subset_of_nonneg sdiff_subset (fun _ hi _ => lost_nonneg hi s hr)
    _ ≤ budget k r s := single_le_sum
      (f := fun C => ∑ i ∈ C, lost C (axis i) r s)
      (fun C _ => sum_nonneg fun _ hi => lost_nonneg hi s hr) (in_cells.mpr ha.1)

lemma budget_scale (k : ℕ) {S : ℝ} (hS : 0 < S) (h : ℝ) (z : Fin N → ℝ) :
    budget k (S*h) (scale S z) = budget k h z := by
  refine sum_congr rfl fun A _ => sum_congr rfl fun i _ => ?_
  have eq (t : Fin N → ℝ) : (cone A).indicator (fun _ => (1 : ℝ)) (scale S t) =
      (cone A).indicator (fun _ => (1 : ℝ)) t := by
    have hm : scale S t ∈ cone A ↔ t ∈ cone A := by
      simp only [cone, Set.mem_ofPred_eq, scale, mul_le_mul_iff_right₀ hS]
    by_cases ht : t ∈ cone A <;> simp [Set.indicator, hm, ht]
  have em : move (axis i) (S*h) (scale S z) = scale S (move (axis i) h z) := by
    funext j
    simp only [move, scale]
    ring
  rw [lost, lost, em, eq, eq]

lemma first_dir (A : Finset (Fin N)) : first A (dir A) = ∑ i ∈ A, first A (axis i) := by
  have he : proj (dir A) = fun z => ∑ i ∈ A, proj (axis i) z := by
    funext z
    simp only [proj, dir, Finset.sum_mul]
    exact sum_comm
  unfold first
  rw [he, integral_finsetSum _ (fun i _ =>
    ((proj_mem (axis i)).integrable (by norm_num)).integrableOn)]

lemma budget_le (N k : ℕ) (h : ℝ) :
    (∫ z, budget k h z ∂stdPi N) ≤ h * slope N k + h^2 * swapCost N k := by
  unfold budget slope swapCost
  rw [integral_finsetSum _ (fun A _ => integrable_finsetSum _ fun i _ => lost_int A _ _),
    Finset.mul_sum, Finset.mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun A _ => ?_
  rw [integral_finsetSum _ (fun i _ => lost_int A _ _), first_dir, Finset.mul_sum,
    Finset.mul_sum, ← sum_add_distrib]
  exact sum_le_sum fun i _ => loss_upper A _ h

/-- The replaced share: `E[L / k] ≤ (h m + h² k (1 - 1/N) / 2) / k + P(oscillation ≥ S h)` for any step. -/
theorem fresh_share_le {s : Ω → Fin N → ℝ}
    (u : Ω → Fin N → ℝ) {S h : ℝ} (hs : Fresh μ s S) (hk : 0 < k) (hkN : k ≤ N)
    (hS : 0 < S) (hh : 0 < h) :
    (∫ ω, excess s u k ω / (k : ℝ) ∂μ) ≤
      (h * slope N k + h^2 * swapCost N k) / (k : ℝ) + μ.real (tail u (S*h)) := by
  have := hs.prob
  have hkr : (0 : ℝ) < k := by exact_mod_cast hk
  have hm := scale_meas (N := N) S
  have hb : AEStronglyMeasurable (budget k (S*h)) (μ.map s) :=
    (budget_meas N k (S*h)).aestronglyMeasurable
  have hi : Integrable (fun ω => budget k (S*h) (s ω)) μ := by
    apply (integrable_map_measure hb hs.1.aemeasurable).mp
    rw [hs.2]
    apply (integrable_map_measure (budget_meas N k (S*h)).aestronglyMeasurable
      hm.aemeasurable).mpr
    simpa only [Function.comp_def, budget_scale k hS] using budget_int N k h
  have hB : (∫ ω, budget k (S*h) (s ω) ∂μ) ≤ h * slope N k + h^2 * swapCost N k := by
    rw [← integral_map hs.1.aemeasurable hb, hs.2, integral_map hm.aemeasurable
      (budget_meas N k (S*h)).aestronglyMeasurable]
    simp_rw [budget_scale k hS]
    exact budget_le N k h
  have hB0 : 0 ≤ ∫ ω, budget k (S*h) (s ω) ∂μ := integral_nonneg fun ω =>
    sum_nonneg fun A _ => sum_nonneg fun _ hi => lost_nonneg hi _ (mul_pos hS hh).le
  let T := toMeasurable μ (tail u (S*h))
  have hT : Integrable (T.indicator fun _ => (k : ℝ)) μ :=
    (integrable_const _).indicator (measurableSet_toMeasurable μ _)
  have hpt (ω : Ω) : excess s u k ω ≤ budget k (S*h) (s ω) + T.indicator (fun _ => (k : ℝ)) ω := by
    by_cases ht : ω ∈ tail u (S*h)
    · have hsub : excess s u k ω ≤ k := by
        unfold excess
        exact_mod_cast (card_le_card sdiff_subset).trans (routeSel_exp_topK (s ω) k hkN).1.le
      rw [Set.indicator_of_mem (subset_toMeasurable μ _ ht)]
      linarith [show 0 ≤ budget k (S*h) (s ω) from
        sum_nonneg fun A _ => sum_nonneg fun _ hi => lost_nonneg hi _ (mul_pos hS hh).le]
    · have hu : ∀ i j, u ω j - u ω i < S*h := fun i j => not_le.mp fun hl => ht ⟨i, j, hl⟩
      exact (count_le _ _ (mul_pos hS hh).le hkN hu).trans
        (le_add_of_nonneg_right (Set.indicator_nonneg (fun _ _ => hkr.le) _))
  have hTk : (∫ ω, T.indicator (fun _ => (k : ℝ)) ω ∂μ) = k * μ.real (tail u (S*h)) := by
    rw [integral_indicator_const _ (measurableSet_toMeasurable μ _), smul_eq_mul, mul_comm,
      measureReal_def, measureReal_def, measure_toMeasurable]
  rw [integral_div, div_le_iff₀ hkr, add_mul, div_mul_cancel₀ _ hkr.ne', mul_comm _ (k : ℝ)]
  by_cases hc : Integrable (excess s u k) μ
  · refine (integral_mono hc (hi.add hT) hpt).trans ?_
    simp only [Pi.add_apply]
    rw [integral_add hi hT, hTk]
    linarith
  · rw [integral_undef hc]
    have := measureReal_nonneg (μ := μ) (s := tail u (S*h))
    nlinarith

lemma ind_int (A : Finset (Fin N)) : Integrable ((cone A).indicator (proj (dir A))) (stdPi N) :=
  ((proj_mem _).integrable (by norm_num)).indicator (cone_meas A)

lemma coord_sum_int : Integrable (fun z : Fin N → ℝ => ∑ i, z i) (stdPi N) :=
  integrable_finsetSum _ fun i _ => (memLp_coord (A := Fin N) i).integrable one_le_two

lemma top_ae (hkN : k ≤ N) :
    (fun z => ∑ A ∈ cells N k, (cone A).indicator (proj (dir A)) z) =ᵐ[stdPi N]
      fun z => (∑ i ∈ sel N k z, z i) - k / (N : ℝ) * ∑ i, z i := by
  filter_upwards [distinct_ae N] with z hz
  have ha : TopK k (sel N k z) z := routeSel_exp_topK z k hkN
  rw [sum_eq_single_of_mem (sel N k z) (in_cells.mpr ha.1),
    Set.indicator_of_mem (show z ∈ cone (sel N k z) from ha.2), proj_dir, ha.1]
  intro A hA hne
  exact Set.indicator_of_notMem (fun t => hne (cone_unique A z hA hz t).symm) _

lemma topSum_int (hkN : k ≤ N) : Integrable (fun z => ∑ i ∈ sel N k z, z i) (stdPi N) :=
  (((integrable_finsetSum _ fun A _ => ind_int A).congr (top_ae hkN)).add
    (coord_sum_int.const_mul (k / (N : ℝ)))).congr (ae_of_all _ fun z => by simp)

/-- The slope is the expected top-`k` sum of `N` iid standard normals. -/
theorem slope_eq (hkN : k ≤ N) : slope N k = ∫ z, ∑ i ∈ sel N k z, z i ∂stdPi N := by
  have hzero : (∫ z, ∑ i, z i ∂stdPi N) = 0 := by
    rw [integral_finsetSum (μ := stdPi N) _ fun i _ => (memLp_coord (A := Fin N) i).integrable one_le_two]
    refine sum_eq_zero fun i _ => ?_
    rw [integral_stdPi_coord i (f := fun x => x) measurable_id, integral_id_gaussianReal]
  calc
    slope N k = ∫ z, ∑ A ∈ cells N k, (cone A).indicator (proj (dir A)) z ∂stdPi N := by
      unfold slope first
      rw [integral_finsetSum _ fun A _ => ind_int A]
      exact sum_congr rfl fun A _ => (integral_indicator (cone_meas A)).symm
    _ = _ := by
      rw [integral_congr_ae (top_ae hkN), integral_sub (topSum_int hkN) (coord_sum_int.const_mul _),
        integral_const_mul, hzero]
      ring

/-- The threshold bound on the slope: for every `t`, `m ≤ k t + N E (Z - t)⁺` (`= N φ(t)` at `P(Z > t) = k / N`). -/
theorem slope_le (hkN : k ≤ N) (t : ℝ) :
    slope N k ≤ k * t + N * ∫ x, max (x - t) 0 ∂gaussianReal 0 1 := by
  have hg : Integrable (fun x : ℝ => max (x - t) 0) (gaussianReal 0 1) :=
    (((memLp_id_gaussianReal (μ := 0) (v := 1) 1).integrable le_rfl).sub (integrable_const t)).pos_part
  have hm : Measurable (fun x : ℝ => max (x - t) 0) := by fun_prop
  have hc (i : Fin N) : Integrable (fun z : Fin N → ℝ => max (z i - t) 0) (stdPi N) := by
    have h := (integrable_map_measure (μ := stdPi N) hm.aestronglyMeasurable
      (measurable_pi_apply i).aemeasurable).mp
    exact h (by rw [show stdPi N = stdG (Fin N) from rfl, map_coord]; exact hg)
  have hsum : Integrable (fun z : Fin N → ℝ => ∑ i, max (z i - t) 0) (stdPi N) :=
    integrable_finsetSum _ fun i _ => hc i
  have hpt (z : Fin N → ℝ) : ∑ i ∈ sel N k z, z i ≤ k * t + ∑ i, max (z i - t) 0 := by
    have hcard := (routeSel_exp_topK z k hkN).1
    calc
      ∑ i ∈ sel N k z, z i = k * t + ∑ i ∈ sel N k z, (z i - t) := by
        rw [sum_sub_distrib, sum_const, hcard, nsmul_eq_mul]
        ring
      _ ≤ k * t + ∑ i ∈ sel N k z, max (z i - t) 0 := by
        gcongr with i
        exact le_max_left _ _
      _ ≤ k * t + ∑ i, max (z i - t) 0 :=
        add_le_add_right (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => le_max_right _ _) _
  rw [slope_eq hkN]
  refine (integral_mono (topSum_int hkN) ((integrable_const _).add hsum) hpt).trans ?_
  · simp only [Pi.add_apply]
    rw [integral_add (integrable_const _) hsum, integral_const, integral_finsetSum _ fun i _ => hc i]
    simp only [probReal_univ, smul_eq_mul, one_mul]
    rw [sum_congr rfl fun i _ => integral_stdPi_coord i hm]
    simp

/-- The margin law at a fresh Gaussian router read `Ops.linear σ W x` (`σ > 0`, `x ≠ 0`): scale `S = σ ‖x‖`. -/
theorem linear_margin {n : ℕ} {σ : ℝ} {x : Fin n → ℝ} (hσ : 0 < σ) (hx : x ≠ 0) (hk : 0 < k) (hkN : k < N) :
    let S := σ * Real.sqrt (∑ j, x j ^ 2)
    0 < radius N k ∧ ∀ y : ℝ, 0 < y → y ≤ radius N k →
    let p := (Measure.pi (fun _ : Fin N => stdPi n)
      {W | CutoffSmallGap (sel N k (Ops.linear σ W x)) (Ops.linear σ W x) (S / slope N k * y)}).toReal
    y / 2 ≤ p ∧ p ≤ 3 * y / 2 := by
  have hpos : 0 < ∑ j, x j ^ 2 := by
    obtain ⟨j, hj⟩ := Function.ne_iff.mp hx
    exact lt_of_lt_of_le (sq_pos_of_ne_zero hj) (single_le_sum (fun i _ => sq_nonneg (x i)) (mem_univ j))
  exact fresh_margin_one (linear_fresh σ x) hk hkN (mul_pos hσ (Real.sqrt_pos.mpr hpos))

end TensorEngine.RouteFlips.Gaussian
