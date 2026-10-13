/- Statistics that read moments, for programs whose matrix inputs do not read moments (the whole training dynamics
   of attention with frozen stream and readout is of this form). A statistic Fh of the JOINT flat vector (moments,
   block rows) is evaluated at the executed moments; if each moment converges in probability and Fh is
   pseudo-Lipschitz, the head average converges to the master theorem's expectation with the moments replaced by
   their limits (`block_master_stat`). No rank or nondegeneracy hypothesis (the program is moment free). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Blocks.Block

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

variable {D : ℕ}

/-- The rows of a block array as a flat vector (the argument of `blockFlat`). -/
def rowsFlat {K : ℕ} (r : Fin K → Fin D → ℝ) : Fin (K * D) → ℝ :=
  fun q => r (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2

/-- The joint flat vector of N moments and K block rows of D channels. -/
def joint {N K : ℕ} (ν : Fin N → ℝ) (r : Fin K → Fin D → ℝ) : Fin (N + K * D) → ℝ :=
  Fin.append ν (rowsFlat r)

lemma joint_castAdd {N K : ℕ} (ν : Fin N → ℝ) (r : Fin K → Fin D → ℝ) (i : Fin N) :
    joint ν r (Fin.castAdd _ i) = ν i := by
  simp [joint]

lemma joint_natAdd {N K : ℕ} (ν : Fin N → ℝ) (r : Fin K → Fin D → ℝ) (t : Fin K) (c : Fin D) :
    joint ν r (Fin.natAdd N (finProdFinEquiv (t, c))) = r t c := by
  simp [joint, rowsFlat]

lemma rowsFlat_unflat {K : ℕ} (v : Fin (K * D) → ℝ) :
    rowsFlat (fun (t : Fin K) (c : Fin D) => v (finProdFinEquiv (t, c))) = v := by
  funext q
  show v (finProdFinEquiv ((finProdFinEquiv.symm q).1, (finProdFinEquiv.symm q).2)) = v q
  rw [Prod.mk.eta, Equiv.apply_symm_apply]

lemma norm_append_le {a b : ℕ} (u : Fin a → ℝ) (v : Fin b → ℝ) : ‖Fin.append u v‖ ≤ ‖u‖ + ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [Fin.append_left, Real.norm_eq_abs]
    have := norm_le_pi_norm u j
    simp only [Real.norm_eq_abs] at this
    linarith [norm_nonneg v]
  · simp only [Fin.append_right, Real.norm_eq_abs]
    have := norm_le_pi_norm v j
    simp only [Real.norm_eq_abs] at this
    linarith [norm_nonneg u]

lemma norm_append_sub_le {a b : ℕ} (u u' : Fin a → ℝ) (v : Fin b → ℝ) :
    ‖Fin.append u v - Fin.append u' v‖ ≤ ‖u - u'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [Pi.sub_apply, Fin.append_left]
    exact norm_le_pi_norm (u - u') j
  · simp only [Pi.sub_apply, Fin.append_right, sub_self, norm_zero]
    exact norm_nonneg _

lemma norm_append_sub_right_le {a b : ℕ} (u : Fin a → ℝ) (v v' : Fin b → ℝ) :
    ‖Fin.append u v - Fin.append u v'‖ ≤ ‖v - v'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [Pi.sub_apply, Fin.append_left, sub_self, norm_zero]
    exact norm_nonneg _
  · simp only [Pi.sub_apply, Fin.append_right]
    exact norm_le_pi_norm (v - v') j

/-- Fixing the moments of a pseudo-Lipschitz statistic of the joint vector keeps it pseudo-Lipschitz in the rows. -/
lemma pl_fix_moments {N K : ℕ} {Fh : (Fin (N + K * D) → ℝ) → ℝ} (h : PLx Fh) (μ : Fin N → ℝ) :
    PLx (fun v : Fin (K * D) → ℝ => Fh (Fin.append μ v)) := by
  obtain ⟨L, p, hL⟩ := h
  refine ⟨|L| * (1 + 2 * ‖μ‖) ^ p, p, fun u u' => ?_⟩
  have h1 := hL (Fin.append μ u) (Fin.append μ u')
  have hn : ‖Fin.append μ u - Fin.append μ u'‖ ≤ ‖u - u'‖ := norm_append_sub_right_le μ u u'
  have hu := norm_append_le μ u
  have hu' := norm_append_le μ u'
  have hbase : 1 + ‖Fin.append μ u‖ + ‖Fin.append μ u'‖ ≤ (1 + 2 * ‖μ‖) * (1 + ‖u‖ + ‖u'‖) := by
    nlinarith [norm_nonneg μ, norm_nonneg u, norm_nonneg u']
  have hb0 : 0 ≤ 1 + ‖Fin.append μ u‖ + ‖Fin.append μ u'‖ := by positivity
  calc |Fh (Fin.append μ u) - Fh (Fin.append μ u')|
      ≤ L * (1 + ‖Fin.append μ u‖ + ‖Fin.append μ u'‖) ^ p * ‖Fin.append μ u - Fin.append μ u'‖ := h1
    _ ≤ |L| * ((1 + 2 * ‖μ‖) * (1 + ‖u‖ + ‖u'‖)) ^ p * ‖u - u'‖ := by
        refine mul_le_mul ?_ hn (norm_nonneg _) (by positivity)
        refine mul_le_mul (le_abs_self L) (pow_le_pow_left₀ hb0 hbase p) (by positivity) (abs_nonneg _)
    _ = |L| * (1 + 2 * ‖μ‖) ^ p * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by rw [mul_pow]; ring

lemma blockFlat_joint {N K : ℕ} (Fh : (Fin (N + K * D) → ℝ) → ℝ) (μs : Fin N → ℝ) :
    blockFlat (fun r : Fin K → Fin D → ℝ => Fh (joint μs r)) = fun v => Fh (Fin.append μs v) := by
  funext v
  simp only [blockFlat, joint]
  rw [rowsFlat_unflat]

lemma blockLimit_const (S : Spec D) (K : ℕ) (c : ℝ) : blockLimit S K (fun _ => c) = c := by
  unfold blockLimit
  simp

/-! ### Convergence in probability of functionals of the dense weights -/

variable (S : Spec D)

/-- A functional of the dense weights (one for each width) converges in probability to c. -/
def BCvP (X : ∀ m, (DIdx S m → ℝ) → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun m => denseLaw S m {W | ε ≤ |X m W - c|}) atTop (𝓝 0)

variable {S}

/-- A family of events whose probabilities tend to 0 has a union (over a finite index set) with probability → 0. -/
lemma tendsto_union_zero {ι : Type*} [Fintype ι] (E : ι → ∀ m, Set (DIdx S m → ℝ))
    (h : ∀ i, Tendsto (fun m => denseLaw S m (E i m)) atTop (𝓝 0)) :
    Tendsto (fun m => denseLaw S m (⋃ i, E i m)) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (g := fun _ => (0 : ENNReal)) (h := fun m => ∑ i, denseLaw S m (E i m)) ?_ (Eventually.of_forall fun _ => zero_le) ?_
  · have := tendsto_finset_sum (Finset.univ : Finset ι) (fun i _ => h i)
    simpa using this
  · exact Eventually.of_forall fun m => measure_iUnion_fintype_le _ _

lemma tendsto_of_le_zero {a b : ℕ → ENNReal} (hb : Tendsto b atTop (𝓝 0)) (h : ∀ m, a m ≤ b m) :
    Tendsto a atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hb (Eventually.of_forall fun _ => zero_le)
    (Eventually.of_forall h)

/-- The moment part of a joint vector. -/
def momPart {N K : ℕ} (u : Fin (N + K * D) → ℝ) : Fin N → ℝ := fun i => u (Fin.castAdd _ i)

/-- Pseudo-Lipschitz on the slab of joint vectors whose moments are within δ of μ*: the hypothesis of the local
    statistics theorem (a pseudo-Lipschitz statistic is pseudo-Lipschitz on every slab; a quotient by a moment bounded
    away from 0 on the slab is too). -/
def PLslab {N K : ℕ} (Fh : (Fin (N + K * D) → ℝ) → ℝ) (μs : Fin N → ℝ) (δ L : ℝ) (p : ℕ) : Prop :=
  ∀ u u' : Fin (N + K * D) → ℝ, ‖momPart u - μs‖ ≤ δ → ‖momPart u' - μs‖ ≤ δ →
    |Fh u - Fh u'| ≤ L * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖

lemma momPart_append {N K : ℕ} (μ : Fin N → ℝ) (v : Fin (K * D) → ℝ) :
    momPart (D := D) (Fin.append μ v) = μ := by
  funext i
  simp [momPart]

lemma plslab_of_pl {N K : ℕ} {Fh : (Fin (N + K * D) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (h : PseudoLipschitz Fh L p)
    (μs : Fin N → ℝ) (δ : ℝ) : PLslab (D := D) (K := K) Fh μs δ L p := fun u u' _ _ => h u u'

/-- Fixing the moments at μ* of a slab-pseudo-Lipschitz statistic gives a pseudo-Lipschitz function of the rows. -/
lemma pl_fix_moments_slab {N K : ℕ} {Fh : (Fin (N + K * D) → ℝ) → ℝ} {μs : Fin N → ℝ} {δ L : ℝ} {p : ℕ}
    (h : PLslab (D := D) (K := K) Fh μs δ L p) (hδ : 0 ≤ δ) :
    PLx (fun v : Fin (K * D) → ℝ => Fh (Fin.append μs v)) := by
  refine ⟨|L| * (1 + 2 * ‖μs‖) ^ p, p, fun u u' => ?_⟩
  have h1 := h (Fin.append μs u) (Fin.append μs u') (by rw [momPart_append]; simpa using hδ)
    (by rw [momPart_append]; simpa using hδ)
  have hn : ‖Fin.append μs u - Fin.append μs u'‖ ≤ ‖u - u'‖ := norm_append_sub_right_le μs u u'
  have hu := norm_append_le μs u
  have hu' := norm_append_le μs u'
  have hbase : 1 + ‖Fin.append μs u‖ + ‖Fin.append μs u'‖ ≤ (1 + 2 * ‖μs‖) * (1 + ‖u‖ + ‖u'‖) := by
    nlinarith [norm_nonneg μs, norm_nonneg u, norm_nonneg u']
  have hb0 : 0 ≤ 1 + ‖Fin.append μs u‖ + ‖Fin.append μs u'‖ := by positivity
  calc |Fh (Fin.append μs u) - Fh (Fin.append μs u')|
      ≤ L * (1 + ‖Fin.append μs u‖ + ‖Fin.append μs u'‖) ^ p * ‖Fin.append μs u - Fin.append μs u'‖ := h1
    _ ≤ |L| * ((1 + 2 * ‖μs‖) * (1 + ‖u‖ + ‖u'‖)) ^ p * ‖u - u'‖ := by
        refine mul_le_mul ?_ hn (norm_nonneg _) (by positivity)
        refine mul_le_mul (le_abs_self L) (pow_le_pow_left₀ hb0 hbase p) (by positivity) (abs_nonneg _)
    _ = |L| * (1 + 2 * ‖μs‖) ^ p * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by rw [mul_pow]; ring

/-- Pointwise bound of the change of a slab-pseudo-Lipschitz statistic when the moments move by at most min 1 δ. -/
lemma stat_pointwise {N K : ℕ} {Fh : (Fin (N + K * D) → ℝ) → ℝ} {L δ : ℝ} {p : ℕ}
    {μ : Fin N → ℝ} (hL : PLslab (D := D) (K := K) Fh μ δ L p)
    (ν : Fin N → ℝ) (r : Fin K → Fin D → ℝ) (hd : ‖ν - μ‖ ≤ 1) (hdδ : ‖ν - μ‖ ≤ δ) :
    |Fh (joint ν r) - Fh (joint μ r)|
      ≤ |L| * (((2 + 2 * ‖μ‖) * (1 + ‖rowsFlat r‖)) ^ (p + 1)) * ‖ν - μ‖ := by
  have h1 := hL (joint ν r) (joint μ r) (by unfold joint; rw [momPart_append]; exact hdδ)
    (by unfold joint; rw [momPart_append, sub_self, norm_zero]; exact (norm_nonneg _).trans hdδ)
  have hn : ‖joint ν r - joint μ r‖ ≤ ‖ν - μ‖ := norm_append_sub_le ν μ (rowsFlat r)
  have hjν := norm_append_le ν (rowsFlat r)
  have hjμ := norm_append_le μ (rowsFlat r)
  have hνμ : ‖ν‖ ≤ ‖μ‖ + 1 := by
    have := norm_le_norm_add_norm_sub' ν μ
    linarith
  have hu := norm_nonneg (rowsFlat r)
  have hm := norm_nonneg μ
  have hbase : 1 + ‖joint ν r‖ + ‖joint μ r‖ ≤ (2 + 2 * ‖μ‖) * (1 + ‖rowsFlat r‖) := by
    unfold joint
    nlinarith
  have hb1 : 1 ≤ 1 + ‖joint ν r‖ + ‖joint μ r‖ := by
    have := norm_nonneg (joint ν r)
    have := norm_nonneg (joint μ r)
    linarith
  have hb2 : 1 ≤ (2 + 2 * ‖μ‖) * (1 + ‖rowsFlat r‖) := by nlinarith
  calc |Fh (joint ν r) - Fh (joint μ r)|
      ≤ L * (1 + ‖joint ν r‖ + ‖joint μ r‖) ^ p * ‖joint ν r - joint μ r‖ := h1
    _ ≤ |L| * (((2 + 2 * ‖μ‖) * (1 + ‖rowsFlat r‖)) ^ (p + 1)) * ‖ν - μ‖ := by
        refine mul_le_mul ?_ hn (norm_nonneg _) (by positivity)
        refine mul_le_mul (le_abs_self L) ?_ (by positivity) (abs_nonneg _)
        calc (1 + ‖joint ν r‖ + ‖joint μ r‖) ^ p ≤ ((2 + 2 * ‖μ‖) * (1 + ‖rowsFlat r‖)) ^ p :=
              pow_le_pow_left₀ (by linarith) hbase p
          _ ≤ ((2 + 2 * ‖μ‖) * (1 + ‖rowsFlat r‖)) ^ (p + 1) := pow_le_pow_right₀ hb2 (Nat.le_succ p)

/-- **Statistics that read the moments, LOCALLY**: the statistic need only be pseudo-Lipschitz on a slab around the limit
    moments (e.g. a division by a moment whose limit is positive). Programs whose matrix inputs do not read moments. -/
theorem block_master_stat_loc (hPL : BlockPL S) (hMF : BlockMomentFree S) (K N : ℕ)
    {Fh : (Fin (N + K * D) → ℝ) → ℝ} (μs : Fin N → ℝ) {δ0 L : ℝ} {p : ℕ} (hδ0 : 0 < δ0)
    (hF : PLslab (D := D) (K := K) Fh μs δ0 L p) (μn : ∀ m, (DIdx S m → ℝ) → Fin N → ℝ)
    (hμ : ∀ i, BCvP S (fun m W => μn m W i) (μs i)) :
    BCvP S (fun m W => (∑ j, Fh (joint (μn m W) (bvars S m W K j))) / m)
      (blockLimit S K (fun r => Fh (joint μs r))) := by
  set a : ℝ := ‖μs‖ with ha
  set c : ℝ := 2 + 2 * a with hc
  have hc2 : 2 ≤ c := by rw [hc]; linarith [norm_nonneg μs]
  -- the dominating function g(rows) = (c (1 + ‖rows‖))^(p+1)
  let G : (Fin (K * D) → ℝ) → ℝ := fun u => c ^ (p + 1) * (1 + ‖u‖) ^ (p + 1)
  have hG : PLx G := PLx.const_mul _ ⟨_, _, Limits.pseudoLipschitz_one_add_norm_pow p⟩
  have hGpl : ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (blockFlat (fun r : Fin K → Fin D → ℝ => G (rowsFlat r))) L' p' := by
    obtain ⟨L', p', h'⟩ := hG
    refine ⟨L', p', ?_⟩
    have : blockFlat (fun r : Fin K → Fin D → ℝ => G (rowsFlat r)) = G := by
      funext v
      simp only [blockFlat]
      exact congrArg G (rowsFlat_unflat v)
    rw [this]
    exact h'
  have hfpl : ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (blockFlat (fun r : Fin K → Fin D → ℝ => Fh (joint μs r))) L' p' := by
    obtain ⟨L', p', h'⟩ := pl_fix_moments_slab hF hδ0.le
    refine ⟨L', p', ?_⟩
    rw [blockFlat_joint]
    exact h'
  set Γ : ℝ := blockLimit S K (fun r : Fin K → Fin D → ℝ => G (rowsFlat r)) with hΓ
  set bl : ℝ := blockLimit S K (fun r : Fin K → Fin D → ℝ => Fh (joint μs r)) with hbl
  intro ε hε
  set δ : ℝ := min (min 1 δ0) (ε / (2 * (|L| * (Γ + 1) + 1))) with hδ
  have hΓ0 : 0 ≤ Γ := by
    refine integral_nonneg fun ξ => ?_
    simp only [G]
    positivity
  have hLΓ : 0 < |L| * (Γ + 1) + 1 := by positivity
  have hδ0' : 0 < δ := lt_min (lt_min one_pos hδ0) (div_pos hε (by positivity))
  have hδ1 : δ ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hδδ : δ ≤ δ0 := (min_le_left _ _).trans (min_le_right _ _)
  -- the three bad events
  let Ea : ∀ m, Set (DIdx S m → ℝ) := fun m => {W | ε / 2 ≤ |(∑ j, (fun r : Fin K → Fin D → ℝ => Fh (joint μs r)) (bvars S m W K j)) / m - bl|}
  let Eb : ∀ m, Set (DIdx S m → ℝ) := fun m => {W | 1 ≤ |(∑ j, (fun r : Fin K → Fin D → ℝ => G (rowsFlat r)) (bvars S m W K j)) / m - Γ|}
  let Ec : Fin N → ∀ m, Set (DIdx S m → ℝ) := fun i m => {W | δ ≤ |μn m W i - μs i|}
  have hEa : Tendsto (fun m => denseLaw S m (Ea m)) atTop (𝓝 0) :=
    block_master_free S hPL hMF K _ hfpl (ε / 2) (by positivity)
  have hEb : Tendsto (fun m => denseLaw S m (Eb m)) atTop (𝓝 0) :=
    block_master_free S hPL hMF K _ hGpl 1 one_pos
  have hEc : Tendsto (fun m => denseLaw S m (⋃ i, Ec i m)) atTop (𝓝 0) :=
    tendsto_union_zero Ec fun i => hμ i δ hδ0'
  have hsum := (hEa.add hEb).add hEc
  rw [add_zero, add_zero] at hsum
  refine tendsto_of_le_zero hsum fun m => ?_
  refine le_trans (measure_mono ?_) ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro W hW
  by_contra hcon
  simp only [Set.mem_union, Set.mem_iUnion, Ea, Eb, Ec, Set.mem_setOf_eq, not_or, not_exists, not_le] at hcon
  obtain ⟨⟨ha', hb'⟩, hc'⟩ := hcon
  simp only [Set.mem_setOf_eq] at hW
  have hd : ‖μn m W - μs‖ ≤ δ := by
    refine (pi_norm_le_iff_of_nonneg hδ0'.le).2 fun i => ?_
    simpa [Real.norm_eq_abs] using (hc' i).le
  have hpt : ∀ j, |Fh (joint (μn m W) (bvars S m W K j)) - Fh (joint μs (bvars S m W K j))|
      ≤ |L| * G (rowsFlat (bvars S m W K j)) * ‖μn m W - μs‖ := fun j =>
    by
      have h := stat_pointwise hF (μn m W) (bvars S m W K j) (hd.trans hδ1) (hd.trans hδδ)
      simpa only [G, mul_pow, hc, ha] using h
  have hdiff : |(∑ j, Fh (joint (μn m W) (bvars S m W K j))) / m - (∑ j, Fh (joint μs (bvars S m W K j))) / m|
      ≤ |L| * ‖μn m W - μs‖ * ((∑ j, G (rowsFlat (bvars S m W K j))) / m) := by
    rw [← sub_div, abs_div, Nat.abs_cast, mul_div_assoc', ← Finset.sum_sub_distrib]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg m)
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    refine (hpt j).trans (le_of_eq ?_)
    ring
  have hgavg : (∑ j, G (rowsFlat (bvars S m W K j))) / m < Γ + 1 := by
    have := (abs_lt.1 hb').2
    linarith
  have hg0 : 0 ≤ (∑ j, G (rowsFlat (bvars S m W K j))) / m := by
    refine div_nonneg (Finset.sum_nonneg fun j _ => ?_) (Nat.cast_nonneg m)
    simp only [G]
    positivity
  have hfinal : |L| * ‖μn m W - μs‖ * ((∑ j, G (rowsFlat (bvars S m W K j))) / m) < ε / 2 := by
    have h1 : ‖μn m W - μs‖ ≤ ε / (2 * (|L| * (Γ + 1) + 1)) := hd.trans (min_le_right _ _)
    have h2 : |L| * ‖μn m W - μs‖ * ((∑ j, G (rowsFlat (bvars S m W K j))) / m)
        ≤ |L| * ‖μn m W - μs‖ * (Γ + 1) := mul_le_mul_of_nonneg_left hgavg.le (by positivity)
    have h3 : |L| * ‖μn m W - μs‖ * (Γ + 1) = ‖μn m W - μs‖ * (|L| * (Γ + 1)) := by ring
    have h4 : ‖μn m W - μs‖ * (|L| * (Γ + 1)) ≤ ε / (2 * (|L| * (Γ + 1) + 1)) * (|L| * (Γ + 1)) :=
      mul_le_mul_of_nonneg_right h1 (by positivity)
    have h5 : ε / (2 * (|L| * (Γ + 1) + 1)) * (|L| * (Γ + 1)) < ε / 2 := by
      rw [div_mul_eq_mul_div, div_lt_div_iff₀ (by positivity) (by norm_num)]
      nlinarith [mul_pos hε hLΓ, abs_nonneg L, mul_nonneg (abs_nonneg L) (by linarith : (0:ℝ) ≤ Γ + 1)]
    linarith
  have := abs_sub_le ((∑ j, Fh (joint (μn m W) (bvars S m W K j))) / m)
    ((∑ j, Fh (joint μs (bvars S m W K j))) / m) bl
  linarith

/-- **Statistics that read the moments** (programs whose matrix inputs do not read moments). If every moment μ_i
    converges in probability to μ*_i and the statistic Fh of the joint vector (moments, block rows) is
    pseudo-Lipschitz, then the head average of Fh at the executed moments converges to the master theorem's expectation
    of Fh at the limit moments. -/
theorem block_master_stat (hPL : BlockPL S) (hMF : BlockMomentFree S) (K N : ℕ)
    {Fh : (Fin (N + K * D) → ℝ) → ℝ} (hF : PLx Fh) (μn : ∀ m, (DIdx S m → ℝ) → Fin N → ℝ) (μs : Fin N → ℝ)
    (hμ : ∀ i, BCvP S (fun m W => μn m W i) (μs i)) :
    BCvP S (fun m W => (∑ j, Fh (joint (μn m W) (bvars S m W K j))) / m)
      (blockLimit S K (fun r => Fh (joint μs r))) := by
  obtain ⟨L, p, hL⟩ := hF
  exact block_master_stat_loc hPL hMF K N μs one_pos (plslab_of_pl hL μs 1) μn hμ

/-- **Continuous mapping**: a function of finitely many converging functionals, continuous at the limit, converges. -/
lemma bcvp_comp {ι : Type*} [Fintype ι] (X : ι → ∀ m, (DIdx S m → ℝ) → ℝ) (c : ι → ℝ)
    (hX : ∀ i, BCvP S (X i) (c i)) (g : (ι → ℝ) → ℝ) (hg : ContinuousAt g c) :
    BCvP S (fun m W => g (fun i => X i m W)) (g c) := by
  intro ε hε
  obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.1 hg ε hε
  have hu := tendsto_union_zero (S := S) (fun (i : ι) m => {W | δ ≤ |X i m W - c i|}) fun i => hX i δ hδ
  refine tendsto_of_le_zero hu fun m => measure_mono ?_
  intro W hW
  simp only [Set.mem_setOf_eq] at hW
  simp only [Set.mem_iUnion, Set.mem_setOf_eq]
  by_contra hcon
  push_neg at hcon
  have : dist (fun i => X i m W) c < δ := by
    rw [dist_pi_lt_iff hδ]
    intro i
    simpa [Real.dist_eq] using hcon i
  have := h this
  rw [Real.dist_eq] at this
  exact absurd hW (not_le.2 this)

/-! ### Moment recursions (the dynamics of the moments along training steps) -/

section Dyn

variable (S) (K N : ℕ) (Ψ : ℕ → Fin N → (Fin (N + K * D) → ℝ) → ℝ)

/-- The executed moment vectors: `μ_0` given, `μ_(t+1)_i` the head average of the statistic `Ψ_t i` of the joint
    vector (μ_t, block rows). -/
def momSeq (μ0n : ∀ m, (DIdx S m → ℝ) → Fin N → ℝ) : ℕ → ∀ m, (DIdx S m → ℝ) → Fin N → ℝ
  | 0 => μ0n
  | t + 1 => fun m W i => (∑ j, Ψ t i (joint (momSeq μ0n t m W) (bvars S m W K j))) / m

/-- The limit moment vectors: `μ*_(t+1)_i` the master theorem's expectation of `Ψ_t i` at the limit moments `μ*_t`. -/
def momLim (μ0 : Fin N → ℝ) : ℕ → Fin N → ℝ
  | 0 => μ0
  | t + 1 => fun i => blockLimit S K (fun r => Ψ t i (joint (momLim μ0 t) r))

variable {S K N Ψ}

/-- **The moment dynamics converge**: every executed moment of every step converges in probability to the limit
    recursion. -/
theorem momSeq_bcvp (hPL : BlockPL S) (hMF : BlockMomentFree S) (hΨ : ∀ t i, PLx (Ψ t i))
    (μ0n : ∀ m, (DIdx S m → ℝ) → Fin N → ℝ) (μ0 : Fin N → ℝ) (h0 : ∀ i, BCvP S (fun m W => μ0n m W i) (μ0 i)) :
    ∀ t i, BCvP S (fun m W => momSeq S K N Ψ μ0n t m W i) (momLim S K N Ψ μ0 t i) := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih =>
      intro i
      exact block_master_stat hPL hMF K N (hΨ t i) (momSeq S K N Ψ μ0n t) (momLim S K N Ψ μ0 t) ih

end Dyn

end TensorEngine.Blocks
