/- Statistics that read moments, for programs whose matrix inputs do not read moments (the whole training dynamics
   of attention with frozen stream and readout is of this form). A statistic Fh of the JOINT flat vector (moments,
   block rows) is evaluated at the executed moments; if each moment converges in probability and Fh is
   pseudo-Lipschitz, the head average converges to the master theorem's expectation with the moments replaced by
   their limits (`block_master_stat`). No rank or nondegeneracy hypothesis (the program is moment free). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.PLx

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

variable {S : Spec D}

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
    (hμ : ∀ i, CvP (denseLaw S) (fun m W => μn m W i) (μs i)) :
    CvP (denseLaw S) (fun m W => (∑ j, Fh (joint (μn m W) (bvars S m W K j))) / m)
      (blockLimit S K (fun r => Fh (joint μs r))) := by
  -- the envelope (2 + 2‖μ*‖)^(p+1) (1 + ‖rows‖)^(p+1) of `stat_pointwise`
  let G : (Fin (K * D) → ℝ) → ℝ := fun u => (2 + 2 * ‖μs‖) ^ (p + 1) * (1 + ‖u‖) ^ (p + 1)
  have hGpl : ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (blockFlat (fun r : Fin K → Fin D → ℝ => G (rowsFlat r))) L' p' := by
    have hG : PLx G := PLx.const_mul _ ⟨_, _, Limits.pseudoLipschitz_one_add_norm_pow p⟩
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
  set Γ : ℝ := blockLimit S K (fun r : Fin K → Fin D → ℝ => G (rowsFlat r))
  have h₀ : CvP (denseLaw S) (fun m W => (∑ j, Fh (joint μs (bvars S m W K j))) / m)
      (blockLimit S K (fun r => Fh (joint μs r))) :=
    block_master_free S hPL hMF K (fun r => Fh (joint μs r)) hfpl
  have hD (j : ℕ) : CvP (denseLaw S) (fun m W => (∑ i, |L| * G (rowsFlat (bvars S m W K i)) / ((j : ℝ) + 1)) / m)
      (|L| * Γ / ((j : ℝ) + 1)) := by
    have hG : CvP (denseLaw S) (fun m W => (∑ i, G (rowsFlat (bvars S m W K i))) / m) Γ :=
      block_master_free S hPL hMF K (fun r => G (rowsFlat r)) hGpl
    refine (((CvP.const (|L| / ((j : ℝ) + 1))).mul hG).congr fun m W => ?_).congr_lim (by ring)
    simp only [Finset.sum_div, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hθ (δ : ℝ) (hδ : 0 < δ) : Rate.ProbRate fun m => denseLaw S m {W | δ ≤ ‖μn m W - μs‖} := by
    simpa only [sub_zero, abs_norm] using
      Rate.CvI.norm_pi Rate.rateClosed_probRate (Z := fun i m W => μn m W i) hμ δ hδ
  obtain ⟨j₀, hj₀⟩ := exists_nat_one_div_lt (lt_min one_pos hδ0)
  have hdom : ∀ᶠ j : ℕ in atTop, ∀ (θ : Fin N → ℝ) (r : Fin K → Fin D → ℝ), ‖θ - μs‖ ≤ 1 / ((j : ℝ) + 1) →
      |Fh (joint θ r) - Fh (joint μs r)| ≤ |L| * G (rowsFlat r) / ((j : ℝ) + 1) := by
    refine eventually_atTop.2 ⟨j₀, fun j hj θ r hθ => ?_⟩
    have hj' : ‖θ - μs‖ ≤ min 1 δ0 := by
      refine hθ.trans (le_trans ?_ hj₀.le)
      have : (j₀ : ℝ) ≤ j := by exact_mod_cast hj
      exact one_div_le_one_div_of_le (by positivity) (by linarith)
    calc |Fh (joint θ r) - Fh (joint μs r)|
        ≤ |L| * (((2 + 2 * ‖μs‖) * (1 + ‖rowsFlat r‖)) ^ (p + 1)) * ‖θ - μs‖ :=
          stat_pointwise hF θ r (hj'.trans (min_le_left _ _)) (hj'.trans (min_le_right _ _))
      _ ≤ |L| * (((2 + 2 * ‖μs‖) * (1 + ‖rowsFlat r‖)) ^ (p + 1)) * (1 / ((j : ℝ) + 1)) := by gcongr
      _ = |L| * G (rowsFlat r) / ((j : ℝ) + 1) := by simp only [G, mul_pow]; ring
  have hd : Tendsto (fun j : ℕ => |L| * Γ / ((j : ℝ) + 1)) atTop (𝓝 0) := by
    simpa only [mul_zero, mul_one_div] using tendsto_one_div_add_atTop_nhds_zero_nat.const_mul (|L| * Γ)
  exact Rate.lln_envelope (N := fun m => m) Rate.rateClosed_probRate hdom hd (fun m W => bvars S m W K) μn h₀ hD hθ

/-- **Statistics that read the moments** (programs whose matrix inputs do not read moments). If every moment μ_i
    converges in probability to μ*_i and the statistic Fh of the joint vector (moments, block rows) is
    pseudo-Lipschitz, then the head average of Fh at the executed moments converges to the master theorem's expectation
    of Fh at the limit moments. -/
theorem block_master_stat (hPL : BlockPL S) (hMF : BlockMomentFree S) (K N : ℕ)
    {Fh : (Fin (N + K * D) → ℝ) → ℝ} (hF : PLx Fh) (μn : ∀ m, (DIdx S m → ℝ) → Fin N → ℝ) (μs : Fin N → ℝ)
    (hμ : ∀ i, CvP (denseLaw S) (fun m W => μn m W i) (μs i)) :
    CvP (denseLaw S) (fun m W => (∑ j, Fh (joint (μn m W) (bvars S m W K j))) / m)
      (blockLimit S K (fun r => Fh (joint μs r))) := by
  obtain ⟨L, p, hL⟩ := hF
  exact block_master_stat_loc hPL hMF K N μs one_pos (plslab_of_pl hL μs 1) μn hμ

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
    (μ0n : ∀ m, (DIdx S m → ℝ) → Fin N → ℝ) (μ0 : Fin N → ℝ) (h0 : ∀ i, CvP (denseLaw S) (fun m W => μ0n m W i) (μ0 i)) :
    ∀ t i, CvP (denseLaw S) (fun m W => momSeq S K N Ψ μ0n t m W i) (momLim S K N Ψ μ0 t i) := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih =>
      intro i
      exact block_master_stat hPL hMF K N (hΨ t i) (momSeq S K N Ψ μ0n t) (momLim S K N Ψ μ0 t) ih

end Dyn

end TensorEngine.Blocks
