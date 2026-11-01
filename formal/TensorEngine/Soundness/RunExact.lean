/- The draw's run (`drawTr`) is the executed network: its init and backprop vectors and loss derivative, and (off the
   NonDeg bad set) the stepped activations, coherence, output change and activation change; the targets are
   measurable. -/
import TensorEngine.Soundness.Run
import TensorEngine.Soundness.K1StepBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

section Exact

variable {k d n : ℕ} (S : Setup k d)

def zIn (z : Par k d n → ℝ) : Fin n → Fin d → ℝ := fun i a => z (.inl (i, a))

def zOutV (z : Par k d n → ℝ) : Fin n → ℝ := fun j => z (.inr (.inr j))

def zHid (z : Par k d n → ℝ) (m : Fin (k - 1)) : Fin n × Fin n → ℝ := fun ij => z (.inr (.inl (m, ij.1, ij.2)))

/-- The draw's trace. -/
def drawTr (z : Par k d n → ℝ) : Tr k n := runTr S (zIn z) (zOutV z) fun m => matUses (zHid z m)

/-- The NonDeg bad set: some layer gradient vanishes. -/
def badZK (n : ℕ) : Set (Par k d n → ℝ) := {z | ∃ l, layerRms (S.grad (S.init (xstar k) z)) l = 0}

/-- A trace with a vanishing normaliser. -/
def trBad : Set (Tr k n) := {t | (∃ m, rms (S.φ ∘ t.1.1 m) = 0 ∨ rms (t.1.2.1 m) = 0) ∨ t.2.2 = 0}

/-- The readout coherence of layer m's change. -/
def trCoh (m : Fin k) (t : Tr k n) : ℝ := (∑ j, t.2.1 j * (S.φ (t.1.2.2 m j) - S.φ (t.1.1 m j))) / n

/-- The output change, read at the last layer m. -/
def trOut (m : Fin k) (t : Tr k n) : ℝ :=
  S.c (Fin.last k, .sigma) * trCoh S m t - S.c (Fin.last k, .mu) * Real.sign t.2.2 *
    ((∑ j, S.dnK (S.φ (t.1.1 m j) / rms (S.φ ∘ t.1.1 m)) * S.φ (t.1.2.2 m j)) / n)

/-- rms of layer m's activation change. -/
def trChange (m : Fin k) (t : Tr k n) : ℝ := rms fun i => S.φ (t.1.2.2 m i) - S.φ (t.1.1 m i)

/-! ### The run of the draw's weights is the executed network -/

/-- A hidden weight's init entry. -/
private lemma init_hid (z : Par k d n → ℝ) (m : Fin (k - 1)) (i j : Fin n) :
    S.init (xstar k) z (.inr (.inl (m, i, j))) =
      S.c (hidL m, .sigma) * (n : ℝ) ^ xstar k (hidL m, .sigma) * zHid z m (i, j) := rfl

/-- The run's init pre-activations are the executed ones. -/
private lemma runH_draw (z : Par k d n → ℝ) (m : ℕ) :
    runH S (zIn z) (fun w => matUses (zHid z w)) m = S.hInit (xstar k) z m := by
  induction m with
  | zero =>
    rw [Setup.hInit_zero]
    simp [runH, zIn, xstar_zero_sigma]
  | succ m ih =>
    by_cases hm : m < k - 1
    · rw [runH_succ S (zIn z) (fun w => matUses (zHid z w)) ⟨m, hm⟩, ih]
      change _ = S.pre (S.init (xstar k) z) (S.init (xstar k) z) (m + 1)
      rw [S.pre_succ _ _ hm]
      funext i
      simp only [matUses, Function.comp_apply, init_hid S z ⟨m, hm⟩ i, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by
        simp only [Setup.hInit]
        ring
    · rw [Setup.hInit, S.pre_succ_of_ge _ _ hm]
      simp [runH, hm]

/-- The run's output is the executed one. -/
private lemma runF0_draw (z : Par k d n → ℝ) :
    runF0 S (zIn z) (zOutV z) (fun w => matUses (zHid z w)) = S.f0 (xstar k) z := by
  rw [Setup.f0, S.out_eq, runF0, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [runH_draw]
  show _ = S.c (Fin.last k, .sigma) * (n : ℝ) ^ xstar k (Fin.last k, .sigma) * z (.inr (.inr j)) *
    S.φ (S.hInit (xstar k) z (k - 1) j)
  simp only [zOutV]
  ring

/-- The run's backprop is the executed one. -/
private lemma runY_draw (hk : 1 ≤ k) (z : Par k d n → ℝ) :
    ∀ r m, m + r = k - 1 →
      runY S (zIn z) (zOutV z) (fun w => matUses (zHid z w)) m = S.bp (S.init (xstar k) z) m := by
  intro r
  induction r with
  | zero =>
    intro m hm
    obtain rfl : m = k - 1 := by omega
    rw [runY_top S _ _ _ hk]
    funext i
    simp only [Setup.bp, Nat.sub_self, Setup.bpR]
    rw [runH_draw]
    rfl
  | succ r ih =>
    intro m hm
    have hm' : m < k - 1 := by omega
    rw [show m = (⟨m, hm'⟩ : Fin (k - 1)).val from rfl, runY_hid S _ _ _ ⟨m, hm'⟩]
    funext j
    rw [S.bp_succ _ hm' j]
    rw [ih (m + 1) (by omega), runH_draw]
    have hs : ∑ i, S.init (xstar k) z (.inr (.inl (⟨m, hm'⟩, i, j))) * S.bp (S.init (xstar k) z) (m + 1) i =
        S.c (hidL ⟨m, hm'⟩, .sigma) * (n : ℝ) ^ xstar k (hidL ⟨m, hm'⟩, .sigma) *
          ∑ i, zHid z ⟨m, hm'⟩ (i, j) * S.bp (S.init (xstar k) z) (m + 1) i := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by
        rw [init_hid]
        ring
    rw [hs]
    show _ * deriv S.φ (S.pre (S.init (xstar k) z) (S.init (xstar k) z) m j) * _ = _ * _
    simp only [matUses]
    ring

/-- The init pre-activations. -/
lemma drawTr_h (z : Par k d n → ℝ) (m : Fin k) : (drawTr S z).1.1 m = S.hInit (xstar k) z m :=
  runH_draw S z m

/-- The backprop. -/
lemma drawTr_y (z : Par k d n → ℝ) (m : Fin k) : (drawTr S z).1.2.1 m = S.bp (S.init (xstar k) z) m :=
  runY_draw S (Nat.one_le_of_lt m.isLt) z (k - 1 - m) m (by omega)

/-- The loss derivative at init. -/
lemma drawTr_loss (z : Par k d n → ℝ) : (drawTr S z).2.2 = deriv S.ℓ (S.f0 (xstar k) z) :=
  by simp only [drawTr, runTr, runF0_draw]

/-! ### The step -/

section Step

variable {S}

/-- Off the bad set, a hidden weight's gradient factors are nonzero. -/
private lemma ne_hid (hS : Hyp S) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) (m : Fin (k - 1)) :
    |deriv S.ℓ (S.f0 (xstar k) z)| * rms (S.bp (S.init (xstar k) z) (m.val + 1)) *
      rms (S.φ ∘ S.hInit (xstar k) z m.val) ≠ 0 := by
  have h : layerRms (S.grad (S.init (xstar k) z)) (hidL m) ≠ 0 := fun h => hz ⟨_, h⟩
  rwa [S.layerRms_grad_hid hS] at h

/-- Off the bad set, the readout's gradient factors are nonzero. -/
private lemma ne_out (hS : Hyp S) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) :
    |deriv S.ℓ (S.f0 (xstar k) z)| * rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) ≠ 0 := by
  have h : layerRms (S.grad (S.init (xstar k) z)) (Fin.last k) ≠ 0 := fun h => hz ⟨_, h⟩
  rwa [S.layerRms_grad_out hS] at h

/-- A hidden weight's step entry, with the normalisations of the run. -/
private lemma step_hid_eq (hS : Hyp S) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) (m : Fin (k - 1))
    (i j : Fin n) :
    S.step (xstar k) (S.init (xstar k) z) (.inr (.inl (m, i, j))) =
      -(S.c (hidL m, .mu) * (n : ℝ)⁻¹) * S.dnK (Real.sign (deriv S.ℓ (S.f0 (xstar k) z)) *
        (S.bp (S.init (xstar k) z) (m.val + 1) i / rms (S.bp (S.init (xstar k) z) (m.val + 1))) *
        (S.φ (S.hInit (xstar k) z m.val j) / rms (S.φ ∘ S.hInit (xstar k) z m.val))) := by
  have hne := ne_hid hS z hz m
  obtain ⟨hl, hy⟩ := mul_ne_zero_iff.1 hne
  obtain ⟨hl, hy'⟩ := mul_ne_zero_iff.1 hl
  obtain ⟨hsgn, -⟩ := sign_mul_abs_eq (abs_ne_zero.1 hl)
  have hpos : 0 < |deriv S.ℓ (S.f0 (xstar k) z)| * rms (S.bp (S.init (xstar k) z) (m.val + 1)) *
      rms (S.φ ∘ S.hInit (xstar k) z m.val) :=
    lt_of_le_of_ne (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _)) hne.symm
  have h := S.step_hid hS (xstar k) (S.init (xstar k) z) m i j
  change S.step (xstar k) (S.init (xstar k) z) (.inr (.inl (m, i, j))) =
    -(S.c (hidL m, .mu) * (n : ℝ) ^ xstar k (hidL m, .mu)) * S.opt.dir S.ε₀
      (|deriv S.ℓ (S.f0 (xstar k) z)| * rms (S.bp (S.init (xstar k) z) (m.val + 1)) *
        rms (S.φ ∘ S.hInit (xstar k) z m.val))
      (deriv S.ℓ (S.f0 (xstar k) z) * (S.bp (S.init (xstar k) z) (m.val + 1) i *
        S.φ (S.hInit (xstar k) z m.val j))) at h
  rw [h, xstar_hid_mu, Real.rpow_neg_one, dir_div _ hpos]
  have harg : deriv S.ℓ (S.f0 (xstar k) z) * (S.bp (S.init (xstar k) z) (m.val + 1) i *
      S.φ (S.hInit (xstar k) z m.val j)) / (|deriv S.ℓ (S.f0 (xstar k) z)| *
        rms (S.bp (S.init (xstar k) z) (m.val + 1)) * rms (S.φ ∘ S.hInit (xstar k) z m.val)) =
      Real.sign (deriv S.ℓ (S.f0 (xstar k) z)) * (S.bp (S.init (xstar k) z) (m.val + 1) i /
        rms (S.bp (S.init (xstar k) z) (m.val + 1))) *
        (S.φ (S.hInit (xstar k) z m.val j) / rms (S.φ ∘ S.hInit (xstar k) z m.val)) := by
    nth_rewrite 1 [hsgn]
    field_simp
  rw [harg]
  rfl

/-- The stepped hidden activations, one layer up (the run's `fw'` recursion). -/
private lemma hStep_succ (hS : Hyp S) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) (m : Fin (k - 1))
    (i : Fin n) :
    S.hStep (xstar k) z (m.val + 1) i = S.c (hidL m, .sigma) * (n : ℝ) ^ xstar k (hidL m, .sigma) *
        ∑ j, zHid z m (i, j) * S.φ (S.hStep (xstar k) z m.val j) -
      S.c (hidL m, .mu) * ((∑ j, S.dnK (Real.sign (deriv S.ℓ (S.f0 (xstar k) z)) *
        (S.bp (S.init (xstar k) z) (m.val + 1) i / rms (S.bp (S.init (xstar k) z) (m.val + 1))) *
        (S.φ (S.hInit (xstar k) z m.val j) / rms (S.φ ∘ S.hInit (xstar k) z m.val))) *
          S.φ (S.hStep (xstar k) z m.val j)) / n) := by
  have hpre : S.hStep (xstar k) z (m.val + 1) i = ∑ j, (S.init (xstar k) z (.inr (.inl (m, i, j))) +
      S.step (xstar k) (S.init (xstar k) z) (.inr (.inl (m, i, j)))) * S.φ (S.hStep (xstar k) z m.val j) := by
    rw [Setup.hStep, S.pre_succ _ _ m.isLt]
    rfl
  rw [hpre]
  simp only [add_mul, Finset.sum_add_distrib, step_hid_eq hS z hz m i, init_hid, Finset.mul_sum, Finset.sum_div]
  rw [sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  · exact Finset.sum_congr rfl fun j _ => by ring
  · exact Finset.sum_congr rfl fun j _ => by ring

variable (S)

/-- The stepped pre-activations, off the bad set. -/
lemma drawTr_h' (hS : Hyp S) (_hn : 0 < n) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) (m : Fin k) :
    (drawTr S z).1.2.2 m = S.hStep (xstar k) z m := by
  obtain ⟨m, hm⟩ := m
  have hσ : Real.sign (deriv S.ℓ (runF0 S (zIn z) (zOutV z) fun w => matUses (zHid z w))) =
      Real.sign (deriv S.ℓ (S.f0 (xstar k) z)) := by rw [runF0_draw]
  induction m with
  | zero =>
    funext i
    have := hStep_zero_gen S hS (xstar k) (xstar_zero_mu k) z (fun h => hz ⟨0, h⟩) i
    refine Eq.trans ?_ this.symm
    show runH S (zIn z) _ 0 i - _ * S.lamK (runY S (zIn z) (zOutV z) _ 0 i / rms (runY S (zIn z) (zOutV z) _ 0)) = _
    rw [hσ, runH_draw, runY_draw S hS.depth z (k - 1) 0 (by omega)]
  | succ m ih =>
    have hm' : m < k - 1 := by omega
    have ih' := ih (by omega)
    funext i
    refine Eq.trans ?_ (hStep_succ hS z hz ⟨m, hm'⟩ i).symm
    show runH' S (zIn z) (zOutV z) (fun w => matUses (zHid z w)) _ (⟨m, hm'⟩ : Fin (k - 1)).val.succ i = _
    rw [runH'_succ, hσ]
    have ih'' : runH' S (zIn z) (zOutV z) (fun w => matUses (zHid z w))
        (Real.sign (deriv S.ℓ (S.f0 (xstar k) z))) m = S.hStep (xstar k) z m := by
      rw [← hσ]
      exact ih'
    simp only [runH_draw, runY_draw S hS.depth z (k - 1 - (m + 1)) (m + 1) (by omega), ih'']
    rfl

/-- A vanishing normaliser of the trace is a vanishing layer gradient. -/
lemma drawTr_bad (hS : Hyp S) (_hn : 0 < n) (z : Par k d n → ℝ) (hz : drawTr S z ∈ trBad S) :
    z ∈ badZK S n := by
  rcases hz with ⟨m, h | h⟩ | h
  · rw [drawTr_h] at h
    by_cases hm : m.val + 1 < k
    · refine ⟨hidL ⟨m, by omega⟩, ?_⟩
      rw [S.layerRms_grad_hid hS]
      exact mul_eq_zero_of_right _ h
    · have hm' : m.val = k - 1 := by omega
      refine ⟨Fin.last k, ?_⟩
      rw [S.layerRms_grad_out hS]
      rw [hm'] at h
      exact mul_eq_zero_of_right _ h
  · rw [drawTr_y] at h
    by_cases hm : m.val = 0
    · refine ⟨0, ?_⟩
      rw [S.layerRms_grad_in hS]
      rw [hm] at h
      exact mul_eq_zero_of_left (mul_eq_zero_of_right _ h) _
    · obtain ⟨m', hm'⟩ : ∃ m', m.val = m' + 1 := ⟨m.val - 1, by omega⟩
      refine ⟨hidL ⟨m', by omega⟩, ?_⟩
      rw [S.layerRms_grad_hid hS]
      rw [hm'] at h
      exact mul_eq_zero_of_left (mul_eq_zero_of_right _ h) _
  · rw [drawTr_loss] at h
    refine ⟨Fin.last k, ?_⟩
    rw [S.layerRms_grad_out hS]
    exact mul_eq_zero_of_left (by rw [show deriv S.ℓ (S.out (S.init (xstar k) z) (S.init (xstar k) z) 0) = 0 from h,
      abs_zero]) _

/-- The executed readout coherence is the trace's. -/
lemma coh_drawTr (hS : Hyp S) (hn : 0 < n) (hk : 1 ≤ k) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) :
    S.coh (xstar k) z = trCoh S ⟨k - 1, by omega⟩ (drawTr S z) := by
  unfold Setup.coh trCoh
  have h1 : (drawTr S z).2.1 = zOutV z := rfl
  simp only [h1, drawTr_h, drawTr_h' S hS hn z hz]
  rfl

/-- The executed output change is the trace's. -/
lemma out_drawTr (hS : Hyp S) (hn : 0 < n) (hk : 1 ≤ k) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) :
    S.f1 (xstar k) z - S.f0 (xstar k) z = trOut S ⟨k - 1, by omega⟩ (drawTr S z) := by
  obtain ⟨hl, hr⟩ := mul_ne_zero_iff.1 (ne_out hS z hz)
  rw [f1_sub_f0_gen S hS hk rfl hn z (abs_ne_zero.1 hl) hr]
  rw [coh_drawTr S hS hn hk z hz]
  simp only [trOut, drawTr_loss, drawTr_h, drawTr_h' S hS hn z hz]

/-- The executed activation change is the trace's. -/
lemma change_drawTr (hS : Hyp S) (hn : 0 < n) (z : Par k d n → ℝ) (hz : z ∉ badZK S n) (m : Fin k) :
    (rms fun i => S.φ (S.hStep (xstar k) z m i) - S.φ (S.hInit (xstar k) z m i)) = trChange S m (drawTr S z) := by
  simp only [trChange, drawTr_h, drawTr_h' S hS hn z hz]

end Step

/-! ### Measurability of the targets -/

section Meas

private lemma meas_h (m : Fin k) (j : Fin n) : Measurable fun t : Tr k n => t.1.1 m j :=
  (measurable_pi_apply j).comp ((measurable_pi_apply m).comp (measurable_fst.comp measurable_fst))

private lemma meas_y (m : Fin k) (j : Fin n) : Measurable fun t : Tr k n => t.1.2.1 m j :=
  (measurable_pi_apply j).comp ((measurable_pi_apply m).comp (measurable_fst.comp (measurable_snd.comp measurable_fst)))

private lemma meas_h' (m : Fin k) (j : Fin n) : Measurable fun t : Tr k n => t.1.2.2 m j :=
  (measurable_pi_apply j).comp ((measurable_pi_apply m).comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))

private lemma meas_z (j : Fin n) : Measurable fun t : Tr k n => t.2.1 j :=
  (measurable_pi_apply j).comp (measurable_fst.comp measurable_snd)

private lemma meas_loss : Measurable fun t : Tr k n => t.2.2 := measurable_snd.comp measurable_snd

/-- The coherence is measurable. -/
lemma measurable_trCoh (hS : Hyp S) (m : Fin k) : Measurable (trCoh S (n := n) m) := by
  have hφ : Measurable S.φ := hS.smooth.continuous.measurable
  unfold trCoh
  exact (Finset.measurable_sum _ fun j _ =>
    (meas_z j).mul ((hφ.comp (meas_h' m j)).sub (hφ.comp (meas_h m j)))).div_const _

/-- The output change is measurable. -/
lemma measurable_trOut (hS : Hyp S) (m : Fin k) : Measurable (trOut S (n := n) m) := by
  have hφ : Measurable S.φ := hS.smooth.continuous.measurable
  have hdn : Measurable S.dnK := (dnK_lip S hS).choose_spec.continuous.measurable
  unfold trOut
  refine ((measurable_trCoh S hS m).const_mul _).sub (((Updates.measurable_real_sign.comp meas_loss).const_mul _).mul
    ((Finset.measurable_sum _ fun j _ => ?_).div_const _))
  exact (hdn.comp ((hφ.comp (meas_h m j)).div (measurable_rms fun i => hφ.comp (meas_h m i)))).mul
    (hφ.comp (meas_h' m j))

/-- The activation change is measurable. -/
lemma measurable_trChange (hS : Hyp S) (m : Fin k) : Measurable (trChange S (n := n) m) := by
  have hφ : Measurable S.φ := hS.smooth.continuous.measurable
  exact measurable_rms fun i => (hφ.comp (meas_h' m i)).sub (hφ.comp (meas_h m i))

/-- The bad set is measurable. -/
lemma measurableSet_trBad (hS : Hyp S) : MeasurableSet (trBad S (n := n)) := by
  have hφ : Measurable S.φ := hS.smooth.continuous.measurable
  have h1 : ∀ m : Fin k, Measurable fun t : Tr k n => rms (S.φ ∘ t.1.1 m) := fun m =>
    measurable_rms fun i => hφ.comp (meas_h m i)
  have h2 : ∀ m : Fin k, Measurable fun t : Tr k n => rms (t.1.2.1 m) := fun m => measurable_rms fun i => meas_y m i
  have : trBad S = (⋃ m : Fin k, {t : Tr k n | rms (S.φ ∘ t.1.1 m) = 0} ∪ {t | rms (t.1.2.1 m) = 0}) ∪
      {t | t.2.2 = 0} := by
    ext t
    simp [trBad]
  rw [this]
  exact (MeasurableSet.iUnion fun m => (measurableSet_eq_fun (h1 m) measurable_const).union
    (measurableSet_eq_fun (h2 m) measurable_const)).union (measurableSet_eq_fun meas_loss measurable_const)

end Meas

end Exact

end TensorEngine.Soundness
