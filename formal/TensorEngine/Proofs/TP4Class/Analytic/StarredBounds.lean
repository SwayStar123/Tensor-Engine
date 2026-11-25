import TensorEngine.Proofs.TP4Class.Analytic.Dichotomy
import TensorEngine.Proofs.TP4Class.Analytic.StarredProgram

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs
open scoped Topology

open private tight_register from TensorEngine.Proofs.TP4Class.Analytic.Standard
open private prefixRate_last from TensorEngine.Proofs.TP4Class.Analytic.Classification
open private firstBodyRate first_logit_split first_probe_overlaps supercritical_action_lower
  first_negative_layer initial_hidden_op width_multiple_gt from TensorEngine.Proofs.TP4Class.Analytic.Stability

variable {k d : ℕ}

/-- Events of marginal probability at most `δ < 1` cannot all hold eventually along almost every width history. -/
private theorem not_ae_eventually (S : ∀ n, Set (Draw k d n)) {δ : ENNReal} (hδ : δ < 1)
    (h : ∀ᶠ n in atTop, drawLaw k d n (S n) ≤ δ) : ¬ ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, z n ∈ S n := by
  intro hall
  have : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  let E (m : ℕ) : Set (Samples k d) := {z | ∀ n ≥ m, z n ∈ S n}
  have hmono : Monotone E := fun i j hij z hz n hn => hz n (hij.trans hn)
  have hnull : widthLaw k d (⋃ m, E m)ᶜ = 0 := by
    refine measure_mono_null (fun z hz => ?_) (ae_iff.1 hall)
    simp only [Set.mem_ofPred_eq]
    intro hev
    obtain ⟨m, hm⟩ := eventually_atTop.1 hev
    exact hz (Set.mem_iUnion.2 ⟨m, hm⟩)
  have hone : widthLaw k d (⋃ m, E m) = 1 := by
    have h := measure_univ_le_add_compl (μ := widthLaw k d) (⋃ m, E m)
    rw [hnull, add_zero, measure_univ] at h
    exact le_antisymm prob_le_one h
  have hlim := tendsto_measure_iUnion_atTop (μ := widthLaw k d) hmono
  rw [hone] at hlim
  obtain ⟨m, hm, hbig⟩ := (h.and (hlim.eventually (lt_mem_nhds hδ))).exists
  let C := toMeasurable (drawLaw k d m) (S m)
  have hle : widthLaw k d (E m) ≤ drawLaw k d m (S m) := calc
    widthLaw k d (E m) ≤ widthLaw k d ((fun z : Samples k d => z m) ⁻¹' C) :=
      measure_mono fun z hz => subset_toMeasurable _ _ (hz m le_rfl)
    _ = drawLaw k d m C := (measurePreserving_eval_infinitePi (drawLaw k d) m).measure_preimage
      (measurableSet_toMeasurable _ _).nullMeasurableSet
    _ = _ := measure_toMeasurable _
  exact (lt_irrefl _) ((hbig.trans_le hle).trans_le hm)

/-- The initial-logit panel of an initialization-stable network is tight. -/
private theorem tight_panel {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    (X : Finset (Input d)) : Tight (drawLaw k d) (panelSize N X) :=
  Tight.sum X (Y := fun ξ n z => |initialLogit N ξ n z|) fun ξ _ => tight_register N hφ hi (.initial ξ)

/-- The initial-logit panel is bounded with positive probability, so a starred bound rules out almost-sure
divergence. -/
theorem StarUpper.not_unbounded {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    {s : Statistic k d} (hs : StarUpper N s) :
    ¬ ∀ C : ℝ, ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, C < |s n (z n)| := by
  obtain ⟨X, B, hB, h⟩ := hs
  obtain ⟨M, hM⟩ := tight_panel hφ hi X 2⁻¹ (by simp)
  intro hall
  refine not_ae_eventually (fun n => {z | M < panelSize N X n z}) (ENNReal.inv_lt_one.2 ENNReal.one_lt_two) hM ?_
  filter_upwards [hall (B M), h] with z hz hb
  filter_upwards [hz, hb] with n hn hbn
  show M < panelSize N X n (z n)
  by_contra hle
  exact (not_lt_of_ge (hbn.trans (hB (le_of_not_gt hle)))) hn

/-- A statistic vanishing in probability has no starred positive lower bound. -/
theorem StarLower.not_of_tails {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    {s : Statistic k d} (ht : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => drawLaw k d n {z | ε ≤ |s n z|}) atTop (𝓝 0)) :
    ¬ StarLower N s := by
  rintro ⟨X, A, hA, hpos, h⟩
  have hδ : (0 : ENNReal) < 2⁻¹ / 2 := ENNReal.half_pos (by simp)
  obtain ⟨M, hM⟩ := tight_panel hφ hi X _ hδ
  refine not_ae_eventually (fun n => {z | M < panelSize N X n z} ∪ {z | A M ≤ |s n z|})
    (δ := 2⁻¹ / 2 + 2⁻¹ / 2) (by rw [ENNReal.add_halves]; exact ENNReal.inv_lt_one.2 ENNReal.one_lt_two) ?_ ?_
  · filter_upwards [hM, (ht (A M) (hpos M)).eventually (Iic_mem_nhds hδ)] with n h₁ h₂
    exact (measure_union_le _ _).trans (add_le_add h₁ h₂)
  · filter_upwards [h] with z hz
    filter_upwards [hz] with n hn
    show M < panelSize N X n (z n) ∨ A M ≤ |s n (z n)|
    by_cases hle : M < panelSize N X n (z n)
    · exact Or.inl hle
    · exact Or.inr ((hA (le_of_not_gt hle)).trans hn)

/-- On the strict readout face the panel vanishes, so a starred bound is eventually constant. -/
theorem upper_of_starUpper {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) {s : Statistic k d} (h : StarUpper N s) : Upper s := by
  obtain ⟨X, B, hB, h⟩ := h
  have hzero : ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => panelSize N X n (z n)) atTop (𝓝 0) := by
    have hall : ∀ ξ ∈ X, ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => initialLogit N ξ n (z n)) atTop (𝓝 0) :=
      fun ξ _ => initial_zero N hφ hi hs ξ
    filter_upwards [(eventually_all_finset X).2 hall] with z hz
    have h := tendsto_finsetSum X fun ξ hξ => (hz ξ hξ).abs
    simp only [abs_zero, Finset.sum_const_zero] at h
    exact h
  refine ⟨max (B 1) 1, lt_max_of_lt_right one_pos, ?_⟩
  filter_upwards [h, hzero] with z hz hz0
  filter_upwards [hz, hz0.eventually (gt_mem_nhds one_pos)] with n hn hsmall
  simp only [widthScale, neg_zero, Real.rpow_zero, mul_one]
  exact hn.trans ((hB hsmall.le).trans (le_max_left _ _))

/-- Stability on the strict readout face is width-uniform. -/
theorem uniformStable_of_strict [NeZero d] (N : Network k d) (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (h : Stable N) : UniformStable N := by
  have hi := (initial_iff N hφ hne).1 h.1
  have lift {s : Statistic k d} (hs' : StarUpper N s) : UniformUpper N s := by
    obtain ⟨B, _, hB⟩ := upper_of_starUpper hφ hi hs hs'
    exact ⟨fun _ => B, by simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hB⟩
  exact ⟨h.1, fun u t ξ => ⟨fun kind l => lift ((h.2 u t ξ).1 kind l), lift (h.2 u t ξ).2⟩⟩

private theorem starUpper_const_mul (N : Network k d) {s : Statistic k d} (hs : StarUpper N s) (c : ℝ) :
    StarUpper N (fun n z => c * s n z) := by
  obtain ⟨X, B, hB, h⟩ := hs
  refine ⟨X, fun r => |c| * B r, hB.const_mul (abs_nonneg c), ?_⟩
  filter_upwards [h] with z hz
  filter_upwards [hz] with n hn
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left hn (abs_nonneg c)

/-- A stable network bounds each hidden matrix change on its current input. -/
private theorem starUpper_hidden_action (N : Network k d) (hi : N.param.InitStable) (hs : Stable N)
    (u : Routine d) (t : ℕ) (ξ : Input d) (l : Layer k) :
    StarUpper N (fun _ z => Soundness.rms (hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l)) := by
  refine Fin.cases ?_ (fun j => ?_) l
  · have h (n : ℕ) (z : Draw k d n) :
        hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ 0 = change N .pre u t 0 ξ z := by
      funext i
      simp only [hiddenUpdate, Fin.cases_zero, change, vector, Weights.h, Fin.induction_zero,
        Training.hid, Ops.linear_apply, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
    simpa only [h] using (hs.2 u t ξ).1 .pre (0 : Layer k)
  · refine starUpper_mono N (starUpper_add N ((hs.2 u t ξ).1 .pre j.succ)
      (starUpper_const_mul N ((hs.2 u t ξ).1 .post j.castSucc) 8)) ?_
    filter_upwards [initial_hidden_op N.param hi j (d := d)] with z hop
    filter_upwards [hop] with n hW
    let v := initWeights N.param (z n)
    let w := state N u t (z n)
    let dx := change N .post u t j.castSucc ξ (z n)
    let dh := change N .pre u t j.succ ξ (z n)
    let old := fun i => ∑ m, v.hidden j i m * dx m
    have hsplit : hiddenUpdate v w N.act ξ j.succ = fun i => dh i + -old i := by
      funext i
      simp only [dh, old, dx, v, w, hiddenUpdate, Fin.cases_succ, change, vector, Weights.x,
        Weights.h, Fin.induction_succ, Ops.linear_apply, mul_one, Pi.sub_apply, sub_mul, mul_sub,
        Finset.sum_sub_distrib]
      ring
    have hgain : Soundness.rms old ≤ 8 * Soundness.rms dx :=
      Soundness.rms_op_le (by norm_num : (0 : ℝ) ≤ 8) hW dx
    have hneg : Soundness.rms (fun i => -old i) = Soundness.rms old := by
      simp only [Soundness.rms, neg_sq]
    change |Soundness.rms (hiddenUpdate v w N.act ξ j.succ)| ≤ |Soundness.rms dh + 8 * Soundness.rms dx|
    rw [abs_of_nonneg (Soundness.rms_nonneg _), abs_of_nonneg (add_nonneg (Soundness.rms_nonneg _)
      (mul_nonneg (by norm_num) (Soundness.rms_nonneg _))), hsplit]
    exact (Soundness.rms_add_le _ _).trans (by rw [hneg]; linarith only [hgain])

/-- Raise the readout initialization cost by one and lower every hidden step cost by one. -/
private def lifted (p : AbcParam (k + 1)) : AbcParam (k + 1) :=
  ⟨fun j => if j = Fin.last _ then p.a j else p.a j - 1 / 2,
   fun j => if j = Fin.last _ then p.b j + 1 else p.b j + 1 / 2, p.c⟩

private theorem lifted_init (p : AbcParam (k + 1)) (i : Layer k) :
    (lifted p).initCost i.castSucc = p.initCost i.castSucc := by
  simp only [AbcParam.initCost, lifted, (Fin.castSucc_lt_last i).ne, ↓reduceIte]
  ring

private theorem lifted_init_last (p : AbcParam (k + 1)) :
    (lifted p).initCost (Fin.last _) = p.initCost (Fin.last _) + 1 := by
  simp only [AbcParam.initCost, lifted, ↓reduceIte]
  ring

private theorem lifted_step (p : AbcParam (k + 1)) (i : Layer k) :
    (lifted p).stepCost i.castSucc = p.stepCost i.castSucc - 1 := by
  simp only [AbcParam.stepCost, lifted, (Fin.castSucc_lt_last i).ne, ↓reduceIte]
  ring

private theorem lifted_step_last (p : AbcParam (k + 1)) :
    (lifted p).stepCost (Fin.last _) = p.stepCost (Fin.last _) := by
  simp only [AbcParam.stepCost, lifted, ↓reduceIte]

private theorem lifted_bodyCost (p : AbcParam (k + 1)) (i : Layer k) :
    (lifted p).bodyCost i = p.bodyCost i - 1 := by
  simp only [AbcParam.bodyCost, lifted_step]
  ring

private theorem r_eq (p : AbcParam (k + 1)) :
    p.r = min (p.initCost (Fin.last _)) (p.stepCost (Fin.last _)) +
      Finset.univ.inf' Finset.univ_nonempty p.bodyCost := by
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.bodyCost
  unfold AbcParam.r
  refine le_antisymm ((Finset.inf'_le _ (Finset.mem_univ i)).trans_eq ?_)
    ((Finset.le_inf'_iff _ _).2 fun j _ => ?_)
  · rw [hi]
    rfl
  change _ ≤ _ + p.bodyCost j
  linarith only [Finset.inf'_le p.bodyCost (Finset.mem_univ j)]

/-- The first hidden rate is the readout initialization cost plus the smallest body cost. -/
private theorem firstBodyRate_eq (p : AbcParam (k + 1)) :
    firstBodyRate p = p.initCost (Fin.last _) + Finset.univ.inf' Finset.univ_nonempty p.bodyCost := by
  change p.r + (p.initCost (Fin.last _) - min (p.initCost (Fin.last _)) (p.stepCost (Fin.last _))) = _
  rw [r_eq]
  ring

private theorem lifted_firstBodyRate (p : AbcParam (k + 1)) : firstBodyRate (lifted p) = firstBodyRate p := by
  have hinf : Finset.univ.inf' Finset.univ_nonempty (lifted p).bodyCost =
      Finset.univ.inf' Finset.univ_nonempty p.bodyCost - 1 := by
    obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.bodyCost
    refine le_antisymm ((Finset.inf'_le _ (Finset.mem_univ i)).trans_eq (by rw [lifted_bodyCost, hi]))
      ((Finset.le_inf'_iff _ _).2 fun j _ => ?_)
    rw [lifted_bodyCost]
    linarith only [Finset.inf'_le p.bodyCost (Finset.mem_univ j)]
  rw [firstBodyRate_eq, firstBodyRate_eq, lifted_init_last, hinf]
  ring

/-- Weights with equal matrices have equal preactivations. -/
private theorem h_congr {n : ℕ} {v v' : Weights k d n} (hi : v.input = v'.input) (hh : v.hidden = v'.hidden)
    (φ : ℝ → ℝ) (ξ : Input d) (l : Layer k) : v.h φ ξ l = v'.h φ ξ l := by
  obtain ⟨_, _, _⟩ := v
  obtain ⟨_, _, _⟩ := v'
  simp only at hi hh
  subst hi hh
  rfl

private theorem hiddenUpdate_congr {n : ℕ} {v v' w w' : Weights k d n} (hv : v.input = v'.input)
    (hv' : v.hidden = v'.hidden) (hw : w.input = w'.input) (hw' : w.hidden = w'.hidden) (φ : ℝ → ℝ)
    (ξ : Input d) (l : Layer k) : hiddenUpdate v w φ ξ l = hiddenUpdate v' w' φ ξ l := by
  obtain ⟨_, _, _⟩ := v
  obtain ⟨_, _, _⟩ := v'
  obtain ⟨_, _, _⟩ := w
  obtain ⟨_, _, _⟩ := w'
  simp only at hv hv' hw hw'
  subst hv hv' hw hw'
  rfl

/-- One linear-loss step commutes with scaling the readout by `c` and each hidden step size by `c⁻¹`. -/
private theorem step_scale (p p' : AbcParam (k + 1)) (φ : ℝ → ℝ) (u : Routine d) (hl : u.loss 0 = id)
    {n : ℕ} {v v' : Weights k d n} (c : ℝ) (hvi : v.input = v'.input) (hvh : v.hidden = v'.hidden)
    (hread : ∀ i, v.readout i = c * v'.readout i)
    (hrate : ∀ l : Layer k, widthScale n (p.stepCost l.castSucc) * c = widthScale n (p'.stepCost l.castSucc))
    (hlast : p.stepCost (Fin.last _) = p'.stepCost (Fin.last _)) :
    (v.step φ p u 0).input = (v'.step φ p' u 0).input ∧ (v.step φ p u 0).hidden = (v'.step φ p' u 0).hidden ∧
      ∀ i, (v.step φ p u 0).readout i - v.readout i = (v'.step φ p' u 0).readout i - v'.readout i := by
  have hh (ξ : Input d) (l : Layer k) (i : Fin n) : v.h φ ξ l i = v'.h φ ξ l i :=
    congrFun (h_congr hvi hvh φ ξ l) i
  have hvi' (i : Fin n) (j : Fin d) : v.input i j = v'.input i j := by rw [hvi]
  have hvh' (j : Fin k) (i a : Fin n) : v.hidden j i a = v'.hidden j i a := by rw [hvh]
  have hb (ξ : Input d) (l : Layer k) (i : Fin n) : v.back φ ξ l i = c * v'.back φ ξ l i := by
    induction l using Fin.reverseInduction generalizing i
    · simp only [Weights.back, Fin.reverseInduction_last, hread, hh]
      ring
    · rename_i j ih
      have e (w : Weights k d n) : w.back φ ξ j.castSucc i =
          Ops.linearT 1 (w.hidden j) (w.back φ ξ j.succ) i * deriv φ (w.h φ ξ j.castSucc i) := by
        rw [Weights.back, Fin.reverseInduction_castSucc]
        rfl
      rw [e, e, show v.back φ ξ j.succ = fun i => c * v'.back φ ξ j.succ i from funext ih,
        Ops.linearT_smul, hvh, hh]
      ring
  refine ⟨?_, ?_, fun i => ?_⟩
  · funext i j
    simp only [Weights.step, hl, deriv_id, hb, hvi', ← hrate 0]
    ring
  · funext j i a
    simp only [Weights.step, hl, deriv_id, hb, hvh', Weights.x, hh, ← hrate j.succ]
    ring
  · simp only [Weights.step, hl, deriv_id, Weights.x, hh, hlast]
    ring

/-- With a linear first loss, `p` and `lifted p` share every input and hidden matrix after one step on the same draw (the readouts differ by a factor n at init, with equal increments). -/
private theorem lifted_matrices (p : AbcParam (k + 1)) (φ : ℝ → ℝ) (u : Routine d) (hl : u.loss 0 = id)
    {n : ℕ} (hn : 0 < n) (z : Draw k d n) :
    (initWeights p z).input = (initWeights (lifted p) z).input ∧
      (initWeights p z).hidden = (initWeights (lifted p) z).hidden ∧
      (trajectory p φ u z 1).input = (trajectory (lifted p) φ u z 1).input ∧
      (trajectory p φ u z 1).hidden = (trajectory (lifted p) φ u z 1).hidden := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hpow (e : ℝ) : widthScale n (e - 1) = widthScale n e * n := by
    simp only [widthScale, show -(e - 1) = -e + 1 by ring, Real.rpow_add hn', Real.rpow_one]
  have h0 : (lifted p).initCost 0 = p.initCost 0 := by simpa only [Fin.castSucc_zero] using lifted_init p 0
  have hvi : (initWeights p z).input = (initWeights (lifted p) z).input := by
    funext i j
    simp only [initWeights, h0]
  have hvh : (initWeights p z).hidden = (initWeights (lifted p) z).hidden := by
    funext l i j
    simp only [initWeights, lifted_init]
  have hread (i : Fin n) : (initWeights p z).readout i = n * (initWeights (lifted p) z).readout i := by
    have hs : widthScale n (p.initCost (Fin.last _)) =
        widthScale n (p.initCost (Fin.last _) + 1) * n := by simpa using hpow (p.initCost (Fin.last _) + 1)
    simp only [initWeights, lifted_init_last, hs]
    ring
  obtain ⟨hwi, hwh, _⟩ := step_scale p (lifted p) φ u hl (n : ℝ) hvi hvh hread
    (fun l => by rw [lifted_step, hpow]) (lifted_step_last p).symm
  exact ⟨hvi, hvh, hwi, hwh⟩

/-- On the Gaussian readout face a parametrization violating the printed inequalities is unstable: the
first linear-loss step of `lifted p` blows up almost surely, and the bounded initial panel forbids it. -/
private theorem not_stable_of_boundary (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hb : p.initCost (Fin.last _) = 1 / 2) (hp : ¬ p.Pseudostable) :
    ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  have hi' : (lifted p).InitStable :=
    ⟨fun i => (lifted_init p i).trans (hi.1 i), by rw [lifted_init_last]; linarith only [hi.2]⟩
  have hs' : 1 / 2 < (lifted p).initCost (Fin.last _) := by
    rw [lifted_init_last]
    linarith only [hi.2]
  have hbody (i : Layer k) : (lifted p).initCost (Fin.last _) + (lifted p).bodyCost i =
      p.initCost (Fin.last _) + p.bodyCost i := by
    rw [lifted_init_last, lifted_bodyCost]
    ring
  by_cases immediate : ∃ i, p.initCost (Fin.last _) + p.bodyCost i < 0
  · obtain ⟨l, hl, hprev⟩ := first_negative_layer (fun i => p.initCost (Fin.last _) + p.bodyCost i) immediate
    filter_upwards [smooth_paper, supercritical_action_lower (lifted p) d hi' hs' 1 _ l (Or.inl ⟨rfl, rfl⟩)
      (fun j hj => by rw [hbody]; exact hprev j hj) (by rw [hbody]; exact hl)] with φ hφ hw
    obtain ⟨ξ, u, _, hu, _, A, hA, hlow⟩ := hw
    intro hst
    apply StarUpper.not_unbounded hφ hi (starUpper_hidden_action (model p d φ) hi hst u 1 ξ l)
    intro C
    filter_upwards [hlow] with z hz
    filter_upwards [hz, width_multiple_gt hA hl C, eventually_gt_atTop (0 : ℕ)] with n hn hC hn0
    rw [hbody l] at hn
    obtain ⟨hvi, hvh, hwi, hwh⟩ := lifted_matrices p φ u (hu 0).2 hn0 (z n)
    exact hC.trans_le (hn.trans_eq (congrArg (fun v => |Soundness.rms v|)
      (hiddenUpdate_congr hvi hvh hwi hwh φ ξ l).symm))
  · have hfirst (i : Layer k) : 0 ≤ p.initCost (Fin.last _) + p.bodyCost i :=
      le_of_not_gt fun h => immediate ⟨i, h⟩
    have hE : 0 ≤ firstBodyRate p := by
      rw [firstBodyRate_eq]
      have h := (Finset.le_inf'_iff Finset.univ_nonempty p.bodyCost).2
        (fun i _ => (by linarith only [hfirst i] : -p.initCost (Fin.last _) ≤ p.bodyCost i))
      linarith only [h]
    have hbad : p.stepCost (Fin.last _) - 1 < 0 ∨ p.initCost (Fin.last _) + firstBodyRate p - 1 < 0 := by
      by_contra! h
      have hq : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _) := by linarith only [hb, h.1]
      have hr : p.r = firstBodyRate p := by rw [firstBodyRate_eq, r_eq, min_eq_left hq]
      exact hp ⟨hi, show 0 ≤ p.r by rw [hr]; exact hE, by linarith only [h.1], by linarith only [h.2, hr]⟩
    have he' : 0 ≤ firstBodyRate (lifted p) := by rw [lifted_firstBodyRate]; exact hE
    filter_upwards [smooth_paper, first_probe_overlaps (lifted p) d hi' hs' he'] with φ hφ hw
    obtain ⟨ξ, u, A, B, _, hx, hloss, hη, hA, hB, hrows⟩ := hw
    let N := model p d φ
    have growth (C : ℝ) : ∀ᶠ n in atTop, C < u.η * A * widthScale n (p.stepCost (Fin.last _) - 1) +
        B * widthScale n (p.initCost (Fin.last _) + firstBodyRate p - 1) := by
      rcases hbad with h | h
      · filter_upwards [width_multiple_gt (mul_pos hη hA) h C] with n hn
        have hQ : 0 ≤ widthScale n (p.initCost (Fin.last _) + firstBodyRate p - 1) :=
          Real.rpow_nonneg (Nat.cast_nonneg n) _
        linarith only [hn, mul_nonneg hB.le hQ]
      · filter_upwards [width_multiple_gt hB h C] with n hn
        have hP : 0 ≤ widthScale n (p.stepCost (Fin.last _) - 1) := Real.rpow_nonneg (Nat.cast_nonneg n) _
        linarith only [hn, mul_nonneg (mul_pos hη hA).le hP]
    intro hst
    have hdiff : StarUpper N (fun n z => |logits N u 1 ξ n z| + |initialLogit N ξ n z|) := by
      have habs {t : Statistic k d} (ht : StarUpper N t) : StarUpper N (fun n z => |t n z|) :=
        starUpper_mono N ht (ae_of_all _ fun _ => Eventually.of_forall fun _ => (abs_abs _).le)
      exact starUpper_add N (habs (hst.2 u 1 ξ).2) (habs (starUpper_initialLogit N ξ))
    apply StarUpper.not_unbounded hφ hi (starUpper_mono N hdiff (s := fun n z =>
      logits N u 1 ξ n z - initialLogit N ξ n z) (ae_of_all _ fun _ => Eventually.of_forall fun _ =>
        (abs_sub _ _).trans (le_abs_self _)))
    intro C
    filter_upwards [hrows] with z hz
    filter_upwards [hz, growth C, eventually_gt_atTop (0 : ℕ)] with n hn hC hn0
    show C < |logits N u 1 ξ n (z n) - initialLogit N ξ n (z n)|
    obtain ⟨hvi, hvh, hwi, hwh⟩ := lifted_matrices p φ u hloss hn0 (z n)
    let x := (initWeights p (z n)).x φ ξ (Fin.last k)
    let y := (state N u 1 (z n)).x φ ξ (Fin.last k)
    have hxe : (initWeights (lifted p) (z n)).x φ ξ (Fin.last k) = x := by
      funext i
      exact congrArg φ (congrFun (h_congr hvi hvh φ ξ (Fin.last k)) i).symm
    have hye : (state (model (lifted p) d φ) u 1 (z n)).x φ ξ (Fin.last k) = y := by
      funext i
      exact congrArg φ (congrFun (h_congr hwi hwh φ ξ (Fin.last k)) i).symm
    obtain ⟨h₁, h₂⟩ := hn
    rw [hxe, hye] at h₁
    rw [hxe, hye, lifted_firstBodyRate] at h₂
    have hlog := first_logit_split N u ξ hx hloss (firstBodyRate p) hn0 (z n)
    change logits N u 1 ξ n (z n) - initialLogit N ξ n (z n) =
      -(u.η * widthScale n (p.stepCost (Fin.last _) - 1)) * Training.gram x y +
      widthScale n (p.initCost (Fin.last _) + firstBodyRate p - 1) *
        Training.gram (Training.ve (z n).1) (fun i => (y i - x i) / widthScale n (firstBodyRate p)) at hlog
    have hP : 0 ≤ widthScale n (p.stepCost (Fin.last _) - 1) := Real.rpow_nonneg (Nat.cast_nonneg n) _
    have hQ : 0 ≤ widthScale n (p.initCost (Fin.last _) + firstBodyRate p - 1) :=
      Real.rpow_nonneg (Nat.cast_nonneg n) _
    have hu := mul_le_mul_of_nonneg_left h₁ (mul_nonneg hη.le hP)
    have ho := mul_le_mul_of_nonneg_left h₂ hQ
    linarith only [hC, hu, ho, hlog, neg_le_abs (logits N u 1 ξ n (z n) - initialLogit N ξ n (z n))]

/-- TP4 Thm 3.3: stable iff the printed inequalities hold, including a_{L+1}+b_{L+1} = 1/2
[TP4:685–702, MP:56–75, 384–409]. -/
theorem stable_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔ p.Pseudostable := by
  by_cases hp : p.Pseudostable
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    exact iff_of_true (stable_of_pseudostable _ hφ ha.1 hp) hp
  by_cases hi : p.InitStable
  · rcases lt_or_eq_of_le hi.2 with hs | hb
    · filter_upwards [smooth_paper, activation_witnesses, uniform_stability_iff p d] with φ hφ ha hu
      exact iff_of_false (fun h => hp (hu.1 (uniformStable_of_strict _ hφ ha.1 hs h)).1) hp
    · filter_upwards [not_stable_of_boundary p d hi hb.symm hp] with φ h
      exact iff_of_false h hp
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    exact iff_of_false (fun h => hi ((initial_iff _ hφ ha.1).1 h.1)) hp

/-- TP4 Thm 3.6 on the last layer: starred feature learning and feature-kernel evolution occur iff r = 0
[TP4:720–732, MP:89–128]. -/
theorem feature_learning_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, ∀ o, Moves (model p d φ) .post o (Fin.last k) ↔ p.r = 0 := by
  by_cases hr : p.r = 0
  · filter_upwards [moves_of_zero_prefix p d hp (Fin.last k) (by rw [prefixRate_last]; exact hr)] with φ hw
    exact fun o => iff_of_true (hw .post o).2 hr
  have hpos := lt_of_le_of_ne hp.2.1 (Ne.symm hr)
  filter_upwards [smooth_paper] with φ hφ
  let N := model p d φ
  intro o
  refine iff_of_false ?_ hr
  cases o with
  | displacement =>
    rintro ⟨u, t, _, ξ, h⟩
    refine StarLower.not_of_tails hφ hp.1 (fun ε hε => ?_) h
    simpa only [abs_of_nonneg (Soundness.rms_nonneg _)] using
      (positive_r_no_learning N hφ hp hpos).1 .post u t (Fin.last k) ξ ε hε
  | kernel =>
    rintro ⟨u, t, _, ξ, ζ, h⟩
    refine StarLower.not_of_tails hφ hp.1 (fun ε hε => ?_) h
    simpa only [sub_zero] using gramChange_vanishes N hφ hp hpos .post (Fin.last k) u t ξ ζ ε hε

/-- Kernel dynamics and starred last-layer feature learning are exclusive and exhaustive [MP:183–185]. -/
theorem dynamical_dichotomy (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Nontrivial N → (Moves N .post .displacement (Fin.last k) ∨ KernelRegime N) ∧
        ¬ (Moves N .post .displacement (Fin.last k) ∧ KernelRegime N) := by
  filter_upwards [feature_learning_iff p d hp, kernel_regime_iff p d hp] with φ hm hk
  change Nontrivial (model p d φ) → _
  intro nt
  rw [hm .displacement, hk nt]
  exact ⟨(eq_or_lt_of_le hp.2.1).imp Eq.symm id, fun h => (ne_of_gt h.2) h.1⟩

end TensorEngine.TP4Class.Analytic
