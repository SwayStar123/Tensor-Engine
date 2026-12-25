/- Grid transfer (`Transfer.grid_transfer`, `grid_transfer_width`) on the traced SGD network: for a certificate
   passing `trainCheck`, the loss's inputs at the SGD iterates converge at every base-constant setting
   (`train_logit_converge`, from the master theorem on the trained tape), so base constants tuned on a finite grid at
   width n are, off an event whose probability lies in the rate ideal, within γ of the grid's best for the
   infinite-width loss (`sgd_grid_transfer`) and at another width (`sgd_grid_transfer_width`). The trained tape's
   pivots and `NoKink` are hypotheses per grid point; one step (T = 2) discharges them from the program's boolean
   checks (`sgd_grid_transfer_two`). -/
import TensorEngine.Proofs.Core.NetsorTrainKink
import TensorEngine.Proofs.Transfer

open MeasureTheory Filter TensorEngine.Programs TensorEngine.Rate TensorEngine.Programs.GenX.ParamControlled
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

variable {c : Cert} {p : Prog} {μ : Model} {T : ℕ}

/-! ### The loss's input reads moments only, through no kink -/

theorem kinked_addAll (u m : ℕ → ℝ) (r : ℕ) (b : Term) (l : List Term) :
    (addAll b l).Kinked μ u m r ↔ b.Kinked μ u m r ∨ ∃ e ∈ l, e.Kinked μ u m r := by
  induction l generalizing b with
  | nil => simp [addAll]
  | cons x l ih =>
    simp only [addAll, List.foldl_cons] at ih ⊢
    rw [ih]
    simp only [Term.Kinked, List.mem_cons, exists_eq_or_imp, or_assoc]

/-- The readout at a step has a kink only if an earlier step's loss input has. -/
theorem Prog.yv_not_kinked (p : Prog) (μ : Model) (d T t : ℕ) (m : ℕ → ℝ)
    (ih : ∀ s < t, ∀ u r, ¬(p.logit d T s).Kinked μ u m r) (u : ℕ → ℝ) (r : ℕ) : ¬(p.yv d T t).Kinked μ u m r := by
  rw [Prog.yv, Prog.yAt, kinked_addAll]
  rintro (h | ⟨e, he, h⟩)
  · exact h
  · obtain ⟨s, rfl⟩ := (List.mem_ofFn' _ _).1 he
    simp only [Term.Kinked, rate2, or_false, false_or] at h
    obtain ⟨r', h⟩ := h
    exact ih s s.2 _ _ h

/-- The loss's input at a step reads no relu VJP: it has no kink. -/
theorem Prog.logit_not_kinked (p : Prog) (μ : Model) (d T : ℕ) (m : ℕ → ℝ) :
    ∀ t u r, ¬(p.logit d T t).Kinked μ u m r := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro u r
    rw [Prog.logit_eq, kinked_addAll]
    rintro (h | ⟨e, he, h⟩)
    · exact p.yv_not_kinked μ d T t m ih u r (by simpa only [Term.Kinked, false_or] using h)
    · unfold Prog.biasSteps at he
      split at he
      · obtain ⟨s, rfl⟩ := (List.mem_ofFn' _ _).1 he
        simp only [Term.Kinked, rate2, or_false, false_or] at h
        obtain ⟨r', h⟩ := h
        exact ih s s.2 _ _ h
      · simp at he

/-- The readout at a step reads moments only. -/
theorem Prog.yv_eval_rows (p : Prog) (μ : Model) (d T t : ℕ) (u u' m : ℕ → ℝ) (r : ℕ) :
    (p.yv d T t).eval μ u m r = (p.yv d T t).eval μ u' m r := by
  rw [Prog.yv, Prog.yAt, eval_addAll_ofFn, eval_addAll_ofFn]
  simp only [Term.eval, rate2]

/-- The loss's input at a step reads moments only. -/
theorem Prog.logit_eval_rows (p : Prog) (μ : Model) (d T t : ℕ) (u u' m : ℕ → ℝ) (r : ℕ) :
    (p.logit d T t).eval μ u m r = (p.logit d T t).eval μ u' m r := by
  have hy := p.yv_eval_rows μ d T t u u' m r
  rw [Prog.logit_eq]
  unfold Prog.biasSteps
  split
  · rw [eval_addAll_ofFn, eval_addAll_ofFn]
    simp only [Term.eval, rate2, hy]
  · simp only [addAll, List.foldl_nil, Term.eval, hy]

/-! ### The loss's inputs along the run, and their limits -/

/-- The loss's inputs κ y_t + b at the SGD iterates `t < T` from the start `Prog.start` of draw `W`. -/
def Prog.sgdLogits (p : Prog) (μ : Model) (T : ℕ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (t : Fin T)
    (r : Fin μ.dOut) : ℝ :=
  p.logitAt noZero μ (p.sgd noZero μ (p.start μ W) t) r

/-- Their infinite-width limits: the trained tape's loss inputs read at its limit moments. -/
def Prog.limLogits (p : Prog) (μ : Model) (T : ℕ) (t : Fin T) (r : Fin μ.dOut) : ℝ :=
  (p.logit μ.dOut T t).eval μ (fun _ => 0)
    (coord fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) =>
      ((p.train p.zeroVec μ.dOut T).denote μ).mstar b) r

/-- The trained tape's loss input at step `t < T` is the network's at the t-th SGD iterate, at positive width. -/
theorem train_logit_sound (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {n : ℕ} (hn : 0 < n)
    (W : Idx (p.matrices μ) n → ℝ) {t : ℕ} (htT : t < T) (u : ℕ → ℝ) (r : Fin μ.dOut) :
    (p.logit μ.dOut T t).eval μ u (p.trainMom p.zeroVec T W) r =
      p.logitAt noZero μ (p.sgd noZero μ (p.start μ W) t) r := by
  have hg := compile_good hc (trainCheck_plain hk)
  have h := ((p.train_agrees (W := p.start μ W) hg (fun k hk' => trainCheck_first hk hk') (p.biasAt_start μ W) t
    htT).1 u r).2 hn
  rwa [(p.train_start hg μ T W).2] at h

/-- A kink-free term of the trained tape's moments alone, read at the tape's moments, converges to its value at the
    limit moments; `X` is any family equal to it at positive widths. -/
theorem train_term_converge {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hnk : (p.train p.zeroVec μ.dOut T).NoKink μ)
    (hP : ((p.train p.zeroVec μ.dOut T).denote μ).pivots I ((p.train p.zeroVec μ.dOut T).denote μ).K) (e : Term)
    (r : ℕ) (hek : ∀ u m, ¬e.Kinked μ u m r) (heu : ∀ u m, e.eval μ u m r = e.eval μ (fun _ => 0) m r)
    {X : ∀ n, (Idx (p.matrices μ) n → ℝ) → ℝ}
    (hX : ∀ n, 0 < n → ∀ W, X n W = e.eval μ (fun _ => 0) (p.trainMom p.zeroVec T W) r) :
    CvI I (matsLaw (p.matrices μ)) X (e.eval μ (fun _ => 0)
      (coord fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) =>
        ((p.train p.zeroVec μ.dOut T).denote μ).mstar b) r) := by
  obtain ⟨_, h⟩ := master hI ((p.train p.zeroVec μ.dOut T).denote μ)
    ((p.train p.zeroVec μ.dOut T).classALoc hℓ hnk) le_rfl hP
  have h := h _ (Term.localRegAt μ hℓ e r
    (fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) => ((p.train p.zeroVec μ.dOut T).denote μ).mstar b)
    (z := ((p.train p.zeroVec μ.dOut T).denote μ).row ((p.train p.zeroVec μ.dOut T).denote μ).K)
    (Eventually.of_forall fun _ => hek _ _))
  simp only [heu, integral_const, probReal_univ, one_smul] at h
  have h' : CvI I (matsLaw (p.matrices μ)) (fun n (W : Idx (p.matrices μ) n → ℝ) =>
      (∑ _i : Fin n, e.eval μ (fun _ => 0) (p.trainMom p.zeroVec T W) r) / n) _ := h
  intro ε hε
  refine hI.mono_eventually (fun _ => prob_le_one) ((eventually_gt_atTop 0).mono fun n hn => le_of_eq ?_) (h' ε hε)
  refine congrArg _ (Set.ext fun W => ?_)
  show (ε ≤ |X n W - _|) ↔ (ε ≤ |(∑ _i : Fin n, e.eval μ (fun _ => 0) (p.trainMom p.zeroVec T W) r) / n - _|)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 hn.ne'), hX n hn W]

/-- **The network's outputs along the SGD run converge**, at rate ideal `I`, to the trained tape's limits, under the
    tape's pivot premise and `NoKink` and continuity of ℓ′. -/
theorem train_out_converge (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}
    (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (hnk : (p.train p.zeroVec μ.dOut T).NoKink μ)
    (hP : ((p.train p.zeroVec μ.dOut T).denote μ).pivots I ((p.train p.zeroVec μ.dOut T).denote μ).K) {t : ℕ}
    (htT : t < T) (r : Fin μ.dOut) :
    CvI I (matsLaw (p.matrices μ))
      (fun _ W => p.out noZero (p.model μ (p.sgd noZero μ (p.start μ W) t)) (p.sgd noZero μ (p.start μ W) t) r)
      ((p.yv μ.dOut T t).eval μ (fun _ => 0)
        (coord fun b : Fin (((p.train p.zeroVec μ.dOut T).denote μ).K + 1) =>
          ((p.train p.zeroVec μ.dOut T).denote μ).mstar b) r) :=
  train_term_converge hI hℓ hnk hP _ r
    (fun u m => p.yv_not_kinked μ μ.dOut T t m (fun s _ => p.logit_not_kinked μ μ.dOut T m s) u r)
    (fun u m => p.yv_eval_rows μ μ.dOut T t u _ m r) fun _ _ W => (train_out_sound hc hk W htT _ r).symm

/-- **The loss's inputs along the SGD run converge** to theirs. -/
theorem train_logit_converge (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}
    (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (hnk : (p.train p.zeroVec μ.dOut T).NoKink μ)
    (hP : ((p.train p.zeroVec μ.dOut T).denote μ).pivots I ((p.train p.zeroVec μ.dOut T).denote μ).K) (t : Fin T)
    (r : Fin μ.dOut) :
    CvI I (matsLaw (p.matrices μ)) (fun _ W => p.sgdLogits μ T W t r) (p.limLogits μ T t r) :=
  train_term_converge hI hℓ hnk hP _ r (fun u m => p.logit_not_kinked μ μ.dOut T m t u r)
    (fun u m => p.logit_eval_rows μ μ.dOut T t u _ m r) fun _ hn W => (train_logit_sound hc hk hn W t.2 _ r).symm

/-- **A continuous functional of the loss's inputs along the run converges** to its value at their limits. -/
theorem train_functional_converge (hc : compile c = .ok p) (hk : trainCheck c p = .ok ())
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (hnk : (p.train p.zeroVec μ.dOut T).NoKink μ)
    (hP : ((p.train p.zeroVec μ.dOut T).denote μ).pivots I ((p.train p.zeroVec μ.dOut T).denote μ).K)
    (Φ : (Fin T → Fin μ.dOut → ℝ) → ℝ) (hΦ : ContinuousAt Φ (p.limLogits μ T)) :
    CvI I (matsLaw (p.matrices μ)) (fun _ W => Φ (p.sgdLogits μ T W)) (Φ (p.limLogits μ T)) :=
  CvI.comp_pi hI.toRateClosed (κ := Fin T × Fin μ.dOut) (X := fun x _ W => p.sgdLogits μ T W x.1 x.2)
    (a := fun x => p.limLogits μ T x.1 x.2) (fun x => train_logit_converge hc hk hI hℓ hnk hP x.1 x.2)
    (fun v => Φ fun t r => v (t, r))
    (ContinuousAt.comp (f := fun v : Fin T × Fin μ.dOut → ℝ => fun t r => v (t, r)) hΦ
      (continuous_pi fun t => continuous_pi fun r => continuous_apply (t, r)).continuousAt)

/-! ### Tuning the base constants on a finite grid -/

/-- **Grid transfer for the traced SGD network.** A certificate passing `trainCheck` compiled to `p` (single-example
    full-batch gradient descent, `train_sound`; that `plain` is SGD is `trainCheck`'s trusted premise), a finite grid
    of base constants (κ, η) (`Model.rescale`: per-parameter multiplier and learning-rate constants, the step being
    κ²η), and any functional `Φ`, continuous at each grid point's limit, of the training example's loss inputs at the
    SGD iterates t < T (T - 1 steps; the reader's loss, not derived from ℓ′, with no held-out input): whichever grid
    point `w` is within ε of the grid's best at width `n`, on the draw `W` shared by the grid, is, off an event whose
    probability lies in the rate ideal (`ProbRate`: in probability, with no finite-width constant), within γ of the
    grid's best for the infinite-width `Φ`, for every γ > ε. Content starts at T = 2: the iterate-0 limits are 0 at
    every grid point; that the limits differ across the grid is not proved here. Hypotheses per grid point: the
    trained tape's pivots and `NoKink` (open for T ≥ 3, todo O34). -/
theorem sgd_grid_transfer (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ}
    (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) {G : Type*} (grid : Finset G)
    (κ η : G → ℕ → ℝ) (hnk : ∀ g ∈ grid, (p.train p.zeroVec μ.dOut T).NoKink (μ.rescale (κ g) (η g)))
    (hP : ∀ g ∈ grid, ((p.train p.zeroVec μ.dOut T).denote (μ.rescale (κ g) (η g))).pivots I
      ((p.train p.zeroVec μ.dOut T).denote (μ.rescale (κ g) (η g))).K)
    (Φ : (Fin T → Fin μ.dOut → ℝ) → ℝ) (hΦ : ∀ g ∈ grid, ContinuousAt Φ (p.limLogits (μ.rescale (κ g) (η g)) T))
    {γ ε : ℝ} (hεγ : ε < γ) {w : ∀ n, (Idx (p.matrices μ) n → ℝ) → G} (hw : ∀ n W, w n W ∈ grid)
    (hmin : ∀ n W, ∀ g ∈ grid, Φ (p.sgdLogits (μ.rescale (κ (w n W)) (η (w n W))) T W) ≤
      Φ (p.sgdLogits (μ.rescale (κ g) (η g)) T W) + ε) :
    I fun n => matsLaw (p.matrices μ) n {W | ∃ g ∈ grid, Φ (p.limLogits (μ.rescale (κ g) (η g)) T) + γ ≤
      Φ (p.limLogits (μ.rescale (κ (w n W)) (η (w n W))) T)} :=
  Transfer.grid_transfer hI.toRateClosed grid (μ := matsLaw (p.matrices μ))
    (Lhat := fun g _ W => Φ (p.sgdLogits (μ.rescale (κ g) (η g)) T W))
    (Linf := fun g => Φ (p.limLogits (μ.rescale (κ g) (η g)) T))
    (fun g hg => train_functional_converge (μ := μ.rescale (κ g) (η g)) hc hk hI hℓ (hnk g hg) (hP g hg) Φ (hΦ g hg))
    hεγ hw hmin

/-- **Tune at width n, use at width N.** Under `sgd_grid_transfer`'s hypotheses there is `a` in the rate ideal with:
    for any coupling `P` of the two widths' draws, the grid point tuned at width `n` is γ-suboptimal on the grid for
    the width-N network's `Φ` with probability at most a n + a N. -/
theorem sgd_grid_transfer_width (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop}
    {s : ℕ} (hI : RateIdeal I s) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) {G : Type*} (grid : Finset G)
    (κ η : G → ℕ → ℝ) (hnk : ∀ g ∈ grid, (p.train p.zeroVec μ.dOut T).NoKink (μ.rescale (κ g) (η g)))
    (hP : ∀ g ∈ grid, ((p.train p.zeroVec μ.dOut T).denote (μ.rescale (κ g) (η g))).pivots I
      ((p.train p.zeroVec μ.dOut T).denote (μ.rescale (κ g) (η g))).K)
    (Φ : (Fin T → Fin μ.dOut → ℝ) → ℝ) (hΦ : ∀ g ∈ grid, ContinuousAt Φ (p.limLogits (μ.rescale (κ g) (η g)) T))
    {γ ε : ℝ} (hεγ : ε < γ) {w : ∀ n, (Idx (p.matrices μ) n → ℝ) → G} (hw : ∀ n W, w n W ∈ grid)
    (hmin : ∀ n W, ∀ g ∈ grid, Φ (p.sgdLogits (μ.rescale (κ (w n W)) (η (w n W))) T W) ≤
      Φ (p.sgdLogits (μ.rescale (κ g) (η g)) T W) + ε) :
    ∃ a : ℕ → ℝ≥0∞, I a ∧ ∀ (n N : ℕ) (P : Measure ((Idx (p.matrices μ) n → ℝ) × (Idx (p.matrices μ) N → ℝ))),
      P.map Prod.fst = matsLaw (p.matrices μ) n → P.map Prod.snd = matsLaw (p.matrices μ) N →
      P {q | ∃ g ∈ grid, Φ (p.sgdLogits (μ.rescale (κ g) (η g)) T q.2) + γ ≤
        Φ (p.sgdLogits (μ.rescale (κ (w n q.1)) (η (w n q.1))) T q.2)} ≤ a n + a N :=
  Transfer.grid_transfer_width hI.toRateClosed grid (μ := matsLaw (p.matrices μ))
    (Lhat := fun g _ W => Φ (p.sgdLogits (μ.rescale (κ g) (η g)) T W))
    (Linf := fun g => Φ (p.limLogits (μ.rescale (κ g) (η g)) T))
    (fun g hg => train_functional_converge (μ := μ.rescale (κ g) (η g)) hc hk hI hℓ (hnk g hg) (hP g hg) Φ (hΦ g hg))
    hεγ hw hmin

/-- **One SGD step, from the program's boolean checks.** At T = 2 the pivots and `NoKink` follow from the checks the
    core's witness deciders run (`unshared`, `gaussFwd`, `kinkFree`, `trainKinkFresh`, `bwdOk`, `fwdFresh`), nonzero
    multipliers and positive learning rates at each grid point, and ℓ′ continuous and nonzero at the zero readout
    (which fails when the target is already fit there). -/
theorem sgd_grid_transfer_two (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) {I : (ℕ → ℝ≥0∞) → Prop}
    {s : ℕ} (hI : RateIdeal I s) {G : Type*} (grid : Finset G) (κ η : G → ℕ → ℝ) (hU : p.unshared = true)
    (hGF : p.atInit.gaussFwd = true) (hK : p.atInit.kinkFree = true) (hKF : p.trainKinkFresh = true)
    (hB : ∀ j < p.instrs.length, p.forward ≤ j → p.atInit.bwdOk j = true) (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (hκη : ∀ g ∈ grid, ∀ q < p.params.length, κ g q ≠ 0 ∧ 0 < η g q)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (h0 : ∃ r, μ.loss (fun _ => 0) r ≠ 0)
    (Φ : (Fin 2 → Fin μ.dOut → ℝ) → ℝ) (hΦ : ∀ g ∈ grid, ContinuousAt Φ (p.limLogits (μ.rescale (κ g) (η g)) 2))
    {γ ε : ℝ} (hεγ : ε < γ) {w : ∀ n, (Idx (p.matrices μ) n → ℝ) → G} (hw : ∀ n W, w n W ∈ grid)
    (hmin : ∀ n W, ∀ g ∈ grid, Φ (p.sgdLogits (μ.rescale (κ (w n W)) (η (w n W))) 2 W) ≤
      Φ (p.sgdLogits (μ.rescale (κ g) (η g)) 2 W) + ε) :
    I fun n => matsLaw (p.matrices μ) n {W | ∃ g ∈ grid, Φ (p.limLogits (μ.rescale (κ g) (η g)) 2) + γ ≤
      Φ (p.limLogits (μ.rescale (κ (w n W)) (η (w n W))) 2)} := by
  have hE : ∀ g ∈ grid, p.Env (μ.rescale (κ g) (η g)) := fun g hg =>
    ⟨hU, hGF, Expr.vjpFree_init (Prog.kinkFree_iff.1 hK).2.1, compile_good hc (Prog.unshared_plain hU),
      fun q hq => (hκη g hg q hq).1, hℓ, Prog.noKink hU hK fun q hq => (hκη g hg q hq).1, h0⟩
  exact sgd_grid_transfer hc hk hI hℓ grid κ η
    (fun g hg => Prog.train_noKink (hE g hg) hK hKF hfr (Or.inl fun q hq => (hκη g hg q hq).2))
    (fun g hg => Prog.train_pivots (hE g hg) hB hfr
      (Prog.rateNondeg_of_sign (hE g hg).kappa (Or.inl fun q hq => (hκη g hg q hq).2)) hI)
    Φ hΦ hεγ hw hmin

end TensorEngine.Core.Netsor
