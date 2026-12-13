import TensorEngine.Proofs.DyckTower.Counts
import TensorEngine.Proofs.DyckTower.Gates

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

/-- A finite collection of independent draws with possibly different dimensions. -/
structure Trial where
  Ω : Type
  space : MeasurableSpace Ω
  μ : @Measure Ω space
  prob : @IsProbabilityMeasure Ω space μ

attribute [instance] Trial.space Trial.prob

abbrev draw (b : Bool) (n : ℕ) : Trial := ⟨_, _, noise b n, inferInstance⟩

abbrev Trial.pair (a b : Trial) : Trial := ⟨_, _, a.μ.prod b.μ, inferInstance⟩

/-- A conditional lower bound only needs to hold on a good set of prefixes. -/
lemma fibre {a b : Trial} {s : Set a.Ω} {E : Set (a.Ω × b.Ω)} {p q : ℝ≥0∞}
    (hs : MeasurableSet s) (hp : p ≤ a.μ s)
    (h : ∀ x ∈ s, q ≤ b.μ {y | (x,y) ∈ E}) : p*q ≤ (a.pair b).μ E := by
  change _ ≤ (a.μ.prod b.μ) E
  rw [← measure_toMeasurable (μ := a.μ.prod b.μ) E, Measure.prod_apply (measurableSet_toMeasurable ..)]
  apply (mul_le_mul_left hp q).trans
  rw [mul_comm, ← lintegral_indicator_const hs]
  apply lintegral_mono
  intro x
  by_cases hx : x ∈ s
  · rw [Set.indicator_of_mem hx]
    exact (h x hx).trans (measure_mono fun y hy => subset_toMeasurable _ _ hy)
  rw [Set.indicator_of_notMem hx]
  exact bot_le

/-- E contains evaluation widths only. N is the unrestricted terminal output width. -/
def pathDraw (N : ℕ) : List ℕ → Bool → Trial
  | [], _ => draw false N
  | n :: ns, b => (draw b n).pair (pathDraw N ns false)

/-- The empirical nonzero test on the last fresh output row vector. -/
def nonzero {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  (∑ i, if u i = 0 then (0 : ℝ) else 1) / n

/-- Evaluate each indicator on its input class. Its mean square is exactly C/E. -/
def readout (N : ℕ) : (E : List ℕ) → (b : Bool) → ℝ → ℝ → (pathDraw N E b).Ω → ℝ
  | [], _, d, s, x => nonzero (n := N) (fun i => d + s * (show Fin N → ℝ from x) i)
  | n :: ns, b, d, s, x =>
    readout N ns false 0 (√(hits (gate b d s) (n := n) x.1 / n)) x.2

/-- Population limit of the very same gates and test. -/
def centre : List ℕ → Bool → ℝ → ℝ → ℝ
  | [], _, d, s => (gaussianReal d (s^2).toNNReal).real {y | y ≠ 0}
  | _ :: ns, b, d, s => centre ns false 0 (√((gaussianReal 0 1).real (gate b d s)))

lemma centre_one (E : List ℕ) (b : Bool) (d : ℝ) {s : ℝ} (hs : 0 < s) : centre E b d s = 1 := by
  induction E generalizing b d s with
  | nil =>
    have : NullSingletonClass (gaussianReal d (s^2).toNNReal) :=
      nullSingletonClass_gaussianReal (by simp [hs.ne'])
    rw [centre, show {y : ℝ | y ≠ 0} = ({0} : Set ℝ)ᶜ by rfl, measureReal_compl (measurableSet_singleton _)]
    simp [measureReal_def]
  | cons n ns ih => exact ih false 0 (sqrt_pos.mpr (gatePos b d hs))

/-- Tail probability bound using the previous count cap e²p, with threshold ρ = 1. -/
def tailP (p : ℝ) := exp (-1 / (2*(exp 2*p)))

/-- Window criterion on the prefix ending at the chosen test. -/
def rare : List ℕ → ℝ → Prop
  | [], _ => False
  | [n], p => n * p ≤ (1:ℝ)/2
  | _ :: m :: ns, p => rare (m :: ns) (tailP p)

variable {n : ℕ} {p : ℝ} {A : Set ℝ} {b : Bool}

private lemma goodMass {t : ℝ} (hA : MeasurableSet A)
    (h : (noise b n).real {x | t ≤ hits A x} ≤ 1/2) :
    (1/2 : ℝ≥0∞) ≤ (noise b n) {x | hits A x < t} := by
  have he : {x : Fin n → ℝ | hits A x < t} = {x | t ≤ hits A x}ᶜ := by
    ext
    simp
  rw [he, ← ofReal_measureReal, measureReal_compl (measurableSet_le measurable_const (hitsMeas hA)),
    probReal_univ]
  simpa using ENNReal.ofReal_le_ofReal (by linarith : (1:ℝ)/2 ≤ 1 - (noise b n).real {x | t ≤ hits A x})

private lemma capMass (hn : 2 ≤ n) (hA : MeasurableSet A) (hp : (gaussianReal 0 1).real A ≤ p)
    (hp' : 0 < p) :
    (1/2 : ℝ≥0∞) ≤ (noise b n) {x | hits A x < (exp 2 * p) * n} := by
  apply goodMass hA
  have he : 4 ≤ exp 2 := by
    rw [show (2:ℝ) = 1+1 by norm_num, exp_add]
    nlinarith [exp_one_gt_two]
  by_cases ht : 2 ≤ (exp 2 * p) * n
  · apply (chernoff hn hA hp (t := exp 2 * p * n) le_rfl).trans
    rw [neg_mul, exp_neg, ← one_div]
    exact one_div_le_one_div_of_le (by norm_num) (by linarith [add_one_le_exp (0.56 * ((exp 2 * p) * n))])
  apply le_of_mul_le_mul_left _ (by positivity : 0 < exp 2 * p * (n:ℝ))
  apply (markov hn hA hp _).trans
  linarith [mul_le_mul_of_nonneg_right he (by positivity : 0 ≤ p*n), show 0 ≤ p*n by positivity]

/-- Uniform failure probability along a clean path, including when a cap is below one hit. -/
lemma miss (N : ℕ) {E : List ℕ} (hE : ∀ i ∈ E, 2 ≤ i)
    {d s : ℝ} (hp : (gaussianReal 0 1).real (gate b d s) ≤ p) (hp' : 0 < p) (hr : rare E p) :
    (1/2 : ℝ≥0∞)^E.length ≤ (pathDraw N E b).μ {x | readout N E b d s x = 0} := by
  induction E generalizing p b d s with
  | nil => exact False.elim hr
  | cons n ns ih =>
    have hn := hE n List.mem_cons_self
    have hn' : 0 < (n : ℝ) := by positivity
    have hA := gateMeas b d s
    cases ns with
    | nil =>
      have h := markov (first := b) hn hA hp 1
      rw [one_mul] at h
      rw [rare] at hr
      have hm := goodMass hA (h.trans hr)
      rw [List.length_singleton, pow_one]
      apply le_trans (le_of_eq (mul_one ((1/2 : ℝ≥0∞))).symm)
      refine fibre (a := draw b n) (b := pathDraw N [] false)
        (measurableSet_lt (hitsMeas hA) measurable_const) hm ?_
      intro x hx
      have he := hitsZero x hx
      have hh : {y : (pathDraw N [] false).Ω | readout N [n] b d s (x,y) = 0} = Set.univ := by
        ext y
        simp [readout, he, nonzero]
      change 1 ≤ (pathDraw N [] false).μ {y | readout N [n] b d s (x,y) = 0}
      rw [hh, measure_univ]
    | cons m ns =>
      rw [List.length_cons, pow_succ']
      refine fibre (a := draw b n) (b := pathDraw N (m :: ns) false)
        (measurableSet_lt (hitsMeas hA) measurable_const) (capMass hn hA hp hp') ?_
      intro x hx
      have hc : 0 < exp 2 * p := by positivity
      have hs : |√(hits (gate b d s) x / n)| ≤ √(exp 2 * p) := by
        rw [abs_of_nonneg (sqrt_nonneg _)]
        exact sqrt_le_sqrt ((div_le_iff₀ hn').mpr (le_of_lt hx))
      rw [rare] at hr
      have h := ih (p := tailP p) (b := false) (d := 0) (s := √(hits (gate b d s) x / n))
        (fun i hi => hE i (List.mem_cons_of_mem _ hi)) (tailBound hs hc) (exp_pos _) hr
      exact h


private lemma logStep {r : ℝ} (hr : 1 < r) (j : ℕ) :
    ∀ᶠ n : ℕ in atTop, ∀ E : List ℕ, E.length = j+1 → E.getLastD 0 = n →
      ∀ p : ℝ, 0 < p → p ≤ exp (-(r * log^[j+1] (n:ℝ))) → rare E p := by
  have ht := (tendsto_log_atTop.iterate (j+1)).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have hg := tendsto_exp_atTop.comp (ht.const_mul_atTop (sub_pos.mpr hr))
  induction j with
  | zero =>
    filter_upwards [hg.eventually (eventually_ge_atTop 2), eventually_gt_atTop 0] with n he hn
    intro E hE hn' p _ hp
    obtain ⟨a,rfl⟩ := List.length_eq_one_iff.mp hE
    change a = n at hn'
    subst a
    change 2 ≤ exp ((r-1) * log n) at he
    rw [rare, le_div_iff₀ (by norm_num : (0:ℝ) < 2)]
    calc
      _ ≤ n * exp (-(r * log n)) * exp ((r-1) * log n) := by
          change p ≤ exp (-(r * log n)) at hp
          gcongr
      _ = 1 := by
        rw [mul_assoc, ← exp_add, show -(r * log n) + (r-1) * log n = -log n by ring,
          exp_neg, exp_log (by positivity), mul_inv_cancel₀ (by positivity)]
  | succ j ih =>
    have ht' := (tendsto_log_atTop.iterate (j+1)).comp (tendsto_natCast_atTop_atTop (R := ℝ))
    have hg' := tendsto_exp_atTop.comp (ht'.const_mul_atTop (sub_pos.mpr hr))
    filter_upwards [ih ht' hg', hg.eventually (eventually_ge_atTop (2*r*exp 2)),
      ht'.eventually (eventually_gt_atTop 0)] with n ih' he hn
    intro E hE hn' p h₀ hp
    match E with
    | [] => simp at hE
    | [_] => simp at hE
    | a :: m :: ns =>
      rw [rare]
      refine ih' (m :: ns) (Nat.succ.inj hE) hn' _ (exp_pos _) ?_
      let y := log^[j+1] (n:ℝ)
      change 0 < y at hn
      change 2*r*exp 2 ≤ exp ((r-1) * log^[j+1+1] (n:ℝ)) at he
      rw [Function.iterate_succ_apply'] at he hp
      rw [tailP, exp_le_exp, neg_div, neg_le_neg_iff, le_div_iff₀ (by positivity)]
      change r * y * (2 * (exp 2 * p)) ≤ 1
      calc
        _ = (2*r*exp 2) * y * p := by ring
        _ ≤ exp ((r-1)*log y) * y * exp (-(r*log y)) :=
          mul_le_mul (mul_le_mul_of_nonneg_right he hn.le) hp h₀.le (by positivity)
        _ = 1 := by
          rw [mul_right_comm, ← exp_add, show (r-1)*log y + -(r*log y) = -log y by ring,
            exp_neg, exp_log hn, inv_mul_cancel₀ hn.ne']

/-- The window margin absorbs both the two-unit loss and the pivot slack. -/
lemma logMargin {δ : ℝ} (hδ : 0 < δ) (j : ℕ) :
    ∃ r : ℝ, 1 < r ∧ ∀ᶠ n : ℕ in atTop, ∀ E : List ℕ, E.length = j+1 → E.getLastD 0 = n →
      ∀ M q : ℝ, 0 ≤ M → 1 ≤ q → 2*q*(1+δ)*log^[j+1] (n:ℝ) ≤ M^2 →
      2 < M ∧ rare E (exp (-(M-2)^2 / (2*(q*r)))) := by
  obtain ⟨r,h₀,hr,hδ'⟩ := exists_pow_btwn (n := 4) (by decide)
    (show (1:ℝ) < 1+δ by linarith) (by positivity)
  have hr' : 1 < r := lt_of_not_ge fun h => hr.not_ge (pow_le_one₀ h₀.le h)
  refine ⟨r, hr', ?_⟩
  have ht := (tendsto_log_atTop.iterate (j+1)).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have hs : 0 < r-1 := by linarith
  filter_upwards [logStep hr' j, ht.eventually (eventually_gt_atTop ((2*r/(r-1))^2))]
    with n h hn
  intro E hE hn' M q hm hq hw
  let y := log^[j+1] (n:ℝ)
  change (2*r/(r-1))^2 < y at hn
  change 2*q*(1+δ)*y ≤ M^2 at hw
  have hy : 0 < y := lt_of_le_of_lt (sq_nonneg _) hn
  have hq' : 0 < q := by linarith
  have hM : 2*r/(r-1) < M := by
    have := hn.trans_le ((le_mul_of_one_le_left hy.le
      (by nlinarith : 1 ≤ 2*q*(1+δ))).trans hw)
    nlinarith [show 0 < 2*r/(r-1) by positivity]
  rw [div_lt_iff₀ hs] at hM
  have h₂ : 2 < M := by nlinarith
  refine ⟨h₂,h E hE hn' _ (exp_pos _) ?_⟩
  rw [exp_le_exp, neg_div, neg_le_neg_iff, le_div_iff₀ (by positivity)]
  apply le_of_mul_le_mul_left _ (sq_pos_of_pos h₀)
  calc
    _ = 2*q*r^4*y := by
      unfold y
      ring
    _ ≤ 2*q*(1+δ)*y := by gcongr
    _ ≤ M^2 := hw
    _ ≤ _ := by
      rw [← mul_pow]
      gcongr
      linarith

end TensorEngine.BorelFeedback.VarDim.Tower
