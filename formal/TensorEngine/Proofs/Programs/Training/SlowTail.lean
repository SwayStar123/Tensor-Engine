/- Nondegeneracy witness for the `non-lazy tensors` desideratum on a hidden layer under Adam with a bounded activation
   (tanh, sigmoid): the per-step moving-event iff `adam_moving_event_iff_slow` holds for any `SlowTail` activation
   (|φ|, |φ'| bounded, φ → L ≠ 0, φ' → 0 log-Lipschitz on a tail), in the width-limit row `rsA` with batch 1 and one
   input `x ≠ 0` repeated, any 0 ≤ β₂ < 1; cumulative movement follows from a nonzero slope
   (`adam_cumulative_moving_event_of_slope`; the cumulative iff under an exponential tail is in `ExpTail`). Bounded
   gradients and ε > 0 bound every step by |m|/((1 − β₁) ε) (`rsA_one_drift_bdd`). On the far rows `farRow x R v₀` the readout runs Adam with ε on the gradients `θ_j L`
   (`vLim ε L`), the pre-activation stays within o(1) of `R`, and the hidden first moments are
   `φ'(R) (mLim ε L + o(1))`. -/
import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.Programs.Training.AdamMove

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The tail hypotheses on a bounded activation φ with a backward map φ' (the instances use the shipped `Vjp`): |φ| and
    |φ'| bounded, φ continuous with a nonzero limit at +∞, φ' → 0, and on some tail `(z₀, ∞)` φ' continuous and
    log-Lipschitz (`0 < φ'(a)/φ'(b) ≤ e^(Λ|a−b|)`) and φ injective. -/
structure SlowTail (φ φ' : ℝ → ℝ) : Prop where
  bdd : ∃ B, ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B
  cont : Continuous φ
  limit : ∃ L ≠ 0, Tendsto φ atTop (𝓝 L)
  deriv : Tendsto φ' atTop (𝓝 0)
  tail : ∃ z₀ Λ, ContinuousOn φ' (Set.Ioi z₀) ∧ Set.InjOn φ (Set.Ioi z₀) ∧
    ∀ a b, z₀ < a → z₀ < b → 0 < φ' a / φ' b ∧ φ' a / φ' b ≤ Real.exp (Λ * |a - b|)

/-- On a log-Lipschitz tail, `φ'(f)/φ'(g) → 1` when `f − g → 0` with `f`, `g` eventually in the tail. -/
lemma tendsto_ratio_of_logLip {φ' f g : ℝ → ℝ} {z₀ Λ : ℝ}
    (h : ∀ a b, z₀ < a → z₀ < b → 0 < φ' a / φ' b ∧ φ' a / φ' b ≤ Real.exp (Λ * |a - b|))
    (hf : ∀ᶠ R in atTop, z₀ < f R) (hg : ∀ᶠ R in atTop, z₀ < g R)
    (hfg : Tendsto (fun R => f R - g R) atTop (𝓝 0)) :
    Tendsto (fun R => φ' (f R) / φ' (g R)) atTop (𝓝 1) := by
  have he : Tendsto (fun R => Real.exp (Λ * |f R - g R|)) atTop (𝓝 1) := by
    simpa using (hfg.abs.const_mul Λ).rexp
  have hlo : Tendsto (fun R => (Real.exp (Λ * |f R - g R|))⁻¹) atTop (𝓝 1) := by
    simpa using he.inv₀ one_ne_zero
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlo he ((hf.and hg).mono fun R ⟨ha, hb⟩ => ?_)
    ((hf.and hg).mono fun R ⟨ha, hb⟩ => (h _ _ ha hb).2)
  obtain ⟨hpos, hle⟩ := h _ _ hb ha
  rw [abs_sub_comm] at hle
  simpa [inv_div] using inv_anti₀ hpos hle

/-- With |φ|, |φ'| ≤ B, as `R → ∞` every pre-activation of the row tends to `+∞` (any β₂). -/
lemma rsA_one_flat_preactivation {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0)
    (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hε : 0 < ε) (hη : 0 ≤ η) (θ : ℕ → ℝ)
    (v₀ : ℝ) (s : ℕ) :
    Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x) atTop atTop :=
  tendsto_atTop_of_abs_sub_le fun R => by
    have h := (rsA_one_drift_bdd φ φ' (β₂ := β₂) x hB hβ₁ hβ₁' hε hη s θ (farRow x R v₀)).2
    dsimp only at h
    rwa [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1, (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).2] at h

/-- As `R → ∞` the readout after `s` steps tends to `vLim ε L` (Adam with ε on the gradients `θ_j L`). -/
private lemma rsA_one_flat_readout {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B L : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ) (hL : L ≠ 0) (hφ : Tendsto φ atTop (𝓝 L)) (s : ℕ) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).v) atTop
      (𝓝 (vLim η β₁ β₂ ε L θ v₀ s)) :=
  rsA_one_scaled_readout hx hβ₂ hβ₂' (Or.inl hε) θ v₀ (g := fun _ => 1) (Eventually.of_forall fun _ => one_pos)
    (by simp) hε.le hL
    (fun j => by
      simp only [div_one]
      exact hφ.comp (rsA_one_flat_preactivation (β₂ := β₂) hx hB hβ₁ hβ₁' hε hη θ v₀ j)) s

/-- As `R → ∞` the hidden moments `m_j`, `N_j` after `s` steps tend to 0 (`φ' → 0` along the pre-activations). -/
private lemma rsA_one_flat_moments {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B L : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε)
    (hη : 0 ≤ η) (θ : ℕ → ℝ) (v₀ : ℝ) (hL : L ≠ 0) (hφ : Tendsto φ atTop (𝓝 L)) (hφ' : Tendsto φ' atTop (𝓝 0))
    (s : ℕ) (j : Fin d) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).m j) atTop (𝓝 0) ∧
      Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).N j) atTop (𝓝 0) := by
  have hg : ∀ q, Tendsto (fun R => θ q * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ (farRow x R v₀)).v *
      φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ (farRow x R v₀)).u x) * (x j * (1 / Real.sqrt d)))
      atTop (𝓝 0) := fun q => by
    have h := (((rsA_one_flat_readout (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη θ v₀ hL hφ q).const_mul (θ q)).mul
      (hφ'.comp (rsA_one_flat_preactivation (β₂ := β₂) hx hB hβ₁ hβ₁' hε hη θ v₀ q))).mul_const
        (x j * (1 / Real.sqrt d))
    rwa [mul_zero, zero_mul] at h
  constructor
  · have h := tendsto_finsetSum (range s) fun q _ => (hg q).const_mul ((1 - β₁) * β₁ ^ (s - 1 - q))
    simp only [mul_zero, sum_const_zero] at h
    exact h.congr fun R => (rsA_one_first_moment φ φ' η ε β₁ β₂ x s θ (farRow x R v₀) j).symm
  · have h := (tendsto_finsetSum (range s) fun q _ => ((hg q).pow 2).const_mul ((1 - β₂) * β₂ ^ (s - 1 - q))).sqrt
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, sum_const_zero,
      Real.sqrt_zero] at h
    exact h.congr fun R => (rsA_one_second_moment_sqrt φ φ' η ε β₁ β₂ x hβ₂ hβ₂' s θ (farRow x R v₀) j).symm

/-- As `R → ∞` the pre-activation after `s` steps stays within o(1) of `R`. -/
private lemma rsA_one_flat_near {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B L : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε)
    (hη : 0 ≤ η) (θ : ℕ → ℝ) (v₀ : ℝ) (hL : L ≠ 0) (hφ : Tendsto φ atTop (𝓝 L)) (hφ' : Tendsto φ' atTop (𝓝 0))
    (s : ℕ) :
    Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x - R) atTop (𝓝 0) := by
  have hm := rsA_one_flat_moments hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη θ v₀ hL hφ hφ'
  have h := tendsto_finsetSum (range s) fun q _ => (tendsto_finsetSum univ fun j _ =>
    ((((hm (q + 1) j).1.div_const (1 - β₁ ^ (q + 1))).div
      (((hm (q + 1) j).2.div_const (Real.sqrt (1 - β₂ ^ (q + 1)))).add_const ε)
      (by simpa using hε.ne')).mul_const (x j * (1 / Real.sqrt d)))).const_mul (-η)
  simp only [zero_div, zero_mul, sum_const_zero, mul_zero] at h
  refine h.congr fun R => ?_
  have hsum := Finset.sum_range_sub (fun q => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ (farRow x R v₀)).u x) s
  rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1] at hsum
  rw [← hsum]
  exact sum_congr rfl fun q _ => ((rsA_one_step φ φ' η ε β₁ β₂ x q θ (farRow x R v₀)).2).symm

/-- As `R → ∞` the hidden first moment of coordinate `j` after `t` steps over `φ'(R)` tends to `mLim ε L` at
    `c_j = x_j/√d`. -/
theorem rsA_one_flat_limit {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B L z₀ Λ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε)
    (hη : 0 ≤ η) (θ : ℕ → ℝ) (v₀ : ℝ) (hL : L ≠ 0) (hφ : Tendsto φ atTop (𝓝 L)) (hφ' : Tendsto φ' atTop (𝓝 0))
    (htail : ∀ a b, z₀ < a → z₀ < b → 0 < φ' a / φ' b ∧ φ' a / φ' b ≤ Real.exp (Λ * |a - b|)) (t : ℕ)
    (j : Fin d) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ (farRow x R v₀)).m j / φ' R) atTop
      (𝓝 (mLim η β₁ β₂ ε L θ (x j * (1 / Real.sqrt d)) v₀ t)) := by
  have h := tendsto_finsetSum (range t) fun s _ =>
    ((((rsA_one_flat_readout (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη θ v₀ hL hφ s).const_mul (θ s)).mul
      (tendsto_ratio_of_logLip htail
        ((rsA_one_flat_preactivation (β₂ := β₂) hx hB hβ₁ hβ₁' hε hη θ v₀ s).eventually_gt_atTop
          z₀)
        (eventually_gt_atTop z₀) (rsA_one_flat_near hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη θ v₀ hL hφ hφ' s))).mul_const
      (x j * (1 / Real.sqrt d))).const_mul ((1 - β₁) * β₁ ^ (t - 1 - s))
  simp only [mul_one] at h
  refine h.congr fun R => ?_
  rw [rsA_one_first_moment, Finset.sum_div]
  exact sum_congr rfl fun s _ => by ring

/-- **Bounded activations**: under `SlowTail` (e.g. tanh, sigmoid), the `(t+1)`-th Adam step changes the hidden
    feature `φ(Z)` on a set of initial rows of positive Gaussian measure exactly when `θ t ≠ 0` or (`β₁ > 0` and some
    earlier `θ q ≠ 0`). Verifies the `non-lazy tensors` desideratum's nondegeneracy witness under Adam for bounded
    activations (one hidden layer, any input dimension `d`, batch 1, the same input `x ≠ 0` at every step,
    0 ≤ β₂ < 1; positive measure only, possibly exponentially small, no bound uniform in `t`). -/
theorem adam_moving_event_iff_slow {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : SlowTail φ φ')
    (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔ (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) := by
  obtain ⟨B, hB⟩ := hφ.bdd
  obtain ⟨L, hL, hlim⟩ := hφ.limit
  obtain ⟨z₀, Λ, hcont, hinj, hlog⟩ := hφ.tail
  refine adam_moving_event_iff_of_far hφ.cont hcont hinj hx hη hε hβ₁ hβ₁' θ t
    (rsA_one_flat_preactivation (β₂ := β₂) hx hB hβ₁ hβ₁' hε hη.le θ) fun j hj hRHS => ?_
  obtain ⟨v₀, hv₀⟩ := exists_mLim_ne η θ t (coord_ne_zero hj) hη hβ₁ hβ₁' hβ₂ hβ₂' hε.le hL hRHS
  exact ⟨v₀, ((rsA_one_flat_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη.le θ v₀ hL hlim hφ.deriv hlog (t + 1) j).eventually_ne
    hv₀).mono fun R h hm => h (by rw [hm, zero_div])⟩

/-! ### Cumulative movement -/

/-- The limit of `(Z_t − R)/φ'(R)` on the far rows of a bounded activation (input weights `c`). -/
def zFlat (η ε β₁ β₂ L : ℝ) (θ : ℕ → ℝ) {d : ℕ} (c : Fin d → ℝ) (v₀ : ℝ) (t : ℕ) : ℝ :=
  -(η / ε) * (∑ j, c j ^ 2) * ∑ s ∈ range t, mLim η β₁ β₂ ε L θ 1 v₀ (s + 1) / (1 - β₁ ^ (s + 1))

/-- As `R → ∞` the pre-activation displacement over `φ'(R)` tends to `zFlat` at `c_j = x_j/√d`. -/
theorem rsA_one_flat_displacement {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B L z₀ Λ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε)
    (hη : 0 ≤ η) (θ : ℕ → ℝ) (v₀ : ℝ) (hL : L ≠ 0) (hφ : Tendsto φ atTop (𝓝 L)) (hφ' : Tendsto φ' atTop (𝓝 0))
    (htail : ∀ a b, z₀ < a → z₀ < b → 0 < φ' a / φ' b ∧ φ' a / φ' b ≤ Real.exp (Λ * |a - b|)) (t : ℕ) :
    Tendsto (fun R => (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ (farRow x R v₀)).u x - R) / φ' R) atTop
      (𝓝 (zFlat η ε β₁ β₂ L θ (fun j => x j * (1 / Real.sqrt d)) v₀ t)) := by
  have hm := rsA_one_flat_moments hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη θ v₀ hL hφ hφ'
  have h := tendsto_finsetSum (range t) fun s _ => tendsto_finsetSum univ fun j _ =>
    ((((rsA_one_flat_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη θ v₀ hL hφ hφ' htail (s + 1) j).div_const
      (1 - β₁ ^ (s + 1))).div (((hm (s + 1) j).2.div_const (Real.sqrt (1 - β₂ ^ (s + 1)))).add_const ε)
        (by simpa using hε.ne')).const_mul η).neg.const_mul (x j * (1 / Real.sqrt d))
  have e : ∑ s ∈ range t, ∑ j, x j * (1 / Real.sqrt d) * -(η * (mLim η β₁ β₂ ε L θ (x j * (1 / Real.sqrt d)) v₀
      (s + 1) / (1 - β₁ ^ (s + 1)) / (0 / Real.sqrt (1 - β₂ ^ (s + 1)) + ε))) =
      zFlat η ε β₁ β₂ L θ (fun j => x j * (1 / Real.sqrt d)) v₀ t := by
    simp only [zFlat, Finset.mul_sum, Finset.sum_mul]
    exact sum_congr rfl fun s _ => sum_congr rfl fun j _ => by
      rw [mLim_mul _ _ _ _ _ _ (x j * (1 / Real.sqrt d))]
      ring
  rw [e] at h
  refine h.congr fun R => ?_
  have hsum := Finset.sum_range_sub (fun s => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x) t
  rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1] at hsum
  rw [← hsum, Finset.sum_div]
  refine sum_congr rfl fun s _ => ?_
  rw [(rsA_one_step φ φ' η ε β₁ β₂ x s θ (farRow x R v₀)).2, Finset.mul_sum, Finset.sum_div]
  exact sum_congr rfl fun j _ => by simp only [Pi.div_apply]; ring

/-- A nonzero slope `S_t = Σ_(s<t) tailP_s/(1 − β₁^(s+1))` of `zFlat` in the initial readout makes it nonzero for
    some initial readout. -/
lemma exists_zFlat_ne {η ε β₁ β₂ L : ℝ} (θ : ℕ → ℝ) {c : Fin d → ℝ} {t : ℕ} (hc : ∃ j, c j ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁' : β₁ < 1) (hS : ∑ s ∈ range t, tailP β₁ θ s / (1 - β₁ ^ (s + 1)) ≠ 0) :
    ∃ v₀, zFlat η ε β₁ β₂ L θ c v₀ t ≠ 0 := by
  obtain ⟨j₀, hj₀⟩ := hc
  have hsq : 0 < ∑ j, c j ^ 2 := Finset.sum_pos' (fun _ _ => sq_nonneg _)
    ⟨j₀, mem_univ _, (sq_nonneg _).lt_of_ne (pow_ne_zero 2 hj₀).symm⟩
  have key : zFlat η ε β₁ β₂ L θ c 1 t - zFlat η ε β₁ β₂ L θ c 0 t =
      -(η / ε) * (∑ j, c j ^ 2) * ((1 - β₁) * ∑ s ∈ range t, tailP β₁ θ s / (1 - β₁ ^ (s + 1))) := by
    rw [zFlat, zFlat, ← mul_sub, ← sum_sub_distrib]
    congr 1
    rw [Finset.mul_sum]
    exact sum_congr rfl fun s _ => by rw [mLim_eq, mLim_eq]; ring
  by_contra h
  push Not at h
  rw [h 1, h 0, sub_zero] at key
  exact mul_ne_zero (mul_ne_zero (neg_ne_zero.2 (div_pos hη hε).ne') hsq.ne')
    (mul_ne_zero (sub_pos.2 hβ₁').ne' hS) key.symm

/-- **Cumulative movement, bounded activations** (sufficient condition): under `SlowTail`, if
    `S_t = Σ_(s<t) P_s/(1 − β₁^(s+1)) ≠ 0` (`P_s = tailP β₁ θ s = Σ_(q≤s) β₁^(s−q) θ_q`; `S_t = Σ_(q<t) W_q θ_q` with
    weights `W_q > 0`, so e.g. θ of one sign on `[0, t)`, not all zero), after `t` Adam steps the hidden feature
    `φ(Z_t)` differs from `φ(Z_0)` on a set of initial rows of positive Gaussian measure. Verifies the `non-lazy
    tensors` desideratum's nondegeneracy witness for cumulative movement under Adam for bounded activations, on that
    condition only (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step, 0 ≤ β₂ < 1; positive
    measure only, no bound uniform in `t`). The iff `adam_cumulative_moving_event_iff_exp` needs an exponential tail
    of φ' (`ExpTail`); this slope condition still covers `SlowTail` activations without one. -/
theorem adam_cumulative_moving_event_of_slope {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : SlowTail φ φ') (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂)
    (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) {t : ℕ}
    (hS : ∑ s ∈ range t, tailP β₁ θ s / (1 - β₁ ^ (s + 1)) ≠ 0) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} := by
  obtain ⟨B, hB⟩ := hφ.bdd
  obtain ⟨L, hL, hlim⟩ := hφ.limit
  obtain ⟨z₀, Λ, hcont, hinj, hlog⟩ := hφ.tail
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  obtain ⟨v₀, hv₀⟩ := exists_zFlat_ne (β₂ := β₂) (L := L) θ (c := fun j => x j * (1 / Real.sqrt d))
    ⟨j₀, coord_ne_zero hj₀⟩ hη hε hβ₁' hS
  refine measure_pos_of_far hφ.cont hcont hinj hε θ (fun R => farRow x R v₀)
    (rsA_one_flat_preactivation (β₂ := β₂) hx hB hβ₁ hβ₁' hε hη.le θ v₀)
    (((rsA_one_flat_displacement hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη.le θ v₀ hL hlim hφ.deriv hlog t).eventually_ne
      hv₀).mono fun R h he => h ?_)
  rw [he, (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1, sub_self, zero_div]

/-! ### tanh and sigmoid -/

/-- `cosh b ≤ e^|b − a| cosh a`. -/
private lemma cosh_le_exp_mul_cosh (a b : ℝ) : Real.cosh b ≤ Real.exp |b - a| * Real.cosh a := by
  have hs : |Real.sinh a| ≤ Real.cosh a := abs_le.2
    ⟨by linarith [Real.cosh_add_sinh a, Real.exp_pos a], by linarith [Real.cosh_sub_sinh a, Real.exp_pos (-a)]⟩
  have h1 : Real.sinh a * Real.sinh (b - a) ≤ Real.cosh a * Real.sinh |b - a| := by
    rw [← Real.abs_sinh]
    calc _ ≤ |Real.sinh a| * |Real.sinh (b - a)| := by rw [← abs_mul]; exact le_abs_self _
      _ ≤ _ := mul_le_mul_of_nonneg_right hs (abs_nonneg _)
  have h2 := Real.cosh_add a (b - a)
  rw [add_sub_cancel] at h2
  rw [← Real.cosh_add_sinh |b - a|, Real.cosh_abs, h2]
  nlinarith [h1]

/-- The squared hyperbolic secant is log-Lipschitz with constant 2. -/
private lemma sech_sq_ratio (a b : ℝ) :
    0 < (1 / Real.cosh a ^ 2) / (1 / Real.cosh b ^ 2) ∧
      (1 / Real.cosh a ^ 2) / (1 / Real.cosh b ^ 2) ≤ Real.exp (2 * |a - b|) := by
  have ha := Real.cosh_pos a
  have hb := Real.cosh_pos b
  refine ⟨by positivity, ?_⟩
  rw [show (1 / Real.cosh a ^ 2) / (1 / Real.cosh b ^ 2) = Real.cosh b ^ 2 / Real.cosh a ^ 2 by field_simp,
    div_le_iff₀ (by positivity), show 2 * |a - b| = |b - a| + |b - a| by
    rw [abs_sub_comm]; ring, Real.exp_add]
  have h := cosh_le_exp_mul_cosh a b
  nlinarith [Real.exp_pos |b - a|]

/-- The shipped tanh derivative is `sech²`. -/
lemma tanhVjp_one_eq (z : ℝ) : Ops.tanhVjp 1 z = 1 / Real.cosh z ^ 2 := by
  rw [Ops.tanhVjp_real, one_mul, ← sq, ActLower.one_sub_tanh_sq]

/-- The shipped sigmoid derivative is `sech²(z/2)/4`. -/
lemma sigmoidVjp_one_eq (z : ℝ) : Ops.sigmoidVjp 1 z = (1 / Real.cosh (z / 2) ^ 2) / 4 := by
  rw [Ops.sigmoidVjp_real, ActLower.sigmoid_eq_tanh_half, ← ActLower.one_sub_tanh_sq]
  ring

/-- tanh with its shipped derivative. -/
theorem slowTail_tanh : SlowTail Ops.tanhAct (Ops.tanhVjp 1) := by
  have hfun : (Ops.tanhAct : ℝ → ℝ) = Real.tanh := funext Ops.tanhAct_real
  have hlim : Tendsto Real.tanh atTop (𝓝 1) := by
    have h := ((Real.tendsto_sigmoid_atTop.comp (tendsto_id.const_mul_atTop two_pos)).const_mul 2).sub_const 1
    norm_num at h
    refine h.congr fun z => ?_
    simp only [ActLower.sigmoid_eq_tanh_half, mul_div_cancel_left₀ z two_ne_zero]
    ring
  refine ⟨⟨1, fun z => ⟨by rw [hfun]; exact (Real.abs_tanh_lt_one z).le, Coefficients.tanh_sups.2.1 z⟩⟩,
    by rw [hfun]; exact ActLower.continuous_tanh, ⟨1, one_ne_zero, hfun ▸ hlim⟩, ?_, 0, 2, ?_, ?_, ?_⟩
  · have h := (hlim.mul hlim).const_sub 1
    rw [mul_one, sub_self] at h
    exact h.congr fun z => by rw [Ops.tanhVjp_real, one_mul]
  · exact (continuous_const.mul (continuous_const.sub
      (ActLower.continuous_tanh.mul ActLower.continuous_tanh))).continuousOn
  · rw [hfun]
    exact Real.tanh_injective.injOn
  · intro a b _ _
    rw [tanhVjp_one_eq, tanhVjp_one_eq]
    exact sech_sq_ratio a b

/-- sigmoid with its shipped derivative. -/
theorem slowTail_sigmoid : SlowTail Ops.sigmoid (Ops.sigmoidVjp 1) := by
  have hfun : (Ops.sigmoid : ℝ → ℝ) = Real.sigmoid := funext Ops.sigmoid_real
  refine ⟨⟨1, fun z => ⟨by rw [hfun, abs_of_pos (Real.sigmoid_pos z)]; exact Real.sigmoid_le_one z,
      (Coefficients.sigmoid_sups.2.1 z).trans (by norm_num)⟩⟩,
    by rw [hfun]; exact continuous_sigmoid, ⟨1, one_ne_zero, hfun ▸ Real.tendsto_sigmoid_atTop⟩, ?_, 0, 1, ?_, ?_, ?_⟩
  · have h := ((tendsto_const_nhds (x := (1 : ℝ))).mul
      ((tendsto_const_nhds (x := (1 : ℝ))).sub Real.tendsto_sigmoid_atTop)).mul
      Real.tendsto_sigmoid_atTop
    rw [sub_self, mul_zero, zero_mul] at h
    exact h.congr fun z => (Ops.sigmoidVjp_real 1 z).symm
  · exact (continuous_const.mul (continuous_const.sub continuous_sigmoid)).mul continuous_sigmoid
      |>.continuousOn.congr fun z _ => Ops.sigmoidVjp_real 1 z
  · rw [hfun]
    exact Real.sigmoid_injective.injOn
  · intro a b _ _
    rw [sigmoidVjp_one_eq, sigmoidVjp_one_eq, div_div_div_cancel_right₀ four_ne_zero, one_mul,
      show |a - b| = 2 * |a / 2 - b / 2| by rw [← sub_div, abs_div, abs_two]; ring]
    exact sech_sq_ratio (a / 2) (b / 2)

/-- tanh: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    0 ≤ β₂ < 1; possibly exponentially small, no bound uniform in `t`). -/
theorem tanh_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.tanhAct (hu (rsA Ops.tanhAct (Ops.tanhVjp 1) η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u
      x) ≠ Ops.tanhAct (hu (rsA Ops.tanhAct (Ops.tanhVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff_slow slowTail_tanh hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- sigmoid: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    0 ≤ β₂ < 1; possibly exponentially small, no bound uniform in `t`). -/
theorem sigmoid_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.sigmoid (hu (rsA Ops.sigmoid (Ops.sigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ
      r).u x) ≠ Ops.sigmoid (hu (rsA Ops.sigmoid (Ops.sigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff_slow slowTail_sigmoid hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

end TensorEngine.Programs.Training
