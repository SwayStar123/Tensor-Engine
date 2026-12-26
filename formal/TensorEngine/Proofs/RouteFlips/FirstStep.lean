import TensorEngine.Proofs.RouteFlips.Gaussian
import TensorEngine.Proofs.Blocks.MoeTrainGrad

/-!
# Top-`k` crossings under the router's own first Adam or sign step
Logits `s = a W x` at a fresh Gaussian read `W = σ Z`; the first decoupled step `W⁺ = c W - η Q(G)` with
`Q(g) = g / (|g| + ε)`: bias-corrected Adam at step one for `ε > 0`, the sign transform (`sign 0 = 0`) at `ε = 0`.
`G` is any gradient, in the `routed_*` theorems the executed routed VJP of any training uses (normalised route on
`exp s`, no bias; only the router moves, the probe `x` and the experts are fixed; no auxiliary router losses). Every
logit moves by at most `R = |a η| ‖x‖₁` relative to `c s`, so a selected member leaves only past an outsider within
`b R / c` of it (`b = 2`; `b = 1` when the rows outside the old top set get no gradient, which for routed uses means
every use selects the probe's own top set). With `H = b R / (c S)`, `S = a σ ‖x‖₂` and P503's slope `m`:
`P(flip) ≤ H m + H² k (1 - k/N) / 2` and `E[L/k] ≤ (H m + H² k (1 - 1/N) / 2) / k`. At `k = 1` the normalised
gate is constant, so the routed gradient is zero (`pull_centered`): the routed bounds are informative for `k ≥ 2`.
-/

open Finset MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.RouteFlips.FirstStep

open Gaussian Programs

variable {N n P k : ℕ}

abbrev Rows (N n : ℕ) := Fin N → Fin n → ℝ

/-- The selection-held route VJP at the scores: `Σ_e ∂gate_e/∂s_i v_e`. -/
def pull (k : ℕ) (s v : Fin N → ℝ) (i : Fin N) :=
  ∑ e, Blocks.jacN (sel N k s) e i s * v e

/-- The router weight gradient of `P` uses (inputs `X q`, contracted expert values `v q`). -/
def grad (k : ℕ) (a : ℝ) (W : Rows N n) (X : Rows P n) (v : Rows P N) :=
  Ops.linearWeightVjp a (fun q => pull k (Ops.linear a W (X q)) (v q)) X

/-- The executed normalised route on `exp s` with scalar expert values `v`. -/
def scoreLoss (k : ℕ) (s v : Fin N → ℝ) : ℝ :=
  Ops.route (fun i => Real.exp (s i)) (fun e (_ : Fin 1) => v e) k true 1 none 0

lemma route_component {D : ℕ} (k : ℕ) (s : Fin N → ℝ) (V : Rows N D) (a : ℝ) (j : Fin D) :
    Ops.route (fun i => Real.exp (s i)) V k true a none j =
      a * ∑ e, gate (sel N k s) s e * V e j := by
  have hc := congrArg (fun y : EuclideanSpace ℝ (Fin D) => y j) (route_exp_eq_routed s V k a)
  simpa [routed, Finset.sum_apply] using hc

lemma scoreLoss_eq (k : ℕ) (s v : Fin N → ℝ) :
    scoreLoss k s v = ∑ e, gate (sel N k s) s e * v e := by
  simpa only [scoreLoss, one_mul] using route_component k s (fun e (_ : Fin 1) => v e) 1 0

/-- A vector route contracted with an output cotangent `g` is `scoreLoss` at the values `a ⟨g, V e⟩`. -/
theorem contract_route {D : ℕ} (k : ℕ) (s : Fin N → ℝ) (V : Rows N D) (a : ℝ) (g : Fin D → ℝ) :
    (∑ j, g j * Ops.route (fun i => Real.exp (s i)) V k true a none j) =
      scoreLoss k s (fun e => a * ∑ j, g j * V e j) := by
  simp only [route_component, scoreLoss_eq, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact sum_congr rfl fun e _ => sum_congr rfl fun j _ => by ring

lemma gate_eq (A : Finset (Fin N)) (s : Fin N → ℝ) (e : Fin N) :
    Blocks.normGate Real.exp A e s = gate A s e := rfl

/-- The VJP is the centred gate: `p_i (v_i - Σ_e p_e v_e)`, zero off the selection. -/
lemma pull_centered (k : ℕ) (s v : Fin N → ℝ) (i : Fin N) :
    pull k s v i = gate (sel N k s) s i * (v i - scoreLoss k s v) := by
  set A := sel N k s
  have ht (e : Fin N) : Blocks.jacN A e i s * v e =
      (if e = i then gate A s i * v i else 0) - gate A s i * (gate A s e * v e) := by
    by_cases he : e ∈ A
    · by_cases hi : i ∈ A
      · simp only [Blocks.jacN, gate_eq, he, hi, and_self, ↓reduceIte]
        split_ifs with h
        · subst h
          ring
        · ring
      · have hne : e ≠ i := fun h => hi (h ▸ he)
        simp [Blocks.jacN, gate, hi, hne]
    · have hne : e ≠ i ∨ i ∉ A := by
        by_cases h : e = i
        · exact Or.inr (h ▸ he)
        · exact Or.inl h
      rcases hne with h | h <;> simp [Blocks.jacN, gate, he, h]
  change (∑ e, Blocks.jacN A e i s * v e) = _
  rw [sum_congr rfl fun e _ => ht e, sum_sub_distrib, ← Finset.mul_sum, scoreLoss_eq, mul_sub]
  simp [A]

lemma scoreLoss_deriv {s : ℝ → Fin N → ℝ} {u : Fin N → ℝ} (v : Fin N → ℝ)
    (hk : k ≤ N) (ht : s 0 ∉ cutoffTies N k) (hs : ∀ i, HasDerivAt (fun t => s t i) (u i) 0) :
    HasDerivAt (fun t => scoreLoss k (s t) v) (∑ i, pull k (s 0) v i * u i) 0 := by
  have hc : ContinuousAt s 0 := continuousAt_pi.2 fun i => (hs i).continuousAt
  have he := hc.eventually (sel_eventually_eq hk (s 0) ht)
  have hd := HasDerivAt.fun_sum (u := univ) fun e _ =>
    (Blocks.normGate_hasDerivAt (sel N k (s 0)) e hs).mul_const (v e)
  refine (hd.congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [he] with t ht'
    simp only [scoreLoss_eq, ht', gate_eq]
  · simp only [pull, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun e _ => by ring

lemma weight_adjoint (a : ℝ) (D : Rows N n) (X : Rows P n) (δ : Rows P N) :
    (∑ q, ∑ i, δ q i * Ops.linear a D (X q) i) =
      ∑ i, ∑ j, Ops.linearWeightVjp a δ X i j * D i j := by
  rw [Finset.sum_comm]
  refine sum_congr rfl fun i _ => ?_
  simp only [Ops.linear_apply, Ops.linearWeightVjp_apply, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun q _ => by ring

/-- `grad` is the derivative of the executed routed loss of the `P` uses along every weight direction `D`
    (cotangents held fixed, strict cutoff at each use). -/
theorem grad_deriv (a : ℝ) (W D : Rows N n) (X : Rows P n) (v : Rows P N)
    (hf_capacity : k ≤ N) (hd_strict : ∀ q, Ops.linear a W (X q) ∉ cutoffTies N k) :
    HasDerivAt (fun t : ℝ => ∑ q, scoreLoss k
      (Ops.linear a (fun i j => W i j + t * D i j) (X q)) (v q))
      (∑ i, ∑ j, grad k a W X v i j * D i j) 0 := by
  let s (q : Fin P) (t : ℝ) := Ops.linear a (fun i j => W i j + t * D i j) (X q)
  have h0 (q : Fin P) : s q 0 = Ops.linear a W (X q) := by simp [s]
  have hs (q : Fin P) (i : Fin N) :
      HasDerivAt (fun t => s q t i) (Ops.linear a D (X q) i) 0 := by
    simpa only [s, Ops.linear_apply] using AttnNet.hd_lin (W i) (D i) (X q) a
  have hd := HasDerivAt.fun_sum (u := univ) fun q _ =>
    scoreLoss_deriv (s := s q) (v q) hf_capacity ((h0 q).symm ▸ hd_strict q) (hs q)
  simp only [h0] at hd
  unfold grad
  rw [← weight_adjoint]
  exact hd

lemma grad_zero (a : ℝ) (W : Rows N n) (X : Rows P n) (v : Rows P N) (i : Fin N)
    (hi : ∀ q, i ∉ sel N k (Ops.linear a W (X q))) (j : Fin n) : grad k a W X v i j = 0 := by
  simp only [grad, Ops.linearWeightVjp_apply]
  apply mul_eq_zero_of_right
  refine sum_eq_zero fun q _ => ?_
  simp [pull_centered, gate, hi q]

/-- A first step: Adam moments `b₁ b₂`, damping `ε` (`0` is the sign transform), lr `η`,
    decoupled decay keep `1 - η wd > 0`. -/
structure Step where
  b₁ : ℝ
  b₂ : ℝ
  ε : ℝ
  η : ℝ
  keep : ℝ
  hr_b₁ : b₁ ≠ 1
  hr_b₂ : b₂ ≠ 1
  hr_damp : 0 ≤ ε
  hr_keep : 0 < keep

/-- The executed Adam direction at step one. -/
def dir1 (p : Step) (g : ℝ) := Ops.adamUpdate p.b₁ p.b₂ p.ε (fun _ => g) 1

lemma dir1_eq (p : Step) (g : ℝ) : dir1 p g = g / (|g| + p.ε) := by
  have hw {b : ℝ} (hb : b ≠ 1) : Ops.emaWeights b 1 0 = 1 := by
    change (1 - b) * b ^ (1 - 1) / (1 - b ^ 1) = 1
    rw [Nat.sub_self, pow_zero, mul_one, pow_one, div_self (sub_ne_zero.mpr hb.symm)]
  rw [dir1, Ops.adamUpdate_eq]
  simp only [Fin.sum_univ_one, hw p.hr_b₁, hw p.hr_b₂, one_mul, Real.sqrt_sq_eq_abs]

lemma dir1_le (p : Step) (g : ℝ) : |dir1 p g| ≤ 1 := by
  rw [dir1_eq, abs_div, abs_of_nonneg (add_nonneg (abs_nonneg g) p.hr_damp)]
  rcases (add_nonneg (abs_nonneg g) p.hr_damp).eq_or_lt with h | h
  · rw [← h, div_zero]
    exact zero_le_one
  · exact (div_le_iff₀ h).mpr (by linarith [p.hr_damp])

def nextW (p : Step) (W G : Rows N n) : Rows N n :=
  fun i j => p.keep * W i j - p.η * dir1 p (G i j)

/-- The logit move relative to the kept logits `c s`. -/
def drift (p : Step) (a : ℝ) (x : Fin n → ℝ) (W G : Rows N n) (i : Fin N) :=
  Ops.linear a (nextW p W G) x i - p.keep * Ops.linear a W x i

def radius1 (p : Step) (a : ℝ) (x : Fin n → ℝ) := |a * p.η| * ∑ j, |x j|

lemma drift_eq (p : Step) (a : ℝ) (x : Fin n → ℝ) (W G : Rows N n) (i : Fin N) :
    drift p a x W G i = -(a * p.η) * ∑ j, dir1 p (G i j) * x j := by
  simp only [drift, Ops.linear_apply, nextW, sub_mul, sum_sub_distrib, Finset.sum_mul, Finset.mul_sum,
    mul_assoc]
  rw [sub_sub_cancel_left, ← sum_neg_distrib]
  exact sum_congr rfl fun j _ => by ring

lemma drift_le (p : Step) (a : ℝ) (x : Fin n → ℝ) (W G : Rows N n) (i : Fin N) :
    |drift p a x W G i| ≤ radius1 p a x := by
  rw [drift_eq, abs_mul, abs_neg]
  refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans ?_) (abs_nonneg _)
  refine sum_le_sum fun j _ => ?_
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) (dir1_le _ _)

/-- The cross-cutoff move `b R`: `R` when the rows outside the old top set get no gradient, else `2 R`. -/
def crossRadius (sparse : Bool) (p : Step) (a : ℝ) (x : Fin n → ℝ) :=
  if sparse then radius1 p a x else 2 * radius1 p a x

/-- A selected member leaves only past an outsider whose old gap to it is below `r` when `b R < c r`. -/
lemma exit_gap (p : Step) (a : ℝ) (x : Fin n → ℝ) (W G : Rows N n) (sparse : Bool) (hk : k ≤ N)
    (hz : sparse = true → ∀ j ∉ sel N k (Ops.linear a W x), ∀ l, G j l = 0)
    {r : ℝ} (hr : crossRadius sparse p a x < p.keep * r)
    (i : Fin N) (hi : i ∈ sel N k (Ops.linear a W x))
    (hi' : i ∉ sel N k (Ops.linear a (nextW p W G) x)) :
    ∃ j ∉ sel N k (Ops.linear a W x), Ops.linear a W x i - Ops.linear a W x j < r := by
  have ha := routeSel_exp_topK (Ops.linear a W x) k hk
  have hb := routeSel_exp_topK (Ops.linear a (nextW p W G) x) k hk
  obtain ⟨j, hj, hj'⟩ := entrant ha.1 hb.1 (fun e => hi' (Eq.mpr (congrArg (i ∈ ·) e) hi))
  have hdiff : drift p a x W G j - drift p a x W G i ≤ crossRadius sparse p a x := by
    cases sparse with
    | false => exact oscillation_le_two_mul_maxAbs _ _ (drift_le p a x W G) i j
    | true =>
      have hzero : drift p a x W G j = 0 := by
        simp [drift_eq, hz rfl j hj', dir1_eq]
      rw [hzero, zero_sub]
      exact (neg_le_abs _).trans (drift_le p a x W G i)
  refine ⟨j, hj', (mul_lt_mul_iff_right₀ p.hr_keep).mp ?_⟩
  have hd := hdiff.trans_lt hr
  have hji := hb.2 j hj i hi'
  unfold drift at hd
  nlinarith

/-- Exits each with an outsider within `r` are at most the swap budget. -/
lemma exits_le (s : Fin N → ℝ) (B : Finset (Fin N)) {r : ℝ} (hr : 0 ≤ r) (hk : k ≤ N)
    (he : ∀ i ∈ sel N k s, i ∉ B → ∃ j ∉ sel N k s, s i - s j < r) :
    ((sel N k s \ B).card : ℝ) ≤ budget k r s := by
  set A := sel N k s
  have ha : TopK k A s := routeSel_exp_topK _ _ hk
  have hp : ∀ i ∈ A \ B, lost A (axis i) r s = 1 := by
    intro i hi
    obtain ⟨hia, hib⟩ := mem_sdiff.mp hi
    obtain ⟨j, hj, hg⟩ := he i hia hib
    have hn : move (axis i) r s ∉ cone A := by
      intro hm
      have h := hm i hia j hj
      have hij : i ≠ j := fun e => hj (e ▸ hia)
      simp [move, axis, hij] at h
      nlinarith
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

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- The crossing bounds at level `h`: the flip probability, and an integrable majorant of the exits. -/
def Crossing (μ : Measure Ω) (s y : Ω → Fin N → ℝ) (k : ℕ) (h : ℝ) : Prop :=
  μ.real {ω | sel N k (y ω) ≠ sel N k (s ω)} ≤ h * slope N k + h^2 * gapCost N k ∧
  ∃ f : Ω → ℝ, Integrable f μ ∧
    (∀ ω, ((sel N k (s ω) \ sel N k (y ω)).card : ℝ) ≤ f ω) ∧
    (∫ ω, f ω ∂μ) ≤ h * slope N k + h^2 * swapCost N k

/-- Any first step of any gradient at a fresh read crosses with the P503 bounds at level `h` once `b R < c S h`. -/
theorem first_crossing (p : Step) (a : ℝ) (x : Fin n → ℝ) (W G : Ω → Rows N n) (sparse : Bool) {S h : ℝ}
    (hp_fresh : Fresh μ (fun ω => Ops.linear a (W ω) x) S)
    (hd_support : sparse = true → ∀ ω j, j ∉ sel N k (Ops.linear a (W ω) x) → ∀ l, G ω j l = 0)
    (hr_top : 0 < k) (hf_capacity : k < N) (hr_sd : 0 < S) (hr_h : 0 < h)
    (hd_size : crossRadius sparse p a x < p.keep * (S * h)) :
    Crossing μ (fun ω => Ops.linear a (W ω) x) (fun ω => Ops.linear a (nextW p (W ω) (G ω)) x) k h := by
  set s := fun ω => Ops.linear a (W ω) x
  have := hp_fresh.prob
  have he (ω : Ω) := exit_gap p a x (W ω) (G ω) sparse hf_capacity.le
    (fun hsp => hd_support hsp ω) hd_size
  constructor
  · refine le_trans (measureReal_mono ?_) ((fresh_gap hp_fresh hf_capacity.le hr_sd hr_h).le.trans
      (cdf_bounds hr_top hf_capacity hr_h.le).2)
    intro ω hω
    have ha := routeSel_exp_topK (s ω) k hf_capacity.le
    have hb := routeSel_exp_topK (Ops.linear a (nextW p (W ω) (G ω)) x) k hf_capacity.le
    obtain ⟨i, hi, hi'⟩ := entrant hb.1 ha.1 (Ne.symm hω)
    exact ⟨i, hi, he ω i hi hi'⟩
  · have hm := scale_meas (N := N) S
    have hb : AEStronglyMeasurable (budget k (S*h)) (μ.map s) :=
      (budget_meas N k (S*h)).aestronglyMeasurable
    refine ⟨fun ω => budget k (S*h) (s ω), ?_,
      fun ω => exits_le (s ω) _ (mul_pos hr_sd hr_h).le hf_capacity.le (he ω), ?_⟩
    · apply (integrable_map_measure hb hp_fresh.1.aemeasurable).mp
      rw [hp_fresh.2]
      apply (integrable_map_measure (budget_meas N k (S*h)).aestronglyMeasurable hm.aemeasurable).mpr
      simpa only [Function.comp_def, budget_scale k hr_sd] using budget_int N k h
    · rw [← integral_map hp_fresh.1.aemeasurable hb, hp_fresh.2,
        integral_map hm.aemeasurable (budget_meas N k (S*h)).aestronglyMeasurable]
      simp_rw [budget_scale k hr_sd]
      exact budget_le N k h

/-- The number of selected members the step replaces. -/
def swaps (k : ℕ) (s y : Ω → Fin N → ℝ) (ω : Ω) : ℝ :=
  ((sel N k (s ω) \ sel N k (y ω)).card : ℝ)

/-- The crossing bounds at every level above `H` give them at `H`, and the actual share is integrable. -/
theorem crossing_limit {s y : Ω → Fin N → ℝ} {H : ℝ} (hr_top : 0 < k)
    (hd_swaps : AEStronglyMeasurable (swaps k s y) μ) (hd_above : ∀ h : ℝ, H < h → Crossing μ s y k h) :
    Integrable (swaps k s y) μ ∧
    μ.real {ω | sel N k (y ω) ≠ sel N k (s ω)} ≤ H * slope N k + H^2 * gapCost N k ∧
    (∫ ω, swaps k s y ω / (k : ℝ) ∂μ) ≤ (H * slope N k + H^2 * swapCost N k) / (k : ℝ) := by
  obtain ⟨f, hf, hb, _⟩ := (hd_above (H+1) (by linarith)).2
  have hi : Integrable (swaps k s y) μ := by
    refine hf.mono' hd_swaps (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by unfold swaps; positivity)]
    exact hb ω
  have ht (b : ℝ) : Tendsto (fun h : ℝ => h * slope N k + h^2 * b) (𝓝[Set.Ioi H] H)
      (𝓝 (H * slope N k + H^2 * b)) :=
    ((show Continuous (fun h : ℝ => h * slope N k + h^2 * b) by fun_prop).tendsto H).mono_left
      nhdsWithin_le_nhds
  refine ⟨hi, ge_of_tendsto (ht (gapCost N k)) ?_, ?_⟩
  · filter_upwards [self_mem_nhdsWithin] with h hh
    exact (hd_above h hh).1
  · rw [integral_div]
    have hk : (0 : ℝ) < k := by exact_mod_cast hr_top
    refine div_le_div_of_nonneg_right (ge_of_tendsto (ht (swapCost N k)) ?_) hk.le
    filter_upwards [self_mem_nhdsWithin] with h hh
    obtain ⟨g, hg, he, hI⟩ := (hd_above h hh).2
    exact (integral_mono hi hg he).trans hI

/-! ### Measurability of everything read through the executed selection -/

/-- The executed sort's comparison table. -/
def keys (s : Fin N → ℝ) (i j : Fin N) : Bool := decide (¬ Real.exp (s i) + 0 < Real.exp (s j) + 0)

lemma keys_meas : Measurable (keys (N := N)) := by
  refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => measurable_to_bool ?_
  have he : (fun s => keys s i j) ⁻¹' {true} = {s : Fin N → ℝ | Real.exp (s i) + 0 < Real.exp (s j) + 0}ᶜ := by
    ext s
    simp [keys]
  rw [he]
  exact (measurableSet_lt ((Real.measurable_exp.comp (measurable_pi_apply i)).add_const 0)
    ((Real.measurable_exp.comp (measurable_pi_apply j)).add_const 0)).compl

/-- A map read through the executed selection is measurable when each of its branches is. -/
lemma sel_comp {α γ : Type*} [MeasurableSpace α] [MeasurableSpace γ] {s : α → Fin N → ℝ}
    (hs : Measurable s) {F : Finset (Fin N) → α → γ} (hF : ∀ A, Measurable (F A)) :
    Measurable fun x => F (sel N k (s x)) x := by
  let T (b : Fin N → Fin N → Bool) : Finset (Fin N) := (((List.finRange N).mergeSort b).take k).toFinset
  have hT : Measurable fun q : α × (Fin N → Fin N → Bool) => F (T q.2) q.1 :=
    measurable_from_prod_countable_left fun b => hF (T b)
  exact hT.comp (measurable_id.prodMk (keys_meas.comp hs))

lemma pull_meas {α : Type*} [MeasurableSpace α] {s v : α → Fin N → ℝ} (hs : Measurable s)
    (hv : Measurable v) (i : Fin N) : Measurable fun x => pull k (s x) (v x) i := by
  refine sel_comp (F := fun A x => ∑ e, Blocks.jacN A e i (s x) * v x e) hs fun A => ?_
  refine Finset.measurable_sum _ fun e _ => Measurable.mul ?_ (measurable_pi_apply e |>.comp hv)
  unfold Blocks.jacN Blocks.normGate
  split_ifs <;> fun_prop

/-! ### The router's own first step at a Gaussian init -/

def initW (σ : ℝ) (Z : Rows N n) : Rows N n := fun i j => σ * Z i j

private lemma probe_pos {x : Fin n → ℝ} (hx : x ≠ 0) : 0 < ∑ j, x j ^ 2 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.mp hx
  exact lt_of_lt_of_le (sq_pos_of_ne_zero hj) (single_le_sum (fun i _ => sq_nonneg (x i)) (mem_univ j))

private lemma read_eq (a σ : ℝ) (x : Fin n → ℝ) :
    (fun Z : Rows N n => Ops.linear a (initW σ Z) x) = fun Z => Ops.linear (a * σ) Z x := by
  funext Z i
  simp only [Ops.linear_apply, initW, Finset.sum_mul]
  exact sum_congr rfl fun j _ => by ring

/-- The router's own first step on its executed routed gradient, at every level `h` with `b R < c S h`.
    `sparse` needs every use to select the probe's old top set (both have `k` members) for every draw. -/
theorem routed_first (p : Step) (a σ : ℝ) (x : Fin n → ℝ) (X : Rows N n → Rows P n)
    (v : Rows N n → Rows P N) (sparse : Bool) {h : ℝ}
    (hd_uses : sparse = true → ∀ Z q,
      sel N k (Ops.linear a (initW σ Z) (X Z q)) ⊆ sel N k (Ops.linear a (initW σ Z) x))
    (hr_top : 0 < k) (hf_capacity : k < N) (hr_scale : 0 < a * σ) (hd_input : x ≠ 0) (hr_h : 0 < h)
    (hd_size : crossRadius sparse p a x < p.keep * (a * σ * Real.sqrt (∑ j, x j ^ 2) * h)) :
    Crossing (Measure.pi fun _ : Fin N => stdPi n) (fun Z => Ops.linear a (initW σ Z) x)
      (fun Z => Ops.linear a (nextW p (initW σ Z) (grad k a (initW σ Z) (X Z) (v Z))) x) k h := by
  refine first_crossing p a x (initW σ) (fun Z => grad k a (initW σ Z) (X Z) (v Z)) sparse ?_ ?_
    hr_top hf_capacity (mul_pos hr_scale (Real.sqrt_pos.mpr (probe_pos hd_input))) hr_h hd_size
  · rw [read_eq]
    exact linear_fresh _ _
  · intro hsp Z j hj
    exact grad_zero a (initW σ Z) (X Z) (v Z) j fun q hjq => hj (hd_uses hsp Z q hjq)

/-- The endpoint law at `H = b |a η| ‖x‖₁ / (c a σ ‖x‖₂)` for measurable inputs and cotangents:
    `P(flip) ≤ H m + H² k (1 - k/N) / 2` and `E[L/k] ≤ (H m + H² k (1 - 1/N) / 2) / k`. -/
theorem routed_endpoint (p : Step) (a σ : ℝ) (x : Fin n → ℝ) (X : Rows N n → Rows P n)
    (v : Rows N n → Rows P N) (sparse : Bool)
    (hd_uses : sparse = true → ∀ Z q,
      sel N k (Ops.linear a (initW σ Z) (X Z q)) ⊆ sel N k (Ops.linear a (initW σ Z) x))
    (hd_inputs : Measurable X) (hd_cotangents : Measurable v)
    (hr_top : 0 < k) (hf_capacity : k < N) (hr_scale : 0 < a * σ) (hd_input : x ≠ 0) :
    let ν := Measure.pi fun _ : Fin N => stdPi n
    let s := fun Z : Rows N n => Ops.linear a (initW σ Z) x
    let y := fun Z => Ops.linear a (nextW p (initW σ Z) (grad k a (initW σ Z) (X Z) (v Z))) x
    let H := crossRadius sparse p a x / (p.keep * (a * σ * Real.sqrt (∑ j, x j ^ 2)))
    Integrable (swaps k s y) ν ∧
    ν.real {Z | sel N k (y Z) ≠ sel N k (s Z)} ≤ H * slope N k + H^2 * (k * (1 - k / (N : ℝ)) / 2) ∧
    (∫ Z, swaps k s y Z / (k : ℝ) ∂ν) ≤ (H * slope N k + H^2 * (k * (1 - 1 / (N : ℝ)) / 2)) / (k : ℝ) := by
  intro ν s y H
  have hS : 0 < a * σ * Real.sqrt (∑ j, x j ^ 2) :=
    mul_pos hr_scale (Real.sqrt_pos.mpr (probe_pos hd_input))
  have hden := mul_pos p.hr_keep hS
  have hH : 0 ≤ H := div_nonneg (by unfold crossRadius radius1; split <;> positivity) hden.le
  have hs : Measurable s := by
    rw [show s = _ from read_eq a σ x]
    exact (linear_fresh (N := N) (a * σ) x).1
  have hG : Measurable fun Z => grad k a (initW σ Z) (X Z) (v Z) := by
    refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
    simp only [grad, Ops.linearWeightVjp_apply]
    refine Measurable.const_mul (Finset.measurable_sum _ fun q _ => Measurable.mul ?_ ?_) _
    · refine pull_meas (measurable_pi_iff.mpr fun e => ?_) ((measurable_pi_apply q).comp hd_cotangents) i
      simp only [Ops.linear_apply, initW]
      have hX (l : Fin n) : Measurable fun Z => X Z q l :=
        (measurable_pi_apply l).comp ((measurable_pi_apply q).comp hd_inputs)
      fun_prop
    · exact (measurable_pi_apply j).comp ((measurable_pi_apply q).comp hd_inputs)
  have hy : Measurable y := by
    refine measurable_pi_iff.mpr fun i => ?_
    have hGij (l : Fin n) : Measurable fun Z => grad k a (initW σ Z) (X Z) (v Z) i l :=
      (measurable_pi_apply l).comp ((measurable_pi_apply i).comp hG)
    simp only [y, Ops.linear_apply, nextW, dir1_eq, initW]
    fun_prop
  have hsw : Measurable (swaps k s y) :=
    sel_comp (F := fun A Z => ((A \ sel N k (y Z)).card : ℝ)) hs fun A =>
      sel_comp (F := fun B _ => ((A \ B).card : ℝ)) hy fun _ => measurable_const
  obtain ⟨hgap, hswap⟩ := costs hf_capacity.le (hr_top.trans hf_capacity)
  rw [← hgap, ← hswap]
  refine crossing_limit hr_top hsw.aestronglyMeasurable fun h hh => ?_
  refine routed_first p a σ x X v sparse hd_uses hr_top hf_capacity hr_scale hd_input (hH.trans_lt hh) ?_
  have := (div_lt_iff₀ hden).mp hh
  linarith

/-- One training use at the probe (any measurable cotangent): the halved radius `b = 1` holds, `H = R / (c S)`. -/
theorem single_use_endpoint (p : Step) (a σ : ℝ) (x : Fin n → ℝ) (v : Rows N n → Rows 1 N)
    (hd_cotangents : Measurable v) (hr_top : 0 < k) (hf_capacity : k < N) (hr_scale : 0 < a * σ)
    (hd_input : x ≠ 0) :
    let ν := Measure.pi fun _ : Fin N => stdPi n
    let s := fun Z : Rows N n => Ops.linear a (initW σ Z) x
    let y := fun Z => Ops.linear a (nextW p (initW σ Z) (grad k a (initW σ Z) (fun _ => x) (v Z))) x
    let H := radius1 p a x / (p.keep * (a * σ * Real.sqrt (∑ j, x j ^ 2)))
    Integrable (swaps k s y) ν ∧
    ν.real {Z | sel N k (y Z) ≠ sel N k (s Z)} ≤ H * slope N k + H^2 * (k * (1 - k / (N : ℝ)) / 2) ∧
    (∫ Z, swaps k s y Z / (k : ℝ) ∂ν) ≤ (H * slope N k + H^2 * (k * (1 - 1 / (N : ℝ)) / 2)) / (k : ℝ) :=
  routed_endpoint p a σ x (fun _ _ => x) v true (fun _ _ _ => subset_rfl) measurable_const hd_cotangents
    hr_top hf_capacity hr_scale hd_input

end TensorEngine.RouteFlips.FirstStep
