/- The shipped deterministic lr and ε at x* (`Setup.shipStep`: SGD at lr c n^(μ - gradExp), Adam's first step at lr
   c n^μ with ε = ε₀ n^gradExp): every probe is O_P(1) and every weight's local action is Θ_P(1). Per draw the
   shipped step is a normalised one with a random step constant (SGD) or relative ε (Adam), set by the gradient's RMS
   over n^gradExp (Θ_P(1) at x*): stability is `stable_of_step`, and each action is at least a normalised run's
   (`action_mono`). Only x* is claimed: the lexicographic statement does not transfer to shipped coordinates. -/
import TensorEngine.Soundness.AtXstar
import TensorEngine.Soundness.Backprop
import TensorEngine.Soundness.NonDegK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight)

/-- `X ≳ n^e` makes `X / n^e ≳ 1`. -/
private lemma aboveP_div_rpow {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → ℝ} {e : ℝ} (h : AboveP μ X fun n _ => (n : ℝ) ^ e) :
    AboveP μ (fun n ω => X n ω / (n : ℝ) ^ e) fun _ _ => 1 := by
  intro δ hδ
  obtain ⟨b, hb, hB⟩ := h δ hδ
  refine ⟨b, hb, ?_⟩
  filter_upwards [hB, eventually_gt_atTop 0] with n h1 hn
  refine (measure_mono fun ω (hω : X n ω / (n : ℝ) ^ e < b * 1) => ?_).trans h1
  show X n ω < b * (n : ℝ) ^ e
  rwa [mul_one, div_lt_iff₀ (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) e)] at hω

/-- Rows `∑_j -A_ij β_i u_j²`: raising every weight `A_ij ≥ 0` by the factor `κ` raises the rows' RMS by `κ`. -/
private lemma rows_mono {m w : ℕ} (β : Fin m → ℝ) (u : Fin w → ℝ) (A A' : Fin m → Fin w → ℝ)
    {a a' : Fin m → Fin w → ℝ} {κ : ℝ} (hκ : 0 ≤ κ) (hA : ∀ i j, 0 ≤ A i j) (h : ∀ i j, κ * A i j ≤ A' i j)
    (ha : ∀ i j, a i j = -(A i j * β i * u j ^ 2)) (ha' : ∀ i j, a' i j = -(A' i j * β i * u j ^ 2)) :
    κ * rms (fun i => ∑ j, a i j) ≤ rms (fun i => ∑ j, a' i j) := by
  have e : ∀ B b : Fin m → Fin w → ℝ, (∀ i j, b i j = -(B i j * β i * u j ^ 2)) → ∀ i,
      ∑ j, b i j = -(β i * ∑ j, B i j * u j ^ 2) := fun B b hb i => by
    rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun j _ => by
      rw [hb]
      ring
  have hS : ∀ i, 0 ≤ ∑ j, A i j * u j ^ 2 := fun i =>
    Finset.sum_nonneg fun j _ => mul_nonneg (hA i j) (sq_nonneg _)
  have hle : ∀ i, κ * ∑ j, A i j * u j ^ 2 ≤ ∑ j, A' i j * u j ^ 2 := fun i => by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (h i j) (sq_nonneg _)
  calc κ * rms (fun i => ∑ j, a i j) = rms (fun i => κ * ∑ j, a i j) := by rw [rms_smul, abs_of_nonneg hκ]
    _ ≤ _ := rms_mono fun i => by
      rw [e A a ha i, e A' a' ha' i, mul_neg, abs_neg, abs_neg, abs_mul, abs_mul, abs_mul, abs_of_nonneg hκ,
        abs_of_nonneg (hS i), abs_of_nonneg ((mul_nonneg hκ (hS i)).trans (hle i))]
      calc κ * (|β i| * ∑ j, A i j * u j ^ 2) = |β i| * (κ * ∑ j, A i j * u j ^ 2) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (hle i) (abs_nonneg _)

namespace Setup

variable {k d n : ℕ} (S : Setup k d)

/-- A step entry's weight on its gradient: `Opt.dir ε r v = wt o ε r v * v`. -/
private def wt : Opt → ℝ → ℝ → ℝ → ℝ
  | .sgd, _, r, _ => r⁻¹
  | .adam, ε, r, v => (|v| + ε * r)⁻¹

private lemma dir_eq (o : Opt) (ε r v : ℝ) : o.dir ε r v = wt o ε r v * v := by
  cases o <;> simp [Opt.dir, wt, Programs.Training.adamDir, div_eq_inv_mul]

private lemma wt_nonneg (o : Opt) {ε r v : ℝ} (hε : 0 ≤ ε) (hr : 0 ≤ r) : 0 ≤ wt o ε r v := by
  cases o <;> simp only [wt] <;> positivity

/-- The shipped weight is at most `(1 + 1/ε₀)/s`. -/
private lemma wt_ship_le (o : Opt) {ε s : ℝ} (hε : 0 < ε) (hs : 0 < s) (v : ℝ) :
    wt o ε s v ≤ (1 + ε⁻¹) * s⁻¹ := by
  have h1 : 1 ≤ 1 + ε⁻¹ := le_add_of_nonneg_right (inv_nonneg.2 hε.le)
  cases o with
  | sgd => exact le_mul_of_one_le_left (inv_nonneg.2 hs.le) h1
  | adam =>
    calc (|v| + ε * s)⁻¹ ≤ (ε * s)⁻¹ := inv_anti₀ (mul_pos hε hs) (le_add_of_nonneg_left (abs_nonneg v))
      _ = ε⁻¹ * s⁻¹ := mul_inv ε s
      _ ≤ _ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) (inv_nonneg.2 hs.le)

/-- Where `r ≥ b s`, the normalised weight with ε₀/b, times `min b 1`, is at most the shipped one. -/
private lemma wt_cmp (o : Opt) {ε b r s : ℝ} (hε : 0 < ε) (hb : 0 < b) (hs : 0 < s) (hbr : b * s ≤ r) (v : ℝ) :
    min b 1 * wt o (ε / b) r v ≤ wt o ε s v := by
  have hr : 0 < r := (mul_pos hb hs).trans_le hbr
  cases o with
  | sgd =>
    calc min b 1 * r⁻¹ ≤ b * r⁻¹ := mul_le_mul_of_nonneg_right (min_le_left _ _) (inv_nonneg.2 hr.le)
      _ ≤ s⁻¹ := by
        rw [← div_eq_mul_inv, div_le_iff₀ hr, inv_mul_eq_div, le_div_iff₀ hs]
        exact hbr
  | adam =>
    have h : ε * s ≤ ε / b * r := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hb]
      nlinarith [mul_le_mul_of_nonneg_left hbr hε.le]
    calc min b 1 * (|v| + ε / b * r)⁻¹ ≤ 1 * (|v| + ε / b * r)⁻¹ :=
          mul_le_mul_of_nonneg_right (min_le_right _ _) (inv_nonneg.2 (by positivity))
      _ ≤ (|v| + ε * s)⁻¹ := by
        rw [one_mul]
        exact inv_anti₀ (by positivity) (by linarith)

private lemma step_eq (p : Coord k → ℝ) (θ : Par k d n → ℝ) :
    S.step p θ = fun e => -(S.c (layer e, .mu) * (n : ℝ) ^ p (layer e, .mu) *
      wt S.opt S.ε₀ (layerRms (S.grad θ) (layer e)) (S.grad θ e)) * S.grad θ e := by
  funext e
  rw [step, dir_eq]
  ring

private lemma shipStep_eq (g : Fin (k + 1) → ℝ) (p : Coord k → ℝ) (θ : Par k d n → ℝ) :
    S.shipStep g p θ = fun e => -(S.c (layer e, .mu) * (n : ℝ) ^ p (layer e, .mu) *
      wt S.opt S.ε₀ ((n : ℝ) ^ g (layer e)) (S.grad θ e)) * S.grad θ e := by
  funext e
  rw [shipStep, dir_eq]
  ring

omit S in
private lemma layerRms_le {f h : Par k d n → ℝ} {l : Fin (k + 1)} {a : ℝ} (ha : 0 ≤ a)
    (hf : ∀ e, layer e = l → |f e| ≤ a * |h e|) : layerRms f l ≤ a * layerRms h l := by
  unfold layerRms
  rw [← Real.sqrt_sq ha, ← Real.sqrt_mul (sq_nonneg a), mul_div_assoc']
  refine Real.sqrt_le_sqrt (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _))
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun e he => ?_
  calc f e ^ 2 = |f e| ^ 2 := (sq_abs _).symm
    _ ≤ (a * |h e|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hf e (Finset.mem_filter.1 he).2) 2
    _ = a ^ 2 * h e ^ 2 := by rw [mul_pow, sq_abs]

/-- The shipped step's layer RMS: at most `c n^μ (1 + 1/ε₀)` times the gradient's RMS over `n^g`. -/
private lemma layerRms_shipStep_le (hS : Hyp S) (hn : 0 < n) (g : Fin (k + 1) → ℝ) (p : Coord k → ℝ)
    (θ : Par k d n → ℝ) (l : Fin (k + 1)) :
    layerRms (S.shipStep g p θ) l ≤
      S.c (l, .mu) * (n : ℝ) ^ p (l, .mu) * ((1 + S.ε₀⁻¹) * ((n : ℝ) ^ g l)⁻¹) * layerRms (S.grad θ) l := by
  have hs : 0 < (n : ℝ) ^ g l := Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _
  have hc : 0 ≤ S.c (l, .mu) * (n : ℝ) ^ p (l, .mu) :=
    mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  refine layerRms_le (mul_nonneg hc (mul_nonneg (by positivity [hS.eps]) (inv_nonneg.2 hs.le))) fun e he => ?_
  subst he
  rw [S.shipStep_eq, abs_mul, abs_neg, abs_of_nonneg (mul_nonneg hc (wt_nonneg _ hS.eps.le hs.le))]
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (wt_ship_le _ hS.eps hs _) hc) (abs_nonneg _)

/-- A weight's local action under a step `-α ∘ ∇` grows by `κ` when every weight `α ≥ 0` of its entries does. -/
private lemma action_mono (hS : Hyp S) (θ : Par k d n → ℝ) (l : Fin (k + 1)) {α α' : Par k d n → ℝ} {κ : ℝ}
    (hκ : 0 ≤ κ) (hα : ∀ e, layer e = l → 0 ≤ α e) (h : ∀ e, layer e = l → κ * α e ≤ α' e) :
    κ * S.probeAt θ (θ + fun e => -α e * S.grad θ e) (.action l) ≤
      S.probeAt θ (θ + fun e => -α' e * S.grad θ e) (.action l) := by
  simp only [probeAt, add_sub_cancel_left]
  rcases layer_cases (l := l) with rfl | rfl | ⟨m, rfl⟩
  · have hk : 0 < k := hS.depth
    simp only [Fin.val_zero, hk, ite_true, S.pre_zero]
    refine rows_mono (fun i => deriv S.ℓ (S.out θ θ 0) * S.bp θ 0 i) S.x (fun i a => α (.inl (i, a)))
      (fun i a => α' (.inl (i, a))) hκ (fun i a => hα _ rfl) (fun i a => h _ rfl) ?_ ?_ <;>
    · intro i a
      rw [S.grad_eq hS]
      simp only [gradDir]
      ring
  · simp only [Fin.val_last, lt_irrefl, ite_false]
    have hout : ∀ θW : Par k d n → ℝ,
        S.out θW θ = fun _ => ∑ j, θW (.inr (.inr j)) * S.φ (S.pre θ θ (k - 1) j) := fun θW =>
      funext fun i => by rw [Fin.fin_one_eq_zero i, out_eq]
    rw [hout, hout]
    refine rows_mono (fun _ => deriv S.ℓ (S.out θ θ 0)) (fun j => S.φ (S.pre θ θ (k - 1) j))
      (fun _ j => α (.inr (.inr j))) (fun _ j => α' (.inr (.inr j))) hκ (fun _ j => hα _ rfl)
      (fun _ j => h _ rfl) ?_ ?_ <;>
    · intro i j
      rw [S.grad_eq hS]
      simp only [gradDir]
      ring
  · have hlt : (hidL m).val < k := by
      have := m.isLt
      simp only [hidL]
      omega
    simp only [hlt, ite_true]
    rw [show ((hidL m : Fin (k + 1)) : ℕ) = m.val + 1 from rfl, S.pre_succ _ _ m.isLt, S.pre_succ _ _ m.isLt]
    refine rows_mono (fun i => deriv S.ℓ (S.out θ θ 0) * S.bp θ (m.val + 1) i) (fun j => S.φ (S.pre θ θ m.val j))
      (fun i j => α (.inr (.inl (m, i, j)))) (fun i j => α' (.inr (.inl (m, i, j)))) hκ (fun i j => hα _ rfl)
      (fun i j => h _ rfl) ?_ ?_ <;>
    · intro i j
      rw [S.grad_eq hS]
      simp only [gradDir, Fin.eta]
      ring

private lemma hyp_eps (hS : Hyp S) {ε : ℝ} (hε : 0 < ε) : Hyp { S with ε₀ := ε } :=
  { hS with eps := hε }

/-! The network does not read ε₀. -/

private lemma pre_eps (ε : ℝ) : ({ S with ε₀ := ε } : Setup k d).pre (n := n) = S.pre := by
  funext θW θx m
  induction m generalizing θW θx with
  | zero => rfl
  | succ m ih => simp only [pre, ih]

private lemma probeAt_eps (ε : ℝ) : ({ S with ε₀ := ε } : Setup k d).probeAt (n := n) = S.probeAt := by
  funext θ₀ θ₁ q
  rcases q with (t | t | l) <;> try rcases t with (m | m | _)
  all_goals simp only [probeAt, value, out, pre_eps]

private lemma grad_eps (ε : ℝ) : ({ S with ε₀ := ε } : Setup k d).grad (n := n) = S.grad := by
  funext θ e
  simp only [grad, out, pre_eps]

end Setup

/-- The shipped deterministic lr and ε at x*: every probe is O_P(1) and every weight's local action is Θ_P(1). -/
theorem shipped_xstar (k : ℕ) {d : ℕ} (S : Setup k d) (hS : Hyp S) :
    (∀ q, BigOP (law k d) (S.shipProbe (gradExp k) (xstar k) q) 0) ∧
      ∀ l, ThetaP (law k d) (S.shipProbe (gradExp k) (xstar k) (.action l)) 0 := by
  have hG := gradRms_xstar S hS (deepInit_all k) (backpropInit_all k)
  have hstab : ∀ q, BigOP (law k d) (S.shipProbe (gradExp k) (xstar k) q) 0 := fun q =>
    stable_of_step S hS (Δ := fun _ z => S.shipStep (gradExp k) (xstar k) (S.init (xstar k) z)) (fun l => by
      refine ((hG l).1.const_mul (a := S.c (l, .mu) * (1 + S.ε₀⁻¹))
        (mul_nonneg (hS.consts _).le (by positivity [hS.eps]))).mono ?_
      filter_upwards [eventually_gt_atTop 0] with n hn z
      rw [div_le_iff₀ (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _)]
      refine (S.layerRms_shipStep_le hS hn _ _ _ l).trans (le_of_eq ?_)
      simp only [Setup.gradRms]
      ring) q
  refine ⟨hstab, fun l => ⟨hstab (.action l), ?_⟩⟩
  have hR : AboveP (law k d) (fun n z => layerRms (S.grad (S.init (xstar k) z)) l / (n : ℝ) ^ gradExp k l)
      fun _ _ => 1 := aboveP_div_rpow (hG l).2
  suffices AboveP (law k d) (S.shipProbe (gradExp k) (xstar k) (.action l)) fun _ _ => 1 by simpa using this
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨b, hb, hB⟩ := hR (δ / 2) hδ2
  obtain ⟨b', hb', hB'⟩ := aboveP_action (S.hyp_eps hS (div_pos hS.eps hb)) (deepInit_all k) (backpropDeloc_all k)
    (nonDeg_all k) l (δ / 2) hδ2
  refine ⟨min b 1 * b', mul_pos (lt_min hb one_pos) hb', ?_⟩
  filter_upwards [hB, hB', eventually_gt_atTop 0] with n h1 h2 hn
  refine measure_le_of_union h1 h2 fun z hz => ?_
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, mul_one] at hc hz
  set θ₀ := S.init (xstar k) z
  have hs : 0 < (n : ℝ) ^ gradExp k l := Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _
  have key := S.action_mono hS θ₀ l (κ := min b 1) (le_min hb.le zero_le_one)
    (α := fun e => S.c (layer e, .mu) * (n : ℝ) ^ xstar k (layer e, .mu) *
      Setup.wt S.opt (S.ε₀ / b) (layerRms (S.grad θ₀) (layer e)) (S.grad θ₀ e))
    (α' := fun e => S.c (layer e, .mu) * (n : ℝ) ^ xstar k (layer e, .mu) *
      Setup.wt S.opt S.ε₀ ((n : ℝ) ^ gradExp k (layer e)) (S.grad θ₀ e))
    (fun e _ => mul_nonneg (mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _))
      (Setup.wt_nonneg _ (div_pos hS.eps hb).le (Real.sqrt_nonneg _)))
    (fun e he => by
      subst he
      rw [mul_left_comm]
      exact mul_le_mul_of_nonneg_left (Setup.wt_cmp _ hS.eps hb hs ((le_div_iff₀ hs).1 hc.1) _)
        (mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _)))
  have eT : ({ S with ε₀ := S.ε₀ / b } : Setup k d).probe (xstar k) (.action l) n z =
      S.probeAt θ₀ (θ₀ + fun e => -(S.c (layer e, .mu) * (n : ℝ) ^ xstar k (layer e, .mu) *
        Setup.wt S.opt (S.ε₀ / b) (layerRms (S.grad θ₀) (layer e)) (S.grad θ₀ e)) * S.grad θ₀ e) (.action l) := by
    simp only [Setup.probe, Setup.step_eq, Setup.probeAt_eps, Setup.grad_eps]
    rfl
  have eS : S.shipProbe (gradExp k) (xstar k) (.action l) n z =
      S.probeAt θ₀ (θ₀ + fun e => -(S.c (layer e, .mu) * (n : ℝ) ^ xstar k (layer e, .mu) *
        Setup.wt S.opt S.ε₀ ((n : ℝ) ^ gradExp k (layer e)) (S.grad θ₀ e)) * S.grad θ₀ e) (.action l) := by
    simp only [Setup.shipProbe]
    rw [S.shipStep_eq]
  rw [← eT, ← eS] at key
  nlinarith [mul_le_mul_of_nonneg_left hc.2 (le_min hb.le zero_le_one)]

end TensorEngine.Soundness
