/- The limit objects of the k = 2 step (scales, α, β, F, the coherence and output-update limits) and their signs S1-S4,
   by pairing under sign flips of the Gaussian coordinates. -/
import TensorEngine.Soundness.K2Model
import TensorEngine.Soundness.Resp

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdPi)
open Programs.Training (memLp_of_sq_bound)

/-! ## Pairing tools -/

section Aux

variable {m : ℕ}

/-- A continuous function of at most linear growth. -/
private def GLin (f : (Fin m → ℝ) → ℝ) : Prop := Continuous f ∧ ∃ C, 0 ≤ C ∧ ∀ r, |f r| ≤ C * ‖r‖

private lemma GLin.coord (i : Fin m) : GLin fun r : Fin m → ℝ => r i :=
  ⟨continuous_apply i, 1, zero_le_one, fun r => by simpa using norm_le_pi_norm r i⟩

private lemma GLin.lip {f : (Fin m → ℝ) → ℝ} {g : ℝ → ℝ} {K : NNReal} (hg : LipschitzWith K g) (h0 : g 0 = 0)
    (hf : GLin f) : GLin fun r => g (f r) := by
  obtain ⟨hc, C, hC, hb⟩ := hf
  refine ⟨hg.continuous.comp hc, K * C, by positivity, fun r => ?_⟩
  have h : |g (f r)| ≤ K * |f r| := by simpa [Real.dist_eq, h0] using hg.dist_le_mul (f r) 0
  calc |g (f r)| ≤ K * |f r| := h
    _ ≤ K * (C * ‖r‖) := mul_le_mul_of_nonneg_left (hb r) K.2
    _ = _ := by ring

private lemma GLin.add {f g : (Fin m → ℝ) → ℝ} (hf : GLin f) (hg : GLin g) : GLin fun r => f r + g r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  obtain ⟨hgc, D, hD, hgD⟩ := hg
  refine ⟨hfc.add hgc, C + D, add_nonneg hC hD, fun r => ?_⟩
  calc |f r + g r| ≤ |f r| + |g r| := abs_add_le _ _
    _ ≤ C * ‖r‖ + D * ‖r‖ := add_le_add (hfC r) (hgD r)
    _ = _ := by ring

private lemma GLin.sub {f g : (Fin m → ℝ) → ℝ} (hf : GLin f) (hg : GLin g) : GLin fun r => f r - g r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  obtain ⟨hgc, D, hD, hgD⟩ := hg
  refine ⟨hfc.sub hgc, C + D, add_nonneg hC hD, fun r => ?_⟩
  calc |f r - g r| ≤ |f r| + |g r| := abs_sub _ _
    _ ≤ C * ‖r‖ + D * ‖r‖ := add_le_add (hfC r) (hgD r)
    _ = _ := by ring

private lemma GLin.const_mul {f : (Fin m → ℝ) → ℝ} (c : ℝ) (hf : GLin f) : GLin fun r => c * f r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  refine ⟨continuous_const.mul hfc, |c| * C, mul_nonneg (abs_nonneg _) hC, fun r => ?_⟩
  rw [abs_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hfC r) (abs_nonneg _)

/-- A bounded continuous factor keeps linear growth. -/
private lemma GLin.mul_bdd {f g : (Fin m → ℝ) → ℝ} (hf : GLin f) (hg : Continuous g) {L : ℝ} (hL : 0 ≤ L)
    (hgb : ∀ r, |g r| ≤ L) : GLin fun r => g r * f r := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  refine ⟨hg.mul hfc, L * C, mul_nonneg hL hC, fun r => ?_⟩
  rw [abs_mul, mul_assoc]
  exact mul_le_mul (hgb r) (hfC r) (abs_nonneg _) hL

/-- A product of two functions of linear growth is in L². -/
private lemma GLin.memLp_mul {f g : (Fin m → ℝ) → ℝ} (hf : GLin f) (hg : GLin g) :
    MemLp (fun r => f r * g r) 2 (stdPi m) := by
  obtain ⟨hfc, C, hC, hfC⟩ := hf
  obtain ⟨hgc, D, hD, hgD⟩ := hg
  refine memLp_of_sq_bound (hfc.mul hgc).aestronglyMeasurable (C * D) fun r => ?_
  rw [abs_mul]
  calc |f r| * |g r| ≤ (C * ‖r‖) * (D * ‖r‖) :=
        mul_le_mul (hfC r) (hgD r) (abs_nonneg _) (mul_nonneg hC (norm_nonneg _))
    _ = C * D * ‖r‖ ^ 2 := by ring
    _ ≤ C * D * (1 + ‖r‖) ^ 2 := by
        gcongr
        linarith [norm_nonneg r]

private lemma GLin.integrable_mul {f g : (Fin m → ℝ) → ℝ} (hf : GLin f) (hg : GLin g) :
    Integrable (fun r => f r * g r) (stdPi m) :=
  (hf.memLp_mul hg).integrable one_le_two

private lemma GLin.integrable_sq {f : (Fin m → ℝ) → ℝ} (hf : GLin f) : Integrable (fun r => f r ^ 2) (stdPi m) := by
  simpa [sq] using hf.integrable_mul hf

/-- A nonnegative integrable function that is almost surely nonzero has a positive integral. -/
private lemma integral_pos_of_ae {f : (Fin m → ℝ) → ℝ} (hf : ∀ r, 0 ≤ f r) (hi : Integrable f (stdPi m))
    (hne : ∀ᵐ r ∂(stdPi m), f r ≠ 0) : 0 < ∫ r, f r ∂(stdPi m) := by
  rw [integral_pos_iff_support_of_nonneg hf hi, pos_iff_ne_zero]
  intro h0
  obtain ⟨r, h1, h3⟩ := (hne.and (measure_eq_zero_iff_ae_notMem.1 h0)).exists
  exact h3 (by simpa using h1)

/-- A nonzero multiple of a coordinate misses every null set almost surely. -/
private lemma null_coord (i : Fin m) {c : ℝ} (hc : c ≠ 0) {N : Set ℝ} (hN : volume N = 0) :
    stdPi m {r | c * r i ∈ N} = 0 := by
  have := stdG_lin_null (c := Pi.single i c) (N := N) (fun h => hc (by simpa using congrFun h i)) hN
  rw [Programs.stdG_fin] at this
  simpa [Pi.single_apply, mul_comm] using this

private lemma integral_comp_mp {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : AEStronglyMeasurable F (stdPi m)) :
    ∫ r, F (T r) ∂(stdPi m) = ∫ r, F r ∂(stdPi m) := by
  calc ∫ r, F (T r) ∂(stdPi m) = ∫ x, F x ∂((stdPi m).map T) :=
        (integral_map hT.measurable.aemeasurable (by rwa [hT.map_eq])).symm
    _ = _ := by rw [hT.map_eq]

/-- Pairing r with T r: the integral is half the integral of the pair sum. -/
private lemma two_mul_integral_pair {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : Integrable F (stdPi m)) :
    2 * ∫ r, F r ∂(stdPi m) = ∫ r, (F r + F (T r)) ∂(stdPi m) := by
  have h := integral_add hF (hT.integrable_comp_of_integrable hF)
  simp only [Function.comp_apply] at h
  rw [h, integral_comp_mp hT hF.aestronglyMeasurable]
  ring

private lemma integral_nonneg_of_pair {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : Integrable F (stdPi m)) (h : ∀ r, 0 ≤ F r + F (T r)) :
    0 ≤ ∫ r, F r ∂(stdPi m) := by
  have := two_mul_integral_pair hT hF
  have : 0 ≤ ∫ r, (F r + F (T r)) ∂(stdPi m) := integral_nonneg h
  linarith

private lemma integral_pos_of_pair {T : (Fin m → ℝ) → Fin m → ℝ} (hT : MeasurePreserving T (stdPi m) (stdPi m))
    {F : (Fin m → ℝ) → ℝ} (hF : Integrable F (stdPi m)) (h : ∀ r, 0 ≤ F r + F (T r))
    (hne : ∀ᵐ r ∂(stdPi m), F r + F (T r) ≠ 0) : 0 < ∫ r, F r ∂(stdPi m) := by
  have := two_mul_integral_pair hT hF
  have := integral_pos_of_ae h (hF.add (hT.integrable_comp_of_integrable hF)) hne
  linarith

end Aux

section PairSign

variable {k d : ℕ} (S : Setup k d)

private lemma phi_nonneg_of (hS : Hyp S) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ S.φ x := by
  simpa [hS.odd.map_zero] using hS.mono.monotone hx

private lemma phi_nonpos_of (hS : Hyp S) {x : ℝ} (hx : x ≤ 0) : S.φ x ≤ 0 := by
  simpa [hS.odd.map_zero] using hS.mono.monotone hx

private lemma dn_nonneg_of (hS : Hyp S) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ S.dnK x := by
  simpa [(dnK_odd S).map_zero] using (dnK_strictMono S hS).monotone hx

private lemma dn_nonpos_of (hS : Hyp S) {x : ℝ} (hx : x ≤ 0) : S.dnK x ≤ 0 := by
  simpa [(dnK_odd S).map_zero] using (dnK_strictMono S hS).monotone hx

/-- φ(h + u) + φ(h - u) has the sign of h. -/
private lemma pair_nonneg (hS : Hyp S) {h : ℝ} (hh : 0 ≤ h) (u : ℝ) : 0 ≤ S.φ (h + u) + S.φ (h - u) := by
  have e : S.φ (h - u) = -S.φ (u - h) := by
    rw [← hS.odd (u - h), neg_sub]
  rw [e, ← sub_eq_add_neg, sub_nonneg]
  exact hS.mono.monotone (by linarith)

private lemma pair_nonpos (hS : Hyp S) {h : ℝ} (hh : h ≤ 0) (u : ℝ) : S.φ (h + u) + S.φ (h - u) ≤ 0 := by
  have := pair_nonneg S hS (neg_nonneg.2 hh) u
  have e1 : S.φ (-h + u) = -S.φ (h - u) := by
    rw [← hS.odd (h - u)]
    ring_nf
  have e2 : S.φ (-h - u) = -S.φ (h + u) := by
    rw [← hS.odd (h + u)]
    ring_nf
  rw [e1, e2] at this
  linarith

private lemma phi_mul_pair (hS : Hyp S) (h u : ℝ) : 0 ≤ S.φ h * (S.φ (h - u) + S.φ (h + u)) := by
  rw [add_comm]
  rcases le_total 0 h with hh | hh
  · exact mul_nonneg (phi_nonneg_of S hS hh) (pair_nonneg S hS hh u)
  · exact mul_nonneg_of_nonpos_of_nonpos (phi_nonpos_of S hS hh) (pair_nonpos S hS hh u)

private lemma mul_dn_nonneg (hS : Hyp S) (a : ℝ) {p : ℝ} (hp : 0 ≤ p) : 0 ≤ a * S.dnK (a * p) := by
  rcases lt_trichotomy a 0 with ha | ha | ha
  · exact mul_nonneg_of_nonpos_of_nonpos ha.le (dn_nonpos_of S hS (by nlinarith))
  · simp [ha]
  · exact mul_nonneg ha.le (dn_nonneg_of S hS (mul_nonneg ha.le hp))

private lemma mul_dn_nonpos (hS : Hyp S) (a : ℝ) {p : ℝ} (hp : p ≤ 0) : a * S.dnK (a * p) ≤ 0 := by
  rcases lt_trichotomy a 0 with ha | ha | ha
  · exact mul_nonpos_of_nonpos_of_nonneg ha.le (dn_nonneg_of S hS (by nlinarith))
  · simp [ha]
  · exact mul_nonpos_of_nonneg_of_nonpos ha.le (dn_nonpos_of S hS (by nlinarith))

/-- The oddness step of S1: a t-weighted step direction against a symmetric pair of new activations. -/
private lemma a_dn_pair (hS : Hyp S) (a h u : ℝ) : 0 ≤ a * S.dnK (a * S.φ h) * (S.φ (h - u) + S.φ (h + u)) := by
  rw [add_comm]
  rcases le_total 0 h with hh | hh
  · exact mul_nonneg (mul_dn_nonneg S hS a (phi_nonneg_of S hS hh)) (pair_nonneg S hS hh u)
  · exact mul_nonneg_of_nonpos_of_nonpos (mul_dn_nonpos S hS a (phi_nonpos_of S hS hh)) (pair_nonpos S hS hh u)

/-- The oddness step of S4: the readout's update direction against a symmetric pair whose centre has the sign of g. -/
private lemma dn_pair_alpha (hS : Hyp S) {α b : ℝ} (hα : 0 ≤ α) (hb : 0 < b) (g B : ℝ) :
    0 ≤ S.dnK (S.φ g * b) * (S.φ (α * g + B) + S.φ (α * g - B)) := by
  rcases le_total 0 g with hg | hg
  · exact mul_nonneg (dn_nonneg_of S hS (mul_nonneg (phi_nonneg_of S hS hg) hb.le))
      (pair_nonneg S hS (mul_nonneg hα hg) B)
  · exact mul_nonneg_of_nonpos_of_nonpos
      (dn_nonpos_of S hS (mul_nonpos_of_nonpos_of_nonneg (phi_nonpos_of S hS hg) hb.le))
      (pair_nonpos S hS (mul_nonpos_of_nonneg_of_nonpos hα hg) B)

/-- The strictness step of S2 and S3: σ z (φ(P + B) - φ(P - B)) < 0 when σ B z < 0. -/
private lemma pair_final (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {P B z : ℝ} (hz : z ≠ 0) (hB : σ * B * z < 0) :
    σ * (z * (S.φ (P + B) - S.φ (P - B))) < 0 := by
  have hpos : 0 < B → 0 < S.φ (P + B) - S.φ (P - B) := fun h => sub_pos.2 (hS.mono (by linarith))
  have hneg : B < 0 → S.φ (P + B) - S.φ (P - B) < 0 := fun h => sub_neg.2 (hS.mono (by linarith))
  have hB0 : B ≠ 0 := by
    rintro rfl
    simp at hB
  rcases lt_or_gt_of_ne hB0 with hB' | hB'
  · have hD := hneg hB'
    rcases hσ with rfl | rfl <;> rcases lt_or_gt_of_ne hz with hz' | hz'
    all_goals nlinarith
  · have hD := hpos hB'
    rcases hσ with rfl | rfl <;> rcases lt_or_gt_of_ne hz with hz' | hz'
    all_goals nlinarith

end PairSign

/-! ## The limit objects and the signs S1-S4 -/

section Signs

variable {d : ℕ} (S : Setup 2 d)

def suS : ℝ := Real.sqrt (∫ r, S.φ (hRowK S r) ^ 2 ∂(stdPi (d + 1)))

def RS : ℝ := Real.sqrt (∫ r, jB S ![1 / suS S, 0, 0, 0] r ^ 2 ∂(stdPi (d + 1)))

def thJS1 : Fin 4 → ℝ := ![1 / suS S, 0, 1 / RS S, 0]

def alphaS (σ : ℝ) : ℝ := (∫ r, S.φ (hRowK S r) * jU' S σ (thJS1 S) r ∂(stdPi (d + 1))) / suS S ^ 2

def thJS (σ : ℝ) : Fin 4 → ℝ := ![1 / suS S, 0, 1 / RS S, alphaS S σ]

def rvS (σ : ℝ) : ℝ := Real.sqrt (∫ r, jV S σ (thJS S σ) r ^ 2 ∂(stdPi (d + 1)))

def betaS (σ : ℝ) : ℝ := ∫ r, r (Fin.last d) * jV S σ (thJS S σ) r ∂(stdPi (d + 1))

/-- The limit of F_n. -/
def FS (σ t : ℝ) : ℝ := ∫ r, S.dnK (σ * t * (1 / suS S) * S.φ (hRowK S r)) * jU' S σ (thJS S σ) r ∂(stdPi (d + 1))

def ryS : ℝ := Real.sqrt (∫ w, (w 1 * deriv S.φ (iH1 S (suS S) w)) ^ 2 ∂(stdPi 3))

def r1S : ℝ := Real.sqrt (∫ w, S.φ (iH1 S (suS S) w) ^ 2 ∂(stdPi 3))

def thIS (σ : ℝ) : Fin 6 → ℝ := ![suS S, alphaS S σ, betaS S σ, rvS S σ, 1 / ryS S, 1 / r1S S]

def cohS (σ : ℝ) : ℝ := ∫ w, psiC2 S (thIS S σ) (FS S σ) w ∂(stdPi 3)

def outTS (σ : ℝ) : ℝ := ∫ w, psiO2 S (thIS S σ) (FS S σ) w ∂(stdPi 3)

/-- Sign flips of the coordinates in A (the pairings of S1–S4 on i-rows). -/
def flipAt {q : ℕ} (A : Finset (Fin q)) (w : Fin q → ℝ) : Fin q → ℝ := fun i => if i ∈ A then -w i else w i

lemma flipAt_mp {q : ℕ} (A : Finset (Fin q)) : MeasurePreserving (flipAt A) (stdPi q) (stdPi q) := by
  have h : flipAt A = fun a i => (fun i (x : ℝ) => if i ∈ A then -x else x) i (a i) := rfl
  rw [h]
  unfold stdPi
  refine measurePreserving_pi (fun _ : Fin q => gaussianReal 0 1) (fun _ : Fin q => gaussianReal 0 1)
    (f := fun i (x : ℝ) => if i ∈ A then -x else x) fun i => ?_
  by_cases hi : i ∈ A
  · simp only [hi, ite_true]
    exact ⟨measurable_neg, by simpa using gaussianReal_map_neg (μ := 0) (v := 1)⟩
  · simp only [hi, ite_false]
    exact MeasurePreserving.id (gaussianReal 0 1)

lemma suS_pos (hS : Hyp S) : 0 < suS S := Real.sqrt_pos.2 (phi_hRowK_pos S hS)

private lemma gl_h (hS : Hyp S) : GLin (hRowK S) :=
  ⟨hRowK_cont S, S.c (0, .sigma) * ∑ a, |S.x a|,
    mul_nonneg (hS.consts _).le (Finset.sum_nonneg fun _ _ => abs_nonneg _), abs_hRowK_le S hS⟩

private lemma gl_phi (hS : Hyp S) : GLin fun r => S.φ (hRowK S r) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact GLin.lip hK hS.odd.map_zero (gl_h S hS)

private lemma gl_jB (hS : Hyp S) (θ : Fin 4 → ℝ) : GLin (jB S θ) := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  have hf : GLin fun r : Fin (d + 1) → ℝ => r (Fin.last d) + θ 1 * θ 0 * S.φ (hRowK S r) :=
    (GLin.coord _).add ((gl_phi S hS).const_mul _)
  exact hf.mul_bdd ((hS.smooth.continuous_deriv le_rfl).comp (hRowK_cont S)) hL fun r => hφ' _

private lemma gl_jU' (hS : Hyp S) (σ : ℝ) (θ : Fin 4 → ℝ) : GLin (jU' S σ θ) := by
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨K', hK'⟩ := lamK_lip S hS
  have h1 : GLin fun r => S.lamK (θ 2 * jB S θ r) :=
    GLin.lip hK' (lamK_odd S hS).map_zero ((gl_jB S hS θ).const_mul _)
  exact GLin.lip hK hS.odd.map_zero ((gl_h S hS).sub (h1.const_mul σ))

private lemma gl_jV (hS : Hyp S) (σ : ℝ) (θ : Fin 4 → ℝ) : GLin (jV S σ θ) :=
  (gl_jU' S hS σ θ).sub ((gl_phi S hS).const_mul _)

private lemma gl_iH1 (a : ℝ) : GLin (iH1 S a) := by
  unfold iH1
  exact (GLin.coord (0 : Fin 3)).const_mul _

/-- jB is φ'(h) η when κ = 0. -/
private lemma jB_zero {θ : Fin 4 → ℝ} (h1 : θ 1 = 0) (r : Fin (d + 1) → ℝ) :
    jB S θ r = deriv S.φ (hRowK S r) * r (Fin.last d) := by
  simp [jB, h1]

lemma RS_pos (hS : Hyp S) : 0 < RS S := by
  unfold RS
  refine Real.sqrt_pos.2 (integral_pos_of_ae (fun r => sq_nonneg _) (gl_jB S hS _).integrable_sq ?_)
  refine ae_iff.2 <| measure_mono_null (t := {r | 1 * r (Fin.last d) ∈ ({0} : Set ℝ)} ∪
    {r | hRowK S r ∈ {y | deriv S.φ y = 0}}) (fun r hr => ?_)
    (measure_union_null (null_coord _ one_ne_zero (by simp)) (hRowK_null S hS hS.derivNull))
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc
  refine hr (pow_ne_zero 2 ?_)
  rw [jB_zero S (by simp)]
  exact mul_ne_zero hc.2 hc.1

lemma ryS_pos (hS : Hyp S) : 0 < ryS S := by
  unfold ryS
  have hg : GLin fun w : Fin 3 → ℝ => w 1 * deriv S.φ (iH1 S (suS S) w) := by
    obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
    have h := (GLin.coord (1 : Fin 3)).mul_bdd (g := fun w => deriv S.φ (iH1 S (suS S) w))
      ((hS.smooth.continuous_deriv le_rfl).comp (gl_iH1 S _).1) hL fun r => hφ' _
    simpa [mul_comm] using h
  refine Real.sqrt_pos.2 (integral_pos_of_ae (fun r => sq_nonneg _) hg.integrable_sq ?_)
  have hc : S.c (hidL 0, .sigma) * suS S ≠ 0 := (mul_pos (hS.consts _) (suS_pos S hS)).ne'
  refine ae_iff.2 <| measure_mono_null (t := {w : Fin 3 → ℝ | 1 * w 1 ∈ ({0} : Set ℝ)} ∪
    {w | (S.c (hidL 0, .sigma) * suS S) * w 0 ∈ {y | deriv S.φ y = 0}}) (fun w hw => ?_)
    (measure_union_null (null_coord _ one_ne_zero (by simp)) (null_coord _ hc hS.derivNull))
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc
  exact hw (pow_ne_zero 2 (mul_ne_zero hc.1 hc.2))

lemma r1S_pos (hS : Hyp S) : 0 < r1S S := by
  unfold r1S
  have hg : GLin fun w : Fin 3 → ℝ => S.φ (iH1 S (suS S) w) := by
    obtain ⟨K, hK⟩ := hS.lip
    exact GLin.lip hK hS.odd.map_zero (gl_iH1 S _)
  refine Real.sqrt_pos.2 (integral_pos_of_ae (fun r => sq_nonneg _) hg.integrable_sq ?_)
  have hc : S.c (hidL 0, .sigma) * suS S ≠ 0 := (mul_pos (hS.consts _) (suS_pos S hS)).ne'
  refine ae_iff.2 <| measure_mono_null (t := {w : Fin 3 → ℝ | (S.c (hidL 0, .sigma) * suS S) * w 0 ∈ ({0} : Set ℝ)})
    (fun w hw => ?_) (null_coord _ hc (by simp))
  by_contra hc
  simp only [Set.mem_ofPred_eq, Set.mem_singleton_iff] at hc
  refine hw (pow_ne_zero 2 fun h => hc ?_)
  have := hS.mono.injective (h.trans hS.odd.map_zero.symm)
  exact this

/-- jU' does not read α. -/
lemma jU'_thJS (σ : ℝ) : jU' S σ (thJS S σ) = jU' S σ (thJS1 S) := by
  funext r
  simp [jU', jB, thJS, thJS1]

private lemma thJS_one (σ : ℝ) : thJS S σ 1 = 0 := by simp [thJS]

private lemma thJS_two (hS : Hyp S) (σ : ℝ) : 0 < thJS S σ 2 := by
  have := RS_pos S hS
  simp [thJS]
  positivity

private lemma jB_flip {θ : Fin 4 → ℝ} (h1 : θ 1 = 0) (r : Fin (d + 1) → ℝ) :
    jB S θ (flipLast r) = -jB S θ r := by
  rw [jB_zero S h1, jB_zero S h1, hRowK_flip]
  simp [flipLast]

/-- The row's step on the flipped row is the step with the opposite sign of the backprop entry. -/
private lemma jU'_flip (hS : Hyp S) {θ : Fin 4 → ℝ} (h1 : θ 1 = 0) (σ : ℝ) (r : Fin (d + 1) → ℝ) :
    jU' S σ θ (flipLast r) = S.φ (hRowK S r + σ * S.lamK (θ 2 * jB S θ r)) := by
  unfold jU'
  rw [jB_flip S h1, hRowK_flip, mul_neg, lamK_odd S hS, mul_neg, sub_neg_eq_add]

private lemma jV_pair (hS : Hyp S) {θ : Fin 4 → ℝ} (h1 : θ 1 = 0) (σ : ℝ) (r : Fin (d + 1) → ℝ) :
    r (Fin.last d) * jV S σ θ r + flipLast r (Fin.last d) * jV S σ θ (flipLast r) =
      r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (θ 2 * jB S θ r)) -
        S.φ (hRowK S r + σ * S.lamK (θ 2 * jB S θ r))) := by
  unfold jV
  rw [jU'_flip S hS h1, hRowK_flip]
  simp only [flipLast, Function.update_self]
  unfold jU'
  ring

/-- S1 (part): E[φ(h₀) φ(h₀')] ≥ 0 (pair η ↔ -η). -/
lemma alphaS_nonneg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : 0 ≤ alphaS S σ := by
  refine div_nonneg ?_ (sq_nonneg _)
  refine integral_nonneg_of_pair flipLast_mp ((gl_phi S hS).integrable_mul (gl_jU' S hS σ _)) fun r => ?_
  have h1 : thJS1 S 1 = 0 := by simp [thJS1]
  have := phi_mul_pair S hS (hRowK S r) (σ * S.lamK (thJS1 S 2 * jB S (thJS1 S) r))
  simp only [jU'_flip S hS h1, hRowK_flip]
  unfold jU'
  linarith

lemma FS_odd (hS : Hyp S) (σ : ℝ) : Function.Odd (FS S σ) := by
  intro t
  unfold FS
  rw [← integral_neg]
  refine integral_congr_ae (Filter.Eventually.of_forall fun r => ?_)
  have h : ∀ x, S.dnK (-x) = -S.dnK x := dnK_odd S
  simp only [mul_neg, neg_mul, h]

private lemma integrable_FS (hS : Hyp S) (σ a : ℝ) :
    Integrable (fun r => S.dnK (a * S.φ (hRowK S r)) * jU' S σ (thJS S σ) r) (stdPi (d + 1)) := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  exact (GLin.lip hK (dnK_odd S).map_zero ((gl_phi S hS).const_mul a)).integrable_mul (gl_jU' S hS σ _)

lemma FS_lip (hS : Hyp S) (σ : ℝ) : ∃ L, LipschitzWith L (FS S σ) := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  have hsu := suS_pos S hS
  set M := ∫ r, |S.φ (hRowK S r) * jU' S σ (thJS S σ) r| ∂(stdPi (d + 1)) with hM
  have hM0 : 0 ≤ M := integral_nonneg fun r => abs_nonneg _
  have hint := ((gl_phi S hS).integrable_mul (gl_jU' S hS σ (thJS S σ))).abs
  have hc : 0 ≤ (K : ℝ) * |σ| * (1 / suS S) * M := by positivity
  refine ⟨(K * |σ| * (1 / suS S) * M).toNNReal, LipschitzWith.of_dist_le_mul fun s t => ?_⟩
  rw [Real.coe_toNNReal _ hc, Real.dist_eq, Real.dist_eq]
  have e : FS S σ s - FS S σ t = ∫ r, (S.dnK (σ * s * (1 / suS S) * S.φ (hRowK S r)) -
      S.dnK (σ * t * (1 / suS S) * S.φ (hRowK S r))) * jU' S σ (thJS S σ) r ∂(stdPi (d + 1)) := by
    unfold FS
    rw [← integral_sub (integrable_FS S hS σ _) (integrable_FS S hS σ _)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun r => by ring)
  rw [e]
  have hb := norm_integral_le_of_norm_le (hint.const_mul ((K : ℝ) * |σ| * (1 / suS S) * |s - t|)) (μ := stdPi (d + 1))
    (f := fun r => (S.dnK (σ * s * (1 / suS S) * S.φ (hRowK S r)) -
      S.dnK (σ * t * (1 / suS S) * S.φ (hRowK S r))) * jU' S σ (thJS S σ) r)
    (Filter.Eventually.of_forall fun r => ?_)
  · rw [integral_const_mul, ← hM] at hb
    rw [Real.norm_eq_abs] at hb
    calc _ ≤ _ := hb
      _ = _ := by ring
  · have h := hK.dist_le_mul (σ * s * (1 / suS S) * S.φ (hRowK S r)) (σ * t * (1 / suS S) * S.φ (hRowK S r))
    rw [Real.dist_eq, Real.dist_eq] at h
    rw [Real.norm_eq_abs, abs_mul]
    have e2 : |σ * s * (1 / suS S) * S.φ (hRowK S r) - σ * t * (1 / suS S) * S.φ (hRowK S r)| =
        |σ| * (1 / suS S) * |s - t| * |S.φ (hRowK S r)| := by
      rw [show σ * s * (1 / suS S) * S.φ (hRowK S r) - σ * t * (1 / suS S) * S.φ (hRowK S r) =
        σ * (1 / suS S) * (s - t) * S.φ (hRowK S r) by ring, abs_mul, abs_mul, abs_mul,
        abs_of_pos (by positivity : 0 < 1 / suS S)]
    rw [e2] at h
    calc |S.dnK (σ * s * (1 / suS S) * S.φ (hRowK S r)) - S.dnK (σ * t * (1 / suS S) * S.φ (hRowK S r))| *
          |jU' S σ (thJS S σ) r|
        ≤ (K * (|σ| * (1 / suS S) * |s - t| * |S.φ (hRowK S r)|)) * |jU' S σ (thJS S σ) r| :=
          mul_le_mul_of_nonneg_right h (abs_nonneg _)
      _ = _ := by
          rw [abs_mul]
          ring

/-- S1: σ t F(t) ≥ 0 (pair η ↔ -η; `dn_mul_pair_nonneg`). -/
lemma FS_sign (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (t : ℝ) : 0 ≤ σ * t * FS S σ t := by
  have hsu := suS_pos S hS
  have h1 := thJS_one S σ
  have hst : σ * t = suS S * (σ * t * (1 / suS S)) := by
    field_simp
  unfold FS
  rw [← integral_const_mul]
  refine integral_nonneg_of_pair flipLast_mp ((integrable_FS S hS σ _).const_mul _) fun r => ?_
  have := mul_nonneg hsu.le (a_dn_pair S hS (σ * t * (1 / suS S)) (hRowK S r)
    (σ * S.lamK (thJS S σ 2 * jB S (thJS S σ) r)))
  simp only [jU'_flip S hS h1, hRowK_flip]
  unfold jU'
  generalize σ * t * (1 / suS S) = a at hst this ⊢
  rw [hst]
  linarith

/-- Under SGD the limit function is linear. -/
lemma FS_sgd (hopt : S.opt = .sgd) (σ t : ℝ) :
    FS S σ t = σ * (1 / suS S) * (∫ r, S.φ (hRowK S r) * jU' S σ (thJS S σ) r ∂(stdPi (d + 1))) * t := by
  unfold FS
  simp only [dnK_sgd S hopt]
  have : ∀ r, σ * t * (1 / suS S) * S.φ (hRowK S r) * jU' S σ (thJS S σ) r =
      (σ * (1 / suS S) * t) * (S.φ (hRowK S r) * jU' S σ (thJS S σ) r) := fun r => by ring
  simp_rw [this]
  rw [integral_const_mul]
  ring

private lemma beta_core (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {η c : ℝ} (hη : η ≠ 0) (hc : 0 < c) (h : ℝ) :
    σ * (η * (S.φ (h - σ * S.lamK (c * η)) - S.φ (h + σ * S.lamK (c * η)))) < 0 := by
  have hΛ0 : S.lamK 0 = 0 := (lamK_odd S hS).map_zero
  have hX : 0 < η * S.lamK (c * η) := by
    rcases lt_or_gt_of_ne hη with hn | hp
    · exact mul_pos_of_neg_of_neg hn (hΛ0 ▸ lamK_strictMono S hS (mul_neg_of_pos_of_neg hc hn))
    · exact mul_pos hp (hΛ0 ▸ lamK_strictMono S hS (mul_pos hc hp))
  have key := pair_final S hS hσ (P := h) (B := -(σ * S.lamK (c * η))) hη (by
    rcases hσ with rfl | rfl <;> nlinarith)
  rwa [← sub_eq_add_neg, sub_neg_eq_add] at key

private lemma beta_pair_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {θ : Fin 4 → ℝ} (h1 : θ 1 = 0)
    (hR : 0 < θ 2) (r : Fin (d + 1) → ℝ) :
    σ * (r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (θ 2 * jB S θ r)) -
        S.φ (hRowK S r + σ * S.lamK (θ 2 * jB S θ r)))) ≤ 0 ∧
      (r (Fin.last d) ≠ 0 → deriv S.φ (hRowK S r) ≠ 0 →
        σ * (r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (θ 2 * jB S θ r)) -
          S.φ (hRowK S r + σ * S.lamK (θ 2 * jB S θ r)))) < 0) := by
  have hq0 : 0 ≤ deriv S.φ (hRowK S r) := hS.mono.monotone.deriv_nonneg
  have strict : r (Fin.last d) ≠ 0 → deriv S.φ (hRowK S r) ≠ 0 →
      σ * (r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (θ 2 * jB S θ r)) -
        S.φ (hRowK S r + σ * S.lamK (θ 2 * jB S θ r)))) < 0 := fun hη hq => by
    rw [jB_zero S h1, ← mul_assoc (θ 2)]
    exact beta_core S hS hσ hη (mul_pos hR (lt_of_le_of_ne hq0 (Ne.symm hq))) _
  refine ⟨?_, strict⟩
  by_cases h0 : r (Fin.last d) ≠ 0 ∧ deriv S.φ (hRowK S r) ≠ 0
  · exact (strict h0.1 h0.2).le
  · have : r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (θ 2 * jB S θ r)) -
        S.φ (hRowK S r + σ * S.lamK (θ 2 * jB S θ r))) = 0 := by
      rcases not_and_or.1 h0 with h | h
      · rw [not_not.1 h, zero_mul]
      · rw [jB_zero S h1, not_not.1 h, zero_mul, mul_zero, (lamK_odd S hS).map_zero]
        simp
    rw [this, mul_zero]

/-- S2: σ β < 0 (pair η ↔ -η; Λ odd strictly increasing, φ' ≠ 0 a.s.). -/
lemma sigma_betaS_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : σ * betaS S σ < 0 := by
  have h1 := thJS_one S σ
  have hR := thJS_two S hS σ
  unfold betaS
  rw [← neg_pos, ← integral_const_mul, ← integral_neg]
  refine integral_pos_of_pair flipLast_mp
    (((GLin.coord _).integrable_mul (gl_jV S hS σ (thJS S σ))).const_mul σ).neg (fun r => ?_) ?_
  · have e := jV_pair S hS h1 σ r
    have := (beta_pair_neg S hS hσ h1 hR r).1
    rw [← neg_add, ← mul_add, e]
    linarith
  · refine ae_iff.2 <| measure_mono_null (t := {r | 1 * r (Fin.last d) ∈ ({0} : Set ℝ)} ∪
      {r | hRowK S r ∈ {y | deriv S.φ y = 0}}) (fun r hr => ?_)
      (measure_union_null (null_coord _ one_ne_zero (by simp)) (hRowK_null S hS hS.derivNull))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc
    apply hr
    have e := jV_pair S hS h1 σ r
    have := (beta_pair_neg S hS hσ h1 hR r).2 hc.1 hc.2
    rw [← neg_add, ← mul_add, e]
    exact (neg_pos.2 this).ne'

private lemma GLin.mul_const {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : GLin f) (c : ℝ) : GLin fun r => f r * c := by
  simpa [mul_comm] using hf.const_mul c

private lemma gl_iT (hS : Hyp S) (θ : Fin 6 → ℝ) : GLin (iT S θ) := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  have h := ((GLin.coord (1 : Fin 3)).mul_bdd (g := fun w => deriv S.φ (iH1 S (θ 0) w))
    ((hS.smooth.continuous_deriv le_rfl).comp (gl_iH1 S _).1) hL fun w => hφ' _).const_mul (θ 4)
  have e : iT S θ = fun w => θ 4 * (deriv S.φ (iH1 S (θ 0) w) * w 1) := by
    funext w
    unfold iT
    ring
  rw [e]
  exact h

private lemma gl_iH1' (hS : Hyp S) (θ : Fin 6 → ℝ) {F : ℝ → ℝ} (hF : ∃ L, LipschitzWith L F) (hF0 : F 0 = 0) :
    GLin (iH1' S θ F) := by
  obtain ⟨K, hK⟩ := hF
  have hT := gl_iT S hS θ
  have h1 : GLin fun w : Fin 3 → ℝ => θ 1 * θ 0 * w 0 + θ 2 * iT S θ w + θ 3 * w 2 :=
    (((GLin.coord (0 : Fin 3)).const_mul _).add (hT.const_mul _)).add ((GLin.coord (2 : Fin 3)).const_mul _)
  exact (h1.const_mul _).sub ((GLin.lip hK hF0 hT).const_mul _)

private lemma integrable_psiC2 (hS : Hyp S) (θ : Fin 6 → ℝ) {F : ℝ → ℝ} (hF : ∃ L, LipschitzWith L F)
    (hF0 : F 0 = 0) : Integrable (psiC2 S θ F) (stdPi 3) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact (GLin.coord (1 : Fin 3)).integrable_mul ((GLin.lip hK hS.odd.map_zero (gl_iH1' S hS θ hF hF0)).sub
    (GLin.lip hK hS.odd.map_zero (gl_iH1 S (θ 0))))

private lemma integrable_psiO2 (hS : Hyp S) (θ : Fin 6 → ℝ) {F : ℝ → ℝ} (hF : ∃ L, LipschitzWith L F)
    (hF0 : F 0 = 0) : Integrable (psiO2 S θ F) (stdPi 3) := by
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨K', hK'⟩ := dnK_lip S hS
  exact (GLin.lip hK' (dnK_odd S).map_zero
    ((GLin.lip hK hS.odd.map_zero (gl_iH1 S (θ 0))).mul_const (θ 5))).integrable_mul
    (GLin.lip hK hS.odd.map_zero (gl_iH1' S hS θ hF hF0))

private lemma null_iH1 (hS : Hyp S) {a : ℝ} (ha : 0 < a) {N : Set ℝ} (hN : volume N = 0) :
    stdPi 3 {w | iH1 S a w ∈ N} = 0 :=
  null_coord (0 : Fin 3) (mul_pos (hS.consts _) ha).ne' hN

/-- The flips of S3 (Z ↔ -Z) and S4 ((Z, ζ) ↔ (-Z, -ζ)) fix G. -/
private lemma iH1_flip {A : Finset (Fin 3)} (h0 : (0 : Fin 3) ∉ A) (a : ℝ) (w : Fin 3 → ℝ) :
    iH1 S a (flipAt A w) = iH1 S a w := by
  simp [iH1, flipAt, h0]

private lemma iT_flip {A : Finset (Fin 3)} (h0 : (0 : Fin 3) ∉ A) (h1 : (1 : Fin 3) ∈ A) (θ : Fin 6 → ℝ)
    (w : Fin 3 → ℝ) : iT S θ (flipAt A w) = -iT S θ w := by
  unfold iT
  rw [iH1_flip S h0]
  simp [flipAt, h1]

/-- S3's pair: Z (φ(P + B) - φ(P - B)), with B = c₁ β t - c₁μ F(t) odd in Z. -/
private lemma psiC2_pair (θ : Fin 6 → ℝ) {F : ℝ → ℝ} (hF : ∀ t, F (-t) = -F t) (w : Fin 3 → ℝ) :
    psiC2 S θ F w + psiC2 S θ F (flipAt {1} w) =
      w 1 * (S.φ (S.c (hidL 0, .sigma) * (θ 1 * θ 0 * w 0 + θ 3 * w 2) +
          (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w) - S.c (hidL 0, .mu) * F (iT S θ w))) -
        S.φ (S.c (hidL 0, .sigma) * (θ 1 * θ 0 * w 0 + θ 3 * w 2) -
          (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w) - S.c (hidL 0, .mu) * F (iT S θ w)))) := by
  have h0 : (0 : Fin 3) ∉ ({1} : Finset (Fin 3)) := by decide
  have h1 : (1 : Fin 3) ∈ ({1} : Finset (Fin 3)) := by decide
  have e1 : iH1' S θ F w = S.c (hidL 0, .sigma) * (θ 1 * θ 0 * w 0 + θ 3 * w 2) +
      (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w) - S.c (hidL 0, .mu) * F (iT S θ w)) := by
    unfold iH1'
    ring
  have e2 : iH1' S θ F (flipAt {1} w) = S.c (hidL 0, .sigma) * (θ 1 * θ 0 * w 0 + θ 3 * w 2) -
      (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w) - S.c (hidL 0, .mu) * F (iT S θ w)) := by
    unfold iH1'
    rw [iT_flip S h0 h1, hF]
    simp [flipAt]
    ring
  unfold psiC2
  rw [e1, e2, iH1_flip S h0]
  simp [flipAt]
  ring

/-- S4's pair: dn(φ(h₁)/r₁) (φ(α h₁ + B) + φ(α h₁ - B)), with B = c₁ (β t + rv ζ) - c₁μ F(t) odd under the flip. -/
private lemma psiO2_pair (θ : Fin 6 → ℝ) {F : ℝ → ℝ} (hF : ∀ t, F (-t) = -F t) (w : Fin 3 → ℝ) :
    psiO2 S θ F w + psiO2 S θ F (flipAt {1, 2} w) =
      S.dnK (S.φ (iH1 S (θ 0) w) * θ 5) * (S.φ (θ 1 * iH1 S (θ 0) w +
          (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w + θ 3 * w 2) - S.c (hidL 0, .mu) * F (iT S θ w))) +
        S.φ (θ 1 * iH1 S (θ 0) w -
          (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w + θ 3 * w 2) - S.c (hidL 0, .mu) * F (iT S θ w)))) := by
  have h0 : (0 : Fin 3) ∉ ({1, 2} : Finset (Fin 3)) := by decide
  have h1 : (1 : Fin 3) ∈ ({1, 2} : Finset (Fin 3)) := by decide
  have e1 : iH1' S θ F w = θ 1 * iH1 S (θ 0) w +
      (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w + θ 3 * w 2) - S.c (hidL 0, .mu) * F (iT S θ w)) := by
    unfold iH1' iH1
    ring
  have e2 : iH1' S θ F (flipAt {1, 2} w) = θ 1 * iH1 S (θ 0) w -
      (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w + θ 3 * w 2) - S.c (hidL 0, .mu) * F (iT S θ w)) := by
    unfold iH1'
    rw [iT_flip S h0 h1, hF]
    simp [flipAt, iH1]
    ring
  unfold psiO2
  rw [e1, e2, iH1_flip S h0]
  ring

private lemma integral_psiO2_nonneg (hS : Hyp S) {θ : Fin 6 → ℝ} {F : ℝ → ℝ} (hθ1 : 0 ≤ θ 1) (hθ5 : 0 < θ 5)
    (hF : ∃ L, LipschitzWith L F) (hFo : Function.Odd F) : 0 ≤ ∫ w, psiO2 S θ F w ∂(stdPi 3) :=
  integral_nonneg_of_pair (flipAt_mp ({1, 2} : Finset (Fin 3))) (integrable_psiO2 S hS θ hF hFo.map_zero)
    fun w => by
      rw [psiO2_pair S θ hFo w]
      exact dn_pair_alpha S hS hθ1 hθ5 _ _

/-- The pair of S3 is nonpositive after the sign σ, strictly at almost every w. -/
private lemma psiC2_pair_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {θ : Fin 6 → ℝ} {F : ℝ → ℝ}
    (hθ4 : 0 < θ 4) (hβ : σ * θ 2 < 0) (hFo : Function.Odd F) (hFs : ∀ t, 0 ≤ σ * t * F t) (w : Fin 3 → ℝ) :
    σ * (psiC2 S θ F w + psiC2 S θ F (flipAt {1} w)) ≤ 0 ∧
      (w 1 ≠ 0 → deriv S.φ (iH1 S (θ 0) w) ≠ 0 → σ * (psiC2 S θ F w + psiC2 S θ F (flipAt {1} w)) < 0) := by
  have hc1 := hS.consts (hidL 0, .sigma)
  have hc2 := hS.consts (hidL 0, .mu)
  have hq0 : 0 ≤ deriv S.φ (iH1 S (θ 0) w) := hS.mono.monotone.deriv_nonneg
  have strict : w 1 ≠ 0 → deriv S.φ (iH1 S (θ 0) w) ≠ 0 →
      σ * (psiC2 S θ F w + psiC2 S θ F (flipAt {1} w)) < 0 := fun hz hq => by
    rw [psiC2_pair S θ hFo w]
    refine pair_final S hS hσ hz ?_
    have hqp : 0 < deriv S.φ (iH1 S (θ 0) w) * θ 4 := mul_pos (lt_of_le_of_ne hq0 (Ne.symm hq)) hθ4
    have ht : iT S θ w = w 1 * (deriv S.φ (iH1 S (θ 0) w) * θ 4) := by
      unfold iT
      ring
    have ht0 : iT S θ w ≠ 0 := by
      rw [ht]
      exact mul_ne_zero hz hqp.ne'
    have key : σ * (S.c (hidL 0, .sigma) * (θ 2 * iT S θ w) - S.c (hidL 0, .mu) * F (iT S θ w)) * iT S θ w < 0 := by
      have h1 : S.c (hidL 0, .sigma) * (σ * θ 2) * iT S θ w ^ 2 < 0 :=
        mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hc1 hβ) (by positivity)
      have h2 := mul_nonneg hc2.le (hFs (iT S θ w))
      nlinarith
    generalize S.c (hidL 0, .sigma) * (θ 2 * iT S θ w) - S.c (hidL 0, .mu) * F (iT S θ w) = B at key ⊢
    rw [ht] at key
    by_contra hcon
    rw [not_lt] at hcon
    nlinarith [mul_nonneg hcon hqp.le]
  refine ⟨?_, strict⟩
  by_cases h0 : w 1 ≠ 0 ∧ deriv S.φ (iH1 S (θ 0) w) ≠ 0
  · exact (strict h0.1 h0.2).le
  · have ht : iT S θ w = 0 := by
      unfold iT
      rcases not_and_or.1 h0 with h | h
      · rw [not_not.1 h]
        simp
      · rw [not_not.1 h]
        simp
    rw [psiC2_pair S θ hFo w, ht, hFo.map_zero]
    simp

private lemma sigma_integral_psiC2_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {θ : Fin 6 → ℝ} {F : ℝ → ℝ}
    (hθ0 : 0 < θ 0) (hθ4 : 0 < θ 4) (hβ : σ * θ 2 < 0) (hF : ∃ L, LipschitzWith L F) (hFo : Function.Odd F)
    (hFs : ∀ t, 0 ≤ σ * t * F t) : σ * ∫ w, psiC2 S θ F w ∂(stdPi 3) < 0 := by
  rw [← neg_pos, ← integral_const_mul, ← integral_neg]
  refine integral_pos_of_pair (flipAt_mp ({1} : Finset (Fin 3)))
    ((integrable_psiC2 S hS θ hF hFo.map_zero).const_mul σ).neg (fun w => ?_) ?_
  · have := (psiC2_pair_neg S hS hσ hθ4 hβ hFo hFs w).1
    linarith
  · refine ae_iff.2 <| measure_mono_null (t := {w : Fin 3 → ℝ | 1 * w 1 ∈ ({0} : Set ℝ)} ∪
      {w | iH1 S (θ 0) w ∈ {y | deriv S.φ y = 0}}) (fun w hw => ?_)
      (measure_union_null (null_coord _ one_ne_zero (by simp)) (null_iH1 S hS hθ0 hS.derivNull))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc
    apply hw
    have := (psiC2_pair_neg S hS hσ hθ4 hβ hFo hFs w).2 hc.1 hc.2
    linarith

/-- S3: σ coh* < 0 (pair Z ↔ -Z: c₁ β t - c₁μ F(t) is odd in Z with sign -σ sign Z). -/
lemma sigma_cohS_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : σ * cohS S σ < 0 :=
  sigma_integral_psiC2_neg S hS hσ (θ := thIS S σ) (F := FS S σ) (suS_pos S hS)
    (one_div_pos.2 (ryS_pos S hS)) (sigma_betaS_neg S hS hσ) (FS_lip S hS σ) (FS_odd S hS σ)
    (fun t => FS_sign S hS hσ t)

/-- S4: E[dn(φ(h₁)/r₁) φ(h₁')] ≥ 0 (pair (Z, ζ) ↔ (-Z, -ζ) given G; needs α ≥ 0). -/
lemma outTS_nonneg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) : 0 ≤ outTS S σ :=
  integral_psiO2_nonneg S hS (θ := thIS S σ) (F := FS S σ) (alphaS_nonneg S hS hσ)
    (one_div_pos.2 (r1S_pos S hS)) (FS_lip S hS σ) (FS_odd S hS σ)

lemma outS_ne (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    S.c (Fin.last 2, .sigma) * cohS S σ - S.c (Fin.last 2, .mu) * σ * outTS S σ ≠ 0 := by
  have h1 := sigma_cohS_neg S hS hσ
  have h2 := outTS_nonneg S hS hσ
  have hc1 := hS.consts (Fin.last 2, .sigma)
  have hc2 := hS.consts (Fin.last 2, .mu)
  intro h
  rcases hσ with rfl | rfl
  · nlinarith [mul_nonneg hc2.le h2]
  · nlinarith [mul_nonneg hc2.le h2]

end Signs

end TensorEngine.Soundness
