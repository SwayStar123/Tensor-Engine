/- The limit objects of the general-depth step (scales, α, β, F) and their positivity; the sign invariant of the first
   hidden layer, by pairing under the sign flip η ↦ -η. -/
import TensorEngine.Soundness.K1Step
import TensorEngine.Soundness.ModelK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdPi flipA flipA_measurePreserving)

section Signs

variable {k d : ℕ} (S : Setup k d)

/-- Limit of `kSu m`. -/
def suL : ℕ → ℝ
  | 0 => Real.sqrt (∫ r, S.φ (hRowK S r) ^ 2 ∂(stdPi (d + 1)))
  | m + 1 => if h : m < k - 1 then
      Real.sqrt (∫ w, S.φ (S.c (hidL ⟨m, h⟩, .sigma) * suL m * w 0) ^ 2 ∂(stdPi 3)) else 0

/-- Limit of `kR m` (κ → 0). -/
def RL : ℕ → ℝ
  | 0 => Real.sqrt (∫ r, (deriv S.φ (hRowK S r) * r (Fin.last d)) ^ 2 ∂(stdPi (d + 1)))
  | m + 1 => if h : m < k - 1 then
      Real.sqrt (∫ w, (deriv S.φ (S.c (hidL ⟨m, h⟩, .sigma) * suL S m * w 0) * w 1) ^ 2 ∂(stdPi 3)) else 0

/-- Layer m's integral of g(h, h', η) at θ, F. -/
def layInt (σ : ℝ) (m : ℕ) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (g : ℝ → ℝ → ℝ → ℝ) : ℝ :=
  match m with
  | 0 => ∫ r, g (hRowK S r) (h'Bot S σ θ r) (r (Fin.last d)) ∂(stdPi (d + 1))
  | m + 1 => if h : m < k - 1 then ∫ w, g (hUp S ⟨m, h⟩ θ w) (h'Up S ⟨m, h⟩ θ F w) (w 1) ∂(stdPi 3) else 0

/-- Weight m's limit (α, β, rv) and F, from layer m at θ, F. -/
def upOf (σ : ℝ) (m : ℕ) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) : (Fin 3 → ℝ) × (ℝ → ℝ) :=
  let α := layInt S σ m θ F (fun h h' _ => S.φ h * S.φ h') / suL S m ^ 2
  (![α, layInt S σ m θ F (fun h h' η => η * (S.φ h' - α * S.φ h)),
      Real.sqrt (layInt S σ m θ F fun h h' _ => (S.φ h' - α * S.φ h) ^ 2)],
    fun t => layInt S σ m θ F fun h h' _ => S.dnK (σ * t * (S.φ h / suL S m)) * S.φ h')

/-- Layer m's limit parameter and function. -/
def thFL (σ : ℝ) : ℕ → (Fin 7 → ℝ) × (ℝ → ℝ)
  | 0 => (![0, 1 / suL S 0, 0, 1 / RL S 0, 0, 0, 0], 0)
  | m + 1 =>
    let up := upOf S σ m (thFL σ m).1 (thFL σ m).2
    (![suL S m, 1 / suL S (m + 1), 0, 1 / RL S (m + 1), up.1 0, up.1 1, up.1 2], up.2)

def thL (σ : ℝ) (m : ℕ) : Fin 7 → ℝ := (thFL S σ m).1

def FL (σ : ℝ) (m : ℕ) : ℝ → ℝ := (thFL S σ m).2

/-- What propagates up the layers. -/
structure LayerInv (σ : ℝ) (m : ℕ) : Prop where
  su : 0 < thL S σ m 0
  iR : 0 < thL S σ m 3
  alpha : 0 ≤ thL S σ m 4
  beta : σ * thL S σ m 5 < 0
  odd : Function.Odd (FL S σ m)
  lip : ∃ L, LipschitzWith L (FL S σ m)
  sign : ∀ t, 0 ≤ σ * t * FL S σ m t


/-! ### Equations of the limit objects -/

lemma layInt_zero (σ : ℝ) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (g : ℝ → ℝ → ℝ → ℝ) :
    layInt S σ 0 θ F g = ∫ r, g (hRowK S r) (h'Bot S σ θ r) (r (Fin.last d)) ∂(stdPi (d + 1)) := rfl

lemma layInt_up (σ : ℝ) (u : Fin (k - 1)) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (g : ℝ → ℝ → ℝ → ℝ) :
    layInt S σ (u.val + 1) θ F g = ∫ w, g (hUp S u θ w) (h'Up S u θ F w) (w 1) ∂(stdPi 3) := by
  simp [layInt, u.2]

lemma layInt_neg (σ : ℝ) (m : ℕ) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (g : ℝ → ℝ → ℝ → ℝ) :
    layInt S σ m θ F (fun h h' η => -g h h' η) = -layInt S σ m θ F g := by
  cases m with
  | zero => simp [layInt, integral_neg]
  | succ m =>
    by_cases h : m < k - 1
    · simp [layInt, h, integral_neg]
    · simp [layInt, h]

lemma thL_succ_zero (σ : ℝ) (m : ℕ) : thL S σ (m + 1) 0 = suL S m := rfl

lemma thL_succ_two (σ : ℝ) (m : ℕ) : thL S σ (m + 1) 2 = 0 := rfl

lemma thL_succ_three (σ : ℝ) (m : ℕ) : thL S σ (m + 1) 3 = 1 / RL S (m + 1) := rfl

lemma thL_succ_four (σ : ℝ) (m : ℕ) :
    thL S σ (m + 1) 4 = layInt S σ m (thL S σ m) (FL S σ m) (fun h h' _ => S.φ h * S.φ h') / suL S m ^ 2 := rfl

lemma thL_succ_five (σ : ℝ) (m : ℕ) : thL S σ (m + 1) 5 =
    layInt S σ m (thL S σ m) (FL S σ m) fun h h' η => η * (S.φ h' - thL S σ (m + 1) 4 * S.φ h) := rfl

lemma FL_succ (σ : ℝ) (m : ℕ) (t : ℝ) : FL S σ (m + 1) t =
    layInt S σ m (thL S σ m) (FL S σ m) fun h h' _ => S.dnK (σ * t * (S.φ h / suL S m)) * S.φ h' := rfl

lemma FL_succ_odd (σ : ℝ) (m : ℕ) : Function.Odd (FL S σ (m + 1)) := by
  intro t
  rw [FL_succ, FL_succ, ← layInt_neg]
  congr 1
  funext h h' η
  rw [show σ * -t * (S.φ h / suL S m) = -(σ * t * (S.φ h / suL S m)) by ring, dnK_odd S]
  ring

/-! ### Pairing -/

/-- σ ∫ f < 0 from a pairing: σ (f + f ∘ T) ≤ 0 everywhere and < 0 almost everywhere. -/
lemma sigma_integral_neg_of_pair {m : ℕ} {T : (Fin m → ℝ) → Fin m → ℝ}
    (hT : MeasureTheory.MeasurePreserving T (stdPi m) (stdPi m)) {σ : ℝ} {f : (Fin m → ℝ) → ℝ}
    (hf : Integrable f (stdPi m)) (h : ∀ w, σ * (f w + f (T w)) ≤ 0)
    (hne : ∀ᵐ w ∂(stdPi m), σ * (f w + f (T w)) < 0) : σ * ∫ w, f w ∂(stdPi m) < 0 := by
  rw [← neg_pos, ← integral_const_mul, ← integral_neg]
  refine integral_pos_of_pair hT (hf.const_mul σ).neg (fun w => ?_) (hne.mono fun w hw => ?_)
  · linarith [h w]
  · linarith

/-- φ(g) (φ(α g + B) + φ(α g - B)) ≥ 0 for α ≥ 0. -/
lemma phi_mul_pair_alpha (hS : Hyp S) {α : ℝ} (hα : 0 ≤ α) (g B : ℝ) :
    0 ≤ S.φ g * (S.φ (α * g + B) + S.φ (α * g - B)) := by
  rcases le_total 0 g with hg | hg
  · exact mul_nonneg (phi_nonneg_of S hS hg) (pair_nonneg S hS (mul_nonneg hα hg) B)
  · exact mul_nonneg_of_nonpos_of_nonpos (phi_nonpos_of S hS hg)
      (pair_nonpos S hS (mul_nonpos_of_nonneg_of_nonpos hα hg) B)

/-- A scaled step direction against a symmetric pair centred at α g, α ≥ 0. -/
lemma a_dn_pair_alpha (hS : Hyp S) {α : ℝ} (hα : 0 ≤ α) (a g B : ℝ) :
    0 ≤ a * S.dnK (a * S.φ g) * (S.φ (α * g + B) + S.φ (α * g - B)) := by
  rcases le_total 0 g with hg | hg
  · exact mul_nonneg (mul_dn_nonneg S hS a (phi_nonneg_of S hS hg)) (pair_nonneg S hS (mul_nonneg hα hg) B)
  · exact mul_nonneg_of_nonpos_of_nonpos (mul_dn_nonpos S hS a (phi_nonpos_of S hS hg))
      (pair_nonpos S hS (mul_nonpos_of_nonneg_of_nonpos hα hg) B)

/-! ### Linear growth -/

lemma linK_h (hS : Hyp S) : Lin (hRowK S) :=
  ⟨hRowK_cont S, S.c (0, .sigma) * ∑ a, |S.x a|,
    mul_nonneg (hS.consts _).le (Finset.sum_nonneg fun _ _ => abs_nonneg _), abs_hRowK_le S hS⟩

lemma linK_phi (hS : Hyp S) : Lin fun r => S.φ (hRowK S r) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact Lin.lip hK hS.odd.map_zero (linK_h S hS)

lemma lin_tB (hS : Hyp S) {m : ℕ} {H E : (Fin m → ℝ) → ℝ} (hH : Lin H) (hE : Lin E) (θ : Fin 7 → ℝ) :
    Lin fun w => tB S (H w) (E w) θ := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  obtain ⟨K, hK⟩ := hS.lip
  have hf : Lin fun w => (E w + θ 2 * θ 1 * S.φ (H w)) * θ 3 :=
    (hE.add ((Lin.lip hK hS.odd.map_zero hH).const_mul _)).mul_const _
  have h := hf.mul_bdd (g := fun w => deriv S.φ (H w)) ((hS.smooth.continuous_deriv le_rfl).comp hH.1) hL
    fun w => hφ' _
  have e : (fun w => tB S (H w) (E w) θ) = fun w => deriv S.φ (H w) * ((E w + θ 2 * θ 1 * S.φ (H w)) * θ 3) := by
    funext w
    unfold tB
    ring
  rw [e]
  exact h

lemma lin_h'Bot (hS : Hyp S) (σ : ℝ) (θ : Fin 7 → ℝ) : Lin (h'Bot S σ θ) := by
  obtain ⟨K, hK⟩ := lamK_lip S hS
  exact (linK_h S hS).sub
    ((Lin.lip hK (lamK_odd S hS).map_zero (lin_tB S hS (linK_h S hS) lin_last θ)).const_mul σ)

lemma lin_phi_h'Bot (hS : Hyp S) (σ : ℝ) (θ : Fin 7 → ℝ) : Lin fun r => S.φ (h'Bot S σ θ r) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact Lin.lip hK hS.odd.map_zero (lin_h'Bot S hS σ θ)

lemma integrable_dnInt (hS : Hyp S) {m : ℕ} {A B : (Fin m → ℝ) → ℝ} (hA : Lin A) (hB : Lin B) (σ t s : ℝ) :
    Integrable (fun w => S.dnK (σ * t * (A w / s)) * B w) (stdPi m) := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  have e : (fun w => σ * t * (A w / s)) = fun w => (σ * t / s) * A w := by
    funext w
    ring
  have h := Lin.lip hK (dnK_odd S).map_zero (e ▸ hA.const_mul (σ * t / s))
  exact h.integrable_mul hB

/-- The response ∫ dn(σ t A / s) B is Lipschitz in t. -/
lemma lip_dnInt (hS : Hyp S) {m : ℕ} {A B : (Fin m → ℝ) → ℝ} (hA : Lin A) (hB : Lin B) (σ s : ℝ) :
    ∃ L, LipschitzWith L fun t => ∫ w, S.dnK (σ * t * (A w / s)) * B w ∂(stdPi m) := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  set M := ∫ w, |A w * B w| ∂(stdPi m) with hM
  have hM0 : 0 ≤ M := integral_nonneg fun w => abs_nonneg _
  have hint := (hA.integrable_mul hB).abs
  have hc : 0 ≤ (K : ℝ) * |σ / s| * M := by positivity
  refine ⟨(K * |σ / s| * M).toNNReal, LipschitzWith.of_dist_le_mul fun t₁ t₂ => ?_⟩
  rw [Real.coe_toNNReal _ hc, Real.dist_eq, Real.dist_eq]
  have e : ∫ w, S.dnK (σ * t₁ * (A w / s)) * B w ∂(stdPi m) - ∫ w, S.dnK (σ * t₂ * (A w / s)) * B w ∂(stdPi m) =
      ∫ w, (S.dnK (σ * t₁ * (A w / s)) - S.dnK (σ * t₂ * (A w / s))) * B w ∂(stdPi m) := by
    rw [← integral_sub (integrable_dnInt S hS hA hB σ t₁ s) (integrable_dnInt S hS hA hB σ t₂ s)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun w => by ring)
  rw [e]
  have hb := norm_integral_le_of_norm_le (hint.const_mul ((K : ℝ) * |σ / s| * |t₁ - t₂|)) (μ := stdPi m)
    (f := fun w => (S.dnK (σ * t₁ * (A w / s)) - S.dnK (σ * t₂ * (A w / s))) * B w)
    (Filter.Eventually.of_forall fun w => ?_)
  · rw [integral_const_mul, ← hM, Real.norm_eq_abs] at hb
    calc _ ≤ _ := hb
      _ = _ := by ring
  · have h := hK.dist_le_mul (σ * t₁ * (A w / s)) (σ * t₂ * (A w / s))
    rw [Real.dist_eq, Real.dist_eq] at h
    have e2 : |σ * t₁ * (A w / s) - σ * t₂ * (A w / s)| = |σ / s| * |t₁ - t₂| * |A w| := by
      rw [show σ * t₁ * (A w / s) - σ * t₂ * (A w / s) = σ / s * (t₁ - t₂) * A w by ring, abs_mul, abs_mul]
    rw [e2] at h
    rw [Real.norm_eq_abs, abs_mul]
    calc |S.dnK (σ * t₁ * (A w / s)) - S.dnK (σ * t₂ * (A w / s))| * |B w|
        ≤ (K * (|σ / s| * |t₁ - t₂| * |A w|)) * |B w| := mul_le_mul_of_nonneg_right h (abs_nonneg _)
      _ = _ := by
          rw [abs_mul]
          ring

/-! ### S1 -/

lemma suL_pos (hS : Hyp S) {m : ℕ} (hm : m < k) : 0 < suL S m := by
  induction m with
  | zero => exact Real.sqrt_pos.2 (phi_hRowK_pos S hS)
  | succ m ih =>
    have hm' : m < k - 1 := by omega
    have hc : S.c (hidL ⟨m, hm'⟩, .sigma) * suL S m ≠ 0 := (mul_pos (hS.consts _) (ih (by omega))).ne'
    obtain ⟨K, hK⟩ := hS.lip
    simp only [suL, hm', dite_true]
    refine Real.sqrt_pos.2 (integral_pos_of_ae (fun w => sq_nonneg _)
      (Lin.lip hK hS.odd.map_zero ((Lin.coord (0 : Fin 3)).const_mul _)).integrable_sq ?_)
    refine ae_iff.2 <| measure_mono_null (t := {w : Fin 3 → ℝ | (S.c (hidL ⟨m, hm'⟩, .sigma) * suL S m) * w 0 ∈
      ({0} : Set ℝ)}) (fun w hw => ?_) (null_coord _ hc (by simp))
    by_contra hc'
    simp only [Set.mem_ofPred_eq, Set.mem_singleton_iff] at hc'
    refine hw (pow_ne_zero 2 fun h => hc' ?_)
    exact hS.mono.injective (h.trans hS.odd.map_zero.symm)

lemma RL_pos (hS : Hyp S) {m : ℕ} (hm : m < k) : 0 < RL S m := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  cases m with
  | zero =>
    have hg : Lin fun r : Fin (d + 1) → ℝ => deriv S.φ (hRowK S r) * r (Fin.last d) :=
      lin_last.mul_bdd (g := fun r => deriv S.φ (hRowK S r))
        ((hS.smooth.continuous_deriv le_rfl).comp (hRowK_cont S)) hL fun r => hφ' _
    rw [RL]
    refine Real.sqrt_pos.2 (integral_pos_of_ae (fun r => sq_nonneg _) hg.integrable_sq ?_)
    refine ae_iff.2 <| measure_mono_null (t := {r | 1 * r (Fin.last d) ∈ ({0} : Set ℝ)} ∪
      {r | hRowK S r ∈ {y | deriv S.φ y = 0}}) (fun r hr => ?_)
      (measure_union_null (null_coord _ one_ne_zero (by simp)) (hRowK_null S hS hS.derivNull))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc
    exact hr (pow_ne_zero 2 (mul_ne_zero hc.2 hc.1))
  | succ m =>
    have hm' : m < k - 1 := by omega
    have hc : S.c (hidL ⟨m, hm'⟩, .sigma) * suL S m ≠ 0 := (mul_pos (hS.consts _) (suL_pos S hS (by omega))).ne'
    have hg : Lin fun w : Fin 3 → ℝ => deriv S.φ (S.c (hidL ⟨m, hm'⟩, .sigma) * suL S m * w 0) * w 1 :=
      (Lin.coord (1 : Fin 3)).mul_bdd (g := fun w => deriv S.φ (S.c (hidL ⟨m, hm'⟩, .sigma) * suL S m * w 0))
        ((hS.smooth.continuous_deriv le_rfl).comp (((Lin.coord (0 : Fin 3)).const_mul _).1)) hL fun w => hφ' _
    simp only [RL, hm', dite_true]
    refine Real.sqrt_pos.2 (integral_pos_of_ae (fun w => sq_nonneg _) hg.integrable_sq ?_)
    refine ae_iff.2 <| measure_mono_null (t := {w : Fin 3 → ℝ | 1 * w 1 ∈ ({0} : Set ℝ)} ∪
      {w | (S.c (hidL ⟨m, hm'⟩, .sigma) * suL S m) * w 0 ∈ {y | deriv S.φ y = 0}}) (fun w hw => ?_)
      (measure_union_null (null_coord _ one_ne_zero (by simp)) (null_coord _ hc hS.derivNull))
    by_contra hc'
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc'
    exact hw (pow_ne_zero 2 (mul_ne_zero hc'.2 hc'.1))

/-! ### The first hidden layer: pairing η₀ ↔ -η₀ -/

private lemma beta_core (S : Setup k d) (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {η c : ℝ} (hη : η ≠ 0) (hc : 0 < c) (h : ℝ) :
    σ * (η * (S.φ (h - σ * S.lamK (η * c)) - S.φ (h + σ * S.lamK (η * c)))) < 0 := by
  have hΛ0 : S.lamK 0 = 0 := (lamK_odd S hS).map_zero
  have hX : 0 < η * S.lamK (η * c) := by
    rcases lt_or_gt_of_ne hη with hn | hp
    · exact mul_pos_of_neg_of_neg hn (hΛ0 ▸ lamK_strictMono S hS (mul_neg_of_neg_of_pos hn hc))
    · exact mul_pos hp (hΛ0 ▸ lamK_strictMono S hS (mul_pos hp hc))
  have key := pair_final S hS hσ (P := h) (B := -(σ * S.lamK (η * c))) hη (by
    rcases hσ with rfl | rfl <;> nlinarith)
  rwa [← sub_eq_add_neg, sub_neg_eq_add] at key

section Layer0

variable {S} {θ : Fin 7 → ℝ} (hθ2 : θ 2 = 0)
include hθ2

/-- With κ = 0 the normalised backprop of a layer-0 row is η φ'(h) / R. -/
private lemma tBot_eq (r : Fin (d + 1) → ℝ) : tBot S θ r = r (Fin.last d) * (deriv S.φ (hRowK S r) * θ 3) := by
  simp only [tBot, tB, hθ2, zero_mul, add_zero]
  ring

private lemma tBot_flip (r : Fin (d + 1) → ℝ) : tBot S θ (flipA {Fin.last d} r) = -tBot S θ r := by
  rw [tBot_eq hθ2, tBot_eq hθ2, hRowK_flip]
  simp [flipA_last_apply]

/-- The flipped row steps the other way: h₀' ↦ h₀ + σ Λ(t). -/
private lemma h'Bot_flip (hS : Hyp S) (σ : ℝ) (r : Fin (d + 1) → ℝ) :
    h'Bot S σ θ (flipA {Fin.last d} r) = hRowK S r + σ * S.lamK (tBot S θ r) := by
  unfold h'Bot
  rw [hRowK_flip, tBot_flip hθ2, lamK_odd S hS, mul_neg, sub_neg_eq_add]

private lemma beta_pair (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hθ3 : 0 < θ 3) (r : Fin (d + 1) → ℝ) :
    σ * (r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (tBot S θ r)) -
        S.φ (hRowK S r + σ * S.lamK (tBot S θ r)))) ≤ 0 ∧
      (r (Fin.last d) ≠ 0 → deriv S.φ (hRowK S r) ≠ 0 →
        σ * (r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (tBot S θ r)) -
          S.φ (hRowK S r + σ * S.lamK (tBot S θ r)))) < 0) := by
  have hq0 : 0 ≤ deriv S.φ (hRowK S r) := hS.mono.monotone.deriv_nonneg
  have strict : r (Fin.last d) ≠ 0 → deriv S.φ (hRowK S r) ≠ 0 →
      σ * (r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (tBot S θ r)) -
        S.φ (hRowK S r + σ * S.lamK (tBot S θ r)))) < 0 := fun hη hq => by
    rw [tBot_eq hθ2]
    exact beta_core S hS hσ hη (mul_pos (lt_of_le_of_ne hq0 (Ne.symm hq)) hθ3) _
  refine ⟨?_, strict⟩
  by_cases h0 : r (Fin.last d) ≠ 0 ∧ deriv S.φ (hRowK S r) ≠ 0
  · exact (strict h0.1 h0.2).le
  · have ht : tBot S θ r = 0 := by
      rw [tBot_eq hθ2]
      rcases not_and_or.1 h0 with h | h
      · rw [not_not.1 h, zero_mul]
      · rw [not_not.1 h, zero_mul, mul_zero]
    rw [ht, (lamK_odd S hS).map_zero]
    simp

/-- E[φ(h₀) φ(h₀')] ≥ 0. -/
lemma alpha0_nonneg (hS : Hyp S) (σ : ℝ) (F : ℝ → ℝ) :
    0 ≤ layInt S σ 0 θ F (fun h h' _ => S.φ h * S.φ h') := by
  rw [layInt_zero]
  refine integral_nonneg_of_pair (flipA_measurePreserving {Fin.last d})
    ((linK_phi S hS).integrable_mul (lin_phi_h'Bot S hS σ θ)) fun r => ?_
  have := phi_mul_pair S hS (hRowK S r) (σ * S.lamK (tBot S θ r))
  simp only [h'Bot_flip hθ2 hS, hRowK_flip]
  unfold h'Bot
  linarith

/-- σ ∫ η (φ(h₀') - a φ(h₀)) < 0: Λ is odd and strictly increasing, φ' ≠ 0 a.s. -/
lemma beta0_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hθ3 : 0 < θ 3) (F : ℝ → ℝ) (a : ℝ) :
    σ * layInt S σ 0 θ F (fun h h' η => η * (S.φ h' - a * S.φ h)) < 0 := by
  rw [layInt_zero]
  have e : ∀ r : Fin (d + 1) → ℝ, r (Fin.last d) * (S.φ (h'Bot S σ θ r) - a * S.φ (hRowK S r)) +
      flipA {Fin.last d} r (Fin.last d) * (S.φ (h'Bot S σ θ (flipA {Fin.last d} r)) - a * S.φ (hRowK S (flipA {Fin.last d} r))) =
      r (Fin.last d) * (S.φ (hRowK S r - σ * S.lamK (tBot S θ r)) - S.φ (hRowK S r + σ * S.lamK (tBot S θ r))) :=
    fun r => by
      simp only [h'Bot_flip hθ2 hS, hRowK_flip, flipA_last_apply, ite_true]
      unfold h'Bot
      ring
  refine sigma_integral_neg_of_pair (flipA_measurePreserving {Fin.last d})
    (lin_last.integrable_mul ((lin_phi_h'Bot S hS σ θ).sub ((linK_phi S hS).const_mul a))) (fun r => ?_) ?_
  · rw [e]
    exact (beta_pair hθ2 hS hσ hθ3 r).1
  · refine ae_iff.2 <| measure_mono_null (t := {r | 1 * r (Fin.last d) ∈ ({0} : Set ℝ)} ∪
      {r | hRowK S r ∈ {y | deriv S.φ y = 0}}) (fun r hr => ?_)
      (measure_union_null (null_coord _ one_ne_zero (by simp)) (hRowK_null S hS hS.derivNull))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc
    apply hr
    rw [e]
    exact (beta_pair hθ2 hS hσ hθ3 r).2 hc.1 hc.2

/-- σ t F(t) ≥ 0 for F(t) = E[dn(σ t φ(h₀)/s) φ(h₀')]. -/
lemma dnInt0_sign (hS : Hyp S) (σ t : ℝ) {s : ℝ} (hs : 0 < s) (F : ℝ → ℝ) :
    0 ≤ σ * t * layInt S σ 0 θ F fun h h' _ => S.dnK (σ * t * (S.φ h / s)) * S.φ h' := by
  rw [layInt_zero, ← integral_const_mul]
  refine integral_nonneg_of_pair (flipA_measurePreserving {Fin.last d})
    ((integrable_dnInt S hS (linK_phi S hS) (lin_phi_h'Bot S hS σ θ) σ t s).const_mul _) fun r => ?_
  have h := mul_nonneg hs.le (a_dn_pair S hS (σ * t / s) (hRowK S r) (σ * S.lamK (tBot S θ r)))
  have hst : σ * t = s * (σ * t / s) := by
    field_simp
  have e : σ * t * (S.φ (hRowK S r) / s) = σ * t / s * S.φ (hRowK S r) := by
    ring
  simp only [h'Bot_flip hθ2 hS, hRowK_flip, e]
  unfold h'Bot
  generalize σ * t / s = a at hst h ⊢
  rw [hst]
  linarith

end Layer0

/-- The first hidden layer (K2Signs' J-side: pair η₀ ↔ -η₀, Λ odd strictly increasing). -/
theorem layerInv_one (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hk : 2 ≤ k) : LayerInv S σ 1 := by
  have hk0 : 0 < k := by omega
  have hθ2 : thL S σ 0 2 = 0 := rfl
  have hθ3 : 0 < thL S σ 0 3 := one_div_pos.2 (RL_pos S hS hk0)
  have hsu := suL_pos S hS hk0
  refine ⟨?_, ?_, ?_, ?_, FL_succ_odd S σ 0, ?_, fun t => ?_⟩
  · exact hsu
  · exact one_div_pos.2 (RL_pos S hS (m := 1) (by omega))
  · rw [show thL S σ 1 4 = _ from thL_succ_four S σ 0]
    exact div_nonneg (alpha0_nonneg hθ2 hS σ _) (sq_nonneg _)
  · rw [show thL S σ 1 5 = _ from thL_succ_five S σ 0]
    exact beta0_neg hθ2 hS hσ hθ3 _ _
  · obtain ⟨L, hL⟩ := lip_dnInt S hS (linK_phi S hS) (lin_phi_h'Bot S hS σ (thL S σ 0)) σ (suL S 0)
    exact ⟨L, hL⟩
  · exact dnInt0_sign hθ2 hS σ t hsu (FL S σ 0)

end Signs

end TensorEngine.Soundness
