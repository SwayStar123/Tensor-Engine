/- The sign induction through the hidden layers (`LayerInv` propagates by pairing under η ↦ -η and (η, ζ) ↦ -(η, ζ))
   and the signs of the target limits: the readout coherence, the output update and the change of every layer. -/
import TensorEngine.Soundness.SignsK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdPi flipA flipA_measurePreserving)

section Signs

variable {k d : ℕ} (S : Setup k d)

/-! ### Row functions of a layer above the first -/

section Rows

variable (u : Fin (k - 1))

private lemma lin_hUp (θ : Fin 7 → ℝ) : Lin (hUp S u θ) :=
  (Lin.coord (0 : Fin 3)).const_mul (S.c (hidL u, .sigma) * θ 0)

private lemma lin_phi_hUp (hS : Hyp S) (θ : Fin 7 → ℝ) : Lin fun w => S.φ (hUp S u θ w) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact Lin.lip hK hS.odd.map_zero (lin_hUp S u θ)

private lemma lin_tUp (hS : Hyp S) (θ : Fin 7 → ℝ) : Lin (tUp S u θ) :=
  lin_tB S hS (lin_hUp S u θ) (Lin.coord 1) θ

private lemma lin_h'Up (hS : Hyp S) (θ : Fin 7 → ℝ) {F : ℝ → ℝ} (hF : ∃ L, LipschitzWith L F) (hF0 : F 0 = 0) :
    Lin (h'Up S u θ F) := by
  obtain ⟨K, hK⟩ := hF
  have hT := lin_tUp S u hS θ
  have h1 : Lin fun w : Fin 3 → ℝ => θ 4 * θ 0 * w 0 + θ 5 * tUp S u θ w + θ 6 * w 2 :=
    (((Lin.coord (0 : Fin 3)).const_mul _).add (hT.const_mul _)).add ((Lin.coord (2 : Fin 3)).const_mul _)
  exact (h1.const_mul _).sub ((Lin.lip hK hF0 hT).const_mul _)

private lemma lin_phi_h'Up (hS : Hyp S) (θ : Fin 7 → ℝ) {F : ℝ → ℝ} (hF : ∃ L, LipschitzWith L F) (hF0 : F 0 = 0) :
    Lin fun w => S.φ (h'Up S u θ F w) := by
  obtain ⟨K, hK⟩ := hS.lip
  exact Lin.lip hK hS.odd.map_zero (lin_h'Up S u hS θ hF hF0)

/-- φ'(h) ≠ 0 and η ≠ 0 almost surely on a layer-(u + 1) row. -/
private lemma ae_eta_deriv (hS : Hyp S) {θ : Fin 7 → ℝ} (hθ0 : 0 < θ 0) :
    ∀ᵐ w ∂(stdPi 3), w 1 ≠ 0 ∧ deriv S.φ (hUp S u θ w) ≠ 0 := by
  have hc : S.c (hidL u, .sigma) * θ 0 ≠ 0 := (mul_pos (hS.consts _) hθ0).ne'
  refine ae_iff.2 <| measure_mono_null (t := {w : Fin 3 → ℝ | 1 * w 1 ∈ ({0} : Set ℝ)} ∪
    {w | (S.c (hidL u, .sigma) * θ 0) * w 0 ∈ {y | deriv S.φ y = 0}}) (fun w hw => ?_)
    (measure_union_null (null_coord _ one_ne_zero (by simp)) (null_coord _ hc hS.derivNull))
  by_contra hc'
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, one_mul, Set.mem_singleton_iff] at hc'
  exact hw ⟨hc'.1, hc'.2⟩

end Rows

lemma exists_up {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) : ∃ u : Fin (k - 1), u.val + 1 = m :=
  ⟨⟨m - 1, by omega⟩, by
    simp only
    omega⟩

/-! ### The row split of h' -/

section Pair

variable {S} {u : Fin (k - 1)} {θ : Fin 7 → ℝ} {F : ℝ → ℝ}

/-- The part of h' odd in η. -/
private def bUp (S : Setup k d) (u : Fin (k - 1)) (θ : Fin 7 → ℝ) (F : ℝ → ℝ) (w : Fin 3 → ℝ) : ℝ :=
  S.c (hidL u, .sigma) * (θ 5 * tUp S u θ w) - S.c (hidL u, .mu) * F (tUp S u θ w)

/-- The part of h' odd in ζ. -/
private def zUp (S : Setup k d) (u : Fin (k - 1)) (θ : Fin 7 → ℝ) (w : Fin 3 → ℝ) : ℝ :=
  S.c (hidL u, .sigma) * (θ 6 * w 2)

private lemma h'Up_eq (w : Fin 3 → ℝ) :
    h'Up S u θ F w = θ 4 * hUp S u θ w + zUp S u θ w + bUp S u θ F w := by
  unfold h'Up hUp zUp bUp
  ring

/-- With κ = 0 the normalised backprop of a layer-(u + 1) row is η φ'(h) / R. -/
private lemma tUp_eq (hθ2 : θ 2 = 0) (w : Fin 3 → ℝ) :
    tUp S u θ w = w 1 * (deriv S.φ (hUp S u θ w) * θ 3) := by
  simp only [tUp, tB, hθ2, zero_mul, add_zero]
  ring

private lemma hUp_flip {A : Finset (Fin 3)} (h0 : (0 : Fin 3) ∉ A) (w : Fin 3 → ℝ) :
    hUp S u θ (flipA A w) = hUp S u θ w := by
  simp [hUp, flipA, h0]

private lemma tUp_flip (hθ2 : θ 2 = 0) {A : Finset (Fin 3)} (h0 : (0 : Fin 3) ∉ A) (h1 : (1 : Fin 3) ∈ A)
    (w : Fin 3 → ℝ) : tUp S u θ (flipA A w) = -tUp S u θ w := by
  rw [tUp_eq hθ2, tUp_eq hθ2, hUp_flip h0]
  simp [flipA, h1]

private lemma bUp_flip (hθ2 : θ 2 = 0) (hF : Function.Odd F) {A : Finset (Fin 3)} (h0 : (0 : Fin 3) ∉ A)
    (h1 : (1 : Fin 3) ∈ A) (w : Fin 3 → ℝ) : bUp S u θ F (flipA A w) = -bUp S u θ F w := by
  unfold bUp
  rw [tUp_flip hθ2 h0 h1, hF]
  ring

/-- Flipping η alone: h' ↦ (α h + ζ-part) - (η-part). -/
private lemma h'Up_flip1 (hθ2 : θ 2 = 0) (hF : Function.Odd F) (w : Fin 3 → ℝ) :
    h'Up S u θ F (flipA {1} w) = θ 4 * hUp S u θ w + zUp S u θ w - bUp S u θ F w := by
  have h0 : (0 : Fin 3) ∉ ({1} : Finset (Fin 3)) := by decide
  have h1 : (1 : Fin 3) ∈ ({1} : Finset (Fin 3)) := by decide
  have hz : zUp S u θ (flipA {1} w) = zUp S u θ w := by
    simp [zUp, flipA]
  rw [h'Up_eq, hUp_flip h0, bUp_flip hθ2 hF h0 h1, hz]
  ring

/-- Flipping (η, ζ): h' ↦ α h - (ζ-part + η-part). -/
private lemma h'Up_flip2 (hθ2 : θ 2 = 0) (hF : Function.Odd F) (w : Fin 3 → ℝ) :
    h'Up S u θ F (flipA {1, 2} w) = θ 4 * hUp S u θ w - (zUp S u θ w + bUp S u θ F w) := by
  have h0 : (0 : Fin 3) ∉ ({1, 2} : Finset (Fin 3)) := by decide
  have h1 : (1 : Fin 3) ∈ ({1, 2} : Finset (Fin 3)) := by decide
  have hz : zUp S u θ (flipA {1, 2} w) = -zUp S u θ w := by
    simp [zUp, flipA]
  rw [h'Up_eq, hUp_flip h0, bUp_flip hθ2 hF h0 h1, hz]
  ring

/-- σ b η < 0 on a row with η ≠ 0 and φ'(h) ≠ 0: σ β < 0 and σ t F(t) ≥ 0. -/
private lemma sigma_bUp_neg (hS : Hyp S) {σ : ℝ} (hθ2 : θ 2 = 0) (hθ3 : 0 < θ 3) (hβ : σ * θ 5 < 0)
    (hFs : ∀ t, 0 ≤ σ * t * F t) {w : Fin 3 → ℝ} (hz : w 1 ≠ 0) (hq : deriv S.φ (hUp S u θ w) ≠ 0) :
    σ * bUp S u θ F w * w 1 < 0 := by
  have hc1 := hS.consts (hidL u, .sigma)
  have hc2 := hS.consts (hidL u, .mu)
  have hq0 : 0 ≤ deriv S.φ (hUp S u θ w) := hS.mono.monotone.deriv_nonneg
  have hqp : 0 < deriv S.φ (hUp S u θ w) * θ 3 := mul_pos (lt_of_le_of_ne hq0 (Ne.symm hq)) hθ3
  have ht := tUp_eq (S := S) hθ2 (u := u) w
  generalize deriv S.φ (hUp S u θ w) * θ 3 = q at hqp ht
  have h1 : 0 ≤ σ * F (tUp S u θ w) * w 1 := by
    have h := hFs (tUp S u θ w)
    rw [ht] at h ⊢
    refine (mul_nonneg_iff_of_pos_right hqp).1 ?_
    calc 0 ≤ σ * (w 1 * q) * F (w 1 * q) := h
      _ = σ * F (w 1 * q) * w 1 * q := by ring
  have h2 : 0 < tUp S u θ w * w 1 := by
    rw [ht]
    have := mul_pos (mul_self_pos.2 hz) hqp
    linarith
  have e : σ * bUp S u θ F w * w 1 =
      S.c (hidL u, .sigma) * (σ * θ 5) * (tUp S u θ w * w 1) - S.c (hidL u, .mu) * (σ * F (tUp S u θ w) * w 1) := by
    unfold bUp
    ring
  rw [e]
  nlinarith [mul_pos hc1 (neg_pos.2 hβ), mul_nonneg hc2.le h1, mul_pos (mul_pos hc1 (neg_pos.2 hβ)) h2]

/-- The part of h' odd in η vanishes when η φ'(h) = 0. -/
private lemma bUp_zero (hθ2 : θ 2 = 0) (hF0 : F 0 = 0) {w : Fin 3 → ℝ}
    (h : w 1 = 0 ∨ deriv S.φ (hUp S u θ w) = 0) : bUp S u θ F w = 0 := by
  have ht : tUp S u θ w = 0 := by
    rw [tUp_eq hθ2]
    rcases h with h | h
    · rw [h, zero_mul]
    · rw [h, zero_mul, mul_zero]
  unfold bUp
  rw [ht, hF0]
  ring

/-- The pair w₁ (φ(P + B) - φ(P - B)) of the η-flip is nonpositive after σ, strictly where η φ'(h) ≠ 0. -/
private lemma coh_pair (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hθ2 : θ 2 = 0) (hθ3 : 0 < θ 3)
    (hβ : σ * θ 5 < 0) (hFo : Function.Odd F) (hFs : ∀ t, 0 ≤ σ * t * F t) (a : ℝ) (w : Fin 3 → ℝ) :
    σ * (w 1 * (S.φ (h'Up S u θ F w) - a * S.φ (hUp S u θ w)) +
        flipA {1} w 1 * (S.φ (h'Up S u θ F (flipA {1} w)) - a * S.φ (hUp S u θ (flipA {1} w)))) ≤ 0 ∧
      (w 1 ≠ 0 → deriv S.φ (hUp S u θ w) ≠ 0 →
        σ * (w 1 * (S.φ (h'Up S u θ F w) - a * S.φ (hUp S u θ w)) +
          flipA {1} w 1 * (S.φ (h'Up S u θ F (flipA {1} w)) - a * S.φ (hUp S u θ (flipA {1} w)))) < 0) := by
  have h0 : (0 : Fin 3) ∉ ({1} : Finset (Fin 3)) := by decide
  have hw1 : flipA {1} w 1 = -w 1 := by
    simp [flipA]
  have key : w 1 * (S.φ (h'Up S u θ F w) - a * S.φ (hUp S u θ w)) +
        flipA {1} w 1 * (S.φ (h'Up S u θ F (flipA {1} w)) - a * S.φ (hUp S u θ (flipA {1} w))) =
      w 1 * (S.φ (θ 4 * hUp S u θ w + zUp S u θ w + bUp S u θ F w) -
        S.φ (θ 4 * hUp S u θ w + zUp S u θ w - bUp S u θ F w)) := by
    rw [hw1, h'Up_flip1 hθ2 hFo, hUp_flip h0, h'Up_eq]
    ring
  have strict : w 1 ≠ 0 → deriv S.φ (hUp S u θ w) ≠ 0 →
      σ * (w 1 * (S.φ (θ 4 * hUp S u θ w + zUp S u θ w + bUp S u θ F w) -
        S.φ (θ 4 * hUp S u θ w + zUp S u θ w - bUp S u θ F w))) < 0 := fun hz hq =>
    pair_final S hS hσ hz (sigma_bUp_neg hS hθ2 hθ3 hβ hFs hz hq)
  rw [key]
  refine ⟨?_, strict⟩
  by_cases h : w 1 ≠ 0 ∧ deriv S.φ (hUp S u θ w) ≠ 0
  · exact (strict h.1 h.2).le
  · rw [bUp_zero hθ2 hFo.map_zero (not_and_or.1 h |>.imp not_not.1 not_not.1)]
    simp

end Pair

/-! ### One layer above the first, in the form `layInt` -/

section Layer

/-- σ ∫ η (φ(h') - a φ(h)) < 0 on layer m ≥ 1: the η-flip. With a = α it is β of the next weight, with a = 1 the
    readout coherence. -/
lemma layer_coh_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k)
    (hL : LayerInv S σ m) (a : ℝ) :
    σ * layInt S σ m (thL S σ m) (FL S σ m) (fun h h' z => z * (S.φ h' - a * S.φ h)) < 0 := by
  obtain ⟨u, rfl⟩ := exists_up hm1 hm
  have hθ2 := thL_succ_two S σ u.val
  rw [layInt_up]
  refine sigma_integral_neg_of_pair (flipA_measurePreserving {1})
    ((Lin.coord (1 : Fin 3)).integrable_mul
      ((lin_phi_h'Up S u hS _ hL.lip hL.odd.map_zero).sub ((lin_phi_hUp S u hS _).const_mul a)))
    (fun w => (coh_pair hS hσ hθ2 hL.iR hL.beta hL.odd hL.sign a w).1) ?_
  exact (ae_eta_deriv S u hS hL.su).mono fun w hw => (coh_pair hS hσ hθ2 hL.iR hL.beta hL.odd hL.sign a w).2 hw.1 hw.2

/-- E[φ(h) φ(h')] ≥ 0 on layer m ≥ 1 (pair (η, ζ) ↔ -(η, ζ); needs α ≥ 0). -/
lemma layer_alpha_nonneg (hS : Hyp S) {σ : ℝ} {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) (hL : LayerInv S σ m) :
    0 ≤ layInt S σ m (thL S σ m) (FL S σ m) fun h h' _ => S.φ h * S.φ h' := by
  obtain ⟨u, rfl⟩ := exists_up hm1 hm
  have hθ2 := thL_succ_two S σ u.val
  have h0 : (0 : Fin 3) ∉ ({1, 2} : Finset (Fin 3)) := by decide
  rw [layInt_up]
  refine integral_nonneg_of_pair (flipA_measurePreserving {1, 2})
    ((lin_phi_hUp S u hS _).integrable_mul (lin_phi_h'Up S u hS _ hL.lip hL.odd.map_zero)) fun w => ?_
  have := phi_mul_pair_alpha S hS hL.alpha (hUp S u (thL S σ (u.val + 1)) w)
    (zUp S u (thL S σ (u.val + 1)) w + bUp S u (thL S σ (u.val + 1)) (FL S σ (u.val + 1)) w)
  rw [h'Up_flip2 hθ2 hL.odd, hUp_flip h0, h'Up_eq]
  rw [add_assoc]
  linarith

/-- σ t F(t) ≥ 0 for F(t) = E[dn(σ t φ(h)/s) φ(h')] on layer m ≥ 1 (pair (η, ζ) ↔ -(η, ζ)). -/
lemma layer_dn_sign (hS : Hyp S) {σ : ℝ} {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) (hL : LayerInv S σ m) (t : ℝ) {s : ℝ}
    (hs : 0 < s) :
    0 ≤ σ * t * layInt S σ m (thL S σ m) (FL S σ m) fun h h' _ => S.dnK (σ * t * (S.φ h / s)) * S.φ h' := by
  obtain ⟨u, rfl⟩ := exists_up hm1 hm
  have hθ2 := thL_succ_two S σ u.val
  have h0 : (0 : Fin 3) ∉ ({1, 2} : Finset (Fin 3)) := by decide
  rw [layInt_up, ← integral_const_mul]
  refine integral_nonneg_of_pair (flipA_measurePreserving {1, 2})
    ((integrable_dnInt S hS (lin_phi_hUp S u hS _) (lin_phi_h'Up S u hS _ hL.lip hL.odd.map_zero) σ t s).const_mul _)
    fun w => ?_
  have h := mul_nonneg hs.le (a_dn_pair_alpha S hS hL.alpha (σ * t / s) (hUp S u (thL S σ (u.val + 1)) w)
    (zUp S u (thL S σ (u.val + 1)) w + bUp S u (thL S σ (u.val + 1)) (FL S σ (u.val + 1)) w))
  have hst : σ * t = s * (σ * t / s) := by
    field_simp
  have e : σ * t * (S.φ (hUp S u (thL S σ (u.val + 1)) w) / s) =
      σ * t / s * S.φ (hUp S u (thL S σ (u.val + 1)) w) := by
    ring
  rw [h'Up_flip2 hθ2 hL.odd, hUp_flip h0, h'Up_eq, e, add_assoc]
  generalize σ * t / s = a at hst h ⊢
  rw [hst]
  linarith

/-- E[dn(φ(h)/s) φ(h')] ≥ 0 on layer m ≥ 1 (pair (η, ζ) ↔ -(η, ζ); needs α ≥ 0). -/
lemma layer_out_nonneg (hS : Hyp S) {σ : ℝ} {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) (hL : LayerInv S σ m) {s : ℝ}
    (hs : 0 < s) :
    0 ≤ layInt S σ m (thL S σ m) (FL S σ m) fun h h' _ => S.dnK (S.φ h / s) * S.φ h' := by
  obtain ⟨u, rfl⟩ := exists_up hm1 hm
  have hθ2 := thL_succ_two S σ u.val
  have h0 : (0 : Fin 3) ∉ ({1, 2} : Finset (Fin 3)) := by decide
  rw [layInt_up]
  have hA := lin_phi_hUp S u hS (thL S σ (u.val + 1))
  have hB := lin_phi_h'Up S u hS (thL S σ (u.val + 1)) hL.lip hL.odd.map_zero
  refine integral_nonneg_of_pair (flipA_measurePreserving {1, 2}) ?_ fun w => ?_
  · have := integrable_dnInt S hS hA hB 1 1 s
    simpa only [one_mul] using this
  · have := dn_pair_alpha S hS hL.alpha (one_div_pos.2 hs) (hUp S u (thL S σ (u.val + 1)) w)
      (zUp S u (thL S σ (u.val + 1)) w + bUp S u (thL S σ (u.val + 1)) (FL S σ (u.val + 1)) w)
    rw [h'Up_flip2 hθ2 hL.odd, hUp_flip h0, h'Up_eq, add_assoc]
    rw [← div_eq_mul_one_div] at this
    linarith

/-- F of the next layer is Lipschitz. -/
lemma layer_lip (hS : Hyp S) {σ : ℝ} {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) (hL : LayerInv S σ m) :
    ∃ L, LipschitzWith L (FL S σ (m + 1)) := by
  obtain ⟨u, rfl⟩ := exists_up hm1 hm
  obtain ⟨L, hLip⟩ := lip_dnInt S hS (lin_phi_hUp S u hS (thL S σ (u.val + 1)))
    (lin_phi_h'Up S u hS (thL S σ (u.val + 1)) hL.lip hL.odd.map_zero) σ (suL S (u.val + 1))
  refine ⟨L, ?_⟩
  convert hLip using 2 with t
  rw [FL_succ, layInt_up]

end Layer

/-- One layer up: α (pair (η, ζ)), β (pair η: the coherence integral with Z ↦ η), F (pair (η, ζ)). -/
theorem layerInv_succ (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm1 : 1 ≤ m) (hm : m + 1 < k)
    (h : LayerInv S σ m) : LayerInv S σ (m + 1) := by
  have hm' : m < k := by omega
  refine ⟨?_, ?_, ?_, ?_, FL_succ_odd S σ m, layer_lip S hS hm1 hm' h, fun t => ?_⟩
  · rw [thL_succ_zero]
    exact suL_pos S hS hm'
  · rw [thL_succ_three]
    exact one_div_pos.2 (RL_pos S hS hm)
  · rw [thL_succ_four]
    exact div_nonneg (layer_alpha_nonneg S hS hm1 hm' h) (sq_nonneg _)
  · rw [thL_succ_five]
    exact layer_coh_neg S hS hσ hm1 hm' h _
  · rw [FL_succ]
    exact layer_dn_sign S hS hm1 hm' h t (suL_pos S hS hm')

theorem layerInv (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) :
    LayerInv S σ m := by
  induction m, hm1 using Nat.le_induction with
  | base => exact layerInv_one S hS hσ (by omega)
  | succ m hm1 ih => exact layerInv_succ S hS hσ hm1 hm (ih (by omega))

def cohL (σ : ℝ) : ℝ := layInt S σ (k - 1) (thL S σ (k - 1)) (FL S σ (k - 1)) fun h h' z => z * (S.φ h' - S.φ h)

def outTL (σ : ℝ) : ℝ :=
  layInt S σ (k - 1) (thL S σ (k - 1)) (FL S σ (k - 1)) fun h h' _ => S.dnK (S.φ h / suL S (k - 1)) * S.φ h'

def changeL (σ : ℝ) (m : ℕ) : ℝ := layInt S σ m (thL S σ m) (FL S σ m) fun h h' _ => (S.φ h' - S.φ h) ^ 2

lemma sigma_cohL_neg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hk : 2 ≤ k) : σ * cohL S σ < 0 := by
  have := layer_coh_neg S hS hσ (m := k - 1) (by omega) (by omega) (layerInv S hS hσ (by omega) (by omega)) 1
  simpa [cohL] using this

lemma outTL_nonneg (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hk : 2 ≤ k) : 0 ≤ outTL S σ :=
  layer_out_nonneg S hS (m := k - 1) (by omega) (by omega) (layerInv S hS hσ (by omega) (by omega))
    (suL_pos S hS (by omega))

lemma outL_ne (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) (hk : 2 ≤ k) :
    S.c (Fin.last k, .sigma) * cohL S σ - S.c (Fin.last k, .mu) * σ * outTL S σ ≠ 0 := by
  have h1 := sigma_cohL_neg S hS hσ hk
  have h2 := outTL_nonneg S hS hσ hk
  have hc1 := hS.consts (Fin.last k, .sigma)
  have hc2 := hS.consts (Fin.last k, .mu)
  intro h
  rcases hσ with rfl | rfl
  · nlinarith [mul_nonneg hc2.le h2]
  · nlinarith [mul_nonneg hc2.le h2]

/-- h' = h a.s. would survive the flip η ↦ -η, forcing B(t) = 0 a.s.; but σ B(t) t < 0 for t ≠ 0. -/
lemma changeL_pos (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {m : ℕ} (hm1 : 1 ≤ m) (hm : m < k) :
    0 < changeL S σ m := by
  have hL := layerInv S hS hσ hm1 hm
  obtain ⟨u, rfl⟩ := exists_up hm1 hm
  have hθ2 := thL_succ_two S σ u.val
  have h0 : (0 : Fin 3) ∉ ({1} : Finset (Fin 3)) := by decide
  unfold changeL
  rw [layInt_up]
  have hint := ((lin_phi_h'Up S u hS (thL S σ (u.val + 1)) hL.lip hL.odd.map_zero).sub
    (lin_phi_hUp S u hS (thL S σ (u.val + 1)))).integrable_sq
  refine lt_of_le_of_ne (integral_nonneg fun w => sq_nonneg _) fun h0' => ?_
  have hae := (integral_eq_zero_iff_of_nonneg (fun w => sq_nonneg _) hint).1 h0'.symm
  have hae' : ∀ᵐ w ∂(stdPi 3), h'Up S u (thL S σ (u.val + 1)) (FL S σ (u.val + 1)) w =
      hUp S u (thL S σ (u.val + 1)) w := hae.mono fun w hw => by
    have : S.φ (h'Up S u (thL S σ (u.val + 1)) (FL S σ (u.val + 1)) w) - S.φ (hUp S u (thL S σ (u.val + 1)) w) = 0 :=
      pow_eq_zero_iff (two_ne_zero) |>.1 hw
    exact hS.mono.injective (sub_eq_zero.1 this)
  have hT := (flipA_measurePreserving ({1} : Finset (Fin 3))).quasiMeasurePreserving.ae hae'
  obtain ⟨w, h1, h2, hz, hq⟩ := (hae'.and (hT.and (ae_eta_deriv S u hS hL.su))).exists
  rw [h'Up_flip1 hθ2 hL.odd, hUp_flip h0] at h2
  rw [h'Up_eq] at h1
  have hb : bUp S u (thL S σ (u.val + 1)) (FL S σ (u.val + 1)) w = 0 := by
    linarith
  have := sigma_bUp_neg hS hθ2 hL.iR hL.beta hL.sign hz hq
  rw [hb] at this
  simp at this

end Signs

end TensorEngine.Soundness
