import TensorEngine.Proofs.VardimRate.BorelTails.Model

open Filter MeasureTheory TensorEngine.VardimRate
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- An eventual lower bound in the witness's one active square width, with prescribed ratio centre. -/
abbrev LocalLower (P : Observable C) (r : C → ℝ) (H : ℝ → ℝ) (a ε : ℝ) : Prop :=
  ScaleLocalLower (fun n : C → ℕ => n P.cls) H a (fun n => tail P n (center P r) ε)

/-- Worst-case scale for a class allowing or disallowing transposes. -/
def orientedExponent (forward : Bool) (D : ℕ) (q b : ℝ) : ℝ :=
  if forward then forwardExponent D q b else exponent D q b

/-- Integer-labelled Borel class with a MatMul budget, not a bound on auxiliary LinCombs. -/
def DepthClass (forward : Bool) (D q b : ℕ) (P : Observable C) : Prop :=
  1 ≤ P.D ∧ P.D ≤ D ∧ Polynomial P q b ∧ (forward = true → P.spec.Forward P.D)

/-- Moment-free beta-star witness transfer (linear or bounded readout, variance spike, terminal spike). -/
lemma depth_witness (forward : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (c : C) (a : ℝ) (ha : 0 < a) :
    ∃ P : Observable C, P.cls = c ∧ DepthClass forward D q b P ∧
      (∀ r' : C → ℝ, (∀ c, 0 < r' c) → center P r' = center P (fun _ => 1)) ∧
      ∃ ε > (0 : ℝ), LocalLower P r (fun x => x ^ orientedExponent forward D q b) a ε := by
  sorry

/-- Turning a one-class lower tail into a matching box tail only rescales the exponent constant. -/
lemma local_lower_to_box (P : Observable C) (H : ℝ → ℝ) (h : ∀ r : C → ℝ, (∀ c, 0 < r c) → center P r = center P (fun _ => 1))
    (β R a ε : ℝ) (hR : 1 ≤ R) (hβ : 0 < β) (ha : 0 < a) (hH : H = fun x => x ^ β)
    (hl : LocalLower P (fun _ => 1) H (a / R ^ β) ε) :
    ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n ∈ box R, N ≤ minDim n →
      ENNReal.ofReal (k * Real.exp (-(a * H (minDim n : ℝ)))) ≤
        tail P n (center P (VardimRate.minimumRatios n)) ε := by
  subst H
  obtain ⟨K, hK, N, hl⟩ := hl
  refine ⟨K, hK, N, fun n hn hN => ?_⟩
  have hbox : Balanced n R (minDim n) := hn
  have hnc : N ≤ n P.cls := hN.trans (Nat.cast_le.mp (hbox.lower _))
  have hc := hl n hnc
  have hp : ∀ c, 0 < VardimRate.minimumRatios n c :=
    fun c => div_pos (Nat.cast_pos.2 (hbox.pos c)) (zero_lt_one.trans_le hbox.one_le)
  rw [h _ hp]
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) hc
  apply mul_le_mul_of_nonneg_left _ hK.le
  apply Real.exp_le_exp.2
  apply neg_le_neg
  have hR₀ : 0 < R := zero_lt_one.trans_le hR
  have hRp : 0 < R ^ β := Real.rpow_pos_of_pos hR₀ _
  calc
    a / R ^ β * (n P.cls : ℝ) ^ β ≤ a / R ^ β * (R * (minDim n : ℝ)) ^ β :=
      mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (Nat.cast_nonneg _) (hbox.upper _) hβ.le)
        (div_nonneg ha.le hRp.le)
    _ = a * (minDim n : ℝ) ^ β := by
      rw [Real.mul_rpow hR₀.le (Nat.cast_nonneg _), ← mul_assoc, div_mul_cancel₀ _ hRp.ne']

/-- Matching upper-width cost for integer labels; formulated at a prescribed square reference ratio. -/
theorem vardim_borel_depth_sharp (forward : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (a : ℝ) (ha : 0 < a) :
    ∃ P : Observable C, DepthClass forward D q b P ∧ ∃ ε > (0 : ℝ),
      LocalLower P (fun _ => 1) (fun x => x ^ orientedExponent forward D q b) a ε := by
  obtain ⟨P, _, hc, _, ε, hε, hl⟩ := depth_witness forward D q b hD hq
    (fun _ => 1) (fun _ => one_pos) (Classical.arbitrary C) a ha
  exact ⟨P, hc, ε, hε, hl⟩

/-- A matching moving-centre lower bound on every balanced box, for integer labels only. -/
theorem vardim_borel_box_sharp (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (R a : ℝ) (hR : 1 ≤ R) (ha : 0 < a) :
    ∃ P : Observable C, DepthClass false D q b P ∧ ∃ ε > (0 : ℝ),
      ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n ∈ box R, N ≤ minDim n →
        ENNReal.ofReal (k * Real.exp (-(a * (minDim n : ℝ) ^ exponent D q b))) ≤
          tail P n (center P (VardimRate.minimumRatios n)) ε := by
  let β := exponent D q b
  have hβ : 0 < β := by
    unfold β exponent
    have hq₀ : (0 : ℝ) < q := by exact_mod_cast (show 0 < q from zero_lt_one.trans_le hq)
    have hb₀ : (0 : ℝ) ≤ b := Nat.cast_nonneg b
    refine lt_min one_pos (lt_min (by positivity) ?_)
    split_ifs with hb
    · exact one_pos
    · have : (0 : ℝ) < b := lt_of_le_of_ne hb₀ (Ne.symm hb)
      positivity
  have hR₀ : 0 < R := zero_lt_one.trans_le hR
  obtain ⟨P, _, hc, hcenter, ε, hε, hl⟩ := depth_witness false D q b hD hq
    (fun _ => 1) (fun _ => one_pos) (Classical.arbitrary C) (a / R ^ β) (by positivity)
  exact ⟨P, hc, ε, hε, local_lower_to_box P _ hcenter β R a ε hR hβ ha rfl hl⟩

#print axioms vardim_borel_box_sharp
#print axioms vardim_borel_depth_sharp

end TensorEngine.VardimReal.BorelTails
