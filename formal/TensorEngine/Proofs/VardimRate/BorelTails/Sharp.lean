import TensorEngine.Proofs.VardimRate.BorelTails.Rate
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- An eventual lower bound in the witness's one active square width, with prescribed ratio centre. -/
def LocalLower (P : Observable C) (r : C → ℝ) (H : ℝ → ℝ) (a ε : ℝ) : Prop :=
  ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n P.cls →
    ENNReal.ofReal (k * Real.exp (-(a * H (n P.cls)))) ≤ tail P n (center P r) ε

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
  sorry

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
