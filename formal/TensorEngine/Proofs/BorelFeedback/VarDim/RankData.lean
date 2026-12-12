import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull
import TensorEngine.Proofs.BorelFeedback.VarDim.ObservedRows
import TensorEngine.Proofs.BorelFeedback.VarDim.GramCore

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C)

/-- Exact parameter-free linear relations, including the same constant as null-set avoidance. -/
def RelationsStable (K : ℕ) (F : Filter (PosProfile C)) (μ : Measure (Row K)) : Prop :=
  ∀ s : ℕ, ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ (∀ᶠ n in F, ∀ (d : ℕ)
    (y : Row K → ℝ) (Y : Row K → Row d) (b : Row d),
      Measurable y → Measurable Y → (∀ᵐ u ∂μ, y u = ∑ j, b j * Y u j) →
      matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
        let u := (Program.observe P v c (k := K) n W i).1
        y u ≠ ∑ j, b j * Y u j} ≤ A / (minDim n.1 : ℝ≥0∞) ^ s)

/-- The a.e. null space of an arbitrary Borel vector test, without a growth condition. -/
def AEKer {k d : ℕ} (μ : Measure (Row k)) (Y : Row k → Row d) : Set (Row d) :=
  {b | ∀ᵐ u ∂μ, ∑ j, b j * Y u j = 0}

/-- The empirical Gram on a specified output class. -/
def gram {k d : ℕ} (Y : Row k × Row L → Row d) (n : PosProfile C) (W : Draw M n) :
    Matrix (Fin d) (Fin d) ℝ := Matrix.of fun a b =>
  winAvg (n.1 c) fun i => Y (Program.observe P v c n W i) a * Y (Program.observe P v c n W i) b

/-- Kernel and rank stability for Borel vector tests; the kernel dimension fixes the rank. -/
def GramStable (K : ℕ) (F : Filter (PosProfile C)) (μ : Measure (Row K)) : Prop :=
  ∀ (d : ℕ) (Y : Row K → Row d), Measurable Y →
    ∃ N : Submodule ℝ (Row d), (N : Set (Row d)) = AEKer μ Y ∧ Rate F (fun n =>
      matsLaw M (Width n) {W |
        matrixKer (gram P v c (Y ∘ Prod.fst) n W) ≠ N ∨
        (gram P v c (Y ∘ Prod.fst) n W).rank ≠ d - Module.finrank ℝ N})

/-- Agreement of retained sets, zero pivots, and the zero-step regressions across population references. -/
def Rigid {α : Type*} (G : Set α) (p : α → Scales) (K : ℕ) : Prop :=
  ∀ a ∈ G, ∀ b ∈ G,
    (∀ k ≤ K, SameNull (P.pop (p a) k).law (P.pop (p b) k).law ∧
      ∀ c, SameNull (P.classLaw (p a) k c) (P.classLaw (p b) k c)) ∧
    ∀ k < K, (∀ w, P.keep (p a) k w = P.keep (p b) k w) ∧
      (P.pivot (p a) k = 0 ↔ P.pivot (p b) k = 0) ∧
      (P.pivot (p a) k = 0 → P.coef (p a) k = P.coef (p b) k)

/-- Uniform relation stability transfers the indicator of the exceptional Borel set. -/
lemma relations_from_zero {F : Filter (PosProfile C)} {μ : Measure (Row K)}
    (hz : ZeroStable P v c K F μ) : RelationsStable P v c K F μ := by
  intro s
  obtain ⟨A,hA,hr⟩ := hz s
  refine ⟨A,hA,hr.mono ?_⟩
  intro n hn d y Y b hy hY he
  have hsum : Measurable (fun u : Row K => ∑ j, b j * Y u j) :=
    Finset.measurable_sum _ (fun j _ => measurable_const.mul ((measurable_pi_apply j).comp hY))
  exact hn {u | y u ≠ ∑ j, b j * Y u j} ((measurableSet_eq_fun hy hsum).compl) (ae_iff.1 he)

/-- The almost-sure annihilators form a linear subspace even without integrability of the test. -/
def aeKerSubmodule {k d : ℕ} (μ : Measure (Row k)) (Y : Row k → Row d) : Submodule ℝ (Row d) where
  carrier := AEKer μ Y
  zero_mem' := ae_of_all _ fun u => by simp
  add_mem' := by
    intro a b ha hb
    change (∀ᵐ u ∂μ, ∑ j, (a + b) j * Y u j = 0)
    change ∀ᵐ u ∂μ, ∑ j, a j * Y u j = 0 at ha
    change ∀ᵐ u ∂μ, ∑ j, b j * Y u j = 0 at hb
    filter_upwards [ha, hb] with u hu hv
    simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib, hu, hv, add_zero]
  smul_mem' := by
    intro t a ha
    change (∀ᵐ u ∂μ, ∑ j, (t • a) j * Y u j = 0)
    change ∀ᵐ u ∂μ, ∑ j, a j * Y u j = 0 at ha
    filter_upwards [ha] with u hu
    simp only [Pi.smul_apply, smul_eq_mul, mul_assoc, ← Finset.mul_sum, hu, mul_zero]

/-- Bounded truncation preserves the population null space for a sufficiently large truncation level. -/
lemma gram_truncation {k d : ℕ} (μ : Measure (Row k)) (Y : Row k → Row d) (_hy : Measurable Y) :
    ∃ A : ℕ, AEKer μ (fun u => if ‖Y u‖ ≤ A then Y u else 0) = AEKer μ Y := by
  classical
  let trunc (m : ℕ) (u : Row k) := if ‖Y u‖ ≤ (m : ℝ) then Y u else 0
  let N (m : ℕ) := aeKerSubmodule μ (trunc m)
  have hanti : Antitone N := by
    intro a b hab v hv
    change ∀ᵐ u ∂μ, ∑ j, v j * trunc a u j = 0
    change ∀ᵐ u ∂μ, ∑ j, v j * trunc b u j = 0 at hv
    filter_upwards [hv] with u hu
    by_cases h : ‖Y u‖ ≤ (a : ℝ)
    · have h' : ‖Y u‖ ≤ (b : ℝ) := h.trans (by exact_mod_cast hab)
      simpa only [trunc, if_pos h, if_pos h'] using hu
    · simp [trunc, h]
  have hd : ∃ r : ℕ, ∃ a : ℕ, Module.finrank ℝ (N a) = r := ⟨_, 0, rfl⟩
  obtain ⟨a, ha⟩ := Nat.find_spec hd
  have hfix (b : ℕ) (hb : a ≤ b) : N b = N a := by
    apply Submodule.eq_of_le_of_finrank_le (hanti hb)
    rw [ha]
    exact Nat.find_min' hd ⟨b,rfl⟩
  refine ⟨a, Set.ext fun v => ?_⟩
  constructor
  · intro hv
    have hh (m : ℕ) : v ∈ N (max m a) := by
      rw [hfix _ (le_max_right _ _)]
      exact hv
    change ∀ᵐ u ∂μ, ∑ j, v j * Y u j = 0
    have hall : ∀ᵐ u ∂μ, ∀ m : ℕ, ∑ j, v j * trunc (max m a) u j = 0 :=
      ae_all_iff.2 hh
    filter_upwards [hall] with u hu
    obtain ⟨m, hm⟩ := exists_nat_ge ‖Y u‖
    have hm' : ‖Y u‖ ≤ (max m a : ℕ) := hm.trans (by exact_mod_cast le_max_left m a)
    have h : ∑ j, v j * trunc (max m a) u j = 0 := hu m
    simpa only [trunc, if_pos hm'] using h
  · intro hv
    change ∀ᵐ u ∂μ, ∑ j, v j * Y u j = 0 at hv
    change ∀ᵐ u ∂μ, ∑ j, v j * trunc a u j = 0
    filter_upwards [hv] with u hu
    by_cases h : ‖Y u‖ ≤ (a : ℝ)
    · simpa [trunc, h] using hu
    · simp [trunc, h]

end TensorEngine.BorelFeedback.VarDim
