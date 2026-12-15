/- P449d2 CE 7.7 (Example Y): a self-cancelling return keeps the Dyck region while its own Stein ratio diverges. -/
import TensorEngine.Proofs.DyckTracking.Regression

open Finset Filter Real
open scoped Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

/-- A forward bridge A, B (classes 0 → 1 → 0) then its backward return Bᵀ, Aᵀ, each reading its predecessor. -/
def exampleY : Program (Fin 2) 2 0 where
  mat k := if k = 0 ∨ k = 3 then 0 else 1
  tr k := decide (k = 2 ∨ k = 3)
  source m := if m = 0 then 0 else 1
  target m := if m = 0 then 1 else 0
  time := Fin.elim0
  ordered := fun i => Fin.elim0 i
  scalar := fun i => Fin.elim0 i
  φ := fun k x => if k = 0 then 1 else eg x.1 (k-1)
  momentClass := Fin.elim0

def exampleYUsage : Usage (Fin 2) 2 0 where
  skeleton := exampleY
  reads k := if k ∈ Icc (1 : ℕ) 3 then {k-1} else ∅
  causal := by
    intro k j hj
    by_cases hk : k ∈ Icc (1 : ℕ) 3
    · have he : j = k - 1 := by simpa [hk] using hj
      subst j
      obtain ⟨hlo, hhi⟩ := mem_Icc.1 hk
      interval_cases k <;> exact ⟨by decide, rfl⟩
    · simp [hk] at hj

/-- The second class grows quadratically, the first linearly. -/
def wideProfile (j : ℕ) : PosProfile (Fin 2) := wideClass 1 j

private lemma edge_ratio (j : ℕ) (a b : Fin 2) (ha : ((wideProfile j).1 a : ℝ) = ((j : ℝ)+1)^2)
    (hb : ((wideProfile j).1 b : ℝ) = (j : ℝ)+1) :
    √(((wideProfile j).1 a : ℝ) / (wideProfile j).1 b) = √((j : ℝ)+1) := by
  rw [ha, hb, show ((j : ℝ)+1)^2 / ((j : ℝ)+1) = (j : ℝ)+1 by field_simp]

private lemma wide_one (j : ℕ) : ((wideProfile j).1 1 : ℝ) = ((j : ℝ)+1)^2 := by
  simp [wideProfile, wideClass]

private lemma wide_zero (j : ℕ) : ((wideProfile j).1 0 : ℝ) = (j : ℝ)+1 := by
  simp [wideProfile, wideClass]

private lemma edge_three (j : ℕ) : exampleYUsage.edgeRatio 3 (wideProfile j) = √((j : ℝ)+1) :=
  edge_ratio j 1 0 (wide_one j) (wide_zero j)

private lemma edge_two (j : ℕ) : exampleYUsage.edgeRatio 2 (wideProfile j) = (√((j : ℝ)+1))⁻¹ := by
  change √(((wideProfile j).1 0 : ℝ) / (wideProfile j).1 1) = _
  rw [wide_one, wide_zero, ← Real.sqrt_inv]
  congr 1
  field_simp

private lemma reads_eq {k : ℕ} (hk1 : 1 ≤ k) (hk3 : k ≤ 3) : exampleYUsage.reads k = {k-1} :=
  if_pos (mem_Icc.2 ⟨hk1, hk3⟩)

private lemma reads_out {k : ℕ} (h : ¬ (1 ≤ k ∧ k ≤ 3)) : exampleYUsage.reads k = ∅ :=
  if_neg (by simpa [mem_Icc] using h)

private lemma gate_zero (u : Row 0) : exampleYUsage.skeleton.gate 0 u 0 = 1 := rfl

private lemma gate_pos {k : ℕ} (hk1 : 1 ≤ k) (hk3 : k ≤ 3) (u : Row k) :
    exampleYUsage.skeleton.gate k u 0 = eg u (k-1) := by
  have hc : exampleYUsage.skeleton.outputClass (k-1) = exampleYUsage.skeleton.inputClass k := by
    interval_cases k <;> rfl
  have h1 : k - 1 < k := by omega
  change (if k = 0 then 1 else eg (exampleYUsage.skeleton.mask (exampleYUsage.skeleton.inputClass k) u) (k-1)) = _
  rw [if_neg (by omega)]
  simp [eg, h1, BorelFeedback.VarDim.Program.mask, hc]

private lemma example_y_admissible : Admissible exampleYUsage 4 fun _ => 1 := by
  refine Admissible.of_moment_free ?_  ⟨fun k hk => ?_, fun k hk => ?_⟩ fun k hk u v huv => ?_
  · intro a ha b hb hab
    simp only [Set.mem_Iio] at ha hb
    interval_cases a <;> interval_cases b <;> first | rfl | exact absurd hab (by decide)
  · rcases Nat.eq_zero_or_pos k with rfl | hk1
    · simp only [gate_zero]
      exact measurable_const
    · simp only [gate_pos hk1 (by omega)]
      exact measurable_eg _ _
  · rcases Nat.eq_zero_or_pos k with rfl | hk1
    · simp only [gate_zero]
      exact PolyBounded.const _
    · simp only [gate_pos hk1 (by omega)]
      exact polyBounded_eg _
  · change exampleYUsage.skeleton.gate k u 0 = exampleYUsage.skeleton.gate k v 0
    rcases Nat.eq_zero_or_pos k with rfl | hk1
    · rw [gate_zero, gate_zero]
    · have hk3 : k ≤ 3 := by omega
      have h1 : k - 1 < k := by omega
      have hk' : k ∈ Icc (1 : ℕ) 3 := mem_Icc.2 ⟨hk1, hk3⟩
      have := huv ⟨k-1, h1⟩ (by rw [reads_eq hk1 hk3, mem_singleton])
      rw [gate_pos hk1 hk3, gate_pos hk1 hk3]
      simpa [eg, h1] using this

private lemma derivation_right {k r : ℕ} (D : Derivation exampleYUsage k r) :
    (D.right = [] ∧ r + 1 = k) ∨ (D.right = [2] ∧ k = 3 ∧ r = 0) := by
  induction D with
  | @leaf k r h =>
    left
    refine ⟨rfl, ?_⟩
    by_cases hk : 1 ≤ k ∧ k ≤ 3
    · rw [reads_eq hk.1 hk.2, mem_singleton] at h
      omega
    · rw [reads_out hk] at h
      simp at h
  | @node k r s t hs ho D₁ D₂ ih₁ ih₂ =>
    right
    have hsk : s = k - 1 ∧ 1 ≤ k ∧ k ≤ 3 := by
      by_cases hk : 1 ≤ k ∧ k ≤ 3
      · rw [reads_eq hk.1 hk.2, mem_singleton] at hs
        exact ⟨hs, hk⟩
      · rw [reads_out hk] at hs
        simp at hs
    obtain ⟨hlo, hhi⟩ := hsk.2
    obtain ⟨hs2, ht1⟩ : s = 2 ∧ t = 1 := by
      have hts := ho.1
      have hne : s ≠ 1 := by
        rintro rfl
        obtain rfl : t = 0 := by omega
        exact absurd ho.2 (by decide)
      obtain rfl : s = 2 := by omega
      rcases (by omega : t = 0 ∨ t = 1) with rfl | h
      · exact absurd ho.2 (by decide)
      · exact ⟨rfl, h⟩
    subst hs2 ht1
    have h₁ : D₁.right = [] := by
      rcases ih₁ with h | ⟨_, h, _⟩
      exacts [h.1, absurd h (by omega)]
    obtain ⟨h₂, hr⟩ : D₂.right = [] ∧ r = 0 := by
      rcases ih₂ with h | ⟨_, h, _⟩
      exacts [⟨h.1, by omega⟩, absurd h (by omega)]
    exact ⟨by simp [Derivation.right, h₁, h₂], by omega, hr⟩

private lemma edge_two_mul_three (j : ℕ) :
    exampleYUsage.edgeRatio 2 (wideProfile j) * exampleYUsage.edgeRatio 3 (wideProfile j) = 1 := by
  have h : √((j : ℝ)+1) ≠ 0 := (sqrt_pos.2 (by positivity)).ne'
  rw [edge_two, edge_three, inv_mul_cancel₀ h]

private lemma wide_mem (j : ℕ) : wideProfile j ∈ DyckRegion exampleYUsage 4 1 := by
  intro k hk t T
  obtain ⟨hopp, D⟩ := T
  rcases derivation_right D with ⟨hD, hr⟩ | ⟨hD, rfl, rfl⟩
  · subst hr
    have ht : t < 3 := by omega
    interval_cases t
    · exact absurd hopp.2 (by decide)
    · have h2 : exampleYUsage.edgeRatio 2 (wideProfile j) ≤ 1 := by
        rw [edge_two]
        exact inv_le_one_of_one_le₀ (one_le_sqrt.2 (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]))
      unfold Refocusing.monomial Refocusing.right
      rw [hD]
      simp only [List.nil_append, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
      exact_mod_cast h2
    · exact absurd hopp.2 (by decide)
  · unfold Refocusing.monomial Refocusing.right
    rw [hD]
    simp only [List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
      mul_one]
    exact_mod_cast (edge_two_mul_three j).le

private lemma monomial_return (j : ℕ) (T : Refocusing exampleYUsage 3 0) :
    T.monomial exampleYUsage (wideProfile j) = 1 := by
  obtain ⟨-, D⟩ := T
  rcases derivation_right D with ⟨-, hr⟩ | ⟨hD, -, -⟩
  · omega
  · unfold Refocusing.monomial Refocusing.right
    rw [hD]
    simp only [List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
      mul_one]
    exact edge_two_mul_three j

theorem example_y_witness :
    Admissible exampleYUsage 4 (fun _ => 1) ∧ Nonempty (Refocusing exampleYUsage 3 0) ∧
    (∀ j, wideProfile j ∈ DyckRegion exampleYUsage 4 1) ∧
    (∀ j (T : Refocusing exampleYUsage 3 0), T.monomial exampleYUsage (wideProfile j) = 1) ∧
    Tendsto (fun j => exampleYUsage.edgeRatio 3 (wideProfile j)) atTop atTop := by
  refine ⟨example_y_admissible, ⟨⟨⟨by decide, rfl⟩, .node (s := 2) (t := 1) (Finset.mem_singleton_self _)
    ⟨by decide, rfl⟩ (.leaf (Finset.mem_singleton_self _)) (.leaf (Finset.mem_singleton_self _))⟩⟩,
    wide_mem, monomial_return, ?_⟩
  exact (Real.tendsto_sqrt_atTop.comp (tendsto_atTop_add_const_right _ 1
    tendsto_natCast_atTop_atTop)).congr fun j => (edge_three j).symm

end TensorEngine.DyckTracking
