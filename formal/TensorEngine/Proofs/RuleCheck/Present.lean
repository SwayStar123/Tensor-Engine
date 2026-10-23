/- Generic tools for the remaining per-op theorems: `rules._present` with optional inputs read through `OptScale`
   (an absent change is a zero quantity), and the algebra of `UpperSum` (shift by a factor, append, single term). -/
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.ForwardBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem upperSum_nonneg_sum (N : ℝ) (hN : 1 ≤ N) (ts : List Exp) :
    0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum :=
  List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg (by linarith) _

theorem upperSum_nonneg_const {q : ℝ → ℝ} {ts : List Exp} (h : UpperSum A r q ts) :
    ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := by
  obtain ⟨C, hC⟩ := h
  exact ⟨max C 0, le_max_right _ _, fun N hN => (hC N hN).trans
    (mul_le_mul_of_nonneg_right (le_max_left _ _) (upperSum_nonneg_sum N hN ts))⟩

theorem upperSum_single {q : ℝ → ℝ} {e : Exp} (h : Upper A r q e) : UpperSum A r q [e] := by
  obtain ⟨C, hC⟩ := h
  exact ⟨C, fun N hN => by simpa using hC N hN⟩

theorem upperSum_nil {q : ℝ → ℝ} (h : ∀ N : ℝ, 1 ≤ N → q N ≤ 0) : UpperSum A r q [] :=
  ⟨0, fun N hN => by simpa using h N hN⟩

/-- A bound by a constant times another quantity carries its `UpperSum`. -/
theorem upperSum_of_le {q q' : ℝ → ℝ} {ts : List Exp} (h : UpperSum A r q' ts) (K : ℝ)
    (hq : ∀ N : ℝ, 1 ≤ N → q N ≤ K * q' N) (h0 : Nonneg q') : UpperSum A r q ts := by
  obtain ⟨C, hC0, hC⟩ := upperSum_nonneg_const h
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  calc q N ≤ K * q' N := hq N hN
    _ ≤ max K 0 * q' N := mul_le_mul_of_nonneg_right (le_max_left _ _) (h0 N hN)
    _ ≤ max K 0 * (C * (ts.map fun t => N ^ (2 * val A r t)).sum) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
    _ = _ := by ring

/-- From a sum of terms to any exponent above all of them. -/
theorem upper_of_upperSum_le (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} {m : Exp}
    (h : UpperSum A r q ts) (hle : ∀ t ∈ ts, ∀ x, get t x ≤ get m x) : Upper A r q m := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0 * ts.length, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hle' : (ts.map fun t => N ^ (2 * val A r t)).sum ≤ ts.length * N ^ (2 * val A r m) := by
    have : ∀ x ∈ ts.map (fun t => N ^ (2 * val A r t)), x ≤ N ^ (2 * val A r m) := by
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      exact Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_mono A r hr (hle t ht)])
    simpa using List.sum_le_length_nsmul _ _ this
  have hsum0 : 0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN0.le _
  calc q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := hC N hN
    _ ≤ max C 0 * (ts.map fun t => N ^ (2 * val A r t)).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hsum0
    _ ≤ max C 0 * (ts.length * N ^ (2 * val A r m)) := mul_le_mul_of_nonneg_left hle' (le_max_right _ _)
    _ = max C 0 * ts.length * N ^ (2 * val A r m) := by ring

/-- Multiplying by a quantity of scale e shifts every term by e. -/
theorem upperSum_map_add {q q1 q2 : ℝ → ℝ} {ts : List Exp} {e : Exp} (h1 : UpperSum A r q1 ts)
    (h2 : Upper A r q2 e) (h01 : Nonneg q1) (h02 : Nonneg q2) (K : ℝ)
    (hq : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (q2 N * q1 N)) : UpperSum A r q (ts.map (·.add e)) := by
  obtain ⟨C1, hC10, hC1⟩ := upperSum_nonneg_const h1
  obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const h2
  refine ⟨max K 0 * (C2 * C1), fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hS := upperSum_nonneg_sum (A := A) (r := r) N hN ts
  have hshift : ((ts.map (·.add e)).map fun t => N ^ (2 * val A r t)).sum
      = N ^ (2 * val A r e) * (ts.map fun t => N ^ (2 * val A r t)).sum := by
    rw [List.map_map, ← List.sum_map_mul_left]
    congr 1
    apply List.map_congr_left
    intro t _
    simp only [Function.comp, val_add]
    rw [mul_add, Real.rpow_add hN0, mul_comm]
  rw [hshift]
  calc q N ≤ K * (q2 N * q1 N) := hq N hN
    _ ≤ max K 0 * (q2 N * q1 N) :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) (mul_nonneg (h02 N hN) (h01 N hN))
    _ ≤ max K 0 * ((C2 * N ^ (2 * val A r e)) * (C1 * (ts.map fun t => N ^ (2 * val A r t)).sum)) := by
        apply mul_le_mul_of_nonneg_left _ (le_max_right _ _)
        exact mul_le_mul (hC2 N hN) (hC1 N hN) (h01 N hN) (mul_nonneg hC20 (Real.rpow_nonneg hN0.le _))
    _ = _ := by ring

theorem OptScale.upper {q : ℝ → ℝ} {o : Option Exp} {v : Exp} (h : OptScale A r q o) (ho : o = some v) :
    Upper A r q v := by subst ho; exact h

theorem OptScale.zero {q : ℝ → ℝ} {o : Option Exp} (h : OptScale A r q o) (ho : o = none) :
    ∀ N : ℝ, 1 ≤ N → q N = 0 := by subst ho; exact h

/-- `rules._present` with optional inputs: every input's quantity has its optional scale (an absent one is zero),
    every coefficient is positive and names one of the inputs. Then the quantity, bounded by the claim's sum, has the
    scale of the present terms. -/
theorem present_sound_opt (c : Claim) (inputs : List (String × Option Exp)) (ts : List Exp) (s s' : Effects)
    (h : (c.present inputs).run s = .ok (ts, s')) (Q : String → ℝ → ℝ)
    (hQ : ∀ n (N : ℝ), 1 ≤ N → 0 ≤ Q n N) (hin : ∀ p ∈ inputs, OptScale A r (Q p.1) p.2)
    (hterms : ∀ t ∈ c.terms, ∀ p ∈ t, 0 < p.2 ∧ p.1 ∈ inputs.map Prod.fst) (q : ℝ → ℝ)
    (hq : ∃ K, ∀ N : ℝ, 1 ≤ N → q N ≤ K * claimSum c Q N) : UpperSum A r q ts := by
  refine present_sound c inputs ts s s' h Q (fun _ _ p _ => hQ p.1) ?_ ?_ q hq
  · intro t ht
    exact scaled_of_inputs Q inputs t (fun p hp => (hterms t ht p hp).1.le)
      (fun n v hnv => (hin _ hnv).upper rfl)
  · intro t ht hd N hN
    obtain ⟨p, hp, hnot⟩ : ∃ p ∈ t, ¬ ((inputs.filterMap fun (n, v) => v.map fun x => (n, x)).any
        (·.1 == p.1)) = true := by
      simpa [List.all_eq_false] using hd
    obtain ⟨hpos, hname⟩ := hterms t ht p hp
    obtain ⟨⟨n, o⟩, hmem, hn⟩ := List.mem_map.mp hname
    simp only at hn
    subst hn
    cases o with
    | some v =>
      exact absurd (List.any_eq_true.mpr ⟨(p.1, v), List.mem_filterMap.mpr ⟨(p.1, some v), hmem, rfl⟩, by simp⟩) hnot
    | none =>
      exact termProd_eq_zero Q N t p hp hpos ((hin _ hmem).zero rfl N hN)

end TensorEngine.Rules
