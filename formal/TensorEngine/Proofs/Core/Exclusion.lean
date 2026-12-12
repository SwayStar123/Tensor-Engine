/- The rule domain over real rates. A rational witness is returned in generator
   coordinates; the dual certificates exclude even irrational rays. -/
import TensorEngine.Core.Exclusion
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Exclusion

open TensorEngine.Rules

/-- Union over groups, intersection of strict rational halfspaces within each. -/
def Excluded (s : Scale) (r : String → ℝ) : Prop :=
  ∃ g ∈ s, ∀ m ∈ g, 0 < Exp.val m.axes.toFinset r m

noncomputable def image (c : Cone) (x : String → ℝ) (a : String) : ℝ :=
  ∑ i ∈ (keys c).toFinset, ((gen c i).get a : ℝ) * x i

def Admitted (s : Scale) (c : Cone) : Prop :=
  ∀ x : String → ℝ, (∀ i, 0 ≤ x i) → ¬ Excluded s (image c x)

noncomputable def rates (w : Ray) (a : String) : ℝ := w.get a

/-- Includes build ratios: the external sign oracle need only preserve strict positivity. -/
theorem hits_iff {s : Scale} {r : String → ℝ} {f : Exp → Rat}
    (hf : ∀ m, 0 < f m ↔ 0 < Exp.val m.axes.toFinset r m) :
    hits (s.map (·.map f)) = true ↔ Excluded s r := by
  simp [hits, List.any_eq_true, List.all_eq_true, hf, Excluded]

private theorem cast_dot (w : Ray) (m : Exp) :
    (dot w m : ℝ) = Exp.val m.axes.toFinset (rates w) m := by
  apply Scale.cast_dotOn (Scale.nodup_sortAxes _)
  · exact fun a ha => List.mem_toFinset.mpr ((Exp.mem_sortAxes _ _).mp ha)
  · exact fun a => (Exp.mem_sortAxes _ _).mpr

theorem point_iff (s : Scale) (w : Ray) :
    point s w = true ↔ Excluded s (rates w) := by
  apply hits_iff
  intro m
  rw [← cast_dot]
  exact_mod_cast Iff.rfl

/-- Evaluation commutes with projection, including cancellation on the boundary. -/
theorem pull_val (c : Cone) (m : Exp) (x : String → ℝ) :
    Exp.val (keys c).toFinset x (pull c m) = Exp.val m.axes.toFinset (image c x) m := by
  unfold Exp.val image
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm (s := m.axes.toFinset)]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [pull, Exp.get_build, ite_eq_left (List.mem_toFinset.mp hi), cast_dot, Exp.val, Finset.sum_mul]
  simp only [rates, mul_assoc]

theorem misses {s : Scale} {c : Cone} (h : intersect s c = .ok none) : Admitted s c := by
  have hn : Scale.firstSome (fun g => Scale.search [] [] (g.map (pull c))) s = .ok none := by
    unfold intersect at h
    split at h
    · split at h <;> cases h
    · assumption
  rintro x hx ⟨g, hg, hp⟩
  apply Scale.search_none (A := (keys c).toFinset) (Scale.firstSome_none hn g hg) hx
  refine ⟨?_, by simp⟩
  intro row hrow
  obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hrow
  rw [pull_val]
  exact hp m hm

theorem meets {s : Scale} {c : Cone} {w : Ray} (h : intersect s c = .ok (some w)) :
    (∀ i, 0 ≤ rates w i) ∧ Excluded s (image c (rates w)) := by
  unfold intersect at h
  cases hs : Scale.firstSome (fun g => Scale.search [] [] (g.map (pull c))) s with
  | error e => simp [hs] at h
  | ok o =>
    cases o with
    | none => simp [hs] at h
    | some v =>
      simp only [hs] at h
      split at h
      · rename_i ht
        cases h
        obtain ⟨hw, hh⟩ := Bool.and_eq_true_iff.mp ht
        constructor
        · intro i
          simp only [List.all_eq_true, decide_eq_true_eq] at hw
          unfold rates
          exact_mod_cast Scale.get_of_all (P := fun k => 0 ≤ k) le_rfl hw i
        · refine (hits_iff ?_).mp hh
          intro m
          rw [← pull_val, Scale.dotOn, ← List.sum_toFinset _ (Scale.nodup_sortAxes _)]
          have he : (Exp.sortAxes (keys c)).toFinset = (keys c).toFinset := by
            ext
            simp [Exp.mem_sortAxes]
          rw [he, Exp.val]
          simp [rates, ← Rat.cast_mul, ← Rat.cast_sum]
      · cases h

def OnFace (w : Ray) (face : List String) : Prop :=
  ∀ a, w.get a = 0 ∨ (0 < w.get a ∧ a ∈ face)

theorem covers_iff (w : Ray) (face : List String) : covers w face = true ↔ OnFace w face := by
  simp only [covers, List.all_eq_true, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq,
    decide_eq_true_eq, List.contains_iff_mem]
  constructor
  · intro h a
    by_cases ha : a ∈ w.axes
    · exact h a ha
    · exact Or.inl (Exp.get_eq_zero_of_not_mem _ _ ha)
  · exact fun h a _ => h a

theorem mixed_iff (w : Ray) (cs fs : List (List String)) :
    mixed w cs fs = true ↔ (∀ f ∈ fs, ¬ OnFace w f) ∧
      ∃ c ∈ cs, ∃ a ∈ c, w.get a ≠ 0 ∧ ∃ b ∈ c, a ≠ b ∧ w.get b ≠ 0 := by
  simp [mixed, List.any_eq_true, ← covers_iff, List.any_eq_false]

end TensorEngine.Core.Exclusion
