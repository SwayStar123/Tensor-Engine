/- Soundness of the Dobrushin floor (`Core/Dobrushin.lean`): an accepted table of entry lower bounds L s (scale s ≥ 0)
   bounds δ(P) by 1 - c s, so a chain of such kernels is a `gap` factor of `Core/Memory.lean` and its oscillation
   response is at most the decided scale (`chain_memory`); an accepted exp check bounds the executed Sinkhorn's δ
   uniformly in its iteration count (`sinkhorn_floor`). -/
import TensorEngine.Core.Dobrushin
import TensorEngine.Proofs.Core.Elementary
import TensorEngine.Proofs.Core.Memory
import TensorEngine.Proofs.Dobrushin
import TensorEngine.OpsReal
import TensorEngine.Proofs.StreamMix

namespace TensorEngine.Core.Dobrushin

open TensorEngine.Chain TensorEngine.Rules TensorEngine.Rules.Exp

theorem checkExp_sound {d w c : Rat} (ok : checkExp d w c = true) :
    0 < (d : ℝ) ∧ 0 < (c : ℝ) ∧ (d : ℝ) * Real.exp w * c ≤ 1 := by
  simp only [checkExp, Bool.and_eq_true, decide_eq_true_eq] at ok
  have he : ((d * c : Rat) : ℝ) < Real.exp (-w) := by
    simpa using Interval.Ival.loGt_sound ok.2 (Interval.Ival.mem_exp (Interval.Ival.mem_rat (-w)))
  refine ⟨by exact_mod_cast ok.1.1, by exact_mod_cast ok.1.2, ?_⟩
  rw [Rat.cast_mul, Real.exp_neg] at he
  have hx := Real.exp_pos (w : ℝ)
  calc (d : ℝ) * Real.exp w * c = (d * c) * Real.exp w := by ring
    _ ≤ (Real.exp w)⁻¹ * Real.exp w := mul_le_mul_of_nonneg_right he.le hx.le
    _ = 1 := inv_mul_cancel₀ hx.ne'

private theorem le_fold_iff (x : ℝ) (l : List Rat) (a : Rat) :
    x ≤ ((l.foldl min a : Rat) : ℝ) ↔ x ≤ a ∧ ∀ y ∈ l, x ≤ (y : ℝ) := by
  induction l generalizing a with
  | nil => simp
  | cons y l ih => simp [ih, Rat.cast_min, and_assoc]

variable {m n : ℕ} {L : Fin m → Fin n → Rat}

theorem le_overlapFloor_iff {x : ℝ} :
    x ≤ overlapFloor L ↔ x ≤ 1 ∧ ∀ i k, x ≤ ∑ j, min (L i j : ℝ) (L k j) := by
  have he (i k : Fin m) : ((Ops.sumFin n fun j => min (L i j) (L k j) : Rat) : ℝ) = ∑ j, min (L i j : ℝ) (L k j) := by
    simp [Ops.sumFin_eq_sum, Rat.cast_sum, Rat.cast_min]
  rw [overlapFloor, le_fold_iff, Rat.cast_one]
  refine and_congr_right fun _ => ⟨fun h i k => he i k ▸ h _ (List.mem_flatMap.mpr ⟨i, List.mem_finRange _,
    List.mem_map.mpr ⟨k, List.mem_finRange _, rfl⟩⟩), fun h y hy => ?_⟩
  obtain ⟨i, -, hmem⟩ := List.mem_flatMap.mp hy
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hmem
  exact (he i k).symm ▸ h i k

/-- An accepted table whose scaled entries L s lower-bound P's gives δ(P) ≤ 1 - c s. -/
theorem check_sound [NeZero m] {P : Fin m → Fin n → ℝ} {c : Rat} {s : ℝ} (ok : check L c = true) (hs : 0 ≤ s)
    (hP : ∀ i, ∑ j, P i j = 1) (hL : ∀ i j, (L i j : ℝ) * s ≤ P i j) : 0 < (c : ℝ) ∧ delta P ≤ 1 - c * s := by
  simp only [check, decide_eq_true_eq] at ok
  have hcf := (le_overlapFloor_iff.mp (Rat.cast_le.mpr ok.2)).2
  refine ⟨by exact_mod_cast ok.1, (delta_le_overlap_iff hP).mpr fun i k => ?_⟩
  refine (mul_le_mul_of_nonneg_right (hcf i k) hs).trans ?_
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun j _ => le_min ((mul_le_mul_of_nonneg_right (min_le_left _ _) hs).trans (hL i j))
    ((mul_le_mul_of_nonneg_right (min_le_right _ _) hs).trans (hL k j))

private theorem charges_nonneg [NeZero n] (x : Fin n → ℝ) (w : ℕ → Fin n → ℝ) (t : ℕ) : 0 ≤ charges x w t := by
  unfold charges
  split <;> exact osc_nonneg _

/-- **The certified stochastic chain.** Kernels P_t with rows summing to 1 whose entries are at least lo_t λ^g for
    tables lo_t the core accepts at one c, writes of oscillation at most B over T + 1 ≤ C λ^count positions, and the
    memory decider's scale for a `gap g`: the state's oscillation is at most B (C + c + 1/c) λ^M. -/
theorem chain_memory [NeZero n] {A : Finset String} {r : String → ℝ} {count g : Exp} {scale : Scale}
    {lam B C : ℝ} {c : Rat} {T : ℕ} {P : ℕ → Fin n → Fin n → ℝ} {lo : ℕ → Fin n → Fin n → Rat} {S w : ℕ → Fin n → ℝ}
    (hm : Memory.memory count [.gap g] = .ok scale) (hlam : 1 ≤ lam) (ok : ∀ t, check (lo t) c = true)
    (hP : ∀ t i, ∑ j, P t i j = 1) (hL : ∀ t i j, (lo t i j : ℝ) * lam ^ val A r g ≤ P t i j)
    (hS : ∀ t, S (t + 1) = act (P t) (S t) + w t) (ha : ∀ t, charges (S 0) w t ≤ B) (hC : 0 ≤ C)
    (hT : (T : ℝ) + 1 ≤ C * lam ^ val A r count) :
    osc (S T) ≤ B * (C + ((c : ℝ) + 1 / c)) * lam ^ Scale.sval A r scale := by
  have hgap (t : ℕ) := check_sound (ok t) (Real.rpow_pos_of_pos (by linarith) _).le (hP t) (hL t)
  have h := Memory.memory_sound (A := A) (r := r) (xs := [(fun t => delta (P t), (c : ℝ), Memory.Factor.gap g)])
    (ρ := fun t => delta (P t)) (a := charges (S 0) w) hm hlam
    (fun x hx => by
      obtain rfl := List.mem_singleton.mp hx
      exact ⟨(hgap 0).1, fun t => ⟨delta_nonneg _, (hgap t).2⟩⟩)
    (fun t => ⟨delta_nonneg _, by simp⟩) (fun t => ⟨charges_nonneg _ _ _, ha t⟩) hC hT
  exact (stochastic_chain hP hS T).trans (by simpa using h)

/-- An accepted `checkExp 4 (8 H) c` certifies the executed Sinkhorn's floor: at ε = 0, logits |Z| ≤ H, its kernel in
    action order (columns, `Ops.hyperUpdate`'s) has δ ≤ 1 - c, for every iteration count. -/
theorem sinkhorn_floor [NeZero n] {K : ℕ} {H c : Rat} {Z : Fin n → Fin n → ℝ} (ok : checkExp 4 (8 * H) c = true)
    (hZ : ∀ i j, |Z i j| ≤ H) : delta (fun i j => Ops.sinkhorn K 0 Z j i) ≤ 1 - c := by
  obtain ⟨-, hc, hb⟩ := checkExp_sound ok
  have hn : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne n)
  have he := Real.exp_pos (8 * (H : ℝ))
  refine delta_le_of_entry (fun i => (sinkhorn_exec_defect 0 le_rfl K Z).2.2 rfl i) fun i j => ?_
  refine le_trans ?_ (sinkhorn_entries_uniform K 0 H Z (Nat.pos_of_ne_zero (NeZero.ne n)) hZ le_rfl
    (by simp) j i).1
  rw [Fintype.card_fin, div_le_div_iff₀ hn (by positivity)]
  push_cast at hb
  nlinarith

/-- Witnesses: a uniform 2×2 table of 1/4 certifies the floor 1/2, and 1/8 < 1 / (4 e^(1/2)). -/
example : check (fun _ _ : Fin 2 => (1 / 4 : Rat)) (1 / 2) = true := by decide +kernel

example : checkExp 4 (1 / 2) (1 / 8) = true := by decide +kernel

end TensorEngine.Core.Dobrushin
