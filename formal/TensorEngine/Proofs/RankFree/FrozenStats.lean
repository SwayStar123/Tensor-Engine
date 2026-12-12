import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.Programs.Measurable.RankStability

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- A coordinate mask is a contraction for the sup norm. -/
lemma mask_norm_le {k : ℕ} (S : Set ℕ) (u : Row k) : ‖mask S u‖ ≤ ‖u‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2
  intro j
  unfold mask
  split_ifs
  · exact norm_le_pi_norm _ _
  · simp

lemma star_eq_of_lt {k l : ℕ} (hl : l < count L P.stage k) :
    P.star k l = match P.scalar l with
      | .inl f => ∫ u, f (read u (P.stage l), fun a : Fin l => P.star k a) ∂(P.law k)
      | .inr f => f (fun a : Fin l => P.star k a) := by
  conv_lhs => rw [Program.star, Program.scalars, ite_eq_left hl]
  rfl

lemma emp_eq_of_lt {n k l : ℕ} (G : Fin n → Row k) (hl : l < count L P.stage k) :
    P.emp G l = match P.scalar l with
      | .inl f => avg fun i => f (read (G i) (P.stage l), fun a : Fin l => P.emp G a)
      | .inr f => f (fun a : Fin l => P.emp G a) := by
  conv_lhs => rw [Program.emp, Program.scalars, ite_eq_left hl]
  rfl

lemma emp_rows_prefix {n a b l : ℕ} (hab : a ≤ b) (W : Draw M n)
    (hl : l < count L P.stage a) : P.emp (P.rows b n W) l = P.emp (P.rows a n W) l := by
  rw [P.emp_prefix hab _ hl]
  exact congrArg (fun G => P.emp G l) (GenX.gvarsT_restrictD P.mat P.tr P.input hab W)

lemma frozen_poly (S : Set ℕ) (h : P.Mixed S) (k : ℕ) :
    Measurable (P.frozen K k) ∧ Measurable.PolyBounded (P.frozen K k) := by
  by_cases hk : k < K
  · rw [P.frozen_gate_eq K k hk]
    obtain ⟨hm, ⟨ρ, hρ, A, hA, p₁, p₂, α, hα, hαlt, hg⟩, _⟩ := h.gate k hk
    have hαle : α ≤ 1 := by
      norm_num at hαlt
      exact hαlt.le
    refine ⟨hm.comp (measurable_id.prodMk measurable_const), 3 * A, max p₁ (p₂ + 1), fun u => ?_⟩
    let T := 1 + ‖u‖
    have hT : 1 ≤ T := le_add_of_nonneg_right (norm_nonneg u)
    have hS : 1 + ‖mask S u‖ ≤ T := add_le_add_right (mask_norm_le S u) _
    have hc (b : ℝ) (hb₀ : 0 ≤ b) (hb₁ : b ≤ 1) : (1 + ‖mask Sᶜ u‖) ^ b ≤ T := by
      refine (Real.rpow_le_rpow (by positivity) (add_le_add_right (mask_norm_le Sᶜ u) _) hb₀).trans ?_
      simpa only [Real.rpow_one] using Real.rpow_le_rpow_of_exponent_le hT hb₁
    have hp₁ : (1 + ‖mask S u‖) ^ p₁ ≤ T ^ p₁ := pow_le_pow_left₀ (by positivity) hS _
    have hp₂ : (1 + ‖mask S u‖) ^ p₂ ≤ T ^ p₂ := pow_le_pow_left₀ (by positivity) hS _
    have hα' := hc α hα hαle
    have h2 := hc (2 / 2) (by norm_num) (by norm_num)
    have hb₁ : T ^ p₁ ≤ T ^ max p₁ (p₂ + 1) := pow_le_pow_right₀ hT (le_max_left ..)
    have hb₂ : T ^ p₂ * T ≤ T ^ max p₁ (p₂ + 1) := by
      rw [← pow_succ]
      exact pow_le_pow_right₀ hT (le_max_right ..)
    have hb₃ : T ≤ T ^ max p₁ (p₂ + 1) := le_self_pow₀ hT (by omega)
    calc
      _ ≤ A * ((1 + ‖mask S u‖) ^ p₁ + (1 + ‖mask S u‖) ^ p₂ * (1 + ‖mask Sᶜ u‖) ^ α +
          (1 + ‖mask Sᶜ u‖) ^ (2 / (2 : ℝ))) :=
        hg u _ (by simpa using hρ.le)
      _ ≤ A * (T ^ p₁ + T ^ p₂ * T + T) := by
        apply mul_le_mul_of_nonneg_left _ hA
        exact add_le_add (add_le_add hp₁ (mul_le_mul hp₂ hα' (by positivity) (by positivity))) h2
      _ ≤ 3 * A * T ^ max p₁ (p₂ + 1) := by
        calc
          _ ≤ A * (3 * T ^ max p₁ (p₂ + 1)) :=
            mul_le_mul_of_nonneg_left (by linarith) hA
          _ = _ := by ring
  · rw [P.frozen_gate_outside K k (Nat.le_of_not_lt hk)]
    exact ⟨measurable_const, Measurable.PolyBounded.const _⟩

/-- The frozen master and zero-stability estimates needed by the good/bad row split. -/
structure Program.FrozenStats (k : ℕ) : Prop where
  moments : Measurable.PolyMoments (P.law k)
  average : ∀ f : Row k → ℝ, Measurable f → Measurable.PolyBounded f →
    Conv Rate.FastRate (fun n W => avg fun i => f (P.frozenRows k n W i)) (∫ u, f u ∂P.law k)
  nullRows : ∀ B : Set (Row k), MeasurableSet B → P.law k B = 0 →
    Rate.FastRate fun n => matsLaw M n {W | ∃ i, P.frozenRows k n W i ∈ B}

lemma frozen_stats {k : ℕ} (hk : k ≤ K)
    (hpoly : ∀ a, Measurable (P.frozen K a) ∧ Measurable.PolyBounded (P.frozen K a)) :
    P.FrozenStats k := by
  have hlaw := P.law_frozen_prefix hk
  have hm (a : ℕ) := (hpoly a).1
  have hp (a : ℕ) := (hpoly a).2
  refine ⟨?_, ?_, ?_⟩
  · rw [← hlaw]
    exact Measurable.polyMoments_limLaw hm hp k
  · intro f hf hfp ε hε
    simpa only [gvarsT_eq_rowX, hlaw, avg] using
      (Measurable.netsor_measurable_master_rate hm hp hf hfp hε :
        Rate.FastRate fun n => matsLaw M n {W | ε ≤
          |((∑ i, f (Programs.gvarsT P.mat P.tr 1 (P.frozen K) n k W i)) / n) -
            ∫ u, f u ∂(Measurable.limLaw P.mat P.tr 1 (P.frozen K) 1 k)|})
  · intro B _hB h0 s
    let f := B.indicator (fun _ : Row k => (1 : ℝ))
    have hIff (u : Row k) : f u ≠ 0 ↔ u ∈ B := by
      by_cases hu : u ∈ B <;> simp [f, hu]
    have hf : f =ᵐ[Measurable.limLaw P.mat P.tr 1 (P.frozen K) 1 k] 0 := by
      rw [hlaw]
      apply ae_iff.2
      change P.law k {u | f u ≠ 0} = 0
      rw [show {u | f u ≠ 0} = B from Set.ext hIff]
      exact h0
    obtain ⟨C, hC, h⟩ := Measurable.netsor_measurable_zero_stability
      (mat := P.mat) (tr := P.tr) (σ := 1) hm hp k s
    exact ⟨C, hC, fun n hn => by simpa only [gvarsT_eq_rowX, hIff] using h f hf n hn⟩

end TensorEngine.Programs.RankFree
