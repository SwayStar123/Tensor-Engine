/- The chain rule through the executed MLP: `grad_eq`, the loss gradient is `ℓ'(f)` times the backprop outer
   product `gradDir`. -/
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import TensorEngine.OpsReal
import TensorEngine.Soundness.Basic

noncomputable section

namespace TensorEngine.Soundness

namespace Setup

variable {k d n : ℕ} (S : Setup k d)

/-- The path θ + t · (unit vector at `e`). -/
private def path (θ : Par k d n → ℝ) (e : Par k d n) (t : ℝ) : Par k d n → ℝ := Function.update θ e (θ e + t)

private lemma path_zero (θ : Par k d n → ℝ) (e : Par k d n) : path θ e 0 = θ := by
  simp [path]

private lemma hasDerivAt_path (θ : Par k d n → ℝ) (e e' : Par k d n) :
    HasDerivAt (fun t => path θ e t e') (if e = e' then 1 else 0) 0 := by
  by_cases h : e' = e
  · subst h
    simpa [path] using (hasDerivAt_id (0 : ℝ)).const_add (θ e')
  · simpa [path, Function.update_of_ne h, Ne.symm h] using hasDerivAt_const (0 : ℝ) (θ e')

/-- The derivative of h_m along `e`. -/
private def dpre (θ : Par k d n → ℝ) (e : Par k d n) : ℕ → Fin n → ℝ
  | 0 => fun i => ∑ a, (if e = .inl (i, a) then 1 else 0) * S.x a
  | m + 1 => fun i =>
    if h : m < k - 1 then
      ∑ j, ((if e = .inr (.inl (⟨m, h⟩, i, j)) then 1 else 0) * S.φ (S.pre θ θ m j) +
        θ (.inr (.inl (⟨m, h⟩, i, j))) * (deriv S.φ (S.pre θ θ m j) * dpre θ e m j))
    else 0

private lemma hasDerivAt_pre (hφ : Differentiable ℝ S.φ) (θ : Par k d n → ℝ) (e : Par k d n) :
    ∀ m, m < k → ∀ i, HasDerivAt (fun t => S.pre (path θ e t) (path θ e t) m i) (S.dpre θ e m i) 0 := by
  intro m
  induction m with
  | zero =>
    intro _ i
    have h : ∀ a, HasDerivAt (fun t => path θ e t (.inl (i, a)) * S.x a)
        ((if e = .inl (i, a) then 1 else 0) * S.x a) 0 := fun a => (hasDerivAt_path θ e _).mul_const _
    simpa [pre, dpre] using (HasDerivAt.fun_sum (u := Finset.univ) fun a _ => h a).mul_const 1
  | succ m ih =>
    intro hm i
    have hm' : m < k - 1 := by omega
    have h : ∀ j, HasDerivAt (fun t => path θ e t (.inr (.inl (⟨m, hm'⟩, i, j))) * S.φ (S.pre (path θ e t) (path θ e t) m j))
        ((if e = .inr (.inl (⟨m, hm'⟩, i, j)) then 1 else 0) * S.φ (S.pre θ θ m j) +
          θ (.inr (.inl (⟨m, hm'⟩, i, j))) * (deriv S.φ (S.pre θ θ m j) * S.dpre θ e m j)) 0 := by
      intro j
      have hd : HasDerivAt S.φ (deriv S.φ (S.pre θ θ m j))
          ((fun t => S.pre (path θ e t) (path θ e t) m j) 0) := by
        simp only [path_zero]
        exact (hφ _).hasDerivAt
      have hc := hd.comp 0 (ih (by omega) j)
      have := (hasDerivAt_path θ e (.inr (.inl (⟨m, hm'⟩, i, j)))).fun_mul hc
      simpa [path_zero, Function.comp_def] using this
    have := (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => h j).mul_const 1
    simpa [pre, dpre, hm'] using this

/-- The derivative of the output along `e`. -/
private def dout (θ : Par k d n → ℝ) (e : Par k d n) : ℝ :=
  ∑ j, ((if e = .inr (.inr j) then 1 else 0) * S.φ (S.pre θ θ (k - 1) j) +
    θ (.inr (.inr j)) * (deriv S.φ (S.pre θ θ (k - 1) j) * S.dpre θ e (k - 1) j))

private lemma hasDerivAt_out (hφ : Differentiable ℝ S.φ) (hk : 1 ≤ k) (θ : Par k d n → ℝ) (e : Par k d n) :
    HasDerivAt (fun t => S.out (path θ e t) (path θ e t) 0) (S.dout θ e) 0 := by
  have h : ∀ j, HasDerivAt (fun t => path θ e t (.inr (.inr j)) * S.φ (S.pre (path θ e t) (path θ e t) (k - 1) j))
      ((if e = .inr (.inr j) then 1 else 0) * S.φ (S.pre θ θ (k - 1) j) +
        θ (.inr (.inr j)) * (deriv S.φ (S.pre θ θ (k - 1) j) * S.dpre θ e (k - 1) j)) 0 := by
    intro j
    have hd : HasDerivAt S.φ (deriv S.φ (S.pre θ θ (k - 1) j))
        ((fun t => S.pre (path θ e t) (path θ e t) (k - 1) j) 0) := by
      simp only [path_zero]
      exact (hφ _).hasDerivAt
    have hc := hd.comp 0 (S.hasDerivAt_pre hφ θ e (k - 1) (by omega) j)
    have := (hasDerivAt_path θ e (.inr (.inr j))).fun_mul hc
    simpa [path_zero, Function.comp_def] using this
  have := (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => h j).mul_const 1
  simpa [out, dout] using this

/-! #### Lipschitz activation -/

lemma abs_phi_le (hS : Hyp S) {L : NNReal} (hL : LipschitzWith L S.φ) (t : ℝ) : |S.φ t| ≤ L * |t| := by
  simpa [Real.dist_eq, hS.odd.map_zero] using hL.dist_le_mul t 0

lemma abs_phi_sub_le {L : NNReal} (hL : LipschitzWith L S.φ) (a b : ℝ) : |S.φ a - S.φ b| ≤ L * |a - b| := by
  simpa [Real.dist_eq] using hL.dist_le_mul a b

lemma abs_deriv_phi_le {L : NNReal} (hL : LipschitzWith L S.φ) (t : ℝ) : |deriv S.φ t| ≤ L := by
  simpa using norm_deriv_le_of_lipschitz (x₀ := t) hL

/-- One backprop step: `bp_m = φ'(h_m) ⊙ Wᵀ bp_{m+1}`. -/
lemma bp_succ (θ : Par k d n → ℝ) {m : ℕ} (hm : m < k - 1) (j : Fin n) :
    S.bp θ m j = deriv S.φ (S.pre θ θ m j) * ∑ i, θ (.inr (.inl (⟨m, hm⟩, i, j))) * S.bp θ (m + 1) i := by
  obtain ⟨r, hr⟩ : ∃ r, k - 1 - m = r + 1 := ⟨k - 2 - m, by omega⟩
  have h1 : k - 1 - (m + 1) = r := by omega
  have h2 : k - 2 - r = m := by omega
  have h3 : r + 1 < k := by omega
  subst h2
  simp only [bp, hr, h1, bpR, h3, ↓reduceDIte]

/-- What `e` contributes to the output derivative through the weights above h_m. -/
private def rest (θ : Par k d n → ℝ) (m : ℕ) : Par k d n → ℝ
  | .inl _ => 0
  | .inr (.inl (m₀, i, j)) => if m ≤ m₀.val then S.gradDir θ (.inr (.inl (m₀, i, j))) else 0
  | .inr (.inr j) => S.φ (S.pre θ θ (k - 1) j)

private lemma dpre_succ_bp (θ : Par k d n → ℝ) (e : Par k d n) {m : ℕ} (hm : m < k - 1) :
    ∑ i, S.bp θ (m + 1) i * S.dpre θ e (m + 1) i =
      ∑ j, S.bp θ m j * S.dpre θ e m j +
        ∑ i, ∑ j, (if e = .inr (.inl (⟨m, hm⟩, i, j)) then 1 else 0) * (S.bp θ (m + 1) i * S.φ (S.pre θ θ m j)) := by
  simp only [dpre, hm, ↓reduceDIte, Finset.mul_sum, mul_add, Finset.sum_add_distrib]
  have h2 : ∑ x, ∑ i, S.bp θ (m + 1) x *
      (θ (.inr (.inl (⟨m, hm⟩, x, i))) * (deriv S.φ (S.pre θ θ m i) * S.dpre θ e m i)) =
      ∑ j, S.bp θ m j * S.dpre θ e m j := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [S.bp_succ θ hm j]
    simp only [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h2, add_comm]
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

private lemma rest_succ (θ : Par k d n → ℝ) (e : Par k d n) {m : ℕ} (hm : m < k - 1) :
    S.rest θ m e = S.rest θ (m + 1) e +
      ∑ i, ∑ j, (if e = .inr (.inl (⟨m, hm⟩, i, j)) then 1 else 0) * (S.bp θ (m + 1) i * S.φ (S.pre θ θ m j)) := by
  rcases e with _ | ⟨m₀, i₀, j₀⟩ | _
  · simp [rest]
  · by_cases h : m₀.val = m
    · obtain rfl : m₀ = ⟨m, hm⟩ := Fin.ext h
      simp [rest, gradDir, ite_and]
    · have h' : m₀ ≠ ⟨m, hm⟩ := fun h' => h (congrArg Fin.val h')
      have hiff : m ≤ m₀.val ↔ m + 1 ≤ m₀.val := by omega
      simp [rest, h', hiff]
  · simp [rest]

private lemma dout_eq (θ : Par k d n → ℝ) (e : Par k d n) :
    ∀ r m, m + r = k - 1 → S.dout θ e = ∑ i, S.bp θ m i * S.dpre θ e m i + S.rest θ m e := by
  intro r
  induction r with
  | zero =>
    intro m hm
    obtain rfl : m = k - 1 := by omega
    have hbp : ∀ i, S.bp θ (k - 1) i = θ (.inr (.inr i)) * deriv S.φ (S.pre θ θ (k - 1) i) := by
      intro i
      simp [bp, bpR]
    have hrest : ∑ j, (if e = .inr (.inr j) then (1 : ℝ) else 0) * S.φ (S.pre θ θ (k - 1) j) =
        S.rest θ (k - 1) e := by
      rcases e with _ | ⟨m₀, i₀, j₀⟩ | j₀
      · simp [rest]
      · have := m₀.isLt
        simp [rest]
        omega
      · simp [rest]
    simp only [dout, hbp, Finset.sum_add_distrib, hrest]
    rw [add_comm]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  | succ r ih =>
    intro m hm
    have hm' : m < k - 1 := by omega
    rw [ih (m + 1) (by omega), S.dpre_succ_bp θ e hm', S.rest_succ θ e hm']
    ring

private lemma dout_eq_gradDir (θ : Par k d n → ℝ) (e : Par k d n) :
    S.dout θ e = S.gradDir θ e := by
  rw [S.dout_eq θ e (k - 1) 0 (by omega)]
  rcases e with ⟨i₀, a₀⟩ | ⟨m₀, i₀, j₀⟩ | j₀
  · simp [rest, dpre, gradDir, ite_and, Finset.sum_ite_eq]
  · simp [rest, dpre, gradDir]
  · simp [rest, dpre, gradDir]

/-- The loss gradient is `ℓ'(f)` times the backprop outer product. -/
theorem grad_eq (hS : Hyp S) {n : ℕ} (θ : Par k d n → ℝ) (e : Par k d n) :
    S.grad θ e = deriv S.ℓ (S.out θ θ 0) * S.gradDir θ e := by
  have hφ : Differentiable ℝ S.φ := hS.smooth.differentiable one_ne_zero
  have hℓ : Differentiable ℝ S.ℓ := hS.loss.differentiable one_ne_zero
  have hout := S.hasDerivAt_out hφ hS.depth θ e
  have hℓd : HasDerivAt S.ℓ (deriv S.ℓ (S.out θ θ 0))
      ((fun t => S.out (path θ e t) (path θ e t) 0) 0) := by
    simp only [path_zero]
    exact (hℓ _).hasDerivAt
  have := hℓd.comp (0 : ℝ) hout
  rw [grad]
  rw [S.dout_eq_gradDir] at this
  exact this.deriv

end Setup

end TensorEngine.Soundness
