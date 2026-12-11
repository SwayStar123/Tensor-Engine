-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Model

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} (P : Program C)

namespace Program

/-- Bounded finite row parameters: lower triangular hats, Onsager coefficients, and realized moments. -/
structure Params where
  a : Fin P.T → Fin P.T → ℝ
  gamma : Fin P.T → Fin P.T → ℝ
  mu : Fin P.T → ℝ

variable {P} in
/-- Uniform bound on all parameters; the sup ball is equivalent to the paper's Euclidean ball. -/
def Params.Bounded (θ : P.Params) (K : ℝ) : Prop :=
  (∀ t r, |θ.a t r| ≤ K ∧ |θ.gamma t r| ≤ K) ∧ ∀ t, |θ.mu t| ≤ K

variable [DecidableEq C]

/-- Previous uses of the same matrix and orientation. -/
def same (t : Fin P.T) : Finset (Fin P.T) :=
  univ.filter fun s => s < t ∧ P.spec.sameClass t s

/-- Previous uses in the opposite orientation. -/
def opposite (t : Fin P.T) : Finset (Fin P.T) :=
  univ.filter fun s => s < t ∧ P.spec.reverse t s

/-- Hat coordinates from the row innovations and Gram–Schmidt coefficients. -/
def hats (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  ∑ s ∈ insert t (P.same t), θ.a t s * z s


/-- Read a prefix of the finite parameter vector, extended by zero outside its horizon. -/
def momPrefix (θ : P.Params) (k : ℕ) : Fin k → ℝ := fun b =>
  if h : b.val < P.T then θ.mu ⟨b, h⟩ else 0

/-- Scaled row input to a slot, read only from its class and its prefix. -/
def rowInput (θ : P.Params) (k : ℕ) (v : Fin k → ℝ) : ℝ :=
  P.spec.σ k * P.spec.φ k (P.momPrefix θ k)
    (fun s => if P.spec.outputClass s = P.spec.inputClass k then v s else 0)

/-- Symbolic unwind in formal hat coordinates, with arbitrary fixed moment scalars. -/
def symbolic (θ : P.Params) (u : Fin P.T → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let v := symbolic θ u k
    Fin.snoc v (if hk : k < P.T then
      u ⟨k, hk⟩ + ∑ r ∈ P.opposite ⟨k, hk⟩,
        θ.gamma ⟨k, hk⟩ r * P.rowInput θ r (fun s => if hs : s.val < k then v ⟨s, hs⟩ else 0)
      else 0)

/-- Appending symbolic slots leaves all previous coordinates unchanged. -/
theorem symbolic_prefix (θ : P.Params) (u : Fin P.T → ℝ) {j k : ℕ} (h : j ≤ k) (i : Fin j) :
    P.symbolic θ u k (Fin.castLE h i) = P.symbolic θ u j i := by
  induction k, h using Nat.le_induction with
  | base => rfl
  | succ k hk ih =>
    have he : Fin.castLE (hk.trans (Nat.le_succ k)) i = (Fin.castLE hk i).castSucc := Fin.ext rfl
    rw [he, symbolic, Fin.snoc_castSucc]
    exact ih

/-- Main row G-var of (2.2). -/
def rowG (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  P.symbolic θ (P.hats θ z) P.T t

/-- Main row H-var, using the realized moments rather than replacing them by expectations. -/
def rowH (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  P.rowInput θ t (fun s => P.rowG θ z (Fin.castLE t.isLt.le s))

/-- A G-var consists of its linear hat and the opposite-orientation input corrections. -/
theorem rowG_eq (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) :
    P.rowG θ z t = P.hats θ z t + ∑ r ∈ P.opposite t, θ.gamma t r * P.rowH θ z r := by
  let u := P.hats θ z
  have ht : Fin.castLE (Nat.succ_le_of_lt t.isLt) (Fin.last t.val) = t := Fin.ext rfl
  unfold rowG
  rw [← ht, P.symbolic_prefix θ u, symbolic, Fin.snoc_last]
  simp only [dite_eq_left t.isLt]
  congr 1
  refine sum_congr rfl fun r hr => ?_
  have hrt : r.val < t.val := ((mem_filter.mp hr).2).1
  congr 1
  unfold rowH
  congr 1
  funext s
  rw [dite_eq_left (s.isLt.trans hrt)]
  exact (P.symbolic_prefix θ u t.isLt.le ⟨s.val,s.isLt.trans hrt⟩).symm

/-- Padded inputs vanish in the symbolic model as they do in the execution. -/
theorem rowH_padding (p q : ℕ) (hp : P.Valid p q) (θ : P.Params) (z : Fin P.T → ℝ)
    (t : Fin P.T) (ht : t.val ∉ P.steps) : P.rowH θ z t = 0 :=
  hp.padding t t.isLt ht _ _

/-- Polynomial growth for an H-row follows from a bound on its actual vector reads. -/
theorem rowH_envelope (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) (K A : ℝ) (m : ℕ)
    (hK : 0 ≤ K) (hA : 0 ≤ A) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params), θ.Bounded K → ∀ z : Fin P.T → ℝ,
      (∀ s : Fin P.T, s.val ∈ (P.inputReads t).vec →
        |P.rowG θ z s| ≤ A*(1+‖z‖)^m) →
      |P.rowH θ z t| ≤ B * (1+‖z‖)^((p+1)*m) := by
  obtain ⟨L,hL⟩ := hp.regularity
  let F (v : Fin (t.val+t.val) → ℝ) :=
    P.spec.σ t * P.spec.φ t (fun b => v (Fin.castAdd t.val b)) (fun c => v (Fin.natAdd t.val c))
  have hF : Limits.PseudoLipschitz F L p := hL.input_pl t t.isLt
  refine ⟨(|F 0|+|L|+1)*(1+K+A)^(p+1),by positivity,?_⟩
  intro θ hθ z hz
  let v (s : Fin t.val) := if s.val ∈ (P.inputReads t).vec then
    P.rowG θ z (Fin.castLE t.isLt.le s) else 0
  let μ := P.momPrefix θ t
  have hf : P.rowH θ z t = F (Fin.append μ v) := by
    unfold rowH rowInput
    simp only [F, Fin.append_left, Fin.append_right]
    refine hp.input t t.isLt _ _ _ _ (fun _ _ => rfl) ?_
    intro s hs
    have hc := (hp.input_vec t t.isLt s hs).2.2
    simp only [v, ite_eq_left hs, ite_eq_left hc]
  let W := 1+‖z‖
  have hW : 1 ≤ W := le_add_of_nonneg_right (norm_nonneg _)
  have hWm : 1 ≤ W^m := one_le_pow₀ hW
  have hμ (s : Fin t.val) : ‖μ s‖ ≤ K := by
    simp only [μ, momPrefix, dite_eq_left (s.isLt.trans t.isLt), Real.norm_eq_abs]
    exact hθ.2 _
  have hv (s : Fin t.val) : ‖v s‖ ≤ A*W^m := by
    by_cases h : s.val ∈ (P.inputReads t).vec
    · simpa only [v, ite_eq_left h, Real.norm_eq_abs] using hz (Fin.castLE t.isLt.le s) h
    · simp only [v, ite_eq_right h, norm_zero]
      exact mul_nonneg hA (pow_nonneg (zero_le_one.trans hW) _)
  have hnorm : ‖Fin.append μ v‖ ≤ (K+A)*W^m := by
    apply (pi_norm_le_iff_of_nonneg
      (mul_nonneg (add_nonneg hK hA) (pow_nonneg (zero_le_one.trans hW) _))).2
    intro j
    refine Fin.addCases ?_ ?_ j
    · intro s
      rw [Fin.append_left]
      exact (hμ s).trans ((le_mul_of_one_le_right hK hWm).trans
        (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right hA) (by positivity)))
    · intro s
      rw [Fin.append_right]
      exact (hv s).trans (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hK) (by positivity))
  have hbase : 1 + ‖Fin.append μ v‖ ≤ (1+K+A)*W^m := by
    have hWm' : 1 ≤ W^m := hWm
    linarith only [hnorm, hWm']
  rw [hf]
  calc
    _ ≤ (|F 0|+|L|)*(1+‖Fin.append μ v‖)^(p+1) := hF.growth _
    _ ≤ (|F 0|+|L|+1)*((1+K+A)*W^m)^(p+1) := by
      apply mul_le_mul
      · exact le_add_of_nonneg_right zero_le_one
      · exact pow_le_pow_left₀ (by positivity) hbase _
      · positivity
      · positivity
    _ = _ := by rw [mul_pow, ← pow_mul, Nat.mul_comm m, mul_assoc (|F 0|+|L|+1)]

/-- Paper moment integrand at fixed row parameters. -/
def rowMoment (θ : P.Params) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  P.spec.ψ t (P.momPrefix θ t) (fun s =>
    if P.spec.outputClass s = P.spec.momentClass t then P.rowG θ z (Fin.castLE t.isLt.le s) else 0)

/-- Paper test integrand at fixed row parameters. -/
def rowTest (θ : P.Params) (z : Fin P.T → ℝ) : ℝ :=
  P.test (Fin.append θ.mu (fun t => if P.spec.outputClass t = P.testClass then P.rowG θ z t else 0))

/-- Stein equations (2.3) of a single query. -/
def SteinAt (ρ : C → ℝ) (θ : P.Params) (t : Fin P.T) : Prop :=
  ∀ s ∈ P.opposite t,
    P.spec.hatScale ρ t * (∫ z, z s * P.rowH θ z t ∂Programs.stdPi P.T) =
      ∑ r ∈ P.opposite t, (if s ≤ r then θ.a r s else 0) * θ.gamma t r

/-- The exact Stein equations (2.3), at every query. -/
def Stein (ρ : C → ℝ) (θ : P.Params) : Prop := ∀ t : Fin P.T, P.SteinAt ρ θ t

/-- Possible γ coefficients at one step, given the prefix and frozen moments. -/
theorem stein_step (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) (K R : ℝ) (hK : 0 < K) (hR : 1 ≤ R) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params) (ratio : ℝ), θ.Bounded K → 1/R ≤ ratio → ratio ≤ R →
      ∃ γ : Fin P.T → ℝ, (∀ r, |γ r| ≤ B) ∧
        ∀ s ∈ P.opposite t,
          ratio * (∫ z, z s * P.rowH θ z t ∂Programs.stdPi P.T) =
            ∑ r ∈ P.opposite t, (if s ≤ r then θ.a r s else 0) * γ r := by
  sorry

/-- Moments before a real query or needed by the final test; other terminal scalars can be dropped. -/
def keptMoment (j : ℕ) : Prop := j ∈ P.liveMoments ∨ ∃ r ∈ P.steps, j < r

/-- All scalar reads of kept moments or real queries are themselves kept. -/
theorem kept_moment_closed (p q : ℕ) (hp : P.Valid p q) :
    (∀ t ∈ P.steps, ∀ j ∈ (P.inputReads t).scalar, P.keptMoment j) ∧
    (∀ t < P.T, P.keptMoment t → ∀ j ∈ (P.momentReads t).scalar, P.keptMoment j) ∧
    (∀ j ∈ P.testReads.scalar, P.keptMoment j) := by
  let step (L : Finset ℕ) (t : ℕ) :=
    if t ∈ L then L ∪ (P.momentReads t).scalar else L
  have step_mono (L : Finset ℕ) (t : ℕ) : L ⊆ step L t := by
    by_cases h : t ∈ L
    · simp only [step, if_pos h]
      exact subset_union_left
    · simp [step, h]
  have fold_mono (l : List ℕ) (L : Finset ℕ) : L ⊆ l.foldl step L := by
    induction l generalizing L with
    | nil => exact Subset.rfl
    | cons j l ih => exact (step_mono L j).trans (ih (step L j))
  have high_fixed (t : ℕ) (ht : t ≤ P.T) (l : List ℕ) (L : Finset ℕ)
      (hl : ∀ j ∈ l, j < t) (hm : t ∈ l.foldl step L) : t ∈ L := by
    induction l generalizing L with
    | nil => exact hm
    | cons j l ih =>
      have hj : j < t := hl j (by simp)
      have h := ih (step L j) (fun k hk => hl k (by simp [hk])) hm
      by_cases hjL : j ∈ L
      · simp only [step, if_pos hjL, mem_union] at h
        rcases h with h | h
        · exact h
        · exact (not_lt_of_ge hj.le (hp.moment_scalar j (hj.trans_le ht) t h)).elim
      · simpa [step, hjL] using h
  have closed (n : ℕ) (hn : n ≤ P.T) (L : Finset ℕ) (t : ℕ) (ht : t < n)
      (hm : t ∈ (List.range n).reverse.foldl step L) :
      (P.momentReads t).scalar ⊆ (List.range n).reverse.foldl step L := by
    induction n generalizing L with
    | zero => omega
    | succ n ih =>
      simp only [List.range_succ, List.reverse_append, List.reverse_singleton,
        List.singleton_append, List.foldl_cons] at hm ⊢
      rcases lt_or_eq_of_le (Nat.le_of_lt_succ ht) with ht' | rfl
      · exact ih (Nat.le_of_succ_le hn) (step L n) ht' hm
      · have hn' : t ≤ P.T := Nat.le_of_succ_le hn
        have hs := high_fixed t hn' (List.range t).reverse (step L t)
          (fun j hj => List.mem_range.mp (List.mem_reverse.mp hj)) hm
        have hL : t ∈ L := by
          by_contra h
          simp [step, h] at hs
        refine Subset.trans ?_ (fold_mono _ _)
        simp only [step, if_pos hL]
        exact subset_union_right
  refine ⟨?_, ?_, ?_⟩
  · intro t ht j hj
    exact Or.inr ⟨t, ht, hp.input_scalar t (hp.steps_lt t ht) j hj⟩
  · intro t ht h j hj
    rcases h with h | ⟨r, hr, htr⟩
    · exact Or.inl (closed P.T le_rfl P.testReads.scalar t ht h hj)
    · exact Or.inr ⟨r, hr, (hp.moment_scalar t ht j hj).trans htr⟩
  · intro j hj
    exact Or.inl (fold_mono (List.range P.T).reverse P.testReads.scalar hj)

/-- Number of real MatMuls strictly before a padded slot (the zero-based paper index). -/
def rank (t : ℕ) : ℕ := (P.steps.filter (· < t)).card

/-- The compact rank is strictly increasing across real MatMuls. -/
theorem rank_lt (s t : ℕ) (hs : s ∈ P.steps) (hst : s < t) : P.rank s < P.rank t := by
  unfold rank
  apply Finset.card_lt_card
  refine Finset.ssubset_iff_subset_ne.mpr ⟨?_, ?_⟩
  · intro j hj
    obtain ⟨h₁,h₂⟩ := mem_filter.mp hj
    exact mem_filter.mpr ⟨h₁,h₂.trans hst⟩
  · intro h
    have hh : s ∈ P.steps.filter (· < t) := mem_filter.mpr ⟨hs,hst⟩
    rw [← h] at hh
    exact (lt_irrefl s) (mem_filter.mp hh).2

variable {P} in
/-- Compact norm on the differences of the three parameter arrays. -/
def Params.gap (θ θ' : P.Params) : ℝ :=
  max ‖θ.a - θ'.a‖ (max ‖θ.gamma - θ'.gamma‖ ‖θ.mu - θ'.mu‖)

/-- Uniform parameter Lipschitz bounds with the very same row envelopes. -/
theorem row_parameter_lip (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    ∃ B > (0 : ℝ), ∀ (θ θ' : P.Params), θ.Bounded K → θ'.Bounded K → ∀ z (t : Fin P.T),
      t.val ∈ P.steps →
      |P.rowG θ z t - P.rowG θ' z t| ≤ B * θ.gap θ' * (1 + ‖z‖ ^ ((p+1) ^ (P.rank t / 2))) ∧
      |P.rowH θ z t - P.rowH θ' z t| ≤ B * θ.gap θ' * (1 + ‖z‖ ^ ((p+1) ^ ((P.rank t + 1) / 2))) := by
  sorry

end Program
end TensorEngine.VardimReal.BetaStar
