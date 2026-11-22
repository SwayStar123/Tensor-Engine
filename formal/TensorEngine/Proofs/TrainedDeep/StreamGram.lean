/- The pooled Gram identity of a family of random vectors and the pre-norm stack's two channel families, on the model
   of `prenorm_trained_half` (`PNNet`, `db`, `ss`). The stream's change is s_L - s_0 = k Σ_l (prop_l + own_l), prop
   the blocks' changes through their init maps (HDEPTH's channel), own the rest (shared + local + prop_grown).
   * `pool_gram`: Q = D + X pooled over an event, claims.EQUICORRELATED_SUM per coordinate; `pool_parallel`: parallel
     vectors with amplitudes at least κmin have X ≥ κmin² E[1_E ms σ] L (L - 1);
   * `own_of_zero_last`: a zero last init map with a rank-one step has prop = 0 and own a multiple of -σ;
   * `ms_db_prop_le`: a prop change reads a normed vector, ms prop_l ≤ 36 gB (gA + tA);
   * `stream_change_ge` (one size): k² Q_prop ≤ R gives k² X_own / 2 - R ≤ E[1_E ms(s_L - s_0)]
     ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0]. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Sums
import TensorEngine.Proofs.TrainedDeep.StreamBasic

set_option linter.unusedSimpArgs false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

/-! ### one draw -/

theorem crossN_self {n : ℕ} (u : Fin n → ℝ) : crossN u u = ms n u := by
  simp only [crossN, ms, Ops.meanSquare_eq, sq]

/-- The off-diagonal part of a double sum over `range j`. -/
theorem sum_offdiag_range (j : ℕ) (f : ℕ → ℕ → ℝ) :
    ∑ l ∈ range j, ∑ l' ∈ range j, (if l = l' then 0 else f l l')
      = ∑ l ∈ range j, ∑ l' ∈ range j, f l l' - ∑ l ∈ range j, f l l := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun l hl => ?_
  have hpt : ∀ l', (if l = l' then 0 else f l l') = f l l' - (if l = l' then f l l' else 0) := fun l' => by
    split_ifs with h
    · subst h; ring
    · ring
  simp only [hpt, Finset.sum_sub_distrib, Finset.sum_ite_eq, hl, ite_true]

theorem cast_sub_one_pos {K : ℕ} (hK : 2 ≤ K) : (0 : ℝ) < (K : ℝ) - 1 := by
  have : (2 : ℝ) ≤ K := by exact_mod_cast hK
  linarith

/-! ### claims.EQUICORRELATED_SUM at the level of mean squares -/

section Claim

variable {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]

/-- The generated statement `equicorrelated_sum_identity` with its v and c eliminated. -/
theorem equicorrelated_coord {K : ℕ} (X : Fin K → α → ℝ) (hX : ∀ l, MemLp (X l) 2) :
    (∫ ω, (∑ l, X l ω) ^ 2 = (∑ l, ∫ ω, X l ω ^ 2)
        + ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω)) ∧
      ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω) ≤ ((K : ℝ) - 1) * ∑ l, ∫ ω, X l ω ^ 2 := by
  rcases Nat.lt_or_ge K 2 with hK | hK
  · have hO : ∑ l : Fin K, ∑ l' : Fin K, (if l = l' then 0 else ∫ ω, X l ω * X l' ω) = 0 := by
      have : Subsingleton (Fin K) := Fin.subsingleton_iff_le_one.2 (by omega)
      exact Finset.sum_eq_zero fun l _ => Finset.sum_eq_zero fun l' _ => by
        rw [Subsingleton.elim l l']
        simp
    obtain ⟨h1, -⟩ := equicorrelated_sum_identity_holds K (∑ l, ∫ ω, X l ω ^ 2) 0 X hX
      (by
        obtain rfl | rfl : K = 0 ∨ K = 1 := by omega
        · simp
        · simp)
      (by rw [hO]; ring)
    simp only [Ops.sumFin_eq_sum] at h1
    rw [hO, h1]
    obtain rfl | rfl : K = 0 ∨ K = 1 := by omega
    · simp
    · simp
  · have hK1 := cast_sub_one_pos hK
    have hK0 : (K : ℝ) ≠ 0 := by linarith
    obtain ⟨h1, h2, -⟩ := equicorrelated_sum_identity_holds K ((∑ l, ∫ ω, X l ω ^ 2) / K)
      ((∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω)) / (K * ((K : ℝ) - 1))) X hX
      (by field_simp) (by field_simp)
    simp only [Ops.sumFin_eq_sum] at h1
    have e1 : (K : ℝ) * ((K : ℝ) - 1)
        * ((∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω)) / (K * ((K : ℝ) - 1)))
        = ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω) := by field_simp
    have e2 : (K : ℝ) * ((K : ℝ) - 1) * ((∑ l, ∫ ω, X l ω ^ 2) / K)
        = ((K : ℝ) - 1) * ∑ l, ∫ ω, X l ω ^ 2 := by field_simp
    have e3 : (K : ℝ) * ((∑ l, ∫ ω, X l ω ^ 2) / K) = ∑ l, ∫ ω, X l ω ^ 2 := by field_simp
    exact ⟨by rw [h1, e1, e3], by rw [← e1, ← e2]; exact h2⟩

/-- **claims.EQUICORRELATED_SUM for K random vectors with L² entries**: E ms(Σ_l Y_l) = Σ_l E ms(Y_l) + the
    off-diagonal cross sum, which is at most (K - 1) times the diagonal (relative correlation ≤ 1). -/
theorem equicorrelated_ms {n K : ℕ} (Y : Fin K → α → Fin n → ℝ) (hY : ∀ l i, MemLp (fun ω => Y l ω i) 2) :
    (∫ ω, ms n (fun i => ∑ l, Y l ω i) = (∑ l, ∫ ω, ms n (Y l ω))
        + ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))) ∧
      ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))
        ≤ ((K : ℝ) - 1) * ∑ l, ∫ ω, ms n (Y l ω) := by
  have hsq : ∀ i, Integrable (fun ω => (∑ l, Y l ω i) ^ 2) := fun i =>
    (memLp_finsetSum _ fun l _ => hY l i).integrable_sq
  have hsq1 : ∀ l i, Integrable (fun ω => Y l ω i ^ 2) := fun l i => (hY l i).integrable_sq
  have hpr : ∀ l l' i, Integrable (fun ω => Y l ω i * Y l' ω i) := fun l l' i => (hY l i).integrable_mul (hY l' i)
  have eQ : ∫ ω, ms n (fun i => ∑ l, Y l ω i) = (∑ i, ∫ ω, (∑ l, Y l ω i) ^ 2) / n := by
    simp only [ms, Ops.meanSquare_eq]
    rw [integral_div, integral_finsetSum _ fun i _ => hsq i]
  have eD : ∀ l, ∫ ω, ms n (Y l ω) = (∑ i, ∫ ω, Y l ω i ^ 2) / n := fun l => by
    simp only [ms, Ops.meanSquare_eq]
    rw [integral_div, integral_finsetSum _ fun i _ => hsq1 l i]
  have eX : ∀ l l', ∫ ω, crossN (Y l ω) (Y l' ω) = (∑ i, ∫ ω, Y l ω i * Y l' ω i) / n := fun l l' => by
    simp only [crossN]
    rw [integral_div, integral_finsetSum _ fun i _ => hpr l l' i]
  have eDs : ∑ l, ∫ ω, ms n (Y l ω) = (∑ i, ∑ l, ∫ ω, Y l ω i ^ 2) / n := by
    simp only [eD]
    rw [← Finset.sum_div, Finset.sum_comm]
  have eXs : ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))
      = (∑ i, ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, Y l ω i * Y l' ω i)) / n := by
    have hpt : ∀ l l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))
        = (∑ i, (if l = l' then 0 else ∫ ω, Y l ω i * Y l' ω i)) / n := fun l l' => by
      split_ifs
      · simp
      · exact eX l l'
    simp only [hpt, ← Finset.sum_div]
    congr 1
    symm
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun l _ => Finset.sum_comm
  have h1 := fun i => equicorrelated_coord (fun l ω => Y l ω i) (fun l => hY l i)
  rw [eQ, eDs, eXs]
  constructor
  · rw [← add_div, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun i _ => (h1 i).1
  · rw [← mul_div_assoc, Finset.mul_sum]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => (h1 i).2) (Nat.cast_nonneg n)

end Claim

/-! ### pooled over an event -/

section Pooled

variable {α : Type*} [MeasureSpace α]

/-- Q pooled: E[1_E ms(Σ_(l<j) v_l)]. -/
noncomputable def poolQ (E : Set α) {n : ℕ} (j : ℕ) (v : ℕ → α → Fin n → ℝ) : ℝ :=
  ∫ ω, E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, v l ω i)) ω

/-- D pooled: Σ_(l<j) E[1_E ms v_l]. -/
noncomputable def poolD (E : Set α) {n : ℕ} (j : ℕ) (v : ℕ → α → Fin n → ℝ) : ℝ :=
  ∑ l ∈ range j, ∫ ω, E.indicator (fun ω => ms n (v l ω)) ω

/-- The pooled off-diagonal cross sum of two families: Σ_(l ≠ l' < j) E[1_E cross(u_l, w_l')]. -/
noncomputable def poolX (E : Set α) {n : ℕ} (j : ℕ) (u w : ℕ → α → Fin n → ℝ) : ℝ :=
  ∑ l ∈ range j, ∑ l' ∈ range j, (if l = l' then 0 else ∫ ω, E.indicator (fun ω => crossN (u l ω) (w l' ω)) ω)

/-- The first j vectors' entries, truncated to E, are in L². -/
def PoolReg (E : Set α) {n : ℕ} (j : ℕ) (v : ℕ → α → Fin n → ℝ) : Prop :=
  ∀ l < j, ∀ i, MemLp (E.indicator fun ω => v l ω i) 2

variable {E : Set α} {n j : ℕ} {u v w : ℕ → α → Fin n → ℝ}

theorem PoolReg.add (hu : PoolReg E j u) (hw : PoolReg E j w) :
    PoolReg E j (fun l ω i => u l ω i + w l ω i) := fun l hl i => by
  have e : (E.indicator fun ω => u l ω i + w l ω i)
      = fun ω => E.indicator (fun ω => u l ω i) ω + E.indicator (fun ω => w l ω i) ω := by
    funext ω
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h]
    · simp only [Set.indicator_of_notMem h, add_zero]
  rw [e]
  exact (hu l hl i).add (hw l hl i)



theorem ind_ms (E : Set α) (f : α → Fin n → ℝ) (ω : α) :
    ms n (fun i => E.indicator (fun ω => f ω i) ω) = E.indicator (fun ω => ms n (f ω)) ω := by
  by_cases h : ω ∈ E
  · simp only [Set.indicator_of_mem h]
  · simp only [Set.indicator_of_notMem h]
    exact ms_zero' n

theorem ind_crossN (E : Set α) (f g : α → Fin n → ℝ) (ω : α) :
    crossN (fun i => E.indicator (fun ω => f ω i) ω) (fun i => E.indicator (fun ω => g ω i) ω)
      = E.indicator (fun ω => crossN (f ω) (g ω)) ω := by
  by_cases h : ω ∈ E
  · simp only [Set.indicator_of_mem h]
  · simp only [Set.indicator_of_notMem h, crossN, mul_zero, Finset.sum_const_zero, zero_div]

theorem integrable_ind_crossN {f g : α → Fin n → ℝ} (hf : ∀ i, MemLp (E.indicator fun ω => f ω i) 2)
    (hg : ∀ i, MemLp (E.indicator fun ω => g ω i) 2) :
    Integrable (E.indicator fun ω => crossN (f ω) (g ω)) := by
  have e : (E.indicator fun ω => crossN (f ω) (g ω))
      = fun ω => (∑ i, E.indicator (fun ω => f ω i) ω * E.indicator (fun ω => g ω i) ω) / n := by
    funext ω
    rw [← ind_crossN]
    rfl
  rw [e]
  exact (integrable_finsetSum _ fun i _ => (hf i).integrable_mul (hg i)).div_const _

theorem poolD_nonneg (E : Set α) (j : ℕ) (v : ℕ → α → Fin n → ℝ) : 0 ≤ poolD E j v :=
  Finset.sum_nonneg fun _ _ => integral_nonneg fun _ => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) _

/-- **The pooled Gram identity, from claims.EQUICORRELATED_SUM**: Q = D + X, and X ≤ (j - 1) D. -/
theorem pool_gram [IsProbabilityMeasure (volume : Measure α)] (hv : PoolReg E j v) :
    poolQ E j v = poolD E j v + poolX E j v v ∧ poolX E j v v ≤ ((j : ℝ) - 1) * poolD E j v := by
  have h := equicorrelated_ms (fun (l : Fin j) ω i => E.indicator (fun ω => v l ω i) ω) fun l i => hv l l.2 i
  have eQ : (fun ω => ms n (fun i => ∑ l : Fin j, E.indicator (fun ω => v l ω i) ω))
      = E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, v l ω i)) := by
    funext ω
    by_cases hω : ω ∈ E
    · simp only [Set.indicator_of_mem hω]
      congr 1
      funext i
      exact Fin.sum_univ_eq_sum_range (fun l => v l ω i) j
    · simp only [Set.indicator_of_notMem hω, Finset.sum_const_zero]
      exact ms_zero' n
  have eD : ∑ l : Fin j, ∫ ω, ms n (fun i => E.indicator (fun ω => v l ω i) ω) = poolD E j v := by
    simp only [ind_ms]
    exact Fin.sum_univ_eq_sum_range (fun l => ∫ ω, E.indicator (fun ω => ms n (v l ω)) ω) j
  have eX : ∑ l : Fin j, ∑ l' : Fin j, (if l = l' then 0 else
      ∫ ω, crossN (fun i => E.indicator (fun ω => v l ω i) ω) (fun i => E.indicator (fun ω => v l' ω i) ω))
      = poolX E j v v := by
    simp only [ind_crossN, Fin.ext_iff]
    rw [poolX, ← Fin.sum_univ_eq_sum_range (fun l => ∑ l' ∈ range j,
      (if l = l' then 0 else ∫ ω, E.indicator (fun ω => crossN (v l ω) (v l' ω)) ω)) j]
    refine Finset.sum_congr rfl fun l _ => ?_
    exact Fin.sum_univ_eq_sum_range (fun l' => if (l : ℕ) = l' then 0 else
      ∫ ω, E.indicator (fun ω => crossN (v l ω) (v l' ω)) ω) j
  rw [eD, eX, eQ] at h
  exact h

theorem integrable_ind_ms (hv : PoolReg E j v) {l : ℕ} (hl : l < j) :
    Integrable (E.indicator fun ω => ms n (v l ω)) := by
  have e : (E.indicator fun ω => ms n (v l ω)) = E.indicator fun ω => crossN (v l ω) (v l ω) := by
    simp only [crossN_self]
  rw [e]
  exact integrable_ind_crossN (hv l hl) (hv l hl)

theorem integrable_ind_ms_sum (hv : PoolReg E j v) :
    Integrable (E.indicator fun ω => ms n (fun i => ∑ l ∈ range j, v l ω i)) := by
  have e : (E.indicator fun ω => ms n (fun i => ∑ l ∈ range j, v l ω i))
      = fun ω => (∑ i, (∑ l ∈ range j, E.indicator (fun ω => v l ω i) ω) ^ 2) / n := by
    funext ω
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h, ms, Ops.meanSquare_eq]
    · simp [Set.indicator_of_notMem h]
  rw [e]
  exact (integrable_finsetSum _ fun i _ =>
    (memLp_finsetSum (range j) fun l hl => hv l (Finset.mem_range.1 hl) i).integrable_sq).div_const _

theorem ms_sub_le (n : ℕ) (x y : Fin n → ℝ) : ms n (fun i => x i - y i) ≤ 2 * ms n x + 2 * ms n y := by
  have h := ms_add2 n x (fun i => -1 * y i)
  rw [ms_smul] at h
  have e : (fun i => x i + -1 * y i) = fun i => x i - y i := by
    funext i
    ring
  rw [e] at h
  linarith

/-- Q_b ≤ 2 Q_(a+b) + 2 Q_a. -/
theorem poolQ_le_two {a b : ℕ → α → Fin n → ℝ} (ha : PoolReg E j a) (hb : PoolReg E j b) :
    poolQ E j b ≤ 2 * poolQ E j (fun l ω i => a l ω i + b l ω i) + 2 * poolQ E j a := by
  have hpt : ∀ ω, E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, b l ω i)) ω
      ≤ 2 * E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, (a l ω i + b l ω i))) ω
        + 2 * E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, a l ω i)) ω := fun ω => by
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h]
      have h1 := ms_sub_le n (fun i => ∑ l ∈ range j, (a l ω i + b l ω i)) (fun i => ∑ l ∈ range j, a l ω i)
      have e : (fun i => ∑ l ∈ range j, (a l ω i + b l ω i) - ∑ l ∈ range j, a l ω i)
          = fun i => ∑ l ∈ range j, b l ω i := by
        funext i
        rw [Finset.sum_add_distrib]
        ring
      rw [e] at h1
      exact h1
    · simp only [Set.indicator_of_notMem h, mul_zero, add_zero, le_refl]
  have i1 : Integrable fun ω => 2 * E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, (a l ω i + b l ω i))) ω :=
    (integrable_ind_ms_sum (ha.add hb)).const_mul 2
  have i2 : Integrable fun ω => 2 * E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, a l ω i)) ω :=
    (integrable_ind_ms_sum ha).const_mul 2
  have i12 : Integrable fun ω => 2 * E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, (a l ω i + b l ω i))) ω
      + 2 * E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, a l ω i)) ω := i1.add i2
  have h := integral_mono (integrable_ind_ms_sum hb) i12 hpt
  rw [integral_add i1 i2, integral_const_mul, integral_const_mul] at h
  exact h


/-- **A coherent part forces the sum**: Q_(a+b) ≥ F / 2 - Q_a when b's pooled off-diagonal cross sum is at least F. -/
theorem pool_sum_ge [IsProbabilityMeasure (volume : Measure α)] {a b : ℕ → α → Fin n → ℝ} (ha : PoolReg E j a)
    (hb : PoolReg E j b) {F : ℝ} (hF : F ≤ poolX E j b b) :
    F / 2 - poolQ E j a ≤ poolQ E j (fun l ω i => a l ω i + b l ω i) := by
  have h1 := (pool_gram hb).1
  have h2 := poolQ_le_two ha hb
  have h3 := poolD_nonneg E j b
  linarith

/-- **Parallel vectors are coherent**: if on E every v_l is c_l σ with c_l ≥ κmin > 0, then
    X ≥ κmin² E[1_E ms σ] L (L - 1). -/
theorem pool_parallel {L : ℕ} (hv : PoolReg E L v) {σ : α → Fin n → ℝ} {c : ℕ → α → ℝ} {κmin : ℝ}
    (hσ : Integrable (E.indicator fun ω => ms n (σ ω))) (hpar : ∀ ω ∈ E, ∀ l < L, v l ω = fun i => c l ω * σ ω i)
    (hmin : 0 < κmin) (hc : ∀ ω ∈ E, ∀ l < L, κmin ≤ c l ω) :
    κmin ^ 2 * (∫ ω, E.indicator (fun ω => ms n (σ ω)) ω) * L * ((L : ℝ) - 1) ≤ poolX E L v v := by
  have hcr : ∀ l < L, ∀ l' < L, κmin ^ 2 * (∫ ω, E.indicator (fun ω => ms n (σ ω)) ω)
      ≤ ∫ ω, E.indicator (fun ω => crossN (v l ω) (v l' ω)) ω := by
    intro l hl l' hl'
    rw [← integral_const_mul]
    refine integral_mono (hσ.const_mul _) (integrable_ind_crossN (hv l hl) (hv l' hl')) fun ω => ?_
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h, hpar ω h l hl, hpar ω h l' hl']
      have e : crossN (fun i => c l ω * σ ω i) (fun i => c l' ω * σ ω i) = c l ω * c l' ω * ms n (σ ω) := by
        simp only [crossN, ms, Ops.meanSquare_eq, Finset.mul_sum, ← Finset.sum_div, mul_div_assoc']
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [e]
      have h1 := hc ω h l hl
      have h2 := hc ω h l' hl'
      have h3 : κmin ^ 2 ≤ c l ω * c l' ω := by nlinarith
      exact mul_le_mul_of_nonneg_right h3 (ms_nonneg _ _)
    · simp only [Set.indicator_of_notMem h, mul_zero, le_refl]
  have hle : ∑ l ∈ range L, ∑ l' ∈ range L,
      (if l = l' then 0 else κmin ^ 2 * ∫ ω, E.indicator (fun ω => ms n (σ ω)) ω) ≤ poolX E L v v := by
    refine Finset.sum_le_sum fun l hl => Finset.sum_le_sum fun l' hl' => ?_
    split_ifs
    · exact le_rfl
    · exact hcr l (Finset.mem_range.1 hl) l' (Finset.mem_range.1 hl')
  rw [sum_offdiag_range] at hle
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hle
  linarith

end Pooled

/-! ### the pre-norm stack -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- The blocks' changes through their init maps (channel prop): the family HDEPTH is about. -/
noncomputable def propFam (N : ℝ) : ℕ → Ω N → Fin (n N) → ℝ := fun l ω => M.db N ω l 2

/-- The blocks' own changes: their updates and the grown maps' parts (shared + local + prop_grown), which
    `rules.depth_coherence` reads with the stated `Assumptions.depth_coherence`. -/
noncomputable def ownFam (N : ℝ) : ℕ → Ω N → Fin (n N) → ℝ :=
  fun l ω i => M.db N ω l 0 i + M.db N ω l 1 i + M.db N ω l 3 i

/-- The model's stream change at one draw: s_j - s_0 = k Σ_(l<j) (prop + own)_l. -/
theorem ss_sub (N : ℝ) (ω : Ω N) (j : ℕ) :
    (fun i => M.ss N ω j i - M.ss N ω 0 i)
      = fun i => M.kres N * ∑ l ∈ range j, (M.propFam N l ω i + M.ownFam N l ω i) := by
  rw [M.ss_eq N ω j]
  funext i
  simp only [propFam, ownFam, propSum, Finset.sum_add_distrib]
  ring

/-- **A zero last init map with a rank-one step**: if block l's second layer has W0 = 0, no grown part (the first
    step) and step -η σ τᵀ, its prop change vanishes and its own change is η k_B Σ_j τ_j relu(a + da_S)_j times -σ. -/
theorem own_of_zero_last {N : ℝ} {ω : Ω N} {l : ℕ} {η : ℝ} {σ : Fin (n N) → ℝ} {τ : Fin (m N) → ℝ}
    (hW : ∀ i j, (M.Wb l).W0 N i j ω = 0) (hG : ∀ i j, (M.Wb l).G N ω i j = 0)
    (hΔ : ∀ i j, (M.Wb l).ΔW N ω i j = -η * σ i * τ j) :
    M.propFam N l ω = (fun _ => 0) ∧ M.ownFam N l ω = fun i =>
      (η * (M.Wb l).kf N * ∑ j, τ j * Ops.relu (M.a N ω l j + M.da N ω l 0 j)) * (-σ i) := by
  constructor
  · funext i
    simp [propFam, db, bdb, chgAt, linChg, Ops.linear_apply, LinLayer.W0', hW]
  · funext i
    have e : ∀ j, τ j * Ops.relu (M.a N ω l j + M.da N ω l 0 j)
        = τ j * M.bh l N ω (M.xs N ω l) j + τ j * M.bdh l N ω (M.xs N ω l) (M.ss N ω l) 0 j := fun j => by
      simp only [bdh, reluChg, bh, reluV, a, da]
      ring
    simp only [ownFam, db, bdb, chgAt, linChg, Ops.linear_apply, LinLayer.W0', hW, hG, hΔ, e, zero_mul,
      Finset.sum_const_zero, add_zero, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul, mul_add, add_mul]
    congr 1 <;> exact Finset.sum_congr rfl fun j _ => by ring

/-- **A prop change reads a normed vector**: with block l's gains (init maps gA, gB; the first layer's grown part tA)
    and ε ≥ 0, ms(db_l,P) ≤ 36 gB (gA + tA), whatever the stream's change. -/
theorem ms_db_prop_le (heps : 0 ≤ M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) : ms (n N) (M.db N ω l 2) ≤ 36 * (gB * (gA + tA)) := by
  obtain ⟨hA, hB⟩ := hg
  have hdu2 : M.du N ω l 2 = fun _ => 0 := normChg_ne M.eps _ _ (by decide)
  have hdu3 : ms (n N) (M.du N ω l 3) ≤ 4 := by
    have e : M.du N ω l 3 = fun i => Ops.rmsnorm M.eps (fun j => M.xs N ω l j + M.ss N ω l j) i
        - Ops.rmsnorm M.eps (M.xs N ω l) i := by
      funext i
      simp [du, bdu, normChg, inGrown]
    rw [e]
    have h1 := ms_sub_le (n N) (Ops.rmsnorm M.eps fun j => M.xs N ω l j + M.ss N ω l j) (Ops.rmsnorm M.eps (M.xs N ω l))
    have h2 := ms_rmsnorm_le (n N) M.eps heps (fun j => M.xs N ω l j + M.ss N ω l j)
    have h3 := ms_rmsnorm_le (n N) M.eps heps (M.xs N ω l)
    linarith
  have hda : ms (m N) (M.da N ω l 2) ≤ 3 * (gA * ms (n N) (M.du N ω l 2)) + 3 * (gA * ms (n N) (M.du N ω l 3)) ∧
      ms (m N) (M.da N ω l 3) ≤ 3 * (tA * ms (n N) (M.du N ω l 2)) + 3 * (tA * ms (n N) (M.du N ω l 3)) :=
    (ms_linChg_le _ _ _ _ (M.u N ω l) (M.du N ω l) gA sA tA hA.g0 hA.gs hA.gt).2.2
  have hdb : ms (n N) (M.db N ω l 2) ≤ 3 * (gB * ms (m N) (M.dh N ω l 2)) + 3 * (gB * ms (m N) (M.dh N ω l 3)) :=
    (ms_linChg_le _ _ _ _ (M.h N ω l) (M.dh N ω l) gB sB tB hB.g0 hB.gs hB.gt).2.2.1
  have h2 : ms (m N) (M.dh N ω l 2) ≤ ms (m N) (M.da N ω l 2) := ms_reluChg_le (M.a N ω l) (M.da N ω l) 2
  have h3 : ms (m N) (M.dh N ω l 3) ≤ ms (m N) (M.da N ω l 3) := ms_reluChg_le (M.a N ω l) (M.da N ω l) 3
  rw [hdu2, ms_zero'] at hda
  have a2 : ms (m N) (M.dh N ω l 2) ≤ 12 * gA := by
    have := mul_le_mul_of_nonneg_left hdu3 hA.n0
    linarith [hda.1]
  have a3 : ms (m N) (M.dh N ω l 3) ≤ 12 * tA := by
    have := mul_le_mul_of_nonneg_left hdu3 hA.nt
    linarith [hda.2]
  have b2 := mul_le_mul_of_nonneg_left a2 hB.n0
  have b3 := mul_le_mul_of_nonneg_left a3 hB.n0
  linarith

end PNNet

section Unstable

variable {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}

theorem ind_ss_sub (N : ℝ) (L : ℕ) :
    ((E N).indicator fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i))
      = fun ω => M.kres N ^ 2 * (E N).indicator (fun ω => ms (n N)
        (fun i => ∑ l ∈ range L, (M.propFam N l ω i + M.ownFam N l ω i))) ω := by
  funext ω
  by_cases h : ω ∈ E N
  · simp only [Set.indicator_of_mem h, ← ms_smul, M.ss_sub N ω L]
  · simp only [Set.indicator_of_notMem h, mul_zero]

/-- The stream change at one size: with the prop channel's scaled depth sum at most R (HDEPTH's additive form at this
    size) and the own changes' pooled off-diagonal cross sum at least F,
    k² F / 2 - R ≤ E[1_E ms(s_L - s_0)] ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0]. -/
theorem stream_change_ge {N : ℝ} {L : ℕ} (hp : PoolReg (E N) L (M.propFam N)) (ho : PoolReg (E N) L (M.ownFam N))
    (hIL : Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω L)))
    (hI0 : Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω 0))) {R F : ℝ}
    (hH : M.kres N ^ 2 * ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range L, M.db N ω l 2 i)) ω ≤ R)
    (hF : F ≤ poolX (E N) L (M.ownFam N) (M.ownFam N)) :
    M.kres N ^ 2 * F / 2 - R
        ≤ ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) ω ∧
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) ω
        ≤ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω L)) ω)
          + 2 * ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω 0)) ω := by
  have hsum := integrable_ind_ms_sum (hp.add ho)
  constructor
  · rw [ind_ss_sub, integral_const_mul]
    have h := mul_le_mul_of_nonneg_left (pool_sum_ge hp ho hF) (sq_nonneg (M.kres N))
    have e : poolQ (E N) L (M.propFam N)
        = ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range L, M.db N ω l 2 i)) ω := rfl
    rw [e] at h
    have e2 : poolQ (E N) L (fun l ω i => M.propFam N l ω i + M.ownFam N l ω i)
        = ∫ ω, (E N).indicator (fun ω => ms (n N)
          (fun i => ∑ l ∈ range L, (M.propFam N l ω i + M.ownFam N l ω i))) ω := rfl
    rw [e2] at h
    linarith
  · have hint : Integrable ((E N).indicator fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) := by
      rw [ind_ss_sub]
      exact hsum.const_mul _
    have i1 : Integrable fun ω => 2 * (E N).indicator (fun ω => ms (n N) (M.ss N ω L)) ω := hIL.const_mul 2
    have i2 : Integrable fun ω => 2 * (E N).indicator (fun ω => ms (n N) (M.ss N ω 0)) ω := hI0.const_mul 2
    have i12 : Integrable fun ω => 2 * (E N).indicator (fun ω => ms (n N) (M.ss N ω L)) ω
        + 2 * (E N).indicator (fun ω => ms (n N) (M.ss N ω 0)) ω := i1.add i2
    have h := integral_mono hint i12 fun ω => by
      by_cases h : ω ∈ E N
      · simp only [Set.indicator_of_mem h]
        exact ms_sub_le _ _ _
      · simp only [Set.indicator_of_notMem h, mul_zero, add_zero, le_refl]
    rw [integral_add i1 i2, integral_const_mul, integral_const_mul] at h
    exact h

end Unstable

end TensorEngine.Rules.TrainedDeep
