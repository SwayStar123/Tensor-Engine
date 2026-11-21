/- The instability of the alpha = 1/2 branch multiplier under a coherent own change, as the converse of `stream_half`.
   `prenorm_trained_half` bounds the model's stream change E[1_E ms s_L] at k² L = O(1) from HDEPTH (the prop channel's
   depth sum at most κ times its diagonal, read independent by `rules.depth_coherence`) and own changes of mean square
   O(1/L) (the depth^(-1/2) entries of `valsHalf`, read aligned). Here, for the same model (`PNNet`, `db`, `ss`):
   * `stream_change_ge`: under HDEPTH, k² (X_own / 2 - κ D_prop) ≤ E[1_E ms(s_L - s_0)] ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0],
     X_own the pooled off-diagonal cross sum of the blocks' own changes (shared + local + prop_grown);
   * `half_unstable`: if k² X_own is unbounded along the sizes, no constant bounds the stream change;
     `scaled_own_ge` gets that from k² L ≥ k0² > 0, a depth-free own energy per block (D_own ≥ d L) and a
     correlation floor X_own ≥ ρ0 (L - 1) D_own: then k² X_own ≥ ρ0 k0² d (L - 1);
   * `own_of_zero_last`, `pool_parallel`, `zero_last_stream_ge`: an exact finite-width instance with no limit: last init
     map zero, first step (no grown part) a rank-one sign step -η σ τ_lᵀ. Then prop = 0 and every block's own change
     is a positive multiple of -σ, so the floor holds with ρ0 = (κmin / κmax)²; `zl_unstable` is such a network on a
     growing depth ray (width 1, deterministic), whose stream change is unbounded at k² L ≥ k0².
   * `stream_proj_ge` (one draw, no pooling): if every block's total change has cross(w, ·) ≥ a ≥ 0 for one vector
     w, then k² (L a)² ≤ ms w · ms(s_L - s_0).
   The pooled Gram identity Q = D + X is claims.EQUICORRELATED_SUM (`rules._effective_count`'s source) applied per
   coordinate (`equicorrelated_ms`, `pool_gram`). Scope: `db`, `ss` are the engine's channel decomposition of the
   change, not the executed trained network. The floor is a hypothesis except in the zero-last-map instance. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Sums
import TensorEngine.Proofs.TrainedDeep.Net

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

/-- Vectors measurable and bounded in mean square on a measurable event are regular. -/
theorem poolReg_of_bound [IsFiniteMeasure (volume : Measure α)] (hE : MeasurableSet E)
    (hm : ∀ l < j, AEStronglyMeasurable (v l) volume) {B : ℝ} (hB : ∀ ω ∈ E, ∀ l < j, ms n (v l ω) ≤ B) :
    PoolReg E j v := fun l hl i => by
  have hc : AEStronglyMeasurable (fun ω => v l ω i) volume := (continuous_apply i).comp_aestronglyMeasurable (hm l hl)
  refine MemLp.of_bound (hc.indicator hE) (Real.sqrt (n * B)) (ae_of_all _ fun ω => ?_)
  by_cases h : ω ∈ E
  · rw [Set.indicator_of_mem h, Real.norm_eq_abs]
    refine Real.abs_le_sqrt ?_
    have hn : (0 : ℝ) < n := by exact_mod_cast i.pos
    have h1 : v l ω i ^ 2 ≤ ∑ k, v l ω k ^ 2 :=
      Finset.single_le_sum (f := fun k => v l ω k ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
    have h2 : (∑ k, v l ω k ^ 2) = n * ms n (v l ω) := by
      simp only [ms, Ops.meanSquare_eq]
      field_simp
    have h3 := hB ω h l hl
    nlinarith
  · rw [Set.indicator_of_notMem h, norm_zero]
    exact Real.sqrt_nonneg _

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

/-- **A coherent part forces the sum**: if a's depth sum is at most κ times its diagonal (HDEPTH's inequality) and
    b's pooled off-diagonal cross sum is at least F, then Q_(a+b) ≥ F / 2 - κ D_a. -/
theorem pool_sum_ge [IsProbabilityMeasure (volume : Measure α)] {a b : ℕ → α → Fin n → ℝ} (ha : PoolReg E j a)
    (hb : PoolReg E j b) {κ F : ℝ} (hH : poolQ E j a ≤ κ * poolD E j a) (hF : F ≤ poolX E j b b) :
    F / 2 - κ * poolD E j a ≤ poolQ E j (fun l ω i => a l ω i + b l ω i) := by
  have h1 := (pool_gram hb).1
  have h2 := poolQ_le_two ha hb
  have h3 := poolD_nonneg E j b
  linarith

/-- **Parallel vectors are coherent**: if on E every v_l is c_l σ with κmin ≤ c_l ≤ κmax, 0 < κmin, and
    s = E[1_E ms σ], then X ≥ κmin² s L (L - 1), κmin² s L ≤ D ≤ κmax² s L, so X ≥ (κmin / κmax)² (L - 1) D. -/
theorem pool_parallel {L : ℕ} (hv : PoolReg E L v) {σ : α → Fin n → ℝ} {c : ℕ → α → ℝ} {κmin κmax : ℝ}
    (hσ : Integrable (E.indicator fun ω => ms n (σ ω))) (hpar : ∀ ω ∈ E, ∀ l < L, v l ω = fun i => c l ω * σ ω i)
    (hmin : 0 < κmin) (hc : ∀ ω ∈ E, ∀ l < L, κmin ≤ c l ω ∧ c l ω ≤ κmax) :
    κmin ^ 2 * (∫ ω, E.indicator (fun ω => ms n (σ ω)) ω) * L * ((L : ℝ) - 1) ≤ poolX E L v v ∧
      κmin ^ 2 * (∫ ω, E.indicator (fun ω => ms n (σ ω)) ω) * L ≤ poolD E L v ∧
      poolD E L v ≤ κmax ^ 2 * (∫ ω, E.indicator (fun ω => ms n (σ ω)) ω) * L ∧
      (κmin / κmax) ^ 2 * ((L : ℝ) - 1) * poolD E L v ≤ poolX E L v v := by
  set s := ∫ ω, E.indicator (fun ω => ms n (σ ω)) ω with hs
  have hs0 : 0 ≤ s := integral_nonneg fun _ => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) _
  have hcr : ∀ l < L, ∀ l' < L, κmin ^ 2 * s ≤ ∫ ω, E.indicator (fun ω => crossN (v l ω) (v l' ω)) ω := by
    intro l hl l' hl'
    rw [hs, ← integral_const_mul]
    refine integral_mono (hσ.const_mul _) (integrable_ind_crossN (hv l hl) (hv l' hl')) fun ω => ?_
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h, hpar ω h l hl, hpar ω h l' hl']
      have e : crossN (fun i => c l ω * σ ω i) (fun i => c l' ω * σ ω i) = c l ω * c l' ω * ms n (σ ω) := by
        simp only [crossN, ms, Ops.meanSquare_eq, Finset.mul_sum, ← Finset.sum_div, mul_div_assoc']
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [e]
      have h1 := (hc ω h l hl).1
      have h2 := (hc ω h l' hl').1
      have h3 : κmin ^ 2 ≤ c l ω * c l' ω := by nlinarith
      exact mul_le_mul_of_nonneg_right h3 (ms_nonneg _ _)
    · simp only [Set.indicator_of_notMem h, mul_zero, le_refl]
  have hdi : ∀ l < L, κmin ^ 2 * s ≤ ∫ ω, E.indicator (fun ω => ms n (v l ω)) ω ∧
      ∫ ω, E.indicator (fun ω => ms n (v l ω)) ω ≤ κmax ^ 2 * s := by
    intro l hl
    have hpt : ∀ ω ∈ E, κmin ^ 2 * ms n (σ ω) ≤ ms n (v l ω) ∧ ms n (v l ω) ≤ κmax ^ 2 * ms n (σ ω) := fun ω h => by
      rw [hpar ω h l hl, ms_smul]
      obtain ⟨h1, h2⟩ := hc ω h l hl
      have hm := ms_nonneg n (σ ω)
      constructor <;> refine mul_le_mul_of_nonneg_right ?_ hm <;> nlinarith
    constructor
    · rw [hs, ← integral_const_mul]
      refine integral_mono (hσ.const_mul _) (integrable_ind_ms hv hl) fun ω => ?_
      by_cases h : ω ∈ E
      · simp only [Set.indicator_of_mem h]
        exact (hpt ω h).1
      · simp only [Set.indicator_of_notMem h, mul_zero, le_refl]
    · rw [hs, ← integral_const_mul]
      refine integral_mono (integrable_ind_ms hv hl) (hσ.const_mul _) fun ω => ?_
      by_cases h : ω ∈ E
      · simp only [Set.indicator_of_mem h]
        exact (hpt ω h).2
      · simp only [Set.indicator_of_notMem h, mul_zero, le_refl]
  have hX : κmin ^ 2 * s * L * ((L : ℝ) - 1) ≤ poolX E L v v := by
    have hle : ∑ l ∈ range L, ∑ l' ∈ range L, (if l = l' then 0 else κmin ^ 2 * s) ≤ poolX E L v v := by
      refine Finset.sum_le_sum fun l hl => Finset.sum_le_sum fun l' hl' => ?_
      split_ifs
      · exact le_rfl
      · exact hcr l (Finset.mem_range.1 hl) l' (Finset.mem_range.1 hl')
    rw [sum_offdiag_range] at hle
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hle
    linarith
  have hD1 : κmin ^ 2 * s * L ≤ poolD E L v := by
    have := Finset.sum_le_sum fun l (hl : l ∈ range L) => (hdi l (Finset.mem_range.1 hl)).1
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
    unfold poolD
    linarith
  have hD2 : poolD E L v ≤ κmax ^ 2 * s * L := by
    have := Finset.sum_le_sum fun l (hl : l ∈ range L) => (hdi l (Finset.mem_range.1 hl)).2
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
    unfold poolD
    linarith
  refine ⟨hX, hD1, hD2, ?_⟩
  rcases Nat.eq_zero_or_pos L with h0 | hL
  · subst h0
    simp [poolX, poolD]
  have hL1 : (0 : ℝ) ≤ (L : ℝ) - 1 := by
    have : (1 : ℝ) ≤ L := by exact_mod_cast hL
    linarith
  by_cases hmax : 0 < κmax
  swap
  · rw [not_lt] at hmax
    have hs' : s = 0 := by
      rw [hs]
      refine integral_eq_zero_of_ae (ae_of_all _ fun ω => ?_)
      by_cases h : ω ∈ E
      · have := hc ω h 0 hL
        linarith
      · simp [Set.indicator_of_notMem h]
    have hD0 : poolD E L v = 0 := by
      rw [hs'] at hD2
      have := poolD_nonneg E L v
      linarith
    rw [hs'] at hX
    rw [hD0]
    linarith
  calc (κmin / κmax) ^ 2 * ((L : ℝ) - 1) * poolD E L v
      ≤ (κmin / κmax) ^ 2 * ((L : ℝ) - 1) * (κmax ^ 2 * s * L) :=
        mul_le_mul_of_nonneg_left hD2 (mul_nonneg (sq_nonneg _) hL1)
    _ = κmin ^ 2 * s * L * ((L : ℝ) - 1) := by
        field_simp
    _ ≤ _ := hX

end Pooled

/-! ### the pre-norm stack -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- The blocks' changes through their init maps (channel prop): the family HDEPTH is about. -/
noncomputable def propFam (N : ℝ) : ℕ → Ω N → Fin (n N) → ℝ := fun l ω => M.db N ω l 2

/-- The blocks' own changes: their updates and the grown maps' parts (shared + local + prop_grown), which
    `rules.depth_coherence` reads aligned. -/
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

/-- **A zero last init map with a rank-one sign step**: if block l's second layer has W0 = 0, no grown part (the first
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

/-- **The stream change under a coherent own channel, at one size**: with HDEPTH's inequality for the prop channel
    (constant κ) and the own changes' pooled off-diagonal cross sum at least F,
    k² (F / 2 - κ D_prop) ≤ E[1_E ms(s_L - s_0)] ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0]. -/
theorem stream_change_ge {N : ℝ} {L : ℕ} (hp : PoolReg (E N) L (M.propFam N)) (ho : PoolReg (E N) L (M.ownFam N))
    (hIL : Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω L)))
    (hI0 : Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω 0))) {κ F : ℝ}
    (hH : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range L, M.db N ω l 2 i)) ω
      ≤ κ * ∑ l ∈ range L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω)
    (hF : F ≤ poolX (E N) L (M.ownFam N) (M.ownFam N)) :
    M.kres N ^ 2 * (F / 2 - κ * poolD (E N) L (M.propFam N))
        ≤ ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) ω ∧
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) ω
        ≤ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω L)) ω)
          + 2 * ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω 0)) ω := by
  have hsum := integrable_ind_ms_sum (hp.add ho)
  constructor
  · rw [ind_ss_sub, integral_const_mul]
    exact mul_le_mul_of_nonneg_left (pool_sum_ge hp ho hH hF) (sq_nonneg _)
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

/-- **The projection form, at one draw**: if every block's total change has normalised inner product at least a ≥ 0
    with one vector w, then k² (L a)² ≤ ms w · ms(s_L - s_0). No pooling and no HDEPTH; at k² L ≥ k0² the stream
    change is at least k0² L a² / ms w. -/
theorem stream_proj_ge (M : PNNet Ω d0 n m d3) (N : ℝ) (ω : Ω N) (L : ℕ) (w : Fin (n N) → ℝ) {a : ℝ} (ha : 0 ≤ a)
    (h : ∀ l < L, a ≤ crossN w (fun i => M.propFam N l ω i + M.ownFam N l ω i)) :
    M.kres N ^ 2 * (L * a) ^ 2 ≤ ms (n N) w * ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i) := by
  have e : crossN w (fun i => M.ss N ω L i - M.ss N ω 0 i)
      = M.kres N * ∑ l ∈ range L, crossN w (fun i => M.propFam N l ω i + M.ownFam N l ω i) := by
    rw [M.ss_sub N ω L]
    simp only [crossN]
    rw [← Finset.sum_div, ← mul_div_assoc]
    congr 1
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.mul_sum]
    ring
  have hs : (L : ℝ) * a ≤ ∑ l ∈ range L, crossN w (fun i => M.propFam N l ω i + M.ownFam N l ω i) := by
    have := Finset.sum_le_sum fun l (hl : l ∈ range L) => h l (Finset.mem_range.1 hl)
    simpa using this
  have hcs : crossN w (fun i => M.ss N ω L i - M.ss N ω 0 i) ^ 2
      ≤ ms (n N) w * ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i) := by
    simp only [crossN, ms, Ops.meanSquare_eq]
    rw [div_pow, div_mul_div_comm, ← pow_two]
    exact div_le_div_of_nonneg_right (Finset.sum_mul_sq_le_sq_mul_sq _ _ _) (by positivity)
  rw [e, mul_pow] at hcs
  have hLa : 0 ≤ (L : ℝ) * a := by positivity
  have := pow_le_pow_left₀ hLa hs 2
  nlinarith [sq_nonneg (M.kres N)]

/-- A depth-free own change with a correlation floor at the alpha = 1/2 multiplier: k² L ≥ k0², D_own ≥ d L and
    X_own ≥ ρ0 (L - 1) D_own give k² X_own ≥ ρ0 k0² d (L - 1). -/
theorem scaled_own_ge {N : ℝ} {L : ℕ} (hL : 1 ≤ L) {k0 d ρ0 : ℝ} (hρ : 0 ≤ ρ0)
    (hk : k0 ^ 2 ≤ M.kres N ^ 2 * L) (hd : d * L ≤ poolD (E N) L (M.ownFam N))
    (hfl : ρ0 * ((L : ℝ) - 1) * poolD (E N) L (M.ownFam N) ≤ poolX (E N) L (M.ownFam N) (M.ownFam N)) (hd0 : 0 ≤ d) :
    ρ0 * k0 ^ 2 * d * ((L : ℝ) - 1) ≤ M.kres N ^ 2 * poolX (E N) L (M.ownFam N) (M.ownFam N) := by
  have hL1 : (0 : ℝ) ≤ (L : ℝ) - 1 := by
    have : (1 : ℝ) ≤ L := by exact_mod_cast hL
    linarith
  have h1 : ρ0 * ((L : ℝ) - 1) * (d * L) ≤ poolX (E N) L (M.ownFam N) (M.ownFam N) :=
    (mul_le_mul_of_nonneg_left hd (mul_nonneg hρ hL1)).trans hfl
  have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg (M.kres N))
  have h3 : ρ0 * d * ((L : ℝ) - 1) * k0 ^ 2 ≤ ρ0 * d * ((L : ℝ) - 1) * (M.kres N ^ 2 * L) :=
    mul_le_mul_of_nonneg_left hk (mul_nonneg (mul_nonneg hρ hd0) hL1)
  nlinarith

/-- **The alpha = 1/2 multiplier is unstable under a coherent own channel**: under HDEPTH (`PNHalf0.hdepth`, constant
    κ) with the prop channel's scaled diagonal k² κ D_prop bounded by P, if the own changes' scaled off-diagonal cross
    sum k² X_own is unbounded along the sizes, no constant bounds E[1_E ms s_L] and E[1_E ms s_0] at every size: the
    conclusion of `prenorm_trained_half` for the stream fails. -/
theorem half_unstable (hp : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.propFam N))
    (ho : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.ownFam N))
    (hIL : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω (Lb N))))
    (hI0 : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω 0))) {κ P : ℝ}
    (hdepth : ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
        ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω)
    (hP : ∀ N : ℝ, 1 ≤ N → M.kres N ^ 2 * (κ * poolD (E N) (Lb N) (M.propFam N)) ≤ P)
    (hgrow : ∀ B : ℝ, ∃ N : ℝ, 1 ≤ N ∧
      B ≤ M.kres N ^ 2 * poolX (E N) (Lb N) (M.ownFam N) (M.ownFam N)) :
    ¬ ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → EQT E (fun N ω => M.ss N ω (Lb N)) N ≤ C ∧ EQT E (fun N ω => M.ss N ω 0) N ≤ C := by
  rintro ⟨C, hC⟩
  obtain ⟨N, hN, hB⟩ := hgrow (2 * (4 * C + P) + 1)
  obtain ⟨h1, h2⟩ := stream_change_ge (hp N hN) (ho N hN) (hIL N hN) (hI0 N hN) (hdepth N hN (Lb N) le_rfl) le_rfl
  obtain ⟨hC1, hC2⟩ := hC N hN
  have hP' := hP N hN
  simp only [EQT] at hC1 hC2
  nlinarith

/-- The zero-last-map class at one size: every block's second layer has W0 = 0, no grown part and step -η σ τ_lᵀ on E,
    with κmin ≤ c_l = η k_B Σ_j τ_l,j relu(a_l + da_l,S)_j ≤ κmax, 0 < κmin. Then the prop channel vanishes (regular,
    every prefix sum zero) and the own changes' pooled off-diagonal sum is at least κmin² E[1_E ms σ] L (L - 1). -/
theorem zero_last_pool {N : ℝ} {L : ℕ} (ho : PoolReg (E N) L (M.ownFam N)) {η κmin κmax : ℝ}
    {σ : Ω N → Fin (n N) → ℝ} {τ : ℕ → Ω N → Fin (m N) → ℝ}
    (hσ : Integrable ((E N).indicator fun ω => ms (n N) (σ ω)))
    (hW : ∀ ω ∈ E N, ∀ l < L, ∀ i j, (M.Wb l).W0 N i j ω = 0)
    (hG : ∀ ω ∈ E N, ∀ l < L, ∀ i j, (M.Wb l).G N ω i j = 0)
    (hΔ : ∀ ω ∈ E N, ∀ l < L, ∀ i j, (M.Wb l).ΔW N ω i j = -η * σ ω i * τ l ω j) (hmin : 0 < κmin)
    (hc : ∀ ω ∈ E N, ∀ l < L,
      κmin ≤ η * (M.Wb l).kf N * ∑ j, τ l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j) ∧
        η * (M.Wb l).kf N * ∑ j, τ l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j) ≤ κmax) :
    PoolReg (E N) L (M.propFam N) ∧ poolD (E N) L (M.propFam N) = 0 ∧
      (∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω = 0) ∧
      κmin ^ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (σ ω)) ω) * L * ((L : ℝ) - 1)
        ≤ poolX (E N) L (M.ownFam N) (M.ownFam N) := by
  have e : (fun ω => ms (n N) (fun i => -σ ω i)) = fun ω => ms (n N) (σ ω) := by
    funext ω
    have := ms_smul (n N) (-1) (σ ω)
    simp only [neg_one_mul] at this
    rw [this]
    ring
  have hσ' : Integrable ((E N).indicator fun ω => ms (n N) (fun i => -σ ω i)) := by rwa [e]
  have hpz : ∀ ω ∈ E N, ∀ l < L, M.propFam N l ω = fun _ => 0 := fun ω h l hl =>
    (M.own_of_zero_last (hW ω h l hl) (hG ω h l hl) (hΔ ω h l hl)).1
  have hX := (pool_parallel (σ := fun ω i => -σ ω i)
    (c := fun l ω => η * (M.Wb l).kf N * ∑ j, τ l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j)) ho hσ'
    (fun ω h l hl => (M.own_of_zero_last (hW ω h l hl) (hG ω h l hl) (hΔ ω h l hl)).2) hmin hc).1
  rw [e] at hX
  refine ⟨fun l hl i => ?_, ?_, fun j hj => ?_, hX⟩
  · have e0 : ((E N).indicator fun ω => M.propFam N l ω i) = fun _ => 0 := by
      funext ω
      by_cases h : ω ∈ E N
      · simp [Set.indicator_of_mem h, hpz ω h l hl]
      · simp [Set.indicator_of_notMem h]
    rw [e0]
    exact MemLp.zero
  · refine Finset.sum_eq_zero fun l hl => integral_eq_zero_of_ae (ae_of_all _ fun ω => ?_)
    by_cases h : ω ∈ E N
    · simp [Set.indicator_of_mem h, hpz ω h l (Finset.mem_range.1 hl), ms_zero']
    · simp [Set.indicator_of_notMem h]
  · refine integral_eq_zero_of_ae (ae_of_all _ fun ω => ?_)
    by_cases h : ω ∈ E N
    · have e0 : (fun i => ∑ l ∈ range j, M.db N ω l 2 i) = fun _ => 0 := by
        funext i
        exact Finset.sum_eq_zero fun l hl => congrFun (hpz ω h l (by have := Finset.mem_range.1 hl; omega)) i
      simp [Set.indicator_of_mem h, e0, ms_zero']
    · simp [Set.indicator_of_notMem h]

/-- **`half_unstable` on the zero-last-map class**: any `PNNet` (any width, random first layers) whose blocks'
    second layers have, on E at every size, W0 = 0, no grown part and step -η σ τ_lᵀ with amplitudes in a band
    κmin ≤ c_l ≤ κmax (0 < κmin), E[1_E ms σ] ≥ s0 > 0, k² L ≥ k0² > 0 and unbounded depth has no uniform bound on
    E[1_E ms s_L] and E[1_E ms s_0]. HDEPTH holds with κ = 0 (prop = 0); the rank-one step is a hypothesis. -/
theorem zero_last_half_unstable (ho : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.ownFam N))
    (hIL : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω (Lb N))))
    (hI0 : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω 0))) {η : ℝ → ℝ}
    {κmin κmax s0 k0 : ℝ} {σ : ∀ N, Ω N → Fin (n N) → ℝ} {τ : ∀ N, ℕ → Ω N → Fin (m N) → ℝ}
    (hσ : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (σ N ω)))
    (hs : ∀ N : ℝ, 1 ≤ N → s0 ≤ ∫ ω, (E N).indicator (fun ω => ms (n N) (σ N ω)) ω) (hs0 : 0 < s0)
    (hW : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N, ∀ i j, (M.Wb l).W0 N i j ω = 0)
    (hG : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N, ∀ i j, (M.Wb l).G N ω i j = 0)
    (hΔ : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N, ∀ i j, (M.Wb l).ΔW N ω i j = -η N * σ N ω i * τ N l ω j)
    (hmin : 0 < κmin)
    (hc : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N,
      κmin ≤ η N * (M.Wb l).kf N * ∑ j, τ N l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j) ∧
        η N * (M.Wb l).kf N * ∑ j, τ N l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j) ≤ κmax)
    (hk0 : 0 < k0) (hk : ∀ N : ℝ, 1 ≤ N → k0 ^ 2 ≤ M.kres N ^ 2 * Lb N) (hLb : ∀ B : ℝ, ∃ N : ℝ, 1 ≤ N ∧ B ≤ Lb N) :
    ¬ ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → EQT E (fun N ω => M.ss N ω (Lb N)) N ≤ C ∧ EQT E (fun N ω => M.ss N ω 0) N ≤ C := by
  have hz := fun N (hN : 1 ≤ N) =>
    zero_last_pool (ho N hN) (hσ N hN) (hW N hN) (hG N hN) (hΔ N hN) hmin (hc N hN)
  refine half_unstable (κ := 0) (P := 0) (fun N hN => (hz N hN).1) ho hIL hI0
    (fun N hN j hj => by rw [(hz N hN).2.2.1 j hj, zero_mul]) (fun N hN => by rw [zero_mul, mul_zero]) fun B => ?_
  have hpos : 0 < k0 ^ 2 * κmin ^ 2 * s0 := by positivity
  obtain ⟨N, hN, hB⟩ := hLb (|B| / (k0 ^ 2 * κmin ^ 2 * s0) + 1)
  refine ⟨N, hN, ?_⟩
  have hX := (hz N hN).2.2.2
  have hL1 : |B| ≤ ((Lb N : ℝ) - 1) * (k0 ^ 2 * κmin ^ 2 * s0) := by
    have := mul_le_mul_of_nonneg_right hB hpos.le
    have e : (|B| / (k0 ^ 2 * κmin ^ 2 * s0) + 1) * (k0 ^ 2 * κmin ^ 2 * s0) = |B| + k0 ^ 2 * κmin ^ 2 * s0 := by
      field_simp
    linarith
  have hL0 : (0 : ℝ) ≤ (Lb N : ℝ) - 1 := by
    by_contra hlt
    rw [not_le] at hlt
    have := abs_nonneg B
    nlinarith
  have h1 : κmin ^ 2 * s0 * (Lb N * ((Lb N : ℝ) - 1)) ≤ poolX (E N) (Lb N) (M.ownFam N) (M.ownFam N) := by
    have : κmin ^ 2 * s0 * (Lb N * ((Lb N : ℝ) - 1))
        ≤ κmin ^ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (σ N ω)) ω) * (Lb N * ((Lb N : ℝ) - 1)) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hs N hN) (sq_nonneg _))
        (mul_nonneg (Nat.cast_nonneg _) hL0)
    linarith
  have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg (M.kres N))
  have h3 : k0 ^ 2 * (κmin ^ 2 * s0 * ((Lb N : ℝ) - 1)) ≤ M.kres N ^ 2 * Lb N * (κmin ^ 2 * s0 * ((Lb N : ℝ) - 1)) :=
    mul_le_mul_of_nonneg_right (hk N hN) (by positivity)
  have := le_abs_self B
  nlinarith

end Unstable

/-! ### a zero-last-map network on a depth ray -/

section ZeroLast

variable (Ω)

/-- Width 1, input 1, every init entry 1 except the blocks' second layers (0), no grown parts, the only step the
    blocks' second layers' -1 (the sign step -η σ τᵀ at η = σ = τ = 1), ε = 1, any branch multiplier k. -/
noncomputable def zlNet (k : ℝ → ℝ) : PNNet Ω (fun _ => 1) (fun _ => 1) (fun _ => 1) (fun _ => 1) where
  X0 := fun _ _ _ => 1
  We := ⟨fun _ => 1, fun _ => 1, fun _ _ _ _ => 1, fun _ _ _ _ => 0, fun _ _ _ _ => 0⟩
  Wa := fun _ => ⟨fun _ => 1, fun _ => 1, fun _ _ _ _ => 1, fun _ _ _ _ => 0, fun _ _ _ _ => 0⟩
  Wb := fun _ => ⟨fun _ => 1, fun _ => 1, fun _ _ _ _ => 0, fun _ _ _ _ => 0, fun _ _ _ _ => -1⟩
  Wo := ⟨fun _ => 1, fun _ => 1, fun _ _ _ _ => 1, fun _ _ _ _ => 0, fun _ _ _ _ => 0⟩
  kres := k
  eps := 1

/-- The blocks' common coefficient: relu of the normalised stream entry. -/
noncomputable def zlC : ℝ := Ops.relu (Ops.rmsnorm 1 (fun _ : Fin 1 => (1 : ℝ)) 0)

theorem zlC_pos : 0 < zlC := by
  have h : (0 : ℝ) < Ops.rmsnorm 1 (fun _ : Fin 1 => (1 : ℝ)) 0 := by
    rw [Ops.rmsnorm_apply]
    have : (0 : ℝ) < Ops.meanSquare 1 (fun _ : Fin 1 => (1 : ℝ)) + 1 := by
      have := Ops.meanSquare_nonneg 1 (fun _ : Fin 1 => (1 : ℝ))
      linarith
    positivity
  unfold zlC Ops.relu
  rw [max_eq_left h.le]
  exact h

variable {Ω} (k : ℝ → ℝ) (N : ℝ) (ω : Ω N)

theorem zl_xs (l : ℕ) : (zlNet Ω k).xs N ω l = fun _ => 1 := by
  rw [PNNet.xs_eq]
  funext i
  simp [PNNet.xs, PNNet.state, PNNet.emb, PNNet.b, PNNet.bb, PNNet.linAt, Ops.linear_apply, LinLayer.W0', zlNet]

theorem zl_ss0 : (zlNet Ω k).ss N ω 0 = fun _ => 0 := by
  funext i
  simp [PNNet.ss, PNNet.state, PNNet.demb, PNNet.chgAt, linChg, propSum, Ops.linear_apply, LinLayer.W0', zlNet]

theorem zl_coef (l : ℕ) :
    (1 : ℝ) * ((zlNet Ω k).Wb l).kf N * ∑ j, (1 : ℝ) * Ops.relu ((zlNet Ω k).a N ω l j + (zlNet Ω k).da N ω l 0 j)
      = zlC := by
  have hda : ∀ j, (zlNet Ω k).da N ω l 0 j = 0 := fun j => by
    simp [PNNet.da, PNNet.bda, PNNet.chgAt, linChg, Ops.linear_apply, zlNet]
  have ha : ∀ j, (zlNet Ω k).a N ω l j = Ops.rmsnorm 1 (fun _ : Fin 1 => (1 : ℝ)) 0 := fun j => by
    have hx := zl_xs k N ω l
    simp only [PNNet.a, PNNet.ba, PNNet.bu, PNNet.linAt, hx, Ops.linear_apply, LinLayer.W0']
    simp [zlNet]
  simp only [hda, ha, add_zero]
  simp [zlNet, zlC]

theorem zl_fam (l : ℕ) : (zlNet Ω k).propFam N l ω = (fun _ => 0) ∧
    (zlNet Ω k).ownFam N l ω = fun _ => zlC * (-1) := by
  obtain ⟨h1, h2⟩ := (zlNet Ω k).own_of_zero_last (N := N) (ω := ω) (l := l) (η := 1) (σ := fun _ => 1)
    (τ := fun _ => 1) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => by simp [zlNet])
  refine ⟨h1, ?_⟩
  rw [h2, zl_coef]

theorem zl_ss (L : ℕ) : (zlNet Ω k).ss N ω L = fun _ => k N * ∑ _l ∈ range L, (0 + zlC * (-1)) := by
  have h := (zlNet Ω k).ss_sub N ω L
  simp only [zl_ss0, sub_zero, (zl_fam k N ω _).1, (zl_fam k N ω _).2] at h
  exact h

/-- A sanity instance of `zero_last_half_unstable` (deterministic, width 1, so one point in law): its hypotheses are
    jointly satisfiable on any depth ray with k² L ≥ k0² > 0. -/
theorem zl_unstable {k0 : ℝ} (hk0 : 0 < k0) {Lb : ℝ → ℕ} (hk : ∀ N : ℝ, 1 ≤ N → k0 ^ 2 ≤ k N ^ 2 * Lb N)
    (hLb : ∀ B : ℝ, ∃ N : ℝ, 1 ≤ N ∧ B ≤ Lb N) :
    ¬ ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → EQT (fun _ => Set.univ) (fun N ω => (zlNet Ω k).ss N ω (Lb N)) N ≤ C ∧
      EQT (fun _ => Set.univ) (fun N ω => (zlNet Ω k).ss N ω 0) N ≤ C := by
  refine zero_last_half_unstable (M := zlNet Ω k) (E := fun _ => Set.univ) (η := fun _ => 1) (κmin := zlC)
    (κmax := zlC) (s0 := 1) (σ := fun _ _ _ => 1) (τ := fun _ _ _ _ => 1) (fun N _ l _ i => ?_) (fun N _ => ?_)
    (fun N _ => ?_) (fun N _ => ?_) (fun N _ => ?_) one_pos (fun _ _ _ _ _ _ _ _ => rfl)
    (fun _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ => by simp [zlNet]) zlC_pos
    (fun N _ ω _ l _ => by rw [zl_coef]; exact ⟨le_rfl, le_rfl⟩) hk0 hk hLb
  · simp only [Set.indicator_univ, (zl_fam k N _ l).2]
    exact memLp_const _
  · simp only [Set.indicator_univ, zl_ss]
    exact integrable_const _
  · simp only [Set.indicator_univ, zl_ss0]
    exact integrable_const _
  · simp only [Set.indicator_univ]
    exact integrable_const _
  · simp [ms, Ops.meanSquare_eq]

end ZeroLast

end TensorEngine.Rules.TrainedDeep
