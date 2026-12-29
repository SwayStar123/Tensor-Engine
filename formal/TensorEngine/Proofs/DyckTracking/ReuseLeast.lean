/- P486 Corollary 2*(2)(a), pivots under reuse: the pivot is the least squared residual of the gate on the earlier
   inputs of its class; positivity of every pivot at one profile is independence of the gates modulo null sets of
   the row space, and that independence gives positivity at every profile. -/
import TensorEngine.Proofs.DyckTracking.ActLeb
import TensorEngine.Proofs.DyckTracking.GramFloor
import TensorEngine.Proofs.DyckTracking.HatChain

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (restrRow)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k j : ℕ} {U : Usage C M 0} {n : PosProfile C}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr

variable (U) in
/-- The gate of the instruction `a`, read on a row of length `k` (zero beyond the row). -/
def xg (k a : ℕ) (u : Row k) : ℝ := if h : a ≤ k then gate₀ U a (restrRow h u) else 0

lemma inpAt_eq_xg (k a : ℕ) : inpAt U n k a = xg U k a := by
  funext u
  by_cases ha : a ≤ k
  · simp only [inpAt_eq ha, xg, ha, dite_true]
  · simp [inpAt, inp, xg, ha]

variable (U) in
/-- The gates of the inputs of one matrix orientation among the first `k + 1`, as functions of the first `k` row
coordinates, are linearly independent modulo Lebesgue null sets of the row space. -/
def GateIndep (K : ℕ) : Prop :=
  ∀ k < K, ∀ s : Finset ℕ, (∀ a ∈ s, a ≤ k) → (∀ a ∈ s, ∀ b ∈ s, cl a = cl b) → ∀ v : ℕ → ℝ,
    (∀ᵐ u ∂actLeb (univ : Finset (Fin k)), ∑ a ∈ s, v a * xg U k a u = 0) → ∀ a ∈ s, v a = 0

variable (U n) in
/-- The coefficients of the residual of the gate `k` on the retained earlier inputs of its class. -/
def resVec (k : ℕ) (a : ℕ) : ℝ :=
  if a = k then 1 else if a ∈ U.skeleton.keep (moving U n) k (cl k) then
    - cStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (lawAt U n k) a else 0

omit [Fintype C] [Nonempty C] in
lemma mem_keep_lt {a : ℕ} (ha : a ∈ U.skeleton.keep (moving U n) k (cl k)) : a < k ∧ cl a = cl k := by
  obtain ⟨h1, h2, -⟩ := mem_retained_iff.1 ha
  exact ⟨h1, h2⟩

omit [Fintype C] [Nonempty C] in
lemma resStar_eq_sum {T : Finset ℕ} (hT : insert k (U.skeleton.keep (moving U n) k (cl k)) ⊆ T) (u : Row k) :
    resStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (lawAt U n k) u =
      ∑ a ∈ T, resVec U n k a * inpAt U n k a u := by
  have hkn : k ∉ U.skeleton.keep (moving U n) k (cl k) := fun hm => (mem_keep_lt hm).1.false
  have hout : ∀ a ∈ T, a ∉ insert k (U.skeleton.keep (moving U n) k (cl k)) →
      resVec U n k a * inpAt U n k a u = 0 := fun a _ ha => by
    simp only [mem_insert, not_or] at ha
    simp [resVec, ha.1, ha.2]
  rw [← sum_subset hT hout, sum_insert hkn]
  have h2 : ∀ a ∈ U.skeleton.keep (moving U n) k (cl k),
      resVec U n k a = - cStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (lawAt U n k) a :=
    fun a ha => by simp [resVec, (mem_keep_lt ha).1.ne, ha]
  rw [sum_congr rfl fun a ha => by rw [h2 a ha]]
  simp only [resVec, resStar, if_true, one_mul, neg_mul, sum_neg_distrib, sub_eq_add_neg]
  rfl

section Least

variable (h : FreeReusable U K)
include h

lemma integrable_inp_mul (hk : k < K) (a b : ℕ) :
    Integrable (fun u => inpAt U n k a u * inpAt U n k b u) (lawAt U n k) :=
  (population_inp_memLp h.borel (h.growth n) hk a).integrable_mul (population_inp_memLp h.borel (h.growth n) hk b)

/-- The pivot is the least squared residual of the gate on the earlier inputs of its class. -/
lemma pivot_le_integral_sq (hk : k < K) (S : Finset ℕ) (hS : ∀ a ∈ S, a < k ∧ cl a = cl k) (c : ℕ → ℝ) :
    pivot U n k ≤ ∫ u, (inpAt U n k k u - ∑ a ∈ S, c a * inpAt U n k a u) ^ 2 ∂lawAt U n k := by
  have hL := population_inp_memLp h.borel (h.growth n) hk
  set ν := lawAt U n k
  set Kp := U.skeleton.keep (moving U n) k (cl k) with hKp
  have hKS : ∀ a ∈ Kp, a < k ∧ cl a = cl k := fun a ha => mem_keep_lt ha
  set cs := cStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) ν
  set R : Row k → ℝ := resStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) ν with hR
  have hRe (u : Row k) : R u = inpAt U n k k u - ∑ a ∈ Kp, cs a * inpAt U n k a u := rfl
  have hRm : MemLp R 2 ν := (hL k).sub (memLp_finsetSum _ fun a _ => (hL a).const_mul _)
  set D : Row k → ℝ := fun u => ∑ a ∈ Kp, cs a * inpAt U n k a u - ∑ a ∈ S, c a * inpAt U n k a u with hD
  have hDm : MemLp D 2 ν := (memLp_finsetSum _ fun a _ => (hL a).const_mul _).sub
    (memLp_finsetSum _ fun a _ => (hL a).const_mul _)
  have hE (u : Row k) : inpAt U n k k u - ∑ a ∈ S, c a * inpAt U n k a u = R u + D u := by
    rw [hRe, hD]
    ring
  have horth (a : ℕ) (ha : a < k ∧ cl a = cl k) : ∫ u, inpAt U n k a u * R u ∂ν = 0 :=
    integral_inp_mul_resStar hL ha.1 ha.2
  have hXR (a : ℕ) : Integrable (fun u => inpAt U n k a u * R u) ν := (hL a).integrable_mul hRm
  have hRD : ∫ u, R u * D u ∂ν = 0 := by
    have e : (fun u => R u * D u) = fun u => ∑ a ∈ Kp, cs a * (inpAt U n k a u * R u) -
        ∑ a ∈ S, c a * (inpAt U n k a u * R u) := by
      funext u
      simp only [hD, mul_sub, mul_sum]
      congr 1 <;> exact sum_congr rfl fun a _ => by ring
    rw [e, integral_sub (integrable_finsetSum _ fun a _ => (hXR a).const_mul _)
      (integrable_finsetSum _ fun a _ => (hXR a).const_mul _),
      integral_finsetSum _ fun a _ => (hXR a).const_mul _, integral_finsetSum _ fun a _ => (hXR a).const_mul _,
      sum_eq_zero fun a ha => by rw [integral_const_mul, horth a (hKS a ha), mul_zero],
      sum_eq_zero fun a ha => by rw [integral_const_mul, horth a (hS a ha), mul_zero], sub_zero]
  have hpv : pivot U n k = ∫ u, R u ^ 2 ∂ν := rfl
  simp_rw [hE]
  have h1 : Integrable (fun u => R u ^ 2) ν := hRm.integrable_sq
  have h2 : Integrable (fun u => R u * D u) ν := hRm.integrable_mul hDm
  rw [hpv]
  calc ∫ u, R u ^ 2 ∂ν = ∫ u, (R u ^ 2 + 2 * (R u * D u)) ∂ν := by
        rw [integral_add h1 (h2.const_mul 2), integral_const_mul, hRD, mul_zero, add_zero]
    _ ≤ _ := integral_mono (h1.add (h2.const_mul 2)) (hRm.add hDm).integrable_sq fun u => by
        simp only [Pi.add_apply]
        nlinarith [sq_nonneg (D u)]

/-- The quadratic form of the inputs of a prefix does not depend on the later rows. -/
lemma integral_sq_sum_stage (hjk : j ≤ k) (hk : k < K) (T : Finset ℕ) (hT : ∀ a ∈ T, a ≤ j) (v : ℕ → ℝ) :
    ∫ u, (∑ a ∈ T, v a * inpAt U n k a u) ^ 2 ∂lawAt U n k =
      ∫ u, (∑ a ∈ T, v a * inpAt U n j a u) ^ 2 ∂lawAt U n j := by
  rw [integral_sq_sum fun a _ b _ => integrable_inp_mul h hk a b,
    integral_sq_sum fun a _ b _ => integrable_inp_mul h (hjk.trans_lt hk) a b]
  refine sum_congr rfl fun a ha => sum_congr rfl fun b hb => ?_
  congr 1
  exact (scaled_population_gram_stage h.borel hjk hk.le (hjk.trans_lt hk) (hT a ha) (hT b hb)).symm

/-- Independence of the gates gives a positive pivot after positive pivots. -/
theorem pivot_pos_of_gateIndep (hli : GateIndep U K) (hk : k < K) (hp : ∀ j < k, 0 < pivot U n j) :
    0 < pivot U n k := by
  refine (integral_nonneg fun _ => sq_nonneg _).lt_of_ne fun hz => ?_
  have hae := resStar_ae_zero (population_resStar_integrable h.borel (h.growth n) hk) hz.symm
  have heq := (lawAt_equiv_live h.toReusable hk.le n fun i hi => Or.inl (hp i hi)).2
  rw [show live U n k = univ from filter_true_of_mem fun i _ => hp i i.2] at heq
  have hc (x : ℕ) (hx : x ∈ insert k (U.skeleton.keep (moving U n) k (cl k))) : cl x = cl k :=
    (mem_insert.1 hx).elim (fun e => e ▸ rfl) fun hm => (mem_keep_lt hm).2
  have := hli k hk (insert k (U.skeleton.keep (moving U n) k (cl k)))
    (fun a ha => (mem_insert.1 ha).elim (fun e => e ▸ le_rfl) fun hm => (mem_keep_lt hm).1.le)
    (fun a ha b hb => by rw [hc a ha, hc b hb]) (resVec U n k) ?_ k (mem_insert_self _ _)
  · simp [resVec] at this
  filter_upwards [heq.ae_le hae] with u hu
  simp only [← inpAt_eq_xg (n := n)]
  rw [← resStar_eq_sum subset_rfl]
  exact hu

/-- Independence of the gates gives every pivot positive, at every profile. -/
theorem pivot_pos_all_of_gateIndep (hli : GateIndep U K) (n : PosProfile C) : ∀ j < K, 0 < pivot U n j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih => exact fun hj => pivot_pos_of_gateIndep h hli hj fun i hi => ih i hi (hi.trans hj)

/-- The positive-pivot members of any orientation are independent under the actual prefix law. -/
lemma positive_indep (hk : k < K) (s : Finset ℕ) (hsk : ∀ a ∈ s, a ≤ k)
    (hcl : ∀ a ∈ s, ∀ b ∈ s, cls U.skeleton.mat U.skeleton.tr a = cls U.skeleton.mat U.skeleton.tr b)
    (hp : ∀ a ∈ s, 0 < pivot U n a) (v : ℕ → ℝ)
    (hae : ∀ᵐ u ∂lawAt U n k, ∑ a ∈ s, v a * inpAt U n k a u = 0) : ∀ a ∈ s, v a = 0 := by
  intro a₀ ha₀
  by_contra hv0
  have hne : (s.filter fun a => v a ≠ 0).Nonempty := ⟨a₀, mem_filter.2 ⟨ha₀, hv0⟩⟩
  set j := (s.filter fun a => v a ≠ 0).max' hne
  obtain ⟨hjs, hvj⟩ := mem_filter.1 ((s.filter fun a => v a ≠ 0).max'_mem hne)
  have hmax : ∀ a ∈ s, j < a → v a = 0 := fun a ha hja => by
    by_contra hva
    exact absurd ((s.filter fun a => v a ≠ 0).le_max' a (mem_filter.2 ⟨ha, hva⟩)) (not_le.2 hja)
  have hjk : j ≤ k := hsk j hjs
  have hjK : j < K := hjk.trans_lt hk
  set T := s.filter (· ≤ j)
  have hsum (u : Row k) : ∑ a ∈ s, v a * inpAt U n k a u = ∑ a ∈ T, v a * inpAt U n k a u :=
    (sum_subset (filter_subset _ _) fun a ha hna => by
      rw [hmax a ha (not_le.1 fun hle => hna (mem_filter.2 ⟨ha, hle⟩)), zero_mul]).symm
  have hz : ∫ u, (∑ a ∈ T, v a * inpAt U n k a u) ^ 2 ∂lawAt U n k = 0 := by
    refine integral_eq_zero_of_ae ?_
    filter_upwards [hae] with u hu
    rw [← hsum, hu]
    simp
  have hTj : ∀ a ∈ T, a ≤ j := fun a ha => (mem_filter.1 ha).2
  rw [integral_sq_sum_stage h hjk hk T hTj] at hz
  have hjT : j ∈ T := mem_filter.2 ⟨hjs, le_rfl⟩
  have hle := pivot_le_integral_sq (n := n) h hjK (T.erase j) (fun a ha => by
    obtain ⟨hane, haT⟩ := mem_erase.1 ha
    exact ⟨lt_of_le_of_ne (hTj a haT) hane, hcl a (mem_filter.1 haT).1 j hjs⟩) fun a => - v a / v j
  have hvj' : v j ≠ 0 := hvj
  have hpt (u : Row j) : (∑ a ∈ T, v a * inpAt U n j a u) ^ 2 =
      v j ^ 2 * (inpAt U n j j u - ∑ a ∈ T.erase j, (- v a / v j) * inpAt U n j a u) ^ 2 := by
    rw [← add_sum_erase T _ hjT]
    simp only [neg_div, neg_mul, sum_neg_distrib, sub_neg_eq_add, div_mul_eq_mul_div, ← sum_div]
    field_simp
  simp_rw [hpt] at hz
  rw [integral_const_mul] at hz
  have := hp j hjs
  nlinarith [sq_pos_of_ne_zero hvj, mul_le_mul_of_nonneg_left hle (sq_nonneg (v j))]

/-- Positivity of every pivot at one profile is independence of the gates modulo null sets. -/
theorem gateIndep_of_pivot (hp : ∀ j < K, 0 < pivot U n j) : GateIndep U K := by
  intro k hk s hsk hcl v hae a₀ ha₀
  have hν := (lawAt_equiv_live h.toReusable hk.le n fun i hi => Or.inl (hp i (hi.trans hk))).1
  rw [show live U n k = univ from filter_true_of_mem fun i _ => hp i (i.2.trans hk)] at hν
  simp only [← inpAt_eq_xg (n := n)] at hae
  exact positive_indep h hk s hsk hcl (fun a ha => hp a ((hsk a ha).trans_lt hk)) v (hν.ae_le hae) a₀ ha₀

/-- **Corollary 2*(2)(a)**: positivity of every pivot at one profile gives positivity at every profile. -/
theorem reuse_all_profiles {n₀ : PosProfile C} (hp : ∀ j < K, 0 < pivot U n₀ j) (n : PosProfile C) :
    ∀ j < K, 0 < pivot U n j :=
  pivot_pos_all_of_gateIndep h (gateIndep_of_pivot h hp) n

end Least

end TensorEngine.DyckTracking
