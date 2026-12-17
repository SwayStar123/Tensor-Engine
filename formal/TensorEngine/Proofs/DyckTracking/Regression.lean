/- The existing Convention II population recursion on an executed simple prefix. -/
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedMomentFree
import TensorEngine.Proofs.DyckTracking.Paths
import TensorEngine.Proofs.DyckTracking.ThetaJet

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K L k t : ℕ} (U : Usage C M L)

def moving (n : PosProfile C) : Scales := ⟨1, fun k => U.edgeRatio k n⟩

abbrev lawAt (n : PosProfile C) (k : ℕ) := (U.skeleton.pop (moving U n) k).law
abbrev pivot (n : PosProfile C) (k : ℕ) := U.skeleton.pivot (moving U n) k
abbrev stein (n : PosProfile C) (k t : ℕ) := U.skeleton.stein (moving U n) k t
abbrev gate (k : ℕ) (u : Row k) (θ : Row L) := U.skeleton.gate k u θ

/-- A gate reads only the scalars executed by its own step. -/
lemma gate_visible (k : ℕ) (u : Row k) {θ θ' : Row L} (h : ∀ ℓ, U.skeleton.time ℓ ≤ k → θ ℓ = θ' ℓ) :
    gate U k u θ = gate U k u θ' :=
  congrArg (fun t => U.skeleton.φ k (_, t)) (funext fun j => h j.val j.property)

/-- The gate of a program without scalars. -/
abbrev gate₀ (U : Usage C M 0) (k : ℕ) (u : Row k) : ℝ := gate U k u 0

/-- The population scalars after the first `k` instructions. -/
abbrev thetaStar (n : PosProfile C) (k : ℕ) : Row L := (U.skeleton.pop (moving U n) k).θ

/-- Gates and moments have θ-jets, scalar maps are locally bounded, and reads cover the actual dependencies of the
gates: any reuse of matrices, simple or not. -/
structure Reusable (K : ℕ) : Prop where
  borel : U.skeleton.jointBorel K
  reads : ∀ k < K, ∀ (θ : Row L) (u v : Row k), (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) →
    gate U k u θ = gate U k v θ
  gate_jet : ∀ k < K, PolyJet (gate U k)
  moment_jet : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → PolyJet fun u θ => ψ (u, θ)
  map_bdd : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → LocBdd Φ

/-- Reusable, with every matrix orientation used at most once on the executed prefix. -/
structure Admissible (K : ℕ) : Prop extends Reusable U K where
  simple : simplePrefix U K

/-- Scalar maps with polynomial growth and polynomially bounded difference quotients: the hypothesis of the polynomial
size rates, in place of continuity at the centres. -/
def PolyMaps : Prop := ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → PolyLip Φ

/-- Scalars are never overwritten, so the norm of the population scalars grows with the prefix. -/
lemma norm_thetaStar_le (n : PosProfile C) {t k : ℕ} (htk : t ≤ k) : ‖thetaStar U n t‖ ≤ ‖thetaStar U n k‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => ?_
  by_cases hj : U.skeleton.time j ≤ t
  · have e : thetaStar U n k j = thetaStar U n t j := windowPopulation_slot_preserved (moving U n) htk j hj
    rw [← e]
    exact norm_le_pi_norm (thetaStar U n k) j
  · have e : thetaStar U n t j = 0 := windowPopulation_future_zero (moving U n) j (lt_of_not_ge hj)
    rw [e, norm_zero]
    exact norm_nonneg _

/-- A gate at a later population scalar vector is the gate at its own step's scalars. -/
lemma gate_thetaStar (n : PosProfile C) {t k : ℕ} (htk : t ≤ k) (u : Row t) :
    gate U t u (thetaStar U n k) = gate U t u (thetaStar U n t) :=
  gate_visible U t u fun j hj => windowPopulation_slot_preserved (moving U n) htk j hj

def meanAt (n : PosProfile C) (k : ℕ) :=
  meanStar U.skeleton.mat U.skeleton.tr 1 (U.skeleton.freeze (moving U n)) (U.edgeRatio · n) (lawAt U n k)

def touched (k j : ℕ) : ℝ := if j ∈ U.reads k then 1 else 0

variable {U}

omit [Fintype C] [Nonempty C] in
lemma simplePrefix.no_same (hs : simplePrefix U K) (n : PosProfile C) (hk : k < K) :
    U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k) = ∅ := by
  refine eq_empty_of_forall_notMem fun j hj => ?_
  obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
  exact hl.ne (hs (hl.trans hk) hk he)

omit [Fintype C] [Nonempty C] in
lemma simplePrefix.residual (hs : simplePrefix U K) (n : PosProfile C) (hk : k < K) (u : Row k) :
    resStar U.skeleton.mat U.skeleton.tr (moving U n).σ (U.skeleton.freeze (moving U n)) (lawAt U n k) u =
      gate U k u (thetaStar U n k) := by
  change inp (moving U n).σ (U.skeleton.freeze (moving U n)) k k u - ∑ j ∈ U.skeleton.keep (moving U n) k
    (cls U.skeleton.mat U.skeleton.tr k), _ = _
  rw [hs.no_same n hk, sum_empty, sub_zero, inp, dite_eq_left le_rfl]
  change 1 * U.skeleton.freeze (moving U n) k u = _
  rw [one_mul]
  rfl

omit [Fintype C] [Nonempty C] in
lemma simplePrefix.pivot_eq (hs : simplePrefix U K) (n : PosProfile C) (hk : k < K) :
    pivot U n k = ∫ u, gate U k u (thetaStar U n k) ^ 2 ∂lawAt U n k := by
  unfold pivot VarDim.Program.pivot qStar
  simp_rw [hs.residual n hk]

/-- A null pivot makes the frozen gate vanish almost everywhere. -/
lemma gate_ae_zero_of (hs : simplePrefix U K) (hb : U.skeleton.jointBorel K) {n : PosProfile C}
    (hg : ∀ j < K, PolyBounded (U.skeleton.freeze (moving U n) j)) (hk : k < K) (hz : pivot U n k = 0) :
    (fun u => gate U k u (thetaStar U n k)) =ᵐ[lawAt U n k] 0 := by
  have hi := population_resStar_integrable hb hg hk
  filter_upwards [resStar_ae_zero hi hz] with u hu
  exact (hs.residual n hk u).symm.trans hu

omit [Fintype C] [Nonempty C] in
lemma Admissible.pivot_nonneg (h : Admissible U K) (hk : k < K) (n : PosProfile C) : 0 ≤ pivot U n k := by
  rw [h.simple.pivot_eq n hk]
  exact integral_nonneg fun _ => sq_nonneg _

/-- Without scalars, moment-free regularity and reads give reusability. -/
lemma Reusable.of_moment_free {U : Usage C M 0} (hr : MomentFreeRegular U.skeleton K)
    (hreads : ∀ k < K, ∀ u v : Row k, (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) →
      gate U k u 0 = gate U k v 0) : Reusable U K where
  borel := moment_free_borel hr.1
  reads k hk θ u v h := by
    rw [Subsingleton.elim θ 0]
    exact hreads k hk u v h
  gate_jet k hk := by
    obtain ⟨A, d, hb⟩ := hr.2 k hk
    exact ⟨A, d, 0, fun u _ θ => gate U k u θ, fun c r _ _ =>
      { at_base := fun _ => rfl
        meas := fun _ => (moment_free_borel hr.1).1.1 k hk
        reg := fun _ => trivial
        growth := fun u _ θ _ => by simpa [Subsingleton.elim θ 0] using hb u }⟩
  moment_jet ℓ := Fin.elim0 ℓ
  map_bdd ℓ := Fin.elim0 ℓ

section Gates

variable (h : Reusable U K)
include h

omit [Fintype C] [Nonempty C] in
lemma Reusable.gate_meas (hk : k < K) (θ : Row L) : Measurable fun u => gate U k u θ :=
  (h.borel.1.1 k hk).comp (measurable_id.prodMk measurable_const)

omit [Fintype C] [Nonempty C] in
lemma Reusable.gate_continuous (hk : k < K) (u : Row k) : Continuous (gate U k u) := by
  obtain ⟨A, d, e, Γ, hT⟩ := h.gate_jet k hk
  exact continuous_iff_continuousAt.mpr fun η =>
    ((hT η 1 one_pos le_rfl).continuousOn one_pos u).continuousAt (Metric.closedBall_mem_nhds η one_pos)

omit [Fintype C] [Nonempty C] in
/-- The envelope of a gate at a fixed scalar vector is polynomial in that vector. -/
lemma Reusable.gate_bound (hk : k < K) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ ∀ (θ : Row L) (u : Row k), |gate U k u θ| ≤ A * (2 + ‖θ‖) ^ e * (1 + ‖u‖) ^ d := by
  exact (h.gate_jet k hk).bound

omit [Fintype C] [Nonempty C] in
/-- With `touched` weights, a gate has a coordinate oscillation at every scalar vector. -/
lemma Reusable.gate_osc (hk : k < K) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      ∀ θ : Row L, Osc (A * (2 + ‖θ‖) ^ e) d (touched U k) fun u => gate U k u θ := by
  obtain ⟨A, d, e, hA, hg⟩ := h.gate_bound hk
  refine ⟨2 * A, d + 1, e, by positivity, by omega, fun θ => ?_⟩
  have hE : 0 ≤ A * (2 + ‖θ‖) ^ e := by positivity
  have h2 : 2 * A * (2 + ‖θ‖) ^ e = 2 * (A * (2 + ‖θ‖) ^ e) := by ring
  rw [h2]
  refine ⟨h.gate_meas hk θ, by linarith, fun j => ?_, fun u => ?_, fun j _ u v huv => ?_⟩
  · unfold touched
    split <;> simp
  · refine (hg θ u).trans (mul_le_mul ?_ (pow_le_pow_right₀ (one_le_one_add_norm u) (Nat.le_succ d)) (by positivity)
      (by positivity))
    linarith
  · by_cases hj : j ∈ U.reads k
    · rw [touched, ite_eq_left hj, mul_one]
      have hn (w : Row k) (hw : ‖w‖ ≤ ‖(u, v)‖) : (1 + ‖w‖) ^ d ≤ (1 + ‖(u, v)‖) ^ (d + 1) :=
        (pow_le_pow_left₀ (by positivity) (by linarith) d).trans
          (pow_le_pow_right₀ (by linarith [norm_nonneg (u, v)]) (Nat.le_succ d))
      calc |gate U k u θ - gate U k v θ| ≤ |gate U k u θ| + |gate U k v θ| := abs_sub _ _
        _ ≤ A * (2 + ‖θ‖) ^ e * (1 + ‖(u, v)‖) ^ (d + 1) + A * (2 + ‖θ‖) ^ e * (1 + ‖(u, v)‖) ^ (d + 1) :=
          add_le_add ((hg θ u).trans (mul_le_mul_of_nonneg_left (hn u (norm_fst_le (u, v))) hE))
            ((hg θ v).trans (mul_le_mul_of_nonneg_left (hn v (norm_snd_le (u, v))) hE))
        _ = _ := by ring
    · have eq := h.reads k hk θ u v fun i hi => huv i fun e => hj (e ▸ hi)
      simp [touched, hj, eq]

omit h [Fintype C] [Nonempty C] in
/-- Without scalars, a gate has a single coordinate oscillation. -/
lemma Reusable.gate_osc₀ {U : Usage C M 0} (h : Reusable U K) (hk : k < K) :
    ∃ (A : ℝ) (d : ℕ), 1 ≤ d ∧ Osc A d (touched U k) (gate₀ U k) :=
  let ⟨_, d, _, _, hd, hg⟩ := h.gate_osc hk
  ⟨_, d, hd, hg 0⟩

omit [Fintype C] [Nonempty C] in
lemma Reusable.growth (n : PosProfile C) : ∀ j < K, PolyBounded (U.skeleton.freeze (moving U n) j) := by
  intro j hj
  obtain ⟨A, d, e, -, hb⟩ := h.gate_bound hj
  exact ⟨A * (2 + ‖thetaStar U n j‖) ^ e, d, hb _⟩

end Gates

variable (n : PosProfile C) (hk : k < K)
include hk

local notation "P" => U.skeleton
local notation "a" => moving U n
local notation "J" => VarDim.Program.keep P a k (oppClass U.skeleton.mat U.skeleton.tr k)

section Reuse

variable (h : Reusable U K)
include h

/-- The positive-pivot opposite uses of an earlier step are retained. -/
private lemma Reusable.mem_block (ht : U.Opp t k) (hp : 0 < pivot U n t) : t ∈ J :=
  (mem_keep_iff_positive h.borel (h.growth n) hk).mpr ⟨ht.1,ht.2,hp⟩

private lemma Reusable.stein_zero (hz : pivot U n t ≤ 0) : stein U n k t = 0 := by
  unfold stein VarDim.Program.stein dStar
  apply solveMat_of_not_mem
  exact fun hi => hz.not_gt ((mem_keep_iff_positive h.borel (h.growth n) hk).mp hi).2.2

/-- The Gram solve defining the Stein vector on the retained opposite block. -/
private lemma Reusable.stein_normal (ht : t ∈ J) :
    ∑ j ∈ J, popGram (a).σ ((P).freeze a) (lawAt U n k) t j * stein U n k j =
      (a).γ k * ∫ u, eg u t * resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u ∂lawAt U n k :=
  sum_mul_solveMat (isUnit_det_gramMat_retained (population_inp_memLp h.borel (h.growth n) hk) subset_rfl)
    (fun j => (a).γ k * ∫ u, eg u j * resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u ∂lawAt U n k) ht

omit h hk [Fintype C] [Nonempty C] in
/-- The conditional mean: regression on the retained same-class hats plus the Stein sum over the opposite block. -/
private lemma meanAt_eq (u : Row k) :
    meanAt U n k u = ∑ j ∈ (P).keep a k (cls (P).mat (P).tr k),
        cStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) j * eg u j +
      ∑ j ∈ J, stein U n k j * inp (a).σ ((P).freeze a) k j u := rfl

end Reuse

section Simple

variable (h : Admissible U K)
include h

omit [Fintype C] [Nonempty C] in
lemma Admissible.mean_eq (u : Row k) :
    meanAt U n k u = ∑ j ∈ J, stein U n k j * inp (a).σ ((P).freeze a) k j u := by
  rw [meanAt_eq n u, h.simple.no_same n hk, sum_empty, zero_add]

omit [Fintype C] [Nonempty C] in
lemma Admissible.first_mean (h₀ : U.partners k = ∅) : meanAt U n k = 0 := by
  have hz : J = ∅ := by
    refine eq_empty_of_forall_notMem fun j hj => ?_
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
    exact notMem_empty _ (h₀ ▸ U.mem_partners.mpr (show U.Opp j k from ⟨hl,he⟩))
  funext u
  rw [h.mean_eq n hk, hz, sum_empty]
  rfl

variable (ht : U.Opp t k)
include ht

omit [Fintype C] [Nonempty C] in
lemma Admissible.return_mean (u : Row k) :
    meanAt U n k u = stein U n k t * gate U t (GenX.restrRow ht.1.le u) (thetaStar U n t) := by
  rw [h.mean_eq n hk, sum_eq_single t]
  · rw [inp, dite_eq_left ht.1.le]
    simp only [moving, Pi.one_apply, one_mul]
    rfl
  · intro j hj hne
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
    exact absurd (h.simple (hl.trans hk) (ht.1.trans hk) (he.trans ht.2.symm)) hne
  · intro hn
    unfold stein VarDim.Program.stein dStar
    unfold VarDim.Program.keep at hn
    rw [solveMat_of_not_mem hn, zero_mul]

lemma Admissible.regression :
    (pivot U n t ≤ 0 → stein U n k t = 0) ∧
    (0 < pivot U n t → pivot U n t * stein U n k t =
      U.edgeRatio k n * ∫ u, eg u t * gate U k u (thetaStar U n k) ∂lawAt U n k) := by
  rw [show pivot U n t = (P).pivot a t from rfl]
  refine ⟨h.toReusable.stein_zero n hk, fun hp => ?_⟩
  have hj := h.toReusable.mem_block n hk ht hp
  have hJ : J = {t} := by
    refine eq_singleton_iff_unique_mem.mpr ⟨hj,fun j hj' => ?_⟩
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj'
    exact h.simple (hl.trans hk) (ht.1.trans hk) (he.trans ht.2.symm)
  have H := h.toReusable.stein_normal n hk hj
  rw [hJ, sum_singleton, ← scaled_population_gram_stage h.borel ht.1.le hk.le (ht.1.trans hk) le_rfl le_rfl] at H
  have he : popGram (a).σ ((P).freeze a) (lawAt U n t) t t = (P).pivot a t := by
    rw [popGram, VarDim.Program.pivot, qStar]
    have he := h.simple.no_same n (ht.1.trans hk)
    unfold VarDim.Program.keep at he
    simp only [resStar, he, sum_empty, sub_zero, sq]
  simp_rw [he, h.simple.residual n hk] at H
  exact H

end Simple

end TensorEngine.DyckTracking
