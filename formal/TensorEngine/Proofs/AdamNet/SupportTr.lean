/- Step-0 transposed uses in the frozen limit, zero pivots allowed.

   GenX: the Cholesky row of a use has squared norm the second moment of its limit input (Gram-Schmidt for a positive
   semidefinite form, `gs_bilin0`), so a use whose input is not a.e. zero has a nonzero Cholesky entry on a use of its
   class at or below it (`exists_pg_ne_of_input`); and by `zG_decomp` the G-var Z_k moves with a coordinate j by
   L_kj (x − ξ_j) when j ≤ k is of k's class, and not at all otherwise, as soon as every opposite-class use below k
   comes before j (`zG_update`).
   AdamNet: so a step-0 transposed use with an input of positive second moment has a nonzero Cholesky entry on a
   transposed use a of its matrix at or before it (`exists_pg_ne_bwd`), and when every forward use comes before a,
   moving a's coordinate moves exactly the step-0 transposed uses of a's matrix at or after a (`uStar_update_bwd`). -/
import TensorEngine.Proofs.AdamNet.SupportGram

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **A use whose limit input has positive second moment has a nonzero Cholesky entry** on a use of its class at or
    below it: Σ_(s ≤ k, class) L_ks² = E[x̃_k²] (zero pivots allowed). -/
theorem exists_pg_ne_of_input (hφ : JointPL φ) {K k : ℕ} (hk : k < K)
    (hpos : 0 < ∫ ζ, xStar mat tr σ ψ (φ := φ) K k ζ ^ 2 ∂(stdPi K)) :
    ∃ s ≤ k, cls mat tr s = cls mat tr k ∧ pg (thetaStarG mat tr σ φ ψ K K) 0 k s ≠ 0 := by
  by_contra h0
  push Not at h0
  set θ := thetaStarG mat tr σ φ ψ K K
  have hXpl : ∀ a, Plx fun ξ => inpM σ φ θ K a (zG mat tr σ φ K θ ξ) := fun a => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub K := fun a => ⟨fun ξ => inpM σ φ θ K a (zG mat tr σ φ K θ ξ), hXpl a⟩
  have hΓ : gramB (l2Form K) X = gramG mat tr σ φ K θ := rfl
  have hsymm : ∀ f g, l2Form K f g = l2Form K g f := fun f g => by
    simp only [l2Form_apply, mul_comm]
  have hpsd : ∀ f, 0 ≤ l2Form K f f := fun f => by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  obtain ⟨-, -, h3, h4⟩ := gs_bilin0 (l2Form K) (cls mat tr) X (u := k) hsymm hpsd
    (gsVec (l2Form K) (cls mat tr) X (cls mat tr k)) fun s _ _ => gsVec_eq _ _ _ _ s
  have hdiag := (h3 k le_rfl rfl).symm.trans (h4 k le_rfl rfl)
  have hL : ∀ t ≤ k, cls mat tr t = cls mat tr k → cholRec (cls mat tr) (gramB (l2Form K) X) k t = 0 :=
    fun t ht hc => by
      rw [hΓ, ← pg_star_chol mat tr σ ψ hφ hk ht]
      exact h0 t ht hc
  have hsum : (∑ t : Fin k, if cls mat tr t = cls mat tr k then
      cholRec (cls mat tr) (gramB (l2Form K) X) k t ^ 2 else 0) = 0 :=
    sum_eq_zero fun t _ => by
      split_ifs with hc
      · rw [hL t t.isLt.le hc, zero_pow two_ne_zero]
      · rfl
  rw [hL k le_rfl rfl, hsum, sub_zero, zero_pow two_ne_zero] at hdiag
  refine absurd hpos (not_lt.2 (le_of_eq ?_))
  exact (integral_congr_ae (Filter.Eventually.of_forall fun ζ => sq _)).trans hdiag.symm

/-- **A G-var moves with a coordinate j by its Cholesky entry** when every opposite-class use below k comes before j:
    by L_kj (x − ξ_j) if j ≤ k is of k's class, not at all otherwise (`zG_decomp`). -/
theorem zG_update (hφ : JointPL φ) {K k : ℕ} (hk : k < K) (j : Fin K)
    (hopp : ∀ t < k, cls mat tr t = oppClass mat tr k → t < j) (ζ : Fin K → ℝ) (x : ℝ) :
    zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) (Function.update ζ j x) ⟨k, hk⟩ =
      zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ζ ⟨k, hk⟩ +
        (if (j : ℕ) ≤ k ∧ cls mat tr j = cls mat tr k then pg (thetaStarG mat tr σ φ ψ K K) 0 k j else 0) *
          (x - ζ j) := by
  set θ := thetaStarG mat tr σ φ ψ K K
  set δ : ℕ → ℝ := fun i => if i = j then x - ζ j else 0
  have heg : ∀ i, eg (Function.update ζ j x) i = eg ζ i + δ i := fun i => by
    unfold eg
    by_cases hi : i < K
    · simp only [hi, ↓reduceDIte, δ]
      by_cases hij : i = j
      · subst hij
        simp
      · rw [Function.update_of_ne (fun h => hij (congrArg Fin.val h)), ite_eq_right hij, add_zero]
    · have hij : i ≠ j := fun h => hi (h ▸ j.isLt)
      simp [hi, δ, hij]
  have hdir : ∀ t : Fin k, cls mat tr t = oppClass mat tr k →
      sg (stG mat tr σ φ K θ (Function.update ζ j x)) 1 t = sg (stG mat tr σ φ K θ ζ) 1 t := fun t hc => by
    have htK : (t : ℕ) < K := t.isLt.trans hk
    unfold sg
    rw [dite_eq_left htK, dite_eq_left htK]
    exact stG_update_lt mat tr σ φ θ ζ j x ⟨t, htK⟩ (hopp t t.isLt hc) 1
  rw [zG_decomp mat tr σ φ ψ hφ le_rfl hk, zG_decomp mat tr σ φ ψ hφ le_rfl hk]
  have hD : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
      cxU mat tr σ φ ψ K K k t * sg (stG mat tr σ φ K θ (Function.update ζ j x)) 1 t else 0) =
      ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
        cxU mat tr σ φ ψ K K k t * sg (stG mat tr σ φ K θ ζ) 1 t else 0 :=
    sum_congr rfl fun t _ => by
      split_ifs with hc
      · rw [hdir t hc]
      · rfl
  have hS : (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * eg (Function.update ζ j x) s else 0) =
      (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * eg ζ s else 0) +
        ∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * δ s else 0 := by
    rw [← sum_add_distrib]
    refine sum_congr rfl fun s _ => ?_
    split_ifs
    · rw [heg, mul_add]
    · rw [add_zero]
  rw [hD, hS, heg]
  have hδ : (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * δ s else 0) + pg θ 0 k k * δ k =
      (if (j : ℕ) ≤ k ∧ cls mat tr j = cls mat tr k then pg θ 0 k j else 0) * (x - ζ j) := by
    rcases lt_trichotomy (j : ℕ) k with hjk | hjk | hjk
    · rw [sum_eq_single ⟨j, hjk⟩ (fun s _ hs => by
          have : (s : ℕ) ≠ j := fun h => hs (Fin.ext h)
          simp [δ, this]) (by simp)]
      simp only [δ, ite_eq_right hjk.ne', mul_zero, add_zero, ↓reduceIte, hjk.le, true_and]
      split_ifs <;> ring
    · have h0 : ∀ s : Fin k, δ s = 0 := fun s => ite_eq_right (by omega)
      simp only [h0, mul_zero, ite_self, sum_const_zero, zero_add, δ, ← hjk, ↓reduceIte, le_refl, true_and]
    · have h0 : ∀ s : ℕ, s ≤ k → δ s = 0 := fun s hs => ite_eq_right (by omega)
      simp only [h0 _ le_rfl, fun s : Fin k => h0 s s.isLt.le, mul_zero, ite_self, sum_const_zero, add_zero,
        show ¬ (j : ℕ) ≤ k by omega, false_and, ↓reduceIte, zero_mul]
  linear_combination hδ

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamNet.Net

open GenX

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec} {T : ℕ}
  {Of : net.OuterFns} (hreg : net.Reg) (hO : net.OuterPL Of)
include hreg hO

/-- **A step-0 transposed use whose input has positive second moment has a nonzero Cholesky entry** on a step-0
    transposed use of its matrix at or before it. -/
theorem exists_pg_ne_bwd (hwf : net.WF) {b : Tag} {k : Mat} {e : RE Tag Vec} (hb : net.ins b = .bwd k e)
    (hpos : 0 < ∫ ζ, net.reR (net.uStar T Of ζ) (net.zStar T Of ζ) 0 e ^ 2 ∂(stdPi (net.K T))) :
    ∃ a e', net.ins a = .bwd k e' ∧ net.N.idx a ≤ net.N.idx b ∧
      GenX.pg (net.thStar T Of) 0 (net.slot b 0) (net.slot a 0) ≠ 0 := by
  have hK := slot_lt_K (net := net) (Nat.zero_le T) b
  have hx : xStar (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) (φ := net.idealPhi Of) (net.K T)
      (net.slot b 0) = fun ζ => net.reR (net.uStar T Of ζ) (net.zStar T Of ζ) 0 e := funext fun ζ => by
    rw [inpM_star hwf hK, phiR_bwd hb]
  obtain ⟨s, hs, hc, hne⟩ := exists_pg_ne_of_input (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of)
    (jointPL_idealPhi hreg hO) hK (hx ▸ hpos)
  rcases hs.lt_or_eq with hs | rfl
  · obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
    obtain ⟨a, e', rfl, hidx, ha⟩ := cls_use_below hs (hs.trans hK) (hm.trans (pMat_bwd T hb))
    rcases ha with ⟨-, hat⟩ | ⟨ha, -⟩
    · exact absurd (hat.symm.trans (htr.trans (pTr_bwd hb))) (by simp)
    · exact ⟨a, e', ha, hidx.le, hne⟩
  · exact ⟨b, e, hb, le_rfl, hne⟩

/-- **Moving the coordinate of a step-0 transposed use a**, every forward use before a: a step-0 transposed use b
    moves by its Cholesky entry on a when b uses a's matrix at or after a, and not at all otherwise. -/
theorem uStar_update_bwd [DecidableEq Mat] {a b : Tag} {ka kb : Mat} {ea eb : RE Tag Vec} (ha : net.ins a = .bwd ka ea)
    (hb : net.ins b = .bwd kb eb) (hfwd : ∀ b' k' e', net.ins b' = .fwd k' e' → net.N.idx b' < net.N.idx a)
    (ζ : Fin (net.K T) → ℝ) (x : ℝ) :
    net.uStar T Of (Function.update ζ ⟨net.slot a 0, slot_lt_K (Nat.zero_le T) a⟩ x) (net.slot b 0) =
      net.uStar T Of ζ (net.slot b 0) + (if ka = kb ∧ net.N.idx a ≤ net.N.idx b then
        GenX.pg (net.thStar T Of) 0 (net.slot b 0) (net.slot a 0) else 0) *
          (x - ζ ⟨net.slot a 0, slot_lt_K (Nat.zero_le T) a⟩) := by
  have hK := slot_lt_K (net := net) (Nat.zero_le T) b
  have hopp : ∀ t < net.slot b 0, cls (net.pMat T) net.pTr t = oppClass (net.pMat T) net.pTr (net.slot b 0) →
      t < net.slot a 0 := fun t ht hc => by
    obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 hc
    obtain ⟨b', e', rfl, -, hb'⟩ := cls_use_below ht (ht.trans hK) (hm.trans (pMat_bwd T hb))
    rcases hb' with ⟨hb', -⟩ | ⟨-, hat⟩
    · have := hfwd b' kb e' hb'
      unfold slot
      omega
    · exact absurd (hat.trans (pTr_bwd hb).symm) htr
  have hcoef : (net.slot a 0 ≤ net.slot b 0 ∧ cls (net.pMat T) net.pTr (net.slot a 0) =
      cls (net.pMat T) net.pTr (net.slot b 0)) ↔ (ka = kb ∧ net.N.idx a ≤ net.N.idx b) := by
    rw [cls_eq_iff, pMat_bwd T ha, pMat_bwd T hb, pTr_bwd ha, pTr_bwd hb]
    unfold slot
    exact ⟨fun h => ⟨matIdx_inj h.2.1, by omega⟩, fun h => ⟨by omega, congrArg (net.matIdx T) h.1, rfl⟩⟩
  rw [uStar_eq_zG hK, uStar_eq_zG hK]
  unfold thStar
  rw [zG_update (net.pMat T) net.pTr (fun _ => 1) (net.idealPsi Of) (jointPL_idealPhi hreg hO) hK _ hopp ζ x]
  simp only [hcoef]

end TensorEngine.Programs.AdamNet.Net
